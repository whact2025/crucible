<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Recover a retained plan review

`recover_plan` handles one narrow terminal state. A fixed-candidate Plan run completed its critic and judge model calls. The critic passed, and the backend stopped after measuring the judge's charge against the remaining budget. An operator can publish the independently verified verdict into a new, linked Spec version after the sponsor accepts the exact historical charge.

The original run stays in the Corpus with its original budget-exhausted outcome and full charge. The recovery run records zero calls and zero additional cost. An accepted recovery makes that plan available to the normal build reader. A separate work order and allowance govern implementation.

## Operator procedure

1. Use a POSIX host with `fcntl` file locking. Restore the complete immutable Corpus, including the original run’s SDK receipts, exact transcripts, both version manifests and referenced artifacts. Use clean source checkouts for the exact product and Assay commits recorded in that run. Use a trusted checkout of Crucible containing this recovery workflow on the original runtime revision, with its frozen environment. The command checks Git source identity, plan policy, rubrics and rules. The Crucible checkout may differ from the recorded commit only in the three recovery modules (`workflows/recover_plan.py`, `workflows/_plan_budget_receipt.py`, `workflows/_retained_plan_review.py`), `tests/` and `docs/`. Any other change, including a root documentation file, causes refusal. It does not check out or execute code from the receipt.
2. Obtain a sponsor-approved recovery receipt and its SHA-256 digest through an authenticated dispatch channel. The orchestrator must confirm that the mandate and current work item are still active for the same historical request. This local operator command assumes an authorized caller. A name or a hash generated from a newly supplied file does not authenticate the sponsor.
3. Check eligibility without publishing a Spec or opening a recovery run. Remove `--check-only` to publish. Keep the workspace, authorization and expected digest identical when retrying an interrupted invocation.

```bash
uv run crucible recover_plan --spec "$corpus" --cwd "$workspace" \
  --authorization "$approved_receipt" --authorization-sha256 "$trusted_digest" \
  --check-only
```

`--cwd` is the original workspace root. For a Spec with a submodule path the command resolves the product under that root. `--authorization-sha256` is lowercase hexadecimal without a prefix. Both verification and publication require the complete historical evidence, an independently obtained authorization digest and a clean workspace. Publication performs the candidate pre-review and final validation gates using that workspace.

## Authorization format

The receipt is a UTF-8 JSON object of at most 16,384 bytes. Include exactly the fields below. Each value must be a string of 1 to 256 characters. Use lowercase hexadecimal for hashes and commits. The trusted digest covers the exact file bytes.

| Fields | Contents |
|---|---|
| `schema_version` | `crucible.plan-budget-recovery-authorization.v1` |
| `approved_by`, `mandate`, `request_id`, `recovery_work_item` | Sponsor attribution, external immutable mandate reference (`sha256:<hex>`), original request SHA-256, and currently issued recovery work item. |
| `source_run` | Original native Plan run ID in the form `YYYYMMDDTHHMMSSZ_plan_` followed by eight lowercase hexadecimal digits. |
| `reviewed_spec_sha256`, `terminal_spec_sha256` | Raw SHA-256 digests of the exact reviewed and immediately following terminal version. |
| `terminal_records_sha256` | SHA-256 of UTF-8 compact sorted-key JSON mapping the four literal basenames `run_manifest.json`, `summary.json`, `result.json`, `outcome.json` to the lowercase raw SHA-256 of each file. |
| `raw_candidate_sha256`, `canonical_candidate_sha256`, `tier_dag_sha256` | Submitted source bytes, canonical candidate blob and typed DAG digest. |
| `product_commit`, `crucible_commit`, `assay_commit` | Full 40-character Git revisions from the original native run. |
| `requested_usd`, `accepted_actual_usd`, `max_new_usd` | The positive original limit, the exact sponsor-approved charge above that limit, and zero. Use at most nine integer digits without extra leading zeros. `accepted_actual_usd` must be a plain decimal (up to 17 fractional digits, no exponent) numerically equal to the cost recorded in the original run's `summary.json`, `result.json` and `outcome.json`. The other two amounts support up to six fractional digits. |

## Result and retry

`--check-only` prints `eligible` when both retained replies reproduce under the strict native parser and full source and validation checks pass. Publication records a separate `recover_plan` run with a zero-cost typed outcome, the new decision, validation verdict, accepted-plan contract, original refs and receipt. Exact-parent publication permits one successor from the original terminal version. Repeating the same authorization re-verifies that successor and repairs interrupted publication of the run summary or outcome while the successor is still current. Once the Spec advances, both verification and retry refuse to report the past release as current. The historical receipt and financial record remain available for audit. A competing receipt, changed source, incomplete accounting, other backend failure or nonpassing review also causes refusal.

A failure before publication can leave an open run and manifest without a terminal outcome. Retry with the same receipt after resolving a file system, Git or Spec read error. The recovery can still publish if the original terminal version remains current.

If another writer won after the run opened, recovery records a zero-cost refusal, possibly on retry. If recovery published its own successor before interruption, retry to finish its run record. If the Spec has since advanced, retry records acceptance for the version released and still refuses to report it as current.

The command returns 0 and writes JSON to stdout with status `eligible` or `accepted`. A handled refusal returns 1 and writes `recovery_refused` with a reason as JSON on stderr. Invalid command syntax returns 2.
