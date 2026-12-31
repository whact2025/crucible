# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tier: program-held facts about an accepted attack phase in two requests.

When the tier's attack phase admitted attacks its post-fix gate observed
passing, its last round's post-fix gate was green and its judge passed, no
accounting debt stands, and the request's write scope names a path of the
accepting round's cumulative ``defender_files_modified`` list (every path of
the repair role's scope that differs from HEAD), the review-feedback retry's
request and the review-conflict reconciliation's request carry one fixed
text: the number of admitted attacks the post-fix gate observed passing, the
last round's gate and judge facts, the final-gate consequence, and the
program-placed attack test files found present in the working tree. The text
says nothing about which step changed which file. Every other request is
byte for byte the request the tier sent before.

The tier runs for real; the attack phase is faked at ``breach_workflow.main``,
the gates at ``_build_verify.build_and_verify`` and the reviews at the tier's
``review`` name, as the final-binding tests fake them. The implementer's
backend records every request. All names are made up.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import os
from pathlib import Path

import pytest

from assay import (
    ContentHash,
    Evidence,
    Finding,
    Implementation,
    InvocationResult,
    ProjectContext,
    ReviewCoverage,
    Spec,
    Usage,
    Verdict,
)
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
from assay.primitives.implement import (
    _build_implementer_prompt,
    capture_workspace_delta,
)
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows import _partition
from crucible.workflows import tier as tier_workflow
from crucible.workflows._run import exec_ctx_now, open_run_with_capture

from .test_workflows_tier_final_binding import (
    _COMPLETE_EXECUTION,
    _COMPLETE_TRACE,
    _UnusedBackend,
    _contract_aware_build_verify_stub,
    _git,
    _run_tier,
    _settle_fake_breach_writer_epoch,
    _setup,
    _tool_authority_for,
)
from .test_workflows_tier_unobserved import (
    _marked as _unobserved_row,
    _record as _unobserved_record,
)


HEADING = "## ADVERSARIAL PHASE OF THIS TIER"
GATE_AND_JUDGE_SENTENCE = (
    "In the phase's last round,\n"
    "that gate's last run was green and the round's judge passed."
)
FINAL_GATE_SENTENCE = (
    "If the review passes, the tier is accepted only after its final gate "
    "observes\neach of those attacks passing."
)
# The clause the text no longer sends: it claimed that a repair step changed
# a file of the request's write scope.
OLD_REPAIR_CLAUSE = "changed at least one file in this slice's write scope"
PATH_SENTENCE = (
    "Attack test files the program placed that are present in the working tree:"
)
PLACED = "tests/test_breach.py"
FORBIDDEN_WORDS = (
    "retry gate",
    "reconciliation gate",
    "rolled back",
    "roll back",
    "rollback",
    "discover",
    "unchanged",
    "still hold",
    "still holds",
    "still contain",
    "remain",
    "keep",
    "do not",
    "don't",
    "must",
    "should",
    "leave",
    "repair",
    "this slice",
)

SETUP_SENTINEL = "zq-setup-marker-71"
STIMULUS_SENTINEL = "zq-stimulus-marker-72"
ORACLE_SENTINEL = "zq-oracle-marker-73"
FINDING_SENTINEL = "zq-finding-marker-74"
REPLY_SENTINEL = "zq-repair-reply-marker-75"
TEST_FILE_SENTINEL = "zq-test-file-marker-76"
SENTINELS = (
    SETUP_SENTINEL,
    STIMULUS_SENTINEL,
    ORACLE_SENTINEL,
    FINDING_SENTINEL,
    REPLY_SENTINEL,
    TEST_FILE_SENTINEL,
)


def _judged_text(count: int, paths: tuple[str, ...]) -> str:
    """The fixed text with only the count and the present paths filled in."""

    text = (
        "\n\n" + HEADING + "\n\n"
        "Before this attempt, this tier's adversarial phase admitted attacks, "
        "and its\n"
        f"post-fix gate observed {count} of them passing. "
        + GATE_AND_JUDGE_SENTENCE
        + "\n"
        + FINAL_GATE_SENTENCE
        + "\n"
    )
    if paths:
        text += "\n" + PATH_SENTENCE + "\n" + "".join(
            f"- {path}\n" for path in paths
        )
    return text


def _passed(attack_id: str) -> dict:
    return {"attack_id": attack_id, "post_fix": {"status": "passed"}}


def _result(message: str) -> InvocationResult:
    return InvocationResult(
        final_message=message,
        transcript=(),
        usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
        stop_reason="end_turn",
        completeness=_COMPLETE_EXECUTION,
        execution_trace=_COMPLETE_TRACE,
    )


class _ImplementerBackend(_UnusedBackend):
    """Record every implementer request and write in the request's scope."""

    name = "judged-repair-stub"
    model = "stub"

    def __init__(self, repo: Path, *, writes: tuple[str, ...] = ()):
        self.repo = repo
        self.requests: list[str] = []
        self.writes = list(writes)

    def invoke(self, invocation):
        user = invocation.user
        self.requests.append(user)
        value = (
            self.writes.pop(0) if self.writes else "value = 'review retry'\n"
        )
        target = "b.py" if "- `b.py`" in user else "a.py"
        (self.repo / target).write_text(value, encoding="utf-8")
        return _result("implemented")


def _verdict(corpus, rubric, artifact, decision, findings, reasoning=""):
    artifact_bytes = (
        artifact if isinstance(artifact, bytes)
        else corpus.get_artifact(ContentHash(str(artifact)))
    )
    return Verdict(
        rubric=rubric,
        decision=decision,
        findings=tuple(findings),
        artifact_ref=corpus.put_artifact(
            artifact_bytes,
            kind="analysis_inputs",
            name_hint=f"{rubric}.json",
        ),
        artifact_commit=None,
        reasoning=reasoning or "deterministic judged repair test",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )


def _completeness_finding(
    location: str, excerpt: str = "defender final",
) -> Finding:
    return Finding(
        id="repair-gap",
        severity="Medium",
        category="partial_delivery",
        evidence=(Evidence(
            source_id="artifact",
            kind="diff_change",
            location=location,
            excerpt=excerpt,
        ),),
        suggested_action=FINDING_SENTINEL,
        source="llm",
        criterion_id="slice_delivery",
        confidence=0.99,
        disposition="confirmed",
    )


def _install_reviews(
    monkeypatch,
    corpus,
    *,
    location: str = "a.py",
    authority=None,
    excerpt: str = "defender final",
) -> dict[str, int]:
    """Each rubric fails once with one finding and passes afterwards."""

    calls: dict[str, int] = {}

    def _review(artifact, rubric, **kwargs):  # noqa: ARG001
        calls[rubric.name] = calls.get(rubric.name, 0) + 1
        if rubric.name == "review_conflict_authority":
            assert authority is not None
            return authority(artifact, rubric)
        if calls[rubric.name] > 1:
            return _verdict(corpus, rubric.name, artifact, "pass", ())
        return _verdict(
            corpus,
            rubric.name,
            artifact,
            "revise",
            (_completeness_finding(location, excerpt),),
            reasoning=FINDING_SENTINEL,
        )

    monkeypatch.setattr(tier_workflow, "review", _review)
    return calls


def _install_breach(
    monkeypatch,
    repo: Path,
    corpus: Corpus,
    *,
    ledger: list[dict],
    extra: dict | None = None,
    status: str = "proceed",
    post_fix_classification: str = "success",
    repair_scope: tuple[str, ...] = ("a.py",),
    defender_writes: tuple[str, ...] = ("a.py",),
    recorded_files: tuple[str, ...] | None = None,
    admitted_findings: int = 2,
    place_tests: bool = True,
) -> None:
    """An accepted attack phase whose summary carries the given round.

    As the product records it, the round's ``defender_files_modified`` is the
    repair role's capture over its whole scope (every slice's
    ``files_in_scope`` and ``creates_paths``, ``repair_scope`` here): it is
    cumulative against HEAD, so it names every in-scope path that differs
    from HEAD, whoever wrote it, even when the role wrote nothing
    (``defender_writes=()``). ``recorded_files`` replaces that list only
    where a test needs a list that names no path of the request's scope.
    """

    def _child(argv, *, fresh_lineage, development_budget_ledger):  # noqa: ARG001
        with open_run_with_capture(corpus, "breach") as handle:
            for relative in defender_writes:
                (repo / relative).write_text(
                    "value = 'defender final'\n", encoding="utf-8",
                )
            if place_tests:
                placed = repo / PLACED
                placed.parent.mkdir(parents=True, exist_ok=True)
                placed.write_text(
                    f"# {TEST_FILE_SENTINEL}\n"
                    "def test_alpha_probe():\n"
                    "    assert True\n\n\n"
                    "def test_beta_probe():\n"
                    "    assert True\n",
                    encoding="utf-8",
                )
            _settle_fake_breach_writer_epoch(argv)
            diff, files, base = capture_workspace_delta(
                cwd=str(repo), path_scope=repair_scope,
            )
            committed = corpus.commit(implementations=(Implementation(
                slice_id="breach_defender_r0",
                base_commit=base,
                result_commit=None,
                diff_ref=corpus.put_artifact(
                    diff, kind="diffs", name_hint="breach-final.diff",
                ),
                transcript_ref=corpus.put_artifact(
                    json.dumps([{"content": REPLY_SENTINEL}]).encode(),
                    kind="transcripts",
                    name_hint="breach-final.json",
                ),
                files_modified=files,
                classification="success",
                execution=exec_ctx_now("test_breach"),
                scope_escapes=(),
                artifacts={},
            ),))
            handle.write_summary({
                "status": status,
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": [
                    str(committed.refs.implementation_refs[0]),
                ],
                "rounds": [{
                    "round": 0,
                    "admitted_findings": admitted_findings,
                    "authority_admissions": [{
                        "attack_spec": {
                            "setup": SETUP_SENTINEL,
                            "stimulus": STIMULUS_SENTINEL,
                            "oracle": ORACLE_SENTINEL,
                        },
                    }],
                    "defender_classification": "success",
                    "defender_files_modified": list(
                        files if recorded_files is None else recorded_files
                    ),
                    "post_fix_classification": post_fix_classification,
                    "attack_ledger": ledger,
                    "accounting_debt": [],
                }],
                "test_file": str(repo / PLACED),
                **(extra or {}),
            })
            handle.finalize(RunResult(status=status, cost_usd=0.0))
        return 0

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _child,
    )


def _install_gates(
    monkeypatch,
    *,
    attack_ids: tuple[str, ...],
    fail_plays: tuple[int, ...] = (),
    failure_output: bytes | None = None,
) -> list[dict]:
    """Slice gates pass unless named; an attack re-proof observes each id."""

    from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

    calls: list[dict] = []

    def _gate(*args, **kwargs):  # noqa: ARG001
        calls.append(kwargs)
        parameters = kwargs.get("extra_parameters") or {}
        if parameters.get("breach_observations") is True:
            observations = [
                {
                    "language": "python",
                    "id": f"{PLACED}::test_{attack_id}",
                    "status": "passed",
                    "line": f"{PLACED}::test_{attack_id}",
                }
                for attack_id in attack_ids
            ]
            return BuildVerifyOutcome(
                "success",
                build=None,
                verify=RunnerResult(
                    role="verify",
                    runner="test.runner",
                    returncode=0,
                    values={"returncode": 0.0},
                    raw_output=json.dumps(
                        {"test_observations": observations}
                    ).encode(),
                    stderr=b"",
                    duration_s=0.0,
                ),
            )
        if len(calls) in fail_plays:
            return BuildVerifyOutcome(
                "verify_failed",
                build=None,
                verify=RunnerResult(
                    role="verify",
                    runner="test.runner",
                    returncode=1,
                    values={},
                    raw_output=(
                        failure_output
                        if failure_output is not None
                        else (
                            f"FAILED {PLACED}::test_alpha_probe\n"
                            f"FAILED {PLACED}::test_beta_probe\n"
                        ).encode()
                    ),
                    stderr=b"",
                    duration_s=0.0,
                ),
            )
        return BuildVerifyOutcome("success", build=None, verify=None)

    from crucible.workflows import _build_verify

    monkeypatch.setattr(
        _build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )
    return calls


def _record_assembly(monkeypatch) -> dict[str, list]:
    """Record what the tier hands the library and the blocks it renders."""

    record: dict[str, list] = {
        "implement": [], "feedback": [], "authority_block": [],
    }
    original_implement = tier_workflow.implement
    original_feedback = tier_workflow._build_review_feedback_text
    original_block = tier_workflow._review_conflict_runtime_block

    def _implement(*args, **kwargs):
        record["implement"].append(args[:3])
        return original_implement(*args, **kwargs)

    def _feedback(*args, **kwargs):
        text = original_feedback(*args, **kwargs)
        record["feedback"].append(text)
        return text

    def _block(*args, **kwargs):
        text = original_block(*args, **kwargs)
        record["authority_block"].append(text)
        return text

    monkeypatch.setattr(tier_workflow, "implement", _implement)
    monkeypatch.setattr(tier_workflow, "_build_review_feedback_text", _feedback)
    monkeypatch.setattr(
        tier_workflow, "_review_conflict_runtime_block", _block,
    )
    return record


def _summary(corpus: Corpus) -> dict:
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    return json.loads((run / "summary.json").read_text())


@dataclasses.dataclass
class _Run:
    rc: int
    repo: Path
    corpus: Corpus
    tier: Tier
    slices: tuple[Slice, ...]
    backend: _ImplementerBackend
    record: dict[str, list]
    gates: list[dict]
    reviews: dict[str, int]


def _retry_run(
    tmp_path: Path,
    monkeypatch,
    *,
    ledger: list[dict] | None = None,
    extra: dict | None = None,
    status: str = "proceed",
    post_fix_classification: str = "success",
    defender_writes: tuple[str, ...] = ("a.py",),
    recorded_files: tuple[str, ...] | None = None,
    review_excerpt: str = "defender final",
    admitted_findings: int = 2,
    place_tests: bool = True,
    attack_phase: bool = True,
    plan_owns_breach_test: bool = False,
    fail_plays: tuple[int, ...] = (),
    authority=None,
    before_run=None,
) -> _Run:
    repo, corpus, tier, slice_ = _setup(
        tmp_path, plan_owns_breach_test=plan_owns_breach_test,
    )
    repair_scope = tuple(dict.fromkeys(
        path
        for tier_slice in tier.slices
        for path in (
            *tier_slice.directive.files_in_scope,
            *tier_slice.directive.creates_paths,
        )
    ))
    backend = _ImplementerBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    if attack_phase:
        _install_breach(
            monkeypatch,
            repo,
            corpus,
            ledger=(
                ledger
                if ledger is not None
                else [_passed("alpha_probe"), _passed("beta_probe")]
            ),
            extra=extra,
            status=status,
            post_fix_classification=post_fix_classification,
            repair_scope=repair_scope,
            defender_writes=defender_writes,
            recorded_files=recorded_files,
            admitted_findings=admitted_findings,
            place_tests=place_tests,
        )
    gates = _install_gates(
        monkeypatch,
        attack_ids=("alpha_probe", "beta_probe"),
        fail_plays=fail_plays,
    )
    reviews = _install_reviews(
        monkeypatch, corpus, authority=authority, excerpt=review_excerpt,
    )
    record = _record_assembly(monkeypatch)
    if before_run is not None:
        before_run(repo, corpus, backend, gates)
    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
        breach_policy=(
            None if attack_phase else BreachPolicy(enabled=False)
        ),
    )
    return _Run(
        rc, repo, corpus, tier, (slice_,), backend, record, gates, reviews,
    )


def _today_retry_intent(run: _Run, slice_: Slice, index: int) -> str:
    """The retry intent the unchanged assembly builds, block by block."""

    return (
        slice_.directive.intent
        + tier_workflow._REVIEW_FEEDBACK_BLOCK.format(attempt=1)
        + run.record["feedback"][index]
        + tier_workflow._EXISTING_TEST_IDENTITY_BLOCK
    )


def _assert_request(run: _Run, call: int, intent: str) -> None:
    """The recorded request is the library's rendering of exactly ``intent``."""

    spec, slice_id, directive = run.record["implement"][call]
    assert directive.intent == intent
    assert run.backend.requests[call] == _build_implementer_prompt(
        spec, slice_id, dataclasses.replace(directive, intent=intent),
    )


_TWO_PASSED = [_passed("alpha_probe"), _passed("beta_probe")]
_WITH_SKIPPED = [
    _passed("alpha_probe"),
    _passed("beta_probe"),
    _unobserved_row("gamma_skip"),
]
_SKIPPED_EXTRA = {
    "admitted_not_observed": [_unobserved_record("gamma_skip")],
    "admitted_not_observed_count": 1,
    "adversarial_observation": "partially_observed",
    "stripped_admitted_not_observed_tests": 1,
    "all_admitted_not_observed": True,
}


def _triggered_run(tmp_path, monkeypatch, **changes) -> _Run:
    return _retry_run(
        tmp_path,
        monkeypatch,
        ledger=list(_WITH_SKIPPED),
        extra=dict(_SKIPPED_EXTRA),
        admitted_findings=3,
        **changes,
    )


# ----------------------------------------------------------------------
# (a) the triggered review-feedback retry
# ----------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_triggered_retry_request_carries_the_facts_once(
    tmp_path, monkeypatch,
):
    run = _triggered_run(tmp_path, monkeypatch)

    assert len(run.backend.requests) == 1
    request = run.backend.requests[0]
    assert request.count(HEADING) == 1
    expected = _judged_text(2, (PLACED,))
    slice_ = run.slices[0]
    _assert_request(run, 0, _today_retry_intent(run, slice_, 0) + expected)
    # The count is the admitted ids the post-fix gate observed passing (2),
    # not the round's admitted findings (3).
    assert "gate observed 2 of them passing" in request
    assert "observed 3 of" not in request
    assert request.count(f"- {PLACED}\n") == 1
    assert request.count(FINAL_GATE_SENTENCE) == 1
    # With the text taken out, the request is the unchanged assembly's: the
    # library strips the intent, so the text ends up right after the last
    # block appended today, with that block's own final newline before it.
    spec, slice_id, directive = run.record["implement"][0]
    assert request.count("\n" + expected.rstrip("\n")) == 1
    assert request.replace(
        "\n" + expected.rstrip("\n"), "", 1,
    ) == _build_implementer_prompt(
        spec,
        slice_id,
        dataclasses.replace(
            directive, intent=_today_retry_intent(run, slice_, 0),
        ),
    )
    assert run.rc == 0
    assert _summary(run.corpus)["phase_5_breach_obligation_reproof"][
        "attack_ids"
    ] == ["alpha_probe", "beta_probe"]


@pytest.mark.timeout(300)
def test_a_repair_role_that_wrote_nothing_gets_the_text_without_a_claim(
    tmp_path, monkeypatch,
):
    """The attack phase's repair role writes nothing before its gate and
    Judge pass; the slice's file differs from HEAD by the slice's own earlier
    write, so the cumulative list names it and the text is sent, with no
    sentence about a repair step."""

    run = _retry_run(
        tmp_path,
        monkeypatch,
        defender_writes=(),
        review_excerpt="initial implementation",
    )

    assert len(run.backend.requests) == 1
    request = run.backend.requests[0]
    assert request.count(OLD_REPAIR_CLAUSE) == 0
    assert request.count(HEADING) == 1
    assert request.count(GATE_AND_JUDGE_SENTENCE) == 1
    _assert_request(
        run,
        0,
        _today_retry_intent(run, run.slices[0], 0)
        + _judged_text(2, (PLACED,)),
    )


# ----------------------------------------------------------------------
# (b) untriggered: one conjunct broken at a time, byte-identical requests
# ----------------------------------------------------------------------


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "changes",
    [
        {"ledger": [
            {"attack_id": "alpha_probe", "post_fix": {"status": "failed"}},
        ]},
        {"post_fix_classification": "verify_failed"},
        {"status": "no_attacks"},
        {"recorded_files": ("elsewhere.py",)},
        {"recorded_files": ()},
        {"attack_phase": False},
    ],
    ids=[
        "no_admitted_attack_passed",
        "post_fix_gate_not_green",
        "judge_did_not_pass",
        "list_names_no_path_of_the_write_scope",
        "list_is_empty",
        "no_attack_phase",
    ],
)
def test_untriggered_retry_request_is_the_unchanged_assembly(
    tmp_path, monkeypatch, changes,
):
    """The amended trigger: with the request's write scope naming no path of
    the accepting round's list (or any other fact missing), the request is
    the unchanged assembly."""

    run = _retry_run(tmp_path, monkeypatch, **changes)

    assert len(run.backend.requests) == 1
    _assert_request(run, 0, _today_retry_intent(run, run.slices[0], 0))
    assert HEADING not in run.backend.requests[0]
    assert "gate observed" not in run.backend.requests[0]


def _helper_record(**changes) -> dict:
    record = {
        "exit_code": 0,
        "status": "proceed",
        "rounds": [{
            "defender_files_modified": ["src/core.py"],
            "post_fix_classification": "success",
        }],
        "cost_reconciliation": {"accounting_debt": []},
    }
    record.update(changes)
    return record


def _helper(tmp_path, record=None, **changes):
    arguments = {
        "admitted_attack_ids": ("alpha_probe",),
        "tier_accounting_debt": False,
        "write_scope": ("src/core.py",),
        "cwd": str(tmp_path),
        "attack_test_paths": (),
    }
    arguments.update(changes)
    return tier_workflow._judged_repair_appendix(
        _helper_record() if record is None else record, **arguments,
    )


def test_trigger_helper_refuses_every_broken_conjunct(tmp_path):
    """Each case breaks one conjunct. An accounting debt cannot reach the
    real retry without an admitted bound (the tier halts after the attack
    phase, or paid work ends), so both kinds of debt are shown here."""

    assert _helper(tmp_path) == _judged_text(1, ())
    cases = [
        (None, {"admitted_attack_ids": ()}),
        (_helper_record(exit_code=3), {}),
        (_helper_record(exit_code=None), {}),
        (_helper_record(rounds=[{
            "defender_files_modified": ["src/core.py"],
            "post_fix_classification": "build_failed",
        }]), {}),
        (_helper_record(rounds=[{
            "defender_files_modified": ["src/core.py"],
        }]), {}),
        (_helper_record(status="no_attacks"), {}),
        (_helper_record(status="incomplete"), {}),
        (_helper_record(
            cost_reconciliation={"accounting_debt": ["cost_complete"]},
        ), {}),
        (_helper_record(cost_reconciliation={}), {}),
        (None, {"tier_accounting_debt": True}),
        (None, {"write_scope": ("src/other.py",)}),
        (_helper_record(rounds=[]), {}),
        (_helper_record(rounds=[
            {
                "defender_files_modified": ["src/core.py"],
                "post_fix_classification": "success",
            },
            {
                "defender_files_modified": ["src/other.py"],
                "post_fix_classification": "success",
            },
        ]), {}),
    ]
    for record, changes in cases:
        assert _helper(tmp_path, record, **changes) is None
    assert tier_workflow._judged_repair_appendix(
        None,
        admitted_attack_ids=("alpha_probe",),
        tier_accounting_debt=False,
        write_scope=("src/core.py",),
        cwd=str(tmp_path),
        attack_test_paths=(),
    ) is None
    assert tier_workflow._judged_repair_appendix(
        {"status": "skipped_empty_union_diff"},
        admitted_attack_ids=("alpha_probe",),
        tier_accounting_debt=False,
        write_scope=("src/core.py",),
        cwd=str(tmp_path),
        attack_test_paths=(),
    ) is None


def test_a_phase_of_two_rounds_is_described_round_by_round(tmp_path):
    """Round one's Judge revised, round two's Judge passed. Each round's
    ledger holds only that round's admitted attacks; the in-scope repair and
    the passing Judge belong to the last round only."""

    record = _helper_record(rounds=[
        {
            "defender_files_modified": ["src/other.py"],
            "post_fix_classification": "success",
            "attack_ledger": [_passed("alpha_probe")],
        },
        {
            "defender_files_modified": ["src/core.py"],
            "post_fix_classification": "success",
            "attack_ledger": [_passed("beta_probe")],
        },
    ])
    admitted = tier_workflow._admitted_breach_attack_ids(record)
    assert admitted == ("alpha_probe", "beta_probe")

    text = _helper(tmp_path, record, admitted_attack_ids=admitted)

    assert text == _judged_text(2, ())
    assert text.count("post-fix gate observed 2 of them passing.") == 1
    assert text.count(GATE_AND_JUDGE_SENTENCE) == 1
    assert "repair" not in text.lower()
    assert OLD_REPAIR_CLAUSE not in text


def test_a_round_with_no_repair_step_is_counted_without_a_repair_claim(
    tmp_path,
):
    """Round one's attack passed before any fix, so that round took no
    repair step (its Defender was not required and changed no file); its
    post-fix gate still observed the attack passing and its Judge revised.
    Round two's in-scope repair then passed. Both attacks are counted once,
    and no sentence ties a counted attack to a repair step of its own."""

    record = _helper_record(rounds=[
        {
            "defender_files_modified": [],
            "post_fix_classification": "success",
            "attack_ledger": [_passed("alpha_probe")],
        },
        {
            "defender_files_modified": ["src/core.py"],
            "post_fix_classification": "success",
            "attack_ledger": [_passed("beta_probe")],
        },
    ])
    admitted = tier_workflow._admitted_breach_attack_ids(record)
    assert admitted == ("alpha_probe", "beta_probe")

    text = _helper(tmp_path, record, admitted_attack_ids=admitted)

    assert text == _judged_text(2, ())
    assert text.count("observed 2 of them passing") == 1
    assert text.count(HEADING) == 1
    assert "each after" not in text
    assert "repair" not in text.lower()
    assert "the round that admitted it" not in text


def test_a_last_repair_step_that_wrote_nothing_gets_no_repair_claim(
    tmp_path,
):
    """The last round's repair role ran and wrote nothing, its post-fix gate
    was green and its Judge passed. Its cumulative list still names the
    slice's file, which an earlier write left different from HEAD, so the
    text is sent; it states the gate and judge facts and no repair claim."""

    record = _helper_record(rounds=[{
        "defender_files_modified": ["src/core.py"],
        "post_fix_classification": "success",
        "attack_ledger": [_passed("alpha_probe")],
    }])

    text = _helper(tmp_path, record)

    assert text == _judged_text(1, ())
    assert text.count(GATE_AND_JUDGE_SENTENCE) == 1
    assert text.count(FINAL_GATE_SENTENCE) == 1
    assert "repair" not in text.lower()
    assert OLD_REPAIR_CLAUSE not in text


def test_the_scope_and_the_list_are_compared_as_the_same_strings(tmp_path):
    """The list holds Git's repository-relative file paths; the write scope
    holds the plan's strings. A scope entry in another form (a directory
    root, a leading ``./``, a backslash) names no listed path, so the text is
    not sent and the request stays as before."""

    for scope in (
        ("src/",),
        ("src",),
        ("./src/core.py",),
        ("src\\core.py",),
        ("SRC/core.py",),
    ):
        assert _helper(tmp_path, write_scope=scope) is None
    assert _helper(tmp_path, write_scope=("src/core.py",)) == (
        _judged_text(1, ())
    )


# ----------------------------------------------------------------------
# (c) the reconciliation, triggered and untriggered
# ----------------------------------------------------------------------


_CLAUSE = "Remove PublicSymbol from the public export."


def _reconciliation_run(
    tmp_path: Path, monkeypatch, *, recorded_files=None,
) -> _Run:
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        intent=f"Change conversion behavior. {_CLAUSE} Preserve behavior.",
    )
    _install_breach(
        monkeypatch,
        repo,
        corpus,
        ledger=list(_TWO_PASSED),
        repair_scope=("a.py",),
        recorded_files=recorded_files,
    )
    backend = _ImplementerBackend(
        repo,
        writes=(
            "value = 'retry removed PublicSymbol'\n",
            "value = 'initial implementation'\n",
        ),
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    rubric_calls = {"diff_scope": 0, "tier_completeness": 0}
    gate_excerpt = "ImportError: PublicSymbol is required"

    def _review(artifact, rubric, **kwargs):  # noqa: ARG001
        if rubric.name == "review_conflict_authority":
            packet = json.loads(artifact.decode("utf-8"))["packet"]
            assert packet["gate_rejections"][0]["diagnostic"][
                "stdout"
            ] == gate_excerpt
            return _verdict(corpus, rubric.name, artifact, "pass", (
                Finding(
                    id="review_conflict_000",
                    severity="Low",
                    category="actionable",
                    evidence=(Evidence(
                        source_id="artifact",
                        kind="review_finding",
                        location="finding:review_conflict_000",
                        excerpt="defender final",
                    ),),
                    suggested_action=None,
                    source="llm",
                    criterion_id="review_conflict_authority",
                    confidence=0.99,
                    disposition="addressed",
                ),
                Finding(
                    id="review_conflict_001",
                    severity="Low",
                    category="verification_conflict",
                    evidence=(
                        Evidence(
                            source_id="artifact",
                            kind="review_finding",
                            location="finding:review_conflict_001",
                            excerpt=_CLAUSE,
                        ),
                        Evidence(
                            source_id="artifact",
                            kind="slice_directive",
                            location="slice:plan_slice",
                            excerpt=_CLAUSE,
                        ),
                        Evidence(
                            source_id="artifact",
                            kind="gate_diagnostic",
                            location="gate:0",
                            excerpt=gate_excerpt,
                        ),
                    ),
                    suggested_action=None,
                    source="llm",
                    criterion_id="review_conflict_authority",
                    confidence=0.99,
                    disposition="dismissed",
                ),
            ))
        rubric_calls[rubric.name] += 1
        if rubric_calls[rubric.name] > 1:
            return _verdict(corpus, rubric.name, artifact, "pass", ())
        if rubric.name == "diff_scope":
            finding = Finding(
                id="defender-drift",
                severity="Medium",
                category="incidental_change",
                evidence=(Evidence(
                    source_id="artifact",
                    kind="diff_change",
                    location="a.py",
                    excerpt="defender final",
                ),),
                suggested_action=FINDING_SENTINEL,
                source="llm",
                criterion_id="incidental_changes",
                confidence=0.99,
                disposition="confirmed",
            )
        else:
            finding = Finding(
                id="remove-public-symbol",
                severity="Medium",
                category="partial_delivery",
                evidence=(Evidence(
                    source_id="artifact",
                    kind="slice_directive",
                    location="plan_slice",
                    excerpt=_CLAUSE,
                ),),
                suggested_action=FINDING_SENTINEL,
                source="llm",
                criterion_id="slice_delivery",
                confidence=0.99,
                disposition="confirmed",
            )
        return _verdict(
            corpus, rubric.name, artifact, "revise", (finding,),
            reasoning=FINDING_SENTINEL,
        )

    monkeypatch.setattr(tier_workflow, "review", _review)
    # The retry's gate play fails with the excerpt the authority binds.
    gates = _install_gates(
        monkeypatch,
        attack_ids=("alpha_probe", "beta_probe"),
        fail_plays=(1,),
        failure_output=gate_excerpt.encode(),
    )
    record = _record_assembly(monkeypatch)
    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("diff_scope", "tier_completeness"),
            retry_budget=1,
        ),
    )
    return _Run(
        rc, repo, corpus, tier, (slice_,), backend, record, gates,
        rubric_calls,
    )


def _today_reconciliation_intent(run: _Run) -> str:
    return (
        run.slices[0].directive.intent
        + run.record["authority_block"][0]
        + tier_workflow._REVIEW_FEEDBACK_BLOCK.format(
            attempt="conflict-reconciliation",
        )
        + run.record["feedback"][1]
        + tier_workflow._EXISTING_TEST_IDENTITY_BLOCK
    )


@pytest.mark.timeout(300)
def test_triggered_reconciliation_request_carries_the_facts_once(
    tmp_path, monkeypatch,
):
    run = _reconciliation_run(tmp_path, monkeypatch)

    assert len(run.backend.requests) == 2
    assert len(run.record["authority_block"]) == 1
    reconciliation = run.backend.requests[1]
    assert reconciliation.count(HEADING) == 1
    expected = _judged_text(2, (PLACED,))
    _assert_request(run, 1, _today_reconciliation_intent(run) + expected)
    assert reconciliation.count("gate observed 2 of them passing") == 1
    assert reconciliation.count(f"- {PLACED}\n") == 1
    assert reconciliation.count(FINAL_GATE_SENTENCE) == 1
    # The retry before it was triggered too and carries the text once.
    _assert_request(
        run, 0, _today_retry_intent(run, run.slices[0], 0) + expected,
    )
    assert _summary(run.corpus)["phase_4_review_conflict_authority"][
        "status"
    ] != "adjudicating"


@pytest.mark.timeout(300)
def test_untriggered_reconciliation_request_is_the_unchanged_assembly(
    tmp_path, monkeypatch,
):
    run = _reconciliation_run(
        tmp_path, monkeypatch, recorded_files=("elsewhere.py",),
    )

    assert len(run.backend.requests) == 2
    assert len(run.record["authority_block"]) == 1
    _assert_request(run, 0, _today_retry_intent(run, run.slices[0], 0))
    _assert_request(run, 1, _today_reconciliation_intent(run))
    for request in run.backend.requests:
        assert HEADING not in request
        assert FINAL_GATE_SENTENCE not in request


# ----------------------------------------------------------------------
# (d) two slices: the cumulative list names both scopes
# ----------------------------------------------------------------------


def _setup_two_slices(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "tier-binding@example.invalid")
    _git(repo, "config", "user.name", "Tier Binding")
    (repo / "a.py").write_text("value = 'base'\n")
    (repo / "b.py").write_text("other = 'base'\n")
    _git(repo, "add", "a.py", "b.py")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    slices = tuple(
        Slice(
            id=slice_id,
            directive=ImplementationDirective(
                slice_id=slice_id,
                intent=f"update {path}",
                files_in_scope=(path,),
                creates_paths=(),
                verify_mode="skip",
                blast_radius={"max_files": 1, "languages": ["python"]},
            ),
        )
        for slice_id, path in (("plan_slice", "a.py"), ("side_slice", "b.py"))
    )
    tier = Tier(tier_id="t0", slices=slices, depends_on=())
    spec = Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier-judged-repair",
            repo_url="https://example.invalid/tier-judged-repair.git",
            base_commit=base,
            branch=None,
            submodule_path=None,
            runners={"verify": "crucible.common.runners.polyglot"},
        ),
        execution=None,
        intent="state judged repair facts",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        tier_dag=TierDAG(tiers=(tier,)),
    )
    spec_dir = tmp_path / "corpus" / "spec"
    spec_dir.mkdir(parents=True)
    corpus = Corpus(spec_dir)
    corpus.put_spec(spec)
    (repo / "a.py").write_text("value = 'initial implementation'\n")
    (repo / "b.py").write_text("other = 'initial implementation'\n")
    seeded = []
    for slice_ in slices:
        diff, files, captured_base = capture_workspace_delta(
            cwd=str(repo), path_scope=slice_.directive.files_in_scope,
        )
        initial = Implementation(
            slice_id=slice_.id,
            base_commit=captured_base,
            result_commit=None,
            diff_ref=corpus.put_artifact(
                diff, kind="diffs", name_hint=f"{slice_.id}.diff",
            ),
            transcript_ref=corpus.put_artifact(
                b"[]", kind="transcripts", name_hint=f"{slice_.id}.json",
            ),
            files_modified=files,
            classification="success",
            execution=exec_ctx_now("test"),
            scope_escapes=(),
            artifacts={},
        )
        seeded.append(_partition.attach_resume_identity(
            corpus,
            spec,
            tier,
            slice_,
            initial,
            tool_authority_digest=_tool_authority_for(repo, tier, slice_.id),
        ))
    corpus.commit(implementations=tuple(seeded))
    return repo, corpus, tier, slices


@pytest.mark.timeout(300)
def test_two_slices_both_get_the_text_without_a_repair_claim(
    tmp_path, monkeypatch,
):
    """The repair role wrote only ``a.py``; its cumulative list over both
    slices' scopes also names ``b.py``, which the side slice left different
    from HEAD. Under the amended trigger both requests carry the same text,
    and neither says which step changed which file."""

    repo, corpus, tier, slices = _setup_two_slices(tmp_path)
    backend = _ImplementerBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_breach(
        monkeypatch,
        repo,
        corpus,
        ledger=list(_TWO_PASSED),
        repair_scope=("a.py", "b.py"),
        defender_writes=("a.py",),
    )
    _install_gates(monkeypatch, attack_ids=("alpha_probe", "beta_probe"))
    # A finding that names no path re-implements every writable slice.
    _install_reviews(monkeypatch, corpus, location="the reviewed change")
    record = _record_assembly(monkeypatch)
    _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    )
    run = _Run(0, repo, corpus, tier, slices, backend, record, [], {})

    assert [call[1] for call in record["implement"]] == [
        "plan_slice", "side_slice",
    ]
    assert len(backend.requests) == 2
    side_request = backend.requests[1]
    # The side slice's file was never written by the repair role: no clause
    # may tell it otherwise.
    assert side_request.count(OLD_REPAIR_CLAUSE) == 0
    assert side_request.count(HEADING) == 1
    assert backend.requests[0].count(HEADING) == 1
    for index, slice_ in enumerate(slices):
        _assert_request(
            run,
            index,
            _today_retry_intent(run, slice_, 0) + _judged_text(2, (PLACED,)),
        )


# ----------------------------------------------------------------------
# (e) no other call, and exactly two call sites
# ----------------------------------------------------------------------


def _wrapper_calls() -> list[ast.Call]:
    tree = ast.parse(Path(tier_workflow.__file__).read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_invoke_implementer_with_terminal_capture"
    ]


def _phase(call: ast.Call) -> object:
    for keyword in call.keywords:
        if keyword.arg == "phase":
            if isinstance(keyword.value, ast.Constant):
                return keyword.value.value
            return ast.unparse(keyword.value)
    return None


def test_the_text_is_passed_at_exactly_the_two_review_sites():
    passing = [
        call
        for call in _wrapper_calls()
        if any(
            keyword.arg == "judged_repair_appendix"
            for keyword in call.keywords
        )
    ]
    assert sorted(_phase(call) for call in passing) == [
        "review_conflict_reconciliation_implementer",
        "review_retry_implementer",
    ]
    assert len(passing) == 2


@pytest.mark.timeout(300)
def test_the_triggered_run_sends_the_text_to_no_other_call(
    tmp_path, monkeypatch,
):
    run = _triggered_run(tmp_path, monkeypatch)

    phases = [
        _phase(call)
        for call in _wrapper_calls()
    ]
    assert "review_retry_implementer" in phases
    # The script reaches one implementer call, the retry; every request the
    # backend saw is accounted for and only the retry holds the heading.
    assert len(run.backend.requests) == len(run.record["implement"]) == 1
    assert sum(HEADING in request for request in run.backend.requests) == 1


# ----------------------------------------------------------------------
# (f) decisions unchanged when the retry breaks the attack tests
# ----------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_a_retry_that_breaks_the_attack_tests_is_decided_as_before(
    tmp_path, monkeypatch,
):
    authority_inputs: list[dict] = []
    original = tier_workflow._build_review_conflict_authority_artifact

    def _authority_artifact(**kwargs):
        authority_inputs.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(
        tier_workflow,
        "_build_review_conflict_authority_artifact",
        _authority_artifact,
    )
    authority_calls: list[bytes] = []

    def _refused(artifact, rubric):
        authority_calls.append(artifact)
        return _verdict(
            tier_workflow_corpus[0], rubric.name, artifact, "pass", (),
        )

    tier_workflow_corpus: list[Corpus] = []

    def _before(repo, corpus, backend, gates):  # noqa: ARG001
        tier_workflow_corpus.append(corpus)

    run = _triggered_run(
        tmp_path,
        monkeypatch,
        fail_plays=(1,),
        authority=_refused,
        before_run=_before,
    )

    summary = _summary(run.corpus)
    assert run.rc != 0
    assert summary["status"] == "review_failed"
    assert len(run.gates) == 1
    assert len(run.backend.requests) == 1
    assert run.reviews == {
        "tier_completeness": 1, "review_conflict_authority": 1,
    }
    assert len(authority_calls) == 1
    assert len(authority_inputs) == 1
    packet_input = authority_inputs[0]
    assert len(packet_input["retry_diffs"]) == 1
    assert b"review retry" in packet_input["retry_diffs"][0]
    assert b"defender final" in packet_input["candidate_diff"]
    assert len(packet_input["gate_rejections"]) == 1
    assert HEADING.encode() not in authority_calls[0]
    assert summary["phase_4_review_conflict_authority"][
        "gate_rejection_count"
    ] == 1
    assert summary["phase_4_review_conflict_authority"]["status"] != (
        "admitted"
    )
    assert (run.repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    assert not (run.repo / PLACED).exists()


# ----------------------------------------------------------------------
# (g) only program values
# ----------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_only_program_values_enter_any_request(tmp_path, monkeypatch):
    run = _triggered_run(tmp_path, monkeypatch)

    assert len(run.backend.requests) == 1
    for request in run.backend.requests:
        for sentinel in SENTINELS:
            assert sentinel not in request
    _spec, _slice_id, directive = run.record["implement"][0]
    text = directive.intent[
        len(_today_retry_intent(run, run.slices[0], 0)):
    ]
    assert text == _judged_text(2, (PLACED,))


# ----------------------------------------------------------------------
# (h) plan directive and identity unchanged; (i) constants; (j) scope
# ----------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_plan_directive_and_resume_identity_are_unchanged(
    tmp_path, monkeypatch,
):
    run = _triggered_run(tmp_path, monkeypatch)

    assert run.rc == 0
    slice_ = run.slices[0]
    latest = run.corpus.latest_spec()
    (latest_tier,) = latest.tier_dag.tiers
    assert latest_tier.slices[0].directive == slice_.directive
    _spec, _slice_id, directive = run.record["implement"][0]
    for field in dataclasses.fields(directive):
        if field.name != "intent":
            assert getattr(directive, field.name) == getattr(
                slice_.directive, field.name,
            )
    assert directive.intent.startswith(
        slice_.directive.intent
        + tier_workflow._REVIEW_FEEDBACK_BLOCK.format(attempt=1)
    )
    _landed, pending = _partition.partition_for_resume(
        run.corpus, run.tier, spec=latest,
    )
    assert pending == ()


def test_review_budgets_and_site_arguments_are_unchanged():
    from assay.primitives.review import MAX_CHUNK_RESPONSE_RETRY_BUDGET

    assert ReviewPolicy().retry_budget == 0
    assert MAX_CHUNK_RESPONSE_RETRY_BUDGET == 8
    assert tier_workflow._DEFAULT_TIER_RESPONSE_RETRY_BUDGET == 8
    by_phase = {_phase(call): call for call in _wrapper_calls()}
    for phase in (
        "review_retry_implementer",
        "review_conflict_reconciliation_implementer",
    ):
        call = by_phase[phase]
        keywords = {
            keyword.arg: ast.unparse(keyword.value)
            for keyword in call.keywords
            if keyword.arg != "judged_repair_appendix"
        }
        assert keywords["max_turns"] == "args.max_turns"
        assert keywords["budget_usd"] == "costs.remaining()"
        assert keywords["path_scope"] == "ctx.write_scope"
        assert keywords["prompt_toolset"] == "implementer_profile"
        assert set(keywords) == {
            "slice_", "directive", "active_backend", "journal",
            "max_turns", "budget_usd", "prompt_toolset", "path_scope",
            "phase", "authoring_finalization",
        } | (
            {"read_limit_write_turn_records"}
            if phase == "review_retry_implementer"
            else set()
        )
        appendix = [
            ast.unparse(keyword.value)
            for keyword in call.keywords
            if keyword.arg == "judged_repair_appendix"
        ]
        assert appendix == [
            "_judged_repair_appendix(summary.get('phase_3_breach'), "
            "admitted_attack_ids=admitted_breach_attack_ids, "
            "tier_accounting_debt=_costs_have_accounting_debt(costs), "
            "write_scope=ctx.write_scope, cwd=cwd, "
            "attack_test_paths=breach_test_relatives)"
        ]


@pytest.mark.timeout(300)
def test_a_plan_owned_attack_file_keeps_the_retry_scope_of_the_plan(
    tmp_path, monkeypatch,
):
    run = _retry_run(tmp_path, monkeypatch, plan_owns_breach_test=True)

    assert len(run.record["implement"]) == 1
    _spec, _slice_id, directive = run.record["implement"][0]
    assert PLACED in run.slices[0].directive.creates_paths
    assert directive.files_in_scope == run.slices[0].directive.files_in_scope
    assert directive.creates_paths == run.slices[0].directive.creates_paths


# ----------------------------------------------------------------------
# (k) present paths only; (l) bounds; (m) the check writes nothing;
# (n) the final-gate sentence
# ----------------------------------------------------------------------


def test_only_present_listed_paths_are_named_in_list_order(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_first_probe.py").write_text("x = 1\n")
    (tmp_path / "tests" / "test_third_probe.py").write_text("x = 3\n")
    (tmp_path / "tests" / "test_dir_probe.py").mkdir()
    listed = (
        "tests/test_third_probe.py",
        "tests/test_second_probe.py",
        "tests/test_dir_probe.py",
        "tests/test_first_probe.py",
        "tests/test_third_probe.py",
    )
    text = _helper(tmp_path, attack_test_paths=listed)
    assert text == _judged_text(
        1, ("tests/test_third_probe.py", "tests/test_first_probe.py"),
    )
    assert "test_second_probe" not in text
    assert "test_dir_probe" not in text
    none_present = _helper(
        tmp_path, attack_test_paths=("tests/test_second_probe.py",),
    )
    assert none_present == _judged_text(1, ())
    assert PATH_SENTENCE not in none_present
    assert "\n- " not in none_present
    for word in ("absent", "missing", "not present", "no attack test"):
        assert word not in none_present.lower()


@pytest.mark.timeout(300)
def test_no_placed_file_present_gives_no_path_line(tmp_path, monkeypatch):
    run = _retry_run(tmp_path, monkeypatch, place_tests=False)

    assert len(run.backend.requests) == 1
    request = run.backend.requests[0]
    assert request.count(HEADING) == 1
    assert request.count("gate observed 2 of them passing") == 1
    assert request.count(FINAL_GATE_SENTENCE) == 1
    assert PATH_SENTENCE not in request
    assert PLACED not in request
    _assert_request(
        run,
        0,
        _today_retry_intent(run, run.slices[0], 0) + _judged_text(2, ()),
    )


@pytest.mark.timeout(300)
def test_the_text_stays_inside_its_bounds(tmp_path, monkeypatch):
    texts = [
        tier_workflow._JUDGED_REPAIR_INSTRUCTION,
        _helper(tmp_path),
    ]
    (tmp_path / "retry").mkdir()
    run = _triggered_run(tmp_path / "retry", monkeypatch)
    texts.append(run.record["implement"][0][2].intent[
        len(_today_retry_intent(run, run.slices[0], 0)):
    ])
    for text in texts:
        lowered = text.lower()
        for word in FORBIDDEN_WORDS:
            assert word not in lowered


@pytest.mark.timeout(300)
def test_the_existence_check_writes_and_calls_nothing(tmp_path, monkeypatch):
    observed: list[dict] = []
    original = tier_workflow._judged_repair_appendix
    state: dict = {}

    def _snapshot(root: Path) -> set:
        entries = set()
        for path in root.rglob("*"):
            info = path.lstat()
            entries.add((
                path.relative_to(root).as_posix(),
                info.st_size,
                info.st_mtime_ns,
            ))
        return entries

    def _checked(*args, **kwargs):
        repo, corpus, backend, gates = state["run"]
        before = (
            _snapshot(repo),
            _snapshot(corpus.spec_dir),
            len(backend.requests),
            len(gates),
        )
        text = original(*args, **kwargs)
        after = (
            _snapshot(repo),
            _snapshot(corpus.spec_dir),
            len(backend.requests),
            len(gates),
        )
        observed.append({"text": text, "equal": before == after})
        return text

    def _before(repo, corpus, backend, gates):
        state["run"] = (repo, corpus, backend, gates)
        monkeypatch.setattr(
            tier_workflow, "_judged_repair_appendix", _checked,
        )

    run = _triggered_run(tmp_path, monkeypatch, before_run=_before)

    assert len(run.backend.requests) == 1
    assert [item["equal"] for item in observed] == [True]
    assert observed[0]["text"] == _judged_text(2, (PLACED,))


def test_the_final_gate_sentence_is_in_the_constant_once():
    constant = tier_workflow._JUDGED_REPAIR_INSTRUCTION
    assert constant.count(FINAL_GATE_SENTENCE) == 1
    assert constant.count(HEADING) == 1
    assert constant.startswith("\n\n" + HEADING + "\n\n")


def test_no_file_in_the_working_tree_is_needed_for_the_check(tmp_path):
    missing = tmp_path / "absent-root"
    assert _helper(
        tmp_path,
        cwd=str(missing),
        attack_test_paths=("tests/test_first_probe.py",),
    ) == _judged_text(1, ())
    assert not missing.exists()
    assert os.listdir(tmp_path) == []
