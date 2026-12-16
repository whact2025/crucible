# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""An admitted attack on code the tier has not built, end to end.

One generated Rust file under the DeepSWE runner in a task container. The
child is driven through ``main`` with the scripted backend of the breach
tests; the locked preflight names the one generated target, and the gates
are deterministic stubs returning the runner's records, including the
compiler's JSON record of the absence probe. No Cargo, container or model
runs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from assay import (
    ImplementationDirective,
    Invocation,
    InvocationResult,
    Message,
    Slice,
    Tier,
    TierDAG,
)

from crucible.common.runners import absent_code as ac
from crucible.workflows import _attack_deferral
from crucible.workflows import breach as breach_mod
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

from .test_workflows_breach import (
    _authority_response,
    _blocked_implementation_result,
    _breach_run_files,
    _breaker_with_attacks,
    _contract_aware_build_verify_stub,
    _finding,
    _implementation_response,
    _patch_backend,
    _review_v2,
    _setup_corpus,
    _with_new_failures,
)
from .test_workflows_breach_block_reason import _reason_finding, _reason_response
from .test_workflows_breach_rust_packages import (
    _RustAuthorBackend,
    _in_container,
    _patch_rust_preflight,
    _record_tool_contexts,
)
from .test_workflows_breach_unobserved_flow import _judge_pass

DEEPSWE = "crucible.products.deepswe.runners.deepswe_dev_verify"
RUNNERS = {
    "build": "crucible.common.runners.polyglot",
    "verify": "crucible.common.runners.polyglot",
    "dev_verify": DEEPSWE,
}
FILE = "quill/tests/breach_round.rs"
AID = "intent_store_purge_entry"
SIB = "intent_store_reset_flag_boundary"
REQ = (
    "The store exposes purge_with_scope and a StoreHandle; purging one scope "
    "keeps every other scope."
)
SAFETY = "SAFETY: the entry points are not built in this tier"

ABSENT_NODE = (
    "// CRUCIBLE-ABSENT: StoreHandle, purge_with_scope\n"
    "#[test]\n"
    f"fn test_{AID}() {{\n"
    "    use quill::{purge_with_scope, StoreHandle};\n"
    "    assert!(purge_with_scope(&StoreHandle::open(), 1));\n"
    "}\n"
)
SIBLING_NODE = (
    "#[test]\n"
    f"fn test_{SIB}() {{\n"
    "    assert_eq!(quill::reset_flag(), 0);\n"
    "}\n"
)
ABSENT_FILE = ABSENT_NODE
ABSENT_AND_SIBLING = ABSENT_NODE + "\n" + SIBLING_NODE
SAFETY_FILE = (
    "// This tier has not built purge_with_scope or StoreHandle yet.\n"
    "#[test]\n"
    f'#[ignore = "{SAFETY}"]\n'
    f"fn test_{AID}() {{\n"
    "    panic!(\"not run\");\n"
    "}\n"
)
GENUINE_SAFETY_FILE = (
    "#[test]\n"
    '#[ignore = "SAFETY: would remove files outside the sandbox"]\n'
    f"fn test_{AID}() {{\n"
    "    panic!(\"not run\");\n"
    "}\n"
)
PLAIN_FILE = (
    "#[test]\n"
    f"fn test_{AID}() {{\n"
    "    assert_eq!(quill::purge(1), 0);\n"
    "}\n"
)
# The Judge rubric's bytes at the base of this change: not edited.
_RUBRIC_SHA256 = (
    "683a0eedc2384287ae854fc153202388f5609d88a8ca3ceee61b18530ace9fa5"
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _targets(root: Path) -> tuple[breach_mod._RustBreachTarget, ...]:
    return (breach_mod._RustBreachTarget(
        package="quill-pkg",
        test_file=root / FILE,
        test_file_rel=FILE,
        target="breach_round",
    ),)


def _entailment(ids: tuple[str, ...], requirement: str) -> str:
    return _review_v2(
        "pass",
        "Each complete oracle was checked against only its selected roots.",
        [
            {
                "id": attack_id,
                "criterion_id": "attack_entailment",
                "severity": "Low",
                "confidence": 0.99,
                "disposition": "addressed",
                "category": "entailed",
                "targets": [],
                "evidence": [
                    {
                        "source_id": "artifact",
                        "kind": "attack_oracle",
                        "location": f"attack:{attack_id}:oracle",
                        "excerpt": f"The {attack_id} invariant remains true.",
                    },
                    {
                        "source_id": "artifact",
                        "kind": "root_requirement",
                        "location": "requirement:source-fix:0",
                        "excerpt": requirement,
                    },
                ],
                "proposal": None,
                "attack_spec": None,
            }
            for attack_id in ids
        ],
        sources_reviewed=["artifact"],
    )


def _breaker_naming(*ids: str) -> str:
    """Attacks whose Breaker text names the absent items."""

    return _review_v2(
        "revise",
        "The current diff exposes executable boundary attacks.",
        [
            _finding(
                finding_id=aid,
                criterion_id="correctness",
                severity="High",
                disposition="confirmed",
                category="correctness",
                excerpt="+new",
                attack_spec={
                    "setup": "Construct a StoreHandle.",
                    "stimulus": "Call purge_with_scope on one scope.",
                    "oracle": f"The {aid} invariant remains true.",
                },
            )
            for aid in ids
        ],
        sources_reviewed=["artifact", "context:spec_intent"],
    )


def _admission(
    *ids: str, requirement: str = REQ, breaker: str | None = None,
) -> list[str]:
    return [
        breaker or _breaker_with_attacks(*ids),
        _authority_response(
            {aid: "compatible" for aid in ids},
            excerpt_overrides={aid: requirement for aid in ids},
        ),
        _entailment(ids, requirement),
    ]


def _authority_dag(requirement: str = REQ, *, two_tiers: bool = False) -> TierDAG:
    source = ImplementationDirective(
        slice_id="source-fix",
        intent="Apply the required behavior.",
        files_in_scope=("file",),
        creates_paths=(),
        verify_mode="tests",
        blast_radius={"max_files": 1},
        requirement_refs=(requirement,),
    )
    tiers = [Tier(
        tier_id="t0",
        slices=(Slice(id="source-fix", directive=source),),
        depends_on=(),
    )]
    if two_tiers:
        later = ImplementationDirective(
            slice_id="engine-fix",
            intent="Wire the store into the engine.",
            files_in_scope=("quill/engine.rs",),
            creates_paths=(),
            verify_mode="tests",
            blast_radius={"max_files": 1},
            requirement_refs=("the engine reads the store",),
        )
        tiers.append(Tier(
            tier_id="t1",
            slices=(Slice(id="engine-fix", directive=later),),
            depends_on=("t0",),
        ))
    return TierDAG(tiers=tuple(tiers))


def _authority_args(tmp_path: Path, dag: TierDAG) -> list[str]:
    encoded, digest = breach_mod.encode_breach_authority(
        tier_id="t0",
        issue_text="The store purges one scope.",
        slice_directives=(dag.tiers[0].slices[0].directive,),
    )
    path = tmp_path / "breach-authority.json"
    path.write_bytes(encoded)
    return [
        "--authority-file", str(path),
        "--authority-digest", digest,
        "--issue-text", "The store purges one scope.",
    ]


def _not_compiled(aid: str, *, first: bool = True) -> dict:
    tail = (
        f"{FILE}: error[E0432]: unresolved imports)"
        if first else f"{FILE} (compiler output in the record of test_{AID}))"
    )
    return {
        "language": "rust",
        "id": f"test_{aid}",
        "status": "runner_error",
        "line": (
            f"test_{aid} (canonical libtest node not discovered; generated "
            f"breach test file that did not compile: {tail}"
        ),
    }


def _rec(aid: str, status: str) -> dict:
    line = {
        "passed": f"test test_{aid} ... ok",
        "failed": f"test test_{aid} ... FAILED",
        "not_observed": f"test test_{aid} ... ignored, {SAFETY}",
    }[status]
    return {
        "language": "rust", "id": f"test_{aid}", "status": status, "line": line,
    }


def _diagnostics(*errors: tuple[str, str, int]) -> dict:
    lines = [
        json.dumps({
            "reason": "compiler-message",
            "message": {
                "level": "error",
                "message": message,
                "code": {"code": code},
                "spans": [{
                    "file_name": FILE,
                    "line_start": line,
                    "line_end": line,
                    "is_primary": True,
                }],
                "children": [],
            },
        })
        for code, message, line in errors
    ]
    lines.append(json.dumps({"reason": "build-finished", "success": False}))
    return ac.parse_cargo_json_diagnostics(
        "\n".join(lines), 101, test_file=FILE,
    )


PROVING = _diagnostics((
    "E0432",
    "unresolved imports `quill::purge_with_scope`, `quill::StoreHandle`",
    4,
))


def _gate(
    *records: dict,
    valid: bool = True,
    returncode: int = 0,
    classification: str = "success",
    diagnostics: dict | None = None,
    observation_failure: dict | None = None,
) -> BuildVerifyOutcome:
    values = {"dev_verify_structurally_valid": 1.0 if valid else 0.0}
    payload: dict = {
        "values": values,
        "raw_output": "\n".join(str(record["line"]) for record in records)
        or "test result: ok",
        "test_observations": list(records),
    }
    if diagnostics is not None:
        payload[ac.ABSENCE_DIAGNOSTICS_KEY] = diagnostics
    if observation_failure is not None:
        payload["breach_observation_failure"] = observation_failure
    return BuildVerifyOutcome(
        classification,
        build=None,
        verify=None,
        dev_verify=RunnerResult(
            role="dev_verify",
            runner=DEEPSWE,
            returncode=returncode,
            values=values,
            raw_output=json.dumps(payload).encode("utf-8"),
            stderr=b"",
            duration_s=0.01,
        ),
    )


def _compile_failure(*ids: str, diagnostics: dict | None = PROVING):
    return _gate(
        *(_not_compiled(aid, first=index == 0) for index, aid in enumerate(ids)),
        valid=False,
        returncode=101,
        classification="dev_verify_failed",
        diagnostics=diagnostics,
    )


def _failed(*records: dict) -> BuildVerifyOutcome:
    return _gate(*records, returncode=1, classification="dev_verify_failed")


def _channel_failure() -> BuildVerifyOutcome:
    return _gate(
        valid=False,
        returncode=101,
        classification="dev_verify_failed",
        observation_failure={
            "schema_version": "crucible.breach-observation-failure.v1",
            "kind": "channel",
            "detail": "cargo test discovery failed: error[E0425]",
        },
    )


class _Backend(_RustAuthorBackend):
    """Record the generated file at every Defender call; optionally end a
    Defender call BLOCKED."""

    def __init__(self, *args, blocked: bool = False, blocked_writes: bool = False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.defender_files: list[str | None] = []
        self.blocked = blocked
        self.blocked_writes = blocked_writes

    def invoke(self, invocation: Invocation) -> InvocationResult:
        defender = (
            "# BREACH DEFENDER — production fix" in invocation.user
            and "defender_terminal_report" not in invocation.user
        )
        if defender:
            path = Path.cwd() / FILE
            self.defender_files.append(
                path.read_text(encoding="utf-8") if path.exists() else None
            )
        if defender and self.blocked:
            self.calls.append(invocation)
            self._responses.pop(0)
            if self.blocked_writes:
                (Path.cwd() / "file").write_text("partial\n", encoding="utf-8")
            report = "BLOCKED: the store belongs in quill/engine.rs."
            return dataclasses.replace(
                _blocked_implementation_result(invocation),
                final_message=report,
                transcript=(
                    Message(role="user", content=invocation.user),
                    Message(role="assistant", content=report),
                ),
            )
        return super().invoke(invocation)


@dataclasses.dataclass
class _Round:
    corpus: object
    diff: Path
    argv: list[str]
    scripted: _Backend
    gates: list[dict]


def _patch_gates(monkeypatch, outcomes: list) -> list[dict]:
    """Serve outcomes in order; record each call's slice, extras and the
    generated file's text at that moment."""

    calls: list[dict] = []
    queue = list(outcomes)

    def _gate_call(*_args, **kwargs):
        path = Path.cwd() / FILE
        calls.append({
            "slice_id": kwargs.get("slice_id"),
            "extra": json.loads(json.dumps(dict(
                kwargs.get("extra_parameters") or {}
            ))),
            "file": path.read_text(encoding="utf-8") if path.exists() else None,
        })
        item = queue.pop(0)
        return item(kwargs) if callable(item) else item

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate_call),
    )
    return calls


def _setup(
    tmp_path: Path,
    monkeypatch,
    responses: list,
    *,
    writes: list[dict[str, str]],
    gates: list,
    requirement: str = REQ,
    authority: bool = True,
    two_tiers: bool = False,
    runners: dict | None = None,
    container: bool = True,
    blocked: bool = False,
    blocked_writes: bool = False,
) -> _Round:
    dag = _authority_dag(requirement, two_tiers=two_tiers)
    corpus, diff = _setup_corpus(
        tmp_path,
        intent="The store purges one scope.",
        tier_dag=dag if authority else None,
        runners=runners or RUNNERS,
    )
    argv = [
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *(_authority_args(tmp_path, dag) if authority else ()),
    ]
    _patch_rust_preflight(monkeypatch, _targets(tmp_path))
    if container:
        _in_container(monkeypatch)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _Backend(
        responses,
        author_writes=writes,
        contexts=contexts,
        mutate_production=True,
        blocked=blocked,
        blocked_writes=blocked_writes,
    )
    _patch_backend(monkeypatch, scripted)
    calls = _patch_gates(monkeypatch, gates)
    monkeypatch.chdir(tmp_path)
    return _Round(corpus, diff, argv, scripted, calls)


def _author_calls(scripted) -> list[str]:
    return [
        call.user for call in scripted.calls
        if "# BREACH TEST AUTHOR" in call.user
    ]


def _defender_calls(scripted) -> list[str]:
    return [
        call.user for call in scripted.calls
        if "# BREACH DEFENDER — production fix" in call.user
        and "defender_terminal_report" not in call.user
    ]


def _judge_calls(scripted) -> list[str]:
    return [
        call.user for call in scripted.calls
        if "technical judge evaluating" in call.system
    ]


def _statuses(events: list[dict]) -> list[str]:
    return [str(event.get("status")) for event in events if "status" in event]


def _event(events: list[dict], status: str) -> list[dict]:
    return [event for event in events if event.get("status") == status]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# The absence route
# ----------------------------------------------------------------------


def test_absence_row_is_failed_dispatches_the_defender_and_replays_frozen_bytes(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[
            _compile_failure(AID),
            _gate(),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    probe, held_out, post_fix, _final = run.gates
    assert probe["slice_id"] == "source-fix"
    assert probe["extra"]["breach_rust_absence_probe"] is True
    assert probe["extra"]["breach_rust_isolate_discovery"] is True
    assert probe["file"] == ABSENT_FILE
    # Every attack is held out: a plain suite play of the file without it.
    assert held_out["file"] == ""
    assert held_out["extra"]["breach_rust_held_out_suite"] is True
    for key in (
        "breach_observations", "breach_attack_ids", "breach_test_file",
        "breach_rust_absence_probe", "breach_rust_isolate_discovery",
    ):
        assert key not in held_out["extra"]
    # The Defender faces, and the post-fix play runs, the probed bytes.
    assert run.scripted.defender_files == [ABSENT_FILE]
    assert post_fix["file"] == ABSENT_FILE
    assert post_fix["extra"]["breach_attack_ids"] == [AID]
    assert post_fix["extra"]["breach_observations"] is True
    for key in ("breach_rust_absence_probe", "breach_rust_held_out_suite",
                "breach_rust_isolate_discovery"):
        assert key not in post_fix["extra"]
    (defender,) = _defender_calls(run.scripted)
    assert "## Attacks on code this tier has not built" in defender
    assert json.dumps([{
        "attack_id": AID, "names": ["StoreHandle", "purge_with_scope"],
        "test_file": FILE,
    }], sort_keys=True) in defender
    assert '"source": "absence_probe"' in defender
    (author,) = _author_calls(run.scripted)
    assert "## Attack on code this tier has not built (absence form)" in author

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    (record,) = round_summary["absent_code_attacks"]
    assert record == {
        "schema_version": "crucible.breach.absent-code.v1",
        "kind": "absent_code",
        "attack_id": AID,
        "test_id": f"test_{AID}",
        "lane": "rust",
        "test_file": FILE,
        "names": ["StoreHandle", "purge_with_scope"],
        "node_sha256": _sha(ABSENT_NODE),
        "node_chars": len(ABSENT_NODE),
        "file_sha256": _sha(ABSENT_FILE),
        "held_out_file_sha256": _sha(""),
        "probe_slice": "breach_r0_pre_fix",
        "probe_classification": "dev_verify_failed",
        "held_out_slice": "breach_r0_pre_fix_absent_held_out",
        "held_out_classification": "success",
        "diagnostics": [
            {"code": "E0432", "name": "StoreHandle", "line": 4},
            {"code": "E0432", "name": "purge_with_scope", "line": 4},
        ],
        "bound_requirements": [{
            "slice_id": "source-fix",
            "requirement_index": 0,
            "requirement_sha256": _sha(REQ),
        }],
    }
    ledger_row = round_summary["attack_ledger"][0]
    assert ledger_row["pre_fix"] == {
        "status": "failed",
        "evidence": {
            "source": "absence_probe",
            "phase": "pre_fix",
            "absent_code": record,
        },
    }
    assert ledger_row["post_fix"]["status"] == "passed"
    assert "admitted_not_observed" not in ledger_row
    assert "admitted_not_observed" not in summary
    # The suite observation of the round is the held-out play's.
    assert round_summary["pre_fix_classification"] == "success"
    assert summary["absent_code_attacks"] == [{
        "attack_id": AID, "round": 0,
        "names": ["StoreHandle", "purge_with_scope"], "test_file": FILE,
        "node_sha256": _sha(ABSENT_NODE), "post_fix_status": "passed",
    }]
    assert summary["absent_code_count"] == 1
    assert _event(events, "absent_code_proven") == [{
        "round": 0, "status": "absent_code_proven", "attack_ids": [AID],
        "name_count": 2, "probe_slice": "breach_r0_pre_fix",
        "held_out_slice": "breach_r0_pre_fix_absent_held_out",
    }]
    assert "defender_not_required" not in _statuses(events)
    # The Judge sees the typed sub-kind; the rubric file is unchanged.
    (judge,) = _judge_calls(run.scripted)
    assert "absent_code" in judge and "absence_probe" in judge
    rubric = (
        Path(breach_mod.__file__).resolve().parents[1]
        / "rubrics" / "breach_judge.yaml"
    )
    assert hashlib.sha256(rubric.read_bytes()).hexdigest() == _RUBRIC_SHA256


def test_a_sibling_is_observed_in_the_held_out_play(tmp_path: Path, monkeypatch):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID, SIB),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID, SIB),
        ],
        writes=[{FILE: ABSENT_AND_SIBLING}],
        gates=[
            _compile_failure(AID, SIB),
            _failed(_rec(SIB, "failed")),
            _gate(_rec(AID, "passed"), _rec(SIB, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    held_out = run.gates[1]
    assert held_out["file"] == "\n" + SIBLING_NODE
    assert held_out["extra"]["breach_attack_ids"] == [SIB]
    assert held_out["extra"]["breach_rust_isolate_discovery"] is True
    assert held_out["extra"]["breach_observations"] is True
    assert "breach_rust_absence_probe" not in held_out["extra"]
    assert run.gates[2]["extra"]["breach_attack_ids"] == [AID, SIB]
    assert run.gates[2]["file"] == ABSENT_AND_SIBLING
    summary, _outcome, _events = _breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    ledger = summary["rounds"][0]["attack_ledger"]
    assert [row["pre_fix"]["status"] for row in ledger] == ["failed", "failed"]
    assert ledger[0]["pre_fix"]["evidence"]["source"] == "absence_probe"
    assert ledger[1]["pre_fix"]["evidence"]["source"] == (
        "runner_structured_observations"
    )
    assert ledger[1]["pre_fix"]["evidence"]["records"] == [_rec(SIB, "failed")]
    assert summary["rounds"][0]["pre_fix_classification"] == "dev_verify_failed"
    (judge,) = _judge_calls(run.scripted)
    # The Judge's pre-fix execution is the held-out play's.
    assert "test test_" + SIB + " ... FAILED" in judge
    assert "breach_r0_pre_fix_absent_held_out" in judge


def _tamper_after_defender(monkeypatch, *, on_call: int) -> None:
    """A test-file write that escaped every restore, after the Nth Defender
    call."""

    original = breach_mod.normalize_implementer_completion
    seen = {"calls": 0}

    def _normalize(corpus, implementation, **kwargs):
        result = original(corpus, implementation, **kwargs)
        if implementation.slice_id.startswith("breach_defender_r"):
            seen["calls"] += 1
            if seen["calls"] == on_call:
                (Path.cwd() / FILE).write_text(
                    ABSENT_FILE.replace("assert!(", "let _ = ("),
                    encoding="utf-8",
                )
        return result

    monkeypatch.setattr(
        breach_mod, "normalize_implementer_completion", _normalize,
    )


def test_changed_frozen_bytes_stop_the_post_fix_play(tmp_path: Path, monkeypatch):
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response(), _implementation_response()],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate()],
    )
    _tamper_after_defender(monkeypatch, on_call=1)

    assert breach_mod.main(run.argv) == 3

    assert len(run.gates) == 2
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "absence_frozen_bytes_changed"
    assert _event(events, "absence_frozen_bytes_changed") == [{
        "round": 0, "status": "absence_frozen_bytes_changed", "skipped": True,
    }]
    assert _judge_calls(run.scripted) == []


def test_changed_frozen_bytes_stop_the_recovery_play(tmp_path: Path, monkeypatch):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate(), _failed(_rec(AID, "failed"))],
    )
    _tamper_after_defender(monkeypatch, on_call=2)

    assert breach_mod.main(run.argv) == 3

    assert len(run.gates) == 3
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "absence_frozen_bytes_changed"
    assert "defender_no_progress_repair" in _statuses(events)
    assert len(_event(events, "absence_frozen_bytes_changed")) == 1
    assert _judge_calls(run.scripted) == []


def _absence_still_failing_round(tmp_path: Path, monkeypatch, *, tamper: bool):
    """The absence attack, read through its override row, still fails after
    the fix while its sibling passes: the round's still-failing turn."""

    responses = [
        *_admission(AID, SIB),
        _implementation_response(),
        _implementation_response(),
        _implementation_response(),
    ]
    if not tamper:
        responses.append(_judge_pass(AID, SIB))
    run = _setup(
        tmp_path, monkeypatch,
        responses,
        writes=[{FILE: ABSENT_AND_SIBLING}],
        gates=[
            _compile_failure(AID, SIB),
            _failed(_rec(SIB, "failed")),
            _failed(_rec(AID, "failed"), _rec(SIB, "passed")),
            *(() if tamper else (
                _gate(_rec(AID, "passed"), _rec(SIB, "passed")),
                _gate(),
            )),
        ],
    )
    if tamper:
        _tamper_after_defender(monkeypatch, on_call=2)
    return run


def test_a_still_failing_absence_attack_takes_the_turn_on_its_override_row(
    tmp_path: Path, monkeypatch,
):
    run = _absence_still_failing_round(tmp_path, monkeypatch, tamper=False)

    assert breach_mod.main(run.argv) == 0

    defenders = _defender_calls(run.scripted)
    assert len(defenders) == 2
    assert "STILL-FAILING REPAIR (attempt 1)" in defenders[1]
    # The replay runs every admitted attack on the same frozen bytes.
    assert len(run.gates) == 5
    assert run.gates[3]["file"] == ABSENT_AND_SIBLING
    assert run.gates[3]["extra"]["breach_attack_ids"] == [AID, SIB]
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    assert _event(events, "defender_still_failing_repair") == [{
        "round": 0, "status": "defender_still_failing_repair", "attempt": 1,
        "attack_ids": [AID],
    }]
    assert "defender_no_progress_repair" not in _statuses(events)
    ledger = summary["rounds"][0]["attack_ledger"]
    assert ledger[0]["pre_fix"]["evidence"]["source"] == "absence_probe"
    assert [row["post_fix"]["status"] for row in ledger] == ["passed", "passed"]


def test_changed_frozen_bytes_stop_the_still_failing_play(
    tmp_path: Path, monkeypatch,
):
    run = _absence_still_failing_round(tmp_path, monkeypatch, tamper=True)

    assert breach_mod.main(run.argv) == 3

    assert len(run.gates) == 3
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "absence_frozen_bytes_changed"
    assert "defender_still_failing_repair" in _statuses(events)
    assert len(_event(events, "absence_frozen_bytes_changed")) == 1
    assert _judge_calls(run.scripted) == []


_NEW_FAILURE_ID = "quill/src/store.rs::tests::purge_keeps_other_scopes"


def test_changed_frozen_bytes_stop_the_new_failure_play(
    tmp_path: Path, monkeypatch,
):
    # The absence attack passes after the fix, read through its override
    # row; the runner names one new failure elsewhere: the new-failure turn.
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[
            _compile_failure(AID),
            _gate(),
            _with_new_failures(_failed(_rec(AID, "passed")), _NEW_FAILURE_ID),
        ],
    )
    _tamper_after_defender(monkeypatch, on_call=2)

    assert breach_mod.main(run.argv) == 3

    # The frozen bytes changed in the new turn: no replay, no Judge.
    assert len(run.gates) == 3
    defenders = _defender_calls(run.scripted)
    assert len(defenders) == 2
    assert "NEW-FAILURE REPAIR (attempt 1)" in defenders[1]
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "absence_frozen_bytes_changed"
    assert len(_event(events, "absence_frozen_bytes_changed")) == 1
    assert _event(events, "defender_new_failure_repair") == [{
        "round": 0, "status": "defender_new_failure_repair", "attempt": 1,
        "failing_test_ids": [_NEW_FAILURE_ID],
    }]
    assert _event(events, "defender_new_failure_repair_result") == []
    assert round_summary["defender_new_failure_repair"] == {
        "schema": "crucible.breach.defender-new-failure-repair.v1",
        "kind": "new_failure",
        "round": 0,
        "attempt": 1,
        "ids_before": [_NEW_FAILURE_ID],
        "ids_after": None,
        "turn_rejected": False,
        "result": "not_replayed",
    }
    assert _judge_calls(run.scripted) == []


def test_a_frozen_test_that_still_does_not_compile_fails_closed(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[
            _compile_failure(AID), _gate(), _channel_failure(),
            _channel_failure(),
        ],
    )

    assert breach_mod.main(run.argv) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "observation_failure"
    statuses = _statuses(events)
    assert "post_fix_build_break" in statuses
    assert "defender_build_break_repair" in statuses
    assert len(_defender_calls(run.scripted)) == 2
    assert _judge_calls(run.scripted) == []
    assert summary["absent_code_attacks"][0]["post_fix_status"] == "not_run"


def test_a_frozen_test_that_compiles_and_fails_is_gated_as_failed(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[
            _compile_failure(AID),
            _gate(),
            _failed(_rec(AID, "failed")),
            _failed(_rec(AID, "failed")),
        ],
    )

    assert breach_mod.main(run.argv) != 0

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] != "proceed"
    # No progress from failed to failed: the one recovery turn first.
    assert "defender_no_progress_repair" in _statuses(events)
    # The unchanged gate turned the Judge's pass into a revision: its
    # finding joins the Judge's one.
    assert summary["rounds"][0]["judge_findings"] == 2
    assert summary["absent_code_attacks"][0]["post_fix_status"] == "failed"


def test_blocked_defender_over_nothing_gets_the_reason_call(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _reason_response([_reason_finding(AID, "cannot_fix", excerpt=None)]),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate()],
        blocked=True,
    )

    assert breach_mod.main(run.argv) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    (reason,) = _event(events, "defender_block_reason")
    assert reason["attack_reasons"][0]["attack_id"] == AID
    assert "attack_deferral" not in summary
    assert len(run.gates) == 2


def test_blocked_defender_in_a_non_last_tier_defers_the_absence_attack(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _reason_response([_reason_finding(AID, "cannot_fix", excerpt=None)]),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate()],
        two_tiers=True,
        blocked=True,
    )

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    record = summary["attack_deferral"]
    assert record["attack_id"] == AID
    assert record["destination_tier_id"] == "t1"
    assert record["named_paths"] == ["quill/engine.rs"]
    assert _attack_deferral.round_summaries_allow_deferral(
        summary["rounds"], record,
    ) is None
    assert "attack_deferral_proposed" in _statuses(events)


def test_partial_change_then_blocked_halts_without_reason_or_deferral(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response(), _implementation_response()],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate()],
        two_tiers=True,
        blocked=True,
        blocked_writes=True,
    )

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert "defender_block_reason" not in _statuses(events)
    assert "attack_deferral" not in summary
    assert summary["rounds"][0]["skip_reason"] == "defender_implementer_terminal"


# ----------------------------------------------------------------------
# Refusals keep today's path
# ----------------------------------------------------------------------


def _refused_round(tmp_path, monkeypatch, *, diagnostics, requirement=REQ,
                   breaker=None, authority=True, writes=None, gates=None):
    return _setup(
        tmp_path, monkeypatch,
        [
            *(
                _admission(AID, requirement=requirement, breaker=breaker)
                if authority else [breaker or _breaker_with_attacks(AID)]
            ),
            _implementation_response(),
            _implementation_response(),
        ],
        writes=writes or [{FILE: ABSENT_FILE}, {FILE: ABSENT_FILE}],
        gates=gates or [
            _compile_failure(AID, diagnostics=diagnostics),
            _compile_failure(AID, diagnostics=diagnostics),
        ],
        requirement=requirement,
        authority=authority,
    )


@pytest.mark.parametrize(
    ("diagnostics", "requirement", "breaker", "authority", "reason"),
    [
        pytest.param(
            _diagnostics(
                ("E0432", "unresolved imports `quill::purge_with_scope`, "
                 "`quill::StoreHandle`, `quill::open_scope`", 4),
            ),
            REQ, None, True, "name_not_listed",
            id="unlisted_name",
        ),
        pytest.param(
            PROVING,
            "Purging one scope keeps every other scope.",
            _breaker_naming(AID),
            True,
            "name_not_in_authority",
            id="names_only_in_breaker_text",
        ),
        pytest.param(
            PROVING, REQ, _breaker_naming(AID), False, "no_authority",
            id="no_authority",
        ),
        pytest.param(None, REQ, None, True, "diagnostics_missing",
                     id="no_diagnostics"),
    ],
)
def test_a_refused_proof_takes_todays_repair_then_halt(
    tmp_path: Path, monkeypatch, diagnostics, requirement, breaker, authority,
    reason,
):
    run = _refused_round(
        tmp_path, monkeypatch, diagnostics=diagnostics,
        requirement=requirement, breaker=breaker, authority=authority,
    )

    assert breach_mod.main(run.argv) == 3

    assert len(run.gates) == 2
    assert all(call["extra"]["breach_rust_absence_probe"] for call in run.gates)
    first, repair = _author_calls(run.scripted)
    assert "absence_form_refused" in repair
    assert f'\\"reason\\": \\"{reason}\\"' in repair
    assert _defender_calls(run.scripted) == []
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"
    refused = _event(events, "absent_code_refused")
    assert [event["reason"] for event in refused] == [reason, reason]
    assert refused[0]["attack_ids"] == [AID]
    assert "absent_code_attacks" not in summary
    assert "absent_code_attacks" not in summary["rounds"][0]


def test_names_only_in_the_suggested_action_are_not_authority(
    tmp_path: Path, monkeypatch,
):
    # The Breaker contract forbids a proposal beside an attack, so the
    # admitted attack is given the suggested action after admission.
    action = "Add purge_with_scope and StoreHandle to quill."
    admit = breach_mod._validate_attack_entailment_verdict
    admitted: list[str] = []

    def _admit_with_action(**kwargs):
        outcome = admit(**kwargs)
        admitted.extend(finding.id for finding in outcome.admitted_findings)
        return dataclasses.replace(outcome, admitted_findings=tuple(
            dataclasses.replace(finding, suggested_action=action)
            for finding in outcome.admitted_findings
        ))

    monkeypatch.setattr(
        breach_mod, "_validate_attack_entailment_verdict", _admit_with_action,
    )
    run = _refused_round(
        tmp_path, monkeypatch, diagnostics=PROVING,
        requirement="Purging one scope keeps every other scope.",
    )

    assert breach_mod.main(run.argv) == 3

    assert admitted and set(admitted) == {AID}
    _summary, _outcome, events = _breach_run_files(run.corpus)
    refused = _event(events, "absent_code_refused")
    assert [event["reason"] for event in refused] == [
        "name_not_in_authority", "name_not_in_authority",
    ]
    assert "absent_code_proven" not in _statuses(events)


def test_an_unrepaired_refusal_after_a_repair_turn_that_compiles_proceeds(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID),
        ],
        writes=[{FILE: ABSENT_FILE}, {FILE: PLAIN_FILE}],
        gates=[
            _compile_failure(AID, diagnostics=None),
            _failed(_rec(AID, "failed")),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    assert run.gates[0]["extra"]["breach_rust_absence_probe"] is True
    assert "breach_rust_absence_probe" not in run.gates[1]["extra"]
    summary, _outcome, _events = _breach_run_files(run.corpus)
    assert "absent_code_attacks" not in summary


def test_a_marked_file_that_compiled_is_observed_as_today(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[
            _failed(_rec(AID, "failed")),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    assert len(run.gates) == 3
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert _event(events, "absent_code_refused") == [{
        "round": 0, "status": "absent_code_refused", "reason": "compiled",
        "attack_ids": [AID],
    }]
    assert "test_author_repair" not in _statuses(events)
    assert "absent_code_attacks" not in summary
    assert summary["rounds"][0]["attack_ledger"][0]["pre_fix"]["evidence"][
        "source"
    ] == "runner_structured_observations"


def test_a_stray_marker_refuses_the_form_with_event_and_key(
    tmp_path: Path, monkeypatch,
):
    stray = ABSENT_FILE + "\n// CRUCIBLE-ABSENT: open_scope\n"
    run = _refused_round(
        tmp_path, monkeypatch, diagnostics=PROVING,
        writes=[{FILE: stray}, {FILE: stray}],
    )

    assert breach_mod.main(run.argv) == 3

    # A malformed form sends no probe.
    assert all(
        "breach_rust_absence_probe" not in call["extra"] for call in run.gates
    )
    _first, repair = _author_calls(run.scripted)
    assert '\\"reason\\": \\"malformed_form\\"' in repair
    _summary, _outcome, events = _breach_run_files(run.corpus)
    assert [event["reason"] for event in _event(events, "absent_code_refused")] == [
        "malformed_form", "malformed_form",
    ]


def test_absent_names_any_source_holds_are_refused(tmp_path: Path, monkeypatch):
    (tmp_path / "quill" / "src").mkdir(parents=True)
    (tmp_path / "quill" / "src" / "lib.rs").write_text(
        "pub struct StoreHandle;\n", encoding="utf-8",
    )
    run = _refused_round(tmp_path, monkeypatch, diagnostics=PROVING)

    assert breach_mod.main(run.argv) == 3

    _summary, _outcome, events = _breach_run_files(run.corpus)
    assert _event(events, "absent_code_refused")[0]["reason"] == "name_in_source"


# ----------------------------------------------------------------------
# SAFETY nodes in the absence lane
# ----------------------------------------------------------------------


def _safety_gate() -> BuildVerifyOutcome:
    return _failed(_rec(AID, "not_observed"))


def test_a_safety_node_naming_absent_items_is_sent_to_the_repair_turn(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID),
        ],
        writes=[{FILE: SAFETY_FILE}, {FILE: ABSENT_FILE}],
        gates=[
            _safety_gate(),
            _compile_failure(AID),
            _gate(),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    _first, repair = _author_calls(run.scripted)
    assert "## Attack on code this tier has not built (absence form)" in repair
    assert "safety_form_refused" in repair
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert _event(events, "safety_form_refused") == [{
        "round": 0, "status": "safety_form_refused", "attack_ids": [AID],
        "name_count": 2,
    }]
    assert summary["status"] == "proceed"
    assert summary["rounds"][0]["absent_code_attacks"][0]["probe_slice"] == (
        "breach_r0_pre_fix_repair_a1"
    )
    assert "admitted_not_observed" not in summary
    assert len(_defender_calls(run.scripted)) == 1


def test_a_safety_node_kept_after_the_repair_turn_is_exhausted(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response(), _implementation_response()],
        writes=[{FILE: SAFETY_FILE}, {FILE: SAFETY_FILE}],
        gates=[_safety_gate(), _safety_gate()],
    )

    assert breach_mod.main(run.argv) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"
    assert len(_event(events, "safety_form_refused")) == 2
    assert _defender_calls(run.scripted) == []


def test_a_genuine_safety_node_is_exempt_and_its_round_ends_not_attacked(
    tmp_path: Path, monkeypatch,
):
    """The genuine SAFETY node keeps the exemption. Its round's only
    admitted attack is exempt and none ran, so a Judge pass ends the round
    not attacked (no longer ``proceed`` with an admitted, not observed
    record)."""

    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response(), _judge_pass(AID)],
        writes=[{FILE: GENUINE_SAFETY_FILE}],
        gates=[
            _safety_gate(),
            _safety_gate(),
            lambda _kwargs: _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 3

    assert _defender_calls(run.scripted) == []
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "not_attacked_safety_exempt"
    assert [
        record["attack_id"] for record in summary["safety_exempt_not_attacked"]
    ] == [AID]
    assert "admitted_not_observed" not in summary
    statuses = _statuses(events)
    assert "safety_form_refused" not in statuses
    assert "safety_refusal_skipped" not in statuses
    assert "absent_code_refused" not in statuses


@pytest.mark.parametrize("cause", ["source_scan_too_large", "node_unlocated"])
def test_an_unchecked_safety_node_keeps_its_path_with_an_event(
    tmp_path: Path, monkeypatch, cause: str,
):
    if cause == "source_scan_too_large":
        monkeypatch.setattr(ac, "SOURCE_SCAN_MAX_FILES", 0)
    else:
        monkeypatch.setattr(
            ac, "rust_node_text_with_comments", lambda source, test_id: None,
        )
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response(), _judge_pass(AID)],
        writes=[{FILE: SAFETY_FILE}],
        gates=[_safety_gate(), _safety_gate(), lambda _kwargs: _gate()],
    )
    (tmp_path / "quill" / "src").mkdir(parents=True)
    (tmp_path / "quill" / "src" / "lib.rs").write_text(
        "pub fn reset_flag() -> u8 { 0 }\n", encoding="utf-8",
    )

    # The node keeps the exemption; its round's only admitted attack is
    # exempt and none ran, so the round ends not attacked (exit 3).
    assert breach_mod.main(run.argv) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "not_attacked_safety_exempt"
    assert _event(events, "safety_refusal_skipped") == [{
        "round": 0, "status": "safety_refusal_skipped", "reason": cause,
    }]
    assert "safety_form_refused" not in _statuses(events)


# ----------------------------------------------------------------------
# The proof is dropped when a sibling needs repair; aborts restore the file
# ----------------------------------------------------------------------


def test_a_sibling_blocker_drops_the_proof_and_the_next_play_probes_again(
    tmp_path: Path, monkeypatch,
):
    repaired = ABSENT_NODE + "\n" + SIBLING_NODE.replace("0);", "0u8);")
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID, SIB),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID, SIB),
        ],
        writes=[{FILE: ABSENT_AND_SIBLING}, {FILE: repaired}],
        gates=[
            _compile_failure(AID, SIB),
            _gate(_not_compiled(SIB), valid=False, returncode=101,
                  classification="dev_verify_failed"),
            _compile_failure(AID, SIB),
            _failed(_rec(SIB, "failed")),
            _gate(_rec(AID, "passed"), _rec(SIB, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    # The file was restored after the first held-out play, before the repair.
    _first, repair = _author_calls(run.scripted)
    assert run.gates[2]["file"] == repaired
    assert run.scripted.defender_files == [repaired]
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert len(_event(events, "absent_code_proven")) == 2
    (record,) = summary["rounds"][0]["absent_code_attacks"]
    assert record["file_sha256"] == _sha(repaired)
    assert record["probe_slice"] == "breach_r0_pre_fix_repair_a1"
    assert summary["status"] == "proceed"


def test_a_held_out_play_that_fails_to_observe_restores_and_ends(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response()],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _channel_failure()],
    )

    assert breach_mod.main(run.argv) == 3

    assert run.gates[1]["file"] == ""
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "observation_failure"
    assert "pre_fix_observation_failure" in _statuses(events)
    assert _defender_calls(run.scripted) == []
    assert len(summary["rounds"]) == 1


def test_a_hold_out_write_that_does_not_land_ends_incomplete(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response()],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID)],
    )
    written: list[str] = []

    def _persist(test_file, new_source, container_id, container_path):
        written.append(new_source)
        if len(written) > 1:
            Path(test_file).write_text(new_source, encoding="utf-8")
        else:
            Path(test_file).write_text(new_source + "x", encoding="utf-8")

    monkeypatch.setattr(breach_mod, "_persist_stripped", _persist)

    assert breach_mod.main(run.argv) == 3

    assert written == ["", ABSENT_FILE]
    assert len(run.gates) == 1
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["rounds"][0]["skip_reason"] == "absence_frozen_bytes_changed"
    assert "absence_frozen_bytes_changed" in _statuses(events)


# ----------------------------------------------------------------------
# Lanes and runs that never take the new path
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("runners", "container", "operator_path"),
    [
        ({**RUNNERS, "dev_verify": "crucible.common.runners.lang.rust"}, True,
         False),
        (RUNNERS, False, False),
        (RUNNERS, True, True),
    ],
    ids=["native_runner", "no_container", "operator_breach_tests"],
)
def test_other_lanes_never_get_the_form_or_the_probe(
    tmp_path: Path, monkeypatch, runners, container, operator_path,
):
    run = _setup(
        tmp_path, monkeypatch,
        [*_admission(AID), _implementation_response()],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_channel_failure()],
        runners=runners,
        container=container,
    )
    argv = list(run.argv)
    if operator_path:
        argv.append(f"--breach-tests={FILE}")

    assert breach_mod.main(argv) == 3

    (author,) = _author_calls(run.scripted)
    assert "absence form" not in author
    assert "CRUCIBLE-ABSENT" not in author
    (gate,) = run.gates
    for key in ("breach_rust_absence_probe", "breach_rust_held_out_suite",
                "breach_rust_isolate_discovery"):
        assert key not in gate["extra"]
    _summary, _outcome, events = _breach_run_files(run.corpus)
    for status in ("absent_code_refused", "absent_code_proven",
                   "safety_form_refused", "safety_refusal_skipped"):
        assert status not in _statuses(events)


def test_the_absence_lane_without_a_marker_writes_todays_records(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _judge_pass(AID),
        ],
        writes=[{FILE: PLAIN_FILE}],
        gates=[
            _failed(_rec(AID, "failed")),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )

    assert breach_mod.main(run.argv) == 0

    extras = [call["extra"] for call in run.gates]
    assert extras[0]["breach_rust_isolate_discovery"] is True
    for extra in extras:
        assert "breach_rust_absence_probe" not in extra
        assert "breach_rust_held_out_suite" not in extra
    assert set(extras[0]) - set(extras[1]) == {"breach_rust_isolate_discovery"}
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    assert set(summary["rounds"][0]) == {
        "round", "breaker_findings", "advisory_findings_count",
        "advisory_findings", "admitted_findings", "authority_digest",
        "authority_admissions", "authority_errors", "authority_repairs",
        "defender_classification", "defender_files_modified",
        "defender_diff_ref", "workspace_diff_ref",
        "test_author_classification", "test_author_terminal_disposition",
        "test_author_attempts", "test_author_completion_attempts",
        "test_author_repair_attempts",
        "test_author_missing_node_completion_attempts",
        "defender_recovery_attempts", "defender_terminal_disposition",
        "pre_fix_classification", "post_fix_classification",
        "attack_ledger", "observation_failure", "judge_findings",
        "dismissed_attack_ids", "build_classification", "cost_usd",
        "accounting_debt", "sdk_transport_failure", "skip_reason",
    }
    for key in ("absent_code_attacks", "absent_code_count"):
        assert key not in summary
    text = json.dumps([summary, events])
    for word in ("absent_code", "breach_rust_absence", "safety_form_refused",
                 "safety_refusal_skipped", "held_out"):
        assert word not in text
    assert len(run.gates) == 3


def test_the_absence_lane_directive_differs_only_by_the_form_block():
    from assay import AttackSpec, Finding

    finding = Finding(
        id=AID, severity="High", category="correctness", evidence=(),
        suggested_action=None, source="llm", criterion_id="correctness",
        confidence=0.99, disposition="confirmed",
        attack_spec=AttackSpec("Set up.", "Stimulate.", "Holds."),
    )
    kwargs = dict(
        breaker_findings=(finding,),
        test_file_rel=FILE,
        diff_files=("file",),
        prior_feedback_section="",
        language="rust",
    )
    for repair in (None, "{}"):
        without = breach_mod._build_defender_intent(
            **kwargs, repair_diagnostics=repair,
        )
        with_form = breach_mod._build_defender_intent(
            **kwargs, repair_diagnostics=repair, absence_form=True,
        )
        block = "\n".join(breach_mod._ABSENCE_FORM_RULE)
        assert with_form == without.replace(
            "\n## Files under test (Breaker diff)",
            "\n" + block + "\n## Files under test (Breaker diff)",
            1,
        )
        assert without == breach_mod._build_defender_intent(
            **kwargs, repair_diagnostics=repair, absence_form=False,
        )


def test_ledger_override_touches_only_the_named_row():
    from assay import AttackSpec, Finding

    findings = tuple(
        Finding(
            id=aid, severity="High", category="correctness", evidence=(),
            suggested_action=None, source="llm", criterion_id="correctness",
            confidence=0.99, disposition="confirmed",
            attack_spec=AttackSpec("s", "t", "o"),
        )
        for aid in (AID, SIB)
    )
    pre = _failed(_rec(SIB, "failed"))
    post = _gate(_rec(AID, "passed"), _rec(SIB, "passed"))
    override = {"status": "failed", "evidence": {"source": "absence_probe"}}

    plain = breach_mod._build_attack_ledger(findings, pre, post, language="rust")
    overridden = breach_mod._build_attack_ledger(
        findings, pre, post, language="rust",
        pre_fix_overrides={AID: override},
    )

    assert plain == breach_mod._build_attack_ledger(
        findings, pre, post, language="rust", pre_fix_overrides=None,
    )
    assert plain[0]["pre_fix"]["status"] == "runner_error"
    assert overridden[0]["pre_fix"] is override
    assert overridden[1] == plain[1]
    assert overridden[0]["post_fix"] == plain[0]["post_fix"]
    assert breach_mod._attack_set_made_no_progress(
        findings, pre, _failed(_rec(AID, "failed"), _rec(SIB, "failed")),
        language="rust", pre_fix_overrides={AID: override},
    ) is True
    assert breach_mod._attack_set_made_no_progress(
        findings, pre, _failed(_rec(AID, "failed"), _rec(SIB, "failed")),
        language="rust",
    ) is False


# ----------------------------------------------------------------------
# A one-tier plan with the deferral capability on
# ----------------------------------------------------------------------


def test_blocked_defender_in_a_one_tier_plan_halts_and_defers_nothing(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _reason_response([_reason_finding(AID, "cannot_fix", excerpt=None)]),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate()],
        blocked=True,
    )

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert round_summary["absent_code_attacks"][0]["attack_id"] == AID
    (reason,) = _event(events, "defender_block_reason")
    assert reason["attack_reasons"][0]["attack_id"] == AID
    for key in ("attack_deferral", "attack_deferral_discarded"):
        assert key not in summary
        assert key not in round_summary
    assert "attack_deferral_proposed" not in _statuses(events)
    assert len(run.gates) == 2
    # Every check holds up to the destination, and no later tier exists.
    assert round_summary["attack_deferral_declined"] == "last_tier"
    assert _event(events, "attack_deferral_declined") == [{
        "round": 0, "status": "attack_deferral_declined", "reason": "last_tier",
    }]


# ----------------------------------------------------------------------
# The typed decline reason beside the absence row
# ----------------------------------------------------------------------


def test_a_proposing_absence_round_records_no_decline(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),
            _implementation_response(),
            _reason_response([_reason_finding(AID, "cannot_fix", excerpt=None)]),
        ],
        writes=[{FILE: ABSENT_FILE}],
        gates=[_compile_failure(AID), _gate()],
        two_tiers=True,
        blocked=True,
    )

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    round_summary = summary["rounds"][0]
    assert round_summary["attack_deferral"]["attack_id"] == AID
    assert round_summary["absent_code_attacks"][0]["attack_id"] == AID
    assert "attack_deferral_declined" not in round_summary
    assert "attack_deferral_declined" not in _statuses(events)
    assert _statuses(events).count("attack_deferral_proposed") == 1


def test_an_absence_row_beside_a_blocked_sibling_records_one_decline(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID, SIB),
            _implementation_response(),
            _implementation_response(),
            _reason_response([
                _reason_finding(AID, "cannot_fix", excerpt=None),
                _reason_finding(SIB, "cannot_fix", excerpt=None),
            ]),
        ],
        writes=[{FILE: ABSENT_AND_SIBLING}],
        gates=[_compile_failure(AID, SIB), _failed(_rec(SIB, "failed"))],
        two_tiers=True,
        blocked=True,
    )

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert [row["attack_id"] for row in round_summary["absent_code_attacks"]] == [
        AID,
    ]
    assert "attack_deferral" not in round_summary
    # Two failed attacks, the absence row and its sibling: no single one to
    # defer.
    assert round_summary["attack_deferral_declined"] == "multiple_failed_attacks"
    assert _event(events, "attack_deferral_declined") == [{
        "round": 0, "status": "attack_deferral_declined",
        "reason": "multiple_failed_attacks",
    }]


def _hold_out_write_misses(monkeypatch) -> None:
    written: list[str] = []

    def _persist(test_file, new_source, container_id, container_path):
        written.append(new_source)
        suffix = "" if len(written) > 1 else "x"
        Path(test_file).write_text(new_source + suffix, encoding="utf-8")

    monkeypatch.setattr(breach_mod, "_persist_stripped", _persist)


@pytest.mark.parametrize(
    "stop",
    ["refused_proof", "hold_out_write", "frozen_post_fix", "frozen_recovery"],
)
def test_the_absence_rows_own_stops_record_no_decline(
    tmp_path: Path, monkeypatch, stop,
):
    if stop == "refused_proof":
        run = _refused_round(tmp_path, monkeypatch, diagnostics=None)
        expected = "test_author_repair_exhausted"
    elif stop == "hold_out_write":
        run = _setup(
            tmp_path, monkeypatch,
            [*_admission(AID), _implementation_response()],
            writes=[{FILE: ABSENT_FILE}],
            gates=[_compile_failure(AID)],
        )
        _hold_out_write_misses(monkeypatch)
        expected = "absence_frozen_bytes_changed"
    else:
        recovery = stop == "frozen_recovery"
        run = _setup(
            tmp_path, monkeypatch,
            [
                *_admission(AID),
                _implementation_response(),
                _implementation_response(),
                *([_implementation_response()] if recovery else []),
            ],
            writes=[{FILE: ABSENT_FILE}],
            gates=[
                _compile_failure(AID), _gate(),
                *([_failed(_rec(AID, "failed"))] if recovery else []),
            ],
        )
        _tamper_after_defender(monkeypatch, on_call=2 if recovery else 1)
        expected = "absence_frozen_bytes_changed"

    def _never(**_kwargs):
        raise AssertionError("the deferral proposal was reached")

    monkeypatch.setattr(breach_mod, "_blocked_attack_deferral_with_reason", _never)

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["rounds"][0]["skip_reason"] == expected
    assert all(
        "attack_deferral_declined" not in item for item in summary["rounds"]
    )
    assert "attack_deferral_declined" not in _statuses(events)


# ----------------------------------------------------------------------
# With the attack phase's one transport re-ask of the Test Author
# ----------------------------------------------------------------------


def _fail_author_numbers(scripted, failing: set[int]) -> list[str | None]:
    """Fail the Test Author calls numbered (from 1) in ``failing`` on the
    re-askable server-status shape, after the call wrote its files.
    Returns the generated file's text at every model call."""

    from .test_workflows_breach_transport_reask import _WITNESS, _failed_result

    original_invoke = scripted.invoke
    seen = 0
    files: list[str | None] = []

    def invoke(invocation):
        nonlocal seen
        path = Path.cwd() / FILE
        files.append(path.read_text(encoding="utf-8") if path.exists() else None)
        if "# BREACH TEST AUTHOR" not in invocation.user:
            return original_invoke(invocation)
        seen += 1
        if seen not in failing:
            return original_invoke(invocation)
        original_invoke(invocation)
        return _failed_result(invocation, _WITNESS)

    scripted.invoke = invoke
    return files


def test_a_reasked_author_sends_the_same_directive_and_the_proof_follows(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),  # failed author
            _implementation_response(),  # re-ask
            _implementation_response(),  # Defender
            _judge_pass(AID),
        ],
        writes=[{FILE: ABSENT_FILE}, {FILE: ABSENT_FILE}],
        gates=[
            _compile_failure(AID),
            _gate(),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )
    files = _fail_author_numbers(run.scripted, {1})

    assert breach_mod.main(run.argv) == 0

    authors = [
        call for call in run.scripted.calls
        if "# BREACH TEST AUTHOR" in call.user
    ]
    failed, reask = authors
    # The same directive, absence-form block included, byte for byte.
    assert reask.user == failed.user
    assert reask.system == failed.system
    assert reask.max_turns == failed.max_turns
    assert "\n".join(breach_mod._ABSENCE_FORM_RULE) in failed.user
    # Every model call saw no file or the frozen bytes, never the held-out
    # text (the empty file here: every attack is held out); the failed
    # call's write was restored before the re-ask.
    probe, held_out, post_fix, _final = run.gates
    assert held_out["file"] == ""
    assert set(files) <= {None, ABSENT_FILE}
    assert files[len(files) - 1] == ABSENT_FILE
    assert run.scripted.defender_files == [ABSENT_FILE]
    assert probe["file"] == ABSENT_FILE
    assert post_fix["file"] == ABSENT_FILE
    (defender,) = _defender_calls(run.scripted)
    assert "## Attacks on code this tier has not built" in defender

    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["test_author_attempts"] == 2
    record = round_summary["transport_reask"]
    assert record["role"] == "breach_test_author"
    assert record["failed_slice_id"] == "breach_test_author_r0"
    assert record["cause"] == "message_status:503"
    assert record["restored_paths"] == [FILE]
    assert record["reask_completed"] is True
    assert summary["transport_reask_count"] == 1
    assert summary["transport_reasks"] == [record]
    (absent,) = round_summary["absent_code_attacks"]
    # The frozen bytes are the re-ask's and still match at the post-fix play.
    assert absent["file_sha256"] == _sha(ABSENT_FILE)
    assert round_summary["attack_ledger"][0]["pre_fix"]["status"] == "failed"
    assert "admitted_not_observed" not in round_summary["attack_ledger"][0]
    assert summary["absent_code_count"] == 1
    assert summary["absent_code_attacks"][0]["post_fix_status"] == "passed"
    statuses = _statuses(events)
    assert statuses.count("transport_reask") == 1
    assert (
        statuses.index("transport_reask_result")
        < statuses.index("absent_code_proven")
    )
    assert "absence_frozen_bytes_changed" not in statuses

    # The benchmark row reads the re-ask from the rounds; the absence row
    # adds no row key; the lifecycle line validates.
    from crucible.workflows import deepswe as wf

    from .test_workflows_deepswe import _lifecycle_summary

    tier_dir = tmp_path / "tier-t0"
    tier_dir.mkdir()
    (tier_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "phase_3_breach": {
            "status": summary["status"], "rounds": summary["rounds"],
        },
    }))
    fields = wf._architect_outcome_fields({
        "tier_count": 1,
        "tier_results": [
            {"tier_id": "T0", "status": "complete", "run_dir": str(tier_dir)},
        ],
    })
    assert fields["breach_transport_reask_count"] == 1
    assert fields["breach_transport_reasks"][0]["role"] == "breach_test_author"
    assert not any("absent" in key for key in fields)
    row = wf._lifecycle_record({
        **_lifecycle_summary("task-1", "ext-1"),
        "breach_transport_reask_count": fields["breach_transport_reask_count"],
        "breach_transport_reasks": fields["breach_transport_reasks"],
    })
    validated = wf._validate_lifecycle_record(row, line_number=1)
    assert validated["breach_transport_reask_count"] == 1


def test_a_reasked_safety_repair_turn_is_the_phases_one_reask(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),  # author: SAFETY node
            _implementation_response(),  # repair, fails on transport
            _implementation_response(),  # repair re-asked
            _implementation_response(),  # Defender
            _judge_pass(AID),
        ],
        writes=[{FILE: SAFETY_FILE}, {FILE: ABSENT_FILE}, {FILE: ABSENT_FILE}],
        gates=[
            _safety_gate(),
            _compile_failure(AID),
            _gate(),
            _gate(_rec(AID, "passed")),
            _gate(),
        ],
    )
    _fail_author_numbers(run.scripted, {2})

    assert breach_mod.main(run.argv) == 0

    _first, failed, reask = _author_calls(run.scripted)
    assert reask == failed
    assert "safety_form_refused" in reask
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    record = round_summary["transport_reask"]
    assert record["failed_slice_id"] == "breach_test_author_repair_r0_a1"
    assert record["reask_completed"] is True
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["absent_code_attacks"][0]["probe_slice"] == (
        "breach_r0_pre_fix_repair_a1"
    )
    assert summary["transport_reask_count"] == 1
    assert _statuses(events).count("safety_form_refused") == 1


def test_a_safety_repair_turn_after_the_phases_reask_fails_as_today(
    tmp_path: Path, monkeypatch,
):
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            _implementation_response(),  # author, fails on transport
            _implementation_response(),  # re-ask: SAFETY node
            _implementation_response(),  # repair, fails on transport
        ],
        writes=[{FILE: SAFETY_FILE}, {FILE: SAFETY_FILE}, {FILE: ABSENT_FILE}],
        gates=[_safety_gate()],
    )
    _fail_author_numbers(run.scripted, {1, 3})

    assert breach_mod.main(run.argv) == 3

    assert len(_author_calls(run.scripted)) == 3
    assert _defender_calls(run.scripted) == []
    assert len(run.gates) == 1
    summary, _outcome, events = _breach_run_files(run.corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_failure_rounds"] == 1
    round_summary = summary["rounds"][0]
    assert round_summary["sdk_transport_failure"] is True
    assert round_summary["transport_reask"]["failed_slice_id"] == (
        "breach_test_author_r0"
    )
    assert summary["transport_reask_count"] == 1
    assert _statuses(events).count("transport_reask") == 1
    assert "absent_code_attacks" not in round_summary


def _deferring_run(tmp_path: Path, monkeypatch, *, reask: bool) -> dict:
    tmp_path.mkdir()
    run = _setup(
        tmp_path, monkeypatch,
        [
            *_admission(AID),
            *([_implementation_response()] if reask else []),
            _implementation_response(),
            _implementation_response(),
            _reason_response([_reason_finding(AID, "cannot_fix", excerpt=None)]),
        ],
        writes=[{FILE: ABSENT_FILE}] * (2 if reask else 1),
        gates=[_compile_failure(AID), _gate()],
        two_tiers=True,
        blocked=True,
    )
    if reask:
        _fail_author_numbers(run.scripted, {1})

    assert breach_mod.main(run.argv, attack_deferral=True) == 3

    summary, _outcome, _events = _breach_run_files(run.corpus)
    return summary


def test_a_reasked_round_keeps_the_absence_rows_deferral(
    tmp_path: Path, monkeypatch,
):
    plain = _deferring_run(tmp_path / "plain", monkeypatch, reask=False)
    reasked = _deferring_run(tmp_path / "reasked", monkeypatch, reask=True)

    assert "transport_reask" not in plain["rounds"][0]
    assert reasked["rounds"][0]["transport_reask"]["reask_completed"] is True
    assert reasked["rounds"][0]["sdk_transport_failure"] is False
    for summary in (plain, reasked):
        assert summary["status"] == "incomplete"
        assert summary["rounds"][0]["skip_reason"] == (
            "defender_implementer_terminal"
        )
        assert _attack_deferral.round_summaries_allow_deferral(
            summary["rounds"], summary["attack_deferral"],
        ) is None
    assert reasked["attack_deferral"] == plain["attack_deferral"]
    assert reasked["absent_code_attacks"] == plain["absent_code_attacks"]
