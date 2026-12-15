# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Breach side of deferring a failed attack to the tier that owns its files.

Source side: with the in-process capability, a canonical-tier breach whose
Defender ends BLOCKED over an unchanged workspace, after the one admitted
attack failed before the fix, records a proposal naming the first later tier
whose plan paths the report or the attack test names. The breach still ends
``incomplete`` and restores everything. Destination side: an owed attack in
the authority packet joins every round and must be observed passing.
"""

from __future__ import annotations

import dataclasses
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
from assay.canonical import hash_record

from .test_workflows_breach import (
    _AUTHORITY_ISSUE,
    _AUTHORITY_REQUIREMENT,
    _NEW_FAILURE_WIDGET,
    ScriptedBackend,
    _attack_gate,
    _authority_directive,
    _authority_response,
    _blocked_implementation_result,
    _breach_run_files,
    _breaker_clean,
    _breaker_with_attacks,
    _contract_aware_build_verify_stub,
    _entailment_response,
    _implementation_response,
    _judge_pass_from_ledger,
    _judge_proceed,
    _patch_named_attack_runs,
    _runner_result,
    _setup_corpus,
    _spare_success_gates,
    _structural_gate,
    _with_new_failures,
)
from .test_workflows_breach_block_reason import (
    _reason_finding,
    _reason_response,
)

_ENGINE_REQUIREMENT = "the engine reads the store"
_ENGINE_REPORT = (
    "BLOCKED: the fix belongs in quill/engine.py, which this slice may not "
    "write."
)


def _engine_directive(scope=("quill/engine.py",)) -> ImplementationDirective:
    return ImplementationDirective(
        slice_id="engine-fix",
        intent="Wire the store into the engine.",
        files_in_scope=tuple(scope),
        creates_paths=(),
        verify_mode="tests",
        blast_radius={"max_files": 1},
        requirement_refs=(_ENGINE_REQUIREMENT,),
    )


def _two_tier_dag(*, later_scope=("quill/engine.py",), chained=True) -> TierDAG:
    return TierDAG(tiers=(
        Tier(
            tier_id="t0",
            slices=(Slice(id="source-fix", directive=_authority_directive()),),
            depends_on=(),
        ),
        Tier(
            tier_id="t1",
            slices=(Slice(
                id="engine-fix",
                directive=_engine_directive(later_scope),
            ),),
            depends_on=("t0",) if chained else (),
        ),
    ))


def _single_tier_dag() -> TierDAG:
    return TierDAG(tiers=(Tier(
        tier_id="t0",
        slices=(Slice(id="source-fix", directive=_authority_directive()),),
        depends_on=(),
    ),))


def _authority_args(tmp_path: Path, *, tier_id="t0", directive=None,
                    owed_attacks=()) -> list[str]:
    from crucible.workflows.breach import encode_breach_authority

    encoded, digest = encode_breach_authority(
        tier_id=tier_id,
        issue_text=_AUTHORITY_ISSUE,
        slice_directives=(directive or _authority_directive(),),
        owed_attacks=owed_attacks,
    )
    path = tmp_path / "breach-authority.json"
    path.write_bytes(encoded)
    return [
        "--authority-file", str(path),
        "--authority-digest", digest,
        "--issue-text", _AUTHORITY_ISSUE,
    ]


def _cannot_fix() -> str:
    return _reason_response([
        _reason_finding("race_a", "cannot_fix", excerpt="may not write"),
    ])


@dataclasses.dataclass
class _Run:
    rc: int
    summary: dict
    events: list
    scripted: ScriptedBackend


def _run_source(
    tmp_path: Path,
    monkeypatch,
    *,
    capability: bool = True,
    dag: TierDAG | None = None,
    report: str = _ENGINE_REPORT,
    reason: str | None = None,
    attacks: tuple[str, ...] = ("race_a",),
    defender_writes: bool = False,
) -> _Run:
    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome

    corpus, diff = _setup_corpus(
        tmp_path,
        intent=_AUTHORITY_ISSUE,
        tier_dag=dag or _two_tier_dag(),
    )
    source = tmp_path / "file"
    source_before = source.read_bytes()
    responses = [
        _breaker_with_attacks(*attacks),
        _authority_response({aid: "compatible" for aid in attacks}),
        _entailment_response({aid: "entailed" for aid in attacks}),
        _implementation_response(),
        _implementation_response(),
    ]
    if not defender_writes:
        responses.append(reason or _cannot_fix())
    scripted = ScriptedBackend(responses)
    original_invoke = scripted.invoke

    def blocked_defender(invocation: Invocation) -> InvocationResult:
        if (
            "# BREACH DEFENDER — production fix" not in invocation.user
            or "defender_terminal_report" in invocation.user
        ):
            return original_invoke(invocation)
        scripted.calls.append(invocation)
        scripted._responses.pop(0)
        if defender_writes:
            source.write_text("blocked-partial\n", encoding="utf-8")
        return dataclasses.replace(
            _blocked_implementation_result(invocation),
            final_message=report,
            transcript=(
                Message(role="user", content=invocation.user),
                Message(role="assistant", content=report),
            ),
        )

    scripted.invoke = blocked_defender
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: scripted,
    )
    failed = BuildVerifyOutcome(
        "verify_failed",
        build=None,
        verify=_runner_result(
            *(f"tests/test_breach.py::test_{aid} FAILED" for aid in attacks),
            returncode=1,
        ),
    )
    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(lambda *a, **k: failed),
    )
    monkeypatch.chdir(tmp_path)
    argv = [
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *_authority_args(tmp_path),
    ]
    rc = (
        breach_mod.main(argv, attack_deferral=True)
        if capability else breach_mod.main(argv)
    )
    summary, _outcome, events = _breach_run_files(corpus)
    # The breach ends exactly as today: restored, no test file left.
    assert source.read_bytes() == source_before
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    return _Run(rc, summary, events, scripted)


def _strip_volatile(value):
    volatile = {
        "authority_digest", "spent_usd", "costs", "implementation_refs",
        "final_workspace_diff_ref", "version", "test_file", "verdict_ref",
        "input_ref", "defender_diff_ref", "workspace_diff_ref", "cost_usd",
        "authority_view",
    }
    if isinstance(value, dict):
        return {
            key: _strip_volatile(item) for key, item in value.items()
            if key not in volatile
        }
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def test_blocked_defender_defers_the_failed_attack_to_the_owning_tier(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_source(tmp_path, monkeypatch)

    assert run.rc == 3
    assert run.summary["status"] == "incomplete"
    round_summary = run.summary["rounds"][0]
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    record = run.summary["attack_deferral"]
    assert round_summary["attack_deferral"] == record
    assert record["status"] == "proposed"
    assert record["attack_id"] == "race_a"
    assert record["source_tier_id"] == "t0"
    assert record["destination_tier_id"] == "t1"
    assert record["named_paths"] == ["quill/engine.py"]
    assert record["name_sources"] == ["defender_report"]
    assert record["reason_kind"] == "defender_blocked"
    assert record["block_reason_kind"] == "cannot_fix"
    assert record["block_reason_source"] == "typed"
    assert record["tier_dag_digest"] == str(hash_record(_two_tier_dag()))
    assert record["admission_record"]["requirement_bindings"][0][
        "requirement_ref"
    ] == _AUTHORITY_REQUIREMENT
    assert record["finding"]["attack_spec"]["oracle"] == (
        "The race_a invariant remains true."
    )
    proposed = [
        event for event in run.events
        if event.get("status") == "attack_deferral_proposed"
    ]
    assert proposed == [{
        "round": 0,
        "status": "attack_deferral_proposed",
        "attack_id": "race_a",
        "destination_tier_id": "t1",
        "named_path_count": 1,
        "name_sources": ["defender_report"],
    }]
    statuses = [event.get("status") for event in run.events]
    assert statuses.index("defender_block_reason") < statuses.index(
        "attack_deferral_proposed"
    ) < statuses.index("defender_implementer_terminal")


def test_without_the_capability_nothing_changes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    with_capability = _run_source(tmp_path / "on", monkeypatch)
    without = _run_source(tmp_path / "off", monkeypatch, capability=False)

    assert without.rc == 3
    assert "attack_deferral" not in without.summary
    assert "attack_deferral" not in without.summary["rounds"][0]
    assert not any(
        "attack_deferral" in json.dumps(event) for event in without.events
        if event.get("status") != "attack_deferral_declined"
    )
    # The capability adds only the record and its event, in place of the
    # typed decline the run without it records.
    on = _strip_volatile(with_capability.summary)
    on.pop("attack_deferral")
    on["rounds"][0].pop("attack_deferral")
    off = _strip_volatile(without.summary)
    assert off["rounds"][0].pop("attack_deferral_declined") == "not_enabled"
    assert on == off
    assert [
        event.get("status") for event in with_capability.events
        if event.get("status") != "attack_deferral_proposed"
    ] == [
        event.get("status") for event in without.events
        if event.get("status") != "attack_deferral_declined"
    ]


@pytest.mark.parametrize(("case", "kwargs"), [
    ("last_tier", {"dag": _single_tier_dag()}),
    ("sibling_only", {"dag": _two_tier_dag(chained=False)}),
    ("names_nothing_later", {"report": "BLOCKED: file needs more work."}),
    ("names_own_test_file", {
        "dag": _two_tier_dag(later_scope=("tests/",)),
        "report": "BLOCKED: tests/test_breach.py::test_race_a is wrong.",
    }),
    ("two_admitted_attacks", {"attacks": ("race_a", "race_b")}),
    ("defender_wrote", {"defender_writes": True}),
])
def test_no_destination_halts_as_today(
    tmp_path: Path,
    monkeypatch,
    case: str,
    kwargs: dict,
) -> None:
    if case == "two_admitted_attacks":
        kwargs = {
            **kwargs,
            "reason": _reason_response([
                _reason_finding("race_a", "cannot_fix", excerpt="may not write"),
                _reason_finding("race_b", "cannot_fix", excerpt="may not write"),
            ]),
        }
    run = _run_source(tmp_path, monkeypatch, **kwargs)

    assert run.rc == 3
    assert run.summary["status"] == "incomplete"
    assert "attack_deferral" not in run.summary
    assert "attack_deferral_discarded" not in run.summary
    assert all("attack_deferral" not in item for item in run.summary["rounds"])


@pytest.mark.parametrize(("reason", "kind", "source"), [
    (
        _reason_response([_reason_finding(
            "race_a", "disputes_attack",
            excerpt="the fix belongs in quill/engine.py",
        )]),
        "disputes_attack", "typed",
    ),
    (_cannot_fix(), "cannot_fix", "typed"),
    ('{"not": "a verdict"}', "cannot_fix", "defaulted"),
    (_reason_response([], decision="revise"), "cannot_fix", "defaulted"),
])
def test_deferral_fires_whatever_the_recorded_reason(
    tmp_path: Path,
    monkeypatch,
    reason: str,
    kind: str,
    source: str,
) -> None:
    run = _run_source(tmp_path, monkeypatch, reason=reason)

    record = run.summary["attack_deferral"]
    assert record["destination_tier_id"] == "t1"
    assert record["block_reason_kind"] == kind
    assert record["block_reason_source"] == source


def _owed_record(*, dag: TierDAG, attack_id: str = "race_a") -> dict:
    from crucible.workflows import _attack_deferral

    return _attack_deferral.validate_record({
        "schema_version": _attack_deferral.ATTACK_DEFERRAL_SCHEMA,
        "attack_id": attack_id,
        "source_tier_id": "t0",
        "source_round": 0,
        "destination_tier_id": "t1",
        "named_paths": ["file"],
        "name_sources": ["defender_report"],
        "reason_kind": "defender_blocked",
        "block_reason_kind": "cannot_fix",
        "block_reason_source": "typed",
        "tier_dag_digest": str(hash_record(dag)),
        "finding": {
            "id": attack_id,
            "severity": "High",
            "category": "correctness",
            "criterion_id": "correctness",
            "suggested_action": None,
            "evidence": [{
                "kind": "source_excerpt",
                "location": "file",
                "excerpt": "+new",
                "source_id": "artifact",
            }],
            "attack_spec": {
                "setup": "Construct the changed component.",
                "stimulus": f"Exercise the {attack_id} boundary.",
                "oracle": f"The {attack_id} invariant remains true.",
            },
        },
        "admission_record": {
            "attack_id": attack_id,
            "classification": "compatible",
            "original_authority_relation": "compatible",
            "entailment": "entailed",
            "slice_ids": ["source-fix"],
            "citations": [],
            "requirement_bindings": [{
                "slice_id": "source-fix",
                "requirement_index": 0,
                "requirement_ref": _AUTHORITY_REQUIREMENT,
            }],
        },
        "report_sha256": None,
        "attack_test_sha256": None,
        "status": "pending",
        "status_reason": None,
        "observed_by_run": None,
    })


def _destination_dag() -> TierDAG:
    # The later tier owns the changed file the destination breach attacks.
    return TierDAG(tiers=(
        Tier(
            tier_id="t0",
            slices=(Slice(id="source-fix", directive=dataclasses.replace(
                _authority_directive(),
                files_in_scope=(),
                creates_paths=("quill/store.py",),
            )),),
            depends_on=(),
        ),
        Tier(
            tier_id="t1",
            slices=(Slice(
                id="engine-fix",
                directive=_engine_directive(("file",)),
            ),),
            depends_on=("t0",),
        ),
    ))


def test_packet_without_owed_attacks_keeps_its_bytes() -> None:
    from crucible.workflows.breach import encode_breach_authority

    encoded, digest = encode_breach_authority(
        tier_id="t0",
        issue_text=_AUTHORITY_ISSUE,
        slice_directives=(_authority_directive(),),
    )
    again, again_digest = encode_breach_authority(
        tier_id="t0",
        issue_text=_AUTHORITY_ISSUE,
        slice_directives=(_authority_directive(),),
        owed_attacks=(),
    )
    assert (encoded, digest) == (again, again_digest)
    assert b"owed_attacks" not in encoded


@pytest.mark.parametrize("mutation", [
    "wrong_destination", "pending_status", "duplicate", "empty_list",
    "too_many",
])
def test_packet_rejects_malformed_owed_attacks(mutation: str) -> None:
    from crucible.workflows import breach as breach_mod

    record = _owed_record(dag=_destination_dag())
    owed: list[dict] = [record]
    if mutation == "wrong_destination":
        owed = [{**record, "destination_tier_id": "t9"}]
    elif mutation == "pending_status":
        owed = [{**record, "status": "unobserved"}]
    elif mutation == "duplicate":
        owed = [record, {**record, "source_tier_id": "tz"}]
    encoded = json.dumps({
        "schema_version": breach_mod._BREACH_AUTHORITY_SCHEMA,
        "tier_id": "t1",
        "issue_text": _AUTHORITY_ISSUE,
        "slices": [{
            "slice_id": "engine-fix",
            "directive": breach_mod._breach_authority_directive_payload(
                _engine_directive(("file",)),
            ),
        }],
        "owed_attacks": (
            [] if mutation == "empty_list"
            else [record] * 9 if mutation == "too_many"
            else owed
        ),
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError):
        breach_mod._parse_breach_authority_payload(
            json.loads(encoded),
            encoded=encoded,
            digest=breach_mod.breach_authority_digest(encoded),
        )


@pytest.mark.parametrize("mutation", ["digest", "source", "named_paths"])
def test_owed_attack_must_recompute_against_the_plan(mutation: str) -> None:
    from crucible.workflows import breach as breach_mod

    dag = _destination_dag()
    record = _owed_record(dag=dag)
    if mutation == "digest":
        record = {**record, "tier_dag_digest": "sha256:" + "0" * 64}
    elif mutation == "source":
        record = {**record, "source_tier_id": "t1", "destination_tier_id": "t1"}
    else:
        record = {**record, "named_paths": ["quill/store.py"]}
    authority = breach_mod.BreachAuthority(
        digest="sha256:" + "0" * 64,
        tier_id="t1",
        issue_text=_AUTHORITY_ISSUE,
        slices=(),
        encoded=b"{}",
        owed_attacks=(record,),
    )

    class _Spec:
        tier_dag = dag

    with pytest.raises(ValueError):
        breach_mod._validate_owed_attacks(authority, _Spec())


def test_owed_attack_is_required_even_when_the_breaker_passes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from crucible.workflows import breach as breach_mod

    dag = _destination_dag()
    corpus, diff = _setup_corpus(
        tmp_path, intent=_AUTHORITY_ISSUE, tier_dag=dag,
    )
    scripted = ScriptedBackend([
        _breaker_clean(),
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ])
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: scripted,
    )
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    rc = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *_authority_args(
            tmp_path,
            tier_id="t1",
            directive=_engine_directive(("file",)),
            owed_attacks=(_owed_record(dag=dag),),
        ),
    ])
    summary, _outcome, events = _breach_run_files(corpus)

    assert summary["status"] != "no_attacks"
    statuses = [event.get("status") for event in events]
    assert "owed_attacks_only" in statuses
    round_summary = summary["rounds"][0]
    assert round_summary["admitted_findings"] == 1
    owed_admission = [
        item for item in round_summary["authority_admissions"]
        if item.get("owed_from")
    ]
    assert owed_admission[0]["owed_from"] == {"tier_id": "t0", "round": 0}
    mutating = [
        call for call in scripted.calls
        if "# BREACH TEST AUTHOR" in call.user
        or "# BREACH DEFENDER" in call.user
    ]
    assert mutating and all("race_a" in call.user for call in mutating)
    assert all(_AUTHORITY_REQUIREMENT in call.user for call in mutating)
    assert summary["authority_view"]["owed_attacks"] == [
        {"attack_id": "race_a", "source_tier_id": "t0"},
    ]
    # The real Judge path accepts the owed attack observed passing.
    assert summary["status"] == "proceed"
    assert rc == 0
    assert summary["owed_attacks"] == [{
        "attack_id": "race_a",
        "source_tier_id": "t0",
        "status": "observed",
    }]
    assert "attack_deferral" not in summary


def test_owed_attack_passing_beside_a_new_failure_takes_the_new_failure_turn(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from crucible.workflows import breach as breach_mod

    dag = _destination_dag()
    corpus, diff = _setup_corpus(
        tmp_path, intent=_AUTHORITY_ISSUE, tier_dag=dag,
    )
    scripted = ScriptedBackend(
        [
            _breaker_clean(),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_pass_from_ledger("race_a"),
        ],
        mutate_production=True,
    )
    original_invoke = scripted.invoke
    defender_prompts: list[str] = []

    def invoke(invocation: Invocation) -> InvocationResult:
        result = original_invoke(invocation)
        if "# BREACH DEFENDER — production fix" in invocation.user:
            defender_prompts.append(invocation.user)
            if len(defender_prompts) > 1:
                (Path.cwd() / "file").write_text(
                    "defender-repaired\n", encoding="utf-8",
                )
        return result

    scripted.invoke = invoke
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: scripted,
    )
    # In a task container, where the round's recovery turns exist.
    monkeypatch.setattr(
        breach_mod,
        "_load_deepswe_metadata",
        lambda _path: {"container_id": "cid", "language": "python"},
    )
    monkeypatch.setattr(
        breach_mod,
        "validate_breach_observation_runner",
        lambda *args, **kwargs: None,
    )
    # The source tier never landed in this corpus; its landing is not this
    # test's subject, so the container gate's declared surface is the
    # destination tier's own directive.
    monkeypatch.setattr(
        breach_mod._build_verify,
        "accepted_plan_verification_directives",
        lambda *_args, **_kwargs: (dag.tiers[1].slices[0].directive,),
    )
    monkeypatch.setattr(
        breach_mod._build_verify,
        "accepted_predecessor_verification_reference",
        lambda *_args, **_kwargs: None,
    )
    outcomes = iter((
        _attack_gate(race_a="FAILED"),
        # The owed attack passes; the runner names one new failure.
        _with_new_failures(
            _structural_gate(
                "tests/test_breach.py::test_race_a PASSED", valid=True,
            ),
            _NEW_FAILURE_WIDGET,
        ),
        _attack_gate(race_a="PASSED"),
        *_spare_success_gates(),
    ))
    gate_slices: list[str] = []

    def gate(*_args, **kwargs):
        gate_slices.append(str(kwargs.get("slice_id", "")))
        return next(outcomes)

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(gate),
    )
    monkeypatch.chdir(tmp_path)

    rc = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *_authority_args(
            tmp_path,
            tier_id="t1",
            directive=_engine_directive(("file",)),
            owed_attacks=(_owed_record(dag=dag),),
        ),
    ])
    summary, _outcome, events = _breach_run_files(corpus)

    # The owed attack is the round's admitted attack; its passing row lets
    # the new-failure turn run, naming only the runner's new failure.
    assert "owed_attacks_only" in [event.get("status") for event in events]
    assert len(defender_prompts) == 2
    assert "NEW-FAILURE REPAIR (attempt 1)" in defender_prompts[1]
    assert _NEW_FAILURE_WIDGET in defender_prompts[1]
    # Pre-fix, post-fix, the new turn's replay, then the shipping gate.
    assert len(gate_slices) == 4
    assert [
        event.get("failing_test_ids") for event in events
        if event.get("status") == "defender_new_failure_repair"
    ] == [[_NEW_FAILURE_WIDGET]]
    record = summary["rounds"][0]["defender_new_failure_repair"]
    assert record["ids_before"] == [_NEW_FAILURE_WIDGET]
    assert record["result"] == "passed"
    # The owed-row check is unchanged: observed passing, then accepted.
    assert summary["status"] == "proceed"
    assert rc == 0
    assert summary["owed_attacks"] == [{
        "attack_id": "race_a",
        "source_tier_id": "t0",
        "status": "observed",
    }]


def _deferral_inputs(**overrides) -> dict:
    from assay import AttackSpec, Evidence, Finding

    from crucible.workflows import breach as breach_mod

    dag = _two_tier_dag()

    class _Spec:
        tier_dag = dag

    finding = Finding(
        id="race_a", severity="High", category="correctness",
        evidence=(Evidence("source_excerpt", "file", "+new"),),
        suggested_action=None, source="llm", criterion_id="correctness",
        attack_spec=AttackSpec("s", "t", "o"),
    )
    inputs = {
        "capability": True,
        "authority": breach_mod.BreachAuthority(
            digest="sha256:" + "0" * 64, tier_id="t0",
            issue_text=_AUTHORITY_ISSUE, slices=(), encoded=b"{}",
        ),
        "spec": _Spec(),
        "round_number": 0,
        "block_reason_ids": ("race_a",),
        "block_reason": {"attack_reasons": [{
            "attack_id": "race_a", "reason_kind": "cannot_fix",
            "reason_source": "defaulted",
        }]},
        "admitted_ids_all_rounds": frozenset({"race_a"}),
        "owed_ids": frozenset(),
        "finding": finding,
        "admission_record": {
            "attack_id": "race_a", "classification": "compatible",
            "requirement_bindings": [{
                "slice_id": "source-fix", "requirement_index": 0,
                "requirement_ref": _AUTHORITY_REQUIREMENT,
            }],
        },
        "load_report": lambda: _ENGINE_REPORT,
        "load_attack_test_text": lambda: "",
        "test_files_rel": ("tests/test_breach.py",),
    }
    inputs.update(overrides)
    return inputs


@pytest.mark.parametrize("override", [
    {"capability": False},
    {"authority": None},
    {"block_reason_ids": ()},
    {"owed_ids": frozenset({"race_z"})},
    {"admitted_ids_all_rounds": frozenset({"race_a", "race_b"})},
    {"finding": None},
    {"admission_record": None},
    {"block_reason": None},
])
def test_each_typed_check_keeps_the_halt(override: dict) -> None:
    from crucible.workflows import breach as breach_mod

    assert breach_mod._blocked_attack_deferral(
        **_deferral_inputs(),
    ) is not None
    assert breach_mod._blocked_attack_deferral(
        **_deferral_inputs(**override),
    ) is None


def test_texts_are_read_only_after_the_typed_checks() -> None:
    from crucible.workflows import breach as breach_mod

    def unread() -> str:
        raise AssertionError("text read before the typed checks held")

    assert breach_mod._blocked_attack_deferral(**_deferral_inputs(
        capability=False, load_report=unread, load_attack_test_text=unread,
    )) is None

    def broken() -> str:
        raise OSError("unreadable")

    # An unreadable report names nothing, so the run halts as today.
    assert breach_mod._blocked_attack_deferral(**_deferral_inputs(
        load_report=broken, load_attack_test_text=broken,
    )) is None


def test_typed_dispute_switch_is_off() -> None:
    from crucible.workflows import breach as breach_mod

    assert breach_mod._dispute_takes_judge_route({"attack_reasons": [{
        "attack_id": "race_a", "reason_kind": "disputes_attack",
        "reason_source": "typed",
    }]}) is False


def test_round_summary_has_no_deferral_key_unless_proposed() -> None:
    from crucible.workflows import breach as breach_mod

    state = breach_mod._RoundState(round_index=0)
    assert "attack_deferral" not in breach_mod._round_state_summary(state)


def _run_cut(tmp_path: Path, monkeypatch, responses, *, owed: bool,
             capability: bool = False):
    from crucible.workflows import breach as breach_mod

    from .test_workflows_breach import (
        _patch_backend,
        _patch_successful_shipping_gate,
    )
    from .test_workflows_breach_output_limit import _OpenWeightScriptedBackend

    dag = _destination_dag() if owed else _two_tier_dag()
    corpus, diff = _setup_corpus(
        tmp_path, intent=_AUTHORITY_ISSUE, tier_dag=dag,
    )
    source_before = (tmp_path / "file").read_bytes()
    scripted = _OpenWeightScriptedBackend(responses, mutate_production=True)
    _patch_backend(monkeypatch, scripted)
    _patch_successful_shipping_gate(monkeypatch)
    monkeypatch.chdir(tmp_path)
    argv = [
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        "--response-retry-budget", "2",
        *(
            _authority_args(
                tmp_path, tier_id="t1",
                directive=_engine_directive(("file",)),
                owed_attacks=(_owed_record(dag=dag),),
            )
            if owed else _authority_args(tmp_path)
        ),
    ]
    rc = (
        breach_mod.main(argv, attack_deferral=True)
        if capability else breach_mod.main(argv)
    )
    summary, outcome, events = _breach_run_files(corpus)
    assert not any(
        "# BREACH TEST AUTHOR" in call.user or "# BREACH DEFENDER" in call.user
        for call in scripted.calls
    )
    assert (tmp_path / "file").read_bytes() == source_before
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    return rc, summary, outcome, events


def _engine_authority(relation: str) -> str:
    return _authority_response(
        {"race_b": relation},
        location_overrides={"race_b": "slice:engine-fix"},
        excerpt_overrides={"race_b": _ENGINE_REQUIREMENT},
    )


@pytest.mark.parametrize(("site", "status"), [
    ("breaker", "inconclusive_breaker"),
    ("authority", "inconclusive_authority"),
    ("entailment", "inconclusive_authority"),
])
def test_owed_attack_is_unobserved_when_a_round_ends_on_an_output_cut(
    tmp_path: Path,
    monkeypatch,
    site: str,
    status: str,
) -> None:
    from .test_workflows_breach_output_limit import _CUT

    responses = {
        "breaker": [_CUT, _CUT],
        "authority": [_breaker_with_attacks("race_b"), _CUT, _CUT],
        "entailment": [
            _breaker_with_attacks("race_b"),
            _engine_authority("inconclusive"),
            _CUT,
            _CUT,
        ],
    }[site]
    rc, summary, outcome, _events = _run_cut(
        tmp_path, monkeypatch, responses, owed=True,
    )

    # The cut keeps its own typing; the owed attack is never run, so it is
    # reported unobserved and nothing is written or defended.
    assert rc == 3
    assert summary["status"] == status
    assert outcome["terminal_class"] == "inconclusive"
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["round_cause"] == "output_limit"
    assert round_summary["sdk_transport_failure"] is False
    assert summary["owed_attacks"] == [{
        "attack_id": "race_a",
        "source_tier_id": "t0",
        "status": "unobserved",
    }]
    assert "attack_deferral" not in summary
    assert "attack_deferral" not in round_summary


def test_a_round_ended_by_an_output_cut_never_proposes_a_deferral(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from .test_workflows_breach_output_limit import _CUT

    rc, summary, _outcome, events = _run_cut(
        tmp_path, monkeypatch,
        [_breaker_with_attacks("race_a"), _CUT, _CUT],
        owed=False, capability=True,
    )

    # The cut ends the breach before any Defender turn, so the capability
    # has nothing to propose and no proposal is discarded.
    assert rc == 3
    assert summary["status"] == "inconclusive_authority"
    assert [item.get("round_cause") for item in summary["rounds"]] == [
        "output_limit",
    ]
    assert "attack_deferral" not in summary
    assert "attack_deferral_discarded" not in summary
    assert not any(
        event.get("status") == "attack_deferral_proposed" for event in events
    )


# ----------------------------------------------------------------------
# Typed decline reason: recorded only, never read for control.
# ----------------------------------------------------------------------


def _three_cannot_fix() -> str:
    return _reason_response([
        _reason_finding(aid, "cannot_fix", excerpt="may not write")
        for aid in ("race_a", "race_b", "race_c")
    ])


def _declined_events(events: list) -> list:
    return [
        event for event in events
        if event.get("status") == "attack_deferral_declined"
    ]


def _reject_validation(*_args, **_kwargs):
    raise ValueError("schema")


def _dispute_route(_block_reason) -> bool:
    return True


@pytest.mark.parametrize(("override", "patch", "code"), [
    ({"capability": False}, None, "not_enabled"),
    ({"authority": None}, None, "not_canonical_tier"),
    ({"authority": "selected_slices"}, None, "not_canonical_tier"),
    ({"spec": object()}, None, "no_tier_dag"),
    ({"block_reason_ids": ()}, None, "no_blocked_unchanged_failure"),
    ({}, ("_dispute_takes_judge_route", _dispute_route),
     "dispute_takes_judge_route"),
    ({"owed_ids": frozenset({"race_z"})}, None, "tier_owes_attacks"),
    ({
        "block_reason_ids": ("race_a", "race_b"),
        "admitted_ids_all_rounds": frozenset({"race_a", "race_b"}),
    }, None, "multiple_failed_attacks"),
    ({"admitted_ids_all_rounds": frozenset({"race_a", "race_b"})}, None,
     "other_admitted_attack"),
    ({"finding": None}, None, "finding_or_admission_missing"),
    ({"admission_record": None}, None, "finding_or_admission_missing"),
    ({"block_reason": None}, None, "reason_record_missing"),
    ({"spec": "single"}, None, "last_tier"),
    ({"load_report": lambda: "BLOCKED: file needs more work."}, None,
     "no_named_later_path"),
    ({}, ("validate_record", _reject_validation), "invalid_record"),
])
def test_each_decline_exit_returns_its_typed_reason(
    monkeypatch,
    override: dict,
    patch,
    code: str,
) -> None:
    from crucible.workflows import _attack_deferral
    from crucible.workflows import breach as breach_mod

    override = dict(override)
    if override.get("authority") == "selected_slices":
        override["authority"] = dataclasses.replace(
            _deferral_inputs()["authority"], authority_kind="selected_slices",
        )
    if override.get("spec") == "single":
        class _Single:
            tier_dag = _single_tier_dag()

        override["spec"] = _Single()
    if patch is not None:
        name, replacement = patch
        target = _attack_deferral if name == "validate_record" else breach_mod
        monkeypatch.setattr(target, name, replacement)
    inputs = _deferral_inputs(**override)

    assert code in breach_mod._ATTACK_DEFERRAL_DECLINE_REASONS
    assert breach_mod._blocked_attack_deferral_with_reason(**inputs) == (
        None, code,
    )
    # The existing form still returns only the proposal.
    assert breach_mod._blocked_attack_deferral(**inputs) is None


def test_a_proposal_carries_no_decline_reason() -> None:
    from crucible.workflows import breach as breach_mod

    record, reason = breach_mod._blocked_attack_deferral_with_reason(
        **_deferral_inputs(),
    )
    assert reason is None
    assert record is not None
    assert breach_mod._blocked_attack_deferral(**_deferral_inputs()) == record


def test_decline_reasons_are_a_closed_list() -> None:
    from crucible.workflows import breach as breach_mod

    # One code per exit of the proposal step, one for a terminal reply in a
    # recovery turn; no free text.
    assert breach_mod._ATTACK_DEFERRAL_DECLINE_REASONS == frozenset({
        "not_enabled", "not_canonical_tier", "no_tier_dag",
        "no_blocked_unchanged_failure", "dispute_takes_judge_route",
        "tier_owes_attacks", "multiple_failed_attacks",
        "other_admitted_attack", "finding_or_admission_missing",
        "reason_record_missing", "last_tier", "no_named_later_path",
        "invalid_record", "terminal_in_recovery",
    })


def test_blocked_round_with_three_failed_attacks_records_its_decline(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_source(
        tmp_path, monkeypatch,
        attacks=("race_a", "race_b", "race_c"),
        reason=_three_cannot_fix(),
    )

    # The halt is the same halt as before; only the reason is new.
    assert run.rc == 3
    assert run.summary["status"] == "incomplete"
    round_summary = run.summary["rounds"][0]
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert round_summary["attack_deferral_declined"] == (
        "multiple_failed_attacks"
    )
    assert "attack_deferral" not in round_summary
    assert "attack_deferral" not in run.summary
    assert "attack_deferral_declined" not in run.summary
    assert _declined_events(run.events) == [{
        "round": 0,
        "status": "attack_deferral_declined",
        "reason": "multiple_failed_attacks",
    }]
    statuses = [event.get("status") for event in run.events]
    assert statuses.index("defender_block_reason") < statuses.index(
        "attack_deferral_declined"
    ) < statuses.index("defender_implementer_terminal")


def test_decline_and_proposal_of_one_round_differ_only_by_their_record(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / "proposed").mkdir()
    (tmp_path / "declined").mkdir()
    (tmp_path / "off").mkdir()
    proposed = _run_source(tmp_path / "proposed", monkeypatch)
    declined = _run_source(
        tmp_path / "declined", monkeypatch,
        report="BLOCKED: the fix needs a module this slice may not write.",
    )
    off = _run_source(tmp_path / "off", monkeypatch, capability=False)

    # A proposed deferral records no decline.
    assert proposed.summary["rounds"][0]["attack_deferral"]["status"] == (
        "proposed"
    )
    assert "attack_deferral_declined" not in proposed.summary["rounds"][0]
    assert _declined_events(proposed.events) == []
    assert declined.summary["rounds"][0]["attack_deferral_declined"] == (
        "no_named_later_path"
    )
    assert off.summary["rounds"][0]["attack_deferral_declined"] == (
        "not_enabled"
    )
    # The same scripted round: with the decline site reached, the round adds
    # exactly the one key and one event, and nothing else moves.
    on = _strip_volatile(proposed.summary)
    on.pop("attack_deferral")
    on["rounds"][0].pop("attack_deferral")
    for other in (declined, off):
        stripped = _strip_volatile(other.summary)
        stripped["rounds"][0].pop("attack_deferral_declined")
        assert stripped == on
        assert [
            event.get("status") for event in other.events
            if event.get("status") != "attack_deferral_declined"
        ] == [
            event.get("status") for event in proposed.events
            if event.get("status") != "attack_deferral_proposed"
        ]
        assert len(_declined_events(other.events)) == 1


@pytest.mark.parametrize(
    ("recovery_kind", "expected_gate_calls"),
    [("empty", 1), ("no_progress", 2)],
)
def test_terminal_reply_inside_a_recovery_turn_records_its_decline(
    tmp_path: Path,
    monkeypatch,
    recovery_kind: str,
    expected_gate_calls: int,
) -> None:
    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome

    from .test_workflows_breach import _patch_backend

    corpus, diff = _setup_corpus(tmp_path)
    source = tmp_path / "file"
    source_before = source.read_bytes()
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
        _implementation_response(),
        _implementation_response(),
    ])
    original_invoke = scripted.invoke
    defender_calls = 0

    def block_recovery(invocation: Invocation) -> InvocationResult:
        nonlocal defender_calls
        if "# BREACH DEFENDER — production fix" not in invocation.user:
            return original_invoke(invocation)
        defender_calls += 1
        if defender_calls == 2:
            scripted.calls.append(invocation)
            scripted._responses.pop(0)
            source.write_text("blocked-retry-partial\n", encoding="utf-8")
            return _blocked_implementation_result(invocation)
        scripted.mutate_production = recovery_kind == "no_progress"
        return original_invoke(invocation)

    scripted.invoke = block_recovery
    _patch_backend(monkeypatch, scripted)
    monkeypatch.setattr(
        breach_mod,
        "_load_deepswe_metadata",
        lambda _path: {"container_id": "cid", "language": "python"},
    )
    monkeypatch.setattr(
        breach_mod,
        "validate_breach_observation_runner",
        lambda *args, **kwargs: None,
    )
    failed = BuildVerifyOutcome(
        "verify_failed",
        build=None,
        verify=_runner_result(
            "tests/test_breach.py::test_race_a FAILED",
            returncode=1,
        ),
    )
    gate_calls = 0

    def counted_gate(*_args, **_kwargs):
        nonlocal gate_calls
        gate_calls += 1
        return failed

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(counted_gate),
    )
    monkeypatch.chdir(tmp_path)

    assert breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
    ]) == 3
    assert defender_calls == 2
    assert gate_calls == expected_gate_calls
    assert source.read_bytes() == source_before
    summary, _outcome, events = _breach_run_files(corpus)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert round_summary["attack_deferral_declined"] == "terminal_in_recovery"
    assert "attack_deferral" not in round_summary
    assert _declined_events(events) == [{
        "round": 0,
        "status": "attack_deferral_declined",
        "reason": "terminal_in_recovery",
    }]
    statuses = [event.get("status") for event in events]
    assert "defender_block_reason" not in statuses
    assert "attack_deferral_proposed" not in statuses
    assert statuses.index("attack_deferral_declined") < next(
        index for index, event in enumerate(events)
        if event.get("status") == "defender_implementer_terminal"
        and event.get("recovery") == recovery_kind
    )


_ROUND_SUMMARY_KEYS = frozenset({
    "round", "breaker_findings", "advisory_findings_count",
    "advisory_findings", "admitted_findings", "authority_digest",
    "authority_admissions", "authority_errors", "authority_repairs",
    "defender_classification", "defender_files_modified",
    "defender_diff_ref", "workspace_diff_ref", "test_author_classification",
    "test_author_terminal_disposition", "test_author_attempts",
    "test_author_completion_attempts", "test_author_repair_attempts",
    "test_author_missing_node_completion_attempts",
    "defender_recovery_attempts", "defender_terminal_disposition",
    "pre_fix_classification", "post_fix_classification", "attack_ledger",
    "observation_failure", "judge_findings", "dismissed_attack_ids",
    "build_classification", "cost_usd", "accounting_debt",
    "sdk_transport_failure", "skip_reason",
})


def test_round_summary_adds_the_decline_key_only_when_set() -> None:
    from crucible.workflows import breach as breach_mod

    state = breach_mod._RoundState(round_index=0)
    plain = breach_mod._round_state_summary(state)
    assert set(plain) == _ROUND_SUMMARY_KEYS
    state.attack_deferral_declined = "multiple_failed_attacks"
    declined = breach_mod._round_state_summary(state)
    assert set(declined) - set(plain) == {"attack_deferral_declined"}
    declined.pop("attack_deferral_declined")
    assert json.dumps(declined, sort_keys=True) == json.dumps(
        plain, sort_keys=True,
    )


def _proceed_run(tmp_path: Path, monkeypatch):
    from crucible.workflows import breach as breach_mod

    dag = _destination_dag()
    corpus, diff = _setup_corpus(
        tmp_path, intent=_AUTHORITY_ISSUE, tier_dag=dag,
    )
    scripted = ScriptedBackend([
        _breaker_clean(),
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ])
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: scripted,
    )
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)
    rc = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *_authority_args(
            tmp_path,
            tier_id="t1",
            directive=_engine_directive(("file",)),
            owed_attacks=(_owed_record(dag=dag),),
        ),
    ], attack_deferral=True)
    summary, _outcome, events = _breach_run_files(corpus)
    assert rc == 0
    assert summary["status"] == "proceed"
    return summary, events


def _cut_run(tmp_path: Path, monkeypatch):
    from .test_workflows_breach_output_limit import _CUT

    rc, summary, _outcome, events = _run_cut(
        tmp_path, monkeypatch,
        [_breaker_with_attacks("race_a"), _CUT, _CUT],
        owed=False, capability=True,
    )
    assert rc == 3
    return summary, events


@pytest.mark.parametrize("scenario", ["defender_done", "output_cut"])
def test_a_round_that_never_reaches_the_decline_keeps_its_bytes(
    tmp_path: Path,
    monkeypatch,
    scenario: str,
) -> None:
    from crucible.workflows import breach as breach_mod

    run = {"defender_done": _proceed_run, "output_cut": _cut_run}[scenario]
    (tmp_path / "plain").mkdir()
    (tmp_path / "guarded").mkdir()
    plain_summary, plain_events = run(tmp_path / "plain", monkeypatch)

    def unreachable(**_kwargs):
        raise AssertionError("the decline site was reached")

    monkeypatch.setattr(
        breach_mod, "_blocked_attack_deferral_with_reason", unreachable,
    )
    guarded_summary, guarded_events = run(tmp_path / "guarded", monkeypatch)

    # Same scripted round, run once more with the decline site made fatal:
    # it is never reached, and the round keeps its key set and events.
    assert _strip_volatile(guarded_summary) == _strip_volatile(plain_summary)
    assert [event.get("status") for event in guarded_events] == [
        event.get("status") for event in plain_events
    ]
    for summary in (plain_summary, guarded_summary):
        assert "attack_deferral_declined" not in summary
        for round_summary in summary["rounds"]:
            assert set(round_summary) - _ROUND_SUMMARY_KEYS <= {
                "transport_reask", "defender_block_reason", "round_cause",
                "attack_deferral",
            }
    assert _declined_events(plain_events) == []
