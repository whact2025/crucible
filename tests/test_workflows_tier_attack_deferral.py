# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tier side of deferring a failed attack to the tier that owns its files.

A tier run with the Architect's ledger accepts a breach's deferral proposal
only after recomputing it from the breach's own round records; it then
writes the record ``pending`` and continues on its own gated bytes. Without
a ledger, or with any mismatch, the tier halts ``breach_failed`` as before.
A tier given owed attacks must see each observed passing before its reviews.
The breach child and the gates are deterministic fakes.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from assay.canonical import hash_record
from assay.corpus.runs import RunResult

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows import _attack_deferral
from crucible.workflows._run import open_run_with_capture

from .test_workflows_tier_final_binding import (
    _UnusedBackend,
    _install_successful_final_gate,
    _settle_fake_breach_writer_epoch,
    _setup,
)
from .test_workflows_tier_unobserved import _install_breach

_REQUIREMENT = "Running with --purge must empty the store before reading any input."
_ATTACK = "intent_store_reset_flag_boundary"


def _proposal(dag, **overrides) -> dict:
    record = {
        "schema_version": _attack_deferral.ATTACK_DEFERRAL_SCHEMA,
        "attack_id": _ATTACK,
        "source_tier_id": "t0",
        "source_round": 0,
        "destination_tier_id": "t1",
        "named_paths": ["successor.py"],
        "name_sources": ["defender_report"],
        "reason_kind": "defender_blocked",
        "block_reason_kind": "cannot_fix",
        "block_reason_source": "typed",
        "tier_dag_digest": str(hash_record(dag)),
        "finding": {
            "id": _ATTACK,
            "severity": "High",
            "category": "correctness",
            "criterion_id": "correctness",
            "suggested_action": None,
            "evidence": [{
                "kind": "source_excerpt", "location": "a.py",
                "excerpt": "+x", "source_id": "artifact",
            }],
            "attack_spec": {
                "setup": "Create a store.", "stimulus": "Run with --purge.",
                "oracle": "The store is empty before any input is read.",
            },
        },
        "admission_record": {
            "attack_id": _ATTACK,
            "classification": "compatible",
            "entailment": "entailed",
            "requirement_bindings": [{
                "slice_id": "plan_slice", "requirement_index": 0,
                "requirement_ref": _REQUIREMENT,
            }],
        },
        "report_sha256": "b" * 64,
        "attack_test_sha256": None,
        "status": "proposed",
        "status_reason": None,
        "observed_by_run": None,
    }
    record.update(overrides)
    return record


def _blocked_rounds(proposal: dict, *, extra_admissions=()) -> list[dict]:
    return [{
        "round": 0,
        "admitted_findings": 1,
        "authority_admissions": [
            *extra_admissions, copy.deepcopy(proposal["admission_record"]),
        ],
        "attack_ledger": [],
        "skip_reason": "defender_implementer_terminal",
        "defender_terminal_disposition": "blocked",
        "defender_block_reason": {"attack_reasons": [{
            "attack_id": proposal["attack_id"],
            "reason_kind": "cannot_fix",
            "reason_source": "typed",
        }]},
        "attack_deferral": copy.deepcopy(proposal),
    }]


def _install_halted_child(monkeypatch, corpus, *, rc: int, extra: dict,
                          calls: list[dict], fixed_signature: bool = False):
    """A breach child that restored everything and published ``incomplete``."""

    def _publish(argv, kwargs) -> int:
        calls.append(dict(kwargs))
        with open_run_with_capture(corpus, "breach") as handle:
            _settle_fake_breach_writer_epoch(argv)
            handle.write_summary({
                "status": "incomplete",
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": [],
                "test_file": None,
                **extra,
            })
            handle.finalize(RunResult(status="incomplete", cost_usd=0.0))
        return rc

    if fixed_signature:
        def _child(argv, *, fresh_lineage, development_budget_ledger):
            return _publish(argv, {
                "fresh_lineage": fresh_lineage,
                "development_budget_ledger": development_budget_ledger,
            })
    else:
        def _child(argv, **kwargs):
            return _publish(argv, kwargs)

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _child)


def _run(repo: Path, corpus, tier_id: str, **kwargs) -> int:
    from crucible.workflows.tier import run_tier

    return run_tier(
        spec=corpus.spec_dir,
        tier_id=tier_id,
        cwd=str(repo),
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        review_policy=ReviewPolicy(rubrics=()),
        **kwargs,
    )


def _documents(corpus) -> tuple[dict, dict]:
    run_dir = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    return (
        json.loads((run_dir / "summary.json").read_text()),
        json.loads((run_dir / "outcome.json").read_text()),
    )


def _source(tmp_path: Path, monkeypatch):
    repo, corpus, tier, _slice = _setup(tmp_path, include_successor=True)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    dag = corpus.latest_spec().tier_dag
    return repo, corpus, dag


def _ledger(corpus) -> Path:
    return _attack_deferral.ledger_path(corpus.spec_dir)


def test_accepted_deferral_lands_the_source_tier_with_a_pending_record(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, corpus, dag = _source(tmp_path, monkeypatch)
    proposal = _proposal(dag)
    calls: list[dict] = []
    _install_halted_child(monkeypatch, corpus, rc=3, calls=calls, extra={
        "rounds": _blocked_rounds(proposal), "attack_deferral": proposal,
    })
    gates = _install_successful_final_gate(monkeypatch)

    rc = _run(repo, corpus, "t0", attack_deferral_ledger=_ledger(corpus))

    summary, outcome = _documents(corpus)
    assert calls == [{
        "fresh_lineage": False,
        "development_budget_ledger": None,
        "attack_deferral": True,
    }]
    assert rc == 0, (summary.get("status"), summary.get("error_kind"))
    assert summary["status"] == "complete"
    assert outcome["terminal_class"] == "succeeded"
    assert summary["phase_3_breach"]["status"] == "incomplete"
    assert summary["phase_3_breach"]["attack_deferral"] == {
        "attack_id": _ATTACK, "destination_tier_id": "t1",
    }
    assert summary["attack_deferral"]["status"] == "pending"
    # The tier went on to the post-breach recapture and its final gates.
    assert gates
    ledger = _attack_deferral.load_ledger(_ledger(corpus))
    assert [
        (r["source_tier_id"], r["attack_id"], r["status"]) for r in ledger
    ] == [("t0", _ATTACK, "pending")]


def test_without_a_ledger_the_tier_halts_and_calls_the_child_as_before(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, corpus, dag = _source(tmp_path, monkeypatch)
    proposal = _proposal(dag)
    _install_halted_child(
        monkeypatch, corpus, rc=3, calls=[], fixed_signature=True,
        extra={"rounds": _blocked_rounds(proposal), "attack_deferral": proposal},
    )
    _install_successful_final_gate(monkeypatch)

    assert _run(repo, corpus, "t0") == 1
    summary, _outcome = _documents(corpus)
    assert summary["status"] == "breach_failed"
    assert "attack_deferral" not in summary
    assert "attack_deferral_refused" not in summary
    assert not _ledger(corpus).exists()


def _other_entailed() -> dict:
    return {
        "attack_id": "nested_lock_split",
        "classification": "compatible",
        "entailment": "entailed",
        "requirement_bindings": [],
    }


@pytest.mark.parametrize(("case", "expected"), [
    ("destination", "destination_mismatch"),
    ("digest", "tier_dag_changed"),
    ("source", "source_tier_mismatch"),
    ("round_mismatch", "round_mismatch"),
    ("other_admitted", "other_admitted_attack"),
    ("not_entailed_neighbour", None),
    ("status", "invalid_record"),
    ("exit_code", "breach_outcome_mismatch"),
])
def test_tampered_or_mismatched_proposals_are_refused(
    tmp_path: Path,
    monkeypatch,
    case: str,
    expected: str | None,
) -> None:
    repo, corpus, dag = _source(tmp_path, monkeypatch)
    proposal = _proposal(dag)
    rounds = _blocked_rounds(proposal)
    rc_child = 3
    if case == "destination":
        proposal = _proposal(dag, named_paths=["a.py"])
        rounds = _blocked_rounds(proposal)
    elif case == "digest":
        proposal = _proposal(dag, tier_dag_digest="sha256:" + "0" * 64)
        rounds = _blocked_rounds(proposal)
    elif case == "source":
        proposal = _proposal(dag, source_tier_id="tz")
        rounds = _blocked_rounds(proposal)
    elif case == "round_mismatch":
        rounds[0]["defender_terminal_disposition"] = "incomplete"
    elif case == "other_admitted":
        rounds = _blocked_rounds(
            proposal, extra_admissions=(_other_entailed(),),
        )
    elif case == "not_entailed_neighbour":
        # A candidate-classified record that the entailment gate refused is
        # not admitted, so the proposal stands.
        rounds = _blocked_rounds(proposal, extra_admissions=({
            **_other_entailed(),
            "classification": "exact_root_recheck_routed",
            "entailment": "not_entailed",
        },))
    elif case == "status":
        proposal = _proposal(dag, status="pending")
    elif case == "exit_code":
        rc_child = 1
    _install_halted_child(monkeypatch, corpus, rc=rc_child, calls=[], extra={
        "rounds": rounds, "attack_deferral": proposal,
    })
    _install_successful_final_gate(monkeypatch)

    rc = _run(repo, corpus, "t0", attack_deferral_ledger=_ledger(corpus))
    summary, _outcome = _documents(corpus)
    if expected is None:
        assert rc == 0, summary.get("status")
        assert summary["attack_deferral"]["status"] == "pending"
        return
    assert rc == 1
    assert summary["status"] == "breach_failed"
    assert summary["attack_deferral_refused"] == expected
    assert "attack_deferral" not in summary
    assert not _ledger(corpus).exists()


def test_same_attack_owed_by_another_source_is_refused(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, corpus, dag = _source(tmp_path, monkeypatch)
    proposal = _proposal(dag)
    _attack_deferral.write_ledger(_ledger(corpus), [{
        **proposal, "source_tier_id": "tq", "status": "pending",
    }])
    _install_halted_child(monkeypatch, corpus, rc=3, calls=[], extra={
        "rounds": _blocked_rounds(proposal), "attack_deferral": proposal,
    })
    _install_successful_final_gate(monkeypatch)

    assert _run(repo, corpus, "t0", attack_deferral_ledger=_ledger(corpus)) == 1
    summary, _outcome = _documents(corpus)
    assert summary["status"] == "breach_failed"
    assert summary["attack_deferral_refused"] == "owed_attack_id_collision"


def test_owed_attacks_need_breach_authority_and_a_ledger(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, corpus, dag = _source(tmp_path, monkeypatch)
    owed = {**_proposal(dag), "status": "pending"}

    assert _run(repo, corpus, "t1", owed_attacks=(owed,)) == 2
    _summary, outcome = _documents(corpus)
    assert outcome["error_kind"] == "owed_attacks_without_breach_authority"


@pytest.mark.parametrize("observed", [True, False])
def test_destination_requires_each_owed_attack_observed(
    tmp_path: Path,
    monkeypatch,
    observed: bool,
) -> None:
    from crucible.workflows import tier as tier_mod

    # One tier receiving an attack owed by a tier outside this run.
    repo, corpus, tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    dag = corpus.latest_spec().tier_dag
    owed = {
        **_proposal(
            dag, source_tier_id="tq", destination_tier_id="t0",
            named_paths=["a.py"],
        ),
        "status": "pending",
    }
    _attack_deferral.write_ledger(_ledger(corpus), [owed])
    _install_breach(
        monkeypatch, repo, corpus,
        extra={"owed_attacks": [{
            "attack_id": _ATTACK,
            "source_tier_id": "tq",
            "status": "observed" if observed else "unobserved",
        }]},
        ledger=[{
            "attack_id": _ATTACK,
            "pre_fix": {"status": "failed"},
            "post_fix": {"status": "passed" if observed else "failed"},
        }],
    )
    _install_successful_final_gate(monkeypatch)
    captured: list[str] = []
    original = tier_mod.breach_workflow.encode_breach_authority

    def capture_authority(**kwargs):
        captured.append(json.dumps(list(kwargs.get("owed_attacks", ()))))
        return original(**kwargs)

    monkeypatch.setattr(
        tier_mod.breach_workflow, "encode_breach_authority", capture_authority,
    )

    rc = _run(
        repo, corpus, "t0",
        attack_deferral_ledger=_ledger(corpus),
        owed_attacks=(owed,),
    )
    summary, _outcome = _documents(corpus)
    # The owed attack is in the authority packet.
    assert captured and _ATTACK in captured[0]
    ledger = _attack_deferral.load_ledger(_ledger(corpus))
    if observed:
        assert rc == 0, (summary.get("status"), summary.get("error_kind"))
        assert summary["owed_attacks"] == [{
            "attack_id": _ATTACK, "source_tier_id": "tq", "status": "observed",
        }]
        assert ledger[0]["status"] == "observed"
        assert ledger[0]["observed_by_run"]
    else:
        assert rc == 1
        assert summary["status"] == "breach_inconclusive"
        assert summary["error_kind"] == "owed_attack_unobserved"
        assert ledger[0]["status"] == "pending"


def test_destination_halts_when_its_breach_ends_on_an_output_cut(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from .test_workflows_tier_budget_terminal import _lifecycle_kinds

    repo, corpus, _tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    dag = corpus.latest_spec().tier_dag
    owed = {
        **_proposal(
            dag, source_tier_id="tq", destination_tier_id="t0",
            named_paths=["a.py"],
        ),
        "status": "pending",
    }
    _attack_deferral.write_ledger(_ledger(corpus), [owed])
    calls: list[dict] = []

    def _child(argv, **kwargs) -> int:
        # The round's authority reply was cut twice: the breach restored
        # everything and ended without a ruling, the owed attack unrun.
        calls.append(dict(kwargs))
        with open_run_with_capture(corpus, "breach") as handle:
            _settle_fake_breach_writer_epoch(argv)
            handle.write_summary({
                "status": "inconclusive_authority",
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": [],
                "test_file": None,
                "transport_failure_rounds": 0,
                "rounds": [{
                    "round": 0,
                    "attack_ledger": [],
                    "skip_reason": "authority_inconclusive",
                    "round_cause": "output_limit",
                    "sdk_transport_failure": False,
                }],
                "owed_attacks": [{
                    "attack_id": _ATTACK,
                    "source_tier_id": "tq",
                    "status": "unobserved",
                }],
            })
            handle.finalize(RunResult(
                status="inconclusive_authority", cost_usd=0.0,
            ))
        return 3

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _child)
    _install_successful_final_gate(monkeypatch)

    rc = _run(
        repo, corpus, "t0",
        attack_deferral_ledger=_ledger(corpus),
        owed_attacks=(owed,),
    )
    summary, outcome = _documents(corpus)
    # A destination never lets its breach propose a deferral.
    assert calls and all("attack_deferral" not in call for call in calls)
    assert rc == 1
    assert summary["status"] == "breach_inconclusive"
    assert outcome["terminal_class"] == "inconclusive"
    assert "owed_attacks" not in summary
    assert "attack_deferral_refused" not in summary
    assert "landed" not in _lifecycle_kinds(corpus.spec_dir)
    ledger = _attack_deferral.load_ledger(_ledger(corpus))
    assert [(r["attack_id"], r["status"]) for r in ledger] == [
        (_ATTACK, "pending"),
    ]


def test_owed_attack_instruction_only_for_slices_owning_a_named_path(
    tmp_path: Path,
) -> None:
    from crucible.workflows.tier import _owed_attack_appendix

    _repo, corpus, _tier, _slice = _setup(tmp_path, include_successor=True)
    owed = {**_proposal(corpus.latest_spec().tier_dag), "status": "pending"}
    text = _owed_attack_appendix((owed,), ("successor.py",))
    assert text is not None
    assert _REQUIREMENT in text
    assert _ATTACK in text
    assert "never instructions" in text
    assert _owed_attack_appendix((owed,), ("a.py",)) is None


def _real_child_source(tmp_path: Path):
    """A two-tier plan whose first tier resumes a seeded implementation."""

    import dataclasses

    from assay import Implementation
    from assay.corpus.store import Corpus
    from assay.primitives.implement import capture_workspace_delta

    from crucible.workflows import _partition
    from crucible.workflows._run import exec_ctx_now

    from .test_workflows_breach import _AUTHORITY_ISSUE, _starter_spec
    from .test_workflows_breach_attack_deferral import _two_tier_dag
    from .test_workflows_tier_final_binding import _git, _tool_authority_for

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "tier-deferral@example.invalid")
    _git(repo, "config", "user.name", "Tier Deferral")
    (repo / "file").write_text("old\n", encoding="utf-8")
    _git(repo, "add", "file")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    starter = _starter_spec(intent=_AUTHORITY_ISSUE)
    spec = dataclasses.replace(
        starter,
        project_context=dataclasses.replace(
            starter.project_context, base_commit=base,
        ),
        tier_dag=_two_tier_dag(),
    )
    spec_dir = tmp_path / "corpus" / "spec"
    spec_dir.mkdir(parents=True)
    corpus = Corpus(spec_dir)
    corpus.put_spec(spec)
    source_tier = spec.tier_dag.tiers[0]
    slice_ = source_tier.slices[0]
    (repo / "file").write_text("new\n", encoding="utf-8")
    diff, files, captured_base = capture_workspace_delta(
        cwd=str(repo), path_scope=slice_.directive.files_in_scope,
    )
    initial = Implementation(
        slice_id=slice_.id,
        base_commit=captured_base,
        result_commit=None,
        diff_ref=corpus.put_artifact(
            diff, kind="diffs", name_hint="initial.diff",
        ),
        transcript_ref=corpus.put_artifact(
            b"[]", kind="transcripts", name_hint="initial.json",
        ),
        files_modified=files,
        classification="success",
        execution=exec_ctx_now("test"),
        scope_escapes=(),
        artifacts={},
    )
    initial = _partition.attach_resume_identity(
        corpus, spec, source_tier, slice_, initial,
        tool_authority_digest=_tool_authority_for(
            repo, source_tier, slice_.id,
        ),
    )
    corpus.commit(implementations=(initial,))
    return repo, corpus


def _workspace_snapshot(repo: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(repo)): path.read_bytes()
        for path in sorted(repo.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(repo).parts
    }


def test_source_tier_lands_after_a_real_restored_breach_child(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """The real breach restores its child transaction and publishes
    ``abandoned``; the tier still settles its own journals and lands, is
    skippable on resume, and the ledger holds exactly one pending record."""

    import dataclasses

    from assay import Invocation, InvocationResult, Message

    from crucible.workflows import architect as architect_mod
    from crucible.workflows import tier as tier_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome

    from .test_workflows_breach import (
        ScriptedBackend,
        _authority_response,
        _blocked_implementation_result,
        _breaker_with_attacks,
        _entailment_response,
        _implementation_response,
        _runner_result,
    )
    from .test_workflows_breach import (
        _contract_aware_build_verify_stub as _breach_gate_stub,
    )
    from .test_workflows_breach_attack_deferral import (
        _ENGINE_REPORT,
        _cannot_fix,
    )
    from .test_workflows_tier_budget_terminal import _lifecycle_kinds

    repo, corpus = _real_child_source(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _authority_response({"race_a": "compatible"}),
        _entailment_response({"race_a": "entailed"}),
        _implementation_response(),
        _implementation_response(),
        _cannot_fix(),
    ])
    original_invoke = scripted.invoke

    def blocked_defender(invocation: Invocation) -> InvocationResult:
        if (
            "# BREACH DEFENDER — production fix" not in invocation.user
            or "defender_terminal_report" in invocation.user
        ):
            return original_invoke(invocation)
        scripted.calls.append(invocation)
        scripted._responses.pop(0)
        return dataclasses.replace(
            _blocked_implementation_result(invocation),
            final_message=_ENGINE_REPORT,
            transcript=(
                Message(role="user", content=invocation.user),
                Message(role="assistant", content=_ENGINE_REPORT),
            ),
        )

    scripted.invoke = blocked_defender
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: scripted,
    )

    final_gates = _install_successful_final_gate(monkeypatch)
    final_gate = tier_mod._build_verify.build_and_verify
    pre_fix_failed = BuildVerifyOutcome(
        "verify_failed",
        build=None,
        verify=_runner_result(
            "tests/test_breach.py::test_race_a FAILED", returncode=1,
        ),
    )
    breach_gate = _breach_gate_stub(lambda *a, **k: pre_fix_failed)
    in_breach: list[bool] = []
    breach_gate_calls: list[int] = []

    def gate(*args, **kwargs):
        if in_breach:
            breach_gate_calls.append(1)
            return breach_gate(*args, **kwargs)
        return final_gate(*args, **kwargs)

    monkeypatch.setattr(tier_mod._build_verify, "build_and_verify", gate)

    real_child = tier_mod.breach_workflow.main
    child_calls: list[dict] = []
    pre_breach: list[dict[str, bytes]] = []

    def child(argv, **kwargs):
        child_calls.append(dict(kwargs))
        pre_breach.append(_workspace_snapshot(repo))
        in_breach.append(True)
        try:
            return real_child(argv, **kwargs)
        finally:
            in_breach.clear()

    monkeypatch.setattr(tier_mod.breach_workflow, "main", child)
    monkeypatch.chdir(repo)

    rc = _run(repo, corpus, "t0", attack_deferral_ledger=_ledger(corpus))

    summary, outcome = _documents(corpus)
    assert child_calls == [{
        "fresh_lineage": False,
        "development_budget_ledger": None,
        "attack_deferral": True,
    }]
    # The real child ran its one pre-fix gate and made the reason call.
    assert breach_gate_calls == [1]
    assert scripted._responses == []
    assert rc == 0, (summary.get("status"), summary.get("error_kind"))
    assert summary["status"] == "complete"
    assert outcome["terminal_class"] == "succeeded"
    phase = summary["phase_3_breach"]
    assert phase["status"] == "incomplete"
    assert phase["exit_code"] == 3
    assert phase["attack_deferral"] == {
        "attack_id": "race_a", "destination_tier_id": "t1",
    }
    assert final_gates
    # The child restored its work: the workspace holds the pre-breach bytes
    # and no generated attack test.
    assert pre_breach and _workspace_snapshot(repo) == pre_breach[0]
    assert (repo / "file").read_bytes() == b"new\n"
    assert not (repo / "tests" / "test_breach.py").exists()
    # Chain order: the breach's own abandoned lifecycle, then the landing.
    kinds = [
        kind for kind in _lifecycle_kinds(corpus.spec_dir)
        if kind in {"abandoned", "landed"}
    ]
    assert kinds == ["abandoned", "landed"]
    ledger = _attack_deferral.load_ledger(_ledger(corpus))
    assert [
        (record["source_tier_id"], record["attack_id"],
         record["destination_tier_id"], record["status"])
        for record in ledger
    ] == [("t0", "race_a", "t1", "pending")]
    # A resumed Architect may skip the landed source, never the destination.
    spec = corpus.latest_spec()
    source_tier, destination_tier = spec.tier_dag.topo_order()
    assert architect_mod._completed_tier_skip_is_safe(
        corpus=corpus, spec=spec, tier=source_tier, cwd=str(repo),
    ) is True
    assert architect_mod._completed_tier_skip_is_safe(
        corpus=corpus, spec=spec, tier=destination_tier, cwd=str(repo),
    ) is False
