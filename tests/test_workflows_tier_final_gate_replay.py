# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The post-attack final gate's paired replay, played through a whole tier.

The tier's own implementer writes the candidate, a quiet attack phase hands
its green settlement play to the tier, and the final gate's first play is
red.  The binding key of a play is replaced by a stand-in here: the tests of
the replay module compare the real key with the runner's request.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from assay import Implementation
from assay.corpus.runs import RunResult
from assay.primitives.implement import capture_workspace_delta

from crucible.workflows._run import exec_ctx_now, open_run_with_capture
from tests._flaky_replay_fixtures import FLAKY_ID, green_outcome
from tests.test_workflows_tier_final_binding import (
    _DEEPSWE_DEV_VERIFY_RUNNER,
    _WritePlanBackend,
    _base_calls,
    _flaky_test_files,
    _install_successful_final_gate,
    _latest_tier_summary,
    _progress_lines,
    _run_flaky_tier,
    _settle_fake_breach_writer_epoch,
    _setup,
    _shaped_play,
)

_PHASE_ONE_BYTES = "value = 'failed phase-one seed'\n"
_QUIET_FACTS = {
    "final_status": "no_attacks",
    "rounds": [],
    "stripped_count": 0,
    "admitted_not_observed": 0,
    "generated_test_paths_present": False,
}
_NEW_KEYS = {
    "phase_1_call_origin",
    "phase_3_settlement_play",
    "phase_5_final_gate_candidate",
    "phase_5_final_gate_stop_note",
}


def _install_quiet_breach(
    monkeypatch, repo, corpus, *, seen, write=None, facts=None, gate="dev_verify",
    note=True, status="no_attacks", generated=False,
):
    """An attack phase that plays no attack, writes nothing (unless
    ``write``, kept as its own Implementation, or ``generated``, a test file
    no slice owns left on disk) and, when handed the sink, notes a green
    settlement play."""

    def _quiet(argv, *, fresh_lineage, development_budget_ledger, **kwargs):
        assert fresh_lineage is False
        assert development_budget_ledger is None
        seen.append(sorted(kwargs))
        sink = kwargs.get("settlement_play_sink")
        refs: list[str] = []
        with open_run_with_capture(corpus, "breach") as handle:
            if write is not None:
                write()
                diff, files, base = capture_workspace_delta(
                    cwd=str(repo), path_scope=("a.py",),
                )
                written = Implementation(
                    slice_id="breach_defender_r0",
                    base_commit=base,
                    result_commit=None,
                    diff_ref=corpus.put_artifact(diff, kind="diffs"),
                    transcript_ref=corpus.put_artifact(
                        b"[]", kind="transcripts",
                    ),
                    files_modified=files,
                    classification="success",
                    execution=exec_ctx_now("test_breach"),
                    scope_escapes=(),
                    artifacts={},
                )
                committed = corpus.commit(implementations=(written,))
                refs.append(str(committed.refs.implementation_refs[0]))
            if generated:
                breach_test = repo / "tests" / "test_breach.py"
                breach_test.parent.mkdir(parents=True, exist_ok=True)
                breach_test.write_text(
                    "def test_generated():\n    assert True\n",
                    encoding="utf-8",
                )
            _settle_fake_breach_writer_epoch(argv)
            if sink is not None and note:
                sink.note(
                    green_outcome(),
                    dict(_QUIET_FACTS if facts is None else facts),
                    spec=None, extra_parameters=None,
                    slice_id="breach_final_shipping", slice_directive=None,
                    gate=gate, verification_directives=(),
                    accepted_reference=None,
                )
            handle.write_summary({
                "status": status,
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": refs,
                "rounds": [],
            })
            handle.finalize(RunResult(status=status, cost_usd=0.0))
        return 0

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _quiet)


def _final_tier(
    tmp_path, monkeypatch, *, plays, evidence_for=None, on=True, landed=True,
    seed_initial=False, **breach,
):
    """A container tier whose Phase 1a implementer writes ``a.py``; plays
    are scripted per ``build_and_verify`` call (index 0 is the final gate)."""

    from crucible.workflows import _build_verify, _flaky_gate_replay
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        base_files=_flaky_test_files(),
        seed_initial=seed_initial,
    )
    monkeypatch.setattr(
        breach_workflow,
        "_resolve_test_file",
        lambda *args, **kwargs: repo / "tests" / "test_breach.py",
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    backend = _WritePlanBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    seen: list[list[str]] = []
    _install_quiet_breach(monkeypatch, repo, corpus, seen=seen, **breach)
    monkeypatch.setattr(
        _flaky_gate_replay, "FLAKY_FINAL_GATE_REPLAY_ENABLED", on,
    )
    monkeypatch.setattr(_flaky_gate_replay, "FLAKY_GATE_REPLAY_ENABLED", landed)
    monkeypatch.setattr(
        _flaky_gate_replay, "binding_play_key",
        lambda spec, extra_parameters, *, gate, **_kw: f"key:{gate}",
    )

    def _shape(index, kwargs, outcome):
        kind = plays[index] if index < len(plays) else "green"
        if callable(kind):
            kind = kind(kwargs)
        if isinstance(kind, dict) and "classification" in kind:
            shaped = _shaped_play(
                {k: v for k, v in kind.items() if k != "classification"},
                outcome,
            )
            return dataclasses.replace(
                shaped, classification=kind["classification"],
            )
        return _shaped_play(kind, outcome)

    gate_calls = _install_successful_final_gate(monkeypatch, shape=_shape)
    evidence_calls: list[dict] = []

    def _evidence(spec, **kwargs):  # noqa: ARG001
        evidence_calls.append(kwargs)
        _build_verify._settle_no_process_writer_epoch(
            kwargs["writer_epoch_members"],
            phase="test_flaky_base_evidence",
            succeeded=True,
        )
        if evidence_for is None:
            pytest.fail("no base evidence call was expected")
        return evidence_for(kwargs)

    monkeypatch.setattr(
        tier_mod._build_verify, "dev_verify_flaky_base_evidence", _evidence,
    )
    return repo, corpus, tier, gate_calls, evidence_calls, seen


def _assert_final_failed_as_today(repo, corpus) -> dict:
    summary = _latest_tier_summary(corpus)
    assert summary["status"] == "final_binding_failed"
    assert summary["error_kind"] == "final_build_verify_failed"
    assert summary["error_message"] == "dev_verify_failed"
    assert (repo / "a.py").read_text() == _PHASE_ONE_BYTES
    return summary


# A series of two pairs keeps a whole tier call and its series inside the
# suite's per-test limit; the rule's own constants and its judge at 15 and
# 20 pairs are pinned by the replay module's tests.
_PAIRS = 2


def _two_pair_series(monkeypatch) -> None:
    from crucible.workflows import _flaky_gate_replay

    monkeypatch.setattr(_flaky_gate_replay, "FLAKY_REPLAY_MIN_PAIRS", _PAIRS)
    monkeypatch.setattr(_flaky_gate_replay, "FLAKY_REPLAY_MAX_PAIRS", _PAIRS + 1)
    monkeypatch.setattr(
        _flaky_gate_replay, "FLAKY_BASE_PLAYS_PER_ID", _PAIRS + 1,
    )


def _replay_plays(**replays):
    """The red final play, then candidate plays green unless named."""

    return ("red", *(
        replays.get(f"c{k}", "green") for k in range(1, _PAIRS + 1)
    ))


def test_a_red_final_play_after_a_quiet_attack_phase_is_replayed_and_tolerated(
    tmp_path: Path, monkeypatch,
):
    _two_pair_series(monkeypatch)
    repo, corpus, _tier, gate_calls, evidence_calls, seen = _final_tier(
        tmp_path, monkeypatch, plays=_replay_plays(),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, _tier) == 0
    assert seen == [["settlement_play_sink"]]
    assert len(gate_calls) == 1 + _PAIRS + 1
    assert len(evidence_calls) == _PAIRS
    assert all(call["ids"] == (FLAKY_ID,) for call in evidence_calls)
    summary = _latest_tier_summary(corpus)
    assert "error_kind" not in summary
    assert _NEW_KEYS <= set(summary)
    origin = summary["phase_1_call_origin"]
    assert (origin["prior_implementations"], origin["unreadable_refs"]) == (0, 0)
    play = summary["phase_3_settlement_play"]
    assert play["candidate_sha256_before_child"] == (
        play["candidate_sha256_after_child"]
    )
    assert play["child_detail_status"] == "no_attacks"
    assert play["note"]["binding_key"] == "key:dev_verify"
    final = summary["phase_5_final_gate_candidate"]
    assert final["candidate_sha256"] == play["candidate_sha256_after_child"]
    assert final["implementer_invocations"] == 1
    assert final["tier_scope_paths"] == 1
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["gate"]) == ("tolerated", "final")
    assert record["earlier_play"]["gate"] == "settlement"
    note = summary["phase_5_final_gate_stop_note"]
    assert (note["gate"], note["tolerated"], note["admission"]) == (
        "final", True, "admitted",
    )
    assert "phase_5_shipping_stop_note" not in summary
    lines = _progress_lines(corpus)
    assert len(lines) == _PAIRS
    assert {line["gate"] for line in lines} == {"final"}
    assert (repo / "a.py").read_text() == _PHASE_ONE_BYTES


def test_a_tier_call_tolerates_one_red_play_only(tmp_path: Path, monkeypatch):
    _two_pair_series(monkeypatch)
    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=(*_replay_plays(), "red"),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 1 + _PAIRS + 1
    assert len(evidence_calls) == _PAIRS
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "shipping_build_verify_failed"
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert record["gate"] == "final"
    assert summary["phase_5_shipping_stop_note"]["admission"] == (
        "tolerated_already"
    )


def test_a_tolerated_final_play_is_never_the_shipping_gates_earlier_play(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows import _flaky_gate_replay

    _two_pair_series(monkeypatch)
    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=(*_replay_plays(), "red"),
        evidence_for=_base_calls(found_at=(1,)),
    )
    # With the record check out of the way, the cleared final play alone
    # keeps the shipping gate from a second series.
    monkeypatch.setattr(
        _flaky_gate_replay, "tolerated_before", lambda summary: False,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 1 + _PAIRS + 1
    assert len(evidence_calls) == _PAIRS
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "shipping_build_verify_failed"
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["gate"], record["status"]) == ("final", "tolerated")
    assert summary["phase_5_shipping_stop_note"]["admission"] == (
        "no_earlier_play"
    )


def test_a_generated_test_on_disk_at_the_final_gate_is_refused(
    tmp_path: Path, monkeypatch,
):
    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",), generated=True,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 1
    assert evidence_calls == []
    summary = _assert_final_failed_as_today(repo, corpus)
    assert "phase_5_flaky_gate_replay" not in summary
    note = summary["phase_5_final_gate_stop_note"]
    assert (note["admission"], note["tolerated"]) == (
        "breach_restored_existing_file", False,
    )


@pytest.mark.parametrize("flag", (
    "dev_verify_infrastructure_unavailable",
    "dev_verify_baseline_unavailable",
))
def test_a_structural_final_play_takes_no_decision(
    tmp_path: Path, monkeypatch, flag,
):
    from crucible.workflows import tier as tier_mod

    decisions: list[str] = []
    real = tier_mod._replay_flaky_gate_failure

    def _spy(**kwargs):
        decisions.append(kwargs["gate"])
        return real(**kwargs)

    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=({
            "form": "red", "ids": (FLAKY_ID,), "returncode": 2,
            "values": {flag: 1.0},
            "classification": "dev_verify_unavailable",
        },),
    )
    monkeypatch.setattr(tier_mod, "_replay_flaky_gate_failure", _spy)

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert decisions == []
    assert len(gate_calls) == 1
    assert evidence_calls == []
    summary = _latest_tier_summary(corpus)
    assert summary["status"] == "final_binding_failed"
    assert summary["error_kind"] == "final_build_verify_failed"
    assert summary["error_message"] == "dev_verify_unavailable"
    assert (repo / "a.py").read_text() == _PHASE_ONE_BYTES
    assert "phase_5_final_gate_stop_note" not in summary
    assert "phase_5_flaky_gate_replay" not in summary


def _rewrite(repo_holder, text):
    def _write():
        (repo_holder["repo"] / "a.py").write_text(text, encoding="utf-8")
    return _write


_LOUD_ROUND = {
    "test_author_impl": True,
    "test_author_attempts": 1,
    "defender_impl": False,
    "defender_classification": "not_run",
    "defender_files_modified": 0,
    "defender_recovery_attempts": 0,
    "admitted_findings": 0,
}


@pytest.mark.parametrize(("breach", "word"), [
    ({"note": False}, "no_earlier_play"),
    ({"status": "proceed"}, "no_earlier_play"),
    ({"facts": {**_QUIET_FACTS, "rounds": [_LOUD_ROUND]}},
     "attack_phase_wrote"),
    ({"facts": {**_QUIET_FACTS, "generated_test_paths_present": True}},
     "attack_phase_wrote"),
    ({"gate": "verify"}, "command_differs"),
])
def test_a_red_final_play_the_records_refuse_fails_as_today(
    tmp_path: Path, monkeypatch, breach, word,
):
    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",), **breach,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 1
    assert evidence_calls == []
    summary = _assert_final_failed_as_today(repo, corpus)
    assert "phase_5_flaky_gate_replay" not in summary
    note = summary["phase_5_final_gate_stop_note"]
    assert (note["admission"], note["tolerated"]) == (word, False)


def test_an_attack_phase_that_changed_the_candidate_is_refused(
    tmp_path: Path, monkeypatch,
):
    holder: dict = {}
    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",),
        write=_rewrite(holder, "value = 'attack phase wrote'\n"),
    )
    holder["repo"] = repo

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert evidence_calls == []
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "final_build_verify_failed"
    assert summary["phase_5_final_gate_stop_note"]["admission"] == (
        "attack_phase_bytes_differ"
    )
    assert len(gate_calls) == 1


def _count_tier_captures(monkeypatch, *, on_call):
    """Wrap the tier's capture helper; ``on_call(n, triple)`` may replace the
    n-th (1-based) capture's result or raise."""

    from crucible.workflows import tier as tier_mod

    real = tier_mod._tier_candidate
    count = [0]

    def _wrapped(cwd, tier, spec):
        count[0] += 1
        triple = real(cwd, tier, spec)
        return on_call(count[0], triple)

    monkeypatch.setattr(tier_mod, "_tier_candidate", _wrapped)
    return count


def test_a_start_capture_that_fails_refuses_as_carried(
    tmp_path: Path, monkeypatch,
):
    def _first_raises(n, triple):
        if n == 1:
            raise OSError("start capture failed")
        return triple

    repo, corpus, tier, _calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",),
    )
    count = _count_tier_captures(monkeypatch, on_call=_first_raises)

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert count[0] == 3
    assert evidence_calls == []
    summary = _assert_final_failed_as_today(repo, corpus)
    assert summary["phase_1_call_origin"]["start_candidate_sha256"] is None
    assert summary["phase_5_final_gate_stop_note"]["admission"] == (
        "candidate_carried"
    )


def test_a_final_candidate_other_than_the_settled_one_is_refused(
    tmp_path: Path, monkeypatch,
):
    def _third_differs(n, triple):
        if n == 3:
            diff, paths, base = triple
            return diff, (*paths, "other.py"), base
        return triple

    repo, corpus, tier, _calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",),
    )
    _count_tier_captures(monkeypatch, on_call=_third_differs)

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert evidence_calls == []
    summary = _assert_final_failed_as_today(repo, corpus)
    assert summary["phase_5_final_gate_stop_note"]["admission"] == (
        "final_digest_differs"
    )


def test_a_final_delta_capture_that_fails_refuses_as_missing(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows import tier as tier_mod

    armed = {"final": False, "raised": 0}

    def _arm(n, triple):
        if n == 3:
            armed["final"] = True
        return triple

    real_delta = tier_mod.capture_workspace_delta

    def _delta(*args, **kwargs):
        if armed["final"] and not armed["raised"]:
            armed["raised"] += 1
            raise OSError("final delta capture failed")
        return real_delta(*args, **kwargs)

    repo, corpus, tier, _calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",),
    )
    _count_tier_captures(monkeypatch, on_call=_arm)
    monkeypatch.setattr(tier_mod, "capture_workspace_delta", _delta)

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert armed["raised"] == 1
    assert evidence_calls == []
    summary = _assert_final_failed_as_today(repo, corpus)
    assert summary["phase_5_final_gate_candidate"]["candidate_sha256"] is None
    assert summary["phase_5_final_gate_stop_note"]["admission"] == (
        "final_digest_missing"
    )


def test_a_resumed_tier_call_is_refused_as_carried(tmp_path: Path, monkeypatch):
    repo, corpus, tier, _calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",), seed_initial=True,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert evidence_calls == []
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "final_build_verify_failed"
    assert summary["phase_1_call_origin"]["prior_implementations"] == 1
    assert summary["phase_5_final_gate_stop_note"]["admission"] == (
        "candidate_carried"
    )


def test_a_shipping_replay_of_a_carried_candidate_is_refused(
    tmp_path: Path, monkeypatch,
):
    repo, corpus, tier, gate_calls, evidence_calls, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("green", "red"), seed_initial=True,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2
    assert evidence_calls == []
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "shipping_build_verify_failed"
    assert "phase_5_final_gate_stop_note" not in summary
    assert summary["phase_5_shipping_stop_note"]["admission"] == (
        "candidate_carried"
    )


def test_a_replay_that_writes_the_workspace_fails_as_today(
    tmp_path: Path, monkeypatch,
):
    holder: dict = {}

    def _writing_replay(kwargs):  # noqa: ARG001
        (holder["repo"] / "a.py").write_text("value = 'written by a replay'\n")
        return "green"

    _two_pair_series(monkeypatch)
    repo, corpus, tier, _calls, _evidence, _seen = _final_tier(
        tmp_path, monkeypatch, plays=_replay_plays(c2=_writing_replay),
        evidence_for=_base_calls(found_at=(1,)),
    )
    holder["repo"] = repo

    assert _run_flaky_tier(repo, corpus, tier) == 1
    summary = _assert_final_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert record["status"] == "workspace_changed"
    assert summary["phase_5_final_gate_stop_note"]["tolerated"] is False


def test_a_final_decision_that_raises_fails_as_today(tmp_path: Path, monkeypatch):
    from crucible.workflows import tier as tier_mod

    decisions: list[str] = []

    def _raising(**kwargs):
        decisions.append(kwargs["gate"])
        raise RuntimeError("unexpected fault in the replay decision")

    repo, corpus, tier, _calls, _evidence, _seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",),
    )
    monkeypatch.setattr(tier_mod, "_replay_flaky_gate_failure", _raising)

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert decisions == ["final"]
    summary = _assert_final_failed_as_today(repo, corpus)
    assert summary["phase_5_final_gate_stop_note"]["admission"] == (
        "decision_raised"
    )


def test_the_final_switch_without_the_shipping_switch_does_nothing(
    tmp_path: Path, monkeypatch,
):
    repo, corpus, tier, gate_calls, evidence_calls, seen = _final_tier(
        tmp_path, monkeypatch, plays=("red",), on=True, landed=False,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert seen == [[]]
    assert len(gate_calls) == 1
    assert evidence_calls == []
    summary = _assert_final_failed_as_today(repo, corpus)
    assert not _NEW_KEYS & set(summary)
    assert "phase_5_flaky_gate_replay" not in summary


def _count_tier_capture_calls(monkeypatch) -> dict[str, int]:
    """Count every capture the tier module makes through its own names."""

    from crucible.workflows import tier as tier_mod

    counts = dict.fromkeys((
        "capture_workspace_delta",
        "_capture_current_tier_candidate",
        "_capture_current_tier_diff",
        "_tier_candidate",
    ), 0)
    for name in counts:
        real = getattr(tier_mod, name)

        def _counted(*args, _real=real, _name=name, **kwargs):
            counts[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(tier_mod, name, _counted)
    return counts


# The summary keys and capture counts of these two tier calls with the final
# gate's switch off: the same as before the switch existed, since every new
# capture, record and key sits behind it.  The two ``_tier_candidate``
# captures (after the attack phase and before the final play) were
# ``_capture_current_tier_diff`` calls of the same bytes before; either way
# each is one ``_capture_current_tier_candidate`` call.
_OFF_PATH_COMMON_KEYS = frozenset({
    "costs",
    "phase_1_slices",
    "phase_2_union_diff_bytes",
    "phase_2p5_smoke_bench",
    "phase_3_breach",
    "phase_3_pre_breach_candidate",
    "phase_4_reviews",
    "phase_5_breach_obligation_reproof",
    "phase_5_final_bindings",
    "response_retry_budget",
    "slice_count",
    "spec_version",
    "status",
    "tier_id",
    "token_rollup_incomplete",
    "transport_failure_slices",
    "verification_pending_slices",
})
_OFF_PATH_SUMMARY_KEYS: dict[tuple, frozenset] = {
    ("red",): _OFF_PATH_COMMON_KEYS | {"error_kind", "error_message"},
    ("green", "green"): _OFF_PATH_COMMON_KEYS,
}
_OFF_PATH_CAPTURES: dict[tuple, dict[str, int]] = {
    ("red",): {
        "capture_workspace_delta": 3,
        "_capture_current_tier_candidate": 3,
        "_capture_current_tier_diff": 0,
        "_tier_candidate": 2,
    },
    ("green", "green"): {
        "capture_workspace_delta": 10,
        "_capture_current_tier_candidate": 7,
        "_capture_current_tier_diff": 0,
        "_tier_candidate": 2,
    },
}


@pytest.mark.parametrize("plays", [("red",), ("green", "green")])
def test_the_final_switch_off_reads_and_writes_nothing_new(
    tmp_path: Path, monkeypatch, plays,
):
    from crucible.workflows import _flaky_gate_replay
    from crucible.workflows import tier as tier_mod

    def _never(*args, **kwargs):  # noqa: ARG001
        pytest.fail("the final gate's replay was reached with its switch off")

    repo, corpus, tier, gate_calls, evidence_calls, seen = _final_tier(
        tmp_path, monkeypatch, plays=plays, on=False,
    )
    for module, name in (
        (_flaky_gate_replay, "final_gate_admission"),
        (_flaky_gate_replay, "final_gate_stop_note"),
        (_flaky_gate_replay, "candidate_carried"),
        (_flaky_gate_replay, "SettlementPlaySink"),
        (_flaky_gate_replay, "binding_play_key"),
        (tier_mod, "_final_replay_prior_counts"),
        (tier_mod, "_final_replay_digest"),
    ):
        monkeypatch.setattr(module, name, _never)
    counts = _count_tier_capture_calls(monkeypatch)

    rc = _run_flaky_tier(repo, corpus, tier)
    assert seen == [[]]
    assert evidence_calls == []
    summary = _latest_tier_summary(corpus)
    assert not _NEW_KEYS & set(summary)
    assert set(summary) == _OFF_PATH_SUMMARY_KEYS[plays]
    assert counts == _OFF_PATH_CAPTURES[plays]
    if plays == ("red",):
        assert rc == 1
        assert len(gate_calls) == 1
        _assert_final_failed_as_today(repo, corpus)
        assert "phase_5_flaky_gate_replay" not in summary
    else:
        assert rc == 0
        assert len(gate_calls) == 2
        assert "error_kind" not in summary
