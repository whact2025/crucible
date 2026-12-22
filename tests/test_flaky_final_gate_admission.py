# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Decisions of the post-attack final gate's replay admission (no I/O)."""

from __future__ import annotations

import copy
import json

import pytest

from crucible.workflows import _build_verify
from crucible.workflows import _flaky_gate_replay as fgr

from tests._flaky_replay_fixtures import FLAKY_ID, green_outcome, red_outcome

_KEY = "sha256:" + "a" * 64
_START = "sha256:" + "1" * 64
_DIGEST = "sha256:" + "2" * 64
_QUIET_ROUND = {
    "test_author_impl": False,
    "test_author_attempts": 0,
    "defender_impl": False,
    "defender_classification": "not_run",
    "defender_files_modified": 0,
    "defender_recovery_attempts": 0,
    "admitted_findings": 0,
}


def _facts(**overrides):
    facts = {
        "final_status": "no_attacks",
        "rounds": [dict(_QUIET_ROUND)],
        "stripped_count": 0,
        "admitted_not_observed": 0,
        "generated_test_paths_present": False,
    }
    facts.update(overrides)
    return facts


def _summary() -> dict:
    """The records of a red final play that every check admits."""

    return {
        "phase_5_breach_obligation_reproof": {"required": False},
        fgr.CALL_ORIGIN_SUMMARY_KEY: {
            "prior_implementations": 0,
            "unreadable_refs": 0,
            "start_candidate_sha256": _START,
        },
        fgr.SETTLEMENT_PLAY_SUMMARY_KEY: {
            "note": {
                "binding_key": _KEY,
                "classification": "success",
                "returncode": 0,
                "facts": _facts(),
            },
            "child_returncode": 0,
            "child_detail_status": "no_attacks",
            "candidate_sha256_before_child": _DIGEST,
            "candidate_sha256_after_child": _DIGEST,
            "implementer_invocations_after_child": 1,
        },
        fgr.FINAL_GATE_CANDIDATE_SUMMARY_KEY: {
            "candidate_sha256": _DIGEST,
            "tier_scope_paths": 1,
            "binding_key": _KEY,
            "implementer_invocations": 1,
        },
        "phase_4_reviews": [{"review_attempt": 0}],
    }


def _admit(summary, *, sink_key=_KEY, sink_outcome="green", deferred=False):
    return fgr.final_gate_admission(
        summary,
        sink_key=sink_key,
        sink_outcome=green_outcome() if sink_outcome == "green" else sink_outcome,
        deferred=deferred,
    )


def _with(path: tuple, value, *, delete: bool = False) -> dict:
    summary = copy.deepcopy(_summary())
    node = summary
    for part in path[:-1]:
        node = node[part]
    if delete:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return summary


_PLAY = fgr.SETTLEMENT_PLAY_SUMMARY_KEY
_FINAL = fgr.FINAL_GATE_CANDIDATE_SUMMARY_KEY
_ORIGIN = fgr.CALL_ORIGIN_SUMMARY_KEY


# ----------------------------------------------------------------------
# The switch
# ----------------------------------------------------------------------


def test_the_final_gate_switch_ships_off():
    assert fgr.FLAKY_FINAL_GATE_REPLAY_ENABLED is False
    assert fgr.FLAKY_GATE_REPLAY_ENABLED is True
    assert fgr.final_gate_replay_on() is False


@pytest.mark.parametrize(
    ("final", "landed", "expected"),
    [(False, False, False), (True, False, False), (False, True, False),
     (True, True, True)],
)
def test_the_final_gate_needs_both_switches(monkeypatch, final, landed,
                                             expected):
    monkeypatch.setattr(fgr, "FLAKY_FINAL_GATE_REPLAY_ENABLED", final)
    monkeypatch.setattr(fgr, "FLAKY_GATE_REPLAY_ENABLED", landed)
    assert fgr.final_gate_replay_on() is expected


# ----------------------------------------------------------------------
# The admission, one refusal at a time, in the order checked
# ----------------------------------------------------------------------


def test_records_that_hold_every_check_are_admitted():
    assert _admit(_summary()) is None


@pytest.mark.parametrize(
    "summary",
    [
        _with(("phase_5_breach_obligation_reproof", "required"), True),
        _with(("phase_5_breach_obligation_reproof",), None, delete=True),
    ],
    ids=["required", "missing"],
)
def test_obligations_required_refuses(summary):
    assert _admit(summary) == "obligations_required"


@pytest.mark.parametrize(
    "summary",
    [
        _with((_ORIGIN, "prior_implementations"), 1),
        _with((_ORIGIN, "prior_implementations"), None),
        _with((_ORIGIN, "unreadable_refs"), 1),
        _with((_ORIGIN, "start_candidate_sha256"), None),
        _with((_ORIGIN, "start_candidate_sha256"), _DIGEST),
        _with((_ORIGIN,), None, delete=True),
    ],
    ids=["prior", "prior_unknown", "unreadable", "start_missing",
         "start_equal", "origin_missing"],
)
def test_a_carried_candidate_refuses(summary):
    assert _admit(summary) == "candidate_carried"


@pytest.mark.parametrize(
    ("summary", "sink"),
    [
        (_with((_PLAY,), None, delete=True), {}),
        (_with((_PLAY, "note"), None), {}),
        (_with((_PLAY, "note", "binding_key"), None), {}),
        (_summary(), {"sink_key": "sha256:" + "b" * 64}),
        (_summary(), {"sink_outcome": None}),
        (_summary(), {"sink_outcome": red_outcome()}),
        (_with((_PLAY, "note", "classification"), "dev_verify_failed"), {}),
        (_with((_PLAY, "note", "returncode"), 1), {}),
    ],
    ids=["no_record", "no_note", "no_key", "sink_key_differs", "no_sink",
         "red_sink", "red_note", "note_rc"],
)
def test_no_green_settlement_note_refuses(summary, sink):
    assert _admit(summary, **sink) == "no_earlier_play"


@pytest.mark.parametrize(
    "summary",
    [
        _with((_PLAY, "child_returncode"), 3),
        _with((_PLAY, "child_returncode"), None),
        _with((_PLAY, "child_detail_status"), "proceed"),
        _with((_PLAY, "child_detail_status"), None),
    ],
    ids=["rc3", "rc_missing", "proceed", "status_missing"],
)
def test_the_attack_phase_typed_end_must_be_rc0_no_attacks(summary):
    """The note alone is not enough: the child's typed end is read too."""

    assert _admit(summary) == "no_earlier_play"


@pytest.mark.parametrize(
    "facts",
    [
        _facts(final_status="proceed"),
        _facts(rounds=[{**_QUIET_ROUND, "test_author_attempts": 1}]),
        _facts(rounds=[{**_QUIET_ROUND, "test_author_impl": True}]),
        _facts(rounds=[{**_QUIET_ROUND, "defender_impl": True}]),
        _facts(rounds=[{**_QUIET_ROUND, "defender_classification": "success"}]),
        _facts(rounds=[{**_QUIET_ROUND, "defender_files_modified": 1}]),
        _facts(rounds=[{**_QUIET_ROUND, "defender_recovery_attempts": 1}]),
        _facts(rounds=[{**_QUIET_ROUND, "admitted_findings": 1}]),
        _facts(rounds=None),
        _facts(stripped_count=1),
        _facts(admitted_not_observed=1),
        _facts(generated_test_paths_present=True),
        _facts(generated_test_paths_present=None),
        None,
    ],
    ids=["status", "author_attempt", "author_impl", "defender_impl",
         "defender_ran", "defender_files", "defender_recovery", "admitted",
         "rounds_missing", "stripped", "not_observed", "generated_path",
         "generated_unknown", "facts_missing"],
)
def test_an_attack_phase_that_wrote_refuses(facts):
    assert _admit(_with((_PLAY, "note", "facts"), facts)) == "attack_phase_wrote"


def test_a_seed_deferred_to_the_attack_phase_refuses():
    """The kept seed's final gate is never green on a single play."""

    assert _admit(_summary(), deferred=True) == "attack_phase_wrote"


@pytest.mark.parametrize(
    "summary",
    [
        _with((_PLAY, "candidate_sha256_before_child"), _START),
        _with((_PLAY, "candidate_sha256_before_child"), None),
        _with((_PLAY, "candidate_sha256_after_child"), None),
    ],
    ids=["moved", "before_missing", "after_missing"],
)
def test_attack_phase_bytes_that_moved_refuse(summary):
    assert _admit(summary) == "attack_phase_bytes_differ"


def test_a_missing_final_digest_refuses():
    assert _admit(_with((_FINAL, "candidate_sha256"), None)) == (
        "final_digest_missing"
    )


def test_a_final_digest_that_differs_refuses():
    assert _admit(_with((_FINAL, "candidate_sha256"), "sha256:" + "3" * 64)) == (
        "final_digest_differs"
    )


@pytest.mark.parametrize(
    "summary",
    [
        _with((_FINAL, "implementer_invocations"), 2),
        _with((_FINAL, "implementer_invocations"), None),
        _with(("phase_4_reviews",), [{"review_attempt": 0},
                                     {"review_attempt": 1}]),
        _with(("phase_4_reviews",), [{"review_attempt": None}]),
        _with(("phase_4_review_retry_gates",), []),
        _with(("phase_4_review_conflict_authority",), {}),
        _with(("phase_4_pre_breach_fallback",), {}),
    ],
    ids=["counter", "counter_missing", "review_retry", "attempt_unknown",
         "retry_gates", "reconciliation", "fallback"],
)
def test_a_writer_between_the_plays_refuses(summary):
    assert _admit(summary) == "writer_between"


@pytest.mark.parametrize("paths", [0, None])
def test_an_empty_tier_scope_refuses(paths):
    """The word names the size of the tier's write surface, which is what
    the record holds."""

    assert _admit(_with((_FINAL, "tier_scope_paths"), paths)) == (
        "empty_tier_scope"
    )


@pytest.mark.parametrize(
    "summary",
    [
        _with((_FINAL, "binding_key"), "sha256:" + "b" * 64),
        _with((_FINAL, "binding_key"), None),
    ],
    ids=["differs", "missing"],
)
def test_unequal_binding_keys_refuse(summary):
    assert _admit(summary) == "command_differs"


def test_every_final_gate_word_is_a_listed_admission_word():
    for word in (
        "obligations_required", "candidate_carried", "attack_phase_wrote",
        "attack_phase_bytes_differ", "final_digest_missing",
        "final_digest_differs", "writer_between", "empty_tier_scope",
        "tolerated_already", "no_earlier_play", "command_differs",
    ):
        assert word in fgr.ADMISSION_WORDS
        assert fgr.admission_word(word) == word


# ----------------------------------------------------------------------
# The helpers the two gates share
# ----------------------------------------------------------------------


def test_candidate_carried_clause_by_clause():
    clean = {"prior_implementations": 0, "unreadable_refs": 0,
             "start_candidate_sha256": _START}
    assert fgr.candidate_carried(clean, _DIGEST) is False
    assert fgr.candidate_carried({**clean, "prior_implementations": 1}, _DIGEST)
    assert fgr.candidate_carried({**clean, "unreadable_refs": 1}, _DIGEST)
    assert fgr.candidate_carried(
        {**clean, "start_candidate_sha256": None}, _DIGEST,
    )
    assert fgr.candidate_carried(clean, _START)
    assert fgr.candidate_carried(None, _DIGEST)


def test_tolerated_before_reads_the_gate_records():
    key = fgr.GATE_RECORD_SUMMARY_KEY
    assert fgr.tolerated_before({}) is False
    assert fgr.tolerated_before({key: [{"status": "not_tolerated"}]}) is False
    assert fgr.tolerated_before({key: [{"status": "tolerated"}]}) is True
    assert fgr.tolerated_before({key: ["unreadable"]}) is True


def test_candidate_digest_binds_bytes_paths_and_base():
    triple = (b"diff\n", ("a.py",), "1" * 40)
    digest = fgr.candidate_digest(triple)
    assert digest is not None and digest.startswith("sha256:")
    assert fgr.candidate_digest(triple) == digest
    assert fgr.candidate_digest((b"diff2\n", ("a.py",), "1" * 40)) != digest
    assert fgr.candidate_digest((b"diff\n", ("b.py",), "1" * 40)) != digest
    assert fgr.candidate_digest((b"diff\n", ("a.py",), "2" * 40)) != digest
    assert fgr.candidate_digest(("diff", ("a.py",), "1" * 40)) is None
    assert fgr.candidate_digest(None) is None


def test_the_progress_line_names_its_gate():
    pair = fgr.SeriesPair(
        index=1,
        base_result=None,
        base=fgr.base_call_check((FLAKY_ID,), None),
    )
    kwargs = {"ids": (FLAKY_ID,), "pairs": [pair], "pairs_max": 20,
              "window_s": 1.0, "used_s": 0.5, "longest_pair_s": 0.5}
    assert fgr.progress_line(**kwargs)["gate"] == "shipping"
    assert fgr.progress_line(**kwargs, gate="final")["gate"] == "final"
    assert fgr.progress_line(**kwargs, gate="other")["gate"] == "shipping"


def test_the_final_stop_note_holds_closed_words_only():
    note = fgr.final_gate_stop_note(
        admission="candidate_carried", failing=red_outcome(),
        gate_record=None, tolerated=False,
    )
    assert note["schema_version"] == "crucible.tier.final-gate-stop-note.v1"
    assert (note["gate"], note["admission"], note["tolerated"]) == (
        "final", "candidate_carried", False,
    )
    assert "before_decision" not in note
    assert note["new_failures"] == 1
    assert FLAKY_ID not in json.dumps(note)
    assert fgr.final_gate_stop_note(
        admission=FLAKY_ID, failing=red_outcome(), gate_record=None,
        tolerated=False,
    )["admission"] == "unlisted"
    broken = fgr.final_gate_stop_note(
        admission="admitted", failing=red_outcome(), gate_record={},
        tolerated=False,
    )
    assert broken == {
        "schema_version": "crucible.tier.final-gate-stop-note.v1",
        "gate": "final",
        "tolerated": False,
        "note_fault": "note_build_failed",
    }


# ----------------------------------------------------------------------
# The binding key mirrors what dev_verify sends its runner
# ----------------------------------------------------------------------


def _spec_and_directive(tmp_path):
    from tests.test_workflows_tier_final_binding import (
        _DEEPSWE_DEV_VERIFY_RUNNER,
        _setup,
    )

    _repo, corpus, tier, slice_ = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        seed_initial=False,
    )
    return corpus.latest_spec(), slice_.directive


def _payload(monkeypatch, spec, *, slice_directive, directives):
    sent: list[dict] = []

    def _capture(role, runner, payload, **_kwargs):
        sent.append({"runner": runner, "parameters": payload["parameters"]})
        return None

    monkeypatch.setattr(_build_verify, "_run_runner", _capture)
    _build_verify.dev_verify(
        spec,
        slice_id="plan_slice",
        cwd=".",
        extra_parameters=None,
        slice_directive=slice_directive,
        verification_directives=directives,
    )
    return json.dumps(sent[0], sort_keys=True, default=str)


def _key(spec, *, slice_directive, directives, reference=None, gate="dev_verify"):
    return fgr.binding_play_key(
        spec,
        None,
        slice_id="plan_slice",
        slice_directive=slice_directive,
        gate=gate,
        verification_directives=directives,
        accepted_reference=reference,
    )


@pytest.mark.parametrize("settings", [(), ("integration",)])
def test_the_binding_key_changes_exactly_when_the_runner_request_does(
    tmp_path, monkeypatch, settings,
):
    spec, directive = _spec_and_directive(tmp_path)
    monkeypatch.setattr(
        _build_verify, "_admitted_plan_build_settings", lambda _spec: settings,
    )
    combos = [
        {"slice_directive": None, "directives": ()},
        {"slice_directive": directive, "directives": ()},
        {"slice_directive": None, "directives": (directive,)},
        {"slice_directive": directive, "directives": (directive,)},
    ]
    payloads = [_payload(monkeypatch, spec, **combo) for combo in combos]
    keys = [_key(spec, **combo) for combo in combos]
    assert all(key is not None for key in keys)
    for i in range(len(combos)):
        for j in range(len(combos)):
            assert (payloads[i] == payloads[j]) == (keys[i] == keys[j]), (i, j)


def test_the_binding_key_binds_reference_settings_and_gate(tmp_path, monkeypatch):
    spec, directive = _spec_and_directive(tmp_path)
    base = _key(spec, slice_directive=directive, directives=(directive,))
    assert base is not None
    assert _key(
        spec, slice_directive=directive, directives=(directive,),
        reference={"schema_version": "made-up"},
    ) != base
    assert _key(
        spec, slice_directive=directive, directives=(directive,), gate="verify",
    ) != base
    monkeypatch.setattr(
        _build_verify, "_admitted_plan_build_settings",
        lambda _spec: ("integration",),
    )
    assert _key(spec, slice_directive=directive, directives=(directive,)) != base


def test_a_binding_key_that_cannot_be_formed_is_none():
    class _Broken:
        project_context = None

    assert fgr.binding_play_key(
        _Broken(), None, slice_id="s", slice_directive=None, gate="dev_verify",
        verification_directives=(), accepted_reference=None,
    ) is None


def test_the_settlement_sink_keeps_its_play_and_never_raises_a_key():
    sink = fgr.SettlementPlaySink()
    assert (sink.key, sink.outcome, sink.record) == (None, None, None)

    class _Broken:
        project_context = None

    record = sink.note(
        green_outcome(), {"final_status": "no_attacks"},
        spec=_Broken(), extra_parameters=None, slice_id="s",
        slice_directive=None, gate="dev_verify", verification_directives=(),
        accepted_reference=None,
    )
    assert record["binding_key"] is None
    assert record["classification"] == "success"
    assert record["returncode"] == 0
    assert record["tests_run"] == 40
    assert record["facts"] == {"final_status": "no_attacks"}
    assert sink.record == record and sink.outcome is not None
