# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Admitted, not observed: the breach loop end to end.

An admitted attack that the lane skipped with a typed SAFETY reason in both
phases takes the no-change Defender when nothing failed, leaves the
observation gate's blocker set, is recorded and stripped from an accepted
result, and the unchanged final shipping gate still decides. The child is
driven through ``main`` with the scripted backend of the breach tests; gates
are deterministic stubs that return the runner-owned records.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from crucible.workflows import breach as breach_mod
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

from .test_workflows_breach import (
    ScriptedBackend,
    _authority_cli,
    _authority_response,
    _breach_run_files,
    _breaker_with_attacks,
    _contract_aware_build_verify_stub,
    _entailment_response,
    _finding,
    _implementation_response,
    _judge_confirms,
    _patch_backend,
    _review_v2,
    _setup_authority_corpus,
)


PY_FILE = "tests/test_breach.py"
SAFETY = "SAFETY: would remove files outside the sandbox"
NEW_KEYS = (
    "admitted_not_observed",
    "admitted_not_observed_count",
    "adversarial_observation",
    "stripped_admitted_not_observed_tests",
    "all_admitted_not_observed",
    "tasks_partially_observed",
    "admitted_not_observed_total",
)


def _python_source(*, passing=("race_a",), skipped=("race_b",)) -> str:
    parts = ["import pytest\n"]
    for aid in passing:
        parts.append(f"\n\ndef test_{aid}():\n    assert True\n")
    for aid in skipped:
        parts.append(
            f'\n\n@pytest.mark.skip(reason="{SAFETY}")\n'
            f"def test_{aid}():\n    assert False\n"
        )
    return "".join(parts)


class _AuthorBackend(ScriptedBackend):
    """Write the scripted generated files on each Test Author turn."""

    def __init__(self, responses, *, author_writes, mutate_production=False):
        super().__init__(responses, mutate_production=mutate_production)
        self.author_writes = list(author_writes)

    def invoke(self, invocation):
        author = "# BREACH TEST AUTHOR" in invocation.user
        result = super().invoke(invocation)
        if author:
            writes = self.author_writes.pop(0) if self.author_writes else {}
            if writes and PY_FILE not in writes:
                (Path.cwd() / PY_FILE).unlink(missing_ok=True)
                tests = Path.cwd() / "tests"
                if tests.is_dir() and not any(tests.iterdir()):
                    tests.rmdir()
            for relative, text in writes.items():
                path = Path.cwd() / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
        return result


def _py_record(aid: str, status: str) -> dict:
    node = f"{PY_FILE}::test_{aid}"
    return {"language": "python", "id": node, "status": status, "line": node}


def _outcome(
    *records: dict,
    classification: str = "success",
    returncode: int = 0,
    values: dict[str, float] | None = None,
) -> BuildVerifyOutcome:
    payload = {
        "values": values or {},
        "raw_output": "\n".join(str(record["line"]) for record in records),
        "test_observations": list(records),
    }
    return BuildVerifyOutcome(
        classification,
        build=None,
        verify=RunnerResult(
            role="verify",
            runner="tests.named_attack_runner",
            returncode=returncode,
            values=values or {},
            raw_output=json.dumps(payload).encode("utf-8"),
            stderr=b"",
            duration_s=0.01,
        ),
    )


def _final_gate_refusing_safety_nodes(*paths: str):
    """The final shipping gate: refuses (an extra skip) while a SAFETY node
    is still in a generated file, as the clean-base comparison does."""

    def _gate(_kwargs):
        for relative in paths:
            path = Path.cwd() / relative
            if path.is_file() and "SAFETY:" in path.read_text(encoding="utf-8"):
                return _outcome(
                    classification="verify_failed",
                    returncode=1,
                    values={"tests_skipped": 4.0, "worsened_failures": 1.0},
                )
        return _outcome(values={"tests_skipped": 3.0})

    return _gate


def _patch_gates(monkeypatch, outcomes: list) -> list[dict]:
    calls: list[dict] = []
    queue = list(outcomes)

    def _gate(*_args, **kwargs):
        calls.append({"slice_id": kwargs.get("slice_id")})
        item = queue.pop(0)
        return item(kwargs) if callable(item) else item

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )
    calls.append({"remaining": queue})
    return calls


def _judge_ruling(decision: str, *ids: str, disposition: str) -> str:
    return _review_v2(
        decision,
        "Each admitted attack was weighed against its ledger row.",
        [_finding(
            finding_id=f"{ids[0]}_ruled",
            criterion_id="attack_execution",
            severity="Medium",
            disposition=disposition,
            category="surviving_test",
            excerpt=f'"attack_id":"{ids[0]}"',
            targets=list(ids),
        )],
        sources_reviewed=["artifact", *(f"prior:breaker:{aid}" for aid in ids)],
    )


def _judge_pass(*ids: str) -> str:
    return _judge_ruling("pass", *ids, disposition="addressed")


def _judge_inconclusive(*ids: str) -> str:
    return _judge_ruling("inconclusive", *ids, disposition="confirmed")


def _judge_rejects(*ids: str) -> str:
    return _review_v2(
        "reject",
        "The executed evidence shows the approach is not viable.",
        [_finding(
            finding_id="approach_flaw",
            criterion_id="approach_viability",
            severity="Critical",
            disposition="unfixable",
            category="fundamental_flaw",
            excerpt=f'"attack_id":"{ids[0]}"',
            targets=list(ids),
        )],
        sources_reviewed=["artifact", *(f"prior:breaker:{aid}" for aid in ids)],
    )


def _judge_dismisses(dismissed: str, *ids: str) -> str:
    return _review_v2(
        "pass",
        "No confirmed blocking attack remains.",
        [_finding(
            finding_id=f"{dismissed}_closed",
            criterion_id="attack_execution",
            severity="High",
            disposition="dismissed",
            category="dismissed_attack",
            excerpt=f'"attack_id":"{dismissed}"',
            targets=[dismissed],
        )],
        sources_reviewed=["artifact", *(f"prior:breaker:{aid}" for aid in ids)],
    )


def _admission(*ids: str) -> list[str]:
    return [
        _breaker_with_attacks(*ids),
        _authority_response({aid: "compatible" for aid in ids}),
        _entailment_response({aid: "entailed" for aid in ids}),
    ]


def _run(corpus, diff, authority_args, *, rounds: int = 1) -> int:
    return breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", str(rounds),
        *authority_args,
    ])


def _defender_calls(scripted) -> list:
    # The typed block-reason call quotes the Defender's directive, header
    # included; it is not a Defender call.
    return [
        call for call in scripted.calls
        if "# BREACH DEFENDER — production fix" in call.user
        and "defender_terminal_report" not in call.user
    ]


def _reason_calls(scripted) -> list:
    return [
        call for call in scripted.calls
        if "defender_terminal_report" in call.user
    ]


def _judge_calls(scripted) -> list:
    return [
        call for call in scripted.calls
        if "technical judge evaluating" in call.system
    ]


def _keys_anywhere(value, keys=NEW_KEYS, *, skip_ledger_rows=False) -> set[str]:
    """Every listed key found at any depth (optionally not inside ledgers)."""

    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys:
                found.add(key)
            if skip_ledger_rows and key == "attack_ledger":
                continue
            found |= _keys_anywhere(item, keys, skip_ledger_rows=skip_ledger_rows)
    elif isinstance(value, list):
        for item in value:
            found |= _keys_anywhere(item, keys, skip_ledger_rows=skip_ledger_rows)
    return found


def _setup(tmp_path, monkeypatch, responses, *, writes, gates, mutate=False):
    corpus, diff = _setup_authority_corpus(tmp_path)
    authority_args, _ = _authority_cli(tmp_path)
    scripted = _AuthorBackend(
        responses, author_writes=writes, mutate_production=mutate,
    )
    _patch_backend(monkeypatch, scripted)
    calls = _patch_gates(monkeypatch, gates)
    monkeypatch.chdir(tmp_path)
    return corpus, diff, authority_args, scripted, calls


# ----------------------------------------------------------------------
# (b) one passed, one SAFETY-skipped: no Defender model, Judge, record,
# strip, unchanged final gate passes (F4: the suite fails on the skip)
# ----------------------------------------------------------------------


def _skip_beside_pass_gates():
    failed_by_skip = dict(
        classification="verify_failed",
        returncode=1,
        values={"tests_skipped": 4.0, "worsened_failures": 1.0},
    )
    return [
        _outcome(
            _py_record("race_a", "passed"),
            _py_record("race_b", "not_observed"),
            **failed_by_skip,
        ),
        _outcome(
            _py_record("race_a", "passed"),
            _py_record("race_b", "not_observed"),
            **failed_by_skip,
        ),
        _final_gate_refusing_safety_nodes(PY_FILE),
    ]


def test_safety_skip_beside_a_pass_proceeds_with_one_typed_record(
    tmp_path: Path, monkeypatch,
):
    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=_skip_beside_pass_gates(),
    )

    assert _run(corpus, diff, authority_args) == 0

    assert _defender_calls(scripted) == []
    assert len(_judge_calls(scripted)) == 1
    # The Judge saw the typed marker on the skipped row only.
    judge_input = _judge_calls(scripted)[0].user
    assert judge_input.count("admitted_not_observed") == 1
    assert judge_input.count("safety_skip") == 1
    assert len(calls) - 1 == 3  # pre-fix, post-fix, final shipping
    summary, outcome, events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    assert outcome["terminal_class"] == "succeeded"
    (record,) = summary["admitted_not_observed"]
    assert record == {
        "schema_version": "crucible.breach.admitted-not-observed.v1",
        "attack_id": "race_b",
        "test_id": "test_race_b",
        "tier_id": "t0",
        "round": 0,
        "bound_requirements": [{
            "slice_id": "source-fix",
            "requirement_index": 0,
            "requirement_sha256": hashlib.sha256(
                b"the required behavior"
            ).hexdigest(),
        }],
        "reason_kind": "safety_skip",
        "reason_text": SAFETY,
        "lane": "python",
        "test_file": PY_FILE,
        "pre_fix_line": f"{PY_FILE}::test_race_b",
        "post_fix_line": f"{PY_FILE}::test_race_b",
        "stripped": True,
    }
    assert summary["admitted_not_observed_count"] == 1
    assert summary["adversarial_observation"] == "partially_observed"
    assert summary["stripped_admitted_not_observed_tests"] == 1
    assert "all_admitted_not_observed" not in summary
    shipped = (tmp_path / PY_FILE).read_text(encoding="utf-8")
    assert "test_race_b" not in shipped and "SAFETY" not in shipped
    assert "def test_race_a" in shipped
    ledger = summary["rounds"][0]["attack_ledger"]
    assert "admitted_not_observed" not in ledger[0]
    assert ledger[1]["admitted_not_observed"] == {
        "reason_kind": "safety_skip", "lane": "python",
    }
    # F3: no round-level list; only the per-row marker.
    assert "admitted_not_observed" not in summary["rounds"][0]
    assert summary["rounds"][0]["defender_classification"] == (
        "success_pre_fix_no_attack_failed"
    )
    not_required = [e for e in events if e.get("status") == "defender_not_required"]
    assert not_required == [{
        "round": 0,
        "status": "defender_not_required",
        "reason": "no_admitted_attack_failed_pre_fix",
        "attack_ids": ["race_a", "race_b"],
        "admitted_not_observed_attack_ids": ["race_b"],
    }]
    assert [e for e in events if e.get("status") == "admitted_not_observed"] == [
        {"status": "admitted_not_observed", "attack_ids": ["race_b"], "count": 1}
    ]
    from assay import Implementation

    defender = next(
        corpus.get_record(ref, as_type=Implementation)
        for ref in summary["implementation_refs"]
        if corpus.get_record(ref, as_type=Implementation).classification
        == "success_pre_fix_no_attack_failed"
    )
    assert defender.files_modified == ()
    assert defender.cost_usd == 0.0
    assert json.loads(corpus.get_artifact(defender.transcript_ref)) == {
        "schema_version": "crucible.breach.defender-not-required.v1",
        "reason": "no_admitted_attack_failed_pre_fix",
        "round": 0,
        "attack_ids": ["race_a", "race_b"],
        "admitted_not_observed_attack_ids": ["race_b"],
        "tier_id": "t0",
        "pre_fix_classification": "verify_failed",
    }


NOT_ATTACKED = "not_attacked_safety_exempt"
EXEMPT_KEYS = (
    "safety_exempt_not_attacked",
    "safety_exempt_not_attacked_count",
    "safety_exempt_not_attacked_severities",
    "safety_exempt_judge_decision",
)


def _all_exempt_gates() -> list:
    return [
        _outcome(_py_record("race_b", "not_observed")),
        _outcome(_py_record("race_b", "not_observed")),
        # Reached only if the round were accepted.
        _final_gate_refusing_safety_nodes(PY_FILE),
    ]


def _assert_not_attacked(tmp_path, corpus, calls, *, decision: str) -> dict:
    summary, outcome, events = _breach_run_files(corpus)
    assert summary["status"] == NOT_ATTACKED
    assert outcome["terminal_class"] == "inconclusive"
    assert outcome["detail_status"] == NOT_ATTACKED
    # Nothing was accepted: no strip, no final shipping gate, the generated
    # file is gone with the restore.
    assert len(calls) - 1 == 2
    assert not (tmp_path / PY_FILE).exists()
    (record,) = summary["safety_exempt_not_attacked"]
    assert record == {
        "schema_version": "crucible.breach.safety-exempt-not-attacked.v1",
        "attack_id": "race_b",
        "test_id": "test_race_b",
        "tier_id": "t0",
        "round": 0,
        "bound_requirements": [{
            "slice_id": "source-fix",
            "requirement_index": 0,
            "requirement_sha256": hashlib.sha256(
                b"the required behavior"
            ).hexdigest(),
        }],
        "reason_kind": "safety_skip",
        "reason_text": SAFETY,
        "lane": "python",
        "test_file": PY_FILE,
        "pre_fix_line": f"{PY_FILE}::test_race_b",
        "post_fix_line": f"{PY_FILE}::test_race_b",
        "stripped": False,
        "severity": "High",
    }
    assert summary["safety_exempt_not_attacked_count"] == 1
    assert summary["safety_exempt_not_attacked_severities"] == {"High": 1}
    assert summary["safety_exempt_judge_decision"] == decision
    # None of the accepted-unobserved keys, at any level but the ledger row.
    assert _keys_anywhere(summary, skip_ledger_rows=True) == set()
    assert summary["rounds"][0]["attack_ledger"][0]["admitted_not_observed"] == {
        "reason_kind": "safety_skip", "lane": "python",
    }
    assert [e for e in events if e.get("status") == NOT_ATTACKED] == [
        {"status": NOT_ATTACKED, "attack_ids": ["race_b"], "count": 1}
    ]
    assert not [e for e in events if e.get("status") == "admitted_not_observed"]
    return summary


def test_all_exempt_round_with_a_judge_pass_never_proceeds(
    tmp_path: Path, monkeypatch,
):
    """Every admitted attack was skipped for safety and none ran: a Judge
    pass ends the round not attacked, never ``proceed`` and never partly
    observed. (Before this change: ``proceed``, the strip, the final gate,
    ``partially_observed`` and ``all_admitted_not_observed``.)"""

    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_b"),
            _implementation_response(),
            _judge_pass("race_b"),
        ],
        writes=[{PY_FILE: _python_source(passing=())}],
        gates=_all_exempt_gates(),
    )

    assert _run(corpus, diff, authority_args) == 3

    assert _defender_calls(scripted) == []
    assert len(_judge_calls(scripted)) == 1
    _assert_not_attacked(tmp_path, corpus, calls, decision="pass")


def test_all_exempt_round_with_a_dismissing_judge_pass_never_proceeds(
    tmp_path: Path, monkeypatch,
):
    corpus, diff, authority_args, _scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_b"),
            _implementation_response(),
            _judge_dismisses("race_b", "race_b"),
        ],
        writes=[{PY_FILE: _python_source(passing=())}],
        gates=_all_exempt_gates(),
    )

    assert _run(corpus, diff, authority_args) == 3

    _assert_not_attacked(tmp_path, corpus, calls, decision="pass")


def test_all_exempt_round_with_a_narrow_judge_inconclusive_ends_not_attacked(
    tmp_path: Path, monkeypatch,
):
    """The Judge had nothing to rule on: one finding on
    ``attack_execution`` naming the exempt attack. (Before this change:
    ``inconclusive_judge``, a halt.)"""

    corpus, diff, authority_args, _scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_b"),
            _implementation_response(),
            _judge_inconclusive("race_b"),
        ],
        writes=[{PY_FILE: _python_source(passing=())}],
        gates=_all_exempt_gates(),
    )

    assert _run(corpus, diff, authority_args) == 3

    _assert_not_attacked(tmp_path, corpus, calls, decision="inconclusive")


@pytest.mark.parametrize(
    ("judge", "rc", "status"),
    [
        (_judge_confirms("race_b"), 1, "max_rounds_exhausted"),
        (_judge_rejects("race_b"), 2, "reject"),
    ],
    ids=["revise", "reject"],
)
def test_revise_or_reject_in_an_all_exempt_round_keeps_todays_path(
    tmp_path: Path, monkeypatch, judge: str, rc: int, status: str,
):
    corpus, diff, authority_args, _scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_b"),
            _implementation_response(),
            judge,
        ],
        writes=[{PY_FILE: _python_source(passing=())}],
        gates=_all_exempt_gates()[:2],
    )

    assert _run(corpus, diff, authority_args) == rc

    summary, _outcome_record, events = _breach_run_files(corpus)
    assert summary["status"] == status
    assert _keys_anywhere(summary, EXEMPT_KEYS) == set()
    assert not [e for e in events if e.get("status") == NOT_ATTACKED]
    assert not [
        e for e in events if e.get("status") == "all_exempt_pass_refused"
    ]


def test_second_round_all_exempt_pass_refuses_the_exit(
    tmp_path: Path, monkeypatch,
):
    """No attack of the phase ran, but the deciding round is the second: the
    exit is refused and the Judge pass halts instead of ``proceed``."""

    second = _python_source(passing=(), skipped=("race_c",))
    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_b"),
            _implementation_response(),
            _judge_confirms("race_b"),
            *_admission("race_c"),
            _implementation_response(),
            _judge_pass("race_c"),
        ],
        writes=[{PY_FILE: _python_source(passing=())}, {PY_FILE: second}],
        gates=[
            _outcome(_py_record("race_b", "not_observed")),
            _outcome(_py_record("race_b", "not_observed")),
            _outcome(_py_record("race_c", "not_observed")),
            _outcome(_py_record("race_c", "not_observed")),
            _final_gate_refusing_safety_nodes(PY_FILE),
        ],
    )

    assert _run(corpus, diff, authority_args, rounds=2) == 3

    assert len(_judge_calls(scripted)) == 2
    summary, _outcome_record, events = _breach_run_files(corpus)
    assert summary["status"] == "inconclusive_judge"
    assert len(calls) - 1 == 4
    assert _keys_anywhere(summary, EXEMPT_KEYS) == set()
    assert _keys_anywhere(summary, skip_ledger_rows=True) == set()
    assert [
        e for e in events if e.get("status") == "all_exempt_pass_refused"
    ] == [{
        "round": 1,
        "status": "all_exempt_pass_refused",
        "refusal": "more_than_one_round",
    }]
    assert not (tmp_path / PY_FILE).exists()


# ----------------------------------------------------------------------
# (b') without the strip the run does not ship; F7: the final gate is
# skipped when the post-strip check fails, and the restore happens once
# ----------------------------------------------------------------------


def test_post_strip_check_refuses_a_node_left_in_place(
    tmp_path: Path, monkeypatch,
):
    corpus, diff, authority_args, _scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=_skip_beside_pass_gates(),
    )
    monkeypatch.setattr(breach_mod, "_strip_exempt_tests", lambda *a, **k: 0)
    restores: list[int] = []
    original_restore = breach_mod.MutationTransaction.restore

    def _counting_restore(self, *args, **kwargs):
        restores.append(1)
        return original_restore(self, *args, **kwargs)

    monkeypatch.setattr(
        breach_mod.MutationTransaction, "restore", _counting_restore,
    )

    assert _run(corpus, diff, authority_args) == 3

    summary, _outcome_record, events = _breach_run_files(corpus)
    assert summary["status"] == "inconclusive_post_strip_verify"
    # The final shipping gate never ran (pre-fix and post-fix only).
    assert len(calls) - 1 == 2
    assert len(restores) == 1
    assert not (tmp_path / PY_FILE).exists()
    assert (tmp_path / "file").read_text(encoding="utf-8") == "new\n"
    assert _keys_anywhere(summary, skip_ledger_rows=True) == set()
    assert not [e for e in events if e.get("status") == "admitted_not_observed"]


def test_final_gate_refuses_when_the_node_ships(
    tmp_path: Path, monkeypatch,
):
    corpus, diff, authority_args, _scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=_skip_beside_pass_gates(),
    )
    monkeypatch.setattr(
        breach_mod, "_strip_admitted_not_observed", lambda *a, **k: 0,
    )

    assert _run(corpus, diff, authority_args) == 3

    summary, _outcome_record, _events = _breach_run_files(corpus)
    assert summary["status"] == "inconclusive_post_strip_verify"
    assert len(calls) - 1 == 3
    assert not (tmp_path / PY_FILE).exists()
    assert _keys_anywhere(summary, skip_ledger_rows=True) == set()


# ----------------------------------------------------------------------
# (d) a failed attack beside a SAFETY skip still dispatches the Defender
# ----------------------------------------------------------------------


def test_failed_unfixable_attack_beside_safety_skip_halts_as_today(
    tmp_path: Path, monkeypatch,
):
    """(g) A failed attack the Defender cannot fix ends the breach
    ``incomplete`` before the post-fix gate and the Judge; no record.

    The BLOCKED Defender changed nothing, so its typed block reason is asked
    once and recorded for the failed attack only; the halt is unchanged."""

    from .test_workflows_breach import _blocked_implementation_result
    from .test_workflows_breach_block_reason import (
        _reason_finding,
        _reason_response,
    )

    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _reason_response([
                _reason_finding(
                    "race_a",
                    "cannot_fix",
                    excerpt="concrete dependency is unavailable",
                ),
            ]),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=[
            _outcome(
                _py_record("race_a", "failed"),
                _py_record("race_b", "not_observed"),
                classification="verify_failed",
                returncode=1,
            ),
        ],
    )
    original_invoke = scripted.invoke

    def _blocked_defender(invocation):
        if (
            "# BREACH DEFENDER — production fix" not in invocation.user
            or "defender_terminal_report" in invocation.user
        ):
            return original_invoke(invocation)
        scripted.calls.append(invocation)
        scripted._responses.pop(0)
        return _blocked_implementation_result(invocation)

    scripted.invoke = _blocked_defender

    assert _run(corpus, diff, authority_args) == 3

    assert len(_defender_calls(scripted)) == 1
    assert _judge_calls(scripted) == []
    assert len(calls) - 1 == 1
    summary, _outcome_record, events = _breach_run_files(corpus)
    assert summary["status"] == "incomplete"
    assert _keys_anywhere(summary) == set()
    assert not [e for e in events if e.get("status") == "defender_not_required"]
    assert not (tmp_path / PY_FILE).exists()
    assert len(_reason_calls(scripted)) == 1
    reason = summary["rounds"][0]["defender_block_reason"]
    assert [row["attack_id"] for row in reason["attack_reasons"]] == ["race_a"]
    assert reason["attack_reasons"][0]["reason_kind"] == "cannot_fix"


def test_failed_attack_beside_safety_skip_dispatches_the_defender(
    tmp_path: Path, monkeypatch,
):
    corpus, diff, authority_args, scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=[
            _outcome(
                _py_record("race_a", "failed"),
                _py_record("race_b", "not_observed"),
                classification="verify_failed",
                returncode=1,
            ),
            _outcome(
                _py_record("race_a", "passed"),
                _py_record("race_b", "not_observed"),
            ),
            _final_gate_refusing_safety_nodes(PY_FILE),
        ],
        mutate=True,
    )

    assert _run(corpus, diff, authority_args) == 0

    assert len(_defender_calls(scripted)) == 1
    summary, _outcome_record, events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    assert [r["attack_id"] for r in summary["admitted_not_observed"]] == ["race_b"]
    assert not [e for e in events if e.get("status") == "defender_not_required"]
    assert summary["rounds"][0]["defender_classification"] != (
        "success_pre_fix_no_attack_failed"
    )


# ----------------------------------------------------------------------
# (e) a runner error beside a SAFETY skip keeps today's authoring repair
# ----------------------------------------------------------------------


def test_runner_error_beside_safety_skip_gets_the_authoring_repair(
    tmp_path: Path, monkeypatch,
):
    corpus, diff, authority_args, _scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}, {PY_FILE: _python_source()}],
        gates=[
            _outcome(
                _py_record("race_a", "runner_error"),
                _py_record("race_b", "not_observed"),
                classification="verify_failed",
                returncode=1,
            ),
            _outcome(
                _py_record("race_a", "passed"),
                _py_record("race_b", "not_observed"),
            ),
            _outcome(
                _py_record("race_a", "passed"),
                _py_record("race_b", "not_observed"),
            ),
            _final_gate_refusing_safety_nodes(PY_FILE),
        ],
    )

    assert _run(corpus, diff, authority_args) == 0

    _summary, _outcome_record, events = _breach_run_files(corpus)
    statuses = [e.get("status") for e in events]
    repair = statuses.index("test_author_repair")
    assert next(
        e for e in events if e.get("status") == "test_author_repair"
    )["attack_ids"] == ["race_a"]
    # The no-change Defender is taken only after the repaired observation.
    assert statuses.index("defender_not_required") > repair


# ----------------------------------------------------------------------
# (f) a Judge that revises, rejects or is inconclusive keeps its meaning;
# no new key at the summary or round level (F3)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("judge", "rc", "status"),
    [
        (_judge_confirms("race_b"), 1, "max_rounds_exhausted"),
        (_judge_rejects("race_a", "race_b"), 2, "reject"),
        (_judge_inconclusive("race_a", "race_b"), 3, "inconclusive_judge"),
    ],
    ids=["revise", "reject", "inconclusive"],
)
def test_judge_other_than_pass_beside_safety_skip_is_unchanged(
    tmp_path: Path, monkeypatch, judge: str, rc: int, status: str,
):
    corpus, diff, authority_args, scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            judge,
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=_skip_beside_pass_gates()[:2],
    )

    assert _run(corpus, diff, authority_args) == rc

    assert len(_judge_calls(scripted)) == 1
    summary, _outcome_record, events = _breach_run_files(corpus)
    assert summary["status"] == status
    # Neither the summary nor any round carries a list or a count; only
    # the Judge's ledger row carries the marker.
    assert _keys_anywhere(summary, skip_ledger_rows=True) == set()
    for round_summary in summary["rounds"]:
        assert "admitted_not_observed" not in round_summary
    assert summary["rounds"][0]["attack_ledger"][1]["admitted_not_observed"] == {
        "reason_kind": "safety_skip", "lane": "python",
    }
    assert not [e for e in events if e.get("status") == "admitted_not_observed"]
    assert not (tmp_path / PY_FILE).exists()


# ----------------------------------------------------------------------
# F1: only the accepting round's ledger yields records and the strip
# ----------------------------------------------------------------------


def test_exempt_row_of_an_earlier_round_gets_no_record_or_strip(
    tmp_path: Path, monkeypatch,
):
    round_one = _python_source(passing=("race_c",), skipped=("race_b",))
    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_confirms("race_a"),
            *_admission("race_c"),
            _implementation_response(),
            _judge_pass("race_c"),
        ],
        writes=[{PY_FILE: _python_source()}, {PY_FILE: round_one}],
        gates=[
            *_skip_beside_pass_gates()[:2],
            _outcome(_py_record("race_c", "passed")),
            _outcome(_py_record("race_c", "passed")),
            _final_gate_refusing_safety_nodes(PY_FILE),
        ],
    )

    # Round two's Judge passed; race_b was exempt only in round one and is
    # absent from round two, so it is not recorded and not stripped: the
    # node still in the file makes the unchanged final gate refuse.
    assert _run(corpus, diff, authority_args, rounds=2) == 3

    assert len(_judge_calls(scripted)) == 2
    assert len(calls) - 1 == 5
    summary, _outcome_record, _events = _breach_run_files(corpus)
    assert summary["status"] == "inconclusive_post_strip_verify"
    assert _keys_anywhere(summary, skip_ledger_rows=True) == set()
    assert "admitted_not_observed" in summary["rounds"][0]["attack_ledger"][1]
    assert all(
        "admitted_not_observed" not in row
        for row in summary["rounds"][1]["attack_ledger"]
    )


# ----------------------------------------------------------------------
# condition 1: other not-observed forms keep today's path
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        _python_source().replace(
            f'@pytest.mark.skip(reason="{SAFETY}")',
            '@pytest.mark.xfail(reason="SAFETY: expected to fail")',
        ),
        _python_source().replace(SAFETY, "would remove files"),
        _python_source().replace("def test_race_b", "def helper_race_b"),
    ],
    ids=["expected_failure_mark", "skip_without_reason", "missing_node"],
)
def test_other_not_observed_forms_keep_todays_path(
    tmp_path: Path, monkeypatch, source: str,
):
    corpus, diff, authority_args, scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: source}] * 3,
        gates=[*_skip_beside_pass_gates()[:2]] * 3,
    )

    rc = _run(corpus, diff, authority_args)

    summary, _outcome_record, events = _breach_run_files(corpus)
    assert rc != 0
    assert summary["status"] != "proceed"
    assert _keys_anywhere(summary) == set()
    assert not [
        e for e in events
        if e.get("reason") == "no_admitted_attack_failed_pre_fix"
    ]


def _post_fix_line_not_the_lanes_shape() -> list[dict]:
    record = _py_record("race_b", "not_observed")
    record["line"] = f"{record['id']} SKIPPED"
    return [record]


def _post_fix_two_records() -> list[dict]:
    return [
        _py_record("race_b", "not_observed"),
        _py_record("race_b", "not_observed"),
    ]


@pytest.mark.parametrize(
    "post_fix_records",
    [_post_fix_line_not_the_lanes_shape, _post_fix_two_records],
    ids=["line_not_the_lanes_shape", "two_records"],
)
def test_exempt_only_before_the_fix_keeps_todays_gate(
    tmp_path: Path, monkeypatch, post_fix_records,
):
    """Condition 1, both phases: the pre-fix row is exempt (so the no-change
    Defender is taken), but the post-fix row is ``not_observed`` without the
    exemption. The row stays a blocker: a Judge pass becomes
    ``inconclusive_judge`` and no new key appears at any level."""

    failed_by_skip = dict(
        classification="verify_failed",
        returncode=1,
        values={"tests_skipped": 4.0, "worsened_failures": 1.0},
    )
    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=[
            _skip_beside_pass_gates()[0],
            _outcome(
                _py_record("race_a", "passed"),
                *post_fix_records(),
                **failed_by_skip,
            ),
            # Reached only if the row were wrongly exempt.
            _final_gate_refusing_safety_nodes(PY_FILE),
        ],
    )

    rc = _run(corpus, diff, authority_args)

    summary, _outcome_record, events = _breach_run_files(corpus)
    assert rc == 3
    assert summary["status"] == "inconclusive_judge"
    assert _defender_calls(scripted) == []
    assert [
        e for e in events
        if e.get("reason") == "no_admitted_attack_failed_pre_fix"
    ]
    assert len(_judge_calls(scripted)) == 1
    assert len(calls) - 1 == 2  # pre-fix and post-fix; no final shipping gate
    assert _keys_anywhere(summary) == set()
    assert not [e for e in events if e.get("status") == "admitted_not_observed"]
    # The workspace is restored to its pre-breach bytes, as today.
    assert not (tmp_path / PY_FILE).exists()


def test_pre_fix_exemption_must_match_its_dispatch_time_classification(
    tmp_path: Path, monkeypatch,
):
    """The pre-fix phase is classified once, at dispatch time. When the
    generated file changes before the ledger is classified (here: the SAFETY
    reason is rewritten as the ledger is built), both phases would still
    classify as exempt against the new file, but the pre-fix classification
    no longer matches the one made at dispatch time: the row is not exempt
    and keeps today's gate."""

    original_ledger = breach_mod._build_attack_ledger

    def _ledger_after_a_rewrite(*args, **kwargs):
        path = Path.cwd() / PY_FILE
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                SAFETY, "SAFETY: a different reason written later",
            ),
            encoding="utf-8",
        )
        return original_ledger(*args, **kwargs)

    monkeypatch.setattr(
        breach_mod, "_build_attack_ledger", _ledger_after_a_rewrite,
    )
    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{PY_FILE: _python_source()}],
        gates=[
            *_skip_beside_pass_gates()[:2],
            # Reached only if the row were wrongly exempt.
            _final_gate_refusing_safety_nodes(PY_FILE),
        ],
    )

    rc = _run(corpus, diff, authority_args)

    summary, _outcome_record, events = _breach_run_files(corpus)
    # The dispatch-time classification took the no-change Defender.
    assert [
        e for e in events
        if e.get("reason") == "no_admitted_attack_failed_pre_fix"
    ]
    assert _defender_calls(scripted) == []
    assert rc == 3
    assert summary["status"] == "inconclusive_judge"
    assert len(_judge_calls(scripted)) == 1
    assert len(calls) - 1 == 2  # pre-fix and post-fix; no final shipping gate
    assert _keys_anywhere(summary) == set()
    assert not [e for e in events if e.get("status") == "admitted_not_observed"]
    assert not (tmp_path / PY_FILE).exists()


# ----------------------------------------------------------------------
# (a) a fully observed run: unchanged path and bytes
# ----------------------------------------------------------------------

_SUMMARY_KEYS_MAIN = {
    "status", "lifecycle_deferred_to_parent", "authority_digest",
    "authority_view", "rounds_run", "max_rounds", "response_retry_budget",
    "spent_usd", "costs", "persistence", "test_file",
    "stripped_dismissed_tests", "final_workspace_diff_ref",
    "final_workspace_files", "implementation_refs",
    "transport_failure_rounds", "rounds", "version",
}
_ROUND_KEYS_MAIN = {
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
}
_LEDGER_ROW_KEYS_MAIN = {"attack_id", "generated_oracle", "pre_fix", "post_fix"}
# The no-change Defender record of an all-passed round, byte for byte.
_ALL_PASSED_PAYLOAD_MAIN = (
    b'{"attack_ids":["race_a"],"pre_fix_classification":"success",'
    b'"reason":"all_admitted_attacks_passed_pre_fix","round":0,'
    b'"schema_version":"crucible.breach.defender-not-required.v1"}'
)


@pytest.mark.parametrize("shape", ["all_passed", "failed_then_passed"])
def test_fully_observed_round_is_unchanged(
    tmp_path: Path, monkeypatch, shape: str,
):
    source = _python_source(passing=("race_a",), skipped=())
    pre = (
        _outcome(_py_record("race_a", "passed"))
        if shape == "all_passed"
        else _outcome(
            _py_record("race_a", "failed"),
            classification="verify_failed",
            returncode=1,
        )
    )
    responses = [*_admission("race_a"), _implementation_response()]
    if shape != "all_passed":
        responses.append(_implementation_response())
    responses.append(_judge_pass("race_a"))
    corpus, diff, authority_args, scripted, _calls = _setup(
        tmp_path, monkeypatch, responses,
        writes=[{PY_FILE: source}],
        gates=[pre, _outcome(_py_record("race_a", "passed")), _outcome()],
        mutate=shape != "all_passed",
    )

    assert _run(corpus, diff, authority_args) == 0

    summary, _outcome_record, events = _breach_run_files(corpus)
    assert set(summary) == _SUMMARY_KEYS_MAIN
    assert set(summary["rounds"][0]) == _ROUND_KEYS_MAIN
    for row in summary["rounds"][0]["attack_ledger"]:
        assert set(row) == _LEDGER_ROW_KEYS_MAIN
    assert _keys_anywhere(summary) == set()
    assert _keys_anywhere(events) == set()
    assert not [e for e in events if e.get("status") == "admitted_not_observed"]
    from assay import Implementation

    if shape == "all_passed":
        assert _defender_calls(scripted) == []
        defender = next(
            corpus.get_record(ref, as_type=Implementation)
            for ref in summary["implementation_refs"]
            if corpus.get_record(ref, as_type=Implementation).classification
            == "success_pre_fix_attacks_passed"
        )
        assert corpus.get_artifact(defender.transcript_ref) == (
            _ALL_PASSED_PAYLOAD_MAIN
        )
        assert [
            e for e in events if e.get("status") == "defender_not_required"
        ] == [{
            "round": 0,
            "status": "defender_not_required",
            "reason": "all_admitted_attacks_passed_pre_fix",
            "attack_ids": ["race_a"],
        }]
    else:
        assert len(_defender_calls(scripted)) == 1


# The Judge evidence of a fixed, fully observed ledger, recorded by running
# the same call against the code before this change.
_JUDGE_EVIDENCE_SHA256_MAIN = (
    "42e653714071a27bae866c5c8b527a2bdd13daeb8a0bcb4515bb14b1e5243d83"
)


def test_judge_evidence_of_a_fully_observed_ledger_is_unchanged():
    from assay import AttackSpec, Finding

    findings = tuple(
        Finding(
            id=aid,
            severity="High",
            category="correctness",
            evidence=(),
            suggested_action="exercise the boundary",
            source="llm",
            criterion_id="correctness",
            confidence=0.99,
            disposition="confirmed",
            attack_spec=AttackSpec(
                "Construct it.", f"Exercise {aid}.", f"The {aid} holds.",
            ),
        )
        for aid in ("race_a", "race_c")
    )
    pre = _outcome(
        _py_record("race_a", "failed"),
        _py_record("race_c", "passed"),
        classification="verify_failed",
        returncode=1,
    )
    post = _outcome(
        _py_record("race_a", "passed"),
        _py_record("race_c", "passed"),
    )
    ledger = breach_mod._build_attack_ledger(
        findings, pre, post, language="python",
    )
    evidence = breach_mod._build_judge_evidence(
        breaker_findings=findings,
        defender_classification="success",
        defender_files=("file",),
        current_diff=b"--- a/file\n+++ b/file\n",
        attack_ledger=ledger,
        pre_fix=pre,
        post_fix=post,
    )
    assert hashlib.sha256(evidence).hexdigest() == _JUDGE_EVIDENCE_SHA256_MAIN


# ----------------------------------------------------------------------
# The observation gate with the default argument is today's gate
# ----------------------------------------------------------------------


def _verdict(decision: str):
    from assay import ContentHash, ReviewCoverage, Verdict

    return Verdict(
        rubric="breach_judge",
        decision=decision,
        findings=(),
        artifact_ref=ContentHash("sha256:" + "0" * 64),
        artifact_commit=None,
        reasoning="ruled.",
        coverage=ReviewCoverage(
            complete=True, sources_reviewed=("artifact",), omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )


_STATUSES = ("passed", "failed", "not_observed", "runner_error", None)


@pytest.mark.parametrize("decision", ["pass", "revise", "inconclusive", "reject"])
@pytest.mark.parametrize("first", _STATUSES)
@pytest.mark.parametrize("second", _STATUSES)
def test_gate_default_argument_equals_todays_gate(decision, first, second):
    ledger = tuple(
        {
            "attack_id": aid,
            "post_fix": ({"status": status} if status is not None else None),
        }
        for aid, status in (("race_a", first), ("race_b", second))
    )
    verdict = _verdict(decision)
    for required in (None, frozenset({"race_a"}), frozenset({"race_a", "race_b"})):
        assert breach_mod._enforce_observation_gate(
            verdict, ledger, required,
        ) == breach_mod._enforce_observation_gate(
            verdict, ledger, required, exempt_attack_ids=frozenset(),
        )


def test_gate_drops_only_exempt_rows():
    ledger = (
        {"attack_id": "race_a", "post_fix": {"status": "failed"}},
        {"attack_id": "race_b", "post_fix": {"status": "not_observed"}},
        {"attack_id": "race_c", "post_fix": {"status": "not_observed"}},
    )
    ids = frozenset({"race_a", "race_b", "race_c"})
    gate = breach_mod._enforce_observation_gate
    # A failed row still forces revise beside an exempt row.
    assert gate(
        _verdict("pass"), ledger[:2], ids, exempt_attack_ids=frozenset({"race_b"}),
    ).decision == "revise"
    # A non-exempt not-observed row still forces inconclusive.
    assert gate(
        _verdict("pass"), ledger[1:], ids, exempt_attack_ids=frozenset({"race_b"}),
    ).decision == "inconclusive"
    # Only exempt rows: the Judge's pass stands.
    passed = gate(
        _verdict("pass"), ledger[1:], ids,
        exempt_attack_ids=frozenset({"race_b", "race_c"}),
    )
    assert passed.decision == "pass" and passed.findings == ()
    # Other decisions are returned untouched.
    for decision in ("revise", "reject", "inconclusive"):
        assert gate(
            _verdict(decision), ledger, ids,
            exempt_attack_ids=frozenset({"race_b", "race_c"}),
        ) == _verdict(decision)


# ----------------------------------------------------------------------
# Record shape
# ----------------------------------------------------------------------


def test_record_carries_the_exemption_fields():
    exemption = breach_mod._SafetyExemption(
        attack_id="race_b",
        test_id="test_race_b",
        lane="rust",
        test_file="crates/alpha/tests/breach_round.rs",
        runner_line="test test_race_b ... ignored, SAFETY: x",
        reason_text="SAFETY: x",
        bound_requirements=({
            "slice_id": "s1", "requirement_index": 0,
            "requirement_sha256": "a" * 64,
        },),
    )
    pre = dataclasses.replace(exemption, runner_line="pre line")
    record = breach_mod._admitted_not_observed_record(
        pre, exemption, tier_id=None, round_index=2,
    )
    assert record["pre_fix_line"] == "pre line"
    assert record["post_fix_line"] == exemption.runner_line
    assert record["tier_id"] is None and record["round"] == 2
    assert record["stripped"] is False
    assert record["bound_requirements"] == [dict(exemption.bound_requirements[0])]
