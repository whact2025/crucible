# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A review-feedback retry call gets one write-only turn at the read limit.

A caller of the tier (the benchmark workflow, through Architect) may pass
``implementer_retry_read_limit_write_turn=True``. Each review-feedback retry
call then runs inside the bridge's ``read_limit_write_turn`` opt-in, in its
first-call form, with a fresh record list of its own: a retry
call that reaches the limit of consecutive reads with no accepted write in
that call gets the one write-only turn, once. A turn that writes nothing ends
the call as the denial did, and its reply is not the call's report; a turn
that writes lets the call go on, and its bytes meet every gate and review as
any retry's bytes do. The first call keeps its own setting, list and key.
Every other call, the build-feedback retry among them, keeps the stop at the
limit. Without the setting the tier is exactly as before.

Clients are scripted; nothing goes out.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from crucible.backends import openai_compat
from crucible.workflows import tier as tier_workflow

from tests.test_cascade_first_call_read_limit_write_turn import (
    _BASE,
    _patch,
    _reads,
    _record,
    _reply,
    _slice,
    _tier,
    _tool_names,
    _turn_records,
    _user,
)
from tests.test_workflows_tier_empty_diff_retry import _successful_gate_outcome

_SETTING = "implementer_retry_read_limit_write_turn"
_FIRST_CALL_SETTING = "implementer_first_call_read_limit_write_turn"
_LIST_KEY = "retry_read_limit_write_turns"
_EVENT_KEY = "retry_read_limit_write_turn"
_REVIEW_RETRY_MARK = "REVIEW-FEEDBACK RETRY"


@pytest.fixture
def _zero_priced_test_model(monkeypatch, tmp_path_factory):
    """The made-up model id of the scripted adapter is zero-priced."""

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n"
        "priced:\n  input_per_mtok: 1\n  output_per_mtok: 1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


# ---------- the harness: a gate, one gating review, the proxy's lists ----------


def _finding():
    from assay import Evidence, Finding

    return Finding(
        id="value-gap",
        severity="Medium",
        category="partial_delivery",
        evidence=(Evidence(
            source_id="artifact",
            kind="diff_change",
            location="target.py",
            excerpt="value = 2",
        ),),
        suggested_action="Change the value once more.",
        source="llm",
        criterion_id="slice_delivery",
        confidence=0.99,
        disposition="confirmed",
    )


def _gate_and_review(monkeypatch, *, fails: int, reject: str | None):
    """Stub the slice gate and the one gating review.

    The review rules against the first ``fails`` candidates it is shown and
    passes later ones. The gate fails the file's bytes ``reject`` and passes
    every other. Returns what each saw: the file's bytes at each gate, the
    rendered candidate at each review.
    """

    from assay import ReviewCoverage, Verdict
    from crucible.workflows import _build_verify
    from crucible.workflows._build_verify import BuildVerifyOutcome

    seen: dict[str, list] = {"gate": [], "review": []}

    def _gate(*args, **kwargs):
        content = Path(kwargs["cwd"]).joinpath("target.py").read_text(
            encoding="utf-8",
        )
        seen["gate"].append(content)
        red = reject is not None and content == reject
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="made_up_gate_stub",
            succeeded=not red,
        )
        if red:
            return BuildVerifyOutcome("verify_failed", build=None, verify=None)
        return _successful_gate_outcome()

    def _review(artifact, rubric, *, corpus, **kwargs):
        rendered = bytes(artifact)
        seen["review"].append(rendered)
        failing = len(seen["review"]) <= fails
        text = rendered.decode("utf-8")
        return Verdict(
            rubric=rubric.name,
            decision="revise" if failing else "pass",
            findings=(_finding(),) if failing else (),
            artifact_ref=corpus.put_artifact(
                rendered, kind="reviewed_artifacts",
            ),
            artifact_commit=None,
            reasoning="Made-up review.",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
                artifact_chars_total=len(text),
                artifact_chars_reviewed=len(text),
            ),
            backend_name="made-up",
            transcript_ref=corpus.put_artifact(b"[]", kind="transcripts"),
            cost_usd=0.0,
            execution=None,
        )

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", _gate,
    )
    monkeypatch.setattr(tier_workflow, "review", _review)
    return seen


def _proxy_lists(monkeypatch) -> list:
    """The record list each implementer call's proxy was given, in order."""

    given: list = []
    original = tier_workflow._MutationTerminalObservingBackend.__init__

    def _init(self, backend, stack, **kwargs):
        given.append(kwargs.get("read_limit_write_turn_records"))
        original(self, backend, stack, **kwargs)

    monkeypatch.setattr(
        tier_workflow._MutationTerminalObservingBackend, "__init__", _init,
    )
    return given


def _events(root: Path) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted((root / "corpus" / "runs").glob("*/events.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _play(
    root: Path,
    monkeypatch,
    replies,
    *,
    setting,
    first_call="absent",
    fails: int = 1,
    reject: str | None = None,
    **kwargs,
):
    """One tier with a gating review; ``setting`` is ``absent`` or a value."""

    from crucible.common.policies import ReviewPolicy

    seen = _gate_and_review(monkeypatch, fails=fails, reject=reject)
    lists = _proxy_lists(monkeypatch)
    if setting != "absent":
        kwargs[_SETTING] = setting
    rc, summary, repo, route, _g, _s, records = _tier(
        root, monkeypatch, replies, opt_in=first_call,
        skip_build_verify=False,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",), retry_budget=1,
        ),
        **kwargs,
    )
    return SimpleNamespace(
        rc=rc,
        summary=summary,
        content=repo.joinpath("target.py").read_text(encoding="utf-8"),
        calls=route.calls(),
        records=records,
        events=_events(root),
        gate=seen["gate"],
        review=seen["review"],
        lists=lists,
    )


def _first_call_writes():
    return [_reply(_patch("value = 1", "value = 2")), _reply(text="DONE")]


def _kinds(call) -> list[str]:
    return [kind for _request, kind in call]


def _turn_events(run) -> list[dict]:
    return [event for event in run.events if _EVENT_KEY in event]


def _retry_entry(**changed) -> dict:
    return {
        **_record(**changed.pop("turn", {})),
        "call_stop_reason": changed.pop("call_stop_reason", "tool_budget_exhausted"),
        "slice_id": "s0",
        "retry_kind": "review_feedback",
        "retry_attempt": 1,
        **changed,
    }


# ---------- C1, C10, C12: the review-feedback retry gets the turn ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_a_review_retry_at_the_read_limit_with_no_write_gets_the_turn(
    tmp_path, monkeypatch,
):
    run = _play(
        tmp_path, monkeypatch,
        [
            *_first_call_writes(),
            # The review-feedback retry reaches the read limit, then its
            # write-only turn writes nothing.
            _reads(), _reply(text="I would change the value again."),
        ],
        setting=True,
    )

    assert len(run.calls) == 2
    first, retry = run.calls
    assert _kinds(first) == ["off", "off"]
    assert _REVIEW_RETRY_MARK in _user(retry[0][0])
    assert _kinds(retry) == ["cascade", "cascade"]
    # The turn offers exactly the call's scoped write tools, once, at the
    # call's own per-reply figure.
    writes = _tool_names(retry[0][0]) & {
        "apply_patch", "write_source", "delete_source",
    }
    assert writes and _tool_names(retry[1][0]) == writes
    assert retry[1][0]["tool_choice"] == "required"
    assert retry[1][0]["messages"][-1]["content"] == (
        openai_compat._READ_LIMIT_WRITE_TURN_NUDGE
    )
    for key in ("max_tokens", "max_completion_tokens"):
        assert retry[1][0].get(key) == retry[0][0].get(key)
    # A fresh list for the retry call only.
    assert run.lists[0] is None
    assert isinstance(run.lists[1], list)
    assert len(run.lists) == 2
    # The record: one summary entry, one event, the adapter's call record.
    (entry,) = run.summary[_LIST_KEY]
    assert entry == _retry_entry()
    assert _turn_events(run) == [{
        "phase": 4, "slice_id": "s0", _EVENT_KEY: entry,
    }]
    assert _turn_records(run.records) == [_record()]
    assert "first_call_read_limit_write_turn" not in _slice(run.summary)
    # The call ended as at the limit: restored, re-reviewed, accepted.
    assert "implementer_terminal_dispositions" not in run.summary
    assert run.content == "value = 2\n"
    assert len(run.review) == 2
    assert run.rc == 0


# ---------- C3: an accepted write before the limit: no turn ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_a_review_retry_that_wrote_before_the_limit_gets_no_turn(
    tmp_path, monkeypatch,
):
    run = _play(
        tmp_path, monkeypatch,
        [
            *_first_call_writes(),
            _reply(_patch("value = 2", "value = 3")), _reads(),
        ],
        setting=True,
    )

    retry = run.calls[1]
    assert _kinds(retry) == ["cascade", "cascade"]
    assert all(request.get("tool_choice") != "required" for request, _k in retry)
    assert run.lists[1] == []
    assert _LIST_KEY not in run.summary
    assert _turn_events(run) == []
    assert _turn_records(run.records) == []
    # The call that wrote and then met the limit is restored as at the head.
    assert run.content == "value = 2\n"
    assert "value = 3\n" not in run.gate


# ---------- C4: without the setting the tier plays as before ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
@pytest.mark.parametrize("setting", ["absent", False])
def test_without_the_setting_a_review_retry_stops_at_the_limit(
    tmp_path, monkeypatch, setting,
):
    run = _play(
        tmp_path, monkeypatch, [*_first_call_writes(), _reads()],
        setting=setting,
    )

    # No list is passed, no opt-in is entered, the retry ends in one request.
    assert run.lists == [None, None]
    assert [_kinds(call) for call in run.calls] == [["off", "off"], ["off"]]
    assert "tool_choice" not in run.calls[1][0][0]
    assert _LIST_KEY not in run.summary
    assert _turn_events(run) == []
    assert all(_EVENT_KEY not in json.dumps(event) for event in run.events)
    assert _turn_records(run.records) == []
    assert run.content == "value = 2\n"
    assert run.rc == 0


# ---------- C5: the first call keeps its own list and key ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_the_first_call_and_the_retry_keep_their_own_lists_and_keys(
    tmp_path, monkeypatch,
):
    run = _play(
        tmp_path, monkeypatch,
        [
            # The first call: its own turn writes nothing.
            _reads(), _reply(text="I would edit the file."),
            # The edit-now retry writes.
            *_first_call_writes(),
            # The review-feedback retry: its own turn writes nothing.
            _reads(), _reply(text="Nothing to write."),
        ],
        setting=True,
        first_call=True,
    )

    # No call follows the retry's turn: the edit-now retry is the first
    # call's only.
    assert len(run.calls) == 3
    first, edit_now, retry = run.calls
    assert _kinds(first) == ["cascade", "cascade"]
    assert "EMPTY-DIFF RECOVERY" in _user(edit_now[0][0])
    assert _kinds(edit_now) == ["off", "off"]
    assert _REVIEW_RETRY_MARK in _user(retry[0][0])
    assert _kinds(retry) == ["cascade", "cascade"]
    assert run.lists[1] is None
    assert run.lists[0] is not run.lists[2]
    assert len(run.lists[0]) == 1 and len(run.lists[2]) == 1
    assert _slice(run.summary)["first_call_read_limit_write_turn"] == {
        **_record(),
        "call_stop_reason": "tool_budget_exhausted",
        "call_classification": "hard_fail_max_turns",
        "slice_went_on": ["edit_now_retry"],
    }
    assert run.summary[_LIST_KEY] == [_retry_entry()]
    assert _turn_records(run.records) == [_record(), _record()]
    assert run.content == "value = 2\n"


# ---------- C6: a no-write turn's reply is not the call's report ----------


def _retry_path(run) -> tuple:
    """What the tier did after the retry call, for comparison with the head."""

    return (
        run.rc,
        run.content,
        run.summary["status"],
        "implementer_terminal_dispositions" in run.summary,
        _slice(run.summary)["implementer_terminal_disposition"],
        "phase_4_pre_breach_fallback" in run.summary,
        len(run.review),
        [event["review_retry"] for event in run.events if "review_retry" in event],
        sorted({
            key
            for event in run.events
            if event.get("phase") == 4 and _EVENT_KEY not in event
            for key in event
        }),
    )


# The head's play of a review-feedback retry that ends at the read limit
# while the review rules against both candidates (the at-the-limit form
# below is that play: no setting is passed).
_AT_THE_LIMIT = (
    3,
    "value = 2\n",
    "review_failed",
    False,
    None,
    False,
    2,
    [1],
    [
        "finding_count", "infrastructure_failure", "passed", "phase",
        "review_attempt", "review_retry", "rubric", "union_diff_bytes",
    ],
)


@pytest.mark.usefixtures("_zero_priced_test_model")
@pytest.mark.parametrize("form", ["at_the_limit", "turn_plain", "turn_blocked"])
def test_a_turn_that_writes_nothing_leaves_the_retry_path_as_at_the_limit(
    tmp_path, monkeypatch, form,
):
    retry = {
        "at_the_limit": [_reads()],
        "turn_plain": [_reads(), _reply(text="I would change the value again.")],
        "turn_blocked": [_reads(), _reply(text="BLOCKED: made-up reason")],
    }[form]
    # The review rules against both candidates: the retry budget of one is
    # spent and the tier decides on the failed review.
    run = _play(
        tmp_path, monkeypatch, [*_first_call_writes(), *retry],
        setting="absent" if form == "at_the_limit" else True,
        fails=2,
    )

    assert _retry_path(run) == _AT_THE_LIMIT
    if form == "at_the_limit":
        assert _LIST_KEY not in run.summary
        assert _turn_events(run) == []
    else:
        # The turn's reply is kept in the turn's record only.
        disposition = (
            {"reply_disposition": "blocked"} if form == "turn_blocked" else {}
        )
        assert run.summary[_LIST_KEY] == [_retry_entry(**disposition)]
        assert len(_turn_events(run)) == 1


# ---------- C8: a turn whose write stands meets every gate and review ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
@pytest.mark.parametrize("gate", ["passes", "rejects"])
def test_a_turn_write_meets_the_retry_gate_and_the_review(
    tmp_path, monkeypatch, gate,
):
    run = _play(
        tmp_path, monkeypatch,
        [
            *_first_call_writes(),
            _reads(), _reply(_patch("value = 2", "value = 3")),
            _reply(text="DONE"),
        ],
        setting=True,
        reject="value = 3\n" if gate == "rejects" else None,
    )

    assert _kinds(run.calls[1]) == ["cascade"] * 3
    assert run.summary[_LIST_KEY] == [_retry_entry(
        turn={
            "writes_accepted": 1, "files_written": 1,
            "went_on": "returned_to_loop",
        },
        call_stop_reason="end_turn",
    )]
    # The retry's bytes went through the retry build gate.
    assert run.gate[:2] == ["value = 2\n", "value = 3\n"]
    if gate == "passes":
        # ... and through the gating review, which accepted them.
        assert b"value = 3" in run.review[1]
        assert run.content == "value = 3\n"
        assert run.rc == 0
    else:
        # A rejected turn write is restored to the pre-retry bytes, and the
        # review never sees it.
        assert b"value = 3" not in run.review[1]
        assert run.content == "value = 2\n"


# ---------- C2, C9: every other call keeps the stop ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_the_build_feedback_retry_gets_no_list_and_keeps_the_stop(
    tmp_path, monkeypatch,
):
    from tests import test_tier_build_progress_retry as progress

    outcomes = [progress._failure(progress.FAILURE_A), progress._success()]

    def _gate(*args, **kwargs):
        from crucible.workflows import _build_verify

        outcome = outcomes.pop(0)
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="made_up_gate_stub",
            succeeded=outcome.classification.startswith("success"),
        )
        return outcome

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", _gate,
    )
    lists = _proxy_lists(monkeypatch)
    _rc, summary, _repo, route, _g, _s, records = _tier(
        tmp_path, monkeypatch,
        [
            *_first_call_writes(),
            # The build-feedback retry reaches the read limit: it ends there.
            _reads(),
        ],
        opt_in="absent", skip_build_verify=False, build_retries=1,
        **{_SETTING: True},
    )

    calls = route.calls()
    assert len(calls) == 2
    assert _kinds(calls[1]) == ["off"]
    assert lists == [None, None]
    assert _LIST_KEY not in summary
    assert _turn_records(records) == []


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_the_edit_now_retry_gets_no_list_and_keeps_the_stop(
    tmp_path, monkeypatch,
):
    lists = _proxy_lists(monkeypatch)
    rc, summary, repo, route, _g, _s, records = _tier(
        tmp_path, monkeypatch,
        # The first call and its edit-now retry both reach the read limit.
        [_reads(), _reads()],
        opt_in="absent", **{_SETTING: True},
    )

    calls = route.calls()
    assert [_kinds(call) for call in calls] == [["off"], ["off"]]
    assert "EMPTY-DIFF RECOVERY" in _user(calls[1][0][0])
    assert lists == [None, None]
    assert _LIST_KEY not in summary
    assert _turn_records(records) == []
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE


def _calls_of_the_capture(tree) -> list[ast.Call]:
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None)
        == "_invoke_implementer_with_terminal_capture"
    ]


def _keyword(call: ast.Call, name: str):
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def test_only_the_first_call_and_the_review_retry_pass_a_list():
    tree = ast.parse(Path(tier_workflow.__file__).read_text(encoding="utf-8"))
    by_phase = {
        ast.unparse(_keyword(call, "phase")): call
        for call in _calls_of_the_capture(tree)
    }
    opted = {
        phase: ast.unparse(_keyword(call, "read_limit_write_turn_records"))
        for phase, call in by_phase.items()
        if _keyword(call, "read_limit_write_turn_records") is not None
    }
    assert set(opted) == {"'initial_implementer'", "'review_retry_implementer'"}
    # The retry's list is its own, never the first call's.
    assert opted["'initial_implementer'"] == "first_call_turns"
    assert opted["'review_retry_implementer'"] != "first_call_turns"
    assert _keyword(
        by_phase["'review_conflict_reconciliation_implementer'"],
        "read_limit_write_turn_records",
    ) is None
    # The build-feedback, scope-escape, edit-now, incomplete-terminal,
    # declared-create and declared-test-mutation retries go through the
    # checkpointed helper, which passes no list.
    helper = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_invoke_retry_with_checkpoint"
    )
    assert "read_limit_write_turn" not in ast.unparse(helper)


# ---------- C7: the build-feedback limit ending is as at the head ----------


@pytest.mark.parametrize("setting", ["absent", True])
def test_a_build_retry_on_its_read_limit_keeps_the_gated_prior_as_before(
    tmp_path, monkeypatch, setting,
):
    from crucible.backends import call_wall_bound as cwb
    from crucible.backends import server_error_bound as seb
    from crucible.common.policies import BreachPolicy, ReviewPolicy

    from tests.test_call_wall_admission import _ledger
    from tests.test_call_wall_bound import MODEL as WALL_MODEL
    from tests.test_call_wall_bound import ROW as WALL_ROW
    from tests.test_server_error_bound import MODEL as SRV_MODEL
    from tests.test_server_error_bound import ROW as SRV_ROW
    from tests.test_workflows_tier_budget_terminal import _setup, _tier_documents
    from tests.test_workflows_tier_limit_terminal import (
        _Calls,
        _assert_kept,
        _gate_red,
        _observe_seed,
        _read_limit,
    )

    rows = {WALL_MODEL: WALL_ROW, SRV_MODEL: SRV_ROW}

    def _lookup(model):
        if model not in rows:
            raise ValueError("no price row")
        return rows[model]

    monkeypatch.setattr(cwb, "pricing_for_model", _lookup)
    monkeypatch.setattr(seb, "pricing_for_model", _lookup)
    repo, spec_dir, _ = _setup(tmp_path, monkeypatch, slice_count=1)
    backend = _Calls(repo, {2: _read_limit()})
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: backend,
    )
    gate = _gate_red(monkeypatch, 1)
    seeds: list[str] = []
    monkeypatch.setattr(
        tier_workflow.breach_workflow, "main", _observe_seed(repo, seeds),
    )
    lists = _proxy_lists(monkeypatch)
    extra = {} if setting == "absent" else {_SETTING: setting}
    rc = tier_workflow.run_tier(
        spec=spec_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=1.0,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        review_policy=ReviewPolicy(rubrics=()),
        build_retries=2,
        extra_parameters={"deepswe_metadata": {}},
        development_budget_ledger=_ledger(True),
        **extra,
    )
    summary, result = _tier_documents(spec_dir)

    # The limit is still read as the read limit and the gated prior kept.
    evidence = _assert_kept(
        rc, summary, result, backend, gate, repo, seeds, spec_dir,
        cause="read_limit",
    )
    assert evidence["terminal"]["stop_reason"] == "tool_budget_exhausted"
    assert lists == [None, None]
    assert _LIST_KEY not in summary


# ---------- C11: the setting's path ----------


@pytest.mark.parametrize("value", [1, "yes", None, 0])
@pytest.mark.parametrize("entrypoint", ["run_tier", "run_architect"])
def test_a_setting_that_is_not_a_bool_is_refused(tmp_path, value, entrypoint):
    from crucible.workflows import architect

    kwargs = {
        "spec": tmp_path / "missing-spec",
        "cwd": str(tmp_path),
        _SETTING: value,
    }
    if entrypoint == "run_tier":
        kwargs["tier_id"] = "t0"
        call = tier_workflow.run_tier
    else:
        call = architect.run_architect
    with pytest.raises(ValueError, match=_SETTING):
        call(**kwargs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("setting", [None, False, True])
def test_architect_forwards_the_setting_only_when_on(
    tmp_path, monkeypatch, setting,
):
    from crucible.workflows import architect
    from crucible.workflows._benchmark_planning import BenchmarkPlanningPolicy

    from tests.test_benchmark_planning_budget import (
        _install_pool,
        _tier_boundary,
    )
    from tests.test_plan_competition import _repo

    _, root, corpus, _ = _repo(tmp_path)
    _install_pool(monkeypatch)
    tier_calls = _tier_boundary(monkeypatch, corpus, root)
    extra = {} if setting is None else {_SETTING: setting}
    architect.run_architect(
        spec=corpus.spec_dir, cwd=str(root), budget_usd=10,
        planning_policy=BenchmarkPlanningPolicy(
            execution_fingerprint="sha256:" + "d" * 64,
        ),
        enable_source_tools=True,
        **extra,
    )

    assert len(tier_calls) == 1
    if setting is True:
        assert tier_calls[0][_SETTING] is True
    else:
        # Called exactly as before: the keyword is not passed.
        assert _SETTING not in tier_calls[0]
    # The first call's setting is not moved by this one.
    assert _FIRST_CALL_SETTING not in tier_calls[0]


def test_the_benchmark_workflow_turns_it_on_and_records_both_rules(tmp_path):
    from crucible.workflows import deepswe as wf

    from tests.test_deepswe_planner_output_allowance import _route
    from tests.test_workflows_deepswe import (
        _build_corpus,
        _emit_summary_payload,
    )

    manifest = _build_corpus(tmp_path)
    args = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
        "--backend-config", str(_route(tmp_path, planner_extra=None)),
    ])
    inst = wf._load_and_filter(args)[0]
    kwargs = wf._build_run_architect_kwargs(
        args=args, inst=inst, instance_spec_dir=tmp_path / "instance",
        container_id="author", instance_log_dir=tmp_path / "logs",
        host_workspace=tmp_path / "workspace", budget_usd=12.0,
    )
    assert kwargs[_SETTING] is True
    assert kwargs[_FIRST_CALL_SETTING] is True

    assert wf.CASCADE_REVIEW_RETRY_READ_LIMIT_WRITE_TURN == {
        "rule": "one_write_only_turn_at_read_limit_review_retry_no_write.v1",
        "bridge": "openai_compat",
    }
    assert wf.CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN == {
        "rule": "one_write_only_turn_at_read_limit_first_call_no_write.v1",
        "bridge": "openai_compat",
    }
    assert wf.SINGLE_CALL_READ_LIMIT_WRITE_TURN == {
        "rule": "one_write_only_turn_at_read_limit.v2",
        "bridge": "openai_compat",
    }
    (tmp_path / "cascade").mkdir()
    cascade = _emit_summary_payload(
        tmp_path / "cascade",
        [{"task_id": "t0", "ext_id": "e0", "status": "resolved"}],
        tasks_selected=1, tasks_not_started=0,
    )
    assert cascade["cascade_policy"] == {
        "read_limit_write_turn": wf.CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN,
        "retry_read_limit_write_turn": (
            wf.CASCADE_REVIEW_RETRY_READ_LIMIT_WRITE_TURN
        ),
    }


# ---------- C12: no new figure ----------


def test_the_review_retry_moves_no_figure():
    from crucible.workflows import architect

    tree = ast.parse(Path(tier_workflow.__file__).read_text(encoding="utf-8"))
    (retry,) = [
        call for call in _calls_of_the_capture(tree)
        if ast.unparse(_keyword(call, "phase")) == "'review_retry_implementer'"
    ]
    assert ast.unparse(_keyword(retry, "max_turns")) == "args.max_turns"
    assert ast.unparse(_keyword(retry, "budget_usd")) == "costs.remaining()"
    # The per-call wall and no continuation, as at the head.
    assert _keyword(retry, "role_wall_seconds") is None
    assert _keyword(retry, "output_limit_continuation") is None
    # The tier enters the bridge opt-in in one place, in its first-call
    # form, and passes it no figure.
    entered = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "read_limit_write_turn"
    ]
    assert [ast.unparse(node) for node in entered] == [
        "read_limit_write_turn(before_any_write=True)",
    ]
    assert "before_any_write=True" in inspect.getsource(
        tier_workflow._MutationTerminalObservingBackend.invoke
    )
    for entrypoint in (tier_workflow.run_tier, architect.run_architect):
        parameters = inspect.signature(entrypoint).parameters
        assert parameters["implementer_read_call_limit"].default == 96
        assert parameters[_SETTING].default is False
        assert parameters[_FIRST_CALL_SETTING].default is False
