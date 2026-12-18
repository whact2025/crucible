# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""An opt-in setting carries a planner draft past a reply cut at its limit.

With the setting on, each independent planner draft call runs inside the
tool-loop adapter's existing output-limit continuation: a tool-less
reply cut at the output limit costs one turn and the draft goes on with its
tools, up to the adapter's bound of consecutive cut replies; the reply that
reaches the bound ends the call with today's forced closing reply and keep
rules. The planner role's cumulative output allowance is derived from what
the continuation admits. With the setting off (the default) every request,
record, keyword and identity is as before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import Invocation

from crucible.backends import openai_compat
from crucible.workflows import _plan_competition as competition
from crucible.workflows import deepswe as wf
from crucible.workflows._development_budget import DevelopmentBudgetLedger

from tests.test_backends_openai_compat import (
    _policy,
    _StubToolSet,
    _stub_response,
    _tool_round,
)
from tests.test_development_budget import _Backend, _invocation, _result
from tests.test_plan_competition import _dag, _repo
from tests.test_plan_competition import _run as _run_competition
from tests.test_workflows_deepswe import _build_corpus

from assay.primitives.plan import _serialize_tier_dag

_LIMIT = 16_384
_DEFAULT_ALLOWANCE = 163_840
_DERIVED_ALLOWANCE = 10 * _LIMIT * (1 + openai_compat.OUTPUT_LIMIT_CUT_BOUND)
_TODAYS_PLANNER_WALL = 3_600.0
_DERIVED_PLANNER_WALL = _TODAYS_PLANNER_WALL * (
    1 + openai_compat.OUTPUT_LIMIT_CUT_BOUND
)

# The draft call's request bodies and record for one scripted cut-then-forced
# draft, as the planner path sent and recorded them before the setting existed.
_TODAYS_CUT_DRAFT_DIGEST = (
    "3b5c94bb0688f7612d852345e57586adf16fefd1e2f6373f27735e6c94868382"
)


@pytest.fixture
def _zero_priced_test_model(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n", encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def _plan_text() -> str:
    return _serialize_tier_dag(_dag("plan_1")).decode()


def _cut(text: str = "", *, tokens: int = _LIMIT):
    return _stub_response(text, out_tokens=tokens, finish_reason="length")


def _draft(tmp_path, replies, *, setting=None, max_turns=8):
    """Play ``replies`` through one real adapter planner draft call.

    ``setting`` None builds the draft exactly as the competition did before
    the setting existed; True or False passes it.
    """

    _, root, _, spec = _repo(tmp_path)
    script = iter(replies)
    sent: list[str] = []
    bodies: list[dict] = []

    def create(**kwargs):
        body = {key: value for key, value in kwargs.items() if key != "timeout"}
        sent.append(json.dumps(body, sort_keys=True, default=repr))
        bodies.append(json.loads(sent[-1]))
        return next(script)

    adapter = openai_compat.OpenAIBackend(model="x", capability="read_only")
    toolset = _StubToolSet()
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record: dict = {}
    counts: list[int] = []
    finalization = competition._draft_finalization(spec, root, record)
    if setting is None:
        draft = competition._DraftBackend(adapter, spec, toolset, finalization)
    else:
        draft = competition._DraftBackend(
            adapter, spec, toolset, finalization,
            continued_cuts=counts if setting else None,
        )
    result = draft.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=max_turns,
            budget_usd=None,
            policy=_policy(2, timeout_seconds=600.0),
        )
    )
    assert next(script, None) is None
    assert openai_compat._OUTPUT_LIMIT_CONTINUATION.get() is False
    # The fixture's commit and folder differ per run; nothing else does.
    sent[:] = [
        body.replace(spec.project_context.base_commit, "<base>").replace(
            str(tmp_path), "<tmp>"
        )
        for body in sent
    ]
    return result, record, sent, bodies, counts


def _is_continuation(body: dict) -> bool:
    last = body["messages"][-1]
    return (
        last["role"] == "user"
        and last["content"] == openai_compat._OUTPUT_LIMIT_CONTINUATION_NUDGE
        and "tools" in body
        and "response_format" not in body
    )


def _is_forced(body: dict) -> bool:
    return (
        "tools" not in body
        and "response_format" in body
        and body["messages"][-1]["content"]
        == openai_compat._FORCED_AFTER_LOOP_NUDGE
    )


# ---------- the draft call through the real adapter ----------


@pytest.mark.usefixtures("_zero_priced_test_model")
@pytest.mark.parametrize("cut_text", ["", "partial reasoning in the open"])
def test_an_opted_in_cut_draft_is_carried_to_a_decoded_draft(tmp_path, cut_text):
    text = _plan_text()
    result, record, _sent, bodies, counts = _draft(
        tmp_path,
        [_tool_round(), _cut(cut_text), _tool_round(), _stub_response(text)],
        setting=True,
    )

    assert len(bodies) == 4
    assert _is_continuation(bodies[2])
    # The cut turn is replayed as it came back, then the nudge.
    assert bodies[2]["messages"][-2] == {"role": "assistant", "content": cut_text}
    assert not any(_is_forced(body) for body in bodies)
    assert result.error is None
    assert result.stop_reason == "end_turn"
    assert result.final_message == text
    assert record["natural_end_kept"] is True
    assert record["forced_calls"] == []
    assert counts == [1]


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_a_carried_draft_reaches_the_same_decode_as_an_uncut_one(tmp_path):
    text = _plan_text()
    uncut, uncut_record, _s, _b, _c = _draft(
        tmp_path / "uncut", [_tool_round(), _stub_response(text)], setting=True,
    )
    carried, carried_record, _s2, _b2, counts = _draft(
        tmp_path / "carried",
        [_tool_round(), _cut(), _cut(), _stub_response(text)],
        setting=True,
    )

    assert carried.final_message == uncut.final_message == text
    assert carried.stop_reason == uncut.stop_reason == "end_turn"
    assert carried_record == uncut_record
    assert counts == [2]


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_a_carried_draft_its_check_refuses_is_forced_as_today(tmp_path):
    # The continued natural end is not a plan: the draft's own strict check
    # refuses it and the forced closing reply runs exactly as after any end.
    text = _plan_text()
    result, record, _sent, bodies, counts = _draft(
        tmp_path,
        [_tool_round(), _cut(), _stub_response("not a plan"), _stub_response(text)],
        setting=True,
    )

    assert len(bodies) == 4
    assert _is_continuation(bodies[2])
    assert _is_forced(bodies[3])
    assert bodies[3]["messages"][-2] == {
        "role": "assistant", "content": "not a plan",
    }
    assert result.final_message == text
    assert record["natural_end_kept"] is False
    (call,) = record["forced_calls"]
    assert "after_output_cut" not in call
    assert counts == [1]


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_the_third_consecutive_cut_still_ends_the_call(tmp_path):
    text = _plan_text()
    result, record, _sent, bodies, counts = _draft(
        tmp_path,
        [_tool_round(), _cut(), _cut(), _cut(), _stub_response(text)],
        setting=True,
    )

    assert len(bodies) == 5
    assert [_is_continuation(body) for body in bodies] == [
        False, False, True, True, False,
    ]
    # The bound reached, today's one forced closing reply follows.
    assert _is_forced(bodies[4])
    assert bodies[4]["max_tokens"] == bodies[3]["max_tokens"]
    assert result.error is None
    assert result.final_message == text
    (call,) = record["forced_calls"]
    assert call["after_output_cut"] is True
    assert call["kept_after_cut"] is True
    assert counts == [2]


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_a_forced_reply_cut_at_its_limit_is_still_not_offered_to_the_keep(tmp_path):
    text = _plan_text()
    result, record, _sent, bodies, counts = _draft(
        tmp_path,
        [_tool_round(), _cut(), _cut(), _cut(), _cut(text)],
        setting=True,
    )

    assert len(bodies) == 5
    assert _is_forced(bodies[4])
    assert result.error is not None
    assert result.stop_reason == "max_turns"
    (call,) = record["forced_calls"]
    assert call["after_output_cut"] is True
    assert call["forced_finish_reason"] == "length"
    assert call["keep_offered"] is False
    assert call["kept_after_cut"] is False
    assert counts == [2]


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_without_the_setting_a_cut_draft_is_forced_as_today(tmp_path):
    text = _plan_text()
    script = [_tool_round(), _cut(), _stub_response(text)]
    results = {}
    for setting in (None, False):
        result, record, sent, bodies, counts = _draft(
            tmp_path / str(setting), list(script), setting=setting,
        )
        assert len(bodies) == 3
        assert _is_forced(bodies[2])
        assert counts == []
        results[setting] = (result.final_message, result.stop_reason, record, sent)

    assert results[None] == results[False]


@pytest.mark.usefixtures("_zero_priced_test_model")
def test_without_the_setting_the_planner_path_is_byte_identical(tmp_path):
    result, record, sent, _bodies, _counts = _draft(
        tmp_path, [_tool_round(), _cut(), _cut()], setting=None,
    )

    assert result.stop_reason == "max_turns"
    payload = json.dumps(
        {
            "requests": sent,
            "record": record,
            "final_message": result.final_message,
            "stop_reason": result.stop_reason,
        },
        sort_keys=True,
        default=repr,
    )
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == (
        _TODAYS_CUT_DRAFT_DIGEST
    )


# ---------- the competition: only the drafts opt in ----------


def _observe_continuation(monkeypatch):
    from tests import test_plan_competition as fixtures

    seen: dict[str, bool] = {}
    invoke = fixtures.Backend.invoke

    def observed(self, invocation):
        seen[self.label] = openai_compat._OUTPUT_LIMIT_CONTINUATION.get()
        return invoke(self, invocation)

    monkeypatch.setattr(fixtures.Backend, "invoke", observed)
    return seen


@pytest.mark.parametrize("setting", [None, False, True])
def test_only_planner_drafts_run_inside_the_continuation(
    tmp_path, monkeypatch, setting,
):
    seen = _observe_continuation(monkeypatch)
    options = (
        None if setting is None else {"planner_output_limit_continuation": setting}
    )

    _pool, _ledger, _corpus, _spec, outcome, report = _run_competition(
        tmp_path, synthesis=True, options=options,
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    drafts = {"plan_1", "plan_2", "plan_3"}
    assert drafts < set(seen)
    if setting:
        assert {label for label, on in seen.items() if on} == drafts
        assert report["planner_output_limit_continuation"] == {
            "enabled": True,
            "continued_cuts": {"plan_1": 0, "plan_2": 0, "plan_3": 0},
        }
    else:
        assert not any(seen.values())
        assert "planner_output_limit_continuation" not in report


# ---------- the planner allowance (derived from what is admitted) ----------


def _planner(policy):
    return {item.role: item for item in policy.roles}["architect_planner"]


def test_the_allowance_with_the_setting_on_is_the_derived_figure():
    today = wf._deepswe_development_budget_policy(12.0, planner_count=3)
    on = wf._deepswe_development_budget_policy(
        12.0, planner_count=3, planner_output_limit_continuation=True,
    )
    off = wf._deepswe_development_budget_policy(
        12.0, planner_count=3, planner_output_limit_continuation=False,
    )

    assert _DERIVED_ALLOWANCE == 655_360
    assert _planner(on).max_output_tokens == _DERIVED_ALLOWANCE
    assert _planner(off).max_output_tokens == _DEFAULT_ALLOWANCE
    assert off == today and off.digest == today.digest
    assert on.digest != today.digest
    # Only the output and wall allowances move: calls, dollars, the other
    # roles and caps stay.
    before, after = _planner(today), _planner(on)
    assert after.max_wall_seconds == _DERIVED_PLANNER_WALL
    assert replace(
        after,
        max_output_tokens=before.max_output_tokens,
        max_wall_seconds=before.max_wall_seconds,
    ) == before
    others = {item.role: item for item in today.roles if item.role != "architect_planner"}
    assert others == {
        item.role: item for item in on.roles if item.role != "architect_planner"
    }
    assert on.planning_review_cap_usd == today.planning_review_cap_usd
    assert on.contingency_usd == today.contingency_usd


def test_the_derived_allowance_follows_a_raised_planner_route_limit():
    on = wf._deepswe_development_budget_policy(
        12.0, planner_count=3, planner_response_max_tokens=32_768,
        planner_output_limit_continuation=True,
    )
    assert _planner(on).max_output_tokens == 10 * 32_768 * 4


def test_the_derived_allowance_still_refuses_at_its_cap():
    ledger = DevelopmentBudgetLedger(
        wf._deepswe_development_budget_policy(
            12.0, planner_count=3, planner_output_limit_continuation=True,
        )
    )
    raw = _Backend([_result(cost=0.01, output_tokens=131_072) for _ in range(5)])
    wrapped = ledger.wrap("architect_planner", raw)
    for _ in range(5):
        assert wrapped.invoke(_invocation(budget_usd=12.0)).error is None

    denied = wrapped.invoke(_invocation(budget_usd=12.0))

    assert len(raw.invocations) == 5
    assert denied.error is not None
    assert denied.error.message == (
        "role allocation exhausted before transport: output_tokens"
    )
    summary = ledger.to_summary()["roles"]["architect_planner"]
    assert summary["limits"]["output_tokens"] == _DERIVED_ALLOWANCE
    assert summary["exhausted_by"] == "output_tokens"


_ADMITTED_PLANNER_COUNTS = range(1, competition.MAX_PLANNER_COUNT + 1)


@pytest.mark.parametrize("count", _ADMITTED_PLANNER_COUNTS)
def test_without_the_setting_the_planner_wall_is_todays(count):
    today = wf._deepswe_development_budget_policy(12.0, planner_count=count)
    off = wf._deepswe_development_budget_policy(
        12.0, planner_count=count, planner_output_limit_continuation=False,
    )

    assert _planner(off).max_wall_seconds == _TODAYS_PLANNER_WALL
    assert off == today and off.digest == today.digest


@pytest.mark.parametrize("count", range(2, competition.MAX_PLANNER_COUNT + 1))
def test_with_the_setting_the_planner_wall_is_derived_from_the_cut_bound(count):
    on = wf._deepswe_development_budget_policy(
        12.0, planner_count=count, planner_output_limit_continuation=True,
    )

    assert _planner(on).max_wall_seconds == _TODAYS_PLANNER_WALL * (
        1 + openai_compat.OUTPUT_LIMIT_CUT_BOUND
    )


@pytest.mark.parametrize("count", _ADMITTED_PLANNER_COUNTS)
@pytest.mark.parametrize("setting", [False, True])
def test_the_planner_wall_is_never_below_todays(count, setting):
    policy = wf._deepswe_development_budget_policy(
        12.0, planner_count=count, planner_output_limit_continuation=setting,
    )

    assert _planner(policy).max_wall_seconds >= _TODAYS_PLANNER_WALL


@pytest.mark.parametrize("count", range(2, competition.MAX_PLANNER_COUNT + 1))
@pytest.mark.parametrize("route_limit", [None, 32_768])
def test_every_other_role_keeps_its_wall_with_the_setting_on(count, route_limit):
    off, on = (
        wf._deepswe_development_budget_policy(
            12.0,
            planner_count=count,
            planner_response_max_tokens=route_limit,
            planner_output_limit_continuation=setting,
        )
        for setting in (False, True)
    )
    walls_off = {item.role: item.max_wall_seconds for item in off.roles}
    walls_on = {item.role: item.max_wall_seconds for item in on.roles}

    assert set(walls_off) == set(walls_on)
    walls_off.pop("architect_planner")
    walls_on.pop("architect_planner")
    assert walls_on == walls_off


@pytest.mark.parametrize(
    "setting,next_call_admitted", [(True, True), (False, False)],
)
def test_the_derived_allowance_admits_each_draft_ending_at_the_cut_bound(
    setting, next_call_admitted,
):
    # Three drafts each end at the worst case the setting admits: three cut
    # replies, the forced closing reply and its one re-ask, plus ordinary
    # tool-loop output; then the later planner calls of one reply each.
    draft_tokens = 5 * _LIMIT + 20_000
    ledger = DevelopmentBudgetLedger(
        wf._deepswe_development_budget_policy(
            12.0, planner_count=3, planner_output_limit_continuation=setting,
        )
    )
    raw = _Backend(
        [_result(cost=0.01, output_tokens=draft_tokens) for _ in range(3)]
        + [_result(cost=0.01, output_tokens=_LIMIT) for _ in range(7)]
    )
    wrapped = ledger.wrap("architect_planner", raw)

    results = [wrapped.invoke(_invocation(budget_usd=12.0)) for _ in range(10)]

    if next_call_admitted:
        assert all(result.error is None for result in results)
        assert len(raw.invocations) == 10
    else:
        # Today's allowance: the same drafts lock a later call out.
        assert results[2].error is not None
        assert results[2].error.message == (
            "role allocation exhausted before transport: output_tokens"
        )
        assert len(raw.invocations) == 2


# ---------- how a run turns it on and records it ----------


def _argv(tmp_path: Path, manifest: Path) -> list[str]:
    return [
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
    ]


def test_the_setting_defaults_off_and_refuses_other_values(tmp_path):
    base = ["--spec", str(tmp_path / "s"), "--dataset", str(tmp_path / "d"),
            "--list"]
    assert wf._parse_args(base).planner_output_limit_continuation == "off"
    assert wf._parse_args(
        [*base, "--planner-output-limit-continuation", "on"]
    ).planner_output_limit_continuation == "on"
    with pytest.raises(SystemExit) as exc:
        wf._parse_args([*base, "--planner-output-limit-continuation", "yes"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "extra,message",
    [
        (
            ["--planner-count", "1"],
            "--planner-output-limit-continuation on requires --planner-count "
            "2 or more",
        ),
        (
            ["--single-call", "--lifecycle-out", "rows.jsonl"],
            "--single-call does not accept --planner-output-limit-continuation",
        ),
    ],
)
def test_the_setting_is_refused_where_no_draft_would_carry_it(
    tmp_path, capsys, extra, message,
):
    argv = [
        "--spec", str(tmp_path / "s"), "--dataset", str(tmp_path / "d"),
        "--implement", "--budget-usd-per-instance", "12",
        "--planner-output-limit-continuation", "on", *extra,
    ]
    with pytest.raises(SystemExit) as exc:
        wf._parse_args(argv)
    assert exc.value.code == 2
    last_line = capsys.readouterr().err.strip().splitlines()[-1]
    assert last_line.endswith(f"error: {message}")


def _without(namespace, name: str):
    values = dict(vars(namespace))
    values.pop(name)
    return argparse.Namespace(**values)


def test_the_setting_on_is_recorded_in_the_task_identity_and_off_is_not(tmp_path):
    manifest = _build_corpus(tmp_path)
    off = wf._parse_args(_argv(tmp_path, manifest))
    inst = wf._load_and_filter(off)[0]
    before = _without(off, "planner_output_limit_continuation")
    on = wf._parse_args(
        [*_argv(tmp_path, manifest), "--planner-output-limit-continuation", "on"]
    )

    def fingerprint(args):
        return wf._deepswe_checkpoint_fingerprint(
            inst, args=args, child_budget_usd=12.0,
        )

    assert fingerprint(off) == fingerprint(before)
    assert fingerprint(on) != fingerprint(off)


def test_the_setting_reaches_architect_only_when_on(tmp_path):
    manifest = _build_corpus(tmp_path)
    kwargs = {}
    for setting in ("off", "on"):
        args = wf._parse_args(
            [*_argv(tmp_path, manifest),
             "--planner-output-limit-continuation", setting]
        )
        inst = wf._load_and_filter(args)[0]
        kwargs[setting] = wf._build_run_architect_kwargs(
            args=args, inst=inst, instance_spec_dir=tmp_path / "instance",
            container_id="author", instance_log_dir=tmp_path / "logs",
            host_workspace=tmp_path / "workspace", budget_usd=12.0,
        )

    assert "planner_output_limit_continuation" not in kwargs["off"]
    assert kwargs["on"]["planner_output_limit_continuation"] is True
    assert (
        _planner(kwargs["off"]["development_budget_policy"]).max_output_tokens
        == _DEFAULT_ALLOWANCE
    )
    assert (
        _planner(kwargs["on"]["development_budget_policy"]).max_output_tokens
        == _DERIVED_ALLOWANCE
    )
    assert {
        key: value
        for key, value in kwargs["on"].items()
        if key not in {"planner_output_limit_continuation", "development_budget_policy"}
    }.keys() == {
        key: value
        for key, value in kwargs["off"].items()
        if key != "development_budget_policy"
    }.keys()


def test_architect_passes_the_setting_to_the_competition_only_when_on(
    tmp_path, monkeypatch,
):
    from crucible.workflows import architect as arch
    from tests.test_workflows_architect_costs import _ctx

    class _Backend:
        name = "codex"
        model = "gpt-test"
        features = SimpleNamespace(usd_limit="post_hoc")

    class _Pool:
        def get(self, role, **kwargs):
            return _Backend()

    seen: list[dict] = []

    def _competition(spec, **kwargs):
        seen.append(kwargs)
        raise RuntimeError("competition reached")

    monkeypatch.setattr(arch, "backend_pool", lambda *a, **k: _ctx(_Pool()))
    monkeypatch.setattr(arch, "run_plan_competition", _competition)

    for index, setting in enumerate((None, True)):
        _workspace, root, corpus, _spec = _repo(tmp_path / str(index))
        extra = {} if setting is None else {"planner_output_limit_continuation": True}
        with pytest.raises(RuntimeError, match="competition reached"):
            arch.run_architect(
                planner_count=3,
                spec=Path(corpus.spec_dir),
                cwd=str(root),
                budget_usd=1.0,
                **extra,
            )

    assert "planner_output_limit_continuation" not in seen[0]
    assert seen[1]["planner_output_limit_continuation"] is True
    assert {k for k in seen[1] if k != "planner_output_limit_continuation"} == set(seen[0])


def test_architect_refuses_the_setting_for_a_single_planner(tmp_path):
    from crucible.workflows import architect as arch

    with pytest.raises(ValueError, match="planner_output_limit_continuation"):
        arch.run_architect(
            planner_count=1,
            spec=tmp_path / "missing",
            cwd=str(tmp_path),
            planner_output_limit_continuation=True,
        )
