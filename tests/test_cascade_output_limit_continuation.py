# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The cascade's writing calls go on after a reply cut at the output limit.

The tier implementer's first call, its incomplete-terminal recovery call and
its build-feedback retries, and the breach Test Author (with its bounded
completion and repair turn) and Defender, run inside the OpenAI-compatible
adapter's output-limit continuation. It is entered in the mutation-observing
proxy on the calling thread. Every other call, and everything after a call,
is unchanged: a call that reaches a bound ends with the terminal it had
before, and its writes are restored and recovered from as before.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    Message,
    Usage,
)
from crucible.backends import openai_compat
from crucible.workflows import breach as breach_workflow
from crucible.workflows import tier as tier_workflow
from crucible.workflows._build_verify import BuildVerifyOutcome

from tests.test_backends_openai_compat import (
    _CutToolSet,
    _cut_reply,
    _lookup_reply,
    _patch_reply,
    _scripted_cut_backend,
    _stub_response,
)
from tests.test_workflows_breach import (
    ScriptedBackend,
    _authority_cli,
    _authority_response,
    _breaker_with_attacks,
    _contract_aware_build_verify_stub,
    _entailment_response,
    _implementation_response,
    _judge_proceed,
    _patch_backend,
    _patch_named_attack_runs,
    _runner_result,
    _setup_authority_corpus,
    _setup_corpus,
    _suppress_test_author_writes,
)
from tests.test_workflows_tier_empty_diff_retry import (
    _COMPLETE_EXECUTION,
    _run as _run_tier,
)

_WRITING_ROLES = ("breach_test_author", "breach_defender")
_OTHER_ROLES = (
    "breach_breaker",
    "breach_attack_authority",
    "breach_attack_entailment",
    "breach_judge",
    "breach_defender_block_reason",
    None,
)


@pytest.fixture(autouse=True)
def _zero_priced_test_model(monkeypatch, tmp_path_factory):
    """The scripted adapter's made-up model id is explicitly zero-priced."""

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n", encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


class _UnusedStack:
    """The proxies only touch the stack when a mutation terminal arrives."""

    def retain_terminal_precedence(self, _error) -> None:
        raise AssertionError("no mutation terminal is expected here")


def _invocation(max_turns: int) -> Invocation:
    return Invocation(
        system="s", user="u", tools=None, max_turns=max_turns, budget_usd=None,
    )


def _cut_forced_turn_then_write():
    """A cut, a cut on the forced write turn, then the write."""

    return [
        _lookup_reply("r1"),
        _cut_reply(),
        _cut_reply(),
        _patch_reply("w1"),
        _stub_response("DONE"),
    ]


def _breach_proxy(backend, role):
    return breach_workflow._MutationTerminalObservingBackend(
        backend, _UnusedStack(), role=role,
    )


def _tier_proxy(backend, opt_in: bool | None):
    if opt_in is None:
        return tier_workflow._MutationTerminalObservingBackend(
            backend, _UnusedStack(),
        )
    return tier_workflow._MutationTerminalObservingBackend(
        backend, _UnusedStack(), output_limit_continuation=opt_in,
    )


def _assert_forced_turns(calls) -> None:
    # Today's two one-use forced-write recoveries are taken unchanged.
    assert calls[2]["tool_choice"] == "required"
    assert "Bounded implementation completion" in (
        calls[2]["messages"][-1]["content"]
    )
    assert calls[3]["tool_choice"] == "required"
    assert "Bounded source-edit recovery" in (
        calls[3]["messages"][-1]["content"]
    )


# ---------- the proxies and the real adapter ----------


@pytest.mark.parametrize("role", _WRITING_ROLES)
def test_breach_writing_role_goes_on_after_a_cut_forced_turn(role):
    backend, toolset, calls = _scripted_cut_backend(
        _cut_forced_turn_then_write()
    )

    result = _breach_proxy(backend, role).invoke(_invocation(400))

    _assert_forced_turns(calls)
    assert len(calls) == 5
    assert "tool_choice" not in calls[4]
    assert toolset.dispatched == [
        ("lookup", {}), ("apply_patch", {"patch": "p"}),
    ]
    assert result.stop_reason == "end_turn"
    assert result.error is None
    assert result.final_message == "DONE"
    assert openai_compat._OUTPUT_LIMIT_CONTINUATION.get() is False


@pytest.mark.parametrize("role", _OTHER_ROLES)
def test_breach_role_that_does_not_write_ends_after_the_forced_write(role):
    backend, _toolset, calls = _scripted_cut_backend(
        _cut_forced_turn_then_write()
    )

    result = _breach_proxy(backend, role).invoke(_invocation(400))

    _assert_forced_turns(calls)
    assert len(calls) == 4
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_used == 400


@pytest.mark.parametrize("opt_in", [True, False, None])
def test_tier_proxy_goes_on_only_when_its_call_opts_in(opt_in):
    backend, _toolset, calls = _scripted_cut_backend(
        _cut_forced_turn_then_write()
    )

    result = _tier_proxy(backend, opt_in).invoke(_invocation(400))

    _assert_forced_turns(calls)
    if opt_in:
        assert len(calls) == 5
        assert result.stop_reason == "end_turn"
        assert result.error is None
    else:
        assert len(calls) == 4
        assert result.stop_reason == "max_turns"
        assert isinstance(result.error, MaxTurnsExceeded)


@pytest.mark.parametrize("proxy", ["breach", "tier"])
@pytest.mark.parametrize(
    ("replies", "max_turns", "requests"),
    [
        pytest.param(
            [_lookup_reply("r1"), _cut_reply(), _cut_reply(), _cut_reply()],
            400,
            4,
            id="forced-turn-cut-after-both-recoveries",
        ),
        pytest.param(
            [_patch_reply("w1"), _cut_reply(), _cut_reply(), _cut_reply()],
            400,
            4,
            id="three-consecutive-cuts-after-a-write",
        ),
        pytest.param(
            [
                _patch_reply("w1"), _cut_reply(), _lookup_reply("r1"),
                _cut_reply(), _lookup_reply("r2"), _cut_reply(),
            ],
            6,
            6,
            id="cut-and-tool-call-pairs-reach-the-turn-limit",
        ),
    ],
)
def test_every_bound_ends_the_opted_in_call_on_the_max_turns_signal(
    proxy, replies, max_turns, requests,
):
    backend, _toolset, calls = _scripted_cut_backend(replies)
    observed = (
        _breach_proxy(backend, "breach_test_author")
        if proxy == "breach"
        else _tier_proxy(backend, True)
    )

    result = observed.invoke(_invocation(max_turns))

    assert len(calls) == requests
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_limit == max_turns


def _result_without_timing(result) -> dict:
    payload = dataclasses.asdict(result)
    trace = payload.get("execution_trace") or {}
    for event in trace.get("events") or ():
        for key in ("monotonic_ns", "elapsed_ms", "timestamp", "at"):
            event.pop(key, None)
    return payload


@pytest.mark.parametrize("proxy", ["breach", "tier"])
def test_a_call_with_no_cut_is_byte_identical_with_and_without_the_opt_in(
    tmp_path, proxy,
):
    def _run(opted_in: bool, log_dir: Path):
        log_dir.mkdir()
        backend, toolset, calls = _scripted_cut_backend(
            [_lookup_reply("r1"), _patch_reply("w1"), _stub_response("DONE")],
            log_dir=log_dir,
        )
        if proxy == "breach":
            observed = _breach_proxy(
                backend,
                "breach_test_author" if opted_in else "breach_judge",
            )
        else:
            observed = _tier_proxy(backend, opted_in)
        result = observed.invoke(_invocation(8))
        # The per-request timeout follows the wall clock, not the opt-in.
        requests = [
            {key: value for key, value in call.items() if key != "timeout"}
            for call in calls
        ]
        (record_path,) = log_dir.glob("sdk_*_openai_compat.json")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return result, toolset.dispatched, requests, record

    opted = _run(True, tmp_path / "opted")
    plain = _run(False, tmp_path / "plain")

    assert opted[0].stop_reason == plain[0].stop_reason == "end_turn"
    assert opted[0].error is None and plain[0].error is None
    assert opted[0].transcript == plain[0].transcript
    assert opted[0].execution_trace == plain[0].execution_trace
    assert _result_without_timing(opted[0]) == _result_without_timing(plain[0])
    assert opted[1] == plain[1]
    assert opted[2] == plain[2]
    assert opted[3]["result"] == plain[3]["result"]


# ---------- the attack phase: role gate and the adapter's thread ----------


def _record_opt_in(backend: ScriptedBackend) -> list[bool]:
    """Record, per call, whether it runs inside the output-limit opt-in."""

    seen: list[bool] = []
    inner = backend.invoke

    def invoke(invocation: Invocation) -> InvocationResult:
        seen.append(openai_compat._OUTPUT_LIMIT_CONTINUATION.get())
        return inner(invocation)

    backend.invoke = invoke
    return seen


def _breach_main(corpus, diff, *extra: str) -> int:
    return breach_workflow.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *extra,
    ])


def _breach_summary(corpus) -> tuple[dict, list[dict]]:
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return summary, events


def test_only_the_attack_phase_writing_roles_reach_the_adapter_opted_in(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    probe = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # Test Author, no write
        _implementation_response(),  # its bounded completion
        _implementation_response(),  # Defender
        _judge_proceed(),
    ])
    _suppress_test_author_writes(probe, attempts=1, stop_reason="end_turn")
    seen = _record_opt_in(probe)
    _patch_backend(monkeypatch, probe)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff) == 0

    assert len(probe.calls) == 5
    assert "bounded missing-file completion" in probe.calls[2].user
    assert "# BREACH DEFENDER" in probe.calls[3].user
    # Breaker, Test Author, completion, Defender, Judge.
    assert seen == [False, True, True, True, False]
    assert openai_compat._OUTPUT_LIMIT_CONTINUATION.get() is False


def test_authority_and_entailment_calls_stay_out_of_the_opt_in(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_authority_corpus(tmp_path)
    authority_args, _ = _authority_cli(tmp_path)
    probe = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _authority_response({"race_a": "inconclusive"}),
        _entailment_response({"race_a": "entailed"}),
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ])
    seen = _record_opt_in(probe)
    _patch_backend(monkeypatch, probe)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff, *authority_args) == 0

    assert len(probe.calls) == 6
    # Breaker, authority, entailment, Test Author, Defender, Judge.
    assert seen == [False, False, False, True, True, False]


def test_the_test_author_repair_turn_is_opted_in_and_its_gate_unchanged(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    source_before = (tmp_path / "file").read_bytes()
    probe = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
        _implementation_response(),
    ])
    seen = _record_opt_in(probe)
    _patch_backend(monkeypatch, probe)
    runner_error = BuildVerifyOutcome(
        "verify_failed", build=None,
        verify=_runner_result(returncode=2, diagnostic="collection failed"),
    )
    outcomes = iter((runner_error, runner_error))
    monkeypatch.setattr(
        breach_workflow._build_verify, "build_and_verify",
        _contract_aware_build_verify_stub(lambda *a, **k: next(outcomes)),
    )
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff) == 3

    assert len(probe.calls) == 3
    assert "# BREACH TEST AUTHOR — bounded repair" in probe.calls[2].user
    assert seen == [False, True, True]
    assert (tmp_path / "file").read_bytes() == source_before
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    summary, _events = _breach_summary(corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"


# ---------- the attack phase with the real adapter in the Test Author ----------


class _WritingToolSet(_CutToolSet):
    """The source-edit tool writes ``text`` at ``relative`` in the cwd."""

    def __init__(self, relative: str, text: str) -> None:
        super().__init__()
        self._relative = relative
        self._text = text

    def dispatch(self, name, args):
        if name == "apply_patch":
            path = Path.cwd() / self._relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._text, encoding="utf-8")
        return super().dispatch(name, args)


class _TestFileToolSet(_WritingToolSet):
    """The source-edit tool writes the round's attack test file."""

    def __init__(self) -> None:
        super().__init__(
            "tests/test_breach.py", "def test_race_a():\n    assert True\n",
        )


def _adapter_loop_result(
    backend, invocation: Invocation, script, toolset,
) -> tuple[InvocationResult, int]:
    """Run one call through the real tool loop on the calling thread.

    The adapter runs inside whatever opt-in the observing proxy set. Its
    ending (stop reason and error) is what the attack phase sees.
    """

    adapter, _toolset, requests = _scripted_cut_backend(script)
    adapter.attach_toolset(toolset)
    loop = adapter.invoke(Invocation(
        system=invocation.system,
        user=invocation.user,
        tools=None,
        max_turns=invocation.max_turns,
        budget_usd=None,
    ))
    return InvocationResult(
        final_message=loop.final_message or "",
        transcript=(
            Message(role="user", content=invocation.user),
            Message(role="assistant", content=loop.final_message or ""),
        ),
        usage=Usage(input_tokens=10, output_tokens=20, cost_usd=0.01),
        stop_reason=loop.stop_reason,
        error=loop.error,
        completeness=_COMPLETE_EXECUTION,
        execution_trace=BackendExecutionTrace(
            backend=backend.name,
            requested_model=backend.model,
            events=(BackendExecutionEvent(
                sequence=0, kind="terminal", name=loop.stop_reason,
            ),),
        ),
    ), len(requests)


class _AdapterAuthor(ScriptedBackend):
    """Scripted breach roles; each Test Author call runs the real tool loop.

    The adapter's source-edit tool writes the test file.
    """

    def __init__(self, responses, author_scripts) -> None:
        super().__init__(responses)
        self._author_scripts = list(author_scripts)
        self.author_requests: list[int] = []

    def invoke(self, invocation: Invocation) -> InvocationResult:
        if "# BREACH TEST AUTHOR" not in invocation.user:
            return super().invoke(invocation)
        self.calls.append(invocation)
        self._responses.pop(0)
        result, requests = _adapter_loop_result(
            self, invocation, self._author_scripts.pop(0), _TestFileToolSet(),
        )
        self.author_requests.append(requests)
        return result


def test_a_test_author_cut_on_its_forced_turn_goes_on_and_its_test_is_played(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    backend = _AdapterAuthor(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),  # Test Author (real tool loop)
            _implementation_response(),  # Defender
            _judge_proceed(),
        ],
        [_cut_forced_turn_then_write()],
    )
    _patch_backend(monkeypatch, backend)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff) == 0

    # The cut, the cut forced turn and the write, then the call went on.
    assert backend.author_requests == [5]
    assert len(backend.calls) == 4
    assert "# BREACH DEFENDER" in backend.calls[2].user
    assert (tmp_path / "tests" / "test_breach.py").is_file()
    summary, _events = _breach_summary(corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_classification"].startswith("success")
    assert round_summary["test_author_attempts"] == 1


def test_a_forced_turn_test_with_a_runner_error_is_repaired_then_refused(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    source_before = (tmp_path / "file").read_bytes()
    backend = _AdapterAuthor(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),  # Test Author (real tool loop)
            _implementation_response(),  # its repair turn (real tool loop)
        ],
        [
            _cut_forced_turn_then_write(),
            [_patch_reply("w2"), _stub_response("DONE")],
        ],
    )
    _patch_backend(monkeypatch, backend)
    runner_error = BuildVerifyOutcome(
        "verify_failed", build=None,
        verify=_runner_result(returncode=2, diagnostic="collection failed"),
    )
    outcomes = iter((runner_error, runner_error))
    monkeypatch.setattr(
        breach_workflow._build_verify, "build_and_verify",
        _contract_aware_build_verify_stub(lambda *a, **k: next(outcomes)),
    )
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff) == 3

    assert backend.author_requests == [5, 2]
    assert len(backend.calls) == 3
    assert "# BREACH TEST AUTHOR — bounded repair" in backend.calls[2].user
    assert not any("# BREACH DEFENDER" in call.user for call in backend.calls)
    assert (tmp_path / "file").read_bytes() == source_before
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    summary, _events = _breach_summary(corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"


def test_a_forced_turn_test_is_restored_when_the_call_reaches_the_bound(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    backend = _AdapterAuthor(
        [_breaker_with_attacks("race_a"), _implementation_response()],
        [[
            *_cut_forced_turn_then_write()[:4],
            _cut_reply(), _cut_reply(), _cut_reply(),
        ]],
    )
    _patch_backend(monkeypatch, backend)
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff) == 3

    assert backend.author_requests == [7]
    assert len(backend.calls) == 2
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    summary, events = _breach_summary(corpus)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_classification"] == "hard_fail_max_turns"
    assert round_summary["test_author_completion_attempts"] == 0
    assert any(
        event.get("status") == "incomplete_role_mutation_restored"
        and event.get("role") == "breach_test_author"
        for event in events
    )


# ---------- the tier: call kinds and the adapter's thread ----------


class _TierAdapterBackend:
    """A tier implementer backend; each call runs the real tool loop.

    Call ``n`` uses ``scripts[n]`` and its source-edit tool writes
    ``writes[n]`` in the repository.
    """

    name = "stub-writer"
    model = "stub-writer-model"

    def __init__(self, scripts, writes) -> None:
        self.repo: Path | None = None
        self._scripts = list(scripts)
        self._writes = list(writes)
        self.invocations: list[Invocation] = []
        self.opt_in_seen: list[bool] = []
        self.requests: list[int] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.invocations.append(invocation)
        self.opt_in_seen.append(openai_compat._OUTPUT_LIMIT_CONTINUATION.get())
        relative, content = self._writes.pop(0)
        repo = self.repo

        class _RepoToolSet(_CutToolSet):
            def dispatch(self, name, args):
                if name == "apply_patch":
                    assert repo is not None
                    (repo / relative).write_text(content, encoding="utf-8")
                return super().dispatch(name, args)

        adapter, _toolset, requests = _scripted_cut_backend(
            self._scripts.pop(0),
        )
        adapter.attach_toolset(_RepoToolSet())
        loop = adapter.invoke(Invocation(
            system="s",
            user=invocation.user,
            tools=None,
            max_turns=invocation.max_turns,
            budget_usd=None,
        ))
        self.requests.append(len(requests))
        return InvocationResult(
            final_message=loop.final_message or "",
            transcript=(),
            usage=Usage(input_tokens=13, output_tokens=4, cost_usd=0.25),
            stop_reason=loop.stop_reason,
            error=loop.error,
            completeness=_COMPLETE_EXECUTION,
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=self.model,
                events=(
                    BackendExecutionEvent(sequence=0, kind="request"),
                    BackendExecutionEvent(
                        sequence=1, kind="terminal", name=loop.stop_reason,
                    ),
                ),
            ),
        )


def test_the_tier_first_call_goes_on_after_a_cut_forced_turn(
    tmp_path, monkeypatch,
):
    backend = _TierAdapterBackend(
        [_cut_forced_turn_then_write()],
        [("target.py", "value = 2\n")],
    )

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, budget_usd=12, max_turns=90,
    )

    assert rc == 0
    assert backend.opt_in_seen == [True]
    assert backend.requests == [5]
    assert repo.joinpath("target.py").read_text() == "value = 2\n"
    phase = summary["phase_1_slices"][0]
    assert phase["classification"].startswith("success")
    assert phase["incomplete_terminal_recovery"] is None


def test_the_tier_bound_still_reaches_the_restore_and_the_recovery_call(
    tmp_path, monkeypatch,
):
    backend = _TierAdapterBackend(
        [
            [_patch_reply("w1"), _cut_reply(), _cut_reply(), _cut_reply()],
            [_patch_reply("w2"), _stub_response("DONE")],
        ],
        [
            ("target.py", "value = partial\n"),
            ("generated.py", "value = recovered\n"),
        ],
    )

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, budget_usd=12, max_turns=90,
        creates_paths=("generated.py",),
    )

    assert rc == 0
    # The first call ended on the bound; the 24-turn recovery call followed.
    assert backend.requests == [4, 2]
    assert [call.max_turns for call in backend.invocations] == [90, 24]
    assert backend.opt_in_seen == [True, True]
    assert repo.joinpath("target.py").read_text() == "value = 1\n"
    assert repo.joinpath("generated.py").read_text() == "value = recovered\n"
    recovery = summary["phase_1_slices"][0]["incomplete_terminal_recovery"]
    assert recovery["classification"] == "hard_fail_max_turns"
    assert recovery["restored_paths"] == ["target.py"]
    assert recovery["retry_attempted"] is True


def test_a_tier_retry_the_decision_does_not_name_stays_out_of_the_opt_in(
    tmp_path, monkeypatch,
):
    """A no-write first call gets the empty retry, which is not opted in."""

    backend = _TierAdapterBackend(
        [
            # The forced turns are cut too: the call ends with no write.
            [_lookup_reply("r1"), _cut_reply(), _cut_reply(), _cut_reply()],
            [_patch_reply("w1"), _stub_response("DONE")],
        ],
        [("target.py", "unused\n"), ("target.py", "value = 3\n")],
    )

    rc, _summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, budget_usd=12, max_turns=90,
    )

    assert rc == 0
    assert backend.requests == [4, 2]
    assert [call.max_turns for call in backend.invocations] == [
        90, tier_workflow._EMPTY_IMPLEMENTATION_RETRY_MAX_TURNS,
    ]
    assert backend.opt_in_seen == [True, False]
    assert repo.joinpath("target.py").read_text() == "value = 3\n"


def test_tier_build_feedback_retry_reaches_the_adapter_opted_in(
    tmp_path, monkeypatch,
):
    from tests import test_tier_build_progress_retry as progress

    seen: list[bool] = []

    class _Probe(progress._EditingBackend):
        def invoke(self, invocation):
            seen.append(openai_compat._OUTPUT_LIMIT_CONTINUATION.get())
            return super().invoke(invocation)

    monkeypatch.setattr(progress, "_EditingBackend", _Probe)

    rc, backend, gate_calls, _spec_dir = progress._run_tier_with_gate_sequence(
        tmp_path,
        monkeypatch,
        (progress._failure(progress.FAILURE_A), progress._success()),
    )

    assert rc == 0
    assert gate_calls == 2
    assert backend.implement_calls == 2
    # The first call and its build-feedback retry.
    assert seen == [True, True]


# ---------- with the attack phase's later rules ----------


def _no_reask(summary: dict, events: list[dict]) -> None:
    from tests.test_workflows_breach_transport_reask import _assert_no_reask

    _assert_no_reask(summary, events)


@pytest.mark.parametrize(
    ("scripts", "extra", "requests", "completions"),
    [
        pytest.param(
            [
                [_lookup_reply("r1"), _cut_reply(), _cut_reply(), _cut_reply()],
                [_lookup_reply("r2"), _cut_reply(), _cut_reply(), _cut_reply()],
            ],
            (),
            [4, 4],
            1,
            id="forced-turn-cut-after-both-recoveries",
        ),
        pytest.param(
            [[
                *_cut_forced_turn_then_write()[:4],
                _cut_reply(), _cut_reply(), _cut_reply(),
            ]],
            (),
            [7],
            0,
            id="three-consecutive-cuts-after-a-write",
        ),
        pytest.param(
            [[
                _patch_reply("w1"), _cut_reply(), _lookup_reply("r1"),
                _cut_reply(), _lookup_reply("r2"), _cut_reply(),
            ]],
            ("--max-turns", "6"),
            [6],
            0,
            id="turn-limit",
        ),
    ],
)
def test_a_test_author_call_ended_at_a_bound_is_not_reasked(
    tmp_path: Path, monkeypatch, scripts, extra, requests, completions,
):
    """A bound ends the call on the max-turns signal, which the transport
    re-ask never takes; a no-write call gets today's bounded completion."""

    corpus, diff = _setup_corpus(tmp_path)
    backend = _AdapterAuthor(
        [
            _breaker_with_attacks("race_a"),
            *(_implementation_response() for _ in scripts),
        ],
        scripts,
    )
    _patch_backend(monkeypatch, backend)
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff, *extra) == 3

    assert backend.author_requests == requests
    assert len(backend.calls) == 1 + len(scripts)
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    summary, events = _breach_summary(corpus)
    _no_reask(summary, events)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_classification"] == "hard_fail_max_turns"
    assert round_summary["test_author_attempts"] == len(scripts)
    assert round_summary["test_author_completion_attempts"] == completions
    assert round_summary["sdk_transport_failure"] is False


class _TransportThenAdapterAuthor(_AdapterAuthor):
    """The first Test Author call writes its test file in a forced turn and
    then fails on transport (the failure is returned in place of the call's
    own ending); every later Test Author call runs the real tool loop."""

    def __init__(self, responses, author_scripts) -> None:
        super().__init__(responses, author_scripts)
        self.file_at_start: list[bool] = []
        self.opt_in_seen: list[bool] = []

    def invoke(self, invocation: Invocation) -> InvocationResult:
        if "# BREACH TEST AUTHOR" not in invocation.user:
            return super().invoke(invocation)
        from tests.test_workflows_breach_transport_reask import (
            _WITNESS,
            _failed_result,
        )

        self.file_at_start.append(
            (Path.cwd() / "tests" / "test_breach.py").exists()
        )
        self.opt_in_seen.append(openai_compat._OUTPUT_LIMIT_CONTINUATION.get())
        first = not self.author_requests
        result = super().invoke(invocation)
        if first:
            return _failed_result(invocation, _WITNESS)
        return result


def test_a_reasked_test_author_call_that_is_cut_goes_on_as_a_first_call(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    backend = _TransportThenAdapterAuthor(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),  # failed Test Author
            _implementation_response(),  # its re-ask
            _implementation_response(),  # Defender
            _judge_proceed(),
        ],
        [_cut_forced_turn_then_write(), _cut_forced_turn_then_write()],
    )
    _patch_backend(monkeypatch, backend)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _breach_main(corpus, diff) == 0

    # Both calls took the cut, the cut forced turn and the write, and went
    # on; both ran inside the opt-in.
    assert backend.author_requests == [5, 5]
    assert backend.opt_in_seen == [True, True]
    # The failed call's forced-turn write was restored before the re-ask.
    assert backend.file_at_start == [False, False]
    assert backend.calls[2].user == backend.calls[1].user
    assert "# BREACH DEFENDER" in backend.calls[3].user
    assert (tmp_path / "tests" / "test_breach.py").is_file()
    summary, _events = _breach_summary(corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_attempts"] == 2
    record = round_summary["transport_reask"]
    assert record["cause"] == "message_status:503"
    assert record["restored_paths"] == ["tests/test_breach.py"]
    assert record["reask_transport_failed"] is False
    assert record["reask_completed"] is True


def _absence():
    from tests import test_workflows_breach_absent_code as absence

    return absence


def _absence_backend(run, responses, *, author_scripts=(), defender_scripts=()):
    """The absence lane's backend with real tool loops for some calls.

    A scripted Test Author call writes the marked absence file in the
    adapter's source-edit tool; a scripted Defender call writes the
    production file.
    """

    absence = _absence()

    class _Backend(absence._Backend):
        def __init__(self) -> None:
            super().__init__(
                responses,
                author_writes=[],
                contexts=run.scripted.contexts,
                mutate_production=True,
            )
            self.author_scripts = list(author_scripts)
            self.defender_scripts = list(defender_scripts)
            self.author_requests: list[int] = []
            self.defender_requests: list[int] = []

        def invoke(self, invocation: Invocation) -> InvocationResult:
            author = "# BREACH TEST AUTHOR" in invocation.user
            defender = (
                "# BREACH DEFENDER — production fix" in invocation.user
                and "defender_terminal_report" not in invocation.user
            )
            if author and self.author_scripts:
                script = self.author_scripts.pop(0)
                toolset = _WritingToolSet(absence.FILE, absence.ABSENT_FILE)
                requests = self.author_requests
            elif defender and self.defender_scripts:
                path = Path.cwd() / absence.FILE
                self.defender_files.append(
                    path.read_text(encoding="utf-8") if path.exists() else None
                )
                script = self.defender_scripts.pop(0)
                toolset = _WritingToolSet("file", "defender-partial\n")
                requests = self.defender_requests
            else:
                return super().invoke(invocation)
            self.calls.append(invocation)
            self._responses.pop(0)
            result, count = _adapter_loop_result(
                self, invocation, script, toolset,
            )
            requests.append(count)
            return result

    return _Backend()


def test_a_marked_absence_node_written_in_a_forced_turn_follows_the_same_rule(
    tmp_path: Path, monkeypatch,
):
    """The call ends normally: the file is probed, proven and frozen like a
    file written in a normal turn, its hash taken after the call."""

    absence = _absence()
    from tests.test_workflows_breach_unobserved_flow import _judge_pass

    responses = [
        *absence._admission(absence.AID),
        _implementation_response(),  # Test Author (real tool loop)
        _implementation_response(),  # Defender
        _judge_pass(absence.AID),
    ]
    run = absence._setup(
        tmp_path, monkeypatch, list(responses),
        writes=[],
        gates=[
            absence._compile_failure(absence.AID),
            absence._gate(),
            absence._gate(absence._rec(absence.AID, "passed")),
            absence._gate(),
        ],
    )
    backend = _absence_backend(
        run, responses, author_scripts=[_cut_forced_turn_then_write()],
    )
    _patch_backend(monkeypatch, backend)

    assert breach_workflow.main(run.argv) == 0

    assert backend.author_requests == [5]
    probe = run.gates[0]
    assert probe["extra"]["breach_rust_absence_probe"] is True
    assert probe["file"] == absence.ABSENT_FILE
    assert backend.defender_files == [absence.ABSENT_FILE]
    summary, _outcome, events = absence._breach_run_files(run.corpus)
    assert summary["status"] == "proceed"
    (record,) = summary["rounds"][0]["absent_code_attacks"]
    assert record["file_sha256"] == absence._sha(absence.ABSENT_FILE)
    assert record["node_sha256"] == absence._sha(absence.ABSENT_NODE)
    assert absence._event(events, "absent_code_proven")


def test_a_marked_absence_node_from_a_call_ended_at_a_bound_is_never_probed(
    tmp_path: Path, monkeypatch,
):
    absence = _absence()
    responses = [*absence._admission(absence.AID), _implementation_response()]
    run = absence._setup(
        tmp_path, monkeypatch, list(responses), writes=[], gates=[],
    )
    backend = _absence_backend(
        run, responses,
        author_scripts=[[
            _patch_reply("w1"), _cut_reply(), _cut_reply(), _cut_reply(),
        ]],
    )
    _patch_backend(monkeypatch, backend)

    assert breach_workflow.main(run.argv) == 3

    assert backend.author_requests == [4]
    assert run.gates == []
    assert not (tmp_path / absence.FILE).exists()
    summary, _outcome, events = absence._breach_run_files(run.corpus)
    assert summary["status"] == "incomplete"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_classification"] == "hard_fail_max_turns"
    assert "absent_code_attacks" not in round_summary
    assert "absent_code_proven" not in absence._statuses(events)
    assert "incomplete_role_mutation_restored" in absence._statuses(events)


def test_a_defender_ended_at_a_bound_reaches_no_deferral_site(
    tmp_path: Path, monkeypatch,
):
    """Both Defender calls (the first and its empty-repair turn) end on the
    max-turns signal: the round ends on the incomplete terminal, before the
    deferral's proposal and both recovery decline sites."""

    absence = _absence()
    responses = [
        *absence._admission(absence.AID),
        _implementation_response(),  # Test Author (scripted write)
        _implementation_response(),  # Defender (real tool loop)
        _implementation_response(),  # its empty-repair turn (real tool loop)
    ]
    run = absence._setup(
        tmp_path, monkeypatch, list(responses),
        writes=[{absence.FILE: absence.ABSENT_FILE}],
        gates=[absence._compile_failure(absence.AID), absence._gate()],
        two_tiers=True,
    )
    source_before = (tmp_path / "file").read_bytes()
    backend = _absence_backend(
        run, responses,
        defender_scripts=[
            [_patch_reply("w1"), _cut_reply(), _cut_reply(), _cut_reply()],
            [_patch_reply("w2"), _cut_reply(), _cut_reply(), _cut_reply()],
        ],
    )
    backend.author_writes = [{absence.FILE: absence.ABSENT_FILE}]
    _patch_backend(monkeypatch, backend)

    def _never(**_kwargs):
        raise AssertionError("the deferral proposal was reached")

    monkeypatch.setattr(
        breach_workflow, "_blocked_attack_deferral_with_reason", _never,
    )

    assert breach_workflow.main(run.argv, attack_deferral=True) == 3

    assert backend.defender_requests == [4, 4]
    assert (tmp_path / "file").read_bytes() == source_before
    summary, _outcome, events = absence._breach_run_files(run.corpus)
    statuses = absence._statuses(events)
    round_summary = summary["rounds"][0]
    assert round_summary["defender_classification"] == "hard_fail_max_turns"
    assert round_summary["skip_reason"] == "defender_incomplete_terminal"
    assert "defender_empty_repair" in statuses
    assert "attack_deferral" not in round_summary
    assert "attack_deferral_declined" not in round_summary
    assert "attack_deferral_declined" not in statuses
    assert "attack_deferral_proposed" not in statuses
