# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.workflows._programbench_probes``.

Every container touch and every model call is replaced: the reference-probe
container functions are fakes that answer with hand-built driver documents,
the backend pool is a scripted fake, and the deadline runs on an injected
clock. No program, container, model or benchmark content is involved.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from assay import Spec
from assay.corpus.store import Corpus
from assay.types.spec import ProjectContext

from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.runners.container_exec import PROGRAMBENCH_REF_PROFILE
from crucible.common.task_deadline import TaskDeadline, TaskDeadlineSpec
from crucible.products.programbench import containers, explorer, observations, starter_spec
from crucible.products.programbench import probe_driver as driver
from crucible.products.programbench.dataset import ProgramBenchTask
from crucible.products.programbench.observations import (
    Observation,
    ObservationBatch,
    RunObservation,
    StreamObservation,
)
from crucible.products.programbench.probe_spec import SEED_SPECS, ProbeSpec, parse_batch
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _programbench_records as records
from crucible.workflows._development_budget import DevelopmentBudgetLedger

_POSIX = os.name == "posix" and hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd
posix_only = pytest.mark.skipif(not _POSIX, reason="needs POSIX descriptor-relative calls")
pytestmark = posix_only

DRIVER = "d" * 64
DETAIL = 65536
TASK_KEY = "0123456789abcdef"
FINGERPRINT = "sha256:" + "1" * 64
_COMMIT = "5a4b3c2" + "e" * 33
TASK = ProgramBenchTask(
    task_id=f"plinthco__glyphcat.{_COMMIT[:7]}",
    repository="PlinthCo/GlyphCat",
    commit=_COMMIT,
    language="c",
    difficulty="easy",
    reference_hashes=("ab" * 32,),
    task_yaml_sha256="cd" * 32,
)


# ---------- records ----------


def _stream(data: bytes) -> StreamObservation:
    return StreamObservation(
        length=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        truncated=False,
        head=data[:4096],
        detail=data[:DETAIL],
    )


def _ran(stdout: bytes) -> RunObservation:
    return RunObservation(
        status="ran",
        exec_error=None,
        exit_code=0,
        signal=None,
        timed_out=False,
        streams_open_after_exit=False,
        stdout=_stream(stdout),
        stderr=_stream(b""),
        captures=(),
    )


def _batch(specs: tuple[ProbeSpec, ...], *, driver_sha256: str = DRIVER) -> ObservationBatch:
    items = []
    for index, spec in enumerate(specs):
        run = _ran(f"out {index}\n".encode())
        runs = (run, run)
        flag, differing = observations._differences(runs)
        items.append(Observation(spec, runs, flag, differing))
    return ObservationBatch(
        side="reference",
        driver_sha256=driver_sha256,
        detail_bytes=DETAIL,
        repeats=2,
        link_target=True,
        observations=tuple(items),
    )


def _document(value: ObservationBatch) -> bytes:
    payload = {
        "detail_bytes": value.detail_bytes,
        "driver_sha256": value.driver_sha256,
        "format": driver.RESULT_FORMAT,
        "link_target": value.link_target,
        "repeats": value.repeats,
        "results": [
            {
                "differing_streams": dict(item.differing_streams),
                "nondeterministic": item.nondeterministic,
                "runs": [run.to_payload() for run in item.runs],
                "spec_hash": item.spec_hash,
            }
            for item in value.observations
        ],
    }
    return driver.serialise_result(payload)


def _spec(index: int) -> ProbeSpec:
    return ProbeSpec.build(args=(f"--case={index}",))


def _answer(*specs: ProbeSpec) -> str:
    return json.dumps([spec.to_payload() for spec in specs])


# ---------- fakes ----------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class FakeContainers:
    """Reference-probe containers: one id per start, a scripted batch."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.torn_down: list[str] = []
        self.batches: list[dict[str, Any]] = []
        self.fail_batch: Exception | None = None
        self.driver_sha256 = DRIVER

    def start(self, **kwargs: Any) -> str:
        assert set(kwargs) == {"derived", "task", "host_workspace", "scope", "register_container"}
        workspace = kwargs["host_workspace"]
        assert (workspace / ".git").is_dir()
        assert [entry.name for entry in workspace.iterdir()] == [".git"]
        container_id = f"cid{len(self.started) + 1}"
        self.started.append(container_id)
        return container_id

    def run_probe_batch(self, container_id: str, spec_bytes: bytes, **kwargs: Any) -> bytes:
        self.batches.append({"container_id": container_id, **kwargs})
        if self.fail_batch is not None:
            raise self.fail_batch
        specs = parse_batch(spec_bytes, canonical=True)
        return _document(_batch(specs, driver_sha256=self.driver_sha256))

    def teardown(self, container_id: str | None, image: str | None = None) -> None:
        assert container_id is not None
        self.torn_down.append(container_id)


@pytest.fixture
def fake_containers(monkeypatch: pytest.MonkeyPatch) -> FakeContainers:
    fake = FakeContainers()
    monkeypatch.setattr(containers, "start_reference_probe_container", fake.start)
    monkeypatch.setattr(containers, "run_probe_batch", fake.run_probe_batch)
    monkeypatch.setattr(probes, "teardown_instance_container", fake.teardown)

    def fake_git(workspace: Path, *arguments: str) -> None:
        (workspace / ".git").mkdir(exist_ok=True)

    monkeypatch.setattr(probes, "_git", fake_git)
    return fake


def _corpus(path: Path) -> Corpus:
    path.mkdir(parents=True)
    corpus = Corpus(path)
    corpus.put_spec(
        Spec(
            version=0,
            parent=None,
            root=None,
            schema_version=1,
            project_context=ProjectContext(
                project="programbench",
                repo_url="https://example.invalid/",
                base_commit="0" * 40,
                branch=None,
                submodule_path=None,
                runners={},
            ),
            execution=None,
            intent="probe tests",
            constraints=(),
            done_criteria=(),
            plan_policy=None,
        )
    )
    return corpus


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _context(tmp_path: Path, clock: FakeClock, **overrides: Any) -> probes.ProbeContext:
    leased = tmp_path / "leased"
    authoring = leased / "authoring"
    authoring.mkdir(parents=True)
    (authoring / "README").write_text("documentation\n")
    values: dict[str, Any] = {
        "task_key": TASK_KEY,
        "scope": "scope",
        "derived": SimpleNamespace(driver_sha256=DRIVER),
        "container_task": SimpleNamespace(task_id=TASK_KEY),
        "probe_ws": leased / "probe-ref" / "ws",
        "authoring_ws": authoring,
        "evidence": tmp_path / "evidence",
        "corpus": _corpus(tmp_path / "corpus"),
        "deadline": TaskDeadline(TaskDeadlineSpec(limit_seconds=21_600), clock=clock),
        "run_docker": lambda *a, **k: None,
        "run_docker_input": lambda *a, **k: None,
        "run_id": "run-1",
        "args": SimpleNamespace(backend_config=None, spec=tmp_path / "corpus"),
        "log_dir": tmp_path / "logs",
        "task": TASK,
        "stamp": records.RecordStamp(task_key=TASK_KEY, config_hash=FINGERPRINT, run_id="run-1"),
    }
    values.update(overrides)
    return probes.ProbeContext(**values)


class FakeBackend:
    def __init__(self, answers: list[Any], workspace: Path) -> None:
        self.answers = answers
        self.workspace = workspace
        self.invocations: list[Any] = []

    def invoke(self, invocation: Any) -> Any:
        # The observation files are restored before every call.
        assert (self.workspace / ".pb" / "obs" / "index.md").is_file()
        self.invocations.append(invocation)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(
            final_message=answer,
            usage=SimpleNamespace(cost_usd=0.25, output_tokens=100),
            error=None,
        )


@pytest.fixture
def scripted_pool(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[Any], Path], FakeBackend]:
    made: dict[str, Any] = {}

    def install(answers: list[Any], workspace: Path) -> FakeBackend:
        backend = FakeBackend(answers, workspace)

        @contextmanager
        def fake_pool(args: Any, log_dir: Any, **kwargs: Any) -> Iterator[Any]:
            made["pool"] = {"log_dir": log_dir, **kwargs}

            def get(role: str, **options: Any) -> FakeBackend:
                made["get"] = {"role": role, **options}
                return backend

            yield SimpleNamespace(get=get)

        monkeypatch.setattr(probes, "backend_pool", fake_pool)
        monkeypatch.setattr(probes, "_explorer_toolset", lambda workspace: "read-only-tools")
        backend.made = made  # type: ignore[attr-defined]
        return backend

    return install


def _ledger(rounds: int) -> DevelopmentBudgetLedger:
    return DevelopmentBudgetLedger(
        probes.exploration_budget_policy(10.0, rounds=rounds, remaining_seconds=21_600.0)
    )


# ---------- seed survey ----------


def test_seed_survey_runs_the_seed_specs_in_a_fresh_container(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    stale = ctx.probe_ws / "left-over"
    stale.parent.mkdir(parents=True)
    stale.write_text("x")
    batch = probes.run_seed_survey(ctx)
    assert [item.spec for item in batch.observations] == list(SEED_SPECS)
    assert fake_containers.started == ["cid1"]
    assert fake_containers.torn_down == ["cid1"]
    (call,) = fake_containers.batches
    assert call["repeats"] == 2
    assert call["profile"] is PROGRAMBENCH_REF_PROFILE
    assert call["driver"] == containers.REF_DRIVER_PATH == "/opt/pb-driver/probe_driver.py"
    assert call["target"] == containers.REF_TARGET_PATH == "/opt/pb-ref/executable"
    assert call["pristine"] == containers.REF_PRISTINE_PATH == "/opt/pb-pristine"
    assert call["timeout"] == 600.0
    evidence = tmp_path / "evidence" / "obs" / "round-0001.json"
    assert evidence.read_bytes() == batch.canonical_bytes()
    spec = ctx.corpus.latest_spec()
    assert spec is not None and spec.version == 1
    (round_item,) = probes.reference_rounds(ctx)
    assert round_item.round == 1
    assert round_item.sha256 == hashlib.sha256(evidence.read_bytes()).hexdigest()
    assert probes.load_reference_batches(ctx) == (batch,)


def test_seed_survey_bounds_the_batch_by_the_time_left(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    clock.now += 21_600 - 100
    probes.run_seed_survey(ctx)
    assert fake_containers.batches[0]["timeout"] == pytest.approx(100.0)


@pytest.mark.parametrize("failure", ["unavailable", "driver", "document"])
def test_seed_survey_failures_are_setup_failures_without_evidence(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    ctx = _context(tmp_path, clock)
    if failure == "unavailable":
        fake_containers.fail_batch = containers.ProbeBatchUnavailable("driver exit 3")
    elif failure == "driver":
        fake_containers.driver_sha256 = "e" * 64
    else:
        monkeypatch.setattr(containers, "run_probe_batch", lambda *a, **k: b"not a document")
    with pytest.raises(probes.ProbeSetupError) as caught:
        probes.run_seed_survey(ctx)
    assert caught.value.step == "seed_survey"
    assert fake_containers.torn_down == fake_containers.started == ["cid1"]
    assert not (tmp_path / "evidence" / "obs").exists()
    spec = ctx.corpus.latest_spec()
    assert spec is not None and spec.version == 0


def test_seed_survey_after_expiry_starts_nothing(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    clock.now += 21_600
    with pytest.raises(probes.TaskDeadlineReached) as caught:
        probes.run_seed_survey(ctx)
    assert caught.value.expired.step == "seed_survey"
    assert fake_containers.started == []


def test_a_seed_batch_cut_by_the_deadline_is_an_expiry_not_a_setup_failure(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _context(tmp_path, clock)

    def cut(container_id: str, spec_bytes: bytes, **kwargs: Any) -> bytes:
        fake_containers.batches.append({"container_id": container_id, **kwargs})
        clock.now += 21_600
        raise containers.ProbeBatchUnavailable("the batch timed out")

    monkeypatch.setattr(containers, "run_probe_batch", cut)
    with pytest.raises(probes.TaskDeadlineReached) as caught:
        probes.run_seed_survey(ctx)
    assert caught.value.expired.step == "seed_survey_batch"
    assert ctx.deadline.expired is not None and ctx.deadline.expired.step == "seed_survey_batch"
    assert fake_containers.torn_down == fake_containers.started == ["cid1"]
    assert not (tmp_path / "evidence" / "obs").exists()


def test_seed_survey_refuses_persisted_observations(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    with pytest.raises(probes.ProbeSetupError):
        probes.run_seed_survey(ctx)
    assert fake_containers.started == ["cid1"]


def test_persisted_rounds_refuse_stray_files(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    (tmp_path / "evidence" / "obs" / "round-0003.json").write_bytes(b"{}")
    with pytest.raises(probes.ProbeSetupError):
        probes.reference_rounds(ctx)


def test_persisted_rounds_refuse_edited_bytes(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    path = tmp_path / "evidence" / "obs" / "round-0001.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(probes.ProbeSetupError):
        probes.load_reference_batches(ctx)


# ---------- exploration ----------


def test_exploration_policy_is_its_own_budget() -> None:
    policy = probes.exploration_budget_policy(20.0, rounds=6, remaining_seconds=5_000.0)
    (allocation,) = policy.roles
    assert allocation.role == "programbench_explorer"
    assert allocation.group == "planning_review"
    assert allocation.max_calls == 6
    assert allocation.max_output_tokens == 6 * 32_768
    assert allocation.max_wall_seconds == 5_000.0
    assert allocation.max_cost_usd == pytest.approx(2.0)
    assert policy.planning_review_cap_usd == pytest.approx(2.0)
    assert policy.release_unused_planning_authority is False
    assert probes.exploration_budget_policy(
        20.0, rounds=2, remaining_seconds=50_000.0
    ).roles[0].max_wall_seconds == 3_600.0
    for rounds in (0, 7):
        with pytest.raises(ValueError):
            probes.exploration_budget_policy(20.0, rounds=rounds, remaining_seconds=10.0)


def test_exploration_runs_each_batch_in_a_fresh_container_and_stops_on_empty_answer(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    backend = scripted_pool([_answer(_spec(1), _spec(2)), "[]"], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=6, ledger=_ledger(6))
    assert result.ended == "stop"
    assert [item.record.outcome for item in result.rounds] == ["specs", "stop"]
    assert [item.record.round_number for item in result.rounds] == [1, 2]
    assert result.rounds[0].record.observation_round == 2
    assert result.rounds[0].record.container_id == "cid2"
    assert result.rounds[0].observations_ref is not None
    assert result.rounds[1].observations_ref is None
    assert fake_containers.started == ["cid1", "cid2"]
    assert fake_containers.torn_down == ["cid1", "cid2"]
    assert fake_containers.batches[1]["timeout"] == 1_200.0
    assert len(backend.invocations) == 2
    first = backend.invocations[0]
    assert first.tools is None
    assert first.max_turns == 24
    assert first.budget_usd is None
    assert first.response_schema["type"] == "array"
    assert first.system == explorer.SYSTEM_PROMPT
    assert TASK_KEY not in first.user and TASK_KEY not in first.system
    assert "6 distinct" in first.user
    assert "8 distinct" in backend.invocations[1].user
    made = backend.made  # type: ignore[attr-defined]
    assert made["get"] == {
        "role": "programbench_explorer",
        "toolset": "read-only-tools",
        "capability": "read_only",
        "native_shell": False,
    }
    assert made["pool"]["cwd"] == str(ctx.authoring_ws)
    rounds = probes.reference_rounds(ctx)
    assert [item.round for item in rounds] == [1, 2]
    second = probes.load_reference_batches(ctx)[1]
    assert [item.spec for item in second.observations] == [_spec(1), _spec(2)]
    payload = result.to_payload()
    assert payload["ended"] == "stop"
    assert json.dumps(payload)


def test_exploration_invalid_answer_ends_without_retry(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    backend = scripted_pool(["here are some probes", _answer(_spec(1))], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=3, ledger=_ledger(3))
    assert result.ended == "invalid"
    (only,) = result.rounds
    assert only.record.outcome == "invalid" and only.record.error
    assert len(backend.invocations) == 1
    assert fake_containers.started == ["cid1"]
    assert [item.round for item in probes.reference_rounds(ctx)] == [1]


def test_exploration_duplicate_specs_in_one_answer_are_invalid(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    scripted_pool([_answer(_spec(1), _spec(1))], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=2, ledger=_ledger(2))
    assert result.ended == "invalid"
    assert fake_containers.started == ["cid1"]


def test_exploration_answer_of_already_run_specs_is_stop(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    scripted_pool([_answer(SEED_SPECS[1])], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=2, ledger=_ledger(2))
    assert result.ended == "stop"
    assert result.rounds[0].record.already_run_hashes == (SEED_SPECS[1].spec_hash,)
    assert fake_containers.started == ["cid1"]


def test_exploration_unavailable_batch_ends_with_nothing_persisted(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    backend = scripted_pool(
        [_answer(_spec(1)), _answer(_spec(2)), _answer(_spec(3))], ctx.authoring_ws
    )
    original = fake_containers.run_probe_batch
    calls = {"n": 0}

    def second_fails(container_id: str, spec_bytes: bytes, **kwargs: Any) -> bytes:
        # The seed batch ran before this replacement: call 2 is round 2's.
        calls["n"] += 1
        if calls["n"] == 2:
            raise containers.ProbeBatchUnavailable("driver exit 3")
        return original(container_id, spec_bytes, **kwargs)

    monkeypatch.setattr(containers, "run_probe_batch", second_fails)
    result = probes.run_exploration(ctx, rounds=3, ledger=_ledger(3))
    assert result.ended == "unavailable"
    assert [item.record.outcome for item in result.rounds] == ["specs", "unavailable"]
    unavailable = result.rounds[1].record
    assert unavailable.spec_hashes == (_spec(2).spec_hash,)
    assert unavailable.error and "driver exit 3" in unavailable.error
    assert result.rounds[1].observations_ref is None
    assert len(backend.invocations) == 2
    assert [item.round for item in probes.reference_rounds(ctx)] == [1, 2]
    assert fake_containers.torn_down == fake_containers.started == ["cid1", "cid2", "cid3"]


def test_exploration_failed_role_call_is_invalid(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    scripted_pool([RuntimeError("provider down")], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=1, ledger=_ledger(1))
    assert result.ended == "invalid"
    record = result.rounds[0].record
    assert record.response is None
    assert record.error is not None and "provider down" in record.error


def test_exploration_checks_the_deadline_before_each_round(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    clock.now += 21_600
    backend = scripted_pool([_answer(_spec(1))], ctx.authoring_ws)
    with pytest.raises(probes.TaskDeadlineReached) as caught:
        probes.run_exploration(ctx, rounds=2, ledger=_ledger(2))
    assert caught.value.expired.step == "explore_round_1"
    assert backend.invocations == []


def test_each_explorer_call_is_bounded_by_the_time_left(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    backend = scripted_pool([_answer(_spec(1)), "[]"], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=2, ledger=_ledger(2))
    assert result.ended == "stop"
    first = backend.invocations[0]
    assert first.policy is not None
    assert first.policy.timeout_seconds == pytest.approx(1_800.0)
    assert first.policy.retry_budget == 1

    late = _context(tmp_path / "late", clock)
    probes.run_seed_survey(late)
    probes.finish_probing(late)
    clock.now += 21_600 - 500
    backend = scripted_pool(["[]"], late.authoring_ws)
    probes.run_exploration(late, rounds=1, ledger=_ledger(1))
    (only,) = backend.invocations
    assert only.policy is not None
    assert only.policy.timeout_seconds == pytest.approx(500.0)


def test_an_explorer_answer_returned_after_the_deadline_is_recorded_before_the_task_ends(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    answer = _answer(_spec(1), _spec(2))
    backend = scripted_pool([answer], ctx.authoring_ws)
    scripted = backend.invoke

    def late(invocation: Any) -> Any:
        result = scripted(invocation)
        clock.now += 21_600
        return result

    monkeypatch.setattr(backend, "invoke", late)
    written: list[dict[str, Any]] = []
    real_record = records.record_explorer_round

    def record(*args: Any, **kwargs: Any) -> Any:
        written.append(kwargs)
        return real_record(*args, **kwargs)

    monkeypatch.setattr(records, "record_explorer_round", record)

    with pytest.raises(probes.TaskDeadlineReached) as caught:
        probes.run_exploration(ctx, rounds=2, ledger=_ledger(2))

    assert caught.value.expired.step == "explore_batch_1"
    (only,) = written
    # Named after the observation round it would have fed.
    assert only["round_number"] == 2
    assert only["outcome"] == explorer.OUTCOME_UNAVAILABLE
    assert only["cost_usd"] == pytest.approx(0.25)
    content = json.loads(only["response_bytes"])
    assert content["response"] == answer
    assert caught.value.expired.error_message in str(content["error"])
    assert content["usage"]["output_tokens"] == 100
    # No batch ran and no observation round was persisted.
    assert fake_containers.started == ["cid1"]
    assert [item.round for item in probes.reference_rounds(ctx)] == [1]
    assert not (tmp_path / "evidence" / "obs" / "round-0002.json").exists()


def test_explorer_prompts_naming_the_task_are_never_sent(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    backend = scripted_pool([_answer(_spec(1))], ctx.authoring_ws)
    monkeypatch.setattr(explorer, "SYSTEM_PROMPT", explorer.SYSTEM_PROMPT + f"\nsee {_COMMIT}\n")
    with pytest.raises(starter_spec.StarterSpecLeakError):
        probes.run_exploration(ctx, rounds=1, ledger=_ledger(1))
    assert backend.invocations == []


def test_exploration_without_the_task_to_check_against_is_refused(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock, task=None)
    probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    backend = scripted_pool([_answer(_spec(1))], ctx.authoring_ws)
    with pytest.raises(ValueError, match="task"):
        probes.run_exploration(ctx, rounds=1, ledger=_ledger(1))
    assert backend.invocations == []


def test_probe_records_are_task_records_with_the_attempt_fingerprint(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    seed = probes.run_seed_survey(ctx)
    probes.finish_probing(ctx)
    scripted_pool([_answer(_spec(1)), "[]"], ctx.authoring_ws)
    result = probes.run_exploration(ctx, rounds=2, ledger=_ledger(2))
    stored = records.read_task_record(
        ctx.corpus, key=TASK_KEY, name="observations/round-0001", max_content_bytes=1 << 20
    )
    assert stored is not None and stored.content == seed.canonical_bytes()
    second = records.read_task_record(
        ctx.corpus, key=TASK_KEY, name="observations/round-0002", max_content_bytes=1 << 20
    )
    assert second is not None and second.meta["container_id"] == "cid2"
    explored = records.read_task_record(
        ctx.corpus, key=TASK_KEY, name="explorer/round-0002", max_content_bytes=1 << 20
    )
    assert explored is not None
    assert explored.content == result.rounds[0].record.canonical_bytes()
    for item in (stored, second, explored):
        measurement = ctx.corpus.get_measurement(item.measurement_ref)
        assert measurement is not None and measurement.config_hash == FINGERPRINT
    assert result.rounds[0].observations_ref == str(second.measurement_ref)


def test_exploration_needs_the_seed_survey(
    tmp_path: Path,
    clock: FakeClock,
    fake_containers: FakeContainers,
    scripted_pool: Callable[[list[Any], Path], FakeBackend],
) -> None:
    ctx = _context(tmp_path, clock)
    scripted_pool([], ctx.authoring_ws)
    with pytest.raises(probes.ProbeSetupError):
        probes.run_exploration(ctx, rounds=1, ledger=_ledger(1))
    with pytest.raises(ValueError):
        probes.run_exploration(ctx, rounds=0, ledger=_ledger(1))


# ---------- observation files ----------


def test_finish_probing_materialises_the_recorded_observations(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    batch = probes.run_seed_survey(ctx)
    manifest = probes.finish_probing(ctx)
    assert manifest == observations.build_manifest((batch,))
    assert probes.manifest_identity(manifest) == canonical_fingerprint(manifest.to_payload())
    index = ctx.authoring_ws / ".pb" / "obs" / "index.md"
    assert index.is_file()
    index.write_text("forged")
    report = probes.restore_probing(ctx)
    assert report.changed
    assert index.read_bytes() == observations.render_observation_files((batch,))["index.md"]


def test_finish_probing_after_expiry_writes_nothing(
    tmp_path: Path, clock: FakeClock, fake_containers: FakeContainers
) -> None:
    ctx = _context(tmp_path, clock)
    probes.run_seed_survey(ctx)
    clock.now += 21_600
    with pytest.raises(probes.TaskDeadlineReached):
        probes.finish_probing(ctx)
    assert not (ctx.authoring_ws / ".pb").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_probe_workspace_reset_never_follows_a_link(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "link").symlink_to(outside)
    (workspace / "file").write_text("old")
    probes._reset_probe_workspace(workspace)
    assert sorted(entry.name for entry in workspace.iterdir()) == [".git"]
    assert (outside / "keep").read_text() == "keep"
