# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.gate`` and its runner module.

Hermetic: the Docker side is a scripted object passed as ``containers=``; it
records every call and answers with canned results. Observation records are
built by hand from invented specs and turned into driver documents in the
driver's own serialisation. Every tree lives under ``tmp_path``. No network,
no Docker, no subprocess, no model.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from crucible.common.runners.container_exec import (
    CONTAINMENT_UNUSABLE_RC,
    DEEPSWE_EXEC_PROFILE,
    PROGRAMBENCH_EXEC_PROFILE,
    PROGRAMBENCH_REF_PROFILE,
    ContainerExecProfile,
)
from crucible.products.programbench import differential as diff
from crucible.products.programbench import gate
from crucible.products.programbench import observations as obs
from crucible.products.programbench import probe_driver as driver
from crucible.products.programbench import tree as tree_module
from crucible.products.programbench.differential import Verdict
from crucible.products.programbench.observations import (
    Observation,
    ObservationBatch,
    RunObservation,
    StreamObservation,
)
from crucible.products.programbench.probe_spec import ProbeSpec, parse_batch

pytestmark = pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or sys.platform == "win32",
    reason="the gate's tree walks need POSIX descriptor-relative calls",
)

DETAIL = 65536
DRIVER_BYTES = b"# invented probe driver\n"
DRIVER_SHA = hashlib.sha256(DRIVER_BYTES).hexdigest()
TASK_IMAGE = "registry.invalid/task@sha256:" + "1" * 64
CID = "c0ffee"
STAGED_DRIVER = "/tmp/pb-" + "a" * 32 + "/probe_driver.py"
STAGED_PRISTINE = "/tmp/pb-" + "b" * 32
FAR_FUTURE = 10.0**9


# ---------- records ----------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stream(data: bytes) -> StreamObservation:
    return StreamObservation(len(data), _sha(data), False, data[:4096], data[:DETAIL])


def _ran(stdout: bytes, exit_code: int = 0) -> RunObservation:
    return RunObservation("ran", None, exit_code, None, False, False, _stream(stdout), _stream(b""), ())


def _spec(index: int) -> ProbeSpec:
    return ProbeSpec.build(args=(f"--case={index}",))


def _reference(*pairs: tuple[ProbeSpec, bytes] | tuple[ProbeSpec, bytes, bytes]) -> ObservationBatch:
    items = []
    for pair in pairs:
        runs = (_ran(pair[1]), _ran(pair[2] if len(pair) == 3 else pair[1]))
        flag, differing = obs._differences(runs)
        items.append(Observation(pair[0], runs, flag, differing))
    return ObservationBatch("reference", DRIVER_SHA, DETAIL, 2, True, tuple(items))


def _document(
    pairs: list[tuple[ProbeSpec, bytes]], *, driver_sha: str = DRIVER_SHA
) -> bytes:
    """A candidate driver document for ``pairs``, in the driver's form."""

    items = tuple(Observation(spec, (_ran(out),)) for spec, out in pairs)
    batch = ObservationBatch("candidate", driver_sha, DETAIL, 1, True, items)
    payload = batch.to_payload()
    payload.pop("side")
    payload["format"] = driver.RESULT_FORMAT
    payload["results"] = [
        {key: value for key, value in item.items() if key != "spec"}
        for item in payload.pop("observations")
    ]
    return driver.serialise_result(payload)


# ---------- the scripted Docker side ----------


def _listing(root: Path) -> list[str]:
    return sorted(os.listdir(root))


@dataclass
class FakeContainers:
    """Records each call; answers from the fields below."""

    documents: list[Any] = field(default_factory=list)
    build_rc: int = 0
    build_stdout: str = "compiling main.c\n"
    build_stderr: str = "warning: invented\n"
    build_writes_executable: bool = True
    clear_rc: int = 0
    malformed_clear: bool = False
    start_error: Exception | None = None
    stage_file_error: Exception | None = None
    staged_driver: str = STAGED_DRIVER
    calls: list[tuple[Any, ...]] = field(default_factory=list)
    workspace: Path | None = None
    logs: Path | None = None

    def init_repository(self, path: Path) -> None:
        (path / ".git").mkdir()
        self.calls.append(("init_repository", path.name))

    def start(
        self,
        *,
        task_id: str,
        image: str,
        cpus: int,
        memory_mb: int,
        storage_mb: int,
        host_workspace: Path,
        host_logs_dir: Path,
        scope: str,
    ) -> str:
        self.calls.append(("start", task_id, image, cpus, memory_mb, storage_mb, scope))
        if self.start_error is not None:
            raise self.start_error
        self.workspace = host_workspace
        self.logs = host_logs_dir
        return CID

    def exec(self, container_id: str, command: str, *, timeout: float) -> tuple[int, str, str]:
        assert container_id == CID and self.workspace is not None
        if command == gate.BUILD_COMMAND:
            ws = self.workspace
            link = os.readlink(ws / "link") if os.path.islink(ws / "link") else None
            self.calls.append(("build", _listing(ws), _listing(ws / ".git"), link, timeout))
            if self.build_rc == 0 and self.build_writes_executable:
                (ws / "executable").write_bytes(b"#!/bin/sh\necho built\n")
                (ws / "main.o").write_bytes(b"object")
            return self.build_rc, self.build_stdout, self.build_stderr
        if command == gate.CLEAR_TMP_COMMAND:
            self.calls.append(("clear", timeout))
            if self.malformed_clear:
                return None  # type: ignore[return-value]
            return self.clear_rc, "", ""
        raise AssertionError(f"unexpected command {command!r}")

    def stage_file(self, container_id: str, data: bytes, *, name: str) -> str:
        assert self.workspace is not None
        self.calls.append(("stage_file", name, _sha(data), _listing(self.workspace)))
        if self.stage_file_error is not None:
            raise self.stage_file_error
        return self.staged_driver

    def stage_tree(self, container_id: str, source: Path) -> str:
        assert self.workspace is not None
        self.calls.append(("stage_tree", source.name, _listing(self.workspace)))
        return STAGED_PRISTINE

    def probe(
        self,
        container_id: str,
        spec_bytes: bytes,
        *,
        driver: str,
        target: str,
        pristine: str,
        timeout: float,
    ) -> bytes:
        assert self.logs is not None
        moved = self.logs / target.split("/")[2] / "executable"
        hashes = [spec.spec_hash for spec in parse_batch(spec_bytes)]
        self.calls.append(("probe", hashes, driver, target, pristine, moved.is_file(), timeout))
        answer = self.documents.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def teardown(self, container_id: str) -> None:
        self.calls.append(("teardown", container_id))

    def kinds(self) -> list[str]:
        return [call[0] for call in self.calls]


# ---------- a task layout ----------


@dataclass
class Layout:
    workspace: Path
    gate_root: Path
    rounds_dir: Path
    pristine: Path
    driver_path: Path
    references: list[ObservationBatch]
    specs: list[list[ProbeSpec]]


def _workspace(root: Path, marker: str = "one") -> Path:
    root.mkdir()
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / "compile.sh").write_text("#!/bin/sh\ncc -o executable main.c\n")
    (root / "main.c").write_text(f"/* {marker} */\nint main(void) {{ return 0; }}\n")
    os.symlink("main.c", root / "link")
    (root / "executable").write_bytes(b"stale")
    (root / ".pb").mkdir()
    (root / ".pb" / "notes").write_text("model notes\n")
    return root


def _layout(tmp_path: Path) -> Layout:
    workspace = _workspace(tmp_path / "authoring")
    leased = tmp_path / "leased"
    gate_root = leased / "gate"
    gate_root.mkdir(parents=True)
    (gate_root / "evidence").mkdir()
    pristine = leased / "pristine"
    pristine.mkdir()
    (pristine / "README").write_text("pristine documentation\n")
    driver_path = tmp_path / "package" / "probe_driver.py"
    driver_path.parent.mkdir()
    driver_path.write_bytes(DRIVER_BYTES)
    rounds_dir = tmp_path / "evidence" / "obs"
    rounds_dir.mkdir(parents=True)
    specs = [[_spec(1), _spec(2)], [_spec(3)]]
    references = [
        _reference((specs[0][0], b"one\n"), (specs[0][1], b"two\n")),
        _reference((specs[1][0], b"three\n")),
    ]
    for number, batch in enumerate(references, start=1):
        (rounds_dir / f"round-{number:04d}.json").write_bytes(batch.canonical_bytes())
    return Layout(workspace, gate_root, rounds_dir, pristine, driver_path, references, specs)


def _metadata(layout: Layout, **gate_overrides: Any) -> dict[str, Any]:
    rounds = []
    for number in (1, 2):
        path = layout.rounds_dir / f"round-{number:04d}.json"
        rounds.append({"round": number, "path": str(path), "sha256": _sha(path.read_bytes())})
    block: dict[str, Any] = {
        "schema": gate.GATE_INPUT_SCHEMA,
        "task_image": TASK_IMAGE,
        "pristine_dir": str(layout.pristine),
        "pristine_digest": tree_module.tree_digest_nofollow(layout.pristine),
        "gate_root": str(layout.gate_root),
        "evidence_dir": str(layout.gate_root / "evidence"),
        "best_dir": str(layout.gate_root / "best"),
        "reference_rounds": rounds,
        "driver_path": str(layout.driver_path),
        "driver_sha256": DRIVER_SHA,
        "cpus": 8,
        "memory_mb": 16384,
        "storage_mb": 8192,
        "label_scope": "scope-1",
        "deadline_monotonic": FAR_FUTURE,
        "build_timeout_seconds": 900,
        "batch_timeout_seconds": 1200,
    }
    block.update(gate_overrides)
    return {
        "container_id": "authoring-cid",
        "workspace_destination": "/workspace",
        "logs_dir": str(layout.gate_root.parent / "authoring-logs"),
        "task_id": "task-1",
        gate.GATE_METADATA_KEY: block,
    }


def _config(metadata: dict[str, Any]) -> str:
    return json.dumps({"parameters": {"role": "dev_verify", "deepswe_metadata": metadata}})


def _same(layout: Layout) -> list[Any]:
    outs = [[b"one\n", b"two\n"], [b"three\n"]]
    return [
        _document(list(zip(layout.specs[index], outs[index]))) for index in range(2)
    ]


@dataclass
class Result:
    returncode: int
    kpi: dict[str, Any]
    stderr: str


def _run(
    layout: Layout,
    fake: FakeContainers,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    metadata: dict[str, Any] | None = None,
    profile: ContainerExecProfile = PROGRAMBENCH_EXEC_PROFILE,
    stdin_text: str | None = None,
) -> Result:
    monkeypatch.chdir(layout.workspace)
    stdin = io.StringIO(stdin_text if stdin_text is not None else _config(metadata or _metadata(layout)))
    stdout = io.StringIO()
    capsys.readouterr()
    returncode = gate.main(stdin, stdout, profile=profile, containers=fake)
    captured = capsys.readouterr()
    lines = stdout.getvalue().splitlines()
    assert len(lines) == 1
    return Result(returncode, json.loads(lines[0]), captured.err + captured.out)


def _evidence(layout: Layout, seq: str) -> dict[str, Any]:
    return json.loads((layout.gate_root / "evidence" / seq / "outcome.json").read_text())


def _best(layout: Layout) -> dict[str, Any]:
    return json.loads((layout.gate_root / "evidence" / gate.BEST_RECORD_NAME).read_text())


def _assert_unavailable(result: Result, flag: str) -> None:
    assert result.returncode == 2
    assert result.kpi["values"]["returncode"] == 2.0
    assert result.kpi["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert result.kpi["values"][flag] == 1.0
    assert result.kpi["raw_output"].endswith(gate.UNAVAILABLE_LINE)
    assert result.kpi["programbench_verdict"] == "unavailable"
    assert result.stderr == ""


# ---------- verdicts ----------


def test_match_exits_0_and_runs_the_whole_sequence(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout))
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 0
    assert result.stderr == ""
    values = result.kpi["values"]
    assert values["returncode"] == 0.0
    assert (values["tests_total"], values["tests_passed"], values["tests_failed"]) == (3.0, 3.0, 0.0)
    assert values["programbench_mismatched"] == 0.0
    assert "dev_verify_infrastructure_unavailable" not in values
    assert result.kpi["raw_output"].endswith(diff.VERDICT_LINES[Verdict.MATCH])
    assert len(result.kpi["raw_output"]) <= diff.TAIL_MAX_CHARS
    assert fake.kinds() == [
        "init_repository",
        "start",
        "build",
        "stage_file",
        "stage_tree",
        "clear",
        "probe",
        "clear",
        "probe",
        "teardown",
    ]
    start = fake.calls[1]
    assert start == ("start", "task-1", TASK_IMAGE, 8, 16384, 8192, "scope-1")


def test_the_gate_copy_excludes_git_pb_and_executable_and_keeps_links(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout))
    _run(layout, fake, monkeypatch, capsys)

    build = next(call for call in fake.calls if call[0] == "build")
    _, listing, git_listing, link, timeout = build
    assert listing == [".git", "compile.sh", "link", "main.c"]
    assert git_listing == []  # a fresh repository, not the authoring one
    assert link == "main.c"
    assert timeout == 900
    assert fake.workspace is not None and layout.workspace not in fake.workspace.parents


def test_the_build_tree_is_emptied_except_git_before_staging(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout))
    _run(layout, fake, monkeypatch, capsys)

    stage_file = next(call for call in fake.calls if call[0] == "stage_file")
    assert stage_file[1:] == ("probe_driver.py", DRIVER_SHA, [".git"])
    stage_tree = next(call for call in fake.calls if call[0] == "stage_tree")
    assert stage_tree[1:] == ("pristine", [".git"])


def test_one_driver_exec_per_round_after_a_tmp_clear(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout))
    _run(layout, fake, monkeypatch, capsys)

    sequence = [call for call in fake.calls if call[0] in ("clear", "probe")]
    assert [call[0] for call in sequence] == ["clear", "probe", "clear", "probe"]
    probes = [call for call in sequence if call[0] == "probe"]
    assert probes[0][1] == [spec.spec_hash for spec in layout.specs[0]]
    assert probes[1][1] == [spec.spec_hash for spec in layout.specs[1]]
    for _, _hashes, staged_driver, target, pristine, moved, timeout in probes:
        assert staged_driver == STAGED_DRIVER
        assert pristine == STAGED_PRISTINE
        assert target.startswith("/logs/target-") and target.endswith("/executable")
        assert moved is True
        assert timeout == 1200
    assert probes[0][3] == probes[1][3]


def test_obs_restored_and_diff_report_written(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    (layout.workspace / ".pb" / "obs").mkdir()
    (layout.workspace / ".pb" / "obs" / "forged.md").write_text("forged\n")
    (layout.workspace / ".pb" / "gate").mkdir()
    (layout.workspace / ".pb" / "gate" / "stray.txt").write_text("stray\n")
    fake = FakeContainers(
        documents=[
            _document([(layout.specs[0][0], b"one\n"), (layout.specs[0][1], b"TWO\n")]),
            _same(layout)[1],
        ]
    )
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    obs_dir = layout.workspace / ".pb" / "obs"
    assert not (obs_dir / "forged.md").exists()
    expected = obs.render_observation_files(layout.references)
    assert expected
    for relative, content in expected.items():
        assert (obs_dir / relative).read_bytes() == content
    gate_dir = layout.workspace / ".pb" / "gate"
    assert sorted(os.listdir(gate_dir)) == ["diff-latest.md"]
    report = (gate_dir / "diff-latest.md").read_text()
    assert "mismatch" in report
    assert (layout.workspace / ".pb" / "notes").read_text() == "model notes\n"
    assert _evidence(layout, "0001")["observations_restore_changed"] is True


def test_mismatch_exits_1_with_counts(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(
        documents=[
            _document([(layout.specs[0][0], b"one\n"), (layout.specs[0][1], b"TWO\n")]),
            _same(layout)[1],
        ]
    )
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert result.stderr == ""
    values = result.kpi["values"]
    assert (values["tests_total"], values["tests_passed"], values["tests_failed"]) == (3.0, 2.0, 1.0)
    assert values["programbench_mismatched"] == 1.0
    assert "dev_verify_infrastructure_unavailable" not in values
    assert result.kpi["raw_output"].endswith(diff.VERDICT_LINES[Verdict.MISMATCH])


def test_no_probes_exits_1(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    unstable = [_spec(7)]
    batch = _reference((unstable[0], b"a\n", b"b\n"))
    path = layout.rounds_dir / "round-0003.json"
    path.write_bytes(batch.canonical_bytes())
    metadata = _metadata(layout)
    metadata[gate.GATE_METADATA_KEY]["reference_rounds"] = [
        {"round": 1, "path": str(path), "sha256": _sha(path.read_bytes())}
    ]
    fake = FakeContainers(documents=[_document([(unstable[0], b"a\n")])])
    result = _run(layout, fake, monkeypatch, capsys, metadata=metadata)

    assert result.returncode == 1
    assert result.stderr == ""
    assert result.kpi["values"]["programbench_excluded_nondeterministic"] == 1.0
    assert result.kpi["values"]["tests_total"] == 0.0
    assert result.kpi["raw_output"].endswith(diff.VERDICT_LINES[Verdict.NO_PROBES])
    assert not (layout.gate_root / "best").exists()


def test_build_failure_exits_1_without_probes(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(build_rc=2)
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert result.stderr == ""
    assert result.kpi["values"]["programbench_build_failed"] == 1.0
    assert "dev_verify_infrastructure_unavailable" not in result.kpi["values"]
    tail = result.kpi["raw_output"]
    assert tail.endswith(gate.BUILD_FAILED_LINE)
    assert "exited with 2" in tail and "warning: invented" in tail
    assert fake.kinds() == ["init_repository", "start", "build", "teardown"]
    report = (layout.workspace / ".pb" / "gate" / "diff-latest.md").read_text()
    assert "build_failed" in report
    assert _evidence(layout, "0001")["verdict"] == "build_failed"
    assert not (layout.gate_root / "best").exists()


def test_a_build_without_an_executable_exits_1(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(build_writes_executable=False)
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert "no ./executable" in result.kpi["raw_output"]
    assert result.stderr == ""
    assert "probe" not in fake.kinds()


def test_a_tree_without_compile_sh_exits_1_without_a_container(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    (layout.workspace / "compile.sh").unlink()
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert "compile.sh" in result.kpi["raw_output"]
    assert "start" not in fake.kinds()


def test_an_absolute_link_is_build_failed(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    os.symlink("/etc/passwd", layout.workspace / "escape")
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert result.stderr == ""
    assert result.kpi["values"]["programbench_build_failed"] == 1.0
    assert "symlink_absolute" in result.kpi["raw_output"]
    assert fake.calls == []
    assert not (layout.gate_root / "current").exists()


def test_an_infrastructure_build_rc_is_unavailable(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(build_rc=CONTAINMENT_UNUSABLE_RC)
    result = _run(layout, fake, monkeypatch, capsys)
    _assert_unavailable(result, gate.FLAG_CONTAINMENT)


# ---------- unavailable ----------


def test_driver_failure_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=[RuntimeError("driver exited 3")])
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_DRIVER)
    assert fake.kinds()[-1] == "teardown"
    assert _evidence(layout, "0001")["verdict"] == "unavailable"
    assert not (layout.gate_root / "best").exists()
    assert not (layout.gate_root / "current").exists()


def test_a_packaged_driver_with_another_hash_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    layout.driver_path.write_bytes(b"# another driver\n")
    fake = FakeContainers(documents=_same(layout))
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_DRIVER_HASH)
    assert fake.calls == []


def test_a_document_from_another_driver_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    other = _document(
        list(zip(layout.specs[0], [b"one\n", b"two\n"])), driver_sha="e" * 64
    )
    fake = FakeContainers(documents=[other])
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_DRIVER_HASH)


def test_a_staging_failure_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(stage_file_error=RuntimeError("stat said 1000 1000 755"))
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_STAGING)
    assert "probe" not in fake.kinds()
    assert fake.kinds()[-1] == "teardown"


def test_a_staged_path_outside_a_fresh_tmp_directory_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(staged_driver="/workspace/probe_driver.py")
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_STAGING)


@pytest.mark.parametrize(
    "document",
    [b"", b"not json", b"{}"],
    ids=["empty", "text", "object"],
)
def test_non_document_output_exits_2(tmp_path, monkeypatch, capsys, document):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=[document])
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_OUTPUT)


def test_two_documents_on_stdout_exit_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    first = _same(layout)[0]
    fake = FakeContainers(documents=[first + b"\n" + first])
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_OUTPUT)


def test_a_failed_tmp_clear_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout), clear_rc=1)
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_CONTAINMENT)
    assert "probe" not in fake.kinds()


def test_a_container_start_failure_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(start_error=RuntimeError("docker run failed"))
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_CONTAINER)
    assert "teardown" not in fake.kinds()


def test_a_reference_round_with_another_hash_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    metadata = _metadata(layout)
    metadata[gate.GATE_METADATA_KEY]["reference_rounds"][1]["sha256"] = "0" * 64
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, metadata=metadata)

    _assert_unavailable(result, gate.FLAG_INPUT)
    assert fake.calls == []


def test_a_changed_pristine_tree_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    metadata = _metadata(layout)
    (layout.pristine / "README").write_text("changed\n")
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, metadata=metadata)

    _assert_unavailable(result, gate.FLAG_INPUT)


def test_a_passed_deadline_exits_2(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout))
    result = _run(
        layout, fake, monkeypatch, capsys, metadata=_metadata(layout, deadline_monotonic=0.0)
    )

    _assert_unavailable(result, gate.FLAG_DEADLINE)
    assert "build" not in fake.kinds()


@pytest.mark.parametrize(
    "profile",
    [PROGRAMBENCH_REF_PROFILE, DEEPSWE_EXEC_PROFILE],
    ids=["reference-probe", "deepswe"],
)
def test_a_wrong_profile_is_refused(tmp_path, monkeypatch, capsys, profile):
    layout = _layout(tmp_path)
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, profile=profile)

    _assert_unavailable(result, gate.FLAG_CONFIGURATION)
    assert fake.calls == []
    assert not (layout.workspace / ".pb" / "gate").exists()


def test_a_wrong_destination_is_refused(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    metadata = _metadata(layout)
    metadata["workspace_destination"] = "/app"
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, metadata=metadata)

    _assert_unavailable(result, gate.FLAG_CONFIGURATION)
    assert fake.calls == []


@pytest.mark.parametrize(
    "text",
    ["", "[]", "{\"parameters\": []}", "not json"],
    ids=["empty", "list", "parameters", "text"],
)
def test_unusable_stdin_exits_2(tmp_path, monkeypatch, capsys, text):
    layout = _layout(tmp_path)
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, stdin_text=text)

    _assert_unavailable(result, gate.FLAG_PROTOCOL)
    assert fake.calls == []


def test_an_unknown_gate_input_key_is_refused(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    metadata = _metadata(layout, dev_verify_command="make check")
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, metadata=metadata)

    _assert_unavailable(result, gate.FLAG_PROTOCOL)
    assert fake.calls == []


# ---------- evidence and the best snapshot ----------


def test_evidence_is_written_under_the_leased_gate_directory(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout))
    _run(layout, fake, monkeypatch, capsys)

    directory = layout.gate_root / "evidence" / "0001"
    assert sorted(os.listdir(directory)) == [
        "build-output.txt",
        "candidate-round-0001.json",
        "candidate-round-0002.json",
        "outcome.json",
        "report.md",
        "tail.txt",
    ]
    record = _evidence(layout, "0001")
    assert record["schema"] == gate.GATE_EVIDENCE_SCHEMA
    assert record["verdict"] == "match" and record["returncode"] == 0
    assert record["counts"]["matched"] == 3
    batch = obs.batch_from_bytes((directory / "candidate-round-0001.json").read_bytes())
    assert batch.side == "candidate"
    assert not (layout.gate_root / "current").exists()


def _round_trip(
    layout: Layout,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    marker: str,
    mismatched: int | None,
) -> int:
    """One gate run; ``mismatched`` None is a build failure."""

    (layout.workspace / "main.c").write_text(f"/* {marker} */\n")
    if mismatched is None:
        fake = FakeContainers(build_rc=1)
    else:
        outs = [b"one\n", b"two\n"]
        for index in range(mismatched):
            outs[index] = b"wrong\n"
        fake = FakeContainers(
            documents=[
                _document(list(zip(layout.specs[0], outs))),
                _same(layout)[1],
            ]
        )
    return _run(layout, fake, monkeypatch, capsys).returncode


def _best_marker(layout: Layout) -> str:
    return (layout.gate_root / "best" / "main.c").read_text()


def test_the_best_snapshot_is_replaced_only_by_a_better_or_equal_verdict(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)

    assert _round_trip(layout, monkeypatch, capsys, marker="first", mismatched=2) == 1
    assert _best(layout)["seq"] == "0001" and _best(layout)["mismatched"] == 2
    assert "first" in _best_marker(layout)

    assert _round_trip(layout, monkeypatch, capsys, marker="tie", mismatched=2) == 1
    assert _best(layout)["seq"] == "0002"
    assert "tie" in _best_marker(layout)

    assert _round_trip(layout, monkeypatch, capsys, marker="worse", mismatched=None) == 1
    assert _best(layout)["seq"] == "0002"
    assert "tie" in _best_marker(layout)

    assert _round_trip(layout, monkeypatch, capsys, marker="better", mismatched=1) == 1
    assert _best(layout)["seq"] == "0004" and _best(layout)["mismatched"] == 1

    assert _round_trip(layout, monkeypatch, capsys, marker="match", mismatched=0) == 0
    best = _best(layout)
    assert best["seq"] == "0005" and best["verdict"] == "match"
    assert "match" in _best_marker(layout)

    assert _round_trip(layout, monkeypatch, capsys, marker="regress", mismatched=1) == 1
    assert _best(layout)["seq"] == "0005"
    assert "match" in _best_marker(layout)
    assert best["tree_digest"] == tree_module.tree_digest_nofollow(layout.gate_root / "best")
    assert sorted(os.listdir(layout.gate_root)) == ["best", "evidence"]
    assert not os.path.exists(layout.gate_root / "best" / "executable")


def test_an_unreadable_best_record_keeps_the_existing_snapshot(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    assert _round_trip(layout, monkeypatch, capsys, marker="match", mismatched=0) == 0
    (layout.gate_root / "evidence" / gate.BEST_RECORD_NAME).write_text("not a record\n")

    assert _round_trip(layout, monkeypatch, capsys, marker="later", mismatched=2) == 1
    assert "match" in _best_marker(layout)
    assert sorted(os.listdir(layout.gate_root)) == ["best", "evidence"]


def test_a_failed_snapshot_swap_keeps_the_previous_best_and_its_record(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    assert _round_trip(layout, monkeypatch, capsys, marker="first", mismatched=0) == 0
    record = _best(layout)
    real_digest = tree_module.tree_digest_nofollow

    def failing_digest(root: Path) -> str:
        if Path(root).name in ("src", "best"):
            raise OSError("invented disk failure")
        return real_digest(root)

    monkeypatch.setattr(gate.tree, "tree_digest_nofollow", failing_digest)
    assert _round_trip(layout, monkeypatch, capsys, marker="second", mismatched=0) == 2
    monkeypatch.setattr(gate.tree, "tree_digest_nofollow", real_digest)

    assert "first" in _best_marker(layout)
    assert _best(layout) == record
    assert record["tree_digest"] == tree_module.tree_digest_nofollow(layout.gate_root / "best")
    assert sorted(os.listdir(layout.gate_root)) == ["best", "evidence"]


def test_a_failed_rename_into_place_restores_the_previous_best(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    assert _round_trip(layout, monkeypatch, capsys, marker="first", mismatched=0) == 0
    record = _best(layout)
    real_rename = os.rename

    def failing_rename(source: Any, target: Any) -> None:
        if Path(source).name == "src" and Path(target) == layout.gate_root / "best":
            raise OSError("invented rename failure")
        real_rename(source, target)

    monkeypatch.setattr(gate.os, "rename", failing_rename)
    assert _round_trip(layout, monkeypatch, capsys, marker="second", mismatched=0) == 2
    monkeypatch.setattr(gate.os, "rename", real_rename)

    assert "first" in _best_marker(layout)
    assert _best(layout) == record
    assert sorted(os.listdir(layout.gate_root)) == ["best", "evidence"]


# ---------- contained exec outcomes and robustness ----------


def test_rc_127_from_compile_sh_is_build_failed(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(build_rc=127, build_stderr="./compile.sh: line 2: cc: command not found\n")
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert result.stderr == ""
    assert result.kpi["values"]["programbench_build_failed"] == 1.0
    assert "dev_verify_infrastructure_unavailable" not in result.kpi["values"]
    assert result.kpi["raw_output"].endswith(gate.BUILD_FAILED_LINE)
    assert "exited with 127" in result.kpi["raw_output"]


@pytest.mark.parametrize(
    "stderr",
    [
        "docker not on PATH: [Errno 2] No such file or directory: 'docker'",
        "cc is required to build the static exec supervisor",
        "cannot stage static exec supervisor: permission denied",
        "crucible supervisor: exec: No such file or directory",
    ],
    ids=["docker", "compiler", "staging", "supervisor-exec"],
)
def test_rc_127_with_a_containment_signature_is_unavailable(tmp_path, monkeypatch, capsys, stderr):
    layout = _layout(tmp_path)
    fake = FakeContainers(build_rc=127, build_stdout="", build_stderr=stderr)
    result = _run(layout, fake, monkeypatch, capsys)
    _assert_unavailable(result, gate.FLAG_CONTAINMENT)


def test_rc_124_without_an_execution_window_is_a_deadline_failure(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(
        build_rc=124, build_stdout="", build_stderr="contained command has no execution window"
    )
    result = _run(layout, fake, monkeypatch, capsys)
    _assert_unavailable(result, gate.FLAG_DEADLINE)


def test_rc_124_from_a_slow_build_is_build_failed(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(build_rc=124)
    result = _run(layout, fake, monkeypatch, capsys)

    assert result.returncode == 1
    assert "timed out" in result.kpi["raw_output"]


# ---------- a run that ends after the task deadline ----------

DEADLINE = 10_000.0


class _Clock:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


@dataclass
class LateContainers(FakeContainers):
    """Moves the clock past the task deadline during one chosen step."""

    clock: _Clock = field(default_factory=lambda: _Clock(0.0))
    late_step: str = ""
    late_at: int = 1
    late: bool = True
    arrivals: dict[str, int] = field(default_factory=dict)

    def _arrive(self, step: str) -> None:
        self.arrivals[step] = self.arrivals.get(step, 0) + 1
        if self.late and step == self.late_step and self.arrivals[step] == self.late_at:
            self.clock.value = DEADLINE + 0.5

    def exec(self, container_id: str, command: str, *, timeout: float) -> tuple[int, str, str]:
        answer = super().exec(container_id, command, timeout=timeout)
        self._arrive("build" if command == gate.BUILD_COMMAND else "clear")
        return answer

    def probe(self, container_id: str, spec_bytes: bytes, **kwargs: Any) -> bytes:
        self._arrive("probe")
        return super().probe(container_id, spec_bytes, **kwargs)


def _run_gate_at(layout: Layout, fake: LateContainers, *, start: float) -> gate.GateOutcome:
    fake.clock.value = start
    metadata = _metadata(layout, deadline_monotonic=DEADLINE)
    params = gate.parse_gate_input(
        {"role": "dev_verify", "deepswe_metadata": metadata}, PROGRAMBENCH_EXEC_PROFILE
    )
    return gate.run_gate(
        params, layout.workspace, profile=PROGRAMBENCH_EXEC_PROFILE, containers=fake, now=fake.clock
    )


def _assert_deadline_unavailable(layout: Layout, outcome: gate.GateOutcome, reason: str) -> None:
    assert outcome.verdict == "unavailable"
    assert outcome.flag == gate.FLAG_DEADLINE
    assert outcome.returncode == 2
    assert outcome.values["returncode"] == 2.0
    assert outcome.values["dev_verify_infrastructure_unavailable"] == 1.0
    assert outcome.values[gate.FLAG_DEADLINE] == 1.0
    # The reason the run ended is kept beside the deadline.
    assert reason in outcome.raw_output
    assert outcome.raw_output.endswith(gate.UNAVAILABLE_LINE)
    assert outcome.seq is not None
    record = _evidence(layout, outcome.seq)
    assert record["verdict"] == "unavailable" and record["unavailable_flag"] == gate.FLAG_DEADLINE
    report = (layout.gate_root / "evidence" / outcome.seq / "report.md").read_text()
    assert reason in report
    assert not (layout.gate_root / "best").exists()


def test_a_build_cut_at_the_cap_that_ends_after_the_deadline_is_a_deadline_stop(tmp_path):
    layout = _layout(tmp_path)
    fake = LateContainers(build_rc=124, late_step="build")

    # Slightly more than the build cap is left, so the build's timeout is the
    # cap itself, and the build ends just after the deadline.
    outcome = _run_gate_at(layout, fake, start=DEADLINE - 900.5)

    builds = [call for call in fake.calls if call[0] == "build"]
    assert builds and builds[0][-1] == 900
    _assert_deadline_unavailable(layout, outcome, "timed out")


def test_a_compile_error_reported_after_the_deadline_is_a_deadline_stop(tmp_path):
    layout = _layout(tmp_path)
    fake = LateContainers(build_rc=1, late_step="build")

    outcome = _run_gate_at(layout, fake, start=DEADLINE - 2_000.0)

    _assert_deadline_unavailable(layout, outcome, "exited with 1")


def test_a_tmp_clear_cut_after_the_deadline_is_a_deadline_stop(tmp_path):
    layout = _layout(tmp_path)
    fake = LateContainers(documents=_same(layout), clear_rc=124, late_step="clear")

    outcome = _run_gate_at(layout, fake, start=DEADLINE - 2_000.0)

    _assert_deadline_unavailable(layout, outcome, "clearing /tmp exited with 124")


def test_a_probe_that_fails_after_the_deadline_is_a_deadline_stop(tmp_path):
    layout = _layout(tmp_path)
    fake = LateContainers(documents=[RuntimeError("driver killed")], late_step="probe")

    outcome = _run_gate_at(layout, fake, start=DEADLINE - 2_000.0)

    _assert_deadline_unavailable(layout, outcome, "probe round 1")


@pytest.mark.parametrize(
    ("changes", "verdict", "flag"),
    [
        ({"build_rc": 124, "late_step": "build"}, "build_failed", None),
        ({"build_rc": 1, "late_step": "build"}, "build_failed", None),
        ({"clear_rc": 124, "late_step": "clear"}, "unavailable", gate.FLAG_CONTAINMENT),
        ({"documents": [RuntimeError("driver killed")], "late_step": "probe"}, "unavailable", gate.FLAG_DRIVER),
    ],
    ids=["build_timeout", "compile_error", "tmp_clear", "probe"],
)
def test_the_same_endings_before_the_deadline_keep_their_verdicts(tmp_path, changes, verdict, flag):
    layout = _layout(tmp_path)
    if "documents" not in changes:
        changes = {**changes, "documents": _same(layout)}
    fake = LateContainers(late=False, **changes)

    outcome = _run_gate_at(layout, fake, start=DEADLINE - 2_000.0)

    assert outcome.verdict == verdict
    assert outcome.flag == flag
    assert outcome.returncode == (1 if verdict == "build_failed" else 2)


def test_a_judged_verdict_after_the_deadline_is_unchanged(tmp_path):
    layout = _layout(tmp_path)
    # The last probe round returns after the deadline.
    fake = LateContainers(documents=_same(layout), late_step="probe", late_at=2)

    outcome = _run_gate_at(layout, fake, start=DEADLINE - 2_000.0)

    assert outcome.verdict == Verdict.MATCH.value
    assert outcome.returncode == 0
    assert (layout.gate_root / "best").is_dir()


def test_a_malformed_exec_answer_is_unavailable_with_evidence_and_no_copy(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    fake = FakeContainers(documents=_same(layout), malformed_clear=True)
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_CONTAINMENT)
    assert fake.kinds()[-1] == "teardown"
    assert _evidence(layout, "0001")["verdict"] == "unavailable"
    assert not (layout.gate_root / "current").exists()


def test_an_unexpected_error_still_writes_evidence_and_removes_the_copy(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)

    def broken(current: Path, profile: ContainerExecProfile) -> str:
        raise KeyError("invented")

    monkeypatch.setattr(gate, "_collect_executable", broken)
    fake = FakeContainers(documents=_same(layout))
    result = _run(layout, fake, monkeypatch, capsys)

    _assert_unavailable(result, gate.FLAG_HOST)
    assert fake.kinds()[-1] == "teardown"
    assert _evidence(layout, "0001")["verdict"] == "unavailable"
    assert not (layout.gate_root / "current").exists()
    assert (layout.workspace / ".pb" / "gate" / "diff-latest.md").exists()


def test_the_tmp_clear_removes_every_entry_the_container_user_owns():
    # Root-owned entries (the staged driver and pristine directories and the
    # contained exec's own helper directory) are kept; every entry of the
    # container user goes, whatever its name, after its directories are made
    # removable by their owner.
    assert gate.CLEAR_TMP_COMMAND == (
        "find /tmp -mindepth 1 -maxdepth 1 ! -user 0 -type d -exec chmod -R u+rwx {} + && "
        "find /tmp -mindepth 1 -maxdepth 1 ! -user 0 -exec rm -rf {} +"
    )
    assert "pb-*" not in gate.CLEAR_TMP_COMMAND


def test_the_build_lock_file_is_not_copied_into_the_build_tree(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    (layout.workspace / ".crucible_build.lock").write_text("")
    fake = FakeContainers(documents=_same(layout))
    _run(layout, fake, monkeypatch, capsys)

    build = next(call for call in fake.calls if call[0] == "build")
    assert build[1] == [".git", "compile.sh", "link", "main.c"]


def test_a_path_shaped_label_scope_is_accepted(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    scope = str(tmp_path / "specs dir" / "spec.yaml")
    fake = FakeContainers(documents=_same(layout))
    result = _run(layout, fake, monkeypatch, capsys, metadata=_metadata(layout, label_scope=scope))

    assert result.returncode == 0
    assert fake.calls[1][-1] == scope


@pytest.mark.parametrize(
    "scope",
    ["", "line\nbreak", "tab\there", "nul\x00byte", "\x7fdelete", "s" * 4097],
    ids=["empty", "newline", "tab", "nul", "delete", "too-long"],
)
def test_a_label_scope_with_control_characters_is_refused(tmp_path, monkeypatch, capsys, scope):
    layout = _layout(tmp_path)
    fake = FakeContainers()
    result = _run(layout, fake, monkeypatch, capsys, metadata=_metadata(layout, label_scope=scope))

    _assert_unavailable(result, gate.FLAG_PROTOCOL)
    assert fake.calls == []


# ---------- restore_gate_files ----------


def test_restore_gate_files_rewrites_and_reports_changes(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    assert gate.restore_gate_files(workspace, "report\n") is True
    assert gate.restore_gate_files(workspace, "report\n") is False
    target = workspace / ".pb" / "gate" / "diff-latest.md"
    outside = tmp_path / "outside.md"
    outside.write_text("keep\n")
    target.unlink()
    os.symlink(outside, target)
    (workspace / ".pb" / "gate" / "sub").mkdir()
    assert gate.restore_gate_files(workspace, "new\n") is True
    assert not target.is_symlink() and target.read_text() == "new\n"
    assert outside.read_text() == "keep\n"
    assert sorted(os.listdir(workspace / ".pb" / "gate")) == ["diff-latest.md"]


@pytest.mark.parametrize("which", [".pb", ".pb/gate"])
def test_restore_gate_files_refuses_a_linked_directory(tmp_path, which):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if which == ".pb/gate":
        (workspace / ".pb").mkdir()
    os.symlink(elsewhere, workspace / which)
    with pytest.raises(gate.GateFilesRefused):
        gate.restore_gate_files(workspace, "report\n")
    assert os.listdir(elsewhere) == []


def test_restore_gate_files_refuses_an_oversized_report(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    with pytest.raises(gate.GateFilesRefused):
        gate.restore_gate_files(workspace, "x" * (64 * 1024 + 1))


# ---------- reading the evidence back ----------


def test_the_copy_order_keeps_records_and_reports_before_batches(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    assert _round_trip(layout, monkeypatch, capsys, marker="first", mismatched=1) == 1
    assert _round_trip(layout, monkeypatch, capsys, marker="second", mismatched=None) == 1
    assert _round_trip(layout, monkeypatch, capsys, marker="third", mismatched=0) == 0
    evidence = layout.gate_root / "evidence"
    (evidence / "stray.txt").write_text("not the gate's\n")
    os.symlink("0001", evidence / "0009")

    order = gate.evidence_copy_order(evidence)

    kinds = [item.kind for item in order]
    assert kinds == sorted(
        kinds, key=["record", "report", "batch", "other"].index
    )
    assert order[0] == gate.EvidenceFile(gate.BEST_RECORD_NAME, gate.EVIDENCE_KIND_RECORD)
    reports = [item.relative for item in order if item.kind == gate.EVIDENCE_KIND_REPORT]
    assert reports[:4] == [f"0003/{name}" for name in gate.EVIDENCE_REPORT_NAMES]
    assert reports[-1] == "0001/build-output.txt"
    batches = [item.relative for item in order if item.kind == gate.EVIDENCE_KIND_BATCH]
    assert batches == [
        "0003/candidate-round-0001.json",
        "0003/candidate-round-0002.json",
        "0001/candidate-round-0001.json",
        "0001/candidate-round-0002.json",
    ]
    others = {item.relative for item in order if item.kind == gate.EVIDENCE_KIND_OTHER}
    assert others == {"0009", "stray.txt"}


def test_an_absent_evidence_directory_has_no_entries(tmp_path):
    assert gate.evidence_copy_order(tmp_path / "absent") == ()
    assert gate.evidence_summary(tmp_path / "absent") == {
        "runs": 0,
        "verdicts": {},
        "unreadable": [],
        "best": None,
    }


def test_the_summary_counts_verdicts_and_names_the_best_run(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    assert _round_trip(layout, monkeypatch, capsys, marker="first", mismatched=2) == 1
    assert _round_trip(layout, monkeypatch, capsys, marker="second", mismatched=None) == 1
    assert _round_trip(layout, monkeypatch, capsys, marker="third", mismatched=1) == 1
    evidence = layout.gate_root / "evidence"
    (evidence / "0002" / "outcome.json").write_text("{\"schema\": \"other\"}\n")

    summary = gate.evidence_summary(evidence)

    assert summary["runs"] == 3
    assert summary["verdicts"] == {"mismatch": 2}
    assert summary["unreadable"] == ["0002"]
    best = summary["best"]
    assert best is not None and best["seq"] == "0003" and best["mismatched"] == 1
    assert best == _best(layout)


def test_a_malformed_best_record_is_not_reported(tmp_path, monkeypatch, capsys):
    layout = _layout(tmp_path)
    assert _round_trip(layout, monkeypatch, capsys, marker="first", mismatched=0) == 0
    evidence = layout.gate_root / "evidence"
    (evidence / gate.BEST_RECORD_NAME).write_text("{\"seq\": \"0001\"}\n")

    assert gate.evidence_summary(evidence)["best"] is None
    assert gate.evidence_summary(evidence)["verdicts"] == {"match": 1}


def test_too_many_evidence_entries_are_refused(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    for index in range(4):
        (evidence / f"{index:04d}").mkdir()
    monkeypatch.setattr(gate, "MAX_EVIDENCE_ENTRIES", 3)
    with pytest.raises(OSError):
        gate.evidence_copy_order(evidence)


# ---------- the runner module ----------


def test_the_runner_module_passes_the_programbench_profile(monkeypatch):
    seen: list[tuple[Any, ...]] = []

    def fake_main(stdin: Any, stdout: Any, **kwargs: Any) -> int:
        seen.append((stdin, stdout, kwargs))
        return 7

    monkeypatch.setattr(gate, "main", fake_main)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    module = "crucible.products.programbench.runners.programbench_gate"
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(SystemExit) as exited:
        runpy.run_module(module, run_name="__main__")
    assert exited.value.code == 7
    assert len(seen) == 1
    stdin, stdout, kwargs = seen[0]
    assert stdin is sys.stdin and stdout is sys.stdout
    assert kwargs == {"profile": PROGRAMBENCH_EXEC_PROFILE}
    assert gate.GATE_RUNNER_MODULE == module
