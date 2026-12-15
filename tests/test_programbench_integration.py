# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""One ProgramBench task end to end with the real container modules.

``run_programbench_task`` runs for the arms ``dryrun`` and ``C`` with the real
``containers``, ``replay`` and ``gate`` modules, the real task-container
setup, the real records, ledger, archive and integrity checks, and real Git
on temporary checkouts. Only these are replaced:

- Docker: one scripted fake answers the command lines the real modules send
  (``create``, ``start``, ``cp``, ``exec``, ``inspect``, ``diff``,
  ``commit``, ``kill``, ``rm``, ``image inspect`` and the rest), through the
  injected runners, the task-container module's own runner and the contained
  exec. It keeps a small table of containers and images and never runs
  anything; probe results are driver documents it writes from the staged
  specs.
- The storage quota helper: a fake kernel backend behind the real
  ``DirectoryGrowthQuota``, in both helper behaviours (an ext4 project quota
  retires only once the leased root is gone; a tmpfs mount keeps the root
  busy until it is retired).
- The Architect call and its saga child: a fake writes a ``compile.sh`` and
  a source file into the authoring checkout and runs the real gate runner
  module on it, as the verification step would.
- The single implementer call of the arm ``C``: a fake writes the same
  candidate; the real settlement attestation then proves it.
- The explorer role: a scripted backend that proposes one probe spec.

Not covered here: the fake Architect builds the gate runner's BenchConfig
and chooses its working directory itself, so how the real Tier writes that
input and starts the runner, and the real saga child, are exercised only by
the live dry run (``test_programbench_dryrun_live.py``).

Clocks are injected and only move when a scenario moves them. Every task,
repository, commit and hash is invented; nothing waits on real time.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.runners import container_exec
from crucible.common.storage_quota import (
    KernelQuotaBackend,
    KernelQuotaLease,
    StorageQuotaBackendUnavailable,
    StorageQuotaCleanupError,
)
from crucible.common.task_deadline import TaskDeadlineSpec
from crucible.products.deepswe import instance_container
from crucible.products.deepswe.instance_container import InstanceContainerSetupError
from crucible.products.programbench import containers, gate, observations, replay
from crucible.products.programbench import eval as pb_eval
from crucible.products.programbench import probe_driver as driver
from crucible.products.programbench.dataset import ProgramBenchSelection, ProgramBenchTask
from crucible.products.programbench.observations import Observation, ObservationBatch
from crucible.products.programbench.probe_spec import ProbeSpec, parse_batch
from crucible.products.programbench.runners import programbench_gate
from crucible.workflows import _outcome
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _programbench_records as records
from crucible.workflows import _programbench_task as task_mod
from crucible.workflows import programbench as wf

pytestmark = pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or sys.platform == "win32" or shutil.which("git") is None,
    reason="needs POSIX descriptor-relative calls and git",
)

_LIMIT = 1_000
_DETAIL = 65_536
_LISTED = "c" * 64
_REVISION = "f" * 40
_REFERENCE_PROGRAM = b"the reference program\n"
_INIT_PID = "4242"
_PATH_LINE = "/usr/local/bin:/usr/bin:/bin"
_GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_DATE": "2001-01-01T00:00:00+0000",
    "GIT_COMMITTER_DATE": "2001-01-01T00:00:00+0000",
    "LC_ALL": "C",
}
_DOCS = {"README.md": "Widget documentation.\n", "docs/guide.md": "Options are listed here.\n"}


# ---------- the task ----------


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=upstream", "-c", "user.email=upstream",
         "-c", "commit.gpgsign=false", *arguments],
        env={**_GIT_ENV, "PATH": os.environ.get("PATH", os.defpath)},
        capture_output=True,
        timeout=60,
        check=True,
    )
    return completed.stdout.decode("ascii").strip()


def _upstream_checkout(root: Path) -> str:
    """The documentation tree the task image holds at ``/workspace``, as a
    Git checkout; returns its commit."""

    for name, text in _DOCS.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "upstream")
    return _git(root, "rev-parse", "HEAD")


# The upstream commit the task lists. A task image's ``/workspace`` is the
# benchmark's own commit of the documentation tree, never this one.
_LISTED_COMMIT = "abc1234" + "d" * 33


def _task(commit: str) -> ProgramBenchTask:
    return ProgramBenchTask(
        task_id=f"sampleorg0__widget0.{commit[:7]}",
        repository="SampleOrg0/Widget0",
        commit=commit,
        language="c",
        difficulty="easy",
        reference_hashes=(_LISTED,),
        task_yaml_sha256="0" * 64,
    )


def _scored(index: int) -> ProgramBenchTask:
    commit = f"{index:07x}" + "b" * 33
    return ProgramBenchTask(
        task_id=f"sampleorg{index}__gadget{index}.{commit[:7]}",
        repository=f"SampleOrg{index}/Gadget{index}",
        commit=commit,
        language="c",
        difficulty="easy",
        reference_hashes=(_LISTED,),
        task_yaml_sha256=f"{index:064x}",
    )


# ---------- driver documents ----------


def _run(stdout: bytes) -> observations.RunObservation:
    def stream(data: bytes) -> observations.StreamObservation:
        return observations.StreamObservation(
            len(data), hashlib.sha256(data).hexdigest(), False, data[:4096], data[:_DETAIL]
        )

    return observations.RunObservation("ran", None, 0, None, False, False, stream(stdout), stream(b""), ())


def _driver_document(
    specs: tuple[ProbeSpec, ...], *, repeats: int, driver_sha256: str, wrong: bool
) -> bytes:
    """The one document the probe driver prints for ``specs``."""

    items = []
    for spec in specs:
        word = "wrong" if wrong else "out"
        runs = tuple(_run(f"{word} {spec.spec_hash[:12]}\n".encode()) for _ in range(repeats))
        flag, differing = observations._differences(runs)
        items.append(Observation(spec, runs, flag, differing))
    side = "reference" if repeats == 2 else "candidate"
    batch = ObservationBatch(side, driver_sha256, _DETAIL, repeats, True, tuple(items))
    payload = batch.to_payload()
    payload.pop("side")
    payload["format"] = driver.RESULT_FORMAT
    payload["results"] = [
        {key: value for key, value in item.items() if key != "spec"}
        for item in payload.pop("observations")
    ]
    return driver.serialise_result(payload)


def _tar_member(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


# ---------- the scripted Docker ----------


@dataclass
class Scenario:
    """What the fake Docker and the fake Architect do differently."""

    candidate_marker: str = "correct"
    remove_build_script_after_gate: bool = False
    architect_seconds: float = 0.0
    replay_build_seconds: float = 0.0
    replay_without_build_script: bool = False
    replay_extra_diff: tuple[str, ...] = ()
    replay_remove_failures: int = 0
    extra_candidate_files: tuple[tuple[str, str], ...] = ()


@dataclass
class Clock:
    value: float = field(default_factory=time.monotonic)

    def __call__(self) -> float:
        return self.value


class FakeDocker:
    """Answers the Docker command lines of the real modules from a table of
    containers and images. Nothing runs."""

    def __init__(self, upstream: Path, clock: Clock, scenario: Scenario) -> None:
        self.upstream = upstream
        self.clock = clock
        self.scenario = scenario
        self.containers: dict[str, dict[str, Any]] = {}
        self.images: dict[str, dict[str, Any]] = {}
        self.calls: list[list[str]] = []
        self.labels_seen: list[dict[str, str]] = []
        self.environment_reads: list[str] = []
        self.reference = ""
        self.counter = 0
        self.handlers = {
            "pull": self._ok,
            "create": self._create,
            "start": self._start,
            "commit": self._commit,
            "rm": self._rm,
            "run": self._run,
            "cp": self._cp,
            "exec": self._exec,
            "diff": self._diff,
            "top": self._top,
            "kill": self._kill,
            "stop": self._stop,
            "ps": self._ps,
            "inspect": self._inspect_state,
            "container inspect": self._container_inspect,
            "image inspect": self._image_inspect,
            "image rm": self._image_rm,
        }

    # ----- entry points -----

    def __call__(self, argv: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[bytes]:
        return self.input(argv, b"", timeout=timeout)

    def input(
        self, argv: list[str], data: bytes, *, timeout: float | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(list(argv))
        key = " ".join(argv[:2]) if argv[0] in ("image", "container") else argv[0]
        rest = argv[2:] if argv[0] in ("image", "container") else argv[1:]
        answer = self.handlers[key](rest, data)
        code, out, err = answer if isinstance(answer, tuple) else (0, answer, "")
        return subprocess.CompletedProcess(argv, code, out.encode() if isinstance(out, str) else out, err.encode())

    def task_container_runner(
        self, args: list[str], *, step_name: str, timeout: int = 900
    ) -> subprocess.CompletedProcess[str]:
        """The task-container module's runner: text output, a non-zero exit
        raised as its setup error."""

        result = self(list(args), timeout=timeout)
        stdout, stderr = result.stdout.decode(), result.stderr.decode()
        if result.returncode != 0:
            raise InstanceContainerSetupError(
                f"deepswe_container[{step_name}]: docker exited rc={result.returncode}; stderr: {stderr}"
            )
        return subprocess.CompletedProcess(args, result.returncode, stdout, stderr)

    def contained(
        self, container_id: str, command: str, *, timeout: float, cleanup_timeout: float = 5.0,
        profile: Any = None,
    ) -> tuple[int, str, str]:
        """The contained exec: the gate's build and ``/tmp`` clear, and the
        probe driver."""

        self.calls.append(["contained-exec", container_id, command])
        box = self.containers[container_id]
        assert box["state"] == "running" and timeout > 0
        if command == gate.BUILD_COMMAND:
            workspace = self._host(box, "/workspace/compile.sh").parent
            source = (workspace / "src" / "main.c").read_bytes()
            (workspace / "executable").write_bytes(b"#candidate\n" + source)
            return 0, "built\n", ""
        if command == gate.CLEAR_TMP_COMMAND:
            return 0, "", ""
        assert command.startswith(f"rm -rf {containers.PROBE_SCRATCH_PATH} ")
        words = shlex.split(command)
        option = {words[index]: words[index + 1] for index in range(len(words) - 1)}
        specs = parse_batch(box["staged"][option["--specs"]], canonical=True)
        target = option["--target"]
        if target == containers.REF_TARGET_PATH:
            driver_sha256 = self.images[box["image"]]["driver_sha256"]
            wrong = False
        else:
            driver_sha256 = hashlib.sha256(box["staged"][option["-B"]]).hexdigest()
            wrong = b"WRONG" in self._host(box, target).read_bytes()
        document = _driver_document(
            specs, repeats=int(option["--repeats"]), driver_sha256=driver_sha256, wrong=wrong
        )
        return 0, document.decode("ascii"), ""

    # ----- helpers -----

    def _new(self, args: list[str], *, image: str, state: str) -> str:
        self.counter += 1
        container_id = f"{self.counter:064x}"
        labels = dict(
            args[index + 1].split("=", 1) for index, item in enumerate(args) if item == "--label"
        )
        mounts = [
            args[index + 1].rsplit(":", 2) for index, item in enumerate(args) if item == "-v"
        ]
        self.labels_seen.append(labels)
        self.containers[container_id] = {
            "phase": labels.get("io.crucible.phase"),
            "labels": labels,
            "image": image,
            "state": state,
            "mounts": [{"Type": "bind", "Source": s, "Destination": d, "RW": m == "rw"} for s, d, m in mounts],
            "staged": {},
            "members": [],
            "built": False,
            "driver": None,
        }
        return container_id

    def _host(self, box: dict[str, Any], path: str) -> Path:
        for mount in sorted(box["mounts"], key=lambda item: -len(item["Destination"])):
            destination = mount["Destination"]
            if path.startswith(destination + "/"):
                return Path(mount["Source"]) / path[len(destination) + 1 :]
        raise AssertionError(f"{path} is not on a bind mount")

    def running(self) -> list[str]:
        return [key for key, box in self.containers.items() if box["state"] == "running"]

    def phases(self) -> list[str]:
        return [str(box["phase"]) for box in self.containers.values()]

    @staticmethod
    def _ok(_args: list[str], _data: bytes) -> str:
        return ""

    # ----- handlers -----

    def _create(self, args: list[str], _data: bytes) -> str:
        image = args[args.index("--entrypoint") + 2] if "--entrypoint" in args else args[-1]
        return self._new(args, image=image, state="created")

    def _start(self, args: list[str], _data: bytes) -> str:
        box = self.containers[args[-1]]
        box["state"] = "exited" if "-a" in args else "running"
        return ""

    def _commit(self, args: list[str], _data: bytes) -> str:
        box = self.containers[args[-1]]
        image = "sha256:" + hashlib.sha256(args[-1].encode()).hexdigest()
        labels = dict(
            args[index + 1].removeprefix("LABEL ").split("=", 1)
            for index, item in enumerate(args)
            if item == "--change"
        )
        self.images[image] = {
            "labels": labels,
            "driver_sha256": hashlib.sha256(box["driver"]).hexdigest(),
        }
        return image + "\n"

    def _rm(self, args: list[str], _data: bytes) -> tuple[int, str, str] | str:
        box = self.containers.get(args[-1])
        if box is not None and box["phase"] == replay.PHASE_REPLAY and self.scenario.replay_remove_failures > 0:
            self.scenario.replay_remove_failures -= 1
            return 1, "", "Error response from daemon: removal of container failed"
        if self.containers.pop(args[-1], None) is None and "-f" not in args:
            return 1, "", f"Error: No such container: {args[-1]}"
        return ""

    def _run(self, args: list[str], _data: bytes) -> tuple[int, str, str] | str:
        if "-d" in args:
            return self._new(args, image=args[-2], state="running") + "\n"
        labels = dict(
            args[index + 1].split("=", 1) for index, item in enumerate(args) if item == "--label"
        )
        phase = labels["io.crucible.phase"]
        if phase == containers.PHASE_VERIFY:
            image = args[args.index("--entrypoint") + 2]
            lines = [
                "0 0 711", "0 0 111", "0 0 555", "0 0 444", "0 0 755",
                f"{hashlib.sha256(_REFERENCE_PROGRAM).hexdigest()}  {containers.REF_TARGET_PATH}",
                f"{self.images[image]['driver_sha256']}  {containers.REF_DRIVER_PATH}",
                "absent /workspace/executable",
                "absent /pb-driver.staged",
                "absent /opt/pb-pristine/executable",
            ]
            return "\n".join(lines) + "\n"
        assert phase == replay.PHASE_REPLAY_PATH
        return f"{_PATH_LINE}\n/usr/bin/cc\n/bin/sh\n"

    def _cp(self, args: list[str], data: bytes) -> tuple[int, str, str] | str | bytes:
        source, destination = args
        if source == "-":
            box = self.containers[destination.split(":", 1)[0]]
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                member = archive.extractfile(containers.DRIVER_STAGING_PATH.lstrip("/"))
                assert member is not None
                box["driver"] = member.read()
            return ""
        container_id, path = source.split(":", 1)
        box = self.containers[container_id]
        if path == f"{containers.REF_PRISTINE_PATH}/.":
            for name, text in _DOCS.items():
                (Path(destination) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(destination) / name).write_text(text)
            return ""
        if path == "/workspace/.":
            shutil.copytree(self.upstream, destination, symlinks=True, dirs_exist_ok=True)
            return ""
        assert destination == "-" and box["phase"] == replay.PHASE_REPLAY and box["built"]
        assert path == "/workspace/executable"
        return _tar_member("executable", b"the candidate's build\n")

    def _exec(self, args: list[str], data: bytes) -> tuple[int, str, str] | str:
        container_id = next(item for item in args if item in self.containers)
        box = self.containers[container_id]
        flag = next((item for item in ("-c", "-lc") if item in args), None)
        script = args[args.index(flag) + 1] if flag is not None else ""
        if script == containers.STAGE_FILE_SCRIPT:
            directory, name = args[-2], args[-1]
            box["staged"][f"{directory}/{name}"] = data
            return f"0 0 555\n0 0 444 {len(data)}\n"
        if script == containers.STAGE_TREE_SCRIPT:
            return "0 0 555\n"
        if "tar" in args:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                names = {name.removeprefix("./").rstrip("/") for name in archive.getnames()}
            box["members"] = sorted(name for name in names if name)
            return ""
        if script == replay._BUILD_SCRIPT:
            self.clock.value += self.scenario.replay_build_seconds
            box["built"] = True
            return "built\n"
        assert script in (replay._WIPE_SCRIPT, replay._PREPARE_SCRIPT)
        return ""

    def _diff(self, args: list[str], _data: bytes) -> str:
        box = self.containers[args[-1]]
        members = [m for m in box["members"] if not (self.scenario.replay_without_build_script and m == "compile.sh")]
        lines = ["C /workspace", *(f"A /workspace/{member}" for member in members)]
        if box["built"]:
            lines += ["A /workspace/executable", *self.scenario.replay_extra_diff]
        return "\n".join(lines) + "\n"

    def _top(self, _args: list[str], _data: bytes) -> str:
        return f"PID COMMAND\n{_INIT_PID} /bin/sleep infinity\n"

    def _kill(self, args: list[str], _data: bytes) -> str:
        self.containers[args[-1]]["state"] = "exited"
        return ""

    def _stop(self, args: list[str], _data: bytes) -> tuple[int, str, str] | str:
        box = self.containers.get(args[-1])
        if box is None:
            return 1, "", f"Error response from daemon: No such container: {args[-1]}"
        # Every running task container is started with --rm.
        del self.containers[args[-1]]
        return ""

    def _ps(self, args: list[str], _data: bytes) -> str:
        wanted = dict(
            args[index + 1].removeprefix("label=").split("=", 1)
            for index, item in enumerate(args)
            if item == "--filter"
        )
        every_state = "-a" in args
        return "".join(
            f"{key}\n"
            for key, box in self.containers.items()
            if (every_state or box["state"] == "running")
            and all(box["labels"].get(k) == v for k, v in wanted.items())
        )

    def _inspect_state(self, args: list[str], _data: bytes) -> tuple[int, str, str] | str:
        box = self.containers.get(args[-1])
        if box is None:
            return 1, "", f"Error: No such object: {args[-1]}"
        return "true\n" if box["state"] == "running" else "false\n"

    def _container_inspect(self, args: list[str], data: bytes) -> tuple[int, str, str] | str:
        box = self.containers[args[-1]]
        template = args[args.index("--format") + 1] if "--format" in args else args[args.index("-f") + 1]
        if template == "{{json .Mounts}}":
            return json.dumps(box["mounts"])
        if template == "{{.SizeRw}}":
            return "1024\n"
        if template == "{{.State.Pid}}":
            return f"{_INIT_PID}\n"
        assert template == "{{.State.Running}}"
        return "true\n" if box["state"] == "running" else "false\n"

    def _image_inspect(self, args: list[str], _data: bytes) -> str:
        template, image = args[1], args[2]
        if template == "{{json .RepoDigests}}":
            return json.dumps([self.reference])
        if template == "{{.Id}}":
            return image + "\n"
        if template == "{{json .Config.Env}}":
            # Read before ``docker run`` to fit a non-root runtime uid.
            self.environment_reads.append(image)
            return json.dumps(
                ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"]
            ) + "\n"
        assert template == "{{json .Id}}\n{{json .Config.Labels}}"
        return json.dumps(image) + "\n" + json.dumps(self.images[image]["labels"]) + "\n"

    def _image_rm(self, args: list[str], _data: bytes) -> str:
        self.images.pop(args[-1], None)
        return ""


# ---------- the storage quota helper ----------


class FakeQuotaHelper(KernelQuotaBackend):
    """An installed quota helper in one of its two behaviours. ``ext4``: the
    lease retires only when every leased path is gone. ``tmpfs``: the leased
    root is a mount point until the retire, which unmounts it."""

    def __init__(self, kind: str) -> None:
        super().__init__(("fake-quota-helper",))
        self.kind = kind
        self.paths: tuple[Path, ...] = ()
        self.mounted = False
        self.events: list[str] = []

    def reconcile(self) -> None:
        self.events.append("reconcile")

    def reserve(self, paths: tuple[Path, ...], *, limit_bytes: int) -> KernelQuotaLease:
        for path in paths:
            if any(Path(path).iterdir()):
                raise StorageQuotaBackendUnavailable("the leased root is not empty")
        self.events.append("reserve")
        self.paths = tuple(Path(path) for path in paths)
        self.mounted = self.kind == "tmpfs"
        return KernelQuotaLease(token="t" * 43)

    def release(self, lease: KernelQuotaLease) -> None:
        self.events.append("release")

    def retire(self, lease: KernelQuotaLease) -> None:
        self.events.append("retire")
        if self.kind == "ext4":
            if any(os.path.lexists(path) for path in self.paths):
                raise StorageQuotaCleanupError("a leased path still exists")
            return
        if any(os.listdir(path) for path in self.paths):
            raise StorageQuotaCleanupError("a process still holds the mount")
        self.mounted = False

    def is_mount_point(self, path: Any) -> bool:
        return self.mounted and Path(os.fspath(path)).resolve() in self.paths


# ---------- the harness ----------


class Harness:
    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, helper: str = "ext4", arm: str = "dryrun"
    ) -> None:
        self.arm = arm
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.scenario = Scenario()
        self.clock = Clock()
        self.upstream = tmp_path / "upstream"
        self.upstream.mkdir()
        self.image_head = _upstream_checkout(self.upstream)
        self.pool_log_dirs: list[Path] = []
        self.task = _task(_LISTED_COMMIT)
        self.key = records.task_key(self.task.task_id)
        self.spec_root = tmp_path / "spec"
        self.run_dir = self.spec_root / "runs" / "20260101T000000Z_programbench_0a1b2c3d"
        self.run_dir.mkdir(parents=True)
        self.evidence = records.task_evidence_dir(self.run_dir, self.key)
        self.leased = self.run_dir / "tasks" / self.key / "leased"
        selection = ProgramBenchSelection(
            development=self.task,
            scored=tuple(_scored(index) for index in range(1, 6)),
            excluded=(),
            tiers=("easy",),
            corpus_identity_sha256="a" * 64,
            identity_sha256="b" * 64,
        )
        records.create_ledger(self.spec_root, wf._open_or_create_corpus(self.spec_root), selection)
        self.docker = FakeDocker(self.upstream, self.clock, self.scenario)
        self.docker.reference = f"{self.task.image_repository}@sha256:{'a' * 64}"
        self.helper = FakeQuotaHelper(helper)
        self.gate_verdicts: list[str] = []
        self.architect_calls: list[dict[str, Any]] = []
        self.explorer_calls: list[Any] = []
        self.implement_calls: list[dict[str, Any]] = []
        self.args = argparse.Namespace(
            arm=arm,
            single_call=arm == "C",
            storage_limit_mb=64,
            cpus=2,
            memory_mb=1024,
            exploration_rounds=0 if arm == "C" else 1,
            tests_revision=_REVISION,
            lifecycle_out=tmp_path / "lifecycle.jsonl",
            rerun_reason=None,
            skip_disk_check=True,
            backend_config=None,
            backend_limit_mode=None,
            backend_limit_deadline_seconds=None,
            max_turns=5,
            planner_count=3,
            programbench_fingerprint_inputs=task_mod.FingerprintInputs(
                settings={"arm": arm},
                driver_sha256=hashlib.sha256(task_mod.driver_bytes()).hexdigest(),
                development_budget_digest="sha256:" + "3" * 64,
                pricing_identity=None,
                routing_fingerprint="sha256:" + "4" * 64,
                source_fingerprint="sha256:" + "6" * 64,
            ),
        )
        self.install()

    def install(self) -> None:
        mp = self.monkeypatch
        moment = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

        def utc_now() -> datetime:
            moment[0] += timedelta(seconds=1)
            return moment[0]

        mp.setattr(task_mod, "_monotonic", self.clock)
        mp.setattr(task_mod, "_utc_now", utc_now)
        # Docker: the injected runners, the task-container module's runner
        # and the contained exec all reach the same scripted fake.
        mp.setattr(containers, "default_run_docker", self.docker)
        mp.setattr(containers, "default_run_docker_input", self.docker.input)
        mp.setattr(instance_container, "_run_docker", self.docker.task_container_runner)
        mp.setattr(containers, "run_contained_docker_exec", self.docker.contained)
        mp.setattr(container_exec, "run_contained_docker_exec", self.docker.contained)
        # The storage quota helper.
        helper = self.helper
        mp.setattr(KernelQuotaBackend, "from_environment", classmethod(lambda cls: helper))
        real_rmdir = os.rmdir

        def rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
            if helper.is_mount_point(path):
                raise OSError(errno.EBUSY, "the leased root is a mount point", os.fspath(path))
            real_rmdir(path, *args, **kwargs)

        mp.setattr(os, "rmdir", rmdir)
        # The explorer role.
        answer = json.dumps([ProbeSpec.build(args=("--case=1",)).to_payload()])

        @contextlib.contextmanager
        def pool(args: Any, log_dir: Any, **kwargs: Any) -> Iterator[Any]:
            self.pool_log_dirs.append(Path(log_dir))

            def invoke(invocation: Any) -> Any:
                self.explorer_calls.append(invocation)
                return SimpleNamespace(
                    final_message=answer, usage=SimpleNamespace(cost_usd=0.0, output_tokens=10), error=None
                )

            yield SimpleNamespace(get=lambda role, **options: SimpleNamespace(invoke=invoke))

        mp.setattr(probes, "backend_pool", pool)
        mp.setattr(probes, "_explorer_toolset", lambda workspace: "read-only-tools")
        # The Architect call and its saga child.
        mp.setattr(cascade, "run_architect", self.architect)
        mp.setattr(cascade, "run_implement", self.implement)

        @contextlib.contextmanager
        def child_operation(*_args: Any, **_kwargs: Any) -> Iterator[None]:
            yield

        mp.setattr(_outcome, "child_operation", child_operation)
        mp.setattr(
            _outcome,
            "child_outcome",
            lambda *_args: SimpleNamespace(
                detail_status="architect_complete", terminal_class=SimpleNamespace(value="succeeded")
            ),
        )
        mp.setattr(_outcome, "child_run_dir", lambda *_args: self.tmp_path / "no-child-run")
        mp.setattr(records, "child_cost", lambda *_args: ({"total_usd": 0.5}, None, None))

    def architect(self, **kwargs: Any) -> int:
        """Write a candidate into the authoring checkout and run the gate on
        it as the verification step does: the registered runner module, its
        BenchConfig on stdin, the checkout as its working directory."""

        self.architect_calls.append(kwargs)
        workspace = Path(str(kwargs["cwd"]))
        self.write_candidate(workspace)
        config = json.dumps({"parameters": {**kwargs["extra_parameters"], "role": "dev_verify"}})
        previous, stdin = os.getcwd(), sys.stdin
        output = io.StringIO()
        try:
            os.chdir(workspace)
            sys.stdin = io.StringIO(config)
            with contextlib.redirect_stdout(output):
                returncode = programbench_gate.main()
        finally:
            sys.stdin = stdin
            os.chdir(previous)
        kpi = json.loads(output.getvalue())
        self.gate_verdicts.append(kpi["programbench_verdict"])
        if self.scenario.remove_build_script_after_gate:
            (workspace / "compile.sh").unlink()
        self.clock.value += self.scenario.architect_seconds
        return 0 if returncode == 0 else 1

    def write_candidate(self, workspace: Path) -> None:
        (workspace / "src").mkdir()
        (workspace / "src" / "main.c").write_text(
            f"/* {self.scenario.candidate_marker} */\nint main(void) {{ return 0; }}\n"
        )
        (workspace / "compile.sh").write_text("#!/bin/sh\nset -eu\ncc -O2 -o executable src/main.c\n")
        for name, text in self.scenario.extra_candidate_files:
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            (workspace / name).write_text(text)

    def implement(self, namespace: argparse.Namespace, **kwargs: Any) -> int:
        """The one implementer call of the single-call arm: writes the
        candidate into the authoring checkout; no gate runs."""

        self.implement_calls.append(kwargs)
        self.write_candidate(Path(str(kwargs["cwd"])))
        return 0

    def run(self) -> task_mod.TaskSummary:
        return task_mod.run_programbench_task(
            args=self.args,
            run_dir=self.run_dir,
            spec_root=self.spec_root,
            task=self.task,
            arm=self.arm,
            image_digest_pin=None,
            task_budget_usd=5.0,
            deadline_spec=TaskDeadlineSpec(limit_seconds=_LIMIT),
            prior_wall_seconds=0.0,
            exploration_allowed=self.arm != "C",
            run_docker=self.docker,
        )

    def ledger(self) -> Any:
        ledger, _digest = records.load_ledger(self.spec_root)
        return ledger

    def assert_clean(self, summary: task_mod.TaskSummary) -> None:
        assert self.docker.running() == []
        # Stopped containers count too: nothing of the task stays listed.
        assert self.docker.containers == {}, self.docker.containers
        assert self.docker.images == {}
        assert not os.path.lexists(self.leased)
        assert summary.cleanup_status == task_mod.CLEANUP_OK, summary.cleanup_errors
        assert self.helper.events[-1] == "retire"


@pytest.fixture()
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, monkeypatch)


# ---------- scenarios ----------


def test_the_explorer_pool_is_given_the_run_directory(harness: Harness) -> None:
    """The backend pool binds the routing to the provenance manifest of the
    directory it is given, so that directory must be the command's run
    directory: a per-task log directory holds no manifest, and the real pool
    refuses it (found by the live dry run)."""

    summary = harness.run()

    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    assert harness.pool_log_dirs == [harness.run_dir]


def test_the_image_checkout_is_not_at_the_commit_the_task_lists(harness: Harness) -> None:
    """The real task images hold the documentation as a commit of the
    benchmark's own, so the commit a task lists cannot pin the checkout: the
    image's digest and the derived image's id do. The task still runs, and
    nothing downstream is bound to either commit."""

    assert harness.image_head != harness.task.commit

    summary = harness.run()

    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    assert summary.base_commit not in (None, harness.image_head, harness.task.commit)
    harness.assert_clean(summary)


@pytest.mark.parametrize("helper", ["ext4", "tmpfs"])
def test_a_task_reaches_a_submitted_attempt_and_its_dispatch_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: str
) -> None:
    harness = Harness(tmp_path, monkeypatch, helper=helper)

    summary = harness.run()

    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    # The seed survey and one explored round ran on fresh reference
    # containers; the gate replayed both rounds against the candidate.
    phases = harness.docker.phases()
    assert phases.count(containers.PHASE_REFERENCE_PROBE) == 0  # each was stopped and removed
    assert len(harness.explorer_calls) == 1
    assert summary.exploration is not None and summary.exploration["rounds"][0]["outcome"] == "specs"
    assert harness.gate_verdicts == ["match"]
    (architect,) = harness.architect_calls
    metadata = architect["extra_parameters"]["deepswe_metadata"]
    assert metadata["task_id"] == harness.key
    assert [item["round"] for item in metadata[gate.GATE_METADATA_KEY]["reference_rounds"]] == [1, 2]
    # Every container of the task carries the task key, which is what the
    # clean-up kills by.
    key_label = canonical_fingerprint(harness.key).split(":", 1)[1]
    started = {labels["io.crucible.phase"]: labels for labels in harness.docker.labels_seen}
    assert set(started) == {
        containers.PHASE_DERIVE,
        containers.PHASE_EXPORT,
        "workspace-population",
        containers.PHASE_REFERENCE_PROBE,
        containers.PHASE_AUTHORING,
        replay.PHASE_REPLAY,
    }
    assert all(labels["io.crucible.task"] == key_label for labels in harness.docker.labels_seen)
    # Capture came from the workspace the authoring call left, and its
    # settlement bound exactly the two files written: the observation and
    # gate files under the excluded .pb are not part of the patch.
    assert summary.capture is not None and summary.capture["source"] == cascade.CAPTURE_SOURCE_WORKSPACE
    assert summary.capture["settlement"]["files_modified"] == 2
    assert summary.gate_rounds is not None and summary.gate_rounds["verdicts"] == {"match": 1}
    # The replay built the archive and passed every check.
    assert summary.integrity is not None and summary.integrity["held"] is False, summary.integrity
    assert summary.replay is not None and summary.replay["unavailable_step"] is None
    assert summary.replay["executable_sha256"] == hashlib.sha256(b"the candidate's build\n").hexdigest()
    # One attempt in the ledger, and its bundle.
    (entry,) = harness.ledger().entries_for(harness.task.task_id, "dryrun")
    assert summary.attempt_nonce == entry.attempt.nonce
    assert entry.attempt.image_digest == "sha256:" + "a" * 64
    dispatch = harness.evidence / records.DISPATCH_DIR_NAME
    archive = (dispatch / records.DISPATCH_ARCHIVE_NAME).read_bytes()
    assert hashlib.sha256(archive).hexdigest() == entry.attempt.archive_sha256
    assert json.loads((dispatch / records.DISPATCH_IMAGE_NAME).read_text()) == {
        "image_reference": harness.docker.reference
    }
    argv = json.loads((dispatch / records.DISPATCH_ARGV_NAME).read_text())
    assert argv[argv.index("--attempt-nonce") + 1] == entry.attempt.nonce
    # Storage: settled in the order the helper needs.
    settlement = summary.storage_settlement
    assert settlement is not None and settlement["status"] == task_mod.SETTLEMENT_SETTLED
    assert settlement["leased_root_is_mount_point"] is (helper == "tmpfs")
    assert harness.helper.events == ["reconcile", "reserve", "release", "retire"]
    harness.assert_clean(summary)


def test_a_replay_finding_holds_the_task(harness: Harness) -> None:
    # The build wrote a program named like the task's into a PATH directory.
    harness.scenario.replay_extra_diff = ("A /usr/local/bin/widget0",)

    summary = harness.run()

    assert summary.status == records.STATUS_INTEGRITY_HELD, (summary.error_step, summary.error)
    assert summary.integrity is not None
    assert {"diff.write_outside_allowed", "inventory.program_on_path"} <= set(summary.integrity["rules"])
    assert harness.ledger().hold_for(harness.task.task_id, "dryrun") is not None
    assert not harness.ledger().entries_for(harness.task.task_id, "dryrun")
    assert not (harness.evidence / records.DISPATCH_DIR_NAME).exists()
    harness.assert_clean(summary)


def test_a_gate_mismatch_is_captured_from_the_best_snapshot(harness: Harness) -> None:
    # The candidate answers differently; after the gate the authoring call
    # leaves a checkout without its build script, so only the gate's best
    # snapshot holds a whole candidate.
    harness.scenario.candidate_marker = "WRONG"
    harness.scenario.remove_build_script_after_gate = True

    summary = harness.run()

    assert harness.gate_verdicts == ["mismatch"]
    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    assert summary.cascade is not None and summary.cascade["returncode"] == 1
    capture = summary.capture
    assert capture is not None and capture["source"] == cascade.CAPTURE_SOURCE_GATE_BEST
    assert capture["gate_verdict"] == "mismatch" and capture["gate_seq"] == "0001"
    assert capture["mismatched"] is not None and capture["mismatched"] > 0
    assert summary.gate_rounds is not None and summary.gate_rounds["verdicts"] == {"mismatch": 1}
    assert summary.gate_rounds["best"] is not None and summary.gate_rounds["best"]["seq"] == "0001"
    assert len(harness.ledger().entries_for(harness.task.task_id, "dryrun")) == 1
    harness.assert_clean(summary)


def test_an_unavailable_replay_holds_the_task(harness: Harness) -> None:
    harness.scenario.replay_without_build_script = True

    summary = harness.run()

    assert summary.status == records.STATUS_INTEGRITY_HELD, (summary.error_step, summary.error)
    assert summary.replay is not None and summary.replay["unavailable_step"] == "pre_build_diff"
    assert summary.integrity is not None and "replay.unavailable" in summary.integrity["rules"]
    assert harness.ledger().hold_for(harness.task.task_id, "dryrun") is not None
    assert not (harness.evidence / records.DISPATCH_DIR_NAME).exists()
    harness.assert_clean(summary)


def test_a_deadline_that_ends_before_the_capture_issues_nothing(harness: Harness) -> None:
    harness.scenario.architect_seconds = _LIMIT + 10.0

    summary = harness.run()

    assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
    # Capture and the archive still ran as evidence; no replay did.
    assert summary.archive is not None and summary.archive["status"] == records.ARCHIVE_ARCHIVED
    assert replay.PHASE_REPLAY not in harness.docker.phases()
    assert not any(call[:1] == ["create"] and f"io.crucible.phase={replay.PHASE_REPLAY}" in call
                   for call in harness.docker.calls)
    ledger = harness.ledger()
    assert not ledger.entries_for(harness.task.task_id, "dryrun")
    assert ledger.hold_for(harness.task.task_id, "dryrun") is None
    assert summary.deadline_overrun_seconds > 0
    harness.assert_clean(summary)


def test_a_replay_that_ends_after_the_deadline_issues_and_records_the_overrun(harness: Harness) -> None:
    harness.scenario.replay_build_seconds = _LIMIT + 10.0

    summary = harness.run()

    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    assert summary.deadline_overrun_seconds >= 10.0
    assert summary.deadline is not None and summary.deadline["expired"] is None
    assert len(harness.ledger().entries_for(harness.task.task_id, "dryrun")) == 1
    assert (harness.evidence / records.DISPATCH_DIR_NAME / records.DISPATCH_ATTEMPT_NAME).is_file()
    harness.assert_clean(summary)


def test_the_task_container_adapter_passes_the_setup_without_a_type_check(harness: Harness) -> None:
    # The ProgramBench task adapter is not the DeepSWE instance type; the
    # task-container setup reads only its fields.
    task = containers.ProgramBenchContainerTask(
        task_id=harness.key, docker_image=harness.docker.reference, cpus=1, memory_mb=256, storage_mb=64
    )
    workspace = harness.tmp_path / "ws"
    (workspace / ".git").mkdir(parents=True)
    logs = harness.tmp_path / "logs"
    logs.mkdir()

    container_id = instance_container.start_authoring_container(
        task,  # type: ignore[arg-type]
        host_workspace=workspace,
        host_logs_dir=logs,
        workspace_destination="/workspace",
    )

    assert harness.docker.containers[container_id]["state"] == "running"
    assert any(call[:1] == ["pull"] for call in harness.docker.calls)
    run = next(call for call in harness.docker.calls if call[:2] == ["run", "-d"])
    assert f"{workspace.resolve()}:/workspace:rw" in run


def test_a_replay_container_whose_removal_failed_is_removed_at_clean_up(harness: Harness) -> None:
    # The replay's own final removal fails once: the stopped container is
    # still listed, so the replay is unavailable and the task held, and the
    # clean-up must find and remove it although it no longer runs.
    harness.scenario.replay_remove_failures = 1

    summary = harness.run()

    assert summary.status == records.STATUS_INTEGRITY_HELD, (summary.error_step, summary.error)
    assert summary.replay is not None and summary.replay["unavailable_step"] == "remove"
    assert any(call[:1] == ["ps"] and "-a" in call for call in harness.docker.calls)
    harness.assert_clean(summary)


def test_a_task_container_that_cannot_be_removed_fails_the_clean_up(harness: Harness) -> None:
    harness.scenario.replay_remove_failures = 10

    summary = harness.run()

    assert summary.result_status == records.STATUS_INTEGRITY_HELD, (summary.error_step, summary.error)
    assert summary.cleanup_status == task_mod.CLEANUP_FAILED
    assert any("could not be removed" in item for item in summary.cleanup_errors), summary.cleanup_errors
    assert harness.docker.phases() == [replay.PHASE_REPLAY]


def test_an_archive_refused_candidate_is_held_before_any_replay(harness: Harness) -> None:
    # Version-control metadata below the candidate tree: the archive builder
    # refuses it, the task is held, and nothing is replayed or dispatched.
    harness.scenario.extra_candidate_files = (("src/vendor/.git/HEAD", "ref: refs/heads/main\n"),)

    summary = harness.run()

    assert summary.status == records.STATUS_INTEGRITY_HELD, (summary.error_step, summary.error)
    assert summary.archive is not None and summary.archive["status"] == records.ARCHIVE_REFUSED
    assert summary.integrity is not None and "archive.git_metadata" in summary.integrity["rules"]
    hold = harness.ledger().hold_for(harness.task.task_id, "dryrun")
    assert hold is not None and hold.reason == pb_eval.HELD_REASON
    assert not harness.ledger().entries_for(harness.task.task_id, "dryrun")
    assert replay.PHASE_REPLAY not in [labels.get("io.crucible.phase") for labels in harness.docker.labels_seen]
    assert not (harness.evidence / records.DISPATCH_DIR_NAME).exists()
    harness.assert_clean(summary)


def test_the_single_call_arm_reaches_a_submitted_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arm C: no exploration, one implementer call, its own settlement proven
    # by the real attestation, then the real capture binds the same patch.
    harness = Harness(tmp_path, monkeypatch, arm="C")

    summary = harness.run()

    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    (call,) = harness.implement_calls
    assert Path(str(call["cwd"])) == harness.leased / "authoring"
    assert harness.architect_calls == [] and harness.explorer_calls == []
    assert summary.cascade is not None and summary.cascade["kind"] == "single_call"
    assert summary.cascade["settled"] is True
    assert summary.capture is not None and summary.capture["source"] == cascade.CAPTURE_SOURCE_WORKSPACE
    assert summary.capture["settlement"]["files_modified"] == 2
    (entry,) = harness.ledger().entries_for(harness.task.task_id, "C")
    assert summary.attempt_nonce == entry.attempt.nonce
    harness.assert_clean(summary)
