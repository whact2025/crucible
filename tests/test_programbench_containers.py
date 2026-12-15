# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.containers``.

No Docker daemon is used: every Docker command goes to a scripted fake that
records the argument list and answers with canned output, the task container
setup sees a fake ``subprocess.run``, and the contained exec is replaced by a
recorder. The one real program run here is the probe driver on the host
against a toy shell-script target, to obtain a genuine result document.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from crucible.common.benchmark_runtime import (
    _pid_start_token,
    canonical_fingerprint,
    label_args,
)
from crucible.common.runners import container_exec as containment
from crucible.products.deepswe import instance_container as ic
from crucible.products.programbench import containers
from crucible.products.programbench import probe_driver as driver
from crucible.products.programbench.observations import batch_from_driver_result
from crucible.products.programbench.probe_spec import ProbeSpec, serialise_batch
from crucible.products.programbench.tree import tree_digest_nofollow

_POSIX = os.name == "posix" and hasattr(os, "O_NOFOLLOW")
posix_only = pytest.mark.skipif(not _POSIX, reason="needs POSIX file and process features")

_SOURCE = "registry.invalid/pb-task@sha256:" + "a" * 64
_IMAGE_ID = "sha256:" + "b" * 64
_OTHER_ID = "sha256:" + "c" * 64
_SCOPE = "scope-one"
_TASK_KEY = "0123456789abcdef"
_DRIVER_BYTES = b"# a stand-in for the driver file\n"
_DRIVER_SHA = hashlib.sha256(_DRIVER_BYTES).hexdigest()
_REF_SHA = "d" * 64
_CANONICAL_ID = "e" * 64


def _hash(value: str) -> str:
    return canonical_fingerprint(value).split(":", 1)[1]


def _fixed_labels(*, scope: str, task_id: str, phase: str) -> dict[str, str]:
    return {
        "io.crucible.managed": "true",
        "io.crucible.scope": _hash(scope),
        "io.crucible.task": _hash(task_id),
        "io.crucible.phase": phase,
        "io.crucible.owner-host": "host-a",
        "io.crucible.owner-pid": "4242",
        "io.crucible.owner-start": "777",
        "io.crucible.started-ns": "1",
    }


@pytest.fixture(autouse=True)
def _deterministic_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(containers, "managed_container_labels", _fixed_labels)
    monkeypatch.delenv("CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK", raising=False)


def _labels(phase: str) -> dict[str, str]:
    return {**_fixed_labels(scope=_SCOPE, task_id=_TASK_KEY, phase=phase),
            "io.crucible.programbench": "1"}


Answer = Callable[[list[str], "bytes | None"], Any]


class _Docker:
    """A scripted Docker runner: ``answer(argv, data)`` returns
    ``(returncode, stdout)``, ``(returncode, stdout, stderr)`` or an
    exception to raise. Every call is recorded."""

    def __init__(self, answer: Answer) -> None:
        self.answer = answer
        self.calls: list[list[str]] = []
        self.inputs: list[bytes] = []
        self.timeouts: list[float | None] = []

    def _reply(self, argv: list[str], data: bytes | None) -> subprocess.CompletedProcess[bytes]:
        out = self.answer(list(argv), data)
        if isinstance(out, BaseException):
            raise out
        returncode, stdout, *rest = out
        stderr = rest[0] if rest else b""
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr=stderr)

    def __call__(
        self, argv: list[str], *, timeout: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(list(argv))
        self.timeouts.append(timeout)
        return self._reply(argv, None)

    def run_input(
        self, argv: list[str], data: bytes, *, timeout: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(list(argv))
        self.inputs.append(data)
        self.timeouts.append(timeout)
        return self._reply(argv, data)


def _identity(image_id: str = _IMAGE_ID, **changes: str) -> bytes:
    labels = {
        "io.crucible.programbench": "1",
        "io.crucible.programbench.recipe": containers.recipe_sha256(
            source_reference=_SOURCE, driver_sha256=_DRIVER_SHA,
        ),
        "io.crucible.programbench.source": _SOURCE,
        "org.example.base": "a value with spaces",
    }
    labels.update(changes)
    return (json.dumps(image_id) + "\n" + json.dumps(labels) + "\n").encode()


def _verify_lines() -> list[str]:
    return [
        "0 0 711",
        "0 0 111",
        "0 0 555",
        "0 0 444",
        "0 0 755",
        f"{_REF_SHA}  /opt/pb-ref/executable",
        f"{_DRIVER_SHA}  /opt/pb-driver/probe_driver.py",
        "absent /workspace/executable",
        "absent /pb-driver.staged",
        "absent /opt/pb-pristine/executable",
    ]


def _derive_answer(verify: list[str] | None = None, *, fail: str | None = None) -> Answer:
    lines = _verify_lines() if verify is None else verify

    def answer(argv: list[str], _data: bytes | None) -> Any:
        verb = argv[0] if argv[0] != "image" else " ".join(argv[:2])
        if verb == fail:
            return (1, b"", b"step failed")
        if verb == "create":
            return (0, b"cid-derive\n")
        if verb == "commit":
            return (0, (_IMAGE_ID + "\n").encode())
        if verb == "image inspect":
            return (0, (_IMAGE_ID + "\n").encode())
        if verb == "run":
            return (0, ("\n".join(lines) + "\n").encode())
        return (0, b"")

    return answer


def _derive(docker: _Docker) -> containers.DerivedReferenceImage:
    return containers.derive_reference_image(
        source_reference=_SOURCE,
        task_key=_TASK_KEY,
        scope=_SCOPE,
        driver_bytes=_DRIVER_BYTES,
        run_docker=docker,
        run_docker_input=docker.run_input,
    )


# ---------- the derived reference image ----------


def test_the_recipe_moves_the_reference_and_installs_the_staged_driver():
    recipe = containers.RECIPE
    assert recipe.startswith("set -eu; ")
    assert "mv /workspace/executable /opt/pb-ref/executable" in recipe
    assert "install -d -o 0 -g 0 -m 0711 /opt/pb-ref" in recipe
    assert "rm -rf /opt/pb-pristine/.git" in recipe
    assert (
        "install -o 0 -g 0 -m 0444 /pb-driver.staged /opt/pb-driver/probe_driver.py"
        in recipe
    )
    assert "rm -f /pb-driver.staged" in recipe
    assert containers.DRIVER_STAGING_PATH == "/pb-driver.staged"
    assert containers.REF_DRIVER_PATH == "/opt/pb-driver/probe_driver.py"
    assert containers.REF_TARGET_PATH == "/opt/pb-ref/executable"
    assert containers.REF_PRISTINE_PATH == "/opt/pb-pristine"


def test_derive_runs_the_golden_sequence_and_returns_the_measured_pin():
    docker = _Docker(_derive_answer())
    derived = _derive(docker)

    recipe = containers.recipe_sha256(source_reference=_SOURCE, driver_sha256=_DRIVER_SHA)
    create_name = _option(docker.calls[0], "--name")
    verify_name = _option(docker.calls[-1], "--name")
    assert re.fullmatch(r"crucible-programbench-[a-z0-9_.-]+-reference-derive-[0-9a-f]{12}", create_name)
    assert re.fullmatch(r"crucible-programbench-[a-z0-9_.-]+-reference-verify-[0-9a-f]{12}", verify_name)
    assert docker.calls == [
        [
            "create", "--name", create_name, *label_args(_labels("reference-derive")),
            "--network=none", "--user", "0:0",
            "--cpus", "2", "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "256",
            "--entrypoint", "/bin/sh", _SOURCE, "-c", containers.RECIPE,
        ],
        ["cp", "-", "cid-derive:/"],
        ["start", "-a", "cid-derive"],
        [
            "commit",
            "--change", "LABEL io.crucible.owner-host=host-a",
            "--change", "LABEL io.crucible.owner-pid=4242",
            "--change", "LABEL io.crucible.owner-start=777",
            "--change", "LABEL io.crucible.programbench=1",
            "--change", f"LABEL io.crucible.programbench.recipe={recipe}",
            "--change", f"LABEL io.crucible.programbench.source={_SOURCE}",
            "--change", f"LABEL io.crucible.scope={_hash(_SCOPE)}",
            "--change", f"LABEL io.crucible.task={_hash(_TASK_KEY)}",
            "cid-derive",
        ],
        ["image", "inspect", "--format", "{{.Id}}", _IMAGE_ID],
        ["rm", "-f", "cid-derive"],
        [
            "run", "--rm", "--name", verify_name, *label_args(_labels("reference-verify")),
            "--network=none", "--user", "0:0",
            "--cpus", "2", "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "256",
            "--entrypoint", "/bin/sh", _IMAGE_ID, "-c", containers.VERIFY_SCRIPT,
        ],
    ]
    # The driver travels as a one-member tar stream to /pb-driver.staged.
    assert len(docker.inputs) == 1
    with tarfile.open(fileobj=io.BytesIO(docker.inputs[0])) as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == ["pb-driver.staged"]
        assert members[0].isreg() and members[0].uid == 0 and members[0].mode == 0o400
        handle = archive.extractfile(members[0])
        assert handle is not None and handle.read() == _DRIVER_BYTES
    assert derived.source_reference == _SOURCE
    assert derived.image_id == _IMAGE_ID
    assert derived.recipe_sha256 == recipe
    assert derived.reference_sha256 == _REF_SHA
    assert derived.driver_sha256 == _DRIVER_SHA
    assert derived.pristine_digest == ""


def _option(argv: list[str], flag: str) -> str:
    assert argv.count(flag) == 1, argv
    return argv[argv.index(flag) + 1]


def test_each_derivation_throwaway_gets_its_own_name():
    first = _Docker(_derive_answer())
    second = _Docker(_derive_answer())
    _derive(first)
    _derive(second)
    assert _option(first.calls[0], "--name") != _option(second.calls[0], "--name")
    assert _option(first.calls[-1], "--name") != _option(second.calls[-1], "--name")


def test_a_timed_out_create_removes_the_named_container():
    def answer(argv: list[str], data: bytes | None) -> Any:
        if argv[0] == "create":
            return subprocess.TimeoutExpired(["docker", *argv], 600)
        return _derive_answer()(argv, data)

    docker = _Docker(answer)
    with pytest.raises(containers.ReferenceImageError, match="timed out"):
        _derive(docker)
    assert docker.calls[-1] == ["rm", "-f", _option(docker.calls[0], "--name")]


def test_a_timed_out_verify_run_removes_its_container_before_the_image():
    def answer(argv: list[str], data: bytes | None) -> Any:
        if argv[0] == "run":
            return subprocess.TimeoutExpired(["docker", *argv], 600)
        return _derive_answer()(argv, data)

    docker = _Docker(answer)
    with pytest.raises(containers.ReferenceImageError, match="timed out"):
        _derive(docker)
    verify_name = _option(next(call for call in docker.calls if call[0] == "run"), "--name")
    assert docker.calls[-2:] == [["rm", "-f", verify_name], ["image", "rm", _IMAGE_ID]]


def _replace(index: int, value: str) -> list[str]:
    lines = _verify_lines()
    lines[index] = value
    return lines


@pytest.mark.parametrize(
    ("verify", "message"),
    [
        (_replace(1, "0 0 755"), "mode 755"),
        (_replace(3, "0 0 644"), "mode 644"),
        (_replace(0, "1000 0 711"), "owner 1000:0"),
        (_replace(2, "0 1000 555"), "owner 0:1000"),
        (_replace(6, "f" * 64 + "  /opt/pb-driver/probe_driver.py"), "hash differs"),
        (_replace(5, "x  /opt/pb-ref/executable"), "unreadable hash"),
        (_replace(7, "present /workspace/executable"), "/workspace/executable is left"),
        (_replace(8, "present /pb-driver.staged"), "/pb-driver.staged is left"),
        (_replace(9, "present /opt/pb-pristine/executable"), "pristine/executable is left"),
        (_verify_lines()[:-1], "printed 9 lines"),
        (_verify_lines() + ["extra"], "printed 11 lines"),
    ],
)
def test_derive_refuses_and_removes_an_image_that_fails_verification(
    verify: list[str], message: str,
):
    docker = _Docker(_derive_answer(verify))
    with pytest.raises(containers.ReferenceImageError, match=message):
        _derive(docker)
    assert docker.calls[-1] == ["image", "rm", _IMAGE_ID]
    assert ["rm", "-f", "cid-derive"] in docker.calls


@pytest.mark.parametrize("step", ["create", "cp", "start", "commit", "image inspect", "rm", "run"])
def test_derive_stops_at_a_failing_step_and_cleans_up(step: str):
    docker = _Docker(_derive_answer(fail=step))
    with pytest.raises(containers.ReferenceImageError):
        _derive(docker)
    verbs = [call[0] for call in docker.calls]
    if step != "create":
        assert ["rm", "-f", "cid-derive"] in docker.calls
    if step in ("start", "cp", "create"):
        assert "commit" not in verbs
    if step in ("rm", "run", "image inspect"):
        assert docker.calls[-1] == ["image", "rm", _IMAGE_ID]


def test_derive_treats_a_timeout_as_a_failure():
    def answer(argv: list[str], data: bytes | None) -> Any:
        if argv[0] == "start":
            return subprocess.TimeoutExpired(["docker", *argv], 600)
        return _derive_answer()(argv, data)

    docker = _Docker(answer)
    with pytest.raises(containers.ReferenceImageError, match="timed out"):
        _derive(docker)
    assert docker.calls[-1] == ["rm", "-f", "cid-derive"]


@pytest.mark.parametrize(
    "source",
    ["registry.invalid/pb-task:tag", "repo@sha256:" + "a" * 63, " repo@sha256:" + "a" * 64],
)
def test_derive_refuses_an_unpinned_source_before_docker(source: str):
    docker = _Docker(_derive_answer())
    with pytest.raises(ValueError):
        containers.derive_reference_image(
            source_reference=source, task_key=_TASK_KEY, scope=_SCOPE,
            driver_bytes=_DRIVER_BYTES, run_docker=docker, run_docker_input=docker.run_input,
        )
    assert docker.calls == []


# ---------- the resolver ----------


def _pin(docker: _Docker, **changes: Any) -> containers.DerivedReferenceImage:
    fields: dict[str, Any] = {
        "source_reference": _SOURCE,
        "image_id": _IMAGE_ID,
        "recipe_sha256": containers.recipe_sha256(
            source_reference=_SOURCE, driver_sha256=_DRIVER_SHA,
        ),
        "reference_sha256": _REF_SHA,
        "driver_sha256": _DRIVER_SHA,
        "run_docker": docker,
    }
    fields.update(changes)
    return containers.DerivedReferenceImage(**fields)


def test_the_resolver_returns_the_id_of_an_unchanged_image():
    docker = _Docker(lambda _argv, _data: (0, _identity()))
    assert _pin(docker).resolver(_IMAGE_ID) == _IMAGE_ID
    assert docker.calls == [[
        "image", "inspect", "--format", "{{json .Id}}\n{{json .Config.Labels}}", _IMAGE_ID,
    ]]


def test_the_resolver_refuses_another_image_without_asking_docker():
    docker = _Docker(lambda _argv, _data: (0, _identity()))
    with pytest.raises(containers.ReferenceImageError):
        _pin(docker).resolver(_OTHER_ID)
    with pytest.raises(containers.ReferenceImageError):
        _pin(docker).resolver(_SOURCE)
    assert docker.calls == []


@pytest.mark.parametrize(
    "answer",
    [
        (0, _identity(_OTHER_ID)),
        (0, _identity(**{"io.crucible.programbench.recipe": "0" * 64})),
        (0, _identity(**{"io.crucible.programbench.source": "other@sha256:" + "a" * 64})),
        (0, _identity(**{"io.crucible.programbench": "0"})),
        (0, b"not json\n{}"),
        (0, b""),
        (1, b"", b"Error: No such image"),
    ],
)
def test_the_resolver_refuses_a_changed_or_missing_image(answer: Any):
    docker = _Docker(lambda _argv, _data: answer)
    with pytest.raises(containers.ReferenceImageError):
        _pin(docker).resolver(_IMAGE_ID)


def test_the_pin_compares_without_its_runner():
    first = _pin(_Docker(lambda _argv, _data: (0, b"")))
    second = _pin(_Docker(lambda _argv, _data: (0, b"")))
    assert first == second
    assert "run_docker" not in repr(first)


# ---------- the reference-probe and gate containers ----------


class _FakeSubprocess:
    """Stands in for ``subprocess.run`` under the task container setup."""

    def __init__(self, real_run: Any) -> None:
        self.real_run = real_run
        self.calls: list[list[str]] = []

    def __call__(self, args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        argv = [str(argument) for argument in args]
        if argv[:1] != ["docker"]:
            return self.real_run(args, **kwargs)
        self.calls.append(argv)
        stdout = ""
        if argv[1] == "run":
            stdout = "cid-1\n"
        elif argv[1] == "inspect":
            stdout = "true\n"
        elif argv[1] == "image":
            # A container that runs as a non-root uid is fitted to it from
            # the image's environment, read locally before ``docker run``.
            assert argv[2:5] == ["inspect", "--format", "{{json .Config.Env}}"], argv
            stdout = json.dumps(["PATH=/usr/local/bin:/usr/bin:/bin"]) + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def _run_arguments(fake: _FakeSubprocess) -> list[str]:
    """The one ``docker run`` call, without ``docker``."""

    (run,) = [call for call in fake.calls if call[1] == "run"]
    return run[1:]


def _image_reads(image: str) -> list[list[str]]:
    """The image read a non-root runtime uid causes; none for root."""

    if os.getuid() == 0:
        return []
    return [["docker", "image", "inspect", "--format", "{{json .Config.Env}}", image]]


def _task() -> containers.ProgramBenchContainerTask:
    return containers.ProgramBenchContainerTask(
        task_id=_TASK_KEY,
        docker_image=_SOURCE,
        cpus=2,
        memory_mb=8192,
        storage_mb=20480,
    )


def _host_workspace(tmp_path: Path, name: str) -> Path:
    workspace = (tmp_path / name / "ws").resolve()
    (workspace / ".git").mkdir(parents=True)
    return workspace


def _options(run_args: list[str], flag: str) -> list[str]:
    return [run_args[index + 1] for index, value in enumerate(run_args[:-1]) if value == flag]


def _inspect_from_run(run_args: list[str]) -> str:
    """The ``docker inspect`` a daemon would report for these run arguments
    (the user is fixed to a non-root id, as on a host with an ordinary
    account)."""

    labels = dict(option.split("=", 1) for option in _options(run_args, "--label"))
    mounts = []
    for volume in _options(run_args, "-v"):
        source, destination, mode = volume.rsplit(":", 2)
        mounts.append({"Destination": destination, "Source": source,
                       "RW": mode == "rw", "Type": "bind"})
    (tmpfs,) = _options(run_args, "--tmpfs")
    tmp_path, tmp_options = tmpfs.split(":", 1)
    (pids,) = _options(run_args, "--pids-limit")
    (network,) = [value for value in run_args if value.startswith("--network=")]
    caps = sorted("CAP_" + value for value in _options(run_args, "--cap-add"))
    return json.dumps([{
        "Id": _CANONICAL_ID,
        "State": {"Running": True},
        "Config": {
            "User": "1000:1000",
            "Entrypoint": _options(run_args, "--entrypoint"),
            "Cmd": [run_args[-1]],
            "Labels": labels,
            "Env": _options(run_args, "--env"),
        },
        "HostConfig": {
            "CapDrop": _options(run_args, "--cap-drop"),
            "CapAdd": caps,
            "SecurityOpt": _options(run_args, "--security-opt"),
            "NetworkMode": network.split("=", 1)[1],
            "ReadonlyRootfs": "--read-only" in run_args,
            "Privileged": False,
            "PidMode": "",
            "IpcMode": "private",
            "UTSMode": "",
            "UsernsMode": "",
            "CgroupnsMode": "private",
            "Devices": [],
            "DeviceRequests": None,
            "PidsLimit": int(pids),
            "Tmpfs": {tmp_path: tmp_options},
        },
        "Mounts": mounts,
    }])


def _validate(monkeypatch: pytest.MonkeyPatch, payload: str, profile: Any) -> Any:
    monkeypatch.setattr(
        containment,
        "_run_docker",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, stdout=payload, stderr=""),
    )
    return containment._validate_source_container(
        "cid-1", deadline=time.monotonic() + 5, profile=profile,
    )


def _no_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("no registry use is expected")

    monkeypatch.setattr(ic, "pull_image", refuse)
    monkeypatch.setattr(ic, "resolve_immutable_image", refuse)


def test_the_reference_probe_container_has_the_reference_profile_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _no_registry(monkeypatch)
    resolver_docker = _Docker(lambda _argv, _data: (0, _identity()))
    derived = _pin(resolver_docker)
    workspace = _host_workspace(tmp_path, "probe-ref")
    registered: list[str] = []
    fake = _FakeSubprocess(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    container_id = containers.start_reference_probe_container(
        derived=derived, task=_task(), host_workspace=workspace,
        scope=_SCOPE, register_container=registered.append,
    )
    monkeypatch.setattr(subprocess, "run", fake.real_run)

    assert container_id == "cid-1"
    assert registered == ["cid-1"]
    # The derived pin was checked once and no pull happened.
    assert len(resolver_docker.calls) == 1
    # The only image read is of the resolved local id, never of a registry
    # name, and it comes before the run.
    reads = _image_reads(_IMAGE_ID)
    assert fake.calls[:len(reads)] == reads
    assert [call[1] for call in fake.calls[len(reads):]] == ["run", "inspect"]
    run_args = _run_arguments(fake)
    assert run_args[-2:] == [_IMAGE_ID, "infinity"]
    labels = dict(option.split("=", 1) for option in _options(run_args, "--label"))
    assert labels["io.crucible.phase"] == "reference-probe"
    assert labels["io.crucible.programbench"] == "1"
    assert labels["io.crucible.task"] == _hash(_TASK_KEY)
    assert labels["io.crucible.image-digest"] == _IMAGE_ID
    assert _options(run_args, "-v") == [
        f"{workspace}:/workspace:rw",
        f"{workspace}/.git:/workspace/.git:ro",
    ]
    assert _options(run_args, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    assert "--network=none" in run_args and "--read-only" in run_args

    payload = _inspect_from_run(run_args)
    assert _validate(monkeypatch, payload, containment.PROGRAMBENCH_REF_PROFILE) == (
        1000, 1000, _CANONICAL_ID, workspace, None,
    )
    for profile in (containment.PROGRAMBENCH_EXEC_PROFILE, containment.DEEPSWE_EXEC_PROFILE):
        with pytest.raises(containment.ExecContainmentError):
            _validate(monkeypatch, payload, profile)


def test_the_reference_probe_container_is_not_started_for_a_changed_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _no_registry(monkeypatch)
    derived = _pin(_Docker(lambda _argv, _data: (0, _identity(_OTHER_ID))))
    fake = _FakeSubprocess(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ic.InstanceContainerSetupError):
        containers.start_reference_probe_container(
            derived=derived, task=_task(),
            host_workspace=_host_workspace(tmp_path, "probe-ref"),
            scope=_SCOPE, register_container=None,
        )
    monkeypatch.setattr(subprocess, "run", fake.real_run)
    assert fake.calls == []


def test_the_gate_container_has_the_authoring_profile_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    pulled: list[str] = []

    def pull(image: str) -> str:
        pulled.append(image)
        return image

    monkeypatch.setattr(ic, "pull_image", pull)
    workspace = _host_workspace(tmp_path, "gate")
    logs = (tmp_path / "gate" / "logs").resolve()
    fake = _FakeSubprocess(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    container_id = containers.start_gate_container(
        task=_task(), host_workspace=workspace, host_logs_dir=logs,
        scope=_SCOPE, register_container=None,
    )
    monkeypatch.setattr(subprocess, "run", fake.real_run)

    assert container_id == "cid-1"
    assert pulled == [_SOURCE]
    reads = _image_reads(_SOURCE)
    assert fake.calls[:len(reads)] == reads
    run_args = _run_arguments(fake)
    assert run_args[-2:] == [_SOURCE, "infinity"]
    labels = dict(option.split("=", 1) for option in _options(run_args, "--label"))
    assert labels["io.crucible.phase"] == "authoring"
    assert labels["io.crucible.programbench"] == "1"
    assert _options(run_args, "-v") == [
        f"{logs}:/logs:rw",
        f"{workspace}:/workspace:rw",
        f"{workspace}/.git:/workspace/.git:ro",
    ]
    payload = _inspect_from_run(run_args)
    assert _validate(monkeypatch, payload, containment.PROGRAMBENCH_EXEC_PROFILE) == (
        1000, 1000, _CANONICAL_ID, workspace, logs,
    )
    with pytest.raises(containment.ExecContainmentError):
        _validate(monkeypatch, payload, containment.PROGRAMBENCH_REF_PROFILE)


# ---------- root staging ----------


def _staging_answer(stdout: bytes, returncode: int = 0) -> Answer:
    return lambda _argv, _data: (returncode, stdout)


def test_stage_root_file_writes_into_a_fresh_random_directory():
    docker = _Docker(_staging_answer(b"0 0 555\n0 0 444 5\n"))
    first = containers.stage_root_file("cid-1", b"hello", name="specs.json",
                                       run_docker_input=docker.run_input)
    second = containers.stage_root_file("cid-1", b"hello", name="specs.json",
                                        run_docker_input=docker.run_input)

    directory, name = first.rsplit("/", 1)
    assert name == "specs.json"
    assert len(directory) == len("/tmp/pb-") + 32 and directory.startswith("/tmp/pb-")
    int(directory[len("/tmp/pb-"):], 16)
    assert second != first
    assert docker.calls[0] == [
        "exec", "-i", "-u", "0", "cid-1",
        "/bin/sh", "-c", containers.STAGE_FILE_SCRIPT, "sh", directory, "specs.json",
    ]
    assert docker.inputs == [b"hello", b"hello"]
    script = containers.STAGE_FILE_SCRIPT
    assert script.startswith("set -eu;")
    assert 'mkdir "$1";' in script and "mkdir -p" not in script
    # The directory becomes read-only only after the file is in place.
    assert script.index('mv "$1/$2.part" "$1/$2"') < script.index('chmod 0555 "$1"')


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (0, b"1000 0 555\n0 0 444 5\n"),
        (0, b"0 0 755\n0 0 444 5\n"),
        (0, b"0 0 555\n0 1000 444 5\n"),
        (0, b"0 0 555\n0 0 644 5\n"),
        (0, b"0 0 555\n0 0 444 4\n"),
        (0, b"0 0 555\n"),
        (0, b""),
        (1, b"0 0 555\n0 0 444 5\n"),
    ],
)
def test_stage_root_file_refuses_any_other_owner_mode_or_exit(returncode: int, stdout: bytes):
    docker = _Docker(_staging_answer(stdout, returncode))
    with pytest.raises(containers.ProbeBatchUnavailable):
        containers.stage_root_file("cid-1", b"hello", name="specs.json",
                                   run_docker_input=docker.run_input)


def test_stage_root_file_treats_a_timeout_as_unavailable():
    docker = _Docker(lambda argv, _data: subprocess.TimeoutExpired(argv, 60))
    with pytest.raises(containers.ProbeBatchUnavailable):
        containers.stage_root_file("cid-1", b"x", name="probe_driver.py",
                                   run_docker_input=docker.run_input)


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "-x", "a b"])
def test_stage_root_file_refuses_an_unsafe_name_before_docker(name: str):
    docker = _Docker(_staging_answer(b""))
    with pytest.raises(ValueError):
        containers.stage_root_file("cid-1", b"x", name=name, run_docker_input=docker.run_input)
    assert docker.calls == []


@posix_only
def test_stage_root_tree_streams_a_root_owned_tar(tmp_path: Path):
    source = tmp_path / "pristine"
    (source / "doc").mkdir(parents=True)
    (source / "doc" / "a.txt").write_bytes(b"alpha")
    (source / "run.sh").write_bytes(b"#!/bin/sh\n")
    (source / "run.sh").chmod(0o555)
    (source / "link").symlink_to("doc/a.txt")
    docker = _Docker(_staging_answer(b"0 0 555\n"))
    directory = containers.stage_root_tree("cid-1", source, run_docker_input=docker.run_input)

    assert directory.startswith("/tmp/pb-") and len(directory) == len("/tmp/pb-") + 32
    assert docker.calls == [[
        "exec", "-i", "-u", "0", "cid-1",
        "/bin/sh", "-c", containers.STAGE_TREE_SCRIPT, "sh", directory,
    ]]
    assert 'mkdir "$1";' in containers.STAGE_TREE_SCRIPT
    assert "mkdir -p" not in containers.STAGE_TREE_SCRIPT
    with tarfile.open(fileobj=io.BytesIO(docker.inputs[0])) as archive:
        members = {member.name: member for member in archive.getmembers()}
    assert set(members) == {"doc", "doc/a.txt", "run.sh", "link"}
    assert all(member.uid == 0 and member.gid == 0 for member in members.values())
    assert members["link"].issym() and members["link"].linkname == "doc/a.txt"
    assert members["run.sh"].mode == 0o755 and members["doc/a.txt"].mode == 0o644


@posix_only
def test_stage_root_tree_refuses_a_wrong_stat_and_special_files(tmp_path: Path):
    source = tmp_path / "pristine"
    source.mkdir()
    (source / "a").write_bytes(b"a")
    docker = _Docker(_staging_answer(b"0 0 755\n"))
    with pytest.raises(containers.ProbeBatchUnavailable):
        containers.stage_root_tree("cid-1", source, run_docker_input=docker.run_input)

    os.mkfifo(source / "fifo")
    docker = _Docker(_staging_answer(b"0 0 555\n"))
    with pytest.raises(containers.ProbeBatchUnavailable, match="special file"):
        containers.stage_root_tree("cid-1", source, run_docker_input=docker.run_input)
    os.unlink(source / "fifo")
    os.link(source / "a", source / "b")
    with pytest.raises(containers.ProbeBatchUnavailable, match="hard link"):
        containers.stage_root_tree("cid-1", source, run_docker_input=docker.run_input)
    assert docker.calls == []


# ---------- the probe batch ----------


_SPECS = (ProbeSpec(args=("one",)), ProbeSpec(args=("two",)))


@pytest.fixture(scope="module")
def driver_document(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """A genuine result document: the driver run on the host against a toy
    target, as the container would run it."""

    if not _POSIX:
        pytest.skip("needs POSIX process features")
    root = tmp_path_factory.mktemp("driver")
    target = root / "ref" / "executable"
    target.parent.mkdir()
    target.write_text('#!/bin/sh\necho "$@"\n', encoding="ascii")
    target.chmod(0o755)
    pristine = root / "pristine"
    pristine.mkdir()
    (pristine / "README").write_bytes(b"docs\n")
    scratch = root / "scratch"
    scratch.mkdir(mode=0o700)
    document = driver.run_batch(
        target=str(target),
        pristine=str(pristine),
        scratch_root=str(scratch),
        specs=driver.load_wire_batch(serialise_batch(_SPECS)),
        repeats=1,
        link_target=True,
    )
    return driver.serialise_result(document)


def _mounts(git_rw: bool = False, git_source: str = "/host/ws/.git") -> bytes:
    mounts = [
        {"Destination": "/workspace", "Source": "/host/ws", "RW": True, "Type": "bind"},
        {"Destination": "/workspace/.git", "Source": git_source, "RW": git_rw, "Type": "bind"},
    ]
    return json.dumps(mounts).encode()


class _Contained:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[str, str, float, Any]] = []

    def __call__(
        self, container_id: str, command: str, *, timeout: float, profile: Any,
    ) -> tuple[int, str, str]:
        self.calls.append((container_id, command, timeout, profile))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result  # type: ignore[no-any-return]


def _batch_docker(*, mounts: bytes | None = None, stage: bytes | None = None) -> _Docker:
    spec_bytes = serialise_batch(_SPECS)

    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[:2] == ["container", "inspect"]:
            return (0, _mounts() if mounts is None else mounts)
        if argv[0] == "exec":
            default = f"0 0 555\n0 0 444 {len(spec_bytes)}\n".encode()
            return (0, default if stage is None else stage)
        return (1, b"", b"unexpected")

    return _Docker(answer)


def _run_batch(
    monkeypatch: pytest.MonkeyPatch,
    docker: _Docker,
    contained: _Contained,
    *,
    profile: Any = containment.PROGRAMBENCH_REF_PROFILE,
    spec_bytes: bytes | None = None,
    repeats: int = 1,
) -> bytes:
    monkeypatch.setattr(containers, "run_contained_docker_exec", contained)
    return containers.run_probe_batch(
        "cid-1",
        serialise_batch(_SPECS) if spec_bytes is None else spec_bytes,
        repeats=repeats,
        profile=profile,
        driver=containers.REF_DRIVER_PATH,
        target=containers.REF_TARGET_PATH,
        pristine=containers.REF_PRISTINE_PATH,
        timeout=600.0,
        run_docker=docker,
        run_docker_input=docker.run_input,
    )


@posix_only
def test_run_probe_batch_returns_the_driver_document(
    monkeypatch: pytest.MonkeyPatch, driver_document: bytes,
):
    docker = _batch_docker()
    contained = _Contained((0, driver_document.decode("ascii"), ""))
    raw = _run_batch(monkeypatch, docker, contained)

    assert raw == driver_document
    batch = batch_from_driver_result(raw, _SPECS, side="candidate")
    assert [observation.spec.spec_hash for observation in batch.observations] == [
        spec.spec_hash for spec in _SPECS
    ]
    # The .git bind is asserted, then the specs staged, then the driver run.
    assert docker.calls[0] == ["container", "inspect", "--format", "{{json .Mounts}}", "cid-1"]
    assert docker.calls[1][:5] == ["exec", "-i", "-u", "0", "cid-1"]
    assert docker.inputs == [serialise_batch(_SPECS)]
    staged_specs = docker.calls[1][-2] + "/" + docker.calls[1][-1]
    ((container_id, command, timeout, profile),) = contained.calls
    assert container_id == "cid-1" and timeout == 600.0
    assert profile is containment.PROGRAMBENCH_REF_PROFILE
    assert command == (
        "rm -rf /tmp/pb-scratch && mkdir -m 0700 /tmp/pb-scratch && "
        "exec python3 -I -B /opt/pb-driver/probe_driver.py run"
        " --target /opt/pb-ref/executable --pristine /opt/pb-pristine"
        " --workdir /workspace --scratch-root /tmp/pb-scratch"
        f" --specs {staged_specs} --out - --repeats 1 --link-target"
    )


@posix_only
@pytest.mark.parametrize(
    "result",
    [
        (2, "", "probe_driver: refused: x"),
        (3, "", "probe_driver: failed: x"),
        (124, "", ""),
        (containment.CONTAINMENT_NOT_STARTED_RC, "", ""),
        containment.ExecContainmentError("no supervisor"),
        "two documents",
        "trailing newline",
        "leading space",
        "not ascii",
        "empty",
        "other specs",
        "other repeats",
    ],
)
def test_run_probe_batch_never_reads_a_failure_as_evidence(
    monkeypatch: pytest.MonkeyPatch, driver_document: bytes, result: Any,
):
    text = driver_document.decode("ascii")
    payload = json.loads(text)
    if result == "two documents":
        result = (0, text + text, "")
    elif result == "trailing newline":
        result = (0, text + "\n", "")
    elif result == "leading space":
        result = (0, " " + text, "")
    elif result == "not ascii":
        result = (0, text[:-1] + "é}", "")
    elif result == "empty":
        result = (0, "", "")
    elif result == "other specs":
        payload["results"] = payload["results"][:1]
        result = (0, driver.serialise_result(payload).decode("ascii"), "")
    elif result == "other repeats":
        payload["repeats"] = 2
        result = (0, driver.serialise_result(payload).decode("ascii"), "")
    with pytest.raises(containers.ProbeBatchUnavailable):
        _run_batch(monkeypatch, _batch_docker(), _Contained(result))


@pytest.mark.parametrize(
    "mounts",
    [
        _mounts(git_rw=True),
        _mounts(git_source="/elsewhere/.git"),
        json.dumps([{"Destination": "/workspace", "Source": "/host/ws",
                     "RW": True, "Type": "bind"}]).encode(),
        b"not json",
    ],
)
def test_run_probe_batch_requires_the_read_only_git_bind(
    monkeypatch: pytest.MonkeyPatch, mounts: bytes,
):
    contained = _Contained((0, "", ""))
    docker = _batch_docker(mounts=mounts)
    with pytest.raises(containers.ProbeBatchUnavailable):
        _run_batch(monkeypatch, docker, contained)
    assert contained.calls == []
    assert [call[0] for call in docker.calls] == ["container"]


def test_run_probe_batch_stops_on_a_staging_mismatch(monkeypatch: pytest.MonkeyPatch):
    contained = _Contained((0, "", ""))
    with pytest.raises(containers.ProbeBatchUnavailable):
        _run_batch(monkeypatch, _batch_docker(stage=b"1000 1000 555\n0 0 444 1\n"), contained)
    assert contained.calls == []


def test_run_probe_batch_refuses_invalid_specs_and_arguments(monkeypatch: pytest.MonkeyPatch):
    contained = _Contained((0, "", ""))
    docker = _batch_docker()
    with pytest.raises(containers.ProbeBatchUnavailable):
        _run_batch(monkeypatch, docker, contained, spec_bytes=b"[]")
    with pytest.raises(ValueError):
        _run_batch(monkeypatch, docker, contained, profile=containment.DEEPSWE_EXEC_PROFILE)
    with pytest.raises(ValueError):
        _run_batch(monkeypatch, docker, contained, repeats=3)
    with pytest.raises(ValueError):
        monkeypatch.setattr(containers, "run_contained_docker_exec", contained)
        containers.run_probe_batch(
            "cid-1", serialise_batch(_SPECS), repeats=1,
            profile=containment.PROGRAMBENCH_EXEC_PROFILE,
            driver="/tmp/pb-x/probe_driver.py; rm -rf /", target="/logs/target-1/executable",
            pristine="/tmp/pb-y", timeout=60.0,
            run_docker=docker, run_docker_input=docker.run_input,
        )
    assert docker.calls == [] and contained.calls == []


# ---------- teardown ----------


def test_kill_task_containers_filters_by_scope_task_and_track():
    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[0] == "ps":
            return (0, b"1111111111aa\n2222222222bb\n")
        return (0, b"")

    docker = _Docker(answer)
    killed = containers.kill_task_containers(_SCOPE, _TASK_KEY, run_docker=docker)
    assert killed == ("1111111111aa", "2222222222bb")
    assert docker.calls == [
        [
            "ps", "-q", "--no-trunc",
            "--filter", f"label=io.crucible.scope={_hash(_SCOPE)}",
            "--filter", f"label=io.crucible.task={_hash(_TASK_KEY)}",
            "--filter", "label=io.crucible.programbench=1",
        ],
        ["kill", "1111111111aa"],
        ["kill", "2222222222bb"],
    ]


@pytest.mark.parametrize("still_running", [False, True])
def test_kill_task_containers_accepts_only_a_container_that_stopped(still_running: bool):
    listings = [b"1111111111aa\n", b"1111111111aa\n" if still_running else b""]

    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[0] == "ps":
            return (0, listings.pop(0))
        return (1, b"", b"is not running")

    docker = _Docker(answer)
    if still_running:
        with pytest.raises(containers.ProgramBenchContainerError):
            containers.kill_task_containers(_SCOPE, _TASK_KEY, run_docker=docker)
    else:
        assert containers.kill_task_containers(_SCOPE, _TASK_KEY, run_docker=docker) == ()


@pytest.mark.parametrize("answer", [(1, b"", b"daemon down"), (0, b"--help\n")])
def test_kill_task_containers_fails_closed_on_the_listing(answer: Any):
    docker = _Docker(lambda _argv, _data: answer)
    with pytest.raises(containers.ProgramBenchContainerError):
        containers.kill_task_containers(_SCOPE, _TASK_KEY, run_docker=docker)


def test_remove_task_containers_lists_every_state_and_removes_with_volumes():
    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[0] == "ps":
            return (0, b"1111111111aa\n2222222222bb\n")
        return (0, b"")

    docker = _Docker(answer)
    removed = containers.remove_task_containers(_SCOPE, _TASK_KEY, run_docker=docker)
    assert removed == ("1111111111aa", "2222222222bb")
    assert docker.calls == [
        [
            "ps", "-a", "-q", "--no-trunc",
            "--filter", f"label=io.crucible.scope={_hash(_SCOPE)}",
            "--filter", f"label=io.crucible.task={_hash(_TASK_KEY)}",
            "--filter", "label=io.crucible.programbench=1",
        ],
        ["rm", "-f", "-v", "1111111111aa"],
        ["rm", "-f", "-v", "2222222222bb"],
    ]


@pytest.mark.parametrize("still_listed", [False, True])
def test_remove_task_containers_accepts_only_a_container_that_is_gone(still_listed: bool):
    listings = [b"1111111111aa\n", b"1111111111aa\n" if still_listed else b""]

    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[0] == "ps":
            return (0, listings.pop(0))
        return (1, b"", b"removal of container failed")

    docker = _Docker(answer)
    if still_listed:
        with pytest.raises(containers.ProgramBenchContainerError):
            containers.remove_task_containers(_SCOPE, _TASK_KEY, run_docker=docker)
    else:
        assert containers.remove_task_containers(_SCOPE, _TASK_KEY, run_docker=docker) == ()


@pytest.mark.parametrize("answer", [(1, b"", b"daemon down"), (0, b"--help\n")])
def test_remove_task_containers_fails_closed_on_the_listing(answer: Any):
    docker = _Docker(lambda _argv, _data: answer)
    with pytest.raises(containers.ProgramBenchContainerError):
        containers.remove_task_containers(_SCOPE, _TASK_KEY, run_docker=docker)


def test_remove_derived_image_accepts_only_success_or_absence():
    docker = _Docker(lambda _argv, _data: (0, b""))
    containers.remove_derived_image(_pin(docker), run_docker=docker)
    assert docker.calls == [["image", "rm", _IMAGE_ID]]

    absent = _Docker(lambda _argv, _data: (1, b"", b"Error: No such image: x"))
    containers.remove_derived_image(_pin(absent), run_docker=absent)

    def in_use(argv: list[str], _data: bytes | None) -> Any:
        if argv[:2] == ["image", "rm"]:
            return (1, b"", b"image is being used by a container")
        return (0, (_IMAGE_ID + "\n").encode())

    busy = _Docker(in_use)
    with pytest.raises(containers.ReferenceImageError):
        containers.remove_derived_image(_pin(busy), run_docker=busy)


def test_reconcile_removes_only_images_of_dead_owners():
    import socket

    host = socket.gethostname()
    live_start = _pid_start_token(os.getpid())
    owners = {
        "sha256:" + "1" * 64: {"io.crucible.owner-host": host,
                               "io.crucible.owner-pid": str(os.getpid()),
                               "io.crucible.owner-start": live_start or "unavailable"},
        "sha256:" + "2" * 64: {"io.crucible.owner-host": host,
                               "io.crucible.owner-pid": str(os.getpid()),
                               "io.crucible.owner-start": "not-the-start"},
        "sha256:" + "3" * 64: {"io.crucible.owner-host": host + "-other",
                               "io.crucible.owner-pid": "1",
                               "io.crucible.owner-start": "1"},
        "sha256:" + "4" * 64: None,
    }

    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[:2] == ["image", "ls"]:
            # A derived image has no tag, and Docker lists an untagged image
            # only when asked for all of them (measured on Docker 29).
            if "-a" not in argv:
                return (0, b"")
            return (0, "".join(f"{image}\n" for image in owners).encode())
        if argv[:2] == ["image", "inspect"]:
            labels = owners[argv[-1]]
            return (0, b"null\n" if labels is None else json.dumps(labels).encode())
        return (0, b"")

    docker = _Docker(answer)
    removed = containers.reconcile_derived_images(_SCOPE, run_docker=docker)

    expected = ["sha256:" + "2" * 64, "sha256:" + "4" * 64]
    if live_start is None:
        # Without a start token the owner cannot be proven live.
        expected.insert(0, "sha256:" + "1" * 64)
    assert list(removed) == expected
    assert docker.calls[0] == [
        "image", "ls", "-a", "-q", "--no-trunc",
        "--filter", "label=io.crucible.programbench=1",
        "--filter", f"label=io.crucible.scope={_hash(_SCOPE)}",
    ]
    assert [call for call in docker.calls if call[:2] == ["image", "rm"]] == [
        ["image", "rm", image] for image in expected
    ]


# ---------- the pristine export ----------


def _export_docker(fill: Callable[[Path], None], *, identity: bytes | None = None) -> _Docker:
    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[:2] == ["image", "inspect"]:
            return (0, _identity() if identity is None else identity)
        if argv[0] == "create":
            return (0, b"cid-export\n")
        if argv[0] == "cp":
            staging = Path(argv[2])
            staging.mkdir()
            fill(staging)
        return (0, b"")

    return _Docker(answer)


def _docs(root: Path) -> None:
    (root / "docs").mkdir()
    (root / "docs" / "usage.txt").write_bytes(b"usage\n")
    (root / "tool.sh").write_bytes(b"#!/bin/sh\n")
    (root / "tool.sh").chmod(0o755)
    (root / "readme").symlink_to("docs/usage.txt")


@posix_only
def test_export_pristine_tree_copies_without_following_and_seals(tmp_path: Path):
    docker = _export_docker(_docs)
    destination = tmp_path / "leased" / "pristine"
    destination.parent.mkdir()
    digest = containers.export_pristine_tree(
        _pin(docker), destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
    )

    assert digest == tree_digest_nofollow(destination)
    assert sorted(os.listdir(destination.parent)) == ["pristine"]
    assert os.readlink(destination / "readme") == "docs/usage.txt"
    assert (destination / "docs" / "usage.txt").stat().st_mode & 0o777 == 0o444
    assert (destination / "tool.sh").stat().st_mode & 0o777 == 0o555
    assert destination.stat().st_mode & 0o777 == 0o555
    verbs = [call[0] for call in docker.calls]
    assert verbs == ["image", "create", "cp", "rm"]
    assert docker.calls[1][-1] == _IMAGE_ID and "reference-export" in " ".join(docker.calls[1])
    assert docker.calls[2][1] == "cid-export:/opt/pb-pristine/."
    assert docker.calls[3] == ["rm", "-f", "cid-export"]


def _with_executable(root: Path) -> None:
    _docs(root)
    (root / "executable").write_bytes(b"\x7fELF")


def _with_absolute_link(root: Path) -> None:
    _docs(root)
    (root / "escape").symlink_to("/etc/passwd")


@posix_only
@pytest.mark.parametrize(
    ("fill", "message"),
    [
        (_with_executable, "top-level executable"),
        (_with_absolute_link, "refused"),
    ],
)
def test_export_pristine_tree_refuses_and_leaves_nothing(
    tmp_path: Path, fill: Callable[[Path], None], message: str,
):
    docker = _export_docker(fill)
    destination = tmp_path / "leased" / "pristine"
    destination.parent.mkdir()
    with pytest.raises(containers.ReferenceImageError, match=message):
        containers.export_pristine_tree(
            _pin(docker), destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
        )
    assert os.listdir(destination.parent) == []
    assert docker.calls[-1] == ["rm", "-f", "cid-export"]


@posix_only
def test_export_pristine_tree_refuses_a_recorded_digest_mismatch(tmp_path: Path):
    docker = _export_docker(_docs)
    destination = tmp_path / "leased" / "pristine"
    destination.parent.mkdir()
    pin = _pin(docker, pristine_digest="sha256:" + "0" * 64)
    with pytest.raises(containers.ReferenceImageError, match="recorded digest"):
        containers.export_pristine_tree(
            pin, destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
        )
    assert os.listdir(destination.parent) == []


_REFERENCE_BYTES = b"\x7fELF an invented reference program"


def _with_nested_reference(root: Path) -> None:
    _docs(root)
    (root / "build").mkdir()
    (root / "build" / "prog").write_bytes(_REFERENCE_BYTES)


@posix_only
def test_export_pristine_tree_refuses_a_nested_copy_of_the_reference(tmp_path: Path):
    docker = _export_docker(_with_nested_reference)
    destination = tmp_path / "leased" / "pristine"
    destination.parent.mkdir()
    pin = _pin(docker, reference_sha256=hashlib.sha256(_REFERENCE_BYTES).hexdigest())
    with pytest.raises(containers.ReferenceImageError, match="reference program"):
        containers.export_pristine_tree(
            pin, destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
        )
    assert os.listdir(destination.parent) == []


@posix_only
def test_export_pristine_tree_turns_a_digest_refusal_into_its_own_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.programbench.submission import SubmissionTreeChangedError

    def refuse(_root: Path) -> str:
        raise SubmissionTreeChangedError("a file changed while it was read")

    monkeypatch.setattr(containers, "tree_digest_nofollow", refuse)
    docker = _export_docker(_docs)
    destination = tmp_path / "leased" / "pristine"
    destination.parent.mkdir()
    with pytest.raises(containers.ReferenceImageError, match="digest"):
        containers.export_pristine_tree(
            _pin(docker), destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
        )
    assert os.listdir(destination.parent) == []


@posix_only
def test_export_pristine_tree_removes_a_named_container_whose_create_timed_out(tmp_path: Path):
    def answer(argv: list[str], _data: bytes | None) -> Any:
        if argv[:2] == ["image", "inspect"]:
            return (0, _identity())
        if argv[0] == "create":
            return subprocess.TimeoutExpired(["docker", *argv], 60)
        return (0, b"")

    docker = _Docker(answer)
    destination = tmp_path / "leased" / "pristine"
    destination.parent.mkdir()
    with pytest.raises(containers.ReferenceImageError, match="timed out"):
        containers.export_pristine_tree(
            _pin(docker), destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
        )
    name = _option(docker.calls[1], "--name")
    assert re.fullmatch(r"crucible-programbench-[a-z0-9_.-]+-reference-export-[0-9a-f]{12}", name)
    assert docker.calls[-1] == ["rm", "-f", name]
    assert os.listdir(destination.parent) == []


def test_export_pristine_tree_checks_the_pin_first(tmp_path: Path):
    docker = _export_docker(_docs, identity=_identity(_OTHER_ID))
    destination = tmp_path / "pristine"
    with pytest.raises(containers.ReferenceImageError):
        containers.export_pristine_tree(
            _pin(docker), destination, scope=_SCOPE, task_key=_TASK_KEY, run_docker=docker,
        )
    assert [call[:2] for call in docker.calls] == [["image", "inspect"]]
    assert not destination.exists()


# ---------- the default runners ----------


def test_the_default_runners_call_the_docker_client(monkeypatch: pytest.MonkeyPatch):
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append((list(args), kwargs))
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    containers.default_run_docker(["ps", "-q"], timeout=5.0)
    containers.default_run_docker_input(["exec", "-i", "c"], b"data", timeout=7.0)
    assert seen[0][0] == ["docker", "ps", "-q"]
    assert seen[0][1]["timeout"] == 5.0 and seen[0][1]["stdin"] is subprocess.DEVNULL
    assert seen[1][0] == ["docker", "exec", "-i", "c"]
    assert seen[1][1]["input"] == b"data" and seen[1][1]["timeout"] == 7.0
    assert all(kwargs.get("text") is None for _args, kwargs in seen)


@pytest.mark.skipif(not hasattr(os, "getsid"), reason="sessions are a POSIX notion")
def test_the_default_runners_start_the_docker_client_in_its_own_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # A terminal's Ctrl-C or hangup goes to the whole foreground process
    # group. A Docker client in that group would die mid-step in a task's
    # clean-up, which defers such a signal for the Python process only.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    client = bin_dir / "docker"
    client.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "sys.stdin.read()\n"
        "sys.stdout.write(f'{os.getsid(0)} {os.getpgrp()}')\n",
        encoding="utf-8",
    )
    client.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    ours = (os.getsid(0), os.getpgrp())

    for result in (
        containers.default_run_docker(["kill", "c"], timeout=30.0),
        containers.default_run_docker_input(["exec", "-i", "c"], b"data", timeout=30.0),
    ):
        assert result.returncode == 0, result.stderr
        session, group = (int(part) for part in result.stdout.split())
        assert session != ours[0] and group != ours[1]
