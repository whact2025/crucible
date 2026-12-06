# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The exec supervisor's opt-in plain census.

Inside a ``supervisor_census()`` block the root supervisor writes, beside
its completion attestation, a census of the one execution: the command's
status as it reaped it in its foreground loop, how many other children it
reaped, and whether a descendant was still there after the foreground.  The
host reads it only for an attested leftover verdict and only into the
block's sink; nothing the command prints is ever read as a census, and a
census failure never changes the result or the container's state.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

from crucible.common.runners import container_exec as containment
from crucible.products.deepswe import exec_containment

_CANONICAL_ID = "c" * 64
_NONCE = "d" * 64


def _census_text(
    nonce: str,
    *,
    outcome: int = 125,
    foreground: str = "exit:0",
    leftovers: int = 2,
    live: int = 0,
) -> str:
    return (
        "crucible-census v1\n"
        f"nonce {nonce}\n"
        f"outcome {outcome}\n"
        f"foreground {foreground}\n"
        f"leftovers {leftovers}\n"
        f"live {live}\n"
        "end\n"
    )


class FakeDocker:
    """Answer the docker calls of one contained execution."""

    def __init__(
        self,
        *,
        result_rc: int,
        census: str | None = "valid",
        stdout: str = "visible output",
        census_error: BaseException | None = None,
    ) -> None:
        self.result_rc = result_rc
        self.census = census
        self.stdout = stdout
        self.census_error = census_error
        self.calls: list[list[str]] = []
        self.deadlines: dict[str, float] = {}
        self.nonce = ""

    def __call__(self, args, **kwargs):
        self.calls.append(list(args))
        if containment._TRUSTED_BINARY in args:
            index = args.index(containment._TRUSTED_BINARY)
            self.nonce = args[index + 5]
            return subprocess.CompletedProcess(
                args, self.result_rc, stdout=self.stdout, stderr="diagnostic",
            )
        if "/bin/cat" in args and args[-1].startswith(
            containment._COMPLETION_PREFIX
        ):
            nonce = args[-1].removeprefix(containment._COMPLETION_PREFIX)
            return subprocess.CompletedProcess(
                args, 0, stdout=f"{nonce} {self.result_rc}\n", stderr="",
            )
        if "/bin/cat" in args and args[-1].startswith(containment._CENSUS_PREFIX):
            self.deadlines["census"] = kwargs["deadline"]
            if self.census_error is not None:
                raise self.census_error
            if self.census is None:
                return subprocess.CompletedProcess(
                    args, 1, stdout="", stderr="No such file",
                )
            text = (
                _census_text(self.nonce, outcome=self.result_rc)
                if self.census == "valid" else self.census
            )
            return subprocess.CompletedProcess(args, 0, stdout=text, stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")


@pytest.fixture
def staged(monkeypatch, tmp_path):
    helper = tmp_path / "supervisor"
    helper.write_bytes(b"helper")
    helper.chmod(0o500)
    cache_directory = tmp_path / "helper-cache"
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_HELPER_DIR", str(cache_directory))
    monkeypatch.setattr(
        containment, "_validate_source_container",
        lambda *_args, **_kwargs: (
            1234, 2345, _CANONICAL_ID, tmp_path / "app", tmp_path / "logs",
        ),
    )
    monkeypatch.setattr(containment, "_ensure_supervisor", lambda **_k: helper)
    monkeypatch.setattr(containment, "_stage_supervisor", lambda *_a, **_k: None)
    monkeypatch.setattr(
        containment, "_cleanup_staged_helper", lambda *_a, **_k: "",
    )
    monkeypatch.setattr(
        containment, "_quarantine_source",
        lambda *_a, **_k: pytest.fail("a census never quarantines"),
    )
    return cache_directory


def _install(monkeypatch, docker: FakeDocker) -> FakeDocker:
    monkeypatch.setattr(containment, "_run_docker", docker)
    return docker


def _supervisor_argv(docker: FakeDocker) -> list[str]:
    (call,) = [c for c in docker.calls if containment._TRUSTED_BINARY in c]
    return call


def _census_reads(docker: FakeDocker) -> int:
    return sum(
        1 for call in docker.calls
        if call[-1].startswith(containment._CENSUS_PREFIX)
    )


def _run(command: str = "tests") -> tuple[int, str, str]:
    return containment.run_contained_docker_exec(
        "candidate", command, timeout=10, cleanup_timeout=2,
    )


# --- the host side -------------------------------------------------------------


@pytest.mark.parametrize("result_rc", [0, 1, 125])
def test_without_a_census_block_the_invocation_and_result_are_todays(
    monkeypatch, staged, result_rc,
):
    docker = _install(monkeypatch, FakeDocker(result_rc=result_rc))

    assert _run() == (result_rc, "visible output", "diagnostic")
    argv = _supervisor_argv(docker)
    assert "--census" not in argv
    assert argv[-4:] == ["--", "/bin/bash", "-c", "tests"]
    assert _census_reads(docker) == 0
    assert [call[-1] for call in docker.calls if "/bin/cat" in call] == [
        f"{containment._COMPLETION_PREFIX}{docker.nonce}",
    ]


def test_an_attested_leftover_verdict_records_the_census(monkeypatch, staged):
    docker = _install(monkeypatch, FakeDocker(result_rc=125))

    with containment.supervisor_census() as sink:
        result = _run()

    assert result == (125, "visible output", "diagnostic")
    argv = _supervisor_argv(docker)
    assert argv[argv.index(docker.nonce) + 1:][:2] == ["--census", "--"]
    assert sink.status == "recorded", sink.detail
    assert sink.census == containment.SupervisorCensus(
        outcome=125, foreground="exit", foreground_code=0, leftovers=2,
        live=False,
    )
    assert _census_reads(docker) == 1
    assert not containment._poison_path(staged, _CANONICAL_ID).exists()


@pytest.mark.parametrize("result_rc", [0, 1, 120, 123, 124])
def test_any_other_attested_outcome_reads_no_census(
    monkeypatch, staged, result_rc,
):
    docker = _install(monkeypatch, FakeDocker(result_rc=result_rc))

    with containment.supervisor_census() as sink:
        assert _run() == (result_rc, "visible output", "diagnostic")

    assert sink.status == "not_leftover_verdict"
    assert sink.census is None
    assert _census_reads(docker) == 0


def test_a_cleanup_error_that_turns_a_pass_into_the_verdict_is_unattested(
    monkeypatch, staged,
):
    docker = _install(monkeypatch, FakeDocker(result_rc=0))
    monkeypatch.setattr(
        containment, "_cleanup_staged_helper", lambda *_a, **_k: "cleanup failed",
    )

    with containment.supervisor_census() as sink:
        rc, _stdout, stderr = _run()

    assert rc == 125
    assert "cleanup failed" in stderr
    assert sink.status == "not_leftover_verdict"
    assert sink.census is None
    assert _census_reads(docker) == 0


@pytest.mark.parametrize(
    "failure",
    [
        {"census": None},
        {"census_error": containment.ExecContainmentError("timed out", returncode=124)},
        {"census_error": OSError("broken pipe")},
        {"census_error": subprocess.SubprocessError("lost")},
    ],
    ids=["absent", "docker-timeout", "os-error", "subprocess-error"],
)
def test_a_census_that_cannot_be_read_refuses_and_changes_nothing(
    monkeypatch, staged, failure,
):
    docker = _install(monkeypatch, FakeDocker(result_rc=125, **failure))

    with containment.supervisor_census() as sink:
        result = _run()

    assert result == (125, "visible output", "diagnostic")
    assert sink.status == "missing"
    assert sink.census is None
    assert _census_reads(docker) == 1
    assert not containment._poison_path(staged, _CANONICAL_ID).exists()


_MALFORMED = {
    "empty": "",
    "header": _census_text(_NONCE).replace("v1", "v2"),
    "other-nonce": _census_text("e" * 64),
    "other-outcome": _census_text(_NONCE, outcome=124),
    "foreground-word": _census_text(_NONCE).replace("foreground ", "fg "),
    "exit-256": _census_text(_NONCE, foreground="exit:256"),
    "exit-leading-zero": _census_text(_NONCE, foreground="exit:00"),
    "signal-0": _census_text(_NONCE, foreground="signal:0"),
    "signal-65": _census_text(_NONCE, foreground="signal:65"),
    "foreground-unknown": _census_text(_NONCE, foreground="gone"),
    "leftovers-negative": _census_text(_NONCE).replace(
        "leftovers 2", "leftovers -1"
    ),
    "leftovers-leading-zero": _census_text(_NONCE).replace(
        "leftovers 2", "leftovers 02"
    ),
    "leftovers-huge": _census_text(_NONCE).replace(
        "leftovers 2", "leftovers 12345678901"
    ),
    "live-2": _census_text(_NONCE, live=2),
    "live-word": _census_text(_NONCE).replace("live 0", "alive 0"),
    "no-end": _census_text(_NONCE).replace("end\n", ""),
    "no-final-newline": _census_text(_NONCE)[:-1],
    "extra-line": _census_text(_NONCE) + "kind 0000000000000000 1\n",
    "trailing-bytes": _census_text(_NONCE) + "x",
    "reordered": _census_text(_NONCE).replace(
        "leftovers 2\nlive 0\n", "live 0\nleftovers 2\n"
    ),
    "crlf": _census_text(_NONCE).replace("\n", "\r\n"),
    "oversized": _census_text(_NONCE) + "#" * 600,
    "verdict-without-cause": _census_text(_NONCE, leftovers=0, live=0),
}


@pytest.mark.parametrize("name", sorted(_MALFORMED))
def test_every_malformed_census_is_refused(name):
    with pytest.raises(ValueError):
        containment.parse_supervisor_census(
            _MALFORMED[name], nonce=_NONCE, outcome=125,
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_census_text(_NONCE),
         ("exit", 0, 2, False)),
        (_census_text(_NONCE, foreground="exit:3", leftovers=0, live=1),
         ("exit", 3, 0, True)),
        (_census_text(_NONCE, foreground="signal:9", leftovers=1),
         ("signal", 9, 1, False)),
        (_census_text(_NONCE, foreground="late", leftovers=0),
         ("late", None, 0, False)),
    ],
)
def test_a_well_formed_census_parses_exactly(text, expected):
    census = containment.parse_supervisor_census(text, nonce=_NONCE, outcome=125)

    assert (
        census.foreground, census.foreground_code, census.leftovers, census.live,
    ) == expected


@pytest.mark.parametrize("name", ["other-nonce", "live-2", "no-end", "extra-line"])
def test_a_malformed_census_read_refuses_and_changes_nothing(
    monkeypatch, staged, name,
):
    docker = FakeDocker(result_rc=125)
    _install(monkeypatch, docker)

    def malformed(args, **kwargs):
        if "/bin/cat" in args and args[-1].startswith(containment._CENSUS_PREFIX):
            docker.calls.append(list(args))
            return subprocess.CompletedProcess(
                args, 0, stdout=_MALFORMED[name].replace(_NONCE, docker.nonce)
                if name != "other-nonce" else _MALFORMED[name],
                stderr="",
            )
        return docker(args, **kwargs)

    monkeypatch.setattr(containment, "_run_docker", malformed)

    with containment.supervisor_census() as sink:
        result = _run()

    assert result == (125, "visible output", "diagnostic")
    assert sink.status == "malformed"
    assert sink.census is None
    assert not containment._poison_path(staged, _CANONICAL_ID).exists()


def test_census_text_the_command_prints_is_never_read(monkeypatch, staged):
    printed = _census_text("f" * 64, leftovers=1) + f"{'f' * 64} 0\n"
    docker = _install(
        monkeypatch, FakeDocker(result_rc=125, census=None, stdout=printed),
    )

    with containment.supervisor_census() as sink:
        result = _run(f"printf '{printed}'")

    assert result[1] == printed
    assert sink.status == "missing"
    assert sink.census is None
    # The only census read is the root read of the trusted file.
    (read,) = [c for c in docker.calls if c[-1].startswith(containment._CENSUS_PREFIX)]
    assert read[:4] == ["exec", "--user", "0:0", _CANONICAL_ID]
    assert read[4:] == ["/bin/cat", f"{containment._CENSUS_PREFIX}{docker.nonce}"]


def test_a_second_execution_in_one_block_runs_without_a_census(
    monkeypatch, staged,
):
    docker = _install(monkeypatch, FakeDocker(result_rc=125))

    with containment.supervisor_census() as sink:
        _run()
        assert sink.status == "recorded"
        docker.calls.clear()
        assert _run() == (125, "visible output", "diagnostic")

    assert sink.status == "multiple_executions"
    assert sink.census is None
    assert "--census" not in _supervisor_argv(docker)
    assert _census_reads(docker) == 0


def test_a_block_whose_execution_never_started_has_no_census(
    monkeypatch, staged,
):
    def unavailable(*_args, **_kwargs):
        raise containment.ExecContainmentError("docker did not answer")

    monkeypatch.setattr(containment, "_validate_source_container", unavailable)

    with containment.supervisor_census() as sink:
        rc, _stdout, _stderr = _run()

    assert rc == containment.CONTAINMENT_NOT_STARTED_RC
    assert sink.status == "missing"


def test_the_census_read_keeps_half_of_the_cleanup_window(monkeypatch, staged):
    monkeypatch.setattr(containment.time, "monotonic", lambda: 100.0)
    docker = _install(monkeypatch, FakeDocker(result_rc=125))

    with containment.supervisor_census():
        _run()

    # Execution window 10 s, cleanup 2 s: the shared deadline is 112.0 and
    # the census read may use at most half of the 12 s left.
    assert docker.deadlines["census"] == pytest.approx(106.0)


def test_the_block_is_scoped_and_the_names_are_reexported():
    assert containment._ACTIVE_CENSUS.get() is None
    with containment.supervisor_census() as sink:
        assert containment._ACTIVE_CENSUS.get() is sink
        assert sink.status == "not_recorded"
    assert containment._ACTIVE_CENSUS.get() is None
    for name in (
        "CensusSink", "SupervisorCensus", "parse_supervisor_census",
        "supervisor_census",
    ):
        assert getattr(exec_containment, name) is getattr(containment, name)
        assert name in exec_containment.__all__


# --- the supervisor source -----------------------------------------------------


def test_the_completion_attestation_keeps_its_exact_bytes():
    source = containment._SUPERVISOR_SOURCE
    assert 'record, sizeof(record), "%s %d\\n", nonce, outcome' in source
    assert "/tmp/.crucible-exec-supervisor/census-%s" in source
    # The census is written once, at the end, before the attestation.
    tail = source[source.rindex("int outcome;"):]
    assert tail.index("write_census(") < tail.index("return attest_outcome(")
    assert source.count("write_census(") == 2  # its definition and one call


def test_nothing_is_added_to_the_foreground_loop():
    source = containment._SUPERVISOR_SOURCE
    loop = source[
        source.index("while (!foreground_done) {"):
        source.index("bool foreground_in_loop = foreground_done;")
    ]
    assert "census" not in loop
    assert "reaped_leftovers" not in loop
    assert "found_live" not in loop
    assert "/proc" not in loop


_HARNESS = r"""
#define main supervisor_main
#include "supervisor.c"
#undef main
#include <stdio.h>

static void show(bool in_loop, int status, unsigned long left, bool live) {
    char record[256];
    int length = format_census(record, sizeof(record), "%s", 125, in_loop,
        status, left, live);
    fwrite(record, 1, (size_t)length, stdout);
    fputs("--\n", stdout);
}

int main(void) {
    show(true, 0, 2, false);       /* exited 0 */
    show(true, 3 << 8, 0, true);   /* exited 3 */
    show(true, 9, 1, false);       /* killed by signal 9 */
    show(false, 0, 0, false);      /* not reaped in the foreground loop */
    show(false, 3 << 8, 4, false); /* reaped later: still late */
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_the_census_formatter_reports_late_unless_the_loop_reaped_it(tmp_path):
    """A separately compiled harness: no hook in the shipped supervisor."""

    (tmp_path / "supervisor.c").write_text(containment._SUPERVISOR_SOURCE)
    (tmp_path / "harness.c").write_text(_HARNESS.replace("%s", _NONCE, 1))
    built = subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
         "-Wno-unused-function", str(tmp_path / "harness.c"),
         "-o", str(tmp_path / "harness")],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert built.returncode == 0, built.stderr
    ran = subprocess.run(
        [str(tmp_path / "harness")], capture_output=True, text=True,
        timeout=10, check=True,
    )

    blocks = ran.stdout.split("--\n")[:-1]
    parsed = [
        containment.parse_supervisor_census(block, nonce=_NONCE, outcome=125)
        for block in blocks
    ]
    assert [
        (item.foreground, item.foreground_code, item.leftovers, item.live)
        for item in parsed
    ] == [
        ("exit", 0, 2, False),
        ("exit", 3, 0, True),
        ("signal", 9, 1, False),
        ("late", None, 0, False),
        ("late", None, 4, False),
    ]


# --- a real container (run where Docker may be used) ---------------------------


@pytest.fixture
def live_container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if os.getuid() == 0:
        pytest.skip("containment requires a non-root configured runtime user")
    if subprocess.run(
        ["docker", "version"], capture_output=True, timeout=10, check=False,
    ).returncode != 0:
        pytest.skip("Docker daemon is unavailable")
    if subprocess.run(
        ["docker", "image", "inspect", "alpine:latest"],
        capture_output=True, timeout=10, check=False,
    ).returncode != 0:
        pytest.skip("cached alpine:latest image is unavailable")
    tag = f"crucible-census-test:{uuid.uuid4().hex}"
    dockerfile = (
        b"FROM alpine:latest\n"
        b"RUN printf '#!/bin/sh\\nexec /bin/sh \"$@\"\\n' > /bin/bash "
        b"&& chmod 0755 /bin/bash\n"
    )
    built = subprocess.run(
        ["docker", "build", "-q", "-t", tag, "-"],
        input=dockerfile, capture_output=True, timeout=60, check=False,
    )
    assert built.returncode == 0, built.stderr.decode(errors="replace")
    workspace = tmp_path / "workspace"
    (workspace / ".git").mkdir(parents=True)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_HELPER_DIR", str(tmp_path / "helpers"))
    container_id = ""
    try:
        started = subprocess.run(
            [
                "docker", "run", "-d", "--rm",
                "--label", "io.crucible.managed=true",
                "--label", "io.crucible.phase=authoring",
                "--network=none", "--read-only",
                "--cap-drop", "ALL",
                "--cap-add", "SETUID", "--cap-add", "SETGID",
                "--cap-add", "KILL",
                "--security-opt", "no-new-privileges",
                "--pids-limit", "64",
                "--ulimit", "nofile=128:128",
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m",
                "-v", f"{workspace}:/app:rw",
                "-v", f"{workspace / '.git'}:/app/.git:ro",
                "-v", f"{logs_dir}:/logs:rw",
                "--entrypoint", "/bin/sleep",
                tag, "infinity",
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        assert started.returncode == 0, started.stderr
        container_id = started.stdout.strip()
        yield container_id
    finally:
        if container_id:
            subprocess.run(
                ["docker", "rm", "-f", container_id],
                capture_output=True, timeout=30, check=False,
            )
        subprocess.run(
            ["docker", "image", "rm", "-f", tag],
            capture_output=True, timeout=30, check=False,
        )


def _censused(container_id: str, command: str, *, timeout: float = 10):
    with containment.supervisor_census() as sink:
        result = containment.run_contained_docker_exec(
            container_id, command, timeout=timeout, cleanup_timeout=3,
        )
    return result, sink


@pytest.mark.live_docker
def test_live_docker_census_of_exited_and_live_leftovers(live_container):
    # An orphaned grandchild that exits while the foreground still runs: the
    # supervisor holds it until cleanup and reaps one exited leftover.
    result, sink = _censused(live_container, "( (sleep 0.2) & ); sleep 0.8")
    assert result[0] == 125, result
    assert sink.status == "recorded", sink.detail
    assert sink.census is not None
    assert (sink.census.foreground, sink.census.foreground_code) == ("exit", 0)
    assert (sink.census.leftovers, sink.census.live) == (1, False)

    # A sleeping grandchild: live, still killed and reaped.
    result, sink = _censused(live_container, "( (sleep 30) & ); exit 0")
    assert result[0] == 125, result
    assert sink.census is not None and sink.census.live is True
    followup = containment.run_contained_docker_exec(
        live_container, "printf reusable", timeout=10, cleanup_timeout=3,
    )
    assert followup == (0, "reusable", "")

    # A foreground that exits nonzero, and one ended by a signal.
    result, sink = _censused(
        live_container, "( (sleep 0.1) & ); sleep 0.5; exit 3",
    )
    assert result[0] == 125, result
    assert sink.census is not None
    assert (sink.census.foreground, sink.census.foreground_code) == ("exit", 3)
    result, sink = _censused(
        live_container, "( (sleep 0.1) & ); sleep 0.5; kill -9 $$",
    )
    assert result[0] == 125, result
    assert sink.census is not None
    assert (sink.census.foreground, sink.census.foreground_code) == ("signal", 9)

    # Census text the command prints is not the census.
    printed = _census_text("0" * 64, leftovers=0, live=0)
    result, sink = _censused(
        live_container, f"printf '{printed}'; ( (sleep 30) & ); exit 0",
    )
    assert result[0] == 125
    assert sink.census is not None and sink.census.live is True


@pytest.mark.live_docker
@pytest.mark.parametrize("census", [False, True])
def test_live_docker_a_short_deadline_keeps_its_verdict_and_time(
    live_container, census,
):
    # Build and cache the helper first, so the timed call measures the
    # supervisor's deadline, not the compiler.
    warm = containment.run_contained_docker_exec(
        live_container, "true", timeout=30, cleanup_timeout=3,
    )
    assert warm[0] == 0, warm
    started = time.monotonic()
    if census:
        result, sink = _censused(live_container, "sleep 30", timeout=1)
        assert sink.status == "not_leftover_verdict"
    else:
        result = containment.run_contained_docker_exec(
            live_container, "sleep 30", timeout=1, cleanup_timeout=3,
        )
    elapsed = time.monotonic() - started
    assert result[0] == 124, result
    assert "command deadline expired" in result[2]
    assert elapsed < 4.5


@pytest.mark.live_docker
def test_live_docker_the_command_cannot_reach_the_trusted_place(live_container):
    result, sink = _censused(
        live_container,
        "touch /tmp/.crucible-exec-supervisor/census-made-up 2>&1; "
        "ls /tmp/.crucible-exec-supervisor 2>&1; "
        "cat /tmp/.crucible-exec-supervisor/census-* 2>&1; exit 0",
    )
    assert result[0] == 0, result
    assert result[1].count("Permission denied") >= 2
    assert "crucible-census" not in result[1]
    assert sink.status == "not_leftover_verdict"
