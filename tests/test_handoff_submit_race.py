# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""H07. A direct handoff has one result across independent local clients."""

from contextlib import ExitStack, suppress
from dataclasses import replace
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from crucible.workflows.handoff import read_handoff
from .test_handoff_scope import _case, _checkout, _git


# Keep the real build open until the Python client reaches submission. Both
# markers live outside Git so they cannot become part of the scoped patch.
_BUILD = """
from pathlib import Path
import sys, time
with Path(sys.argv[1]).open("a") as log:
    log.write("build\\n")
deadline = time.monotonic() + 25
while not Path(sys.argv[2]).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError("second client never arrived")
    time.sleep(0.02)
assert Path("seed.txt").read_text() == "edit\\n"
"""

_CLIENT = """
from pathlib import Path
import json, sys
from crucible.workflows.handoff import submit_handoff
repo, corpus, spec, candidate, ready = sys.argv[1:]
Path(ready).touch()
receipt = submit_handoff(
    cwd=Path(repo), spec_dir=Path(corpus), slice_id="s0",
    expected_spec_ref=spec, candidate_ref=candidate, request_id="demo",
)
print(json.dumps(receipt.to_mapping()))
"""


def _stop(client):
    if client.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(client.pid, signal.SIGKILL)
        client.wait(timeout=5)


@pytest.mark.parametrize("lose_cli_reply", [False, True])
def test_cli_and_python_share_one_verified_handoff(tmp_path, lose_cli_reply):
    repo, corpus, args = _case(tmp_path)
    builds = tmp_path / "builds"
    ready = tmp_path / "client-ready"
    context = replace(
        corpus.latest_spec().project_context,
        base_commit=_git(repo, "rev-parse", "HEAD").decode().strip(),
        runner_parameters={
            "build_command": [sys.executable, "-c", _BUILD, str(builds), str(ready)],
        },
    )
    before = corpus.commit(transform=lambda s: replace(s, project_context=context)).spec
    assert before.tier_dag.tiers[0].slices[0].directive.verify_mode == "build_only"
    cli = [sys.executable, "-m", "crucible", "handoff"]
    target = [*args, "--slice", "s0"]
    deadline = time.monotonic() + 85

    def run(command, expected=0, *, discard=False):
        process = subprocess.Popen(
            command, cwd=tmp_path, text=True, start_new_session=True,
            stdout=subprocess.DEVNULL if discard else subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        clients.callback(_stop, process)

        def finish():
            out, err = process.communicate(timeout=max(0, deadline - time.monotonic()))
            assert process.returncode == expected, (out, err)
            return json.loads(out) if expected == 0 and not discard else None

        return process, finish

    def preview():
        _, finish = run([*cli, *target, "--strict-scope", "--dry-run"])
        (row,) = finish()["targets"]
        return row["spec_ref"], row["candidate_ref"]

    def submit(spec, candidate):
        return [*cli, "submit", *target, "--request-id", "demo",
                "--expected-spec-ref", spec, "--candidate-ref", candidate]

    with ExitStack() as clients:
        spec, candidate = preview()
        assert not builds.exists()
        request = submit(spec, candidate)
        first, receive = run(request, discard=lose_cli_reply)
        while not builds.exists():
            if first.poll() is not None:
                pytest.fail(f"CLI exited before reaching the build: {first.communicate(timeout=5)}")
            assert time.monotonic() < deadline, "CLI never entered its build"
            time.sleep(0.02)
        _, second = run([sys.executable, "-c", _CLIENT, str(repo), str(corpus.spec_dir),
                         spec, candidate, str(ready)])
        received = receive()
        headless = second()
        # This process knows only the original request, even when stdout was lost.
        _, replay = run(request)
        assert replay() == headless
        if not lose_cli_reply:
            assert received == headless

        after = corpus.latest_spec()
        assert after.version == before.version + 1
        (implementation,) = after.implementation_refs
        receipt = read_handoff(spec_dir=corpus.spec_dir, slice_id="s0",
                               implementation_ref=implementation)
        assert receipt.verification == "passed"
        assert receipt.to_mapping() == headless
        assert builds.read_text() == "build\n"

        (repo / "seed.txt").write_text("different edit\n")
        changed = _checkout(repo)
        # Neither stale input refs nor a fresh preview can authorize reuse.
        _, stale = run(request, expected=1)
        stale()
        new_spec, new_candidate = preview()
        assert new_candidate != candidate
        _, conflicting = run(submit(new_spec, new_candidate), expected=1)
        conflicting()
        assert corpus.latest_spec() == after
        assert _checkout(repo) == changed
        assert builds.read_text() == "build\n"
