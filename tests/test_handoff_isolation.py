# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""H04 process isolation for simultaneous strict handoffs in trusted repositories."""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import pytest

from assay import Spec
from assay.corpus.store import Corpus
from crucible.workflows._gate_evidence import load_verification_evidence
from tests.test_handoff_receipt import _inspect
from tests.test_workflows_handoff import MINIMAL_YAML, _init_repo, _spec_with_dag


# Each pytest process signals readiness outside its checkout, then waits
# for its own release. Interrupt only the owning CLI while both gates run.
_PROJECT_TEST = """
import os
from pathlib import Path
import sys
import time

def test_candidate():
    root = Path.cwd().parent
    marker = Path("seed.txt").read_text().strip()
    assert marker.startswith("candidate-")
    print("stdout:" + marker, flush=True)
    print("stderr:" + marker, file=sys.stderr, flush=True)
    (root / f"ready-{os.getpid()}").touch()
    deadline = time.monotonic() + 240
    while not (root / "release").exists():
        assert time.monotonic() < deadline, "handoff barrier timed out"
        time.sleep(0.02)
"""

_API = """
import json
from pathlib import Path
import sys
from crucible.workflows.handoff import read_handoff
receipt = read_handoff(spec_dir=Path(sys.argv[1]), slice_id="s0", implementation_ref=sys.argv[2])
print(json.dumps(receipt.to_mapping()))
"""


def _prepare(root: Path, marker: str) -> None:
    repo = root / "repo"
    repo.mkdir(parents=True)
    (repo / "test_candidate.py").write_text(_PROJECT_TEST)
    _init_repo(repo)
    base = Spec.from_yaml(MINIMAL_YAML)
    runner = "crucible.common.runners.lang.python"
    base = replace(base, project_context=replace(
        base.project_context,
        base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=10,
        ).strip(),
        runners={"build": runner, "verify": runner},
        runner_parameters={
            "build_command": [
                sys.executable, "-I", "-c",
                "from pathlib import Path\nprint('build:' + Path('seed.txt').read_text())",
            ],
            "test_command": [
                sys.executable, "-I", "-B", "-m", "pytest", "-q", "-s",
                "--disable-plugin-autoload", "-p", "no:cacheprovider", "test_candidate.py",
            ],
        },
    ))
    dag = _spec_with_dag().tier_dag
    tier, = dag.tiers
    work = tier.slices[0]
    work = replace(work, directive=replace(work.directive, verify_mode="tests"))
    corpus = Corpus(root / "corpus")
    corpus.put_spec(base)
    tier = replace(tier, slices=(work,))
    corpus.put_spec(base.with_tier_dag(replace(dag, tiers=(tier,))))
    (repo / "seed.txt").write_text(marker + "\n")


@contextmanager
def _blocked_handoff(root: Path, attempt: str):
    log = root / f"{attempt}.stderr"
    with (root / f"{attempt}.stdout").open("wb") as out, log.open("wb") as err:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-m", "crucible", "handoff", "--strict-scope",
             "--spec", "corpus", "--slice", "s0", "--cwd", "repo"],
            cwd=root, stdout=out, stderr=err, start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 75
        while not (ready := list(root.glob("ready-*"))):
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.02)
        barrier, = ready
        child = psutil.Process(int(barrier.name.removeprefix("ready-")))
        barrier.unlink()
        assert proc.pid in {p.pid for p in child.parents()}
        yield proc, child
    finally:
        if proc.poll() is None:
            (root / "release").touch()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def _finish(root: Path, proc: subprocess.Popen, child: psutil.Process):
    (root / "release").touch()
    assert proc.wait(timeout=45) == 0, (root / "capture.stderr").read_text()
    assert not child.is_running()
    summary = json.loads((root / "capture.stdout").read_bytes())
    assert summary["strict_scope"] and summary["status"] == "complete"
    assert not summary["landed"]
    row, = summary["targets"]
    assert row["action"] == "recorded" and row["verify"] == "success"
    return row


def _check_receipt(root, marker, foreign, row, other):
    corpus = Corpus(root / "corpus")
    ref = row["implementation_ref"]
    cli = _inspect(corpus.spec_dir, "--implementation-ref", ref)
    assert cli.returncode == 0, cli.stderr
    api = subprocess.run(
        [sys.executable, "-I", "-c", _API, str(corpus.spec_dir), ref],
        cwd=root, text=True, capture_output=True, timeout=30, check=True,
    )
    receipt = json.loads(cli.stdout)
    assert receipt == json.loads(api.stdout)
    assert receipt["verification"] == "passed"
    assert receipt["tier_id"] == "t0" and receipt["slice_id"] == "s0"
    for key in ("implementation_ref", "diff_ref", "verification_evidence_ref"):
        assert receipt[key] == row[key] != other[key]
    swapped = _inspect(corpus.spec_dir, "--implementation-ref", other["implementation_ref"])
    assert swapped.returncode == 2 and not swapped.stdout
    for client in (cli, api, swapped):
        assert foreign not in client.stdout + client.stderr
        assert marker not in client.stdout + client.stderr

    evidence = load_verification_evidence(corpus, receipt["verification_evidence_ref"])
    assert evidence.verify.values["tests_passed"] == 1
    assert evidence.verify.values.get("tests_failed", 0) == 0
    assert f"+{marker}\n".encode() in corpus.get_artifact(receipt["diff_ref"])
    assert f"build:{marker}".encode() in corpus.get_artifact(evidence.build.raw_output_ref)
    output = corpus.get_artifact(evidence.verify.raw_output_ref)
    for channel in ("stdout", "stderr"):
        assert f"{channel}:{marker}".encode() in output
    for path in root.rglob("*"):
        assert foreign not in str(path.relative_to(root))
        if path.is_file():
            assert foreign.encode() not in path.read_bytes(), path


@pytest.mark.skipif(sys.platform != "linux", reason="Linux runner supervision and SIGINT")
def test_cancelled_strict_handoff_cannot_disturb_another_project(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    first, second = "candidate-amber", "candidate-indigo"
    _prepare(left, first)
    _prepare(right, second)

    with _blocked_handoff(right, "capture") as (survivor, survivor_test):
        with _blocked_handoff(left, "cancel") as (victim, victim_test):
            assert survivor_test.is_running() and victim_test.is_running()
            victim.send_signal(signal.SIGINT)
            assert victim.wait(timeout=45) in (-signal.SIGINT, 130)
            assert not victim_test.is_running()
            assert not Corpus(left / "corpus").latest_spec().implementation_refs
            assert survivor.poll() is None and survivor_test.is_running()

        with _blocked_handoff(left, "capture") as (retry, retry_test):
            right_row = _finish(right, survivor, survivor_test)
            assert retry.poll() is None and retry_test.is_running()
            left_row = _finish(left, retry, retry_test)

    _check_receipt(left, first, second, left_row, right_row)
    _check_receipt(right, second, first, right_row, left_row)
