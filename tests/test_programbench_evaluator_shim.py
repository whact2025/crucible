# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.evaluator_shim``.

Everything here is invented: a fake ``programbench`` package written by the
test (shaped after the evaluator's public functions, with a fake
distribution version), a fake Docker client, invented task ids, branch ids
and test names. No container, no network, no model.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from crucible.products.programbench import eval as pb_eval
from crucible.products.programbench import evaluator_shim as shim
from crucible.products.programbench.dataset import ProgramBenchTask

posix_only = pytest.mark.skipif(os.name != "posix", reason="needs POSIX process and file modes")

TASK = "acme__widget.abcdef1"
OTHER_TASK = "acme__gadget.1234567"
DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64
REVISION = "c" * 40
IMAGE_ID = "sha256:" + "d" * 64
SECRET_BRANCH = "f00dfacecafe"
SECRET_TEST = "tests.test_secret_behaviour.test_hidden_case"
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def _nonce(char: str = "1") -> str:
    return char * 64


# ---------- the fake evaluator package ----------

_FAKE_EVAL = '''
import json


class TestResult:
    def __init__(self, name, branch, status):
        self.name = name
        self.branch = branch
        self.status = status

    @property
    def is_resolved(self):
        return self.status == "passed"

    @property
    def full_name(self):
        return f"{self.branch}/{self.name}" if self.branch else self.name


class EvaluationResult:
    def __init__(self, test_results, error_code, test_branches, test_branch_errors, executable_hash):
        self.test_results = test_results
        self.error_code = error_code
        self.test_branches = test_branches
        self.test_branch_errors = test_branch_errors
        self.executable_hash = executable_hash

    @classmethod
    def model_validate_json(cls, text):
        data = json.loads(text)
        return cls(
            [TestResult(t["name"], t.get("branch", ""), t["status"]) for t in data["test_results"]],
            data.get("error_code"),
            data.get("test_branches", []),
            data.get("test_branch_errors", {}),
            data.get("executable_hash"),
        )

    def _with(self, results, branches=None, errors=None):
        return EvaluationResult(
            results,
            self.error_code,
            self.test_branches if branches is None else branches,
            self.test_branch_errors if errors is None else errors,
            self.executable_hash,
        )

    def for_branches(self, branches):
        if sorted(self.test_branches) == sorted(branches):
            return self
        keep = set(branches)
        return self._with(
            [t for t in self.test_results if t.branch in keep],
            list(branches),
            {b: e for b, e in self.test_branch_errors.items() if b in keep},
        )

    def only_expected(self, expected):
        if not expected:
            return self
        return self._with([t for t in self.test_results if t.full_name in expected])

    def without_ignored(self, ignored):
        if not ignored:
            return self
        return self._with([t for t in self.test_results if t.full_name not in ignored])
'''

_FAKE_LOAD_DATA = '''
import json
from pathlib import Path


def _scenario():
    return json.loads((Path(__file__).resolve().parent.parent / "scenario.json").read_text())


def load_all_instances(tasks_dir=None, *, include_tests=True):
    return _scenario()["instances"]


def get_active_branches(inst):
    return [name for name, info in (inst.get("branches") or {}).items() if not info.get("ignored")]


def get_expected_tests(inst):
    return {f"{b}/{n}" for b, info in (inst.get("branches") or {}).items() for n in info.get("tests") or []}


def get_ignored_tests(inst):
    out = set()
    for b, info in (inst.get("branches") or {}).items():
        for t in info.get("ignored_tests") or []:
            out.add(f"{b}/{t['name']}")
    return out
'''

_FAKE_SUBMISSION = '''
from programbench.eval.eval import EvaluationResult
from programbench.utils.load_data import (
    _scenario,
    get_active_branches,
    get_expected_tests,
    get_ignored_tests,
)


def test_results_map(eval_json, instance):
    result = EvaluationResult.model_validate_json(eval_json.read_text())
    result = (
        result.for_branches(get_active_branches(instance))
        .only_expected(get_expected_tests(instance))
        .without_ignored(get_ignored_tests(instance))
    )
    return {t.full_name: t.is_resolved for t in result.test_results}


def score_from_tests(tests, ignore=frozenset()):
    kept = [passed for name, passed in tests.items() if name not in ignore]
    return sum(kept) / len(kept) if kept else 0.0


def score_instance(eval_json, instance):
    override = _scenario().get("score_override")
    if override is not None:
        return override
    return score_from_tests(test_results_map(eval_json, instance))
'''

_FAKE_BATCH = '''
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from programbench.utils.load_data import _scenario

log = logging.getLogger(__name__)
quiet = logging.getLogger("programbench.eval.quiet")
quiet.propagate = False


def run_eval_batch(*, sources, force=False, filter_spec="", slice_spec="", workers=1,
                   branch_workers=1, docker_cpus=10, summarize_only=False,
                   image_tag="task_cleanroom_v6", output="", branch_retries=1):
    scenario = _scenario()
    source = Path(sources[0])
    seen = {
        "blob_dir_set": "PROGRAMBENCH_BLOB_DIR" in os.environ,
        "other_setting_set": "PROGRAMBENCH_DOCKER_ORG" in os.environ,
        "hf_revision": os.environ.get("PROGRAMBENCH_HF_REVISION"),
        "hf_home": os.environ.get("HF_HOME"),
        "force": force,
        "summarize_only": summarize_only,
        "image_tag": image_tag,
        "filter": filter_spec,
        "instances": sorted(p.name for p in source.iterdir()),
    }
    (source.parent / "fake-seen.json").write_text(json.dumps(seen))
    noise = scenario.get("noise")
    if noise:
        print("table row", noise)
        print("warning", noise, file=sys.stderr)
        log.warning("[%s] branch %s: tests missing", "task", noise)
    for call in scenario.get("docker_calls", []):
        subprocess.run([scenario["docker_bin"], *call], check=False)
    mode = scenario["mode"]
    if mode == "raise_timeout":
        raise subprocess.TimeoutExpired(["docker", "run"], 1)
    if mode in ("log_timeout", "log_timeout_unpropagated", "log_timeout_then_write"):
        try:
            raise subprocess.TimeoutExpired(["docker", "run"], 1)
        except Exception as exc:
            logger = quiet if mode == "log_timeout_unpropagated" else log
            logger.error("Error evaluating %s: %s", "task", exc, exc_info=True)
        if mode != "log_timeout_then_write":
            return None
    if mode == "raise_other":
        raise RuntimeError("evaluator failure " + (noise or ""))
    if mode == "none":
        return None
    iid = seen["instances"][0]
    (source / iid / f"{iid}.eval.json").write_text(json.dumps(scenario["eval"]))
    return None
'''


def _instance(task_id: str = TASK) -> dict[str, Any]:
    return {
        "instance_id": task_id,
        "branches": {
            SECRET_BRANCH: {
                "tests": [SECRET_TEST, "tests.test_b.test_two", "tests.test_c.test_three"],
                "ignored": False,
                "ignored_tests": [{"name": "tests.test_c.test_three", "reason": "gold_flaky"}],
            },
            "0badbadbad00": {"tests": ["tests.test_d.test_four"], "ignored": True},
        },
    }


def _eval_json(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "test_results": [
            {"name": SECRET_TEST, "branch": SECRET_BRANCH, "status": "passed"},
            {"name": "tests.test_b.test_two", "branch": SECRET_BRANCH, "status": "failure"},
            {"name": "tests.test_c.test_three", "branch": SECRET_BRANCH, "status": "failure"},
            {"name": "tests.test_d.test_four", "branch": "0badbadbad00", "status": "failure"},
            {"name": "tests.self_written", "branch": SECRET_BRANCH, "status": "passed"},
        ],
        "error_code": None,
        "test_branches": [SECRET_BRANCH, "0badbadbad00"],
        "test_branch_errors": {
            SECRET_BRANCH: [{"error_code": "results_read_failed", "error_details": "x"}],
            "0badbadbad00": [{"error_code": "results_read_failed", "error_details": "y"}],
        },
        "executable_hash": "9" * 64,
    }
    data.update(overrides)
    return data


def _write_fake_package(root: Path, scenario: dict[str, Any], *, version: str = "1.2.5") -> Path:
    files = {
        "programbench/__init__.py": "",
        "programbench/eval/__init__.py": "",
        "programbench/utils/__init__.py": "",
        "programbench/eval/eval.py": _FAKE_EVAL,
        "programbench/eval/eval_batch.py": _FAKE_BATCH,
        "programbench/submission.py": _FAKE_SUBMISSION,
        "programbench/utils/load_data.py": _FAKE_LOAD_DATA,
        f"programbench-{version}.dist-info/METADATA": (
            f"Metadata-Version: 2.1\nName: programbench\nVersion: {version}\n"
        ),
        "programbench/scenario.json": json.dumps(scenario),
    }
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return root


def _scenario(mode: str = "write", **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"mode": mode, "instances": [_instance()], "eval": _eval_json()}
    data.update(extra)
    return data


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    """Put a fake evaluator package on ``sys.path``; return a scenario setter."""

    root = tmp_path / "site"

    def forget() -> None:
        for name in list(sys.modules):
            if name == "programbench" or name.startswith("programbench."):
                sys.modules.pop(name, None)
        importlib.invalidate_caches()

    def install(scenario: dict[str, Any], version: str = "1.2.5") -> Path:
        _write_fake_package(root, scenario, version=version)
        forget()
        return root

    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    yield install
    forget()


# ---------- the fake docker client ----------


class FakeDocker:
    def __init__(self) -> None:
        self.repository = shim.image_repository(TASK)
        self.calls: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.digests_now = [f"{self.repository}@{DIGEST}"]
        self.image_id = IMAGE_ID
        self.containers: list[tuple[str, str, str]] = [
            ("1" * 64, "programbench-aaaaaaaaaaaa", f"{self.repository}:task_cleanroom_v6"),
            ("2" * 64, "unrelated-service", "library/other:latest"),
        ]
        self.images: list[tuple[str, str, str]] = [
            (f"programbench-compiled/{TASK}", "aaaaaaaaaaaa", "sha256:" + "3" * 64),
        ]
        self.failing: set[str] = set()
        # The image the shared tag names before the run; None: no such tag.
        self.prior_tag_id: str | None = None
        self.tagged = False
        # Whether the digest reference is in the local store before the pull.
        self.digest_present_before = False
        self.pulled = False
        self.removed: list[str] = []

    def __call__(self, args, timeout, environment):
        args = list(args)
        self.calls.append(args)
        self.environments.append(dict(environment))
        command = " ".join(args[:2]) if args[0] == "image" else args[0]
        if command in self.failing:
            return shim.DockerResult(1, b"")
        if command == "pull":
            self.pulled = True
            self.removed = [item for item in self.removed if item != args[-1]]
        if command == "tag":
            self.tagged = args[1].startswith(f"{self.repository}@")
            self.removed = [item for item in self.removed if item != args[2]]
        if command == "image inspect" and args[-1] in self.removed:
            return shim.DockerResult(1, b"")
        if (
            command == "image inspect"
            and "@" in args[-1]
            and not (self.pulled or self.digest_present_before)
        ):
            return shim.DockerResult(1, b"")
        if command == "image inspect" and args[-1].endswith(":task_cleanroom_v6") and not self.tagged:
            if self.prior_tag_id is None:
                return shim.DockerResult(1, b"")
            payload = [{"Id": self.prior_tag_id, "RepoDigests": [f"{self.repository}@{OTHER_DIGEST}"]}]
            return shim.DockerResult(0, json.dumps(payload).encode())
        if command == "image inspect":
            payload = [{"Id": self.image_id, "RepoDigests": list(self.digests_now)}]
            return shim.DockerResult(0, json.dumps(payload).encode())
        if command == "ps":
            text = "".join(f"{a}\t{b}\t{c}\n" for a, b, c in self.containers)
            return shim.DockerResult(0, text.encode())
        if command == "image ls":
            text = "".join(f"{a}\t{b}\t{c}\n" for a, b, c in self.images)
            return shim.DockerResult(0, text.encode())
        if command == "rm":
            self.containers = [c for c in self.containers if c[0] != args[-1]]
        if command == "image rm":
            self.images = [i for i in self.images if f"{i[0]}:{i[1]}" != args[-1]]
            self.removed.append(args[-1])
            if args[-1] == f"{self.repository}:task_cleanroom_v6":
                self.tagged = False
            if args[-1].startswith(f"{self.repository}@"):
                self.pulled = False
        return shim.DockerResult(0, b"")

    def commands(self) -> list[str]:
        return [" ".join(call[:2]) if call[0] == "image" else call[0] for call in self.calls]

    def leave_objects(self) -> None:
        """What a run of the evaluator leaves behind, plus a stranger's objects."""

        self.containers.append(
            ("4" * 64, "programbench-bbbbbbbbbbbb", f"programbench-compiled/{TASK}:bbbbbbbbbbbb")
        )
        self.containers.append(
            ("5" * 64, "programbench-cccccccccccc", f"{shim.image_repository(OTHER_TASK)}:task_cleanroom_v6")
        )
        self.images.append((f"programbench-compiled/{TASK}", "bbbbbbbbbbbb", "sha256:" + "6" * 64))
        self.images.append((f"programbench-compiled/{OTHER_TASK}", "cccccccccccc", "sha256:" + "7" * 64))


def _pinned_references(docker: FakeDocker) -> list[str]:
    return [f"{docker.repository}:task_cleanroom_v6", f"{docker.repository}@{DIGEST}"]


def _evaluator_object_removals(docker: FakeDocker) -> list[list[str]]:
    """Removals of evaluator containers and compiled images, not of the task image."""

    pinned = _pinned_references(docker)
    return [
        call
        for call in docker.calls
        if call[0] == "rm" or (call[:2] == ["image", "rm"] and call[-1] not in pinned)
    ]


def _task_image_removals(docker: FakeDocker) -> list[str]:
    pinned = _pinned_references(docker)
    return [call[-1] for call in docker.calls if call[:2] == ["image", "rm"] and call[-1] in pinned]


# ---------- in-process harness ----------


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.quarantine = tmp_path / "quarantine"
        self.quarantine.mkdir(mode=0o700)
        os.chmod(self.quarantine, 0o700)
        self.ledger = tmp_path / "ledger.jsonl"
        self.archive = tmp_path / "submission.tar.gz"
        self.archive.write_bytes(b"invented archive bytes")
        self.docker = FakeDocker()
        self.version: str | None = "1.2.5"
        self.scoring_step = True
        self.environ = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/nonexistent",
            "PROGRAMBENCH_BLOB_DIR": "/srv/blobs",
            "PROGRAMBENCH_DOCKER_ORG": "elsewhere",
            "UNRELATED_SETTING": "x",
        }
        self.launches: list[shim.EvaluatorLaunch] = []
        self.on_launch: Callable[[shim.EvaluatorLaunch], str] = self.child_in_process
        self.shim_path = Path(shim.__file__)

    def child_in_process(self, launch: shim.EvaluatorLaunch) -> str:
        saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(launch.environment)
        try:
            shim.child_main([str(launch.attempt_dir), launch.task_id])
        finally:
            os.environ.clear()
            os.environ.update(saved)
        return "completed"

    def launch(self, launch: shim.EvaluatorLaunch) -> str:
        self.launches.append(launch)
        return self.on_launch(launch)

    def effects(self) -> shim.ShimEffects:
        ticks = iter(NOW + timedelta(seconds=index) for index in range(1000))
        return shim.ShimEffects(
            docker=self.docker,
            launch=self.launch,
            version=lambda: self.version,
            now=lambda: next(ticks),
            environ=self.environ,
            shim_path=self.shim_path,
            scoring_step=lambda: self.scoring_step,
        )

    def argv(self, nonce: str = _nonce(), *, arm: str = "B", reason: str | None = None) -> list[str]:
        argv = [
            "evaluate",
            "--task-id", TASK,
            "--arm", arm,
            "--attempt-nonce", nonce,
            "--archive", str(self.archive),
            "--image-digest", DIGEST,
            "--tests-revision", REVISION,
            "--quarantine", str(self.quarantine),
            "--ledger", str(self.ledger),
        ]
        if reason is not None:
            argv += ["--repeat-reason", reason]
        return argv

    def run(self, nonce: str = _nonce(), **kwargs: Any) -> tuple[int, dict[str, Any]]:
        return shim.run(self.argv(nonce, **kwargs), self.effects())

    def attempt_dir(self, nonce: str = _nonce()) -> Path:
        return self.quarantine / f"attempt-{nonce}"

    def ledger_records(self) -> list[dict[str, Any]]:
        if not self.ledger.exists():
            return []
        return [json.loads(line) for line in self.ledger.read_text().splitlines()]


@pytest.fixture
def harness(tmp_path, fake_package):
    fake_package(_scenario())
    return Harness(tmp_path)


def _attempt_for(h: Harness, nonce: str = _nonce(), arm: str = "B") -> pb_eval.Attempt:
    return pb_eval.Attempt(
        nonce=nonce,
        task_id=TASK,
        arm=arm,
        archive_sha256=hashlib.sha256(h.archive.read_bytes()).hexdigest(),
        image_digest=DIGEST,
        programbench_version="1.2.5",
        tests_revision=REVISION,
        shim_sha256=pb_eval.shim_file_sha256(),
        issued_at=NOW,
    )


# ---------- pure parts ----------


def test_image_repository_matches_the_task_loader_rule():
    for task_id in (TASK, OTHER_TASK, "a-b__c.d_e.0000000"):
        task = ProgramBenchTask(
            task_id=task_id,
            repository="x/y",
            commit="0" * 40,
            language="c",
            difficulty=None,
            reference_hashes=(),
            task_yaml_sha256="0" * 64,
        )
        assert shim.image_repository(task_id) == task.image_repository


def test_closed_sets_agree_with_the_ingesting_side():
    assert set(shim.LINE_FIELDS) == pb_eval.SHIM_LINE_FIELDS
    assert len(shim.LINE_FIELDS) == len(set(shim.LINE_FIELDS))
    assert shim.HARNESS_FAILURES == pb_eval.HARNESS_FAILURES
    assert shim.TOP_ERROR_CODES == pb_eval.TOP_ERROR_CODES
    assert shim.ARMS == pb_eval.ARMS
    assert shim.SUPPORTED_PROGRAMBENCH_VERSION == pb_eval.SUPPORTED_PROGRAMBENCH_VERSION
    assert shim.OTHER_ERROR_CODE == pb_eval.OTHER_ERROR_CODE


def test_shim_imports_only_the_standard_library():
    tree = ast.parse(Path(shim.__file__).read_text())
    top_level: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "crucible" not in top_level
    assert top_level - set(sys.stdlib_module_names) == {"programbench"}
    module_level = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "programbench" not in module_level


def _valid_argv() -> list[str]:
    return [
        "evaluate",
        "--task-id", TASK,
        "--arm", "A",
        "--attempt-nonce", _nonce(),
        "--archive", "/x/submission.tar.gz",
        "--image-digest", DIGEST,
        "--tests-revision", REVISION,
        "--quarantine", "/x/q",
        "--ledger", "/x/ledger.jsonl",
    ]


def test_arguments_parse():
    args = shim.parse_arguments(_valid_argv() + ["--timeout-seconds", "600", "--repeat-reason", "rerun after host fault"])
    assert args.task_id == TASK
    assert args.timeout_seconds == 600
    assert args.repeat_reason == "rerun after host fault"
    assert shim.parse_arguments(_valid_argv()).timeout_seconds == shim.DEFAULT_TIMEOUT_SECONDS


def _replace(argv: list[str], option: str, value: str) -> list[str]:
    out = list(argv)
    out[out.index(option) + 1] = value
    return out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["check"],
        _valid_argv()[:-1],
        _valid_argv()[:-2],
        _valid_argv() + ["--unknown", "x"],
        _valid_argv() + ["--arm", "A"],
        _valid_argv() + ["--timeout-seconds", "59"],
        _valid_argv() + ["--timeout-seconds", "172801"],
        _valid_argv() + ["--timeout-seconds", "0600"],
        _valid_argv() + ["--timeout-seconds", "-60"],
        _valid_argv() + ["--repeat-reason", ""],
        _valid_argv() + ["--repeat-reason", "line\nbreak"],
        _valid_argv() + ["--repeat-reason", "x" * 201],
        _replace(_valid_argv(), "--task-id", "Acme__widget.abcdef1"),
        _replace(_valid_argv(), "--task-id", "acme_widget.abcdef1"),
        _replace(_valid_argv(), "--arm", "D"),
        _replace(_valid_argv(), "--arm", "a"),
        _replace(_valid_argv(), "--attempt-nonce", "1" * 63),
        _replace(_valid_argv(), "--attempt-nonce", "G" * 64),
        _replace(_valid_argv(), "--image-digest", "a" * 64),
        _replace(_valid_argv(), "--image-digest", "sha256:" + "A" * 64),
        _replace(_valid_argv(), "--tests-revision", "main"),
        _replace(_valid_argv(), "--archive", "relative/submission.tar.gz"),
        _replace(_valid_argv(), "--quarantine", ""),
    ],
)
def test_bad_arguments_are_refused(argv):
    with pytest.raises(shim.ShimRefusal) as caught:
        shim.parse_arguments(argv)
    assert caught.value.code == "bad_arguments"


def test_environment_is_an_allowlist_without_blob_dir(tmp_path):
    environment = shim.build_evaluator_environment(
        {
            "PATH": "/bin",
            "PROGRAMBENCH_BLOB_DIR": "/srv/blobs",
            "PROGRAMBENCH_DOCKER_CPUS": "2",
            "PROGRAMBENCH_HF_REVISION": "main",
            "HF_HOME": "/shared/hf",
            "SOME_TOKEN": "value",
        },
        hf_home=tmp_path / "hf",
        temporary=tmp_path / "tmp",
        tests_revision=REVISION,
    )
    assert "PROGRAMBENCH_BLOB_DIR" not in environment
    assert "PROGRAMBENCH_DOCKER_CPUS" not in environment
    assert "SOME_TOKEN" not in environment
    assert environment["PROGRAMBENCH_HF_REVISION"] == REVISION
    assert environment["HF_HOME"] == str(tmp_path / "hf")
    assert environment["TMPDIR"] == str(tmp_path / "tmp")
    assert environment["PATH"] == "/bin"


# ---------- one evaluation, in process ----------


@posix_only
def test_evaluated_line_has_exactly_the_closed_keys(harness):
    code, line = harness.run()
    assert code == 0
    assert list(line) == list(shim.LINE_FIELDS)
    assert line["status"] == "evaluated"
    assert line["harness_failure"] is None
    # Two tests count: one hidden test is ignored, one branch is ignored and
    # a self-written test is not expected.
    assert (line["n_tests"], line["n_passed"]) == (2, 1)
    assert line["score"] == "1/2"
    assert line["resolved"] is False
    assert line["near"] is False
    assert line["n_branch_errors"] == 1
    assert line["top_error_code"] is None
    assert line["executable_hash"] == "9" * 64
    assert line["archive_sha256"] == hashlib.sha256(b"invented archive bytes").hexdigest()
    assert line["shim_sha256"] == hashlib.sha256(Path(shim.__file__).read_bytes()).hexdigest()
    sealed = harness.attempt_dir() / "run" / TASK / f"{TASK}.eval.json"
    assert line["eval_json_sha256"] == hashlib.sha256(sealed.read_bytes()).hexdigest()
    text = json.dumps(line)
    for secret in (SECRET_BRANCH, SECRET_TEST, str(harness.quarantine)):
        assert secret not in text
    # The receiving side accepts it as bound to the issued attempt.
    bound = pb_eval.ingest(shim._canonical(line) + "\n", _attempt_for(harness))
    assert bound.result.tests_counted == 2


@posix_only
def test_run_directory_is_private_and_holds_the_hashed_bytes(harness):
    harness.run()
    attempt_dir = harness.attempt_dir()
    assert attempt_dir.stat().st_mode & 0o777 == 0o700
    copied = attempt_dir / "run" / TASK / "submission.tar.gz"
    assert copied.read_bytes() == harness.archive.read_bytes()
    seen = json.loads((attempt_dir / "fake-seen.json").read_text())
    assert seen["force"] is False
    assert seen["summarize_only"] is False
    assert seen["image_tag"] == "task_cleanroom_v6"
    assert seen["instances"] == [TASK]


@posix_only
def test_blob_dir_in_the_parent_never_reaches_the_evaluator(harness):
    harness.run()
    (launch,) = harness.launches
    assert "PROGRAMBENCH_BLOB_DIR" not in launch.environment
    assert "PROGRAMBENCH_DOCKER_ORG" not in launch.environment
    assert "UNRELATED_SETTING" not in launch.environment
    assert launch.environment["HF_HOME"].startswith(str(harness.attempt_dir()))
    seen = json.loads((harness.attempt_dir() / "fake-seen.json").read_text())
    assert seen["blob_dir_set"] is False
    assert seen["other_setting_set"] is False
    assert seen["hf_revision"] == REVISION
    for environment in harness.docker.environments:
        assert "PROGRAMBENCH_BLOB_DIR" not in environment


@posix_only
def test_version_gate_refuses_before_any_work(harness):
    harness.version = "1.2.4"
    assert harness.run() == (2, {"refusal": "version_mismatch", "status": "refused"})
    harness.version = None
    assert harness.run() == (2, {"refusal": "package_missing", "status": "refused"})
    assert harness.docker.calls == []
    assert not harness.ledger.exists()
    assert not harness.attempt_dir().exists()


@posix_only
def test_ledger_is_one_shot_per_task_and_arm(harness):
    assert harness.run(_nonce("1"))[1]["status"] == "evaluated"
    code, refusal = harness.run(_nonce("2"))
    assert (code, refusal) == (2, {"refusal": "ledger_repeat", "status": "refused"})
    assert not harness.attempt_dir(_nonce("2")).exists()
    # Another arm of the same task is a separate attempt.
    assert harness.run(_nonce("3"), arm="C")[0] == 0
    # A recorded reason allows the repeat, and the reason is kept.
    code, line = harness.run(_nonce("4"), reason="host fault, rerun approved")
    assert code == 0 and line["status"] == "evaluated"
    started = [r for r in harness.ledger_records() if r["event"] == "started"]
    assert [r["repeat_reason"] for r in started] == [None, None, "host fault, rerun approved"]
    finished = [r for r in harness.ledger_records() if r["event"] == "finished"]
    assert len(finished) == 3


@posix_only
def test_reason_without_a_repeat_and_a_reused_nonce_are_refused(harness, tmp_path):
    assert harness.run(reason="nothing to repeat")[1]["refusal"] == "ledger_unexpected_reason"
    harness.run(_nonce("1"))
    other = tmp_path / "second-quarantine"
    other.mkdir(mode=0o700)
    harness.quarantine = other
    code, refusal = harness.run(_nonce("1"), arm="C")
    assert (code, refusal["refusal"]) == (2, "ledger_nonce_reused")


@posix_only
def test_a_crash_still_consumes_the_attempt(harness):
    def crash(_launch):
        raise RuntimeError("evaluator exploded with " + SECRET_TEST)

    harness.on_launch = crash
    code, line = harness.run(_nonce("1"))
    assert code == 0
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "internal")
    assert SECRET_TEST not in json.dumps(line)
    detail = (harness.attempt_dir(_nonce("1")) / "shim-internal.txt").read_text()
    assert "RuntimeError" in detail
    events = [r["event"] for r in harness.ledger_records()]
    assert events == ["started", "finished"]
    assert harness.run(_nonce("2"))[1]["refusal"] == "ledger_repeat"


@posix_only
def test_a_hard_crash_leaves_a_started_record_that_still_counts(harness):
    shim.append_ledger(
        harness.ledger,
        {
            "event": "started",
            "attempt_nonce": _nonce("9"),
            "iid": TASK,
            "arm": "B",
            "archive_sha256": "0" * 64,
            "image_digest": DIGEST,
            "hf_revision": REVISION,
            "repeat_reason": None,
            "at": "2026-01-01T00:00:00.000000Z",
        },
    )
    assert harness.run(_nonce("1"))[1]["refusal"] == "ledger_repeat"


_STARTED = {
    "event": "started",
    "attempt_nonce": "8" * 64,
    "iid": TASK,
    "arm": "B",
    "archive_sha256": "0" * 64,
    "image_digest": DIGEST,
    "hf_revision": REVISION,
    "repeat_reason": None,
    "at": "2026-01-01T00:00:00.000000Z",
}


def _line_text(record: dict[str, Any]) -> bytes:
    return (json.dumps(record) + "\n").encode()


@posix_only
@pytest.mark.parametrize(
    "content",
    [
        b"not json\n",
        _line_text(_STARTED)[:-1],
        _line_text({**_STARTED, "extra": 1}),
        _line_text({**_STARTED, "arm": "D"}),
        _line_text({**_STARTED, "at": "2026-01-01T00:00:00Z"}),
        _line_text({**_STARTED, "repeat_reason": True}),
        _line_text({**_STARTED, "repeat_reason": "a reason on a first attempt"}),
        _line_text(_STARTED) + _line_text(_STARTED),
        _line_text(_STARTED) + _line_text({**_STARTED, "attempt_nonce": "7" * 64}),
        _line_text({"event": "finished", "attempt_nonce": "8" * 64, "status": "evaluated", "harness_failure": None, "at": _STARTED["at"]}),
        _line_text(_STARTED)
        + _line_text({"event": "finished", "attempt_nonce": "8" * 64, "status": "evaluated", "harness_failure": "timeout", "at": _STARTED["at"]}),
        _line_text(_STARTED)
        + 2 * _line_text({"event": "finished", "attempt_nonce": "8" * 64, "status": "harness_failed", "harness_failure": "timeout", "at": _STARTED["at"]}),
        b'{"event":"started","event":"started"}\n',
        b"\n",
        b"[]\n",
    ],
)
def test_a_malformed_ledger_is_a_refusal(harness, content):
    harness.ledger.write_bytes(content)
    assert harness.run() == (2, {"refusal": "ledger_malformed", "status": "refused"})
    assert harness.docker.calls == []
    assert harness.ledger.read_bytes() == content


@posix_only
def test_a_ledger_symlink_is_a_refusal(harness, tmp_path):
    target = tmp_path / "elsewhere.jsonl"
    target.write_bytes(b"")
    harness.ledger.symlink_to(target)
    assert harness.run()[1]["refusal"] == "ledger_malformed"


@posix_only
def test_unsafe_quarantine_archive_and_existing_run_directory_are_refused(harness, tmp_path):
    os.chmod(harness.quarantine, 0o750)
    assert harness.run()[1]["refusal"] == "quarantine_unsafe"
    os.chmod(harness.quarantine, 0o700)
    link = tmp_path / "link.tar.gz"
    link.symlink_to(harness.archive)
    harness.archive = link
    assert harness.run()[1]["refusal"] == "archive_unsafe"
    empty = tmp_path / "empty.tar.gz"
    empty.write_bytes(b"")
    harness.archive = empty
    assert harness.run()[1]["refusal"] == "archive_unsafe"
    harness.archive = tmp_path / "submission.tar.gz"
    harness.attempt_dir().mkdir()
    assert harness.run()[1]["refusal"] == "run_directory_exists"
    assert not harness.ledger.exists()


@posix_only
def test_image_is_pulled_by_digest_tagged_and_checked_before_and_after(harness):
    harness.run()
    repository = shim.image_repository(TASK)
    assert ["pull", "--quiet", f"{repository}@{DIGEST}"] in harness.docker.calls
    assert ["tag", f"{repository}@{DIGEST}", f"{repository}:task_cleanroom_v6"] in harness.docker.calls
    commands = harness.docker.commands()
    # For the image the shared tag names before the run, for the digest
    # reference before the pull, for the checks before and after the
    # evaluation, and once per reference before it is removed again.
    assert commands.count("image inspect") == 6
    first_check = commands.index("image inspect", commands.index("tag"))
    assert commands.index("image inspect") < commands.index("pull") < commands.index("tag") < first_check


@posix_only
def test_a_digest_mismatch_before_the_run_stops_it(harness):
    harness.docker.digests_now = [f"{harness.docker.repository}@{OTHER_DIGEST}"]
    code, line = harness.run()
    assert code == 0
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "digest_mismatch")
    assert harness.launches == []
    assert line["n_tests"] is None and line["score"] is None


@posix_only
def test_a_failed_pull_is_a_docker_failure(harness):
    harness.docker.failing.add("pull")
    line = harness.run()[1]
    assert line["harness_failure"] == "docker_failed"
    assert harness.launches == []


@posix_only
@pytest.mark.parametrize("change", ["digest", "image_id", "inspect_fails"])
def test_a_digest_that_changes_during_the_run_is_a_mismatch(harness, change):
    def evaluate_then_change(launch):
        outcome = harness.child_in_process(launch)
        if change == "digest":
            harness.docker.digests_now = [f"{harness.docker.repository}@{OTHER_DIGEST}"]
        elif change == "image_id":
            harness.docker.image_id = "sha256:" + "f" * 64
        else:
            harness.docker.failing.add("image inspect")
        return outcome

    harness.on_launch = evaluate_then_change
    line = harness.run()[1]
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "digest_mismatch")
    assert line["n_tests"] is None and line["resolved"] is None
    # The result file exists and stays sealed; only its hash is reported.
    assert line["eval_json_present"] is True


@posix_only
def test_a_missing_result_file_is_never_zero_counts(harness, fake_package):
    fake_package(_scenario("none"))
    line = harness.run()[1]
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "missing_result")
    assert line["eval_json_present"] is False and line["eval_json_sha256"] is None
    assert line["n_tests"] is None and line["n_passed"] is None


@posix_only
def test_an_evaluator_exception_is_internal_and_its_text_stays_inside(harness, fake_package):
    fake_package(_scenario("raise_other", noise=SECRET_BRANCH))
    line = harness.run()[1]
    assert line["harness_failure"] == "internal"
    assert SECRET_BRANCH not in json.dumps(line)
    detail = (harness.attempt_dir() / "child-internal.txt").read_text()
    assert SECRET_BRANCH in detail


@posix_only
@pytest.mark.parametrize("mode", ["raise_timeout", "log_timeout"])
def test_a_timeout_inside_the_package_is_a_timeout(harness, fake_package, mode):
    fake_package(_scenario(mode))
    line = harness.run()[1]
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "timeout")


@posix_only
def test_the_shim_timeout_is_a_timeout(harness):
    harness.on_launch = lambda _launch: "timeout"
    line = harness.run()[1]
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "timeout")
    assert harness.launches[0].timeout_seconds == float(shim.DEFAULT_TIMEOUT_SECONDS)


@posix_only
def test_an_unknown_error_code_is_reported_as_other(harness, fake_package):
    fake_package(_scenario(eval=_eval_json(error_code=f"weird_{SECRET_BRANCH}_failed")))
    line = harness.run()[1]
    assert line["top_error_code"] == "other"
    assert SECRET_BRANCH not in json.dumps(line)


@posix_only
def test_a_known_error_code_passes_through(harness, fake_package):
    failing = [
        {"name": SECRET_TEST, "branch": SECRET_BRANCH, "status": "not_run"},
        {"name": "tests.test_b.test_two", "branch": SECRET_BRANCH, "status": "not_run"},
    ]
    fake_package(_scenario(eval=_eval_json(error_code="compile_failed", test_results=failing, executable_hash=None)))
    line = harness.run()[1]
    assert (line["status"], line["top_error_code"]) == ("evaluated", "compile_failed")
    assert (line["n_tests"], line["n_passed"], line["executable_hash"]) == (2, 0, None)


@posix_only
def test_no_counted_tests_and_a_disagreeing_score_are_harness_failures(harness, fake_package):
    fake_package(_scenario(eval=_eval_json(test_results=[])))
    assert harness.run(_nonce("1"))[1]["harness_failure"] == "no_counted_tests"
    fake_package(_scenario(score_override=0.75))
    assert harness.run(_nonce("2"), arm="C")[1]["harness_failure"] == "score_disagreement"


@posix_only
@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{}",
        b'{"outcome":"scored","n_tests":1,"n_passed":2,"n_branch_errors":0,"top_error_code":null,"executable_hash":null}',
        b'{"outcome":"scored","n_tests":true,"n_passed":0,"n_branch_errors":0,"top_error_code":null,"executable_hash":null}',
        b'{"outcome":"scored","n_tests":1,"n_passed":0,"n_branch_errors":0,"top_error_code":"made_up","executable_hash":null}',
        b'{"outcome":"timeout","n_tests":1,"n_passed":null,"n_branch_errors":null,"top_error_code":null,"executable_hash":null}',
        b'{"outcome":"novel","n_tests":null,"n_passed":null,"n_branch_errors":null,"top_error_code":null,"executable_hash":null}',
    ],
)
def test_an_unusable_child_result_is_internal(tmp_path, content):
    (tmp_path / "child-result.json").write_bytes(content)
    assert shim.read_child_result(tmp_path)["outcome"] == "internal"


def test_a_missing_child_result_is_internal(tmp_path):
    assert shim.read_child_result(tmp_path)["outcome"] == "internal"


def _scenario_creating_objects(tmp_path: Path) -> dict[str, Any]:
    """The evaluator's own ``docker`` commands name one container and one compiled image."""

    return _scenario(
        docker_bin=str(_fake_docker_bin(tmp_path)),
        docker_calls=[
            ["run", "-d", "--name", "programbench-bbbbbbbbbbbb", "x", "sleep", "2h"],
            ["commit", "4" * 12, f"programbench-compiled/{TASK}:bbbbbbbbbbbb"],
        ],
    )


@posix_only
def test_cleanup_removes_only_objects_this_run_created(harness, fake_package, tmp_path):
    fake_package(_scenario_creating_objects(tmp_path))

    def evaluate_and_leave_objects(launch):
        harness.docker.leave_objects()
        return harness.child_in_process(launch)

    harness.on_launch = evaluate_and_leave_objects
    assert harness.run()[1]["status"] == "evaluated"
    removals = _evaluator_object_removals(harness.docker)
    assert removals == [
        ["rm", "--force", "4" * 64],
        ["image", "rm", f"programbench-compiled/{TASK}:bbbbbbbbbbbb"],
    ]
    remaining = {container[0] for container in harness.docker.containers}
    assert {"1" * 64, "2" * 64, "5" * 64} <= remaining
    assert all("prune" not in call for call in harness.docker.calls)


@posix_only
def test_cleanup_runs_after_a_crash_too(harness, fake_package, tmp_path):
    fake_package(_scenario_creating_objects(tmp_path))

    def leave_then_crash(launch):
        harness.docker.leave_objects()
        harness.child_in_process(launch)
        raise RuntimeError("boom")

    harness.on_launch = leave_then_crash
    assert harness.run()[1]["harness_failure"] == "internal"
    assert ["rm", "--force", "4" * 64] in harness.docker.calls


@posix_only
def test_objects_are_left_in_place_when_the_child_recorded_none(harness):
    def leave_then_crash(_launch):
        harness.docker.leave_objects()
        raise RuntimeError("boom")

    harness.on_launch = leave_then_crash
    assert harness.run()[1]["harness_failure"] == "internal"
    assert _evaluator_object_removals(harness.docker) == []
    assert "left in place" in (harness.attempt_dir() / "shim-internal.txt").read_text()


def test_docker_objects_are_read_only_from_docker_argv():
    named = shim.docker_objects_named(
        TASK,
        [
            "/usr/bin/docker", "run", "-d", "--name", "programbench-0123456789ab",
            "--name=programbench-ba9876543210", "img", "sleep", "2h",
        ],
    )
    assert named == ["container programbench-0123456789ab", "container programbench-ba9876543210"]
    commit = shim.docker_objects_named(TASK, ["docker", "commit", "x", f"programbench-compiled/{TASK}:0123456789ab"])
    assert commit == [f"image programbench-compiled/{TASK}:0123456789ab"]
    assert shim.docker_objects_named(TASK, ["podman", "run", "--name", "programbench-0123456789ab"]) == []
    assert shim.docker_objects_named(TASK, ["docker", "commit", "x", f"programbench-compiled/{OTHER_TASK}:0123456789ab"]) == []
    assert shim.docker_objects_named(TASK, ["docker", "run", "--name", "someone-else"]) == []


@posix_only
def test_a_failed_listing_before_the_run_stops_it(harness):
    harness.docker.failing.add("ps")
    line = harness.run()[1]
    assert line["harness_failure"] == "docker_failed"
    assert harness.launches == []
    assert all(call[0] != "rm" for call in harness.docker.calls)


# ---------- real processes ----------


def _run_file(argv: list[str], *, python: str = sys.executable, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [python, "-I", shim.__file__, *argv],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=120,
        check=False,
    )


def test_the_file_runs_isolated_without_crucible(tmp_path):
    env = {"PATH": os.environ.get("PATH", "")}
    completed = _run_file([], env=env, cwd=tmp_path)
    assert completed.returncode == 2
    assert json.loads(completed.stdout) == {"refusal": "bad_arguments", "status": "refused"}
    assert completed.stderr == ""
    completed = _run_file(_valid_argv(), env=env, cwd=tmp_path)
    assert completed.returncode == 2
    assert json.loads(completed.stdout) == {"refusal": "package_missing", "status": "refused"}
    assert completed.stderr == ""


@posix_only
def test_launch_kills_the_child_group_on_timeout(tmp_path):
    stand_in = tmp_path / "stand_in.py"
    marker = tmp_path / "grandchild.pid"
    stand_in.write_text(
        textwrap.dedent(
            f"""
            import os, signal, subprocess, sys
            child = subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"])
            with open({str(marker)!r}, "w") as handle:
                handle.write(str(child.pid))
            signal.pause()
            """
        )
    )
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    outcome = shim.launch_evaluator(
        shim.EvaluatorLaunch(
            attempt_dir=attempt_dir,
            task_id=TASK,
            environment={"PATH": os.environ.get("PATH", "")},
            timeout_seconds=2.0,
            shim_path=stand_in,
        )
    )
    assert outcome == "timeout"
    pid = int(marker.read_text())
    status = Path(f"/proc/{pid}/status")
    deadline = time.monotonic() + 10.0

    def alive() -> bool:
        try:
            return "zombie" not in status.read_text()
        except OSError:
            return False

    while alive() and time.monotonic() < deadline:
        os.sched_yield()
    assert not alive()


_FAKE_DOCKER_SCRIPT = '''#!{python}
import json, sys
STATE = {state!r}
args = sys.argv[1:]
data = json.load(open(STATE))
data["calls"].append(args)
command = " ".join(args[:2]) if args[0] == "image" else args[0]
out = ""
if command == "image inspect":
    out = json.dumps([{{"Id": data["image_id"], "RepoDigests": data["digests"]}}])
elif command == "ps":
    out = "".join("\\t".join(c) + "\\n" for c in data["containers"])
elif command == "image ls":
    out = ""
elif command == "rm":
    data["containers"] = [c for c in data["containers"] if c[0] != args[-1]]
elif command == "run":
    data["containers"].append(["e" * 64, args[args.index("--name") + 1], args[-3]])
json.dump(data, open(STATE, "w"))
sys.stdout.write(out)
'''


@posix_only
def test_end_to_end_as_a_real_isolated_process_keeps_output_clean(tmp_path):
    venv = tmp_path / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    python = venv / "bin" / "python"
    site = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    state = tmp_path / "docker-state.json"
    repository = shim.image_repository(TASK)
    state.write_text(
        json.dumps(
            {
                "calls": [],
                "image_id": IMAGE_ID,
                "digests": [f"{repository}@{DIGEST}"],
                "containers": [],
            }
        )
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    _write_fake_package(
        site,
        _scenario(
            noise=SECRET_BRANCH,
            docker_bin=str(docker),
            docker_calls=[
                ["run", "-d", "--name", "programbench-0123456789ab", f"{repository}:task_cleanroom_v6", "sleep", "2h"],
            ],
        ),
    )
    docker.write_text(_FAKE_DOCKER_SCRIPT.format(python=sys.executable, state=str(state)))
    docker.chmod(0o755)
    quarantine = tmp_path / "quarantine"
    quarantine.mkdir(mode=0o700)
    os.chmod(quarantine, 0o700)
    archive = tmp_path / "submission.tar.gz"
    archive.write_bytes(b"invented archive bytes")
    argv = [
        "evaluate",
        "--task-id", TASK,
        "--arm", "A",
        "--attempt-nonce", _nonce("5"),
        "--archive", str(archive),
        "--image-digest", DIGEST,
        "--tests-revision", REVISION,
        "--quarantine", str(quarantine),
        "--ledger", str(tmp_path / "ledger.jsonl"),
        "--timeout-seconds", "120",
    ]
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
        "PROGRAMBENCH_BLOB_DIR": str(tmp_path / "blobs"),
    }
    completed = _run_file(argv, python=str(python), env=env, cwd=tmp_path)
    assert completed.returncode == 0, completed.stdout
    assert completed.stderr == ""
    lines = completed.stdout.splitlines()
    assert len(lines) == 1
    line = json.loads(lines[0])
    assert list(line) == sorted(shim.LINE_FIELDS)
    assert line["status"] == "evaluated"
    assert (line["n_tests"], line["n_passed"]) == (2, 1)
    assert SECRET_BRANCH not in completed.stdout
    attempt_dir = quarantine / f"attempt-{_nonce('5')}"
    assert SECRET_BRANCH in (attempt_dir / "evaluator.stdout").read_text()
    assert SECRET_BRANCH in (attempt_dir / "evaluator.stderr").read_text()
    seen = json.loads((attempt_dir / "fake-seen.json").read_text())
    assert seen["blob_dir_set"] is False
    assert seen["hf_revision"] == REVISION
    calls = json.loads(state.read_text())["calls"]
    assert ["rm", "--force", "e" * 64] in calls
    parsed = pb_eval.parse_shim_line(lines[0])
    assert parsed.shim_sha256 == pb_eval.shim_file_sha256()


# ---------- concurrency, attribution, interruption ----------


def _fake_docker_bin(tmp_path: Path) -> Path:
    """A ``docker`` stand-in that does nothing; the evaluator's calls are seen by name only."""

    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir(exist_ok=True)
    docker = bin_dir / "docker"
    docker.write_text("#!/bin/sh\nexit 0\n")
    docker.chmod(0o755)
    return docker


@posix_only
@pytest.mark.parametrize("second_nonce", [_nonce("2"), _nonce("1")])
def test_a_concurrent_second_run_waits_for_the_ledger_and_is_refused(harness, second_nonce):
    import dataclasses
    import threading

    inside = threading.Event()
    release = threading.Event()
    results: dict[str, Any] = {}
    ticks = iter(NOW + timedelta(seconds=index) for index in range(1000))

    def held_clock() -> datetime:
        if not inside.is_set():
            inside.set()
            release.wait(timeout=30)
        return next(ticks)

    first_effects = dataclasses.replace(harness.effects(), now=held_clock)
    first = threading.Thread(
        target=lambda: results.__setitem__("first", shim.run(harness.argv(_nonce("1")), first_effects))
    )
    second = threading.Thread(
        target=lambda: results.__setitem__("second", shim.run(harness.argv(second_nonce), harness.effects()))
    )
    first.start()
    try:
        assert inside.wait(timeout=30)
        second.start()
        # The second run must not get past the ledger while the first holds it.
        second.join(timeout=2.0)
    finally:
        release.set()
        first.join(timeout=60)
        if second.ident is not None:
            second.join(timeout=60)
    assert results["first"][1]["status"] == "evaluated"
    expected = "ledger_repeat" if second_nonce != _nonce("1") else "ledger_nonce_reused"
    assert results["second"] == (2, {"refusal": expected, "status": "refused"})
    started = [r for r in harness.ledger_records() if r["event"] == "started"]
    assert len(started) == 1
    assert len(harness.launches) == 1
    assert harness.run(_nonce("3"), arm="C")[1]["status"] == "evaluated"


@posix_only
def test_cleanup_leaves_a_strangers_objects_of_the_same_task(harness, fake_package, tmp_path):
    docker_bin = _fake_docker_bin(tmp_path)
    fake_package(
        _scenario(
            docker_bin=str(docker_bin),
            docker_calls=[
                ["run", "-d", "--name", "programbench-bbbbbbbbbbbb", "x", "sleep", "2h"],
                ["commit", "4" * 12, f"programbench-compiled/{TASK}:bbbbbbbbbbbb"],
            ],
        )
    )

    def evaluate_and_leave_objects(launch):
        harness.docker.leave_objects()
        harness.docker.containers.append(
            ("8" * 64, "programbench-dddddddddddd", f"{harness.docker.repository}:task_cleanroom_v6")
        )
        harness.docker.images.append((f"programbench-compiled/{TASK}", "dddddddddddd", "sha256:" + "8" * 64))
        return harness.child_in_process(launch)

    harness.on_launch = evaluate_and_leave_objects
    assert harness.run()[1]["status"] == "evaluated"
    removals = _evaluator_object_removals(harness.docker)
    assert removals == [
        ["rm", "--force", "4" * 64],
        ["image", "rm", f"programbench-compiled/{TASK}:bbbbbbbbbbbb"],
    ]
    assert ("8" * 64) in {container[0] for container in harness.docker.containers}
    note = (harness.attempt_dir() / "shim-internal.txt").read_text()
    assert "left in place" in note


@posix_only
def test_a_logged_timeout_does_not_discard_a_written_result(harness, fake_package):
    fake_package(_scenario("log_timeout_then_write"))
    line = harness.run()[1]
    assert (line["status"], line["n_tests"]) == ("evaluated", 2)


@posix_only
def test_a_timeout_logged_on_a_non_propagating_logger_is_a_timeout(harness, fake_package):
    fake_package(_scenario("log_timeout_unpropagated"))
    line = harness.run()[1]
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "timeout")


@posix_only
def test_scoring_step_gate_refuses_before_any_work(harness):
    harness.scoring_step = False
    assert harness.run() == (2, {"refusal": "scoring_step_missing", "status": "refused"})
    assert harness.docker.calls == []
    assert not harness.ledger.exists()
    assert not harness.attempt_dir().exists()


def test_the_scoring_step_is_read_from_the_installed_source(fake_package, tmp_path):
    root = fake_package(_scenario())
    assert shim.has_expected_tests_step() is True
    for relative, marker, replacement in (
        ("programbench/eval/eval.py", "def only_expected(", "def only_listed("),
        ("programbench/utils/load_data.py", "def get_expected_tests(", "def get_listed_tests("),
        ("programbench/submission.py", ".only_expected(", ".only_listed("),
    ):
        path = root / relative
        original = path.read_text(encoding="utf-8")
        assert marker in original
        path.write_text(original.replace(marker, replacement), encoding="utf-8")
        assert shim.has_expected_tests_step() is False
        path.write_text(original, encoding="utf-8")
    assert shim.has_expected_tests_step() is True
    (root / "programbench/eval/eval.py").unlink()
    assert shim.has_expected_tests_step() is False


def test_the_scoring_step_is_absent_without_the_package(monkeypatch):
    def missing(_name):
        raise shim.importlib.metadata.PackageNotFoundError("programbench")

    monkeypatch.setattr(shim.importlib.metadata, "distribution", missing)
    assert shim.has_expected_tests_step() is False


@posix_only
def test_an_image_only_this_run_brought_in_is_removed_again(harness):
    assert harness.run()[1]["status"] == "evaluated"
    tagged, by_digest = _pinned_references(harness.docker)
    assert _task_image_removals(harness.docker) == [tagged, by_digest]
    commands = harness.docker.commands()
    # After the last check of the image, never before.
    last_tag_check = max(
        index
        for index, call in enumerate(harness.docker.calls)
        if call[:2] == ["image", "inspect"] and call[-1] == tagged
    )
    first_removal = commands.index("image rm")
    assert harness.docker.calls[first_removal][-1] == tagged
    assert first_removal > commands.index("pull")
    assert last_tag_check == first_removal - 1


@posix_only
def test_a_digest_reference_that_was_there_before_is_left_in_place(harness):
    harness.docker.digest_present_before = True
    assert harness.run()[1]["status"] == "evaluated"
    tagged, _by_digest = _pinned_references(harness.docker)
    assert _task_image_removals(harness.docker) == [tagged]


@posix_only
@pytest.mark.parametrize("prior", [IMAGE_ID, "sha256:" + "7" * 64])
def test_the_task_image_stays_when_the_tag_named_an_image_before(harness, prior):
    harness.docker.prior_tag_id = prior
    harness.docker.digest_present_before = True
    assert harness.run()[1]["status"] == "evaluated"
    assert _task_image_removals(harness.docker) == []


@posix_only
def test_the_task_image_is_removed_after_a_failed_run_too(harness):
    def crash(_launch):
        raise RuntimeError("boom")

    harness.on_launch = crash
    assert harness.run()[1]["harness_failure"] == "internal"
    assert _task_image_removals(harness.docker) == _pinned_references(harness.docker)


@posix_only
def test_a_failed_removal_of_the_task_image_is_noted_not_fatal(harness):
    harness.docker.failing.add("image rm")
    code, line = harness.run()
    assert code == 0 and line["status"] == "evaluated"
    assert "pinned image not removed" in (harness.attempt_dir() / "shim-internal.txt").read_text()


@posix_only
def test_the_shared_tag_is_restored_after_the_run(harness):
    prior = "sha256:" + "7" * 64
    harness.docker.prior_tag_id = prior
    assert harness.run()[1]["status"] == "evaluated"
    tagged = f"{harness.docker.repository}:task_cleanroom_v6"
    tags = [call for call in harness.docker.calls if call[0] == "tag"]
    assert tags == [["tag", f"{harness.docker.repository}@{DIGEST}", tagged], ["tag", prior, tagged]]


@posix_only
def test_the_tag_is_not_restored_when_it_already_named_the_pinned_image(harness):
    harness.docker.prior_tag_id = IMAGE_ID
    harness.run()
    tags = [call[1] for call in harness.docker.calls if call[0] == "tag"]
    assert tags == [f"{harness.docker.repository}@{DIGEST}"]


@posix_only
def test_a_failed_started_write_after_the_bytes_landed_consumes_the_attempt(harness, monkeypatch):
    calls = {"n": 0}
    real_fsync = os.fsync

    def failing_once(descriptor):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(5, "input/output error")
        return real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", failing_once)
    code, line = harness.run()
    assert code == 0
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "internal")
    assert harness.launches == []
    assert [r["event"] for r in harness.ledger_records()] == ["started", "finished"]


class _Interrupt(BaseException):
    """Stands for an interrupt or a termination signal."""


@posix_only
def test_an_interrupt_after_the_attempt_is_consumed_is_recorded(harness):
    def interrupted(_launch):
        raise _Interrupt()

    harness.on_launch = interrupted
    code, line = harness.run()
    assert code == 0
    assert (line["status"], line["harness_failure"]) == ("harness_failed", "internal")
    assert [r["event"] for r in harness.ledger_records()] == ["started", "finished"]


@posix_only
def test_launch_kills_the_child_when_its_wait_is_interrupted(tmp_path, monkeypatch):
    stand_in = tmp_path / "stand_in.py"
    stand_in.write_text("import signal\nsignal.pause()\n")
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    started: list[subprocess.Popen[bytes]] = []
    real_wait = subprocess.Popen.wait

    def interrupted_wait(self, timeout=None):
        if timeout is not None:
            started.append(self)
            raise _Interrupt()
        return real_wait(self, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupted_wait)
    try:
        with pytest.raises(_Interrupt):
            shim.launch_evaluator(
                shim.EvaluatorLaunch(
                    attempt_dir=attempt_dir,
                    task_id=TASK,
                    environment={"PATH": os.environ.get("PATH", "")},
                    timeout_seconds=60.0,
                    shim_path=stand_in,
                )
            )
        (process,) = started
        assert process.returncode is not None
    finally:
        for process in started:
            if process.poll() is None:
                process.kill()
                real_wait(process)


def test_time_text_before_the_year_1000_is_zero_padded():
    text = shim._utc_text(datetime(999, 1, 2, 3, 4, 5, 6, tzinfo=timezone.utc))
    assert text == "0999-01-02T03:04:05.000006Z"
    assert shim._is_utc_text(text)
