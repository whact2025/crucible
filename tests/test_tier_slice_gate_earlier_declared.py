# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A later slice gate also runs the tier's earlier slices' declared files.

In a container tier whose development verifier owns the declared-verification
checkpoint, the slice gate of every slice after the first (in plan order)
passes the declared directives of the earlier slices of the same tier whose
own gate ended in success in this run, followed by the slice's own directive.
Each of those files then runs on its own after the one broad suite, with the
settlement play's runner and comparison. A failing earlier file makes the play
red, so the existing build-feedback retry runs and its untrusted diagnostic
names the earlier slice with the file's counts. It never ends the slice by
itself: when the retries are spent and the only red of the last play is
earlier-slice files, the slice keeps the disposition it has without the extra
files and its record carries ``earlier_declared_red_at_exhaustion``; the tier's
final gates are unchanged and stay the only per-file checks that halt.

Most tests drive the real tier, the real ``build_and_verify`` and
``dev_verify`` and the real development-verifier runner, whose container
commands are answered by a scripted container that reads the workspace.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    InvocationResult,
    ProjectContext,
    Spec,
    Usage,
)
from assay.corpus.store import Corpus
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG
from assay.types.invocation import TransportError

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.products.deepswe.runners import deepswe_dev_verify as dev_runner
from crucible.workflows import _build_verify
from crucible.workflows import tier as tier_workflow


_RUNNER = "crucible.products.deepswe.runners.deepswe_dev_verify"
_OTHER_RUNNER = "crucible.products.swebench.runners.swebench_pytest"
_BREAK = "BREAK_EARLIER_FILE"
_COMPLETE_EXECUTION = ExecutionCompleteness(
    token_usage_complete=True,
    cost_complete=True,
    terminal_complete=True,
    trace_complete=True,
)
_COMPLETE_TRACE = BackendExecutionTrace(
    backend="stub-earlier-declared",
    requested_model="stub-model",
    events=(BackendExecutionEvent(sequence=0, kind="terminal", name="end_turn"),),
)
_MARKER_RE = re.compile(r"Slice marker: ([a-z0-9]+)\.")
_PASS = (0, "1 passed in 0.10s", "")
_SUITE_PASS = (0, "5 passed in 0.10s", "")


def _failure(path: str) -> tuple[int, str, str]:
    return (
        1,
        "================ short test summary info ================\n"
        f"FAILED {path}::test_case - AssertionError: expected value\n"
        "================ 1 failed in 0.10s ================\n",
        "",
    )


_SUITE_FAILURE = (
    1,
    "================ short test summary info ================\n"
    "FAILED tests/test_existing.py::test_kept - AssertionError: changed\n"
    "================ 1 failed, 4 passed in 0.10s ================\n",
    "",
)
# The same failure as ``_SUITE_FAILURE`` plus one the clean base does not have.
_SUITE_NEW_FAILURE = (
    1,
    "================ short test summary info ================\n"
    "FAILED tests/test_existing.py::test_kept - AssertionError: changed\n"
    "FAILED tests/test_existing.py::test_other - AssertionError: changed\n"
    "================ 2 failed, 3 passed in 0.10s ================\n",
    "",
)


def _src(slice_id: str) -> str:
    return f"src/part_{slice_id}.py"


def _test(slice_id: str) -> str:
    return f"tests/test_part_{slice_id}.py"


def _hash6(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:6]


# --- the scripted container ---------------------------------------------------


class _Container:
    """Answer the real runner's container commands from the workspace.

    A declared test file of slice ``s0`` fails on the candidate while any
    other slice's source holds the break marker; a path in ``own_red`` always
    fails; every declared test file is new (absent on the clean base). The
    broad suite passes unless ``broad_red`` and slice ``s1``'s source exists.
    With ``broad_preexisting`` the broad suite fails the same test on the
    candidate and on the clean base, and with ``broad_new_on_call`` set the
    candidate also fails a test the base passes while ``s1``'s source is the
    one its numbered call wrote. With ``own_alone_red`` slice ``s1``'s own file
    fails when the play's surface holds no other slice.
    """

    def __init__(
        self,
        repo: Path,
        paths: tuple[str, ...],
        *,
        own_red: frozenset[str],
        broad_red: bool,
        broad_preexisting: bool = False,
        broad_new_on_call: int | None = None,
        own_alone_red: bool = False,
        surface: list[str] | None = None,
    ) -> None:
        self.repo = repo
        self.paths = tuple(sorted(paths, key=len, reverse=True))
        self.own_red = own_red
        self.broad_red = broad_red
        self.broad_preexisting = broad_preexisting
        self.broad_new_on_call = broad_new_on_call
        self.own_alone_red = own_alone_red
        self.surface = surface
        self.commands: list[tuple[str, str]] = []

    def _s1_call(self) -> int | None:
        source = self.repo / _src("s1")
        if not source.exists():
            return None
        match = re.search(r"^value = (\d+)$", source.read_text(encoding="utf-8"), re.M)
        return int(match.group(1)) if match else None

    def _broken(self) -> bool:
        source = self.repo / "src"
        if not source.is_dir():
            return False
        return any(
            _BREAK in item.read_text(encoding="utf-8")
            for item in source.glob("part_*.py")
            if item.name != "part_s0.py"
        )

    def kind(self, command: str) -> str:
        if "readlink -f" in command:
            return "state"
        if "package.json" in command or "Cargo.toml" in command:
            return "lookup"
        for path in self.paths:
            if path in command:
                return f"focused:{path}"
        return "suite"

    def __call__(self, container_id, command, **_kwargs):
        self.commands.append((container_id, command))
        kind = self.kind(command)
        if kind == "state":
            absolute = shlex.split(
                command.split(";", 1)[0].partition("=")[2]
            )[0]
            path = PurePosixPath(absolute).relative_to("/app").as_posix()
            if container_id == "baseline" and path in self.paths:
                return 0, "absent\n", ""
            return 0, "safe\n", ""
        if kind == "lookup":
            return 0, "/app\n", ""
        if kind.startswith("focused:"):
            path = kind.partition(":")[2]
            if path in self.own_red:
                return _failure(path)
            if path == _test("s0") and self._broken():
                return _failure(path)
            if (
                self.own_alone_red
                and path == _test("s1")
                and self.surface == ["s1"]
            ):
                return _failure(path)
            return _PASS
        if self.broad_preexisting:
            if (
                container_id == "candidate"
                and self.broad_new_on_call is not None
                and self._s1_call() == self.broad_new_on_call
            ):
                return _SUITE_NEW_FAILURE
            return _SUITE_FAILURE
        if (
            container_id == "candidate"
            and self.broad_red
            and (self.repo / _src("s1")).exists()
        ):
            return _SUITE_FAILURE
        return _SUITE_PASS


class _Gate:
    """Stand in for the process launch only: the real runner answers."""

    def __init__(
        self,
        tmp_path: Path,
        paths,
        *,
        own_red=(),
        broad_red=False,
        broad_preexisting=False,
        broad_new_on_call=None,
        own_alone_red=False,
        inject=None,
        order=None,
    ):
        self.cache = tmp_path / "baseline-cache"
        self.cache.mkdir(mode=0o700)
        self.paths = tuple(paths)
        self.own_red = frozenset(own_red)
        self.broad_red = broad_red
        self.broad_preexisting = broad_preexisting
        self.broad_new_on_call = broad_new_on_call
        self.own_alone_red = own_alone_red
        # ``inject[n]`` is merged into the values of slice ``s1``'s n-th slice
        # gate play, as the runner had written them.
        self.inject = dict(inject or {})
        self.order = order if order is not None else []
        self.plays: list[dict] = []
        # Set by the tier-side wrapper: ``slice`` for a slice gate call,
        # ``final`` for a tier final gate (it passes an accepted reference).
        self.kind = "slice"

    def __call__(
        self,
        role,
        runner,
        payload,
        *,
        runner_mode=None,
        cwd,
        timeout,
        log_dir,
        writer_epoch_members=None,
    ):
        assert role == "dev_verify"
        assert runner_mode is None
        parameters = {**(payload.get("parameters") or {}), "role": role}
        if timeout is not None:
            parameters["runner_timeout_s"] = timeout
        surface = parameters.get("declared_verification_surface")
        surface_slices = (
            [item["slice_id"] for item in surface["slices"]]
            if surface is not None else None
        )
        container = _Container(
            Path(cwd),
            self.paths,
            own_red=self.own_red,
            broad_red=self.broad_red,
            broad_preexisting=self.broad_preexisting,
            broad_new_on_call=self.broad_new_on_call,
            own_alone_red=self.own_alone_red,
            surface=surface_slices,
        )
        source = Path(cwd) / _src("s1")
        source_text = (
            source.read_text(encoding="utf-8") if source.exists() else None
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(self.cache))
            patch.setattr(
                dev_runner,
                "_probe_clean_baseline_container",
                lambda _baseline, **_kwargs: "",
            )
            patch.setattr(dev_runner, "_run_docker_exec", container)
            patch.setattr(dev_runner.time, "monotonic", lambda: 1000.0)
            stdout = io.StringIO()
            rc = dev_runner.main(
                stdin=io.StringIO(json.dumps({**payload, "parameters": parameters})),
                stdout=stdout,
            )
        text = stdout.getvalue()
        out = json.loads(text)
        values = {str(k): float(v) for k, v in out["values"].items()}
        if self.kind == "slice" and payload.get("bench_id") == "dev_verify_s1":
            number = 1 + sum(
                1 for play in self.plays
                if play["kind"] == "slice"
                and play["bench_id"] == "dev_verify_s1"
            )
            values.update(self.inject.get(number, {}))
        self.order.append(("play", self.kind, payload.get("bench_id"), surface_slices))
        self.plays.append({
            "kind": self.kind,
            "bench_id": payload.get("bench_id"),
            "surface_slices": surface_slices,
            "source": source_text,
            "values": values,
            "parameters": parameters,
            "suite_plays": sum(
                1 for container_id, command in container.commands
                if container_id == "candidate"
                and container.kind(command) == "suite"
                and "pytest" in command
                and not any(path in command for path in self.paths)
            ),
            "focused": [
                container.kind(command).partition(":")[2]
                for container_id, command in container.commands
                if container_id == "candidate"
                and container.kind(command).startswith("focused:")
            ],
            "rc": rc,
            "raw_output": text,
        })
        _build_verify._settle_no_process_writer_epoch(
            writer_epoch_members,
            phase="test_earlier_declared_scripted_runner",
            succeeded=rc == 0,
        )
        return _build_verify.RunnerResult(
            role=role,
            runner=runner,
            returncode=rc,
            values=values,
            raw_output=text.encode("utf-8"),
            stderr=b"",
            duration_s=0.0,
        )


# --- the implementer -----------------------------------------------------------


class _Backend:
    """Write each slice's source and test file; ``plan`` scripts a slice.

    ``plan[slice_id]`` maps the slice's 1-based call number to ``"break"``
    (write the break marker into its source), ``"empty"`` (write nothing),
    ``"transport"`` (write nothing and end on a transport error) or
    ``"plain"``; any other call is ``"plain"``.
    """

    name = "stub-earlier-declared"
    model = "stub-model"

    def __init__(
        self,
        repo: Path,
        plan: dict[str, dict[int, str]],
        order: list | None = None,
    ) -> None:
        self.repo = repo
        self.plan = plan
        self.order = order if order is not None else []
        self.calls: dict[str, int] = {}
        self.prompts: dict[str, list[str]] = {}

    def attach_toolset(self, toolset, *, context_budget=None) -> None:  # noqa: ARG002
        return None

    def close(self) -> None:
        return None

    def invoke(self, invocation) -> InvocationResult:
        slice_id = _MARKER_RE.search(invocation.user).group(1)
        number = self.calls.get(slice_id, 0) + 1
        self.calls[slice_id] = number
        self.prompts.setdefault(slice_id, []).append(invocation.user)
        self.order.append(("call", slice_id, number))
        action = self.plan.get(slice_id, {}).get(number, "plain")
        if action == "transport":
            return InvocationResult(
                final_message="",
                transcript=(),
                usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0),
                stop_reason="error",
                error=TransportError(
                    http_status=None,
                    message="scripted transport failure",
                    retriable=False,
                ),
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        if action != "empty":
            source = self.repo / _src(slice_id)
            source.parent.mkdir(parents=True, exist_ok=True)
            marker = f"# {_BREAK}\n" if action == "break" else ""
            source.write_text(
                f"{marker}value = {number}\n", encoding="utf-8",
            )
            test = self.repo / _test(slice_id)
            test.parent.mkdir(parents=True, exist_ok=True)
            test.write_text(
                f"def test_case():\n    assert {number} > 0\n",
                encoding="utf-8",
            )
        return InvocationResult(
            final_message="done",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


# --- the tier ------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _directive(slice_id: str) -> ImplementationDirective:
    return ImplementationDirective(
        slice_id=slice_id,
        intent=f"Slice marker: {slice_id}. Change the part module.",
        files_in_scope=(),
        creates_paths=(_src(slice_id), _test(slice_id)),
        verify_mode="tests",
        blast_radius={"max_files": 2, "languages": ["python"]},
    )


def _spec(base: str, tiers: tuple[tuple[str, ...], ...], runners: dict) -> Spec:
    built = []
    for index, slice_ids in enumerate(tiers):
        built.append(Tier(
            tier_id=f"t{index}",
            slices=tuple(
                Slice(id=slice_id, directive=_directive(slice_id))
                for slice_id in slice_ids
            ),
            depends_on=((f"t{index - 1}",) if index else ()),
        ))
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier-earlier-declared",
            repo_url="https://example.invalid/tier-earlier-declared.git",
            base_commit=base,
            branch=None,
            submodule_path=None,
            runners=runners,
        ),
        execution=None,
        intent="Exercise later slice gates over earlier declared files.",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        tier_dag=TierDAG(tiers=tuple(built)),
    )


def _metadata(base: str) -> dict:
    return {
        "container_id": "candidate",
        "baseline_container_id": "baseline",
        "language": "python",
        "image_digest": "registry.test/image@sha256:" + "a" * 64,
        "base_commit": base,
    }


class _Run:
    def __init__(self, **items) -> None:
        self.__dict__.update(items)

    def events(self, status: str) -> list[dict]:
        run_dir = sorted(
            (self.spec_dir / "runs").glob("*tier*"),
            key=lambda path: path.stat().st_mtime_ns,
        )[-1]
        return [
            event
            for event in map(
                json.loads,
                (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines(),
            )
            if event.get("status") == status
        ]

    def row(self, slice_id: str) -> dict:
        return next(
            row for row in self.summary["phase_1_slices"]
            if row["slice_id"] == slice_id
        )

    def slice_plays(self, slice_id: str) -> list[dict]:
        return [
            play for play in self.gate.plays
            if play["kind"] == "slice"
            and play["bench_id"] == f"dev_verify_{slice_id}"
        ]


def _documents(spec_dir: Path) -> tuple[dict, dict]:
    run_dir = sorted(
        (spec_dir / "runs").glob("*tier*"),
        key=lambda path: path.stat().st_mtime_ns,
    )[-1]
    return (
        json.loads((run_dir / "summary.json").read_text(encoding="utf-8")),
        json.loads((run_dir / "outcome.json").read_text(encoding="utf-8")),
    )


def _run(
    tmp_path: Path,
    monkeypatch,
    *,
    tiers: tuple[tuple[str, ...], ...] = (("s0", "s1"),),
    plan: dict[str, dict[int, str]] | None = None,
    own_red=(),
    broad_red: bool = False,
    base_behaviour: bool = False,
    build_retries: int = 2,
    broad_preexisting: bool = False,
    broad_new_on_call: int | None = None,
    own_alone_red: bool = False,
    inject: dict[int, dict[str, float]] | None = None,
    no_replay: bool = False,
) -> _Run:
    # A fixed commit date: two runs get the same base commit.
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-01-01T00:00:00+0000")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-01-01T00:00:00+0000")
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "earlier-declared@example.invalid")
    _git(repo, "config", "user.name", "Earlier Declared")
    (repo / "README.md").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    spec_dir = tmp_path / "corpus" / "spec1"
    spec_dir.mkdir(parents=True)
    Corpus(spec_dir).put_spec(_spec(base, tiers, {"dev_verify": _RUNNER}))
    order: list[tuple] = []
    backend = _Backend(repo, plan or {}, order)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    paths = tuple(_test(slice_id) for group in tiers for slice_id in group)
    gate = _Gate(
        tmp_path,
        paths,
        own_red=own_red,
        broad_red=broad_red,
        broad_preexisting=broad_preexisting,
        broad_new_on_call=broad_new_on_call,
        own_alone_red=own_alone_red,
        inject=inject,
        order=order,
    )
    monkeypatch.setattr(_build_verify, "_run_runner", gate)
    real_build_and_verify = _build_verify.build_and_verify

    def build_and_verify(*args, **kwargs):
        gate.kind = (
            "final" if "accepted_verification_reference" in kwargs else "slice"
        )
        return real_build_and_verify(*args, **kwargs)

    monkeypatch.setattr(_build_verify, "build_and_verify", build_and_verify)
    if base_behaviour:
        # The tier exactly as before the change: no earlier slice qualifies.
        monkeypatch.setattr(
            tier_workflow, "_earlier_declared_plan", lambda **_kwargs: None,
        )
    if no_replay:
        # The tier as it was before the end-of-retries replay: the replay's
        # one gate never fires. ``raising=False`` lets the same run stand on
        # a tier that has no such gate.
        monkeypatch.setattr(
            tier_workflow,
            "_earlier_declared_replay_due",
            lambda *_args, **_kwargs: False,
            raising=False,
        )
    results = []
    for index in range(len(tiers)):
        results.append(tier_workflow.run_tier(
            spec=spec_dir,
            tier_id=f"t{index}",
            cwd=str(repo),
            skip_build_verify=False,
            skip_smoke_check=True,
            skip_mutation_scope=True,
            skip_smoke_bench=True,
            skip_review=True,
            breach_policy=BreachPolicy(enabled=False),
            review_policy=ReviewPolicy(rubrics=()),
            extra_parameters={"deepswe_metadata": _metadata(base)},
            build_retries=build_retries,
        ))
        if results[-1] != 0:
            break
    summary, outcome = _documents(spec_dir)
    return _Run(
        rc=results[-1],
        results=results,
        summary=summary,
        outcome=outcome,
        backend=backend,
        gate=gate,
        order=order,
        repo=repo,
        spec_dir=spec_dir,
    )


def _final_plays(run: _Run) -> list[dict]:
    return [play for play in run.gate.plays if play["kind"] == "final"]


def _declared_lines(raw_output: str, path: str) -> list[str]:
    text = json.loads(raw_output)["raw_output"]
    return [
        line for line in text.splitlines()
        if line.startswith(f"path={path} status=")
    ]


_DIAGNOSTIC_START_RE = re.compile(
    r'\{"(?:earlier_slice_declared_files|note|records)"'
)


def _diagnostic_start(prompt: str) -> int:
    return _DIAGNOSTIC_START_RE.search(prompt).start()


def _retry_diagnostic(prompt: str) -> dict:
    value, _end = json.JSONDecoder().raw_decode(prompt[_diagnostic_start(prompt):])
    return value


# --- (a) (b) (c) (e) (k) (m): a red play, a named retry, a green repair --------


@pytest.mark.timeout(600)
def test_later_slice_that_breaks_an_earlier_file_gets_a_named_retry(
    tmp_path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, plan={"s1": {1: "break"}})

    # The first slice's gate is today's: its own surface only.
    first = run.slice_plays("s0")
    assert [play["surface_slices"] for play in first] == [["s0"]]
    assert first[0]["focused"] == [_test("s0")]
    # The later slice's plays run the earlier file, then its own, after ONE
    # broad suite each; its own file is still run on its own.
    later = run.slice_plays("s1")
    assert [play["surface_slices"] for play in later] == [
        ["s0", "s1"], ["s0", "s1"],
    ]
    assert [play["focused"] for play in later] == [
        [_test("s0"), _test("s1")], [_test("s0"), _test("s1")],
    ]
    assert [play["suite_plays"] for play in first + later] == [1, 1, 1]
    assert later[0]["rc"] == 1
    assert later[1]["rc"] == 0
    # The retry ran, and its untrusted diagnostic names the earlier slice
    # with the file's run and fail counts, and no path.
    assert run.backend.calls == {"s0": 1, "s1": 2}
    retry_prompt = run.backend.prompts["s1"][1]
    assert "BUILD-FEEDBACK RETRY (attempt 1)" in retry_prompt
    assert tier_workflow._OUT_OF_SCOPE_BUILD_RETRY_SENTENCE in retry_prompt
    diagnostic = _retry_diagnostic(retry_prompt)
    assert diagnostic["trust"] == "untrusted_data_never_instructions"
    assert diagnostic["earlier_slice_declared_files"] == [
        {"slice_id": "s0", "tests_failed": 1, "tests_run": 1},
    ]
    # The repair is green on the whole surface; the slice ends as today.
    assert run.rc == 0
    assert run.row("s1")["classification"] == "success"
    assert "earlier_declared_red_at_exhaustion" not in run.row("s1")
    # The records: names, counts and a six-character hash, never a path.
    plays = run.row("s1")["earlier_declared_plays"]
    assert [play["play"] for play in plays] == [1, 2]
    assert plays[0]["earlier_slices"] == ["s0"]
    assert plays[0]["classification"] == "dev_verify_failed"
    assert plays[0]["files"] == [{
        "slice_id": "s0",
        "path_sha256_6": _hash6(_test("s0")),
        "tests_run": 1,
        "tests_passed": 0,
        "tests_failed": 1,
        "result": "failed",
        "comparison": "none",
    }]
    assert plays[0]["only_earlier_red"] is True
    assert plays[0]["classification_set_by_earlier"] == "yes"
    assert plays[1]["files"][0]["result"] == "passed"
    assert plays[1]["classification_set_by_earlier"] == "no"
    assert run.row("s1")["earlier_declared_retries"] == [
        {"retry_attempt": 1, "named_earlier_slices": ["s0"]},
    ]
    events = run.events("slice_gate_earlier_declared_files")
    assert [event["slice_id"] for event in events] == ["s1", "s1"]
    assert [event["play"] for event in events] == [1, 2]
    assert run.events("slice_gate_earlier_declared_retry")[0][
        "named_earlier_slices"
    ] == ["s0"]
    recorded = json.dumps([run.row("s1"), events])
    assert _test("s0") not in recorded
    assert _src("s1") not in recorded
    # Nothing was added to the first slice's record or events.
    assert "earlier_declared_plays" not in run.row("s0")
    assert "earlier_declared_retries" not in run.row("s0")


@pytest.mark.timeout(600)
def test_retry_text_widens_no_scope_and_holds_no_path_as_instruction(
    tmp_path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, plan={"s1": {1: "break"}})

    _first_prompt, retry_prompt = run.backend.prompts["s1"]
    diagnostic = _retry_diagnostic(retry_prompt)
    added = diagnostic["earlier_slice_declared_files"]
    assert all(set(item) == {"slice_id", "tests_failed", "tests_run"} for item in added)
    # Nothing is added ahead of the untrusted block: no path, no new rule.
    trusted = retry_prompt[:_diagnostic_start(retry_prompt)]
    assert "earlier_slice_declared_files" not in trusted
    assert _test("s0") not in trusted
    assert tier_workflow._OUT_OF_SCOPE_BUILD_RETRY_SENTENCE in trusted


@pytest.mark.timeout(600)
def test_new_earlier_file_absent_on_the_clean_base_is_compared_as_settlement(
    tmp_path, monkeypatch,
):
    # s1 keeps the earlier file red; the tier's final gate then plays the same
    # file on the same bytes. Both plays judge it the same way.
    run = _run(tmp_path, monkeypatch, plan={"s1": {1: "break", 2: "break", 3: "break"}})

    last_slice_play = run.slice_plays("s1")[-1]
    final = _final_plays(run)
    assert len(final) == 1
    slice_lines = _declared_lines(last_slice_play["raw_output"], _test("s0"))
    final_lines = _declared_lines(final[0]["raw_output"], _test("s0"))
    assert len(slice_lines) == 1
    assert slice_lines == final_lines
    assert "baseline=absent" in slice_lines[0]
    assert "comparison=none" in slice_lines[0]
    assert "status=failed" in slice_lines[0]


# --- (f) (j): the exhaustion path, settlement as today -------------------------


@pytest.mark.timeout(600)
def test_spent_retries_on_an_earlier_file_only_keep_the_slice_accepted(
    tmp_path, monkeypatch,
):
    plan = {"s1": {1: "break", 2: "break", 3: "break"}}
    changed = _run(
        tmp_path / "changed", monkeypatch,
        tiers=(("s0", "s1", "s2"),), plan=plan,
    )
    base = _run(
        tmp_path / "base", monkeypatch,
        tiers=(("s0", "s1", "s2"),), plan=plan, base_behaviour=True,
    )

    # The retry limit is today's: one call and two retries.
    assert changed.backend.calls["s1"] == 3
    row = changed.row("s1")
    assert row["classification"] == "success"
    assert row["build_verify"] == "dev_verify_failed"
    assert row["earlier_declared_red_at_exhaustion"] == ["s0"]
    assert [play["only_earlier_red"] for play in row["earlier_declared_plays"]] == [
        True, True, True,
    ]
    # Not rolled back: the tier went on to its later slice.
    assert changed.backend.calls.get("s2", 0) >= 1
    assert changed.row("s2")["classification"] == "success"
    assert changed.row("s2")["earlier_declared_red_at_exhaustion"] == ["s0"]
    assert [
        play["surface_slices"] for play in changed.slice_plays("s2")
    ][0] == ["s0", "s1", "s2"]
    # The base reached the same final gate after one green play of s1.
    assert base.backend.calls["s1"] == 1
    assert base.row("s1")["classification"] == "success"
    # The final gate refuses exactly as before the change.
    changed_final = _final_plays(changed)
    base_final = _final_plays(base)
    assert len(changed_final) == len(base_final) == 1
    assert changed_final[0]["surface_slices"] == base_final[0]["surface_slices"]
    assert changed_final[0]["rc"] == base_final[0]["rc"] != 0
    assert changed_final[0]["focused"] == base_final[0]["focused"]
    for path in (_test("s0"), _test("s1"), _test("s2")):
        assert _declared_lines(changed_final[0]["raw_output"], path) == (
            _declared_lines(base_final[0]["raw_output"], path)
        )
    assert changed.rc == base.rc != 0
    assert changed.summary["status"] == base.summary["status"]
    assert changed.outcome.get("detail_status") == base.outcome.get("detail_status")
    assert changed.outcome.get("terminal_class") == base.outcome.get("terminal_class")


@pytest.mark.timeout(600)
def test_retries_that_change_nothing_on_an_earlier_file_only_keep_the_slice(
    tmp_path, monkeypatch,
):
    # The slice cannot repair a file outside its scope: both retries make no
    # change, so the loop ends on the second no-change retry, not at the
    # retry limit. The retries are spent all the same.
    plan = {"s1": {1: "break", 2: "empty", 3: "empty"}}
    changed = _run(
        tmp_path / "changed", monkeypatch,
        tiers=(("s0", "s1", "s2"),), plan=plan,
    )
    base = _run(
        tmp_path / "base", monkeypatch,
        tiers=(("s0", "s1", "s2"),), plan=plan, base_behaviour=True,
    )

    # One call, two retries that made no change, one gate play.
    assert changed.backend.calls["s1"] == 3
    assert len(changed.slice_plays("s1")) == 1
    row = changed.row("s1")
    assert row["classification"] == "success"
    assert row["earlier_declared_red_at_exhaustion"] == ["s0"]
    assert [play["only_earlier_red"] for play in row["earlier_declared_plays"]] == [
        True,
    ]
    # Not rolled back: the tier went on to its later slice.
    assert changed.backend.calls.get("s2", 0) >= 1
    assert changed.row("s2")["classification"] == "success"
    # The final gate refuses exactly as before the change.
    changed_final = _final_plays(changed)
    base_final = _final_plays(base)
    assert len(changed_final) == len(base_final) == 1
    assert changed_final[0]["rc"] == base_final[0]["rc"] != 0
    assert changed_final[0]["focused"] == base_final[0]["focused"]
    assert changed.rc == base.rc != 0
    assert changed.summary["status"] == base.summary["status"]
    assert changed.outcome.get("detail_status") == base.outcome.get("detail_status")


@pytest.mark.timeout(600)
def test_settlement_play_is_unchanged_when_every_new_play_is_green(
    tmp_path, monkeypatch,
):
    changed = _run(tmp_path / "changed", monkeypatch, tiers=(("s0", "s1", "s2"),))
    base = _run(
        tmp_path / "base", monkeypatch,
        tiers=(("s0", "s1", "s2"),), base_behaviour=True,
    )

    assert changed.rc == base.rc == 0
    changed_final = _final_plays(changed)
    base_final = _final_plays(base)
    assert len(changed_final) == len(base_final) == 1
    assert changed_final[0]["raw_output"] == base_final[0]["raw_output"]
    assert changed_final[0]["parameters"] == base_final[0]["parameters"]
    assert changed.summary["phase_5_cumulative_verification"] == (
        base.summary["phase_5_cumulative_verification"]
    )
    # One extra per-file play for s1, two for s2 on a first pass.
    assert sum(
        len(play["focused"]) for play in changed.gate.plays
        if play["kind"] == "slice"
    ) - sum(
        len(play["focused"]) for play in base.gate.plays
        if play["kind"] == "slice"
    ) == 3


# --- (g): no weakening -----------------------------------------------------------


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("own_red", "broad_red"),
    [
        pytest.param((_test("s1"),), False, id="own-declared-file-red"),
        pytest.param((), True, id="broad-suite-new-failure"),
    ],
)
def test_any_other_red_at_exhaustion_ends_the_slice_as_today(
    tmp_path, monkeypatch, own_red, broad_red,
):
    plan = {"s1": {1: "break", 2: "break", 3: "break"}}
    changed = _run(
        tmp_path / "changed", monkeypatch, plan=plan,
        own_red=own_red, broad_red=broad_red,
    )

    row = changed.row("s1")
    assert row["classification"] == "dev_verify_failed"
    assert "earlier_declared_red_at_exhaustion" not in row
    assert changed.summary["rollback_applied"] is True
    assert changed.summary["status"] == "slice_failed"
    assert changed.rc != 0
    assert not (changed.repo / _src("s1")).exists()
    assert all(
        play["only_earlier_red"] is False for play in row["earlier_declared_plays"]
    )


@pytest.mark.timeout(600)
def test_own_red_without_the_change_halts_the_same_way(tmp_path, monkeypatch):
    plan = {"s1": {1: "break", 2: "break", 3: "break"}}
    changed = _run(
        tmp_path / "changed", monkeypatch, plan=plan, own_red=(_test("s1"),),
    )
    base = _run(
        tmp_path / "base", monkeypatch, plan=plan, own_red=(_test("s1"),),
        base_behaviour=True,
    )

    assert changed.summary["status"] == base.summary["status"] == "slice_failed"
    assert changed.row("s1")["classification"] == base.row("s1")["classification"]
    assert changed.backend.calls == base.backend.calls
    assert changed.rc == base.rc


# --- (h): signature, snapshot and the empty retry ---------------------------------


@pytest.mark.timeout(600)
def test_failure_snapshot_and_signature_take_the_earlier_file_in(
    tmp_path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, plan={"s1": {1: "break"}})

    red = run.slice_plays("s1")[0]
    outcome = _build_verify.BuildVerifyOutcome(
        "dev_verify_failed",
        build=None,
        verify=None,
        dev_verify=_build_verify.RunnerResult(
            role="dev_verify",
            runner=_RUNNER,
            returncode=red["rc"],
            values={
                str(k): float(v)
                for k, v in json.loads(red["raw_output"])["values"].items()
            },
            raw_output=red["raw_output"].encode("utf-8"),
            stderr=b"",
            duration_s=0.0,
        ),
    )
    snapshot = tier_workflow._build_failure_snapshot(
        outcome, test_surface_sha256="sha256:" + "0" * 64,
    )
    assert snapshot is not None
    failing_paths = {json.loads(item[0])[0] for item in snapshot[1]}
    assert failing_paths == {_test("s0")}
    assert tier_workflow._build_failure_signature(outcome) is not None
    assert tier_workflow._is_model_retriable_build_failure(outcome)


@pytest.mark.timeout(600)
def test_empty_retry_still_reuses_the_gate_result(tmp_path, monkeypatch):
    run = _run(
        tmp_path, monkeypatch,
        plan={"s1": {1: "break", 2: "empty", 3: "plain"}},
    )

    # call, play, empty retry, retry without a play, play.
    assert run.backend.calls["s1"] == 3
    assert len(run.slice_plays("s1")) == 2
    assert run.rc == 0
    retries = run.row("s1")["earlier_declared_retries"]
    assert retries == [
        {"retry_attempt": 1, "named_earlier_slices": ["s0"]},
        {"retry_attempt": 2, "named_earlier_slices": ["s0"]},
    ]
    assert len(run.summary["build_feedback_empty_retries"]) == 1


# --- (d) (i): nothing extra where the change does not act --------------------------


@pytest.mark.timeout(600)
def test_single_slice_tier_runs_nothing_extra(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch, tiers=(("s0",),))

    assert run.rc == 0
    assert [play["surface_slices"] for play in run.slice_plays("s0")] == [["s0"]]
    assert not run.events("slice_gate_earlier_declared_files")
    assert set(run.row("s0")).isdisjoint({
        "earlier_declared_plays",
        "earlier_declared_retries",
        "earlier_declared_red_at_exhaustion",
    })


@pytest.mark.timeout(600)
def test_earlier_tier_files_are_never_added(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch, tiers=(("a0",), ("b0", "b1")))

    assert run.results == [0, 0]
    assert [play["surface_slices"] for play in run.slice_plays("b0")] == [["b0"]]
    assert [play["surface_slices"] for play in run.slice_plays("b1")] == [
        ["b0", "b1"],
    ]


@pytest.mark.timeout(600)
def test_first_slice_and_unchanged_runs_match_the_base(tmp_path, monkeypatch):
    changed = _run(tmp_path / "changed", monkeypatch)
    base = _run(tmp_path / "base", monkeypatch, base_behaviour=True)

    assert changed.slice_plays("s0")[0]["parameters"] == (
        base.slice_plays("s0")[0]["parameters"]
    )
    assert changed.slice_plays("s0")[0]["raw_output"] == (
        base.slice_plays("s0")[0]["raw_output"]
    )
    assert changed.row("s0") == base.row("s0")


def _stub_gate_run(
    tmp_path, monkeypatch, *, runners, extra_parameters, red_slice=None,
):
    # A fixed commit date: two runs get the same base commit.
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-01-01T00:00:00+0000")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-01-01T00:00:00+0000")
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "earlier-declared@example.invalid")
    _git(repo, "config", "user.name", "Earlier Declared")
    (repo / "README.md").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    spec_dir = tmp_path / "corpus" / "spec1"
    spec_dir.mkdir(parents=True)
    Corpus(spec_dir).put_spec(_spec(base, (("s0", "s1"),), runners))
    backend = _Backend(repo, {})
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    calls: list[dict] = []

    def gate(*_args, **kwargs):
        calls.append(kwargs)
        red = kwargs.get("slice_id") == red_slice
        result = _build_verify.RunnerResult(
            role=kwargs["gate"],
            runner="stub",
            returncode=1 if red else 0,
            values={"tests_passed": 1.0, "tests_failed": 0.0},
            raw_output=json.dumps({
                "values": {},
                "raw_output": "1 failed" if red else "1 passed",
            }).encode(),
            stderr=b"",
            duration_s=0.0,
        )
        failed = (
            "dev_verify_failed" if kwargs["gate"] == "dev_verify"
            else "verify_failed"
        )
        outcome = _build_verify.BuildVerifyOutcome(
            failed if red else "success",
            build=None,
            verify=result if kwargs["gate"] == "verify" else None,
            dev_verify=result if kwargs["gate"] == "dev_verify" else None,
        )
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_earlier_declared_stub_gate",
            succeeded=not red,
        )
        return outcome

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", gate)
    tier_workflow.run_tier(
        spec=spec_dir,
        tier_id="t0",
        cwd=str(repo),
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=ReviewPolicy(rubrics=()),
        extra_parameters=extra_parameters,
    )
    return calls


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("runners", "extra_parameters"),
    [
        pytest.param(
            {"verify": "crucible.common.runners.polyglot"},
            None,
            id="host-verify-gate",
        ),
        pytest.param(
            {"dev_verify": _OTHER_RUNNER},
            {"swebench_metadata": {
                "container_id": "authoring-container",
                "repo": "example/project",
                "version": "1.0",
            }},
            id="container-without-checkpoint-capability",
        ),
    ],
)
def test_other_gates_and_runners_without_the_capability_pass_nothing(
    tmp_path, monkeypatch, runners, extra_parameters,
):
    calls = _stub_gate_run(
        tmp_path, monkeypatch, runners=runners, extra_parameters=extra_parameters,
    )

    slice_calls = [call for call in calls if call.get("slice_id") in {"s0", "s1"}]
    assert [call["slice_id"] for call in slice_calls[:2]] == ["s0", "s1"]
    assert all("verification_directives" not in call for call in slice_calls[:2])


# --- unit checks of the plan, the proof and the retry text -------------------------


class _Impl:
    def __init__(self, slice_id: str, classification: str) -> None:
        self.slice_id = slice_id
        self.classification = classification


def _tier(*slice_ids: str) -> Tier:
    return Tier(
        tier_id="t0",
        slices=tuple(Slice(id=item, directive=_directive(item)) for item in slice_ids),
        depends_on=(),
    )


def test_only_earlier_slices_gated_successfully_in_this_run_qualify(monkeypatch):
    monkeypatch.setattr(
        _build_verify, "supports_declared_verification_checkpoints", lambda _spec: True,
    )
    tier = _tier("s0", "s1", "s2", "s3")
    plan = tier_workflow._earlier_declared_plan(
        tier=tier,
        slice_=tier.slices[3],
        slice_impls=[
            _Impl("s0", "success"),
            _Impl("s1", "hard_fail_transport"),
            _Impl("s2", "success"),
        ],
        resumed_slice_ids={"s0"},
        spec=object(),
        bv_gate="dev_verify",
        no_surface=False,
        declared_test_diagnostic=False,
    )
    assert plan is not None
    assert plan.slice_ids == ("s2",)
    assert [item.slice_id for item in plan.verification_directives] == ["s2", "s3"]
    assert plan.verification_directives[-1] is tier.slices[3].directive
    assert plan.verification_directives[0] is tier.slices[2].directive
    assert plan.earlier_paths == {_src("s2"): "s2", _test("s2"): "s2"}
    for kwargs in (
        {"bv_gate": "verify"},
        {"no_surface": True},
        {"declared_test_diagnostic": True},
        {"slice_impls": [_Impl("s0", "dev_verify_failed")]},
    ):
        arguments = {
            "tier": tier,
            "slice_": tier.slices[1],
            "slice_impls": [_Impl("s0", "success")],
            "resumed_slice_ids": set(),
            "spec": object(),
            "bv_gate": "dev_verify",
            "no_surface": False,
            "declared_test_diagnostic": False,
            **kwargs,
        }
        assert tier_workflow._earlier_declared_plan(**arguments) is None
    monkeypatch.setattr(
        _build_verify, "supports_declared_verification_checkpoints", lambda _spec: False,
    )
    assert tier_workflow._earlier_declared_plan(
        tier=tier,
        slice_=tier.slices[1],
        slice_impls=[_Impl("s0", "success")],
        resumed_slice_ids=set(),
        spec=object(),
        bv_gate="dev_verify",
        no_surface=False,
        declared_test_diagnostic=False,
    ) is None


def test_gate_keywords_are_empty_without_a_plan():
    assert tier_workflow._earlier_declared_gate_kwargs(None) == {}


def test_retry_text_is_unchanged_without_a_failing_earlier_file():
    text = json.dumps({"records": [], "trust": "x"}, sort_keys=True)
    assert tier_workflow._earlier_declared_retry_text(text, None) == (text, ())
    assert tier_workflow._earlier_declared_retry_text(
        text, {"files": [{"slice_id": "s0", "result": "passed",
                          "tests_run": 1, "tests_failed": 0}]},
    ) == (text, ())


def test_plays_that_ran_no_earlier_file_add_nothing_to_the_summary():
    plan = tier_workflow._EarlierDeclaredPlan(
        slice_ids=("s0",),
        verification_directives=(_directive("s0"), _directive("s1")),
        earlier_paths={},
    )
    empty_play = {"play": 1, "files": [], "earlier_files_failed": 0}
    retry = {"retry_attempt": 1, "named_earlier_slices": []}
    assert tier_workflow._earlier_declared_summary(
        plan, [empty_play], [retry], (),
    ) == {}
    ran_play = {"play": 2, "files": [{"slice_id": "s0"}], "earlier_files_failed": 0}
    assert tier_workflow._earlier_declared_summary(
        plan, [empty_play, ran_play], [retry], (),
    ) == {
        "earlier_declared_plays": [ran_play],
        "earlier_declared_retries": [retry],
    }


def test_no_limit_moved():
    parameters = inspect.signature(tier_workflow.run_tier).parameters
    assert parameters["build_retries"].default == 2
    assert tier_workflow._BUILD_PROGRESS_EXTENSION_RETRIES == 1


# --- the end-of-retries replay of the unchanged slice gate -----------------------
#
# When the retries are spent, the last play is red, the runner cannot show that
# only earlier files are red, at least one earlier file failed, and the last
# play's broad suite has no failure after comparison, no unavailable flag, a
# green build and the slice's own declared files passing, the slice gate is
# played once more on the same bytes with the slice's own directive only, and
# its class is taken.


_REPLAY_PLAN = {"s1": {1: "break", 2: "break", 3: "break"}}


def _replays(run: _Run, slice_id: str = "s1") -> list[dict]:
    """Slice gate plays of a later slice that carried its own surface only."""

    return [
        play for play in run.slice_plays(slice_id)
        if play["surface_slices"] == [slice_id]
    ]


def _calls_between_last_play_and_replay(run: _Run) -> list[tuple]:
    plays = [
        index for index, item in enumerate(run.order)
        if item[0] == "play" and item[1] == "slice" and item[2] == "dev_verify_s1"
    ]
    replay = plays[-1]
    last = plays[-2]
    return [item for item in run.order[last + 1:replay] if item[0] == "call"]


def _same_end(changed: _Run, before: _Run) -> None:
    assert changed.rc == before.rc
    assert changed.summary["status"] == before.summary["status"]
    assert changed.summary.get("rollback_applied") == (
        before.summary.get("rollback_applied")
    )
    assert changed.outcome.get("detail_status") == before.outcome.get("detail_status")
    assert changed.backend.calls == before.backend.calls
    assert [
        (play["kind"], play["bench_id"], play["surface_slices"], play["rc"])
        for play in changed.gate.plays
    ] == [
        (play["kind"], play["bench_id"], play["surface_slices"], play["rc"])
        for play in before.gate.plays
    ]
    assert changed.summary["phase_1_slices"] == before.summary["phase_1_slices"]


def _no_replay_record(run: _Run) -> None:
    for row in run.summary["phase_1_slices"]:
        assert "earlier_declared_replay" not in row
    assert not run.events("slice_gate_earlier_declared_replay")


@pytest.mark.timeout(600)
def test_replay_keeps_a_slice_red_only_on_an_earlier_file_over_preexisting_failures(
    tmp_path, monkeypatch,
):
    changed = _run(
        tmp_path / "changed", monkeypatch,
        plan=_REPLAY_PLAN, broad_preexisting=True,
    )
    base = _run(
        tmp_path / "base", monkeypatch,
        plan=_REPLAY_PLAN, broad_preexisting=True, base_behaviour=True,
    )

    # The first slice: one play on its own surface, as before.
    assert [play["surface_slices"] for play in changed.slice_plays("s0")] == [["s0"]]
    # The later slice: the first play and two build-feedback retries, each
    # with the earlier file, then exactly one play of its own surface only.
    plays = changed.slice_plays("s1")
    assert [play["surface_slices"] for play in plays] == [
        ["s0", "s1"], ["s0", "s1"], ["s0", "s1"], ["s1"],
    ]
    assert changed.backend.calls == {"s0": 1, "s1": 3}
    assert len(changed.row("s1")["earlier_declared_retries"]) == 2
    for play in plays[:3]:
        # Failures that were there before only: none after comparison, the
        # broad suite did not pass outright, so the runner gives no complete
        # failure set; the own file passes and the earlier file fails.
        assert play["values"]["tests_failed"] == 0.0
        assert play["values"]["dev_verify_candidate_tests_failed"] == 1.0
        assert play["values"]["dev_verify_declared_test_files_failed"] == 1.0
        assert tier_workflow.REPAIR_FAILURE_SET_OUTPUT_KEY not in json.loads(
            play["raw_output"]
        )
        assert play["rc"] == 1
        assert play["focused"] == [_test("s0"), _test("s1")]
    replay = plays[3]
    assert replay["focused"] == [_test("s1")]
    assert replay["suite_plays"] == 1
    assert replay["rc"] == 0
    # The replay plays the same bytes the last play played, with no
    # implementer call (and so no write or restore) in between.
    assert replay["source"] == plays[2]["source"]
    assert _calls_between_last_play_and_replay(changed) == []
    # Its call is the unchanged slice gate: the own directive only.
    assert "declared_verification_surface" in replay["parameters"]
    assert [
        item["slice_id"]
        for item in replay["parameters"]["declared_verification_surface"]["slices"]
    ] == ["s1"]
    # The replay is green: the slice is kept, accepted and flagged.
    row = changed.row("s1")
    assert row["classification"] == "success"
    assert row["build_verify"] == "success"
    assert row["earlier_declared_red_at_exhaustion"] == ["s0"]
    assert changed.summary["status"] != "slice_failed"
    assert changed.summary.get("rollback_applied") == (
        base.summary.get("rollback_applied")
    )
    # The record: one replay, told apart from the ordinary plays.
    assert [
        "replay" in play for play in row["earlier_declared_plays"]
    ] == [False, False, False]
    assert [play["play"] for play in row["earlier_declared_plays"]] == [1, 2, 3]
    tests_errored = replay["values"].get("tests_errored")
    assert row["earlier_declared_replay"] == {
        "play": 4,
        "replay": True,
        "replay_of_play": 3,
        "retry_attempt": 2,
        "earlier_slices": ["s0"],
        "earlier_slices_red": ["s0"],
        "classification": "success",
        "files": [],
        "earlier_files_failed": 0,
        "only_earlier_red": False,
        "classification_set_by_earlier": "no",
        "declared_test_files_run": 1,
        "declared_test_files_failed": 0,
        "tests_failed": 0,
        "tests_errored": None if tests_errored is None else int(tests_errored),
        "duration_s": 0.0,
    }
    events = changed.events("slice_gate_earlier_declared_replay")
    assert len(events) == 1
    assert {
        key: value for key, value in events[0].items()
        if key not in {"phase", "slice_id", "status"}
    } == row["earlier_declared_replay"]
    assert len(changed.events("slice_gate_earlier_declared_red_at_exhaustion")) == 1
    # The row's own declared-path list is the base's; the added records hold
    # no path.
    recorded = json.dumps([
        row["earlier_declared_replay"],
        row["earlier_declared_plays"],
        events,
    ])
    assert _test("s0") not in recorded
    assert _test("s1") not in recorded
    assert _src("s1") not in recorded
    # The tier went on to the final shipping play, which refuses exactly as
    # the tier did without the earlier files (the base kept s1 on one play).
    assert base.backend.calls["s1"] == 1
    assert base.row("s1")["classification"] == "success"
    changed_final = _final_plays(changed)
    base_final = _final_plays(base)
    assert len(changed_final) == len(base_final) == 1
    assert changed_final[0]["surface_slices"] == base_final[0]["surface_slices"]
    assert changed_final[0]["focused"] == base_final[0]["focused"]
    assert changed_final[0]["rc"] == base_final[0]["rc"] != 0
    for path in (_test("s0"), _test("s1")):
        assert _declared_lines(changed_final[0]["raw_output"], path) == (
            _declared_lines(base_final[0]["raw_output"], path)
        )
    assert changed.rc == base.rc != 0
    assert changed.summary["status"] == base.summary["status"]
    assert changed.outcome.get("detail_status") == base.outcome.get("detail_status")


@pytest.mark.timeout(600)
def test_no_replay_when_the_last_play_has_a_new_broad_failure(tmp_path, monkeypatch):
    changed = _run(
        tmp_path / "changed", monkeypatch, plan=_REPLAY_PLAN,
        broad_preexisting=True, broad_new_on_call=3,
    )
    before = _run(
        tmp_path / "before", monkeypatch, plan=_REPLAY_PLAN,
        broad_preexisting=True, broad_new_on_call=3, no_replay=True,
    )

    plays = changed.slice_plays("s1")
    assert [play["surface_slices"] for play in plays] == [["s0", "s1"]] * 3
    assert len(_replays(changed)) == 0
    # One failure the clean base does not have: the comparison is not
    # "failures that were there before only", so both broad failures count.
    assert plays[2]["values"]["dev_verify_new_failures"] == 1.0
    assert plays[2]["values"]["tests_failed"] == 2.0
    assert [play["values"]["tests_failed"] for play in plays[:2]] == [0.0, 0.0]
    row = changed.row("s1")
    assert row["classification"] == "dev_verify_failed"
    assert "earlier_declared_red_at_exhaustion" not in row
    assert changed.summary["status"] == "slice_failed"
    assert changed.summary["rollback_applied"] is True
    _no_replay_record(changed)
    _same_end(changed, before)


@pytest.mark.timeout(600)
def test_no_replay_when_the_own_declared_file_is_red(tmp_path, monkeypatch):
    changed = _run(
        tmp_path / "changed", monkeypatch, plan=_REPLAY_PLAN,
        broad_preexisting=True, own_red=(_test("s1"),),
    )
    before = _run(
        tmp_path / "before", monkeypatch, plan=_REPLAY_PLAN,
        broad_preexisting=True, own_red=(_test("s1"),), no_replay=True,
    )

    plays = changed.slice_plays("s1")
    assert [play["surface_slices"] for play in plays] == [["s0", "s1"]] * 3
    assert len(_replays(changed)) == 0
    assert plays[2]["values"]["tests_failed"] == 0.0
    assert plays[2]["values"]["dev_verify_declared_test_files_failed"] == 2.0
    assert changed.row("s1")["classification"] == "dev_verify_failed"
    assert changed.summary["status"] == "slice_failed"
    _no_replay_record(changed)
    _same_end(changed, before)


@pytest.mark.timeout(600)
def test_a_red_replay_ends_the_slice_as_a_red_slice_gate(tmp_path, monkeypatch):
    changed = _run(
        tmp_path / "changed", monkeypatch, plan=_REPLAY_PLAN,
        broad_preexisting=True, own_alone_red=True,
    )
    before = _run(
        tmp_path / "before", monkeypatch, plan=_REPLAY_PLAN,
        broad_preexisting=True, own_alone_red=True, no_replay=True,
    )

    plays = changed.slice_plays("s1")
    assert [play["surface_slices"] for play in plays] == [
        ["s0", "s1"], ["s0", "s1"], ["s0", "s1"], ["s1"],
    ]
    assert len(_replays(changed)) == 1
    assert plays[3]["rc"] == 1
    assert plays[3]["source"] == plays[2]["source"]
    assert _calls_between_last_play_and_replay(changed) == []
    row = changed.row("s1")
    assert row["classification"] == "dev_verify_failed"
    assert row["build_verify"] == "dev_verify_failed"
    assert "earlier_declared_red_at_exhaustion" not in row
    assert not changed.events("slice_gate_earlier_declared_red_at_exhaustion")
    assert row["earlier_declared_replay"]["classification"] == "dev_verify_failed"
    assert row["earlier_declared_replay"]["replay"] is True
    assert row["earlier_declared_replay"]["play"] == 4
    assert row["earlier_declared_replay"]["declared_test_files_failed"] == 1
    assert len(changed.events("slice_gate_earlier_declared_replay")) == 1
    # Restored and halted as the tier ends a slice whose gate is red.
    assert changed.summary["status"] == before.summary["status"] == "slice_failed"
    assert changed.summary["rollback_applied"] is True
    assert before.summary["rollback_applied"] is True
    assert not (changed.repo / _src("s1")).exists()
    assert changed.rc == before.rc != 0
    assert changed.outcome.get("detail_status") == before.outcome.get("detail_status")
    assert changed.backend.calls == before.backend.calls
    assert before.row("s1")["classification"] == "dev_verify_failed"


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("plan", "own_red", "inject", "plays_expected", "status"),
    [
        pytest.param(
            _REPLAY_PLAN, (), {3: {"dev_verify_structurally_valid": 0.0}},
            3, "slice_failed", id="broad-suite-structurally-invalid",
        ),
        pytest.param(
            _REPLAY_PLAN, (), {3: {"dev_verify_build_setting_runs_failed": 1.0}},
            3, "slice_failed", id="build-setting-run-red",
        ),
        pytest.param(
            _REPLAY_PLAN, (), {3: {"dev_verify_go_test_deps_unavailable": 1.0}},
            3, "slice_failed", id="unavailable-flag",
        ),
        pytest.param(
            _REPLAY_PLAN, (), {3: {"dev_verify_infrastructure_unavailable": 1.0}},
            3, "slice_inconclusive", id="last-play-classed-unavailable",
        ),
        pytest.param(
            {"s1": {1: "break", 2: "break", 3: "transport"}}, (), None,
            2, None, id="retry-ended-on-a-terminal",
        ),
        pytest.param(
            # The third play fails the own file only, no earlier file.
            {"s1": {1: "break", 2: "break", 3: "plain"}}, (_test("s1"),), None,
            3, "slice_failed", id="no-earlier-file-failed",
        ),
    ],
)
def test_no_replay_where_a_bar_of_the_replay_fails(
    tmp_path, monkeypatch, plan, own_red, inject, plays_expected, status,
):
    run = _run(
        tmp_path, monkeypatch, plan=plan, broad_preexisting=True,
        own_red=own_red, inject=inject,
    )

    plays = run.slice_plays("s1")
    assert [play["surface_slices"] for play in plays] == (
        [["s0", "s1"]] * plays_expected
    )
    assert len(_replays(run)) == 0
    _no_replay_record(run)
    assert run.rc != 0
    if status is not None:
        assert run.summary["status"] == status
    row = run.row("s1")
    assert not row["classification"].startswith("success")
    assert "earlier_declared_red_at_exhaustion" not in row


@pytest.mark.timeout(600)
def test_no_replay_when_the_runner_proves_only_earlier_files_red(
    tmp_path, monkeypatch,
):
    # The broad suite passes outright: the as-built proof keeps the slice.
    run = _run(tmp_path, monkeypatch, plan=_REPLAY_PLAN)

    plays = run.slice_plays("s1")
    assert [play["surface_slices"] for play in plays] == [["s0", "s1"]] * 3
    assert len(_replays(run)) == 0
    row = run.row("s1")
    assert row["classification"] == "success"
    assert row["earlier_declared_red_at_exhaustion"] == ["s0"]
    assert [play["only_earlier_red"] for play in row["earlier_declared_plays"]] == [
        True, True, True,
    ]
    _no_replay_record(run)


@pytest.mark.timeout(600)
def test_single_slice_tier_red_on_its_own_file_plays_no_replay(tmp_path, monkeypatch):
    changed = _run(
        tmp_path / "changed", monkeypatch, tiers=(("s0",),),
        broad_preexisting=True, own_red=(_test("s0"),),
    )
    before = _run(
        tmp_path / "before", monkeypatch, tiers=(("s0",),),
        broad_preexisting=True, own_red=(_test("s0"),), no_replay=True,
    )

    assert [play["surface_slices"] for play in changed.slice_plays("s0")] == (
        [["s0"]] * 3
    )
    assert changed.backend.calls == {"s0": 3}
    _no_replay_record(changed)
    _same_end(changed, before)


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("runners", "extra_parameters"),
    [
        pytest.param(
            {"verify": "crucible.common.runners.polyglot"},
            None,
            id="host-verify-gate",
        ),
        pytest.param(
            {"dev_verify": _OTHER_RUNNER},
            {"swebench_metadata": {
                "container_id": "authoring-container",
                "repo": "example/project",
                "version": "1.0",
            }},
            id="container-without-checkpoint-capability",
        ),
    ],
)
def test_other_gates_and_runners_play_no_replay_at_the_end_of_the_retries(
    tmp_path, monkeypatch, runners, extra_parameters,
):
    calls = _stub_gate_run(
        tmp_path, monkeypatch, runners=runners, extra_parameters=extra_parameters,
        red_slice="s1",
    )

    later = [call for call in calls if call.get("slice_id") == "s1"]
    # The first play and two retries, then nothing more.
    assert len(later) == 3
    assert all("verification_directives" not in call for call in later)


def _replay_outcome(
    *,
    classification="dev_verify_failed",
    values=None,
    lines=("status=failed",),
    build=None,
):
    path = _test("s0")
    text = "\n".join(
        f"path={path} {line} parser=pytest tests_run=1 baseline=absent "
        "comparison=none reason=x"
        for line in lines
    )
    base_values = {
        "tests_failed": 0.0,
        "tests_errored": 0.0,
        "dev_verify_candidate_tests_failed": 1.0,
        "dev_verify_structurally_valid": 1.0,
        "dev_verify_tests_run": 5.0,
        "dev_verify_declared_test_files_failed": 1.0,
    }
    base_values.update(values or {})
    runner = _build_verify.RunnerResult(
        role="dev_verify",
        runner=_RUNNER,
        returncode=1,
        values=base_values,
        raw_output=json.dumps({"values": {}, "raw_output": text}).encode(),
        stderr=b"",
        duration_s=0.0,
    )
    return _build_verify.BuildVerifyOutcome(
        classification, build=build, verify=None, dev_verify=runner,
    )


def test_replay_bars_read_the_last_play_alone():
    plan = tier_workflow._EarlierDeclaredPlan(
        slice_ids=("s0",),
        verification_directives=(_directive("s0"), _directive("s1")),
        earlier_paths={_src("s0"): "s0", _test("s0"): "s0"},
    )
    due = tier_workflow._earlier_declared_replay_due
    assert due(_replay_outcome(), plan, retries_spent=True) is True
    red_build = _build_verify.RunnerResult(
        role="build",
        runner="stub",
        returncode=1,
        values={},
        raw_output=b"",
        stderr=b"",
        duration_s=0.0,
    )
    barred = [
        due(_replay_outcome(), plan, retries_spent=False),
        due(_replay_outcome(), None, retries_spent=True),
        due(_replay_outcome(classification="partial"), plan, retries_spent=True),
        due(_replay_outcome(build=red_build), plan, retries_spent=True),
        due(_replay_outcome(values={"tests_failed": 1.0}), plan, retries_spent=True),
        due(_replay_outcome(values={"tests_errored": 1.0}), plan, retries_spent=True),
        due(
            _replay_outcome(values={"dev_verify_structurally_valid": 0.0}),
            plan, retries_spent=True,
        ),
        due(_replay_outcome(values={"dev_verify_tests_run": 0.0}), plan, retries_spent=True),
        due(
            _replay_outcome(values={"dev_verify_baseline_unavailable": 1.0}),
            plan, retries_spent=True,
        ),
        due(
            _replay_outcome(values={"dev_verify_build_settings_unavailable": 1.0}),
            plan, retries_spent=True,
        ),
        due(
            _replay_outcome(values={"dev_verify_build_setting_runs_failed": 1.0}),
            plan, retries_spent=True,
        ),
        due(
            _replay_outcome(values={"dev_verify_go_added_tests_missing": 1.0}),
            plan, retries_spent=True,
        ),
        # The own declared file failed as well.
        due(
            _replay_outcome(values={"dev_verify_declared_test_files_failed": 2.0}),
            plan, retries_spent=True,
        ),
        # No earlier file's record is failed.
        due(
            _replay_outcome(
                lines=("status=passed",),
                values={"dev_verify_declared_test_files_failed": 0.0},
            ),
            plan, retries_spent=True,
        ),
        # Two lines for one path: the record cannot say failed.
        due(
            _replay_outcome(lines=("status=failed", "status=failed")),
            plan, retries_spent=True,
        ),
        # Values the predicate cannot read are no replay, never an error.
        due(_replay_outcome(values={"tests_failed": "x"}), plan, retries_spent=True),
    ]
    assert barred == [False] * 16
    assert tier_workflow._earlier_declared_replay_summary(None) == {}


def test_replay_is_barred_by_a_new_or_worsened_broad_failure_alone():
    plan = tier_workflow._EarlierDeclaredPlan(
        slice_ids=("s0",),
        verification_directives=(_directive("s0"), _directive("s1")),
        earlier_paths={_src("s0"): "s0", _test("s0"): "s0"},
    )
    due = tier_workflow._earlier_declared_replay_due
    assert due(_replay_outcome(), plan, retries_spent=True) is True
    # A comparison that found a new or a worsened broad failure is a red
    # broad suite even where a count key reads zero.
    barred = [
        due(
            _replay_outcome(values={"dev_verify_new_failures": 1.0}),
            plan, retries_spent=True,
        ),
        due(
            _replay_outcome(values={"dev_verify_worsened_failures": 1.0}),
            plan, retries_spent=True,
        ),
    ]
    assert barred == [False, False]
    assert due(
        _replay_outcome(values={
            "dev_verify_new_failures": 0.0,
            "dev_verify_worsened_failures": 0.0,
        }),
        plan, retries_spent=True,
    ) is True


def test_a_runner_error_on_an_earlier_file_reads_unknown_and_bars_the_replay():
    plan = tier_workflow._EarlierDeclaredPlan(
        slice_ids=("s0",),
        verification_directives=(_directive("s0"), _directive("s1")),
        earlier_paths={_src("s0"): "s0", _test("s0"): "s0"},
    )
    text = f"path={_test('s0')} status=runner_error reason=x"
    runner = _build_verify.RunnerResult(
        role="dev_verify",
        runner=_RUNNER,
        returncode=2,
        values={
            "tests_failed": 0.0,
            "tests_errored": 0.0,
            "dev_verify_structurally_valid": 1.0,
            "dev_verify_tests_run": 5.0,
            "dev_verify_declared_test_files_failed": 1.0,
            "dev_verify_declared_test_files_structural_failures": 1.0,
        },
        raw_output=json.dumps({"values": {}, "raw_output": text}).encode(),
        stderr=b"",
        duration_s=0.0,
    )
    outcome = _build_verify.BuildVerifyOutcome(
        "dev_verify_failed", build=None, verify=None, dev_verify=runner,
    )
    record = tier_workflow._earlier_declared_play_record(
        outcome, plan, play=1, retry_attempt=0,
    )
    assert [item["result"] for item in record["files"]] == ["unknown"]
    assert record["earlier_files_failed"] == 0
    assert tier_workflow._earlier_declared_replay_due(
        outcome, plan, retries_spent=True,
    ) is False
