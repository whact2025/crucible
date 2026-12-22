# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for the kept-candidate suite retry mode of ``crucible.workflows.deepswe``.

Hermetic: every Docker surface, the development-suite play and the provider
are faked with the single-call fixtures of ``tests/test_workflows_deepswe.py``;
the blocker test drives the real implement workflow with a provider-free
backend. No container starts and no provider is called.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from crucible.workflows import _kept_suite as ks
from crucible.workflows import deepswe as wf
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
from tests.test_workflows_deepswe import (
    _CASCADE_EXECUTION_KEYS,
    _build_corpus,
    _checkpoint_payload,
    _git_repo,
    _lifecycle_summary,
    _patch_single_call_task,
    _prepare_parent_run,
    _PricedSingleCallBackend,
    _publish_implement_child,
    _run_summary,
    _single_call_argv,
    _single_call_candidate,
    _single_call_lifecycle_summary,
)

_DROP = object()
_PLAY_CID = "kept-suite-play-cid"
_SEED_RENDER_CID = "kept-seed-render-cid"
_RUNNER = "crucible.products.deepswe.runners.deepswe_dev_verify"


# ---------- argument and record builders ----------


def _kept_argv(tmp_path: Path, manifest: Path, kept_dir: Path, *extra: str) -> list[str]:
    # A caller's later --lifecycle-out replaces this one.
    return [
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement",
        "--kept-suite-retry", str(kept_dir),
        "--budget-usd-per-instance", "12",
        "--lifecycle-out", str(tmp_path / "kept.lifecycle.jsonl"),
        *extra,
    ]


def _kept_ns(tmp_path: Path, *extra: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest = _build_corpus(tmp_path)
    kept_dir = tmp_path / "kept"
    kept_dir.mkdir(exist_ok=True)
    return wf._parse_args(_kept_argv(tmp_path, manifest, kept_dir, *extra))


def _image_digest(image: str) -> str:
    # The faked pull's answer for an image (the fixture's ``_pull``).
    return image.split(":", 1)[0] + "@sha256:" + "a" * 64


def _kept_record_payload(ns, inst, *, base_commit: str, patch: bytes) -> dict:
    return {
        "schema_version": "crucible.deepswe.kept-single-call-record.v1",
        "task_id": inst.task_id,
        "execution_mode": "single_call",
        "image_digest": _image_digest(inst.docker_image),
        "base_commit": base_commit,
        "tests_source_identity": wf.fingerprint_task_tests_tree(
            ns.dataset, inst.task_id,
        ).to_payload(),
        "candidate_sha256": hashlib.sha256(patch).hexdigest(),
        "candidate_patch_file": "candidate.patch",
        "cost_usd": 0.5,
        "cost_upper_bound_usd": 0.5,
        "cost_incomplete": False,
        "budget_usd": 12.0,
        "single_call_policy": json.loads(
            json.dumps(wf._single_call_policy_summary(ns))
        ),
        "source_summary_sha256": "3" * 64,
        "sweep_summary_sha256": "4" * 64,
    }


def _write_kept_record(folder: Path, payload: dict, patch: bytes) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kept_record.json").write_text(
        json.dumps(payload, sort_keys=True), encoding="utf-8",
    )
    (folder / "candidate.patch").write_bytes(patch)


# ---------- the play's outcomes ----------


def _dev(returncode: int, values: dict, raw: bytes = b"{}") -> RunnerResult:
    return RunnerResult(
        role="dev_verify",
        runner=_RUNNER,
        returncode=returncode,
        values=values,
        raw_output=raw,
        stderr=b"",
        duration_s=0.0,
    )


def _regressed_outcome(ids=("pkg/mod.py::test_x",), *, extra: dict | None = None):
    payload = {"failing_test_ids": list(ids), **(extra or {})}
    return BuildVerifyOutcome(
        "dev_verify_failed",
        build=None,
        verify=None,
        dev_verify=_dev(
            1,
            {
                "dev_verify_baseline_attempted": 1.0,
                "dev_verify_baseline_passed": 0.0,
                "dev_verify_new_failures": 1.0,
                "dev_verify_worsened_failures": 0.0,
            },
            json.dumps(payload).encode("utf-8"),
        ),
    )


def _clean_outcome():
    return BuildVerifyOutcome(
        "success",
        build=None,
        verify=None,
        dev_verify=_dev(
            0,
            {
                "dev_verify_baseline_attempted": 1.0,
                "dev_verify_baseline_passed": 1.0,
                "dev_verify_new_failures": 0.0,
                "dev_verify_worsened_failures": 0.0,
            },
        ),
    )


# ---------- the task fixture ----------


def _patch_kept_task(
    tmp_path: Path,
    monkeypatch,
    *,
    play_outcome,
    fake_run_implement,
    record_overrides: dict | None = None,
    seed_files: dict[str, str] | None = None,
    attest=None,
    gate_paths=None,
    box: dict | None = None,
):
    """Patch one kept-suite task row; return ``(ns, inst, fixture)``.

    ``play_outcome`` is a ``BuildVerifyOutcome``, an exception to raise, or
    a callable of ``cwd``, ``log_dir`` and ``parameters`` returning one.
    """

    from crucible.workflows import tier

    tmp_path.mkdir(parents=True, exist_ok=True)
    seed_files = {"pkg/mod.py": "seeded\n"} if seed_files is None else seed_files
    real_attest = tier.attest_mutation_journal_settlement
    attestations: dict[str, list] = {}

    def _recording_attest(**kwargs):
        result = (attest or real_attest)(**kwargs)
        attestations.setdefault(kwargs["tier_id"], []).append(result)
        return result

    # 1. The single-call fixture: every Docker surface, the verifier and
    # the implement seam.
    single_ns, inst, fixture = _patch_single_call_task(
        tmp_path, monkeypatch,
        candidate=_single_call_candidate(),
        fake_run_implement=fake_run_implement,
        attest=_recording_attest,
    )
    fixture.seen["attest"] = attestations
    fixture.seen["play"] = []
    fixture.seen["apply"] = []
    fixture.seen["play_start"] = []
    fixture.calls.setdefault("events", [])

    # 2. One probe repository, so the base commit is known before the row.
    probe = tmp_path / "probe"
    probe_head = _git_repo(probe, {"pkg/mod.py": "before\n", "README.md": "readme\n"})

    def _populate(image, ws, *, base_commit=None, labels=None, register_container=None):
        fixture.calls.setdefault("populate", []).append(
            (image, str(ws), base_commit, labels, register_container)
        )
        fixture.calls["events"].append(f"populate:{Path(ws).name}")
        if Path(ws).name == "candidate":
            shutil.copytree(probe, ws, dirs_exist_ok=True)
            fixture.head = probe_head
            return probe_head
        return base_commit

    monkeypatch.setattr(wf, "populate_workspace_from_image", _populate)

    # 3-4. The record folder, then the kept namespace.
    kept_dir = tmp_path / "kept"
    (kept_dir / inst.task_id).mkdir(parents=True)
    ns = wf._parse_args(_kept_argv(tmp_path, single_ns.dataset, kept_dir))
    fixture.seen["kept_dir"] = kept_dir

    # 5. The kept record and its patch (the bytes the faked render returns).
    patch = _single_call_candidate().patch
    payload = _kept_record_payload(ns, inst, base_commit=probe_head, patch=patch)
    for key, value in (record_overrides or {}).items():
        if value is _DROP:
            payload.pop(key, None)
        else:
            payload[key] = value
    _write_kept_record(kept_dir / inst.task_id, payload, patch)
    fixture.seen["record"] = payload

    # 6. The seams of the mode.
    def _apply(workspace, candidate, *, expected_base_commit, max_bytes):
        for relative, text in seed_files.items():
            target = Path(workspace) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        fixture.seen["apply"].append(Path(workspace))
        return wf.CandidateApplyReport(
            status=wf.CandidateApplyStatus.APPLIED,
            base_commit=expected_base_commit,
            candidate_sha256=candidate.sha256,
        )

    monkeypatch.setattr(wf, "_apply_kept_candidate", _apply)
    start_authoring = wf.start_authoring_container

    def _start_authoring(inst, *, host_workspace, host_logs_dir,
                         container_name=None, labels=None, register_container=None):
        if container_name is not None and container_name.endswith("-kept-suite-play"):
            fixture.seen["play_start"].append({
                "workspace": Path(host_workspace),
                "logs": Path(host_logs_dir),
                "labels": labels,
            })
            fixture.calls["events"].append(f"start_{_PLAY_CID}")
            if register_container is not None:
                register_container(_PLAY_CID)
            return _PLAY_CID
        return start_authoring(
            inst, host_workspace=host_workspace, host_logs_dir=host_logs_dir,
            container_name=container_name, labels=labels,
            register_container=register_container,
        )

    monkeypatch.setattr(wf, "start_authoring_container", _start_authoring)
    start_render = wf.start_patch_render_container

    def _start_render(inst, *, host_workspace, container_name=None, labels=None,
                      register_container=None):
        phase = labels.get("io.crucible.phase") if labels else None
        if phase == "kept-seed-patch-render" or (
            container_name is not None and container_name.endswith("-kept-seed-render")
        ):
            fixture.seen.setdefault("seed_render", []).append(Path(host_workspace))
            fixture.calls["events"].append(f"start_{_SEED_RENDER_CID}")
            if register_container is not None:
                register_container(_SEED_RENDER_CID)
            return _SEED_RENDER_CID
        return start_render(
            inst, host_workspace=host_workspace, container_name=container_name,
            labels=labels, register_container=register_container,
        )

    monkeypatch.setattr(wf, "start_patch_render_container", _start_render)

    def _play(spec, *, cwd, log_dir, parameters):
        fixture.seen["play"].append({
            "cwd": Path(cwd),
            "log_dir": Path(log_dir),
            "parameters": parameters,
        })
        fixture.calls["events"].append("play")
        if isinstance(play_outcome, BaseException):
            raise play_outcome
        if callable(play_outcome):
            return play_outcome(cwd=Path(cwd), log_dir=Path(log_dir), parameters=parameters)
        return play_outcome

    monkeypatch.setattr(wf, "_run_kept_suite_play", _play)
    monkeypatch.setattr(
        wf,
        "judge_gate_setting_paths",
        lambda *a, **k: None if gate_paths is None else json.loads(json.dumps(gate_paths)),
    )
    if box is not None:
        box["inst"] = inst
        box["fixture"] = fixture
        box["ns"] = ns
    return ns, inst, fixture


def _known_end(summary: dict) -> str | None:
    """The row's end, asserted to be a word of the closed tuple or no end."""

    end = summary.get("kept_suite_end")
    assert end is None or end in ks.ENDS, end
    return end


def _run_kept_task(tmp_path: Path, monkeypatch, *, box: dict | None = None, **kwargs):
    from crucible.common.cost import CostAccumulator

    ns, inst, fixture = _patch_kept_task(tmp_path, monkeypatch, box=box, **kwargs)
    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd").resolve()
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)
    if box is not None and box.get("failure") is not None:
        raise box["failure"]
    return summary, fixture, inst, run_dir


def _kept_editing_run_implement(
    box: dict, *, classification="success", rc=0, edit=True, raise_on_entry=None,
):
    """The retry's fake implement call; it checks the call's identity.

    ``raise_on_entry``, when given, is raised after the call is counted and
    the marker read, before any check, write or publication.
    """

    from crucible.products.deepswe.prompts import DEEPSWE_SYSTEM_PROMPT
    from crucible.products.deepswe.spec_synthesis import synthesize_starter_spec

    def _fake(
        args,
        *,
        cwd,
        directive,
        system_prompt,
        development_budget_ledger,
        container_id,
        container_workdir,
        read_call_limit,
    ):
        box["called"] = box.get("called", 0) + 1
        if "fixture" in box:
            box["fixture"].calls["events"].append("implement_call")
        marker = Path(args.spec).parent / "kept_suite_retry_started.json"
        box["marker"] = (
            json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
        )
        if raise_on_entry is not None:
            raise raise_on_entry
        box["seen_before"] = (Path(cwd) / "pkg" / "mod.py").read_text(encoding="utf-8")
        box["intent"] = directive.intent
        box["kwargs"] = {
            "args": args,
            "cwd": Path(cwd),
            "directive": directive,
            "system_prompt": system_prompt,
            "ledger": development_budget_ledger,
            "container_id": container_id,
            "container_workdir": container_workdir,
            "read_call_limit": read_call_limit,
        }
        try:
            starter = synthesize_starter_spec(box["inst"], task_budget_usd=12.0).intent
            expected_ids = box.get("expected_ids", ("pkg/mod.py::test_x",))
            remaining = box.get("remaining", 11.5)
            assert directive.slice_id == args.slice_id == "single-call"
            assert directive.intent.startswith(starter)
            assert directive.intent.count(ks.KEPT_SUITE_RETRY_BLOCK) == 1
            assert directive.intent == ks.retry_intent(starter, expected_ids)
            assert json.loads(directive.intent.splitlines()[-1])[
                "failing_test_ids"
            ] == list(expected_ids)
            assert directive == wf._single_call_directive(
                SimpleNamespace(intent=directive.intent), ("README.md", "pkg"),
            )
            assert system_prompt == DEEPSWE_SYSTEM_PROMPT
            assert container_id == "authoring-cid"
            assert container_workdir == "/app"
            assert read_call_limit == 96
            assert args.max_turns == 90
            assert args.budget_usd == pytest.approx(remaining)
            assert args.read_limit_write_turn is True
            assert args.output_limit_continuation is True
            assert "kept_suite_instances" in Path(args.spec).parts
            assert development_budget_ledger.policy.digest == (
                wf._single_call_development_budget_policy(remaining).digest
            )
            development_budget_ledger.require_role("implementer")
            with pytest.raises(ValueError, match="no allocation"):
                development_budget_ledger.require_role("architect_planner")
        except AssertionError as exc:
            box["failure"] = exc
            raise
        if edit:
            (Path(cwd) / "pkg" / "mod.py").write_text("after\n", encoding="utf-8")
        _publish_implement_child(
            Path(args.spec),
            classification=classification,
            cost_usd=box.get("cost_usd", 0.5),
        )
        return rc

    return _fake


def _no_call(box: dict):
    def _fake(*_args, **_kwargs):
        box["called"] = box.get("called", 0) + 1
        raise AssertionError("no further implementer invocation may be made")

    return _fake


def _task_root(tmp_path: Path, task_id: str) -> Path:
    return tmp_path / "s" / "kept_suite_instances" / task_id


def _marker(tmp_path: Path, task_id: str) -> Path:
    return _task_root(tmp_path, task_id) / "kept_suite_retry_started.json"


def _populated(fixture) -> list[str]:
    return [Path(entry[1]).name for entry in fixture.calls.get("populate", [])]


def _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst):
    assert box.get("called", 0) == 0
    assert summary["kept_suite_calls_new"] == 0
    assert summary["kept_suite_retry_operation_id"] is None
    assert not _marker(tmp_path, inst.task_id).exists()
    assert fixture.verifier_calls == 1
    assert summary["status"] == "resolved"


# ---------- arguments ----------


def test_kept_suite_parse_sets_mode_and_root(tmp_path: Path):
    """The flag selects the kept-suite mode, its own instance root and no breach."""

    ns = _kept_ns(tmp_path)
    assert isinstance(ns.kept_suite_retry, Path)
    assert ns.kept_suite_retry == (tmp_path / "kept").resolve()
    assert ns.single_call is False
    assert wf.KEPT_SUITE_MODE == "kept_suite"
    assert wf._execution_mode(ns) == "kept_suite"
    assert wf.KEPT_SUITE_INSTANCE_ROOT == "kept_suite_instances"
    assert wf._instance_root_name(ns) == "kept_suite_instances"
    assert ns.no_include_breach is True


def _refusal_case(tmp_path: Path, row: str) -> tuple[list[str], str]:
    from crucible.workflows._diagnostic_cost import DIAGNOSTIC_COST_POLICY

    manifest = _build_corpus(tmp_path)
    kept_dir = tmp_path / "kept"
    kept_dir.mkdir()
    base = _kept_argv(tmp_path, manifest, kept_dir)
    lifecycle = ["--lifecycle-out", str(tmp_path / "kept.lifecycle.jsonl")]
    head = base[: base.index("--budget-usd-per-instance")]
    if row == "implement":
        return (
            [arg for arg in base if arg != "--implement"],
            "--kept-suite-retry requires --implement",
        )
    if row == "single_call":
        return [*base, "--single-call"], "--kept-suite-retry does not accept --single-call"
    if row == "budget":
        return (
            [*head, *lifecycle],
            "--kept-suite-retry requires a positive --budget-usd-per-instance",
        )
    if row == "planner_count":
        return [*base, "--planner-count", "1"], "--kept-suite-retry does not accept --planner-count"
    if row == "planner_tool_call_limit":
        return (
            [*base, "--planner-tool-call-limit", "7"],
            "--kept-suite-retry does not accept --planner-tool-call-limit",
        )
    if row == "planner_tool_result_bytes":
        return (
            [*base, "--planner-tool-result-bytes", "4096"],
            "--kept-suite-retry does not accept --planner-tool-result-bytes",
        )
    if row == "replan":
        return [*base, "--replan"], "--kept-suite-retry does not accept --replan"
    if row == "planner_output_limit_continuation":
        return (
            [*base, "--planner-output-limit-continuation", "on"],
            "--kept-suite-retry does not accept --planner-output-limit-continuation",
        )
    if row == "diagnostic_cost_policy":
        return (
            [
                *base, "--budget-usd", "5",
                "--backend-limit-mode", "diagnostic",
                "--backend-limit-deadline-seconds", "60",
                "--diagnostic-cost-policy", DIAGNOSTIC_COST_POLICY,
            ],
            "--kept-suite-retry does not accept --diagnostic-cost-policy",
        )
    if row == "lifecycle_out":
        return (
            base[: base.index("--lifecycle-out")],
            "--kept-suite-retry requires --lifecycle-out",
        )
    overlap = "--kept-suite-retry must not overlap --spec or --dataset"
    if row == "directory_absent":
        return (
            _kept_argv(tmp_path, manifest, tmp_path / "absent"),
            "--kept-suite-retry requires an existing directory",
        )
    if row == "overlap_spec":
        (tmp_path / "s").mkdir()
        return _kept_argv(tmp_path, manifest, tmp_path / "s"), overlap
    if row == "overlap_contains_both":
        # DIR is the common parent of the --spec root and the dataset folder:
        # it equals neither and lies inside neither, it contains both.
        assert manifest.parent != tmp_path
        assert manifest.parent.is_relative_to(tmp_path)
        return _kept_argv(tmp_path, manifest, tmp_path), overlap
    assert row == "overlap_dataset"
    inside = manifest.parent / "kept"
    inside.mkdir()
    return _kept_argv(tmp_path, manifest, inside), overlap


@pytest.mark.parametrize(
    "row",
    (
        "implement",
        "single_call",
        "budget",
        "planner_count",
        "planner_tool_call_limit",
        "planner_tool_result_bytes",
        "replan",
        "planner_output_limit_continuation",
        "diagnostic_cost_policy",
        "lifecycle_out",
        "directory_absent",
        "overlap_spec",
        "overlap_contains_both",
        "overlap_dataset",
    ),
)
def test_kept_suite_argument_refusals(tmp_path: Path, capsys, row: str):
    """Each refused combination exits 2 with its exact message and no path."""

    argv, message = _refusal_case(tmp_path, row)
    with pytest.raises(SystemExit) as exc:
        wf._parse_args(argv)
    assert exc.value.code == 2
    last_line = capsys.readouterr().err.strip().splitlines()[-1]
    assert last_line.endswith(f"error: {message}")
    assert str(tmp_path) not in last_line


def test_kept_suite_flag_absent_keeps_every_mode(tmp_path: Path):
    """Without the flag the cascade and the single call parse exactly as before."""

    manifest = _build_corpus(tmp_path)
    cascade = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
    ])
    single = wf._parse_args(_single_call_argv(tmp_path, manifest))
    assert cascade.kept_suite_retry is None
    assert single.kept_suite_retry is None
    assert wf._execution_mode(cascade) is None
    assert wf._instance_root_name(cascade) == "instances"
    assert cascade.no_include_breach is False
    assert wf._execution_mode(single) == "single_call"
    assert wf._instance_root_name(single) == "single_call_instances"
    assert single.no_include_breach is True


def test_kept_suite_forces_breach_off(tmp_path: Path, monkeypatch):
    """Breach is off in the mode, so the preflight is given no clean-listing callback."""

    explicit = _kept_ns(tmp_path / "explicit", "--no-include-breach")
    assert explicit.no_include_breach is True

    preflight_calls: list[dict] = []
    ns, inst, fixture = _patch_kept_task(
        tmp_path / "row", monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call({}),
    )
    assert ns.no_include_breach is True
    real_preflight = wf._run_dev_verify_preflight

    def _preflight(**kwargs):
        preflight_calls.append(kwargs)
        return real_preflight(**kwargs)

    monkeypatch.setattr(wf, "_run_dev_verify_preflight", _preflight)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "row" / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert len(preflight_calls) == 1
    assert preflight_calls[0]["clean_listing_callback"] is None
    assert summary["kept_suite_end"] == "suite_no_regression"


# ---------- the kept record ----------


@pytest.mark.parametrize(
    ("overrides", "end", "error"),
    (
        pytest.param(
            {"reward": 1.0},
            "kept_record_invalid",
            "the kept record is not a valid kept single-call record; "
            "no container was started",
            id="extra_key_reward",
        ),
        pytest.param(
            {"cost_usd": _DROP},
            "kept_record_incomplete",
            "the kept record lacks 1 required field(s); no container was started",
            id="missing_key",
        ),
        pytest.param(
            {"candidate_sha256": "0" * 64},
            "kept_record_invalid",
            "the kept record is not a valid kept single-call record; "
            "no container was started",
            id="bad_digest",
        ),
        pytest.param(
            {"budget_usd": 11.0},
            "kept_record_mismatch",
            "the kept record does not match this task: budget",
            id="budget_differs",
        ),
    ),
)
def test_kept_record_refused_before_any_container(
    tmp_path: Path, monkeypatch, overrides, end, error,
):
    """A refused record ends the row before any image pull, population or container."""

    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
        record_overrides=overrides,
    )

    assert summary["status"] == "setup_failed"
    assert summary["rc"] == 2
    assert summary["authoring_status"] == "failed"
    assert summary["failure_phase"] == "kept_suite_record"
    assert summary["failure_kind"] == end
    assert summary["kept_suite_end"] == end
    assert summary["kept_suite_calls_new"] == 0
    assert summary["error"] == error
    for surface in ("pull", "authoring", "render", "populate", "verifier"):
        assert surface not in fixture.calls, surface
    assert fixture.seen["play"] == []
    assert box.get("called", 0) == 0
    assert fixture.verifier_calls == 0
    assert not _marker(tmp_path, inst.task_id).exists()


@pytest.mark.parametrize(
    ("field", "overrides"),
    (
        ("image_digest", {"image_digest": "registry.example/other@sha256:" + "b" * 64}),
        (
            "tests_source",
            {"tests_source_identity": {
                "schema": "crucible.deepswe.tests-tree.v1",
                "sha256": "f" * 64, "file_count": 1,
                "directory_count": 1, "total_bytes": 1,
            }},
        ),
        ("base_commit", {"base_commit": "f" * 40}),
    ),
)
def test_kept_record_mismatch_after_pull_and_fill(
    tmp_path: Path, monkeypatch, field, overrides,
):
    """A record that disagrees with the pulled image, tests or checkout is a mismatch."""

    box: dict = {}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
        record_overrides=overrides,
    )

    assert summary["kept_suite_end"] == "kept_record_mismatch"
    assert summary["failure_kind"] == "kept_record_mismatch"
    assert summary["failure_phase"] == "kept_suite_record"
    assert summary["status"] == "setup_failed"
    assert summary["error"] == f"the kept record does not match this task: {field}"
    assert "pull" in fixture.calls
    assert "authoring" not in fixture.calls
    assert _populated(fixture) == (["candidate"] if field == "base_commit" else [])
    assert fixture.seen["play"] == []
    assert box.get("called", 0) == 0
    assert fixture.verifier_calls == 0


# ---------- rows without a retry ----------


@pytest.mark.parametrize(
    "kept_cost_incomplete", (False, True), ids=("kept_cost_settled", "kept_cost_incomplete"),
)
def test_kept_suite_row_is_graded_once_without_retry(
    tmp_path: Path, monkeypatch, kept_cost_incomplete,
):
    """A clean play grades the kept candidate once and never overwrites the kept figures."""

    box: dict = {}
    summary, fixture, inst, run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
        record_overrides={"cost_incomplete": kept_cost_incomplete},
    )
    record = fixture.seen["record"]
    assert record["cost_incomplete"] is kept_cost_incomplete

    assert summary["execution_mode"] == "kept_suite"
    assert summary["kept_suite_verdict"] == "no_regression_match"
    assert summary["kept_suite_end"] == "suite_no_regression"
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)
    assert summary["cost_usd"] == 0.0
    assert summary["cost_incomplete"] is False
    assert summary["kept_suite_kept_cost_usd"] == record["cost_usd"]
    assert summary["kept_suite_kept_cost_upper_bound_usd"] == record["cost_upper_bound_usd"]
    assert summary["kept_suite_kept_candidate_sha256"] == record["candidate_sha256"]
    assert summary["kept_suite_source_summary_sha256"] == record["source_summary_sha256"]
    assert summary["kept_suite_sweep_summary_sha256"] == record["sweep_summary_sha256"]
    assert summary["kept_suite_kept_policy"] == record["single_call_policy"]
    record_bytes = (fixture.seen["kept_dir"] / inst.task_id / "kept_record.json").read_bytes()
    assert summary["kept_suite_record_sha256"] == hashlib.sha256(record_bytes).hexdigest()
    assert summary["kept_suite_read_limit_write_turn_differs"] is False
    assert summary["kept_suite_failing_ids_read"] == 0
    assert summary["kept_suite_seed"]["render_matched"] is True
    play = summary["kept_suite_play"]
    assert play["verdict"] == "no_regression_match"
    assert play["classification"] == "success"
    assert play["returncode"] == 0
    assert "raw_output" not in play
    assert set(play["values"]) <= {
        "dev_verify_baseline_attempted", "dev_verify_baseline_passed",
        "dev_verify_preexisting_failures", "dev_verify_new_failures",
        "dev_verify_worsened_failures", "dev_verify_candidate_incomparable",
        "dev_verify_baseline_unavailable", "dev_verify_infrastructure_unavailable",
        "dev_verify_source_unusable", "returncode",
    }
    assert summary["kept_suite_seed_render_container_id"] is None
    assert summary["kept_suite_play_container_id"] is None
    assert summary["mutation_journal_settlement"] is not None
    assert "single_call_operation_id" not in summary
    assert "architect_operation_id" not in summary
    assert len(fixture.calls["verifier"]) == 1
    assert _populated(fixture) == [
        "candidate", "baseline", "verifier", "grading", "kept-suite-play",
    ]
    # The play checkout and its container are gone; the graded one remains.
    assert not (run_dir / "workspaces" / inst.task_id / "kept-suite-play").exists()
    assert _PLAY_CID in fixture.calls["strict_stop"]
    assert summary["kept_suite_kept_cost_incomplete"] is kept_cost_incomplete
    assert summary["kept_suite_implementer_route_sha256"] == wf.canonical_fingerprint(
        wf._effective_deepswe_backend_pricing_identity(args=box["ns"])["roles"]["implementer"]
    )
    # Every summary key of the mode is set on a row without a further call,
    # except the keys only the further call fills.
    call_only = {
        "kept_suite_retry_run_id",
        "kept_suite_retry_run_dir",
        "kept_suite_retry_terminal_class",
        "kept_suite_retry_classification",
        "kept_suite_retry_costs",
    }
    assert call_only <= set(ks.SUMMARY_KEYS)
    assert set(ks.SUMMARY_KEYS) - call_only <= set(summary)
    record_row = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)
    assert record_row["execution_mode"] == "kept_suite"
    assert record_row["status_policy"] == "reusable"
    for key in (
        "kept_suite_kept_cost_incomplete",
        "kept_suite_implementer_route_sha256",
        "kept_suite_read_limit_write_turn_differs",
    ):
        assert record_row[key] == summary[key], key
    assert record_row["kept_suite_kept_cost_incomplete"] is kept_cost_incomplete
    assert isinstance(record_row["kept_suite_implementer_route_sha256"], str)
    assert record_row["kept_suite_read_limit_write_turn_differs"] is False


def test_kept_suite_seed_mismatch_is_unproven(tmp_path: Path, monkeypatch):
    """A seed that does not render as the kept patch ends the row before any play."""

    box: dict = {}
    candidate_patch = _single_call_candidate().patch
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )
    monkeypatch.setattr(
        wf,
        "capture_model_patch_from_container",
        lambda container_id, **kwargs: (
            b"other bytes\n" if container_id == _SEED_RENDER_CID else candidate_patch
        ),
    )
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_end"] == "kept_seed_unproven"
    assert summary["failure_kind"] == "kept_seed_unproven"
    assert summary["failure_phase"] == "kept_suite"
    assert summary["status"] == "setup_failed"
    assert summary["rc"] == 2
    assert fixture.seen["seed_render"] == [run_dir.resolve() / "workspaces" / inst.task_id / "candidate"]
    assert fixture.seen["play"] == []
    assert fixture.seen["play_start"] == []
    assert box.get("called", 0) == 0
    assert fixture.verifier_calls == 0


@pytest.mark.parametrize("checkout", ("candidate", "kept-suite-play"))
def test_kept_suite_apply_refusal_per_checkout(tmp_path: Path, monkeypatch, checkout):
    """A kept candidate that does not apply ends the row by the checkout it was refused on.

    On the graded checkout the seed is unproven and nothing is played; on the
    play checkout the play's verdict is an error, no play container starts,
    and the kept candidate is graded with no further call.
    """

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_no_call(box),
    )
    applying = wf._apply_kept_candidate
    refused: list[Path] = []

    def _apply(workspace, candidate, *, expected_base_commit, max_bytes):
        if Path(workspace).name == checkout:
            refused.append(Path(workspace))
            return wf.CandidateApplyReport(
                status=wf.CandidateApplyStatus.PATCH_APPLY_FAILED,
                base_commit=expected_base_commit,
                candidate_sha256=candidate.sha256,
                error="patch does not apply",
            )
        return applying(
            workspace, candidate,
            expected_base_commit=expected_base_commit, max_bytes=max_bytes,
        )

    monkeypatch.setattr(wf, "_apply_kept_candidate", _apply)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd").resolve()
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert len(refused) == 1
    assert refused[0].resolve() == run_dir / "workspaces" / inst.task_id / checkout
    assert fixture.seen["play_start"] == []
    assert fixture.seen["play"] == []
    if checkout == "candidate":
        assert summary["kept_suite_end"] == "kept_seed_unproven"
        assert summary["failure_kind"] == "kept_seed_unproven"
        assert summary["failure_phase"] == "kept_suite"
        assert summary["status"] == "setup_failed"
        assert summary["rc"] == 2
        assert summary["kept_suite_seed"]["apply_status"] == "patch_apply_failed"
        assert summary["kept_suite_seed"]["render_matched"] is False
        assert "seed_render" not in fixture.seen
        assert box.get("called", 0) == 0
        assert fixture.verifier_calls == 0
    else:
        assert summary["kept_suite_seed"]["apply_status"] == "applied"
        assert summary["kept_suite_verdict"] == "play_error"
        assert summary["kept_suite_end"] == "suite_play_error"
        _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


def test_kept_suite_play_delegates_to_the_dev_verify_gate(tmp_path: Path, monkeypatch):
    """The play seam runs the development gate once, under its own slice id, on the play checkout."""

    from crucible.workflows import _build_verify as build_verify_module

    real_play = wf._run_kept_suite_play
    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )
    monkeypatch.setattr(wf, "_run_kept_suite_play", real_play)
    gate_calls: list[dict] = []

    def _build_and_verify(spec, **kwargs):
        gate_calls.append({"spec": spec, **kwargs})
        return _clean_outcome()

    monkeypatch.setattr(build_verify_module, "build_and_verify", _build_and_verify)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd").resolve()
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    (call,) = gate_calls
    assert call["spec"] is not None
    assert call["slice_id"] == ks.PLAY_SLICE_ID
    assert call["gate"] == "dev_verify"
    assert Path(call["cwd"]).resolve() == (
        run_dir / "workspaces" / inst.task_id / "kept-suite-play"
    )
    assert call["extra_parameters"]["deepswe_metadata"]["container_id"] == _PLAY_CID
    assert summary["kept_suite_verdict"] == "no_regression_match"
    assert summary["kept_suite_end"] == "suite_no_regression"
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


# ---------- the play ----------


def test_kept_suite_play_runs_in_its_own_checkout(tmp_path: Path, monkeypatch):
    """The play runs in its own checkout, container and log folders, never the graded ones."""

    box: dict = {}
    summary, fixture, inst, run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
    )
    task_run_dir = run_dir / "instances" / inst.task_id
    play_root = run_dir / "workspaces" / inst.task_id / "kept-suite-play"
    candidate = run_dir / "workspaces" / inst.task_id / "candidate"
    play_logs = task_run_dir / "logs" / "kept-suite-play"

    ((play,), (start,)) = (fixture.seen["play"], fixture.seen["play_start"])
    assert play["cwd"].resolve() == play_root
    assert start["workspace"].resolve() == play_root
    assert start["logs"].resolve() == play_logs
    assert play["log_dir"].resolve() == task_run_dir / "kept-suite-play"
    metadata = play["parameters"]["deepswe_metadata"]
    assert Path(metadata["logs_dir"]).resolve() == play_logs
    assert metadata["container_id"] == _PLAY_CID
    assert metadata["baseline_container_id"] == "baseline-cid"
    for path in (play["cwd"], start["workspace"], start["logs"], play["log_dir"]):
        assert path.resolve() != candidate
        assert candidate not in path.resolve().parents
        assert path.resolve() != task_run_dir / "logs" / "authoring"
    assert fixture.seen["apply"][0].resolve() == candidate
    assert play_root in [path.resolve() for path in fixture.seen["apply"]]
    assert box["called"] == 1
    assert summary["kept_suite_end"] == "retry_changed"


def test_kept_suite_play_never_touches_the_graded_checkout(tmp_path: Path, monkeypatch):
    """What the play writes stays in its own checkout; the graded one keeps the seed."""

    def _junk_play(*, cwd, log_dir, parameters):
        (cwd / "junk.txt").write_text("junk\n", encoding="utf-8")
        (cwd / "pkg" / "mod.py").write_text("junk\n", encoding="utf-8")
        return _regressed_outcome()

    box: dict = {}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_junk_play,
        fake_run_implement=_kept_editing_run_implement(box),
    )
    attest = fixture.seen["attest"]
    (seed,) = attest[wf._KEPT_SUITE_SEED_TIER_ID]
    (after_play,) = attest[wf._KEPT_SUITE_PLAY_TIER_ID]

    assert ks.workspace_equal(seed, after_play)
    assert box["seen_before"] == "seeded\n"
    assert box["called"] == 1
    assert summary["kept_suite_end"] == "retry_changed"


@pytest.mark.parametrize("play_dir", ("candidate/sub", "verifier"))
def test_kept_suite_play_misplaced_is_a_harness_end(tmp_path: Path, monkeypatch, play_dir):
    """A play checkout inside a protected folder ends the row before any play container."""

    monkeypatch.setattr(wf, "KEPT_SUITE_PLAY_DIR", play_dir)
    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )

    assert summary["kept_suite_end"] == "suite_play_misplaced"
    assert summary["failure_kind"] == "suite_play_misplaced"
    assert summary["failure_phase"] == "kept_suite"
    assert summary["status"] == "setup_failed"
    assert summary["rc"] == 2
    assert _populated(fixture) == ["candidate", "baseline", "verifier", "grading"]
    assert fixture.seen["apply"] == []
    assert fixture.seen["play_start"] == []
    assert fixture.seen["play"] == []
    assert box.get("called", 0) == 0
    assert fixture.verifier_calls == 0


def test_kept_suite_play_population_precedes_the_quota(tmp_path: Path, monkeypatch):
    """The play checkout is populated after the grading checkout and before the quota."""

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
    )
    quota_class = wf.DirectoryGrowthQuota

    class _EventQuota(quota_class):
        def __init__(self, *args, **kwargs):
            fixture.calls["events"].append("quota")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(wf, "DirectoryGrowthQuota", _EventQuota)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)
    events = fixture.calls["events"]

    assert events.index("populate:grading") < events.index("populate:kept-suite-play")
    assert events.index("populate:kept-suite-play") < events.index("quota")
    assert events.count("quota") == 1
    assert summary["kept_suite_end"] == "retry_changed"


def test_kept_suite_storage_trip_during_play_is_a_harness_end(tmp_path: Path, monkeypatch):
    """A storage trip during the play kills the play container and ends the row ungraded."""

    from crucible.common.storage_quota import StorageQuotaExceeded

    quota_box: dict = {}

    class _TripQuota:
        peak_growth_bytes = 7
        exceeded = False
        kernel_lease = None

        def __init__(self, paths, *, limit_bytes, on_exceeded, require_kernel):
            self.on_exceeded = on_exceeded
            quota_box["quota"] = self

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            if self.exceeded:
                raise StorageQuotaExceeded("test quota exceeded")
            return False

    docker_calls: list[list[str]] = []
    real_run = subprocess.run

    def _run(command, *args, **kwargs):
        # Docker is never reached; every other command runs as before.
        if list(command)[:1] == ["docker"]:
            docker_calls.append(list(command))
            return subprocess.CompletedProcess(command, 0, "", "")
        return real_run(command, *args, **kwargs)

    def _tripping_play(*, cwd, log_dir, parameters):
        quota = quota_box["quota"]
        quota.exceeded = True
        quota.on_exceeded()
        return _regressed_outcome()

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_tripping_play,
        fake_run_implement=_no_call(box),
    )
    monkeypatch.setattr(wf, "DirectoryGrowthQuota", _TripQuota)
    monkeypatch.setattr(wf.subprocess, "run", _run)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert ["docker", "kill", _PLAY_CID] in docker_calls
    assert summary["kept_suite_end"] == "suite_storage_exceeded"
    assert summary["status"] == "storage_quota_exceeded"
    assert summary["failure_phase"] == "storage_quota"
    assert summary["kept_suite_calls_new"] == 0
    assert box.get("called", 0) == 0
    assert not _marker(tmp_path, inst.task_id).exists()
    assert fixture.verifier_calls == 0


def test_kept_suite_seed_render_stop_failure_is_torn_down(tmp_path: Path, monkeypatch):
    """A seed render container whose stop fails stays recorded and is torn down at the end."""

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )
    strict_stop = wf.stop_instance_container_strict

    def _stop(container_id):
        if container_id == _SEED_RENDER_CID:
            fixture.calls["events"].append(f"stop_failed_{container_id}")
            raise RuntimeError("stop not proven")
        return strict_stop(container_id)

    monkeypatch.setattr(wf, "stop_instance_container_strict", _stop)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_end"] == "kept_seed_unproven"
    assert summary["kept_suite_seed_render_container_id"] == _SEED_RENDER_CID
    assert (_SEED_RENDER_CID, None) in fixture.calls["teardown"]
    assert fixture.seen["play"] == []
    assert fixture.verifier_calls == 0


def test_kept_suite_play_container_registered_before_readiness(tmp_path: Path, monkeypatch):
    """A play container that fails readiness after registration is still stopped."""

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )
    start = wf.start_authoring_container

    def _start(inst, *, host_workspace, host_logs_dir, container_name=None,
               labels=None, register_container=None):
        if container_name is not None and container_name.endswith("-kept-suite-play"):
            assert register_container is not None
            register_container(_PLAY_CID)
            raise wf.InstanceContainerSetupError("play container not ready")
        return start(
            inst, host_workspace=host_workspace, host_logs_dir=host_logs_dir,
            container_name=container_name, labels=labels,
            register_container=register_container,
        )

    monkeypatch.setattr(wf, "start_authoring_container", _start)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_verdict"] == "play_error"
    assert summary["kept_suite_end"] == "suite_play_error"
    assert _PLAY_CID in fixture.calls["strict_stop"]
    assert summary["kept_suite_play_container_id"] is None
    assert fixture.seen["play"] == []
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


@pytest.mark.parametrize("failure", ("checkout_removal", "container_stop"))
def test_kept_suite_cleanup_failure_ends_without_a_call(tmp_path: Path, monkeypatch, failure):
    """A play checkout or container that cannot be removed ends the row with no call."""

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_no_call(box),
    )
    if failure == "checkout_removal":

        def _remove(_root):
            raise OSError("checkout not removed")

        monkeypatch.setattr(ks, "remove_play_checkout", _remove)
    else:
        strict_stop = wf.stop_instance_container_strict

        def _stop(container_id):
            if container_id == _PLAY_CID:
                raise RuntimeError("play stop not proven")
            return strict_stop(container_id)

        monkeypatch.setattr(wf, "stop_instance_container_strict", _stop)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_end"] == "suite_cleanup_failed"
    assert summary["failure_kind"] == "suite_cleanup_failed"
    assert summary["failure_phase"] == "kept_suite"
    assert summary["status"] == "candidate_failed"
    assert summary["cleanup_errors"]
    assert summary["kept_suite_calls_new"] == 0
    assert box.get("called", 0) == 0
    assert not _marker(tmp_path, inst.task_id).exists()
    assert fixture.verifier_calls == 0


def test_kept_suite_seed_changed_by_play_is_a_harness_end(tmp_path: Path, monkeypatch):
    """A graded checkout changed during the play ends the row with no call and no grade."""

    def _tampering_play(*, cwd, log_dir, parameters):
        graded = cwd.parent / "candidate" / "pkg" / "mod.py"
        graded.write_text("tampered\n", encoding="utf-8")
        return _regressed_outcome()

    box: dict = {}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_tampering_play,
        fake_run_implement=_no_call(box),
    )

    assert summary["kept_suite_end"] == "seed_changed_unexpectedly"
    assert summary["status"] == "candidate_failed"
    assert summary["failure_phase"] == "kept_suite"
    assert box.get("called", 0) == 0
    assert fixture.verifier_calls == 0


# ---------- the one further call ----------


def test_kept_suite_retry_is_the_single_call_with_one_new_intent(tmp_path: Path, monkeypatch):
    """The retry is the single call in every respect but its intent and its budget."""

    box: dict = {"remaining": 11.5}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
    )

    assert box["called"] == 1
    assert box.get("failure") is None
    assert summary["kept_suite_end"] == "retry_changed"
    assert summary["kept_suite_calls_new"] == 1
    assert summary["kept_suite_retry_operation_id"] == ks.retry_operation_id(
        inst.task_id, fixture.seen["record"]["candidate_sha256"],
    )
    assert summary["kept_suite_remaining_budget_usd"] == pytest.approx(11.5)
    assert summary["kept_suite_failing_ids_read"] == 1
    assert summary["kept_suite_failing_ids_admitted"] == 1
    assert summary["kept_suite_failing_ids_dropped"] == 0
    assert summary["kept_suite_write_roots"] == ["README.md", "pkg"]
    assert summary["development_budget"]["roles"]["implementer"]["limits"]["calls"] == 1
    # Counts only: the failing ids are written nowhere in the row.
    assert "pkg/mod.py::test_x" not in json.dumps(summary, default=str)


def test_kept_suite_retry_intent_has_no_output_tail_or_record_field(tmp_path: Path, monkeypatch):
    """The retry's intent carries no play output beyond the ids and no record field."""

    tail = "TAIL-TEXT-THAT-MUST-NOT-REACH-THE-MODEL"
    outcome = _regressed_outcome(
        extra={"stdout_tail": tail, "summary": f"{tail} 3 failed"},
    )
    box: dict = {"remaining": 12.0 - 0.4375}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=outcome,
        fake_run_implement=_kept_editing_run_implement(box),
        record_overrides={
            "cost_usd": 0.4375,
            "cost_upper_bound_usd": 0.4375,
            "source_summary_sha256": "6" * 64,
            "sweep_summary_sha256": "5" * 64,
        },
    )
    intent = box["intent"]
    record = fixture.seen["record"]

    assert box["called"] == 1
    for value in (
        tail,
        "6" * 64,
        "5" * 64,
        "0.4375",
        record["candidate_sha256"],
        summary["kept_suite_record_sha256"],
        record["tests_source_identity"]["sha256"],
        "kept_record",
        "candidate.patch",
        "reward",
    ):
        assert value not in intent


def test_kept_suite_absent_ids_are_dropped_and_refuse(tmp_path: Path, monkeypatch):
    """Ids naming only absent paths admit no retry; the kept candidate is graded."""

    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(
            ids=("tests/test_gone.py::t1", "example.org/x/y::TestZ"),
        ),
        fake_run_implement=_no_call(box),
    )

    assert summary["kept_suite_verdict"] == "regressed"
    assert summary["kept_suite_end"] == "retry_refused_no_admissible_ids"
    assert summary["kept_suite_failing_ids_read"] == 2
    assert summary["kept_suite_failing_ids_admitted"] == 0
    assert summary["kept_suite_failing_ids_dropped"] == 2
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


_UNDECIDED_GUARD = {
    "schema_version": "crucible.deepswe-gate-setting-paths.v1",
    "state": "undecided",
    "reason": "unjudged",
    "source": ["language_default"],
    "paths_read": 1,
    "paths_absent": 0,
    "paths_unjudged": 1,
    "settings_module_sha256": None,
}


@pytest.mark.parametrize(
    ("case", "kwargs", "end"),
    (
        ("guard_undecided", {"gate_paths": _UNDECIDED_GUARD}, "retry_refused_guard_undecided"),
        (
            "kept_cost_incomplete",
            {"record_overrides": {"cost_incomplete": True}},
            "retry_refused_cost_unknown",
        ),
        (
            "upper_bound_equals_budget",
            {"record_overrides": {"cost_upper_bound_usd": 12.0}},
            "retry_refused_budget",
        ),
    ),
)
def test_kept_suite_admission_refusals_are_graded_kept(
    tmp_path: Path, monkeypatch, case, kwargs, end,
):
    """A refused retry grades the kept candidate once, with no call and no marker."""

    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_no_call(box),
        **kwargs,
    )

    assert summary["kept_suite_verdict"] == "regressed"
    assert summary["kept_suite_end"] == end
    assert summary["authoring_status"] == "kept_candidate"
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


def _timeout_outcome():
    return BuildVerifyOutcome(
        "dev_verify_failed", build=None, verify=None,
        dev_verify=_dev(124, {"returncode": 124.0}),
    )


def _unavailable_outcome():
    return BuildVerifyOutcome(
        "dev_verify_unavailable", build=None, verify=None,
        dev_verify=_dev(2, {
            "dev_verify_baseline_attempted": 1.0,
            "dev_verify_baseline_unavailable": 1.0,
        }),
    )


def _incomparable_outcome():
    return BuildVerifyOutcome(
        "dev_verify_failed", build=None, verify=None,
        dev_verify=_dev(1, {
            "dev_verify_baseline_attempted": 1.0,
            "dev_verify_baseline_passed": 0.0,
            "dev_verify_candidate_incomparable": 1.0,
            "dev_verify_new_failures": 1.0,
        }, json.dumps({"failing_test_ids": ["pkg/mod.py::test_x"]}).encode("utf-8")),
    )


def _unreadable_outcome():
    return BuildVerifyOutcome("success", build=None, verify=None, dev_verify=None)


@pytest.mark.parametrize(
    ("make_outcome", "verdict", "end"),
    (
        pytest.param(_timeout_outcome, "timeout", "suite_timeout", id="timeout"),
        pytest.param(_unavailable_outcome, "unavailable", "suite_unavailable", id="unavailable"),
        pytest.param(_incomparable_outcome, "incomparable", "suite_incomparable", id="incomparable"),
        pytest.param(_unreadable_outcome, "unreadable", "suite_unreadable", id="unreadable"),
        pytest.param(
            lambda: RuntimeError("play exploded"), "play_error", "suite_play_error", id="raise",
        ),
    ),
)
def test_kept_suite_non_regressed_verdicts_never_retry(
    tmp_path: Path, monkeypatch, make_outcome, verdict, end,
):
    """Every verdict other than a regression grades the kept candidate with no call."""

    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch,
        play_outcome=make_outcome(),
        fake_run_implement=_no_call(box),
    )

    assert summary["kept_suite_verdict"] == verdict
    assert summary["kept_suite_end"] == end
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


@pytest.mark.parametrize("case", ("call", "refusal"))
def test_kept_suite_marker_written_just_before_the_call(tmp_path: Path, monkeypatch, case):
    """The durable marker exists at the call and is never written by a refused row."""

    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome() if case == "call" else _clean_outcome(),
        fake_run_implement=(
            _kept_editing_run_implement(box) if case == "call" else _no_call(box)
        ),
    )

    if case == "call":
        assert box["called"] == 1
        assert box["marker"] == ks.retry_started_payload(
            task_id=inst.task_id,
            ext_id=inst.ext_id,
            operation_id=summary["kept_suite_retry_operation_id"],
            kept_candidate_sha256=fixture.seen["record"]["candidate_sha256"],
        )
    else:
        assert box.get("called", 0) == 0
        assert not _marker(tmp_path, inst.task_id).exists()
        assert summary["kept_suite_end"] == "suite_no_regression"


@pytest.mark.parametrize("placed", (False, True), ids=("not_placed", "placed"))
def test_kept_suite_marker_unwritable_refuses_the_call(
    tmp_path: Path, monkeypatch, placed,
):
    """A marker that cannot be written refuses the call; the kept candidate is graded.

    A write that fails after the file was placed leaves no marker behind.
    """

    real_persist = wf._persist_kept_suite_retry_marker

    def _unwritable(*args, **kwargs):
        if placed:
            real_persist(*args, **kwargs)
        raise OSError("read-only folder")

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_no_call(box),
    )
    monkeypatch.setattr(wf, "_persist_kept_suite_retry_marker", _unwritable)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_end"] == "retry_refused_marker_unwritable"
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


def test_kept_suite_unreadable_write_scope_refuses_the_call(tmp_path: Path, monkeypatch):
    """A write scope that cannot be read admits no call; the kept candidate is graded."""

    def _unreadable(*_args, **_kwargs):
        raise wf.InstanceContainerSetupError("cannot list tracked entries")

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_no_call(box),
    )
    monkeypatch.setattr(wf, "_single_call_write_roots", _unreadable)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_verdict"] == "regressed"
    assert summary["kept_suite_end"] == "retry_refused_write_scope_empty"
    assert summary["kept_suite_write_roots"] == []
    assert summary["kept_suite_write_roots_dropped"] == []
    assert any(
        item["phase"] == "kept_suite" and item["kind"] == "write_scope_unreadable"
        for item in summary["secondary_failures"]
    )
    _assert_graded_kept_without_call(summary, fixture, box, tmp_path, inst)


def test_kept_suite_retry_changed_is_graded_with_its_cost(tmp_path: Path, monkeypatch):
    """A changed retry is graded once; its cost is the retry's alone, kept figures apart."""

    box: dict = {"cost_usd": 0.25}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
    )

    assert box["called"] == 1
    assert summary["kept_suite_end"] == "retry_changed"
    assert summary["kept_suite_calls_new"] == 1
    assert summary["cost_usd"] == pytest.approx(0.25)
    assert summary["cost_incomplete"] is False
    assert summary["kept_suite_kept_cost_usd"] == 0.5
    assert summary["kept_suite_kept_cost_upper_bound_usd"] == 0.5
    assert summary["kept_suite_retry_classification"] == "success"
    assert summary["kept_suite_retry_run_id"]
    assert summary["kept_suite_retry_run_dir"]
    assert "single_call_run_id" not in summary
    assert "single_call_classification" not in summary
    assert summary["status"] == "resolved"
    assert fixture.verifier_calls == 1
    record = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)
    assert record["kept_suite_calls_new"] == 1
    assert record["status_policy"] == "reusable"


@pytest.mark.parametrize(
    "case",
    ("failed_changed", "unchanged", "raised"),
)
def test_kept_suite_further_call_ends(tmp_path: Path, monkeypatch, case):
    """Each way the further call can end decides the row's end and whether it is graded.

    A call that returns non-zero and leaves the checkout changed is never
    graded; a call that returns zero and changes nothing is graded once at
    the kept candidate; a call that raises before any write is graded at the
    kept candidate under the end of a raised call.
    """

    box: dict = {}
    fake = {
        "failed_changed": lambda: _kept_editing_run_implement(
            box, classification="hard_fail_max_turns", rc=1, edit=True,
        ),
        "unchanged": lambda: _kept_editing_run_implement(box, rc=0, edit=False),
        "raised": lambda: _kept_editing_run_implement(
            box, raise_on_entry=RuntimeError("provider unreachable"),
        ),
    }[case]()
    summary, fixture, inst, run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=fake,
    )
    graded = run_dir / "workspaces" / inst.task_id / "candidate"

    assert box["called"] == 1
    assert summary["kept_suite_calls_new"] == 1
    assert summary["kept_suite_retry_operation_id"] == ks.retry_operation_id(
        inst.task_id, fixture.seen["record"]["candidate_sha256"],
    )
    assert _marker(tmp_path, inst.task_id).exists()
    if case == "failed_changed":
        assert summary["kept_suite_end"] == "retry_failed_changed"
        assert summary["status"] == "candidate_failed"
        assert summary["rc"] == 1
        assert summary["authoring_status"] == "failed"
        assert summary["failure_phase"] == "kept_suite"
        assert summary["failure_kind"] == "hard_fail_max_turns"
        assert summary["kept_suite_retry_classification"] == "hard_fail_max_turns"
        assert summary["hidden_invocation_measurement_ref"] is None
        assert fixture.verifier_calls == 0
        assert "verifier" not in fixture.calls
        assert (graded / "pkg" / "mod.py").read_text(encoding="utf-8") == "after\n"
    elif case == "unchanged":
        assert summary["kept_suite_end"] == "retry_unchanged"
        assert summary["rc"] == 0
        assert summary["authoring_status"] == "passed"
        assert summary["status"] == "resolved"
        assert fixture.verifier_calls == 1
        assert (graded / "pkg" / "mod.py").read_text(encoding="utf-8") == "seeded\n"
    else:
        assert summary["kept_suite_end"] == "retry_error"
        assert summary["rc"] == 3
        assert summary["authoring_status"] == "error"
        assert summary["failure_phase"] == "authoring"
        assert summary["failure_kind"] == "RuntimeError"
        assert summary["status"] == "resolved"
        assert fixture.verifier_calls == 1
        assert (graded / "pkg" / "mod.py").read_text(encoding="utf-8") == "seeded\n"


def test_kept_suite_call_raising_on_entry_is_counted(tmp_path: Path, monkeypatch):
    """A further call that raises before any provider request still counts as made.

    The marker is on disk when the call is entered, the call is counted, and
    the end is the one of a raised call.
    """

    box: dict = {}
    summary, fixture, inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(
            box, raise_on_entry=RuntimeError("stopped before any request"),
        ),
    )

    assert box["called"] == 1
    assert box["marker"] == ks.retry_started_payload(
        task_id=inst.task_id,
        ext_id=inst.ext_id,
        operation_id=summary["kept_suite_retry_operation_id"],
        kept_candidate_sha256=fixture.seen["record"]["candidate_sha256"],
    )
    assert _marker(tmp_path, inst.task_id).exists()
    assert summary["kept_suite_calls_new"] == 1
    assert summary["kept_suite_end"] == "retry_error"


def test_kept_suite_storage_exceeded_before_the_call(tmp_path: Path, monkeypatch):
    """A storage limit reached after the play's clean-up and before the call ends the row.

    No marker is written, no call is made and nothing is graded.
    """

    from crucible.common.storage_quota import StorageQuotaExceeded

    quota_box: dict = {}

    class _LateQuota:
        peak_growth_bytes = 7
        exceeded = False
        kernel_lease = None

        def __init__(self, paths, *, limit_bytes, on_exceeded, require_kernel):
            self.on_exceeded = on_exceeded
            quota_box["quota"] = self

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            if self.exceeded:
                raise StorageQuotaExceeded("test quota exceeded")
            return False

    docker_calls: list[list[str]] = []
    real_run = subprocess.run

    def _run(command, *args, **kwargs):
        # Docker is never reached; every other command runs as before.
        if list(command)[:1] == ["docker"]:
            docker_calls.append(list(command))
            return subprocess.CompletedProcess(command, 0, "", "")
        return real_run(command, *args, **kwargs)

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_no_call(box),
    )
    write_roots = wf._single_call_write_roots

    def _roots_then_trip(*args, **kwargs):
        # The write scope is read after the play's clean-up and its storage
        # check; the limit is reached here, before the further call.
        quota_box["quota"].exceeded = True
        return write_roots(*args, **kwargs)

    monkeypatch.setattr(wf, "DirectoryGrowthQuota", _LateQuota)
    monkeypatch.setattr(wf.subprocess, "run", _run)
    monkeypatch.setattr(wf, "_single_call_write_roots", _roots_then_trip)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_verdict"] == "regressed"
    assert summary["kept_suite_failing_ids_admitted"] == 1
    assert summary["kept_suite_write_roots"] == ["README.md", "pkg"]
    assert summary["kept_suite_end"] == "suite_storage_exceeded"
    assert summary["status"] == "storage_quota_exceeded"
    assert summary["failure_phase"] == "storage_quota"
    assert summary["kept_suite_calls_new"] == 0
    assert summary["kept_suite_retry_operation_id"] is None
    assert box.get("called", 0) == 0
    assert not _marker(tmp_path, inst.task_id).exists()
    assert fixture.verifier_calls == 0


class _TurnLimitedKeptBackend(_PricedSingleCallBackend):
    """Provider-free retry that writes over the seed, then stops at its turn limit."""

    def __init__(self, *, new_file: bool = False, raise_after_write: bool = False) -> None:
        super().__init__()
        self.new_file = new_file
        self.raise_after_write = raise_after_write

    def invoke(self, invocation):
        from assay import (
            BackendExecutionEvent,
            BackendExecutionTrace,
            ExecutionCompleteness,
            InvocationResult,
            Usage,
            UsagePricingEvidence,
            UsagePricingSegment,
        )

        assert self.toolset is not None
        self.calls += 1
        writes = [("pkg/mod.py", b"seeded\n")]
        if self.new_file:
            writes.append(("pkg/new_mod.py", b"new seeded\n"))
        for path, seeded in writes:
            written = self.toolset.dispatch("write_source", {
                "file_path": path,
                "content": "retry\n",
                "expected_sha256": hashlib.sha256(seeded).hexdigest(),
            })
            assert written.startswith("OK:"), written
        if self.raise_after_write:
            raise RuntimeError("provider failed after a write")
        segments = (
            UsagePricingSegment(
                input_tokens=80, output_tokens=20,
                cache_creation_tokens=10, cache_read_tokens=30,
                cost_usd=0.25,
            ),
            UsagePricingSegment(
                input_tokens=40, output_tokens=10,
                cache_creation_tokens=0, cache_read_tokens=20,
                cost_usd=0.125,
            ),
        )
        return InvocationResult(
            final_message="DONE",
            transcript=(),
            usage=Usage(
                input_tokens=120,
                output_tokens=30,
                cost_usd=0.375,
                cache_creation_tokens=10,
                cache_read_tokens=50,
            ),
            stop_reason="max_turns",
            error=None,
            completeness=ExecutionCompleteness(
                token_usage_complete=True,
                cost_complete=True,
                terminal_complete=True,
                trace_complete=True,
            ),
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=self.model,
                events=(BackendExecutionEvent(
                    sequence=0, kind="terminal", name="max_turns",
                ),),
            ),
            pricing_evidence=UsagePricingEvidence(segments=segments, complete=True),
        )


def _real_writer_kept(tmp_path: Path, monkeypatch, backend, **kwargs):
    """Patch a kept task so the REAL implement workflow makes the retry."""

    from crucible.workflows import implement as implement_workflow

    real_run_implement = implement_workflow.run_implement
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kw: backend,
    )
    return _patch_kept_task(
        tmp_path, monkeypatch,
        fake_run_implement=real_run_implement,
        **kwargs,
    )


@pytest.mark.parametrize("case", ("edit_only", "edit_and_new_file"))
def test_failed_retry_restores_to_seed(tmp_path: Path, monkeypatch, case):
    """BUILD BLOCKER: a retry that does not succeed leaves the graded checkout at the seed."""

    from crucible.common.cost import CostAccumulator

    new_file = case == "edit_and_new_file"
    seed_files = {"pkg/mod.py": "seeded\n"}
    if new_file:
        seed_files["pkg/new_mod.py"] = "new seeded\n"
    backend = _TurnLimitedKeptBackend(new_file=new_file)
    ns, inst, fixture = _real_writer_kept(
        tmp_path, monkeypatch, backend,
        play_outcome=_regressed_outcome(),
        seed_files=seed_files,
    )
    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd").resolve()

    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)
    graded = run_dir / "workspaces" / inst.task_id / "candidate"

    assert backend.calls == 1
    assert (graded / "pkg" / "mod.py").read_text(encoding="utf-8") == "seeded\n"
    if new_file:
        assert (graded / "pkg" / "new_mod.py").read_text(encoding="utf-8") == "new seeded\n"
    assert summary["kept_suite_retry_classification"] == "hard_fail_max_turns"
    assert summary["kept_suite_end"] == "retry_failed_restored"
    assert summary["kept_suite_calls_new"] == 1
    assert summary["mutation_journal_settlement"] is not None
    attest = fixture.seen["attest"]
    (seed,) = attest[wf._KEPT_SUITE_SEED_TIER_ID]
    (retry,) = attest[wf._KEPT_SUITE_RETRY_TIER_ID]
    assert ks.workspace_equal(seed, retry)
    assert retry["spec_version"] > seed["spec_version"]
    assert fixture.verifier_calls == 1


def test_raising_retry_never_grades_another_checkout(tmp_path: Path, monkeypatch):
    """A retry whose call raises after a write is rolled back and graded at the seed.

    The implement workflow restores the checkout when its call raises, so the
    raised call leaves the seed: the end is the raised call's, the call is
    counted, and the seed is graded once.
    """

    from crucible.common.cost import CostAccumulator

    backend = _TurnLimitedKeptBackend(raise_after_write=True)
    ns, inst, fixture = _real_writer_kept(
        tmp_path, monkeypatch, backend,
        play_outcome=_regressed_outcome(),
    )
    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd").resolve()

    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)
    graded = run_dir / "workspaces" / inst.task_id / "candidate"

    assert backend.calls == 1
    assert summary["kept_suite_end"] == "retry_error"
    assert summary["kept_suite_calls_new"] == 1
    assert summary["status"] == "resolved"
    assert fixture.verifier_calls == 1
    assert (graded / "pkg" / "mod.py").read_text(encoding="utf-8") == "seeded\n"


def test_kept_suite_unproven_retry_attestation_is_not_graded(tmp_path: Path, monkeypatch):
    """A retry whose attestation cannot be taken ends the row ungraded."""

    from crucible.workflows import tier

    real_attest = tier.attest_mutation_journal_settlement

    def _attest(**kwargs):
        if kwargs["tier_id"] == wf._KEPT_SUITE_RETRY_TIER_ID:
            raise RuntimeError("journal still active")
        return real_attest(**kwargs)

    box: dict = {}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
        attest=_attest,
    )

    assert box["called"] == 1
    assert summary["kept_suite_end"] == "retry_attestation_unproven"
    assert summary["status"] == "candidate_failed"
    assert fixture.verifier_calls == 0
    assert summary["hidden_invocation_measurement_ref"] is None


def test_kept_suite_capture_binds_final_attestation(tmp_path: Path, monkeypatch):
    """The capture gate refuses a checkout that differs from the retry's attestation."""

    from crucible.common.benchmark_runtime import canonical_fingerprint
    from crucible.workflows import tier

    real_attest = tier.attest_mutation_journal_settlement

    def _attest(**kwargs):
        attestation = real_attest(**kwargs)
        if kwargs["tier_id"] != wf._KEPT_SUITE_RETRY_TIER_ID:
            return attestation
        forged = dict(attestation)
        forged.pop("attestation_sha256")
        forged["workspace_patch_sha256"] = "0" * 64
        forged["attestation_sha256"] = canonical_fingerprint(forged)
        return forged

    box: dict = {}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
        attest=_attest,
    )

    assert box["called"] == 1
    assert summary["kept_suite_end"] == "retry_changed"
    assert summary["status"] == "candidate_failed"
    assert summary["failure_phase"] == "mutation_journal_settlement"
    assert summary["failure_kind"] == "mutation_journal_unsettled"
    assert "workspace changed after" in summary["error"]
    assert fixture.verifier_calls == 0


def test_kept_suite_play_container_stopped_before_capture(tmp_path: Path, monkeypatch):
    """The play container is stopped before the call and before the authoring container."""

    box: dict = {}
    summary, fixture, _inst, _run_dir = _run_kept_task(
        tmp_path, monkeypatch, box=box,
        play_outcome=_regressed_outcome(),
        fake_run_implement=_kept_editing_run_implement(box),
    )
    events = fixture.calls["events"]

    assert summary["kept_suite_end"] == "retry_changed"
    assert events.index(f"start_{_PLAY_CID}") < events.index("play")
    assert events.index("play") < events.index(f"stop_{_PLAY_CID}")
    assert events.index(f"stop_{_PLAY_CID}") < events.index("implement_call")
    assert events.index(f"stop_{_PLAY_CID}") < events.index("stop_authoring-cid")
    assert events.count(f"stop_{_PLAY_CID}") == 1


def test_kept_suite_finally_tears_down_play_container(tmp_path: Path, monkeypatch):
    """A play container whose stop fails after a raising play is torn down at the end."""

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=RuntimeError("play exploded"),
        fake_run_implement=_no_call(box),
    )
    strict_stop = wf.stop_instance_container_strict

    def _stop(container_id):
        if container_id == _PLAY_CID:
            raise RuntimeError("play stop not proven")
        return strict_stop(container_id)

    monkeypatch.setattr(wf, "stop_instance_container_strict", _stop)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert (_PLAY_CID, None) in fixture.calls["teardown"]
    assert summary["kept_suite_end"] == "suite_cleanup_failed"
    assert box.get("called", 0) == 0
    assert fixture.verifier_calls == 0


# ---------- identity: fingerprint and operation id ----------


def test_kept_suite_fingerprint_adds_only_conditional_keys(tmp_path: Path, monkeypatch):
    """The mode adds its own fingerprint keys; cascade and single-call payloads keep theirs."""

    manifest = _build_corpus(tmp_path)
    kept_dir = tmp_path / "kept"
    kept_dir.mkdir()
    cascade_args = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
    ])
    single_args = wf._parse_args(_single_call_argv(tmp_path, manifest))
    kept_args = wf._parse_args(_kept_argv(tmp_path, manifest, kept_dir))
    inst = wf._load_and_filter(cascade_args)[0]
    folder = kept_dir / inst.task_id
    _write_kept_record(folder, {"task_id": inst.task_id}, b"kept patch\n")

    cascade_fp, cascade = _checkpoint_payload(monkeypatch, inst, cascade_args, 12.0)
    single_fp, single = _checkpoint_payload(monkeypatch, inst, single_args, 12.0)
    kept_fp, kept = _checkpoint_payload(monkeypatch, inst, kept_args, 12.0)
    one_call_keys = {
        "execution_mode",
        "implementer_read_call_limit",
        "single_call_write_scope_rule",
        "single_call_read_limit_write_turn",
        "budget_usd_per_instance",
    }
    new_recipe_keys = {"single_call_workflow", "kept_suite_workflow", "kept_suite_failing_ids"}

    assert set(cascade["execution"]) == _CASCADE_EXECUTION_KEYS
    assert not new_recipe_keys.intersection(cascade["recipe"])
    assert "kept_suite" not in cascade["execution"]
    assert set(single["execution"]) - set(cascade["execution"]) == one_call_keys
    assert set(single["recipe"]) - set(cascade["recipe"]) == {"single_call_workflow"}
    assert single["execution"]["execution_mode"] == "single_call"
    assert set(kept["execution"]) - set(cascade["execution"]) == one_call_keys | {"kept_suite"}
    assert kept["execution"]["execution_mode"] == "kept_suite"
    assert set(kept["recipe"]) - set(cascade["recipe"]) == new_recipe_keys
    assert set(cascade["recipe"]) <= set(kept["recipe"])
    assert kept["execution"]["development_budget_policy"]["digest"] == (
        wf._single_call_development_budget_policy(12.0).digest
    )
    assert kept["execution"]["kept_suite"] == {
        "record": ks.record_digests(kept_args.kept_suite_retry, inst.task_id),
        "retry_block": ks.retry_block_digest(),
        "failing_ids_schema": ks.FAILING_IDS_SCHEMA,
        "max_retry_calls": ks.MAX_RETRY_CALLS,
        "play_slice_id": ks.PLAY_SLICE_ID,
    }
    assert kept["execution"]["kept_suite"]["record"]["patch_sha256"] == (
        "sha256:" + hashlib.sha256(b"kept patch\n").hexdigest()
    )
    assert len({cascade_fp, single_fp, kept_fp}) == 3

    (folder / "candidate.patch").write_bytes(b"kept patch!\n")
    changed_fp, _ = _checkpoint_payload(monkeypatch, inst, kept_args, 12.0)
    assert changed_fp != kept_fp


def test_kept_suite_row_fingerprint_binds_the_loaded_bytes(tmp_path: Path, monkeypatch):
    """The row binds the digests of the bytes it loaded and never reads the files again."""

    def _no_second_read(*_args, **_kwargs):
        raise AssertionError("the row must not read the kept files a second time")

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )
    folder = fixture.seen["kept_dir"] / inst.task_id
    loaded = {
        "record_sha256": "sha256:" + hashlib.sha256(
            (folder / ks.KEPT_RECORD_FILE).read_bytes()
        ).hexdigest(),
        "patch_sha256": "sha256:" + hashlib.sha256(
            (folder / ks.KEPT_PATCH_FILE).read_bytes()
        ).hexdigest(),
    }
    assert ks.record_digests(fixture.seen["kept_dir"], inst.task_id) == loaded
    real_record_digests = ks.record_digests
    monkeypatch.setattr(ks, "record_digests", _no_second_read)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)

    assert summary["kept_suite_end"] == "suite_no_regression"
    assert isinstance(summary["checkpoint_fingerprint"], str)
    assert summary["checkpoint_fingerprint"]
    # The bound digests equal what a resume computes by reading the files.
    monkeypatch.setattr(ks, "record_digests", real_record_digests)
    assert summary["checkpoint_fingerprint"] == wf._deepswe_checkpoint_fingerprint(
        dataclasses.replace(inst, docker_image=summary["image_digest"]),
        args=ns, child_budget_usd=summary["budget_usd"],
    )


def test_kept_suite_operation_id_is_distinct():
    """The retry's operation id is neither the single call's nor Architect's."""

    task_id = "task-py-1"
    operation_id = ks.retry_operation_id(task_id, "a" * 64)
    assert operation_id != wf._single_call_operation_id(task_id)
    assert operation_id != wf._architect_operation_id(task_id)
    assert operation_id.startswith("kept-suite-retry-")


# ---------- lifecycle rows ----------


def _kept_lifecycle_summary(task_id: str, ext_id: str, *, retry: bool = False, **extra) -> dict:
    summary = _lifecycle_summary(task_id, ext_id)
    summary.update({
        "execution_mode": "kept_suite",
        "kept_suite_retry_operation_id": (
            ks.retry_operation_id(task_id, "c" * 64) if retry else None
        ),
        "kept_suite_verdict": "regressed" if retry else "no_regression_match",
        "kept_suite_end": "retry_changed" if retry else "suite_no_regression",
        "kept_suite_calls_new": 1 if retry else 0,
        "kept_suite_kept_candidate_sha256": "c" * 64,
        "kept_suite_kept_cost_usd": 0.5,
        "kept_suite_kept_cost_upper_bound_usd": 0.5,
        "kept_suite_source_summary_sha256": "3" * 64,
        "kept_suite_retry_classification": "success" if retry else None,
        "kept_suite_retry_terminal_class": "success" if retry else None,
        "kept_suite_kept_cost_incomplete": False,
        "kept_suite_implementer_route_sha256": "sha256:" + "7" * 64,
        "kept_suite_read_limit_write_turn_differs": False,
    })
    summary.update(extra)
    return summary


def _kept_failed_summary(task_id: str, ext_id: str, **extra) -> dict:
    """A settled kept-suite stop after its one further call."""

    summary = _kept_lifecycle_summary(task_id, ext_id, retry=True, status="candidate_failed")
    summary.update({
        "rc": 1,
        "reward": None,
        "resolved": None,
        "authoring_status": "failed",
        "candidate_capture_status": "failed",
        "candidate": None,
        "verifier_status": "not_run",
        "kept_suite_end": "retry_failed_changed",
        "kept_suite_retry_classification": "hard_fail_max_turns",
        "kept_suite_retry_terminal_class": "permanent_failure",
        "failure_phase": "kept_suite",
        "failure_kind": "hard_fail_max_turns",
        "cost_usd": 0.25,
    })
    summary.update(extra)
    return summary


def test_kept_suite_lifecycle_record_round_trips():
    """A kept row's lifecycle record carries the mode's keys and validates."""

    summary = _kept_lifecycle_summary("task", "ext", retry=True)
    record = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)

    assert set(ks.LIFECYCLE_KEYS) <= set(record)
    for key in ks.LIFECYCLE_KEYS:
        assert record[key] == summary[key]
    for key in (
        "single_call_operation_id", "single_call_classification",
        "single_call_terminal_class",
    ):
        assert key not in record
    assert record["execution_mode"] == "kept_suite"
    assert ks.LIFECYCLE_KEYS[0] == "execution_mode"
    assert ks.LIFECYCLE_KEYS[-3:] == (
        "kept_suite_kept_cost_incomplete",
        "kept_suite_implementer_route_sha256",
        "kept_suite_read_limit_write_turn_differs",
    )
    # A row written before these keys existed still validates.
    older = wf._lifecycle_record(summary)
    for key in ks.LIFECYCLE_KEYS[-3:]:
        older.pop(key)
    wf._validate_lifecycle_record(older, line_number=1)


def _mixed_identity_rows() -> dict[str, dict]:
    kept = wf._lifecycle_record(_kept_lifecycle_summary("task", "ext", retry=True))
    kept_no_retry = wf._lifecycle_record(_kept_lifecycle_summary("task", "ext"))
    single = wf._lifecycle_record(_single_call_lifecycle_summary("task", "ext"))
    cascade = wf._lifecycle_record(_lifecycle_summary("task", "ext"))
    return {
        "single_call_key_on_kept_row": {**kept, "single_call_classification": "success"},
        "kept_key_on_single_call_row": {**single, "kept_suite_end": "suite_no_regression"},
        "kept_key_on_cascade_row": {**cascade, "kept_suite_verdict": "regressed"},
        "unknown_end": {**kept, "kept_suite_end": "anything"},
        "unknown_verdict": {**kept, "kept_suite_verdict": "anything"},
        "calls_without_id": {**kept, "kept_suite_retry_operation_id": None},
        "id_with_no_calls": {**kept, "kept_suite_calls_new": 0},
        "id_with_wrong_prefix": {
            **kept, "kept_suite_retry_operation_id": "single-call-" + "a" * 64,
        },
        "calls_none_with_settled_cost": {
            **kept_no_retry, "kept_suite_calls_new": None, "cost_incomplete": False,
        },
        "architect_id_on_kept_row": {**kept, "architect_operation_id": "architect-1"},
        # An end that names a made call without its operation id, and a
        # refusal end that carries one.
        "made_call_end_without_id": {
            **kept,
            "kept_suite_end": "retry_failed_changed",
            "kept_suite_retry_operation_id": None,
            "kept_suite_calls_new": 0,
        },
        "refusal_end_with_id": {
            **kept,
            "kept_suite_end": "retry_refused_budget",
            "kept_suite_calls_new": 1,
        },
        "kept_cost_incomplete_not_bool": {**kept, "kept_suite_kept_cost_incomplete": "no"},
        "route_digest_not_str": {**kept, "kept_suite_implementer_route_sha256": 7},
        "write_turn_differs_not_bool": {**kept, "kept_suite_read_limit_write_turn_differs": 0},
    }


@pytest.mark.parametrize(
    "case",
    (
        "single_call_key_on_kept_row",
        "kept_key_on_single_call_row",
        "kept_key_on_cascade_row",
        "unknown_end",
        "unknown_verdict",
        "calls_without_id",
        "id_with_no_calls",
        "id_with_wrong_prefix",
        "calls_none_with_settled_cost",
        "architect_id_on_kept_row",
        "made_call_end_without_id",
        "refusal_end_with_id",
        "kept_cost_incomplete_not_bool",
        "route_digest_not_str",
        "write_turn_differs_not_bool",
    ),
)
def test_kept_suite_lifecycle_validator_refuses_mixed_identity(case: str):
    """A row mixing the mode's identity with another's, or with itself, is refused."""

    for valid in (
        _kept_lifecycle_summary("task", "ext"),
        _kept_lifecycle_summary("task", "ext", retry=True),
    ):
        wf._validate_lifecycle_record(wf._lifecycle_record(valid), line_number=1)
    with pytest.raises(ValueError, match="contradictory"):
        wf._validate_lifecycle_record(_mixed_identity_rows()[case], line_number=1)


def test_kept_suite_setup_stop_row_round_trips(tmp_path: Path, monkeypatch):
    """A row stopped by the shared set-up has no end and still writes a valid record."""

    box: dict = {}
    ns, inst, fixture = _patch_kept_task(
        tmp_path, monkeypatch,
        play_outcome=_clean_outcome(),
        fake_run_implement=_no_call(box),
    )
    populate = wf.populate_workspace_from_image

    def _populate(image, ws, **kwargs):
        if Path(ws).name == "baseline":
            raise wf.InstanceContainerSetupError("baseline population failed")
        return populate(image, ws, **kwargs)

    monkeypatch.setattr(wf, "populate_workspace_from_image", _populate)
    from crucible.common.cost import CostAccumulator

    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=CostAccumulator())
    _known_end(summary)
    # As the sweep does for a row stopped before its fingerprint was bound.
    if not isinstance(summary.get("checkpoint_fingerprint"), str):
        summary["checkpoint_fingerprint"] = wf._deepswe_checkpoint_fingerprint(
            dataclasses.replace(inst, docker_image=summary["image_digest"]),
            args=ns, child_budget_usd=12.0,
        )

    assert summary["status"] == "setup_failed"
    assert summary["execution_mode"] == "kept_suite"
    assert summary["kept_suite_end"] is None
    assert summary["kept_suite_verdict"] is None
    assert summary["kept_suite_calls_new"] == 0
    assert summary["kept_suite_retry_operation_id"] is None
    wf._append_lifecycle_record(out_path=tmp_path / "rows.jsonl", summary=summary)
    assert wf._task_status_policy(summary) != "permanent"
    assert not _marker(tmp_path, inst.task_id).exists()
    assert box.get("called", 0) == 0


def _kept_resume_case(
    tmp_path: Path, prior: dict | None, *extra: str, kept_patch: bytes | None = None,
):
    """A one-task kept resume; ``kept_patch`` writes the task's kept files first."""

    manifest = _build_corpus(tmp_path)
    kept_dir = tmp_path / "kept"
    kept_dir.mkdir(exist_ok=True)
    lifecycle = tmp_path / "lifecycle.jsonl"
    argv = [
        *_kept_argv(tmp_path, manifest, kept_dir, "--limit", "1"),
        "--lifecycle-out", str(lifecycle),
    ]
    ns = wf._parse_args([*argv, *extra])
    inst = wf._load_and_filter(ns)[0]
    if kept_patch is not None:
        _write_kept_record(kept_dir / inst.task_id, {"task_id": inst.task_id}, kept_patch)
    if prior is not None:
        prior = {**prior, "task_id": inst.task_id, "ext_id": inst.ext_id, "budget_usd": 12.0}
        if prior.get("kept_suite_retry_operation_id") is not None:
            prior["kept_suite_retry_operation_id"] = ks.retry_operation_id(
                inst.task_id, "c" * 64,
            )
        prior["checkpoint_fingerprint"] = wf._deepswe_checkpoint_fingerprint(
            dataclasses.replace(inst, docker_image=prior["image_digest"]),
            args=ns, child_budget_usd=12.0,
        )
        wf._append_lifecycle_record(out_path=lifecycle, summary=prior)
    return ns, inst, lifecycle, argv


def _clear_runs(tmp_path: Path) -> None:
    runs = tmp_path / "s" / "runs"
    if runs.exists():
        for run_dir in runs.iterdir():
            shutil.rmtree(run_dir)


def _rerun_task(executed: list[str], tmp_path: Path):
    def _task(task, **kwargs):
        executed.append(task.task_id)
        assert not _marker(tmp_path, task.task_id).exists()
        return _kept_lifecycle_summary(task.task_id, task.ext_id)

    return _task


def test_kept_suite_escaped_row_round_trips(tmp_path: Path, monkeypatch, caplog):
    """An escaped row is written in the mode, and a plain resume refuses to repeat it."""

    ns, inst, lifecycle, argv = _kept_resume_case(tmp_path, None)

    def _raise(*args, **kwargs):
        raise RuntimeError("escaped")

    monkeypatch.setattr(wf, "_run_task_cascade", _raise)
    assert wf._implement_serial((inst,), args=ns) == 1
    (row,) = [json.loads(line) for line in lifecycle.read_text().splitlines()]
    assert row["status"] == "cascade_error"
    assert row["execution_mode"] == "kept_suite"
    assert row["cost_incomplete"] is True
    assert row.get("kept_suite_end") is None
    assert row.get("kept_suite_retry_operation_id") is None

    _clear_runs(tmp_path)
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("no further call without --rerun"),
    )
    assert wf._implement_serial((inst,), args=wf._parse_args(argv)) == 1
    assert _run_summary(tmp_path)["halt_reason"] == "lifecycle_identity_conflict"
    assert f"kept-suite task {inst.task_id!r} may already have made" in caplog.text
    assert f"--task-id {inst.task_id} --rerun" in caplog.text

    _clear_runs(tmp_path)
    executed: list[str] = []
    monkeypatch.setattr(wf, "_run_task_cascade", _rerun_task(executed, tmp_path))
    rerun = wf._parse_args([*argv, "--task-id", inst.task_id, "--rerun"])
    assert wf._implement_serial((inst,), args=rerun) == 0
    assert executed == [inst.task_id]


def test_kept_suite_status_policy():
    """A settled retry failure is permanent, a graded row reusable, a harness end retryable."""

    settled = _kept_failed_summary("task", "ext", cost_incomplete=False)
    graded = _kept_lifecycle_summary("task", "ext", retry=True)
    harness = _kept_lifecycle_summary(
        "task", "ext", status="candidate_failed",
        kept_suite_end="suite_cleanup_failed",
        kept_suite_verdict="regressed",
        failure_phase="kept_suite",
        failure_kind="suite_cleanup_failed",
    )

    assert wf._task_status_policy(settled) == "permanent"
    assert wf._task_status_policy(graded) == "reusable"
    assert wf._task_status_policy(harness) == "retryable"
    assert wf._task_status_policy({**settled, "cost_incomplete": True}) == "retryable"
    record = wf._validate_lifecycle_record(wf._lifecycle_record(settled), line_number=1)
    assert record["status_policy"] == "permanent"


@pytest.mark.parametrize("authority", ((), ("--rerun",)))
def test_kept_suite_resume_refuses_unsettled_retry_row(
    tmp_path: Path, monkeypatch, caplog, authority,
):
    """A row that may hold its further call halts a plain resume; --rerun runs it."""

    prior = _kept_failed_summary("task", "ext", cost_incomplete=True)
    assert wf._task_status_policy(prior) == "retryable"
    ns, inst, _lifecycle, _argv = _kept_resume_case(tmp_path, prior, *authority)
    executed: list[str] = []
    if authority:
        monkeypatch.setattr(wf, "_run_task_cascade", _rerun_task(executed, tmp_path))
        assert wf._implement_serial((inst,), args=ns) == 0
        assert executed == [inst.task_id]
        return
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("no further call without --rerun"),
    )
    assert wf._implement_serial((inst,), args=ns) == 1
    assert _run_summary(tmp_path)["halt_reason"] == "lifecycle_identity_conflict"
    assert f"kept-suite task {inst.task_id!r} may already have made" in caplog.text
    assert f"--task-id {inst.task_id} --rerun" in caplog.text


def test_kept_suite_resume_refuses_marker_without_row(tmp_path: Path, monkeypatch, caplog):
    """A marker with no row halts a plain resume; a task-scoped --rerun consumes it."""

    ns, inst, _lifecycle, argv = _kept_resume_case(tmp_path, None)
    task_root = _task_root(tmp_path, inst.task_id)
    task_root.mkdir(parents=True)
    wf._persist_kept_suite_retry_marker(
        task_root, inst=inst,
        operation_id=ks.retry_operation_id(inst.task_id, "c" * 64),
        kept_candidate_sha256="c" * 64,
    )
    assert _marker(tmp_path, inst.task_id).exists()
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("no further call without --rerun"),
    )

    assert wf._implement_serial((inst,), args=ns) == 1
    assert _run_summary(tmp_path)["halt_reason"] == "lifecycle_identity_conflict"
    assert "started its one further invocation" in caplog.text
    assert f"--task-id {inst.task_id} --rerun" in caplog.text
    assert _marker(tmp_path, inst.task_id).exists()

    _clear_runs(tmp_path)
    executed: list[str] = []
    monkeypatch.setattr(wf, "_run_task_cascade", _rerun_task(executed, tmp_path))
    rerun = wf._parse_args([*argv, "--task-id", inst.task_id, "--rerun"])
    assert wf._implement_serial((inst,), args=rerun) == 0
    assert executed == [inst.task_id]
    assert not _marker(tmp_path, inst.task_id).exists()


def test_kept_suite_settled_row_is_reused_without_a_call(tmp_path: Path, monkeypatch):
    """A settled permanent row is kept on a plain resume and no call is made."""

    prior = _kept_failed_summary("task", "ext", cost_incomplete=False)
    assert wf._task_status_policy(prior) == "permanent"
    ns, inst, lifecycle, _argv = _kept_resume_case(tmp_path, prior)
    original = lifecycle.read_bytes()
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("the further call was already made"),
    )

    assert wf._implement_serial((inst,), args=ns) == 1
    summary = _run_summary(tmp_path)
    assert summary["tasks_by_status"] == {"candidate_failed": 1}
    assert summary["tasks_rerun_by_default"] == 0
    assert summary["cost_total_usd"] == pytest.approx(0.25)
    assert lifecycle.read_bytes() == original


def _assert_fingerprint_drifted(ns, inst, lifecycle: Path) -> None:
    (row,) = [json.loads(line) for line in lifecycle.read_text().splitlines()]
    now = wf._deepswe_checkpoint_fingerprint(
        dataclasses.replace(inst, docker_image=row["image_digest"]),
        args=ns, child_budget_usd=12.0,
    )
    assert row["checkpoint_fingerprint"] != now


@pytest.mark.parametrize(
    "authority", ((), ("--rerun-status", "candidate_failed")), ids=("plain", "rerun_status"),
)
def test_kept_suite_settled_call_row_with_drifted_fingerprint(
    tmp_path: Path, monkeypatch, caplog, authority,
):
    """A settled row that made its call is not repeated once its fingerprint drifted.

    Its cost is settled, so only its operation id shows the call was made; a
    plain resume halts, and --rerun-status for its status runs it again.
    """

    prior = _kept_failed_summary("task", "ext", cost_incomplete=False)
    assert prior["kept_suite_retry_operation_id"] is not None
    assert wf._task_status_policy(prior) == "permanent"
    ns, inst, lifecycle, _argv = _kept_resume_case(tmp_path, prior, *authority)
    # The kept files appear after the row was written: the fingerprint drifts.
    _write_kept_record(tmp_path / "kept" / inst.task_id, {"task_id": inst.task_id}, b"kept patch\n")
    _assert_fingerprint_drifted(ns, inst, lifecycle)
    executed: list[str] = []
    if authority:
        monkeypatch.setattr(wf, "_run_task_cascade", _rerun_task(executed, tmp_path))
        assert wf._implement_serial((inst,), args=ns) == 0
        assert executed == [inst.task_id]
        return
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("no further call without --rerun"),
    )
    assert wf._implement_serial((inst,), args=ns) == 1
    assert _run_summary(tmp_path)["halt_reason"] == "lifecycle_identity_conflict"
    assert f"kept-suite task {inst.task_id!r} may already have made" in caplog.text


@pytest.mark.parametrize("row", ("reusable", "settled_call"))
def test_kept_suite_replaced_kept_patch_halts_a_plain_resume(
    tmp_path: Path, monkeypatch, caplog, row,
):
    """A kept patch rewritten between runs halts a plain resume; the task body never runs."""

    prior = (
        _kept_lifecycle_summary("task", "ext", retry=True)
        if row == "reusable"
        else _kept_failed_summary("task", "ext", cost_incomplete=False)
    )
    ns, inst, lifecycle, _argv = _kept_resume_case(
        tmp_path, prior, kept_patch=b"kept patch\n",
    )
    (tmp_path / "kept" / inst.task_id / ks.KEPT_PATCH_FILE).write_bytes(b"kept patch!\n")
    _assert_fingerprint_drifted(ns, inst, lifecycle)
    original = lifecycle.read_bytes()
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("no task body without --rerun"),
    )

    assert wf._implement_serial((inst,), args=ns) == 1
    assert _run_summary(tmp_path)["halt_reason"] == "lifecycle_identity_conflict"
    assert lifecycle.read_bytes() == original
    if row == "reusable":
        assert "fingerprint does not match" in caplog.text
    else:
        assert f"kept-suite task {inst.task_id!r} may already have made" in caplog.text


@pytest.mark.parametrize(
    ("stored", "requested"),
    (("single_call", "kept_suite"), ("cascade", "kept_suite"), ("kept_suite", "single_call")),
)
def test_kept_suite_refuses_foreign_lifecycle_rows(tmp_path: Path, monkeypatch, stored, requested):
    """A lifecycle file holding another mode's row is refused before any task starts."""

    manifest = _build_corpus(tmp_path)
    kept_dir = tmp_path / "kept"
    kept_dir.mkdir()
    lifecycle = tmp_path / "lifecycle.jsonl"
    argv = {
        "cascade": [
            "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
            "--implement", "--budget-usd-per-instance", "12",
        ],
        "single_call": _single_call_argv(tmp_path, manifest),
        "kept_suite": _kept_argv(tmp_path, manifest, kept_dir),
    }
    stored_args = wf._parse_args([*argv[stored], "--lifecycle-out", str(lifecycle)])
    requested_args = wf._parse_args([*argv[requested], "--lifecycle-out", str(lifecycle)])
    inst = wf._load_and_filter(requested_args)[0]
    prior = {
        "cascade": _lifecycle_summary,
        "single_call": _single_call_lifecycle_summary,
        "kept_suite": _kept_lifecycle_summary,
    }[stored](inst.task_id, inst.ext_id)
    prior["checkpoint_fingerprint"] = wf._deepswe_checkpoint_fingerprint(
        dataclasses.replace(inst, docker_image=prior["image_digest"]),
        args=stored_args, child_budget_usd=12.0,
    )
    wf._append_lifecycle_record(out_path=lifecycle, summary=prior)
    original = lifecycle.read_bytes()
    monkeypatch.setattr(
        wf, "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("no task may start"),
    )

    assert wf._implement_serial((inst,), args=requested_args) == 1
    summary = _run_summary(tmp_path)
    assert summary["halt_reason"] == "lifecycle_output_invalid"
    assert summary["tasks_not_started"] == 1
    assert lifecycle.read_bytes() == original


def test_kept_suite_oracle_checkpoint_mode_is_bound(tmp_path: Path, monkeypatch):
    """The mode's oracle checkpoints are read from its own root and bound to its mode."""

    ns = _kept_ns(tmp_path)
    inst = wf._load_and_filter(ns)[0]
    reads: list[str] = []
    stored: dict = {"value": _single_call_lifecycle_summary(inst.task_id, inst.ext_id)}

    def _read(spec_root, task, *, instance_root):
        reads.append(instance_root)
        return stored["value"]

    monkeypatch.setattr(wf, "_read_hidden_oracle_checkpoint", _read)

    with pytest.raises(wf._LifecycleCheckpointError, match="execution mode"):
        wf._load_hidden_oracle_checkpoint(
            ns.spec, inst, instance_root="kept_suite_instances",
        )
    stored["value"] = _kept_lifecycle_summary(inst.task_id, inst.ext_id)
    assert wf._load_hidden_oracle_checkpoint(
        ns.spec, inst, instance_root="kept_suite_instances",
    ) == stored["value"]
    with pytest.raises(wf._LifecycleCheckpointError, match="execution mode"):
        wf._load_hidden_oracle_checkpoint(
            ns.spec, inst, instance_root="single_call_instances",
        )
    with pytest.raises(wf._LifecycleCheckpointError, match="execution mode"):
        wf._load_hidden_oracle_checkpoint(ns.spec, inst)
    assert reads == [
        "kept_suite_instances",
        "kept_suite_instances",
        "single_call_instances",
        "instances",
    ]
    with pytest.raises(ValueError, match="instance root"):
        wf._load_hidden_oracle_checkpoint(ns.spec, inst, instance_root="other")


def test_kept_suite_unjudged_and_refusal_predicates():
    """Kept set-up stops count as unjudged; no kept stop is a typed setup refusal."""

    common = {
        "hidden_invocation_measurement_ref": None,
        "cost_incomplete": False,
        "cleanup_status": "complete",
        "architect_operation_id": None,
        "architect_terminal_class": None,
        "execution_mode": "kept_suite",
        "kept_suite_retry_operation_id": None,
    }
    rows = (
        {**common, "status": "setup_failed", "failure_phase": "kept_suite_record",
         "failure_kind": "kept_record_invalid", "kept_suite_end": "kept_record_invalid"},
        {**common, "status": "setup_failed", "failure_phase": "kept_suite",
         "failure_kind": "kept_seed_unproven", "kept_suite_end": "kept_seed_unproven"},
        {**common, "status": "setup_failed", "failure_phase": "kept_suite",
         "failure_kind": "suite_play_misplaced", "kept_suite_end": "suite_play_misplaced"},
        {**common, "status": "candidate_failed", "failure_phase": "kept_suite",
         "failure_kind": "suite_cleanup_failed", "kept_suite_end": "suite_cleanup_failed"},
        {**common, "status": "setup_failed", "failure_phase": "dev_verify_preflight",
         "failure_kind": wf.GATE_NAMES_ABSENT_PATH, "kept_suite_end": None,
         "kept_suite_retry_operation_id": ks.retry_operation_id("t", "c" * 64)},
    )

    assert [wf._task_failure_is_unjudged(row) for row in rows] == [
        True, True, True, False, False,
    ]
    assert [wf._is_typed_setup_refusal(row) for row in rows] == [False] * 5


def test_kept_suite_sweep_summary_policy(tmp_path: Path):
    """The sweep summary states the mode's policy and counts graded rows by end."""

    from crucible.common.cost import CostAccumulator

    ns = _kept_ns(tmp_path)
    task_summaries = [
        {"task_id": "t0", "ext_id": "e0", "status": "resolved",
         "execution_mode": "kept_suite", "kept_suite_end": "suite_no_regression",
         "kept_suite_kept_cost_usd": 0.5, "kept_suite_kept_cost_incomplete": False},
        {"task_id": "t1", "ext_id": "e1", "status": "unresolved",
         "execution_mode": "kept_suite", "kept_suite_end": "retry_changed",
         "kept_suite_kept_cost_usd": 1, "kept_suite_kept_cost_incomplete": True},
        # A refused record sets no kept figure.
        {"task_id": "t2", "ext_id": "e2", "status": "setup_failed",
         "execution_mode": "kept_suite", "kept_suite_end": "kept_record_invalid"},
        # A bool kept cost is not summed, and only True counts as incomplete.
        {"task_id": "t3", "ext_id": "e3", "status": "candidate_failed",
         "execution_mode": "kept_suite", "kept_suite_end": "suite_cleanup_failed",
         "kept_suite_kept_cost_usd": True, "kept_suite_kept_cost_incomplete": 1},
    ]
    corpus = wf._open_or_create_corpus(ns.spec)
    with wf.open_run_with_capture(corpus, "deepswe") as handle:
        out = wf._emit_summary(
            handle=handle,
            args=ns,
            task_summaries=task_summaries,
            cost=CostAccumulator(),
            status="tasks_failed",
            halt_reason=None,
            tasks_selected=4,
            tasks_not_started=0,
        )
    payload = json.loads(out.read_text())

    assert payload["execution_mode"] == "kept_suite"
    assert payload["include_breach"] is False
    assert "planner_count" not in payload
    assert "graded_by_architect_outcome" not in payload
    assert payload["single_call_policy"] == wf._single_call_policy_summary(ns)
    assert payload["kept_suite_policy"] == {
        "max_retry_calls": 1,
        "failing_ids_max_count": 20,
        "failing_id_max_chars": 300,
        "retry_block_digest": ks.retry_block_digest(),
        "failing_ids_schema": ks.FAILING_IDS_SCHEMA,
    }
    assert payload["graded_by_kept_suite_end"] == {
        "suite_no_regression": 1,
        "retry_changed": 1,
    }
    assert sum(payload["graded_by_kept_suite_end"].values()) == payload["tasks_graded"]
    # The kept calls' figures: a float sum of the numeric kept costs and a
    # count of the rows whose kept cost is a lower bound.
    assert payload["kept_suite_kept_cost_total_usd"] == pytest.approx(1.5)
    assert type(payload["kept_suite_kept_cost_total_usd"]) is float
    assert payload["kept_suite_kept_cost_incomplete_tasks"] == 1
