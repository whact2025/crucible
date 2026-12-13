# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The guard on gate settings that name a path absent from the checkout.

Before the first check's first play, the paths the task's gate settings
name are judged against the populated candidate checkout.  A path judged
absent stops the task as a typed setup refusal; anything the guard cannot
decide is recorded and the task runs unchanged.  Only counts are recorded:
these tests search every record, error and log for the made-up names.
Every name here is made up.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from pathlib import Path

import pytest

from crucible.products.deepswe import dev_verify_overrides as overrides
from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.workflows import _benchmark_planning
from crucible.workflows import _deepswe_baseline_preflight as bp
from crucible.workflows import deepswe as wf
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
from tests.test_workflows_deepswe import (
    _build_corpus,
    _patch_container_lifecycle,
    _prepare_parent_run,
)


_ABSENT_ONE = "made/up/absent_alpha_case.py"
_ABSENT_TWO = "made/up/absent_beta_case.py"
_GUARDED = "made/up/absent_gamma_case.py"
_PRESENT = "made/up/present_case.py"
_SECRET_FILENAME = "made-up-unreadable-name-delta"


def _paths(command: str) -> dict[str, bool]:
    found = bp.command_path_tokens(command)
    assert found is not None
    return dict(found.paths)


def _settings_module_sha256() -> str:
    """The settings module's file digest, as the checkpoint recipe takes it."""

    return hashlib.sha256(Path(overrides.__file__).read_bytes()).hexdigest()


# ---------- 1. the pinned token rule ----------


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cd /app && made-run made/up/one.py", {".": True, "made/up/one.py": False}),
        (
            "cd /app/made/folder && made-run two.ts",
            {"made/folder": True, "made/folder/two.ts": False},
        ),
        ("cd /app && made-run /app/made/three.rs", {".": True, "made/three.rs": False}),
        ("cd /app && go test -json ./...", {".": True}),
        ("cd /app && made-run made/four.py::test_case", {".": True, "made/four.py": False}),
        ("cd /app && made-run --root made/five", {".": True, "made/five": False}),
        ("cd /app && made-run made/dir/", {".": True, "made/dir": True}),
        ("cd /app && made-run made/x/../six.go", {".": True, "made/six.go": False}),
        (
            "cd /app && made-run $(test -f made/seven.mjs && echo made/seven.mjs)",
            {".": True, "made/seven.mjs": False},
        ),
    ],
)
def test_the_token_rule_reads(command, expected):
    found = bp.command_path_tokens(command)
    assert found is not None
    assert dict(found.paths) == expected
    assert found.unfollowable == 0


@pytest.mark.parametrize(
    ("words", "unfollowable"),
    [
        ("--x=made/y.py", 0),
        ("-f made-word", 0),
        ("'made/*.py'", 1),
        ("'$MADE/six.py'", 1),
        ("'^made/(a|b)$'", 1),
        ("made/{a,b}.py", 1),
        ("MADE=made/seven", 1),
        ("made/a,made/b", 1),
        ("made:up/x", 0),
        ("made-up-word", 0),
        ("/tmp/made/eight.py", 0),
        ("../made/nine.py", 0),
        ("/app/../made/nine.py", 0),
        ('"$(test -f made/e.py && echo made/e.py)"', 1),
        ("`echo made/up/present_case.py`", 1),
        ("--filter @madescope/madepkg", 0),
        ("test:made", 0),
    ],
)
def test_the_token_rule_does_not_read(words, unfollowable):
    found = bp.command_path_tokens(f"cd /app && made-run {words}")
    assert found is not None
    assert dict(found.paths) == {".": True}
    assert found.unfollowable == unfollowable


@pytest.mark.parametrize(
    "command",
    [
        "cd made/rel && made-run made/ten.py",
        "made-run made/ten.py",
        "cd $MADE && made-run made/ten.py",
        "cd /tmp && made-run made/ten.py",
        "pushd /app && made-run made/ten.py",
        "cd /app && made-make -C made/dir && made-run made/ten.py",
        "cd /app && made-run --cwd=made/dir made/ten.py",
        "cd /app && (cd /app/made && made-run a.py) && made-run made/ten.py",
    ],
)
def test_tokens_after_an_unfollowable_working_directory_are_not_read(command):
    found = bp.command_path_tokens(command)
    assert found is not None
    assert "made/ten.py" not in dict(found.paths)
    assert found.unfollowable >= 1


def test_a_subshell_reads_its_own_folder_and_forgets_it_after():
    found = bp.command_path_tokens(
        "cd /app && (cd /app/made && made-run a.py) && made-run made/b.py"
    )
    assert found is not None
    assert dict(found.paths) == {".": True, "made": True, "made/a.py": False}
    assert found.unfollowable == 1


def test_cd_with_a_double_dash_is_not_followed():
    found = bp.command_path_tokens("cd -- /app && made-run c.py")
    assert found is not None
    assert "c.py" not in dict(found.paths)
    assert found.unfollowable == 1


def test_an_unbalanced_quote_is_unparsable():
    assert bp.command_path_tokens("cd /app && made-run 'made/x.py") is None
    settings = bp.gate_setting_paths(
        {"dev_verify_command": "cd /app && made-run 'made/x.py"},
        task_id="made-up-task", repo="example/made-up", language="python",
    )
    assert settings.undecided_reason == "unparsable"


# ---------- 5-8. the judgement against a checkout ----------


def _checkout(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    (root / "made" / "up").mkdir(parents=True)
    (root / _PRESENT).write_text("present\n")
    return root


def test_present_absent_and_counts(tmp_path: Path):
    root = _checkout(tmp_path)
    presence = bp.gate_paths_presence(
        root,
        ((".", True), (_PRESENT, False), (_ABSENT_ONE, False), ("made/up", True)),
    )
    assert presence == bp.GatePathsPresence(
        paths_read=4, paths_absent=1, paths_unjudged=0,
    )


def test_a_present_file_where_a_folder_is_read_is_absent(tmp_path: Path):
    root = _checkout(tmp_path)
    assert bp.gate_paths_presence(root, ((_PRESENT, True),)).paths_absent == 1
    assert bp.gate_paths_presence(root, ((_PRESENT + "/x.py", False),)).paths_absent == 1


def test_a_present_file_as_cd_target_profile_folder_or_go_exclusion_is_absent(
    tmp_path: Path, monkeypatch,
):
    root = tmp_path / "checkout"
    root.mkdir()
    for name in ("made_cd", "made_profile", "made_go"):
        (root / name).write_text("a file, not a folder\n")
    cd = bp.gate_setting_paths(
        {"dev_verify_command": "cd /app/made_cd && made-run"},
        task_id="made-up-task", repo="example/made-up", language="python",
    )
    monkeypatch.setitem(
        overrides._JAVASCRIPT_PROBE_PROFILES,
        "made-up-profile-task",
        overrides.JavaScriptProbeProfile(
            parser_kind="vitest",
            workdir="/app/made_profile",
            executable=("made-run",),
        ),
    )
    profile = bp.gate_setting_paths(
        {}, task_id="made-up-profile-task", repo="example/made-up",
        language="javascript",
    )
    form = overrides.GoTestForm(exclude_packages=("made_go",))
    monkeypatch.setitem(overrides._GO_TEST_FORMS, "example/made-up-go", form)
    go = bp.gate_setting_paths(
        {"dev_verify_command": form.gate_command()},
        task_id="made-up-task", repo="example/made-up-go", language="go",
    )
    assert go.sources == ("go_form",)
    assert profile.sources == ("language_default", "probe_profile")
    for settings in (cd, profile, go):
        presence = bp.gate_paths_presence(root, settings.paths)
        assert presence.paths_absent == 1
        assert bp.gate_paths_state(settings, presence) == ("refused", "absent")


def test_an_intermediate_link_is_unjudged_and_a_dangling_last_link_present(
    tmp_path: Path,
):
    root = _checkout(tmp_path)
    (root / "made" / "link").symlink_to(root / "made" / "up")
    (root / "made" / "dangling.py").symlink_to(root / "made" / "nowhere")
    presence = bp.gate_paths_presence(
        root,
        (("made/link/present_case.py", False), ("made/dangling.py", False)),
    )
    assert presence == bp.GatePathsPresence(
        paths_read=2, paths_absent=0, paths_unjudged=1,
    )


def test_a_permission_error_is_unjudged(tmp_path: Path, monkeypatch):
    root = _checkout(tmp_path)
    real = os.lstat

    def _lstat(path, *args, **kwargs):
        if str(path).endswith(_PRESENT):
            raise PermissionError(13, "denied", _SECRET_FILENAME)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(bp.os, "lstat", _lstat)
    presence = bp.gate_paths_presence(root, ((_PRESENT, False),))
    assert presence == bp.GatePathsPresence(
        paths_read=1, paths_absent=0, paths_unjudged=1,
    )


def test_an_exempt_path_is_never_counted(tmp_path: Path):
    root = _checkout(tmp_path)
    presence = bp.gate_paths_presence(
        root,
        ((".", True), (_ABSENT_ONE, False)),
        exempt=frozenset({_ABSENT_ONE}),
    )
    assert presence == bp.GatePathsPresence(
        paths_read=1, paths_absent=0, paths_unjudged=0,
    )


def test_absent_paths_decide_over_unjudged_ones(tmp_path: Path, monkeypatch):
    root = _checkout(tmp_path)
    (root / "made" / "link").symlink_to(root / "made" / "up")
    settings = bp.gate_setting_paths(
        {
            "dev_verify_command": (
                f"cd /app && made-run made/link/present_case.py {_ABSENT_ONE}"
            ),
        },
        task_id="made-up-task", repo="example/made-up", language="python",
    )
    presence = bp.gate_paths_presence(root, settings.paths)
    assert (presence.paths_absent, presence.paths_unjudged) == (1, 1)
    assert bp.gate_paths_state(settings, presence) == ("refused", "absent")


# ---------- 11. the live settings ----------


def _live_settings() -> list[tuple[str, bp.GateSettingPaths]]:
    made_up_task = "made-up-task-without-entry"
    cases: list[tuple[str, bp.GateSettingPaths]] = []

    def _add(kind: str, task_id: str, repo: str, language: str) -> None:
        command = overrides.resolve_dev_verify_command(task_id=task_id, repo=repo)
        metadata = {} if command is None else {"dev_verify_command": command}
        cases.append((
            kind,
            bp.gate_setting_paths(
                metadata, task_id=task_id, repo=repo, language=language,
            ),
        ))

    for key in overrides._TASK_OVERRIDES:
        _add("task", key, "", "rust")
    for key in overrides._REPO_OVERRIDES:
        _add("repository", made_up_task, key, "javascript")
    for key in overrides._GO_TEST_FORMS:
        _add("go", made_up_task, key, "go")
    for key in overrides._JAVASCRIPT_PROBE_PROFILES:
        _add("profile", key, "", "javascript")
    for language in dv._LANG_TO_COMMAND:
        _add("default", made_up_task, "", language)
    return cases


def test_the_live_settings_read_exactly_the_expected_folders_and_refuse_none(
    tmp_path: Path,
):
    cases = _live_settings()
    assert {kind for kind, _settings in cases} == {
        "task", "repository", "go", "profile", "default",
    }
    folders = {
        path for _kind, settings in cases for path, folder in settings.paths if folder
    }
    files = {
        path for _kind, settings in cases for path, folder in settings.paths
        if not folder
    }
    assert files == set()
    assert folders == {".", "packages/core", "packages/prompts", "js", "scripts"}
    root = tmp_path / "checkout"
    for folder in folders:
        (root / folder).mkdir(parents=True, exist_ok=True)
    for _kind, settings in cases:
        assert settings.undecided_reason is None
        presence = bp.gate_paths_presence(root, settings.paths)
        assert bp.gate_paths_state(settings, presence) == ("decided", None)
        assert presence.paths_read >= 1


def test_the_sources_of_each_live_kind():
    for kind, settings in _live_settings():
        expected = {
            "task": ("task_entry",),
            "repository": ("repository_entry",),
            "go": ("go_form",),
            "default": ("language_default",),
        }.get(kind)
        if expected is None:
            assert settings.sources[-1] == "probe_profile"
        else:
            assert settings.sources == expected
        assert settings.command_sha256 is not None


def test_the_planning_identity_does_not_read_the_touched_files():
    touched = {
        "workflows/deepswe.py",
        "workflows/_deepswe_baseline_preflight.py",
        "products/deepswe/dev_verify_overrides.py",
    }
    assert touched.isdisjoint(_benchmark_planning._RECIPE_PATHS)


# ---------- 2-5, 9: through the real call site ----------


def _run(
    root: Path,
    monkeypatch,
    *,
    command: str | None = None,
    populate=None,
    single_call: bool = False,
    guard: bool = True,
    extra: tuple[str, ...] = (),
):
    from crucible.common.cost import CostAccumulator

    root.mkdir(parents=True, exist_ok=True)
    manifest = _build_corpus(root)
    argv = ["--spec", str(root / "s"), "--dataset", str(manifest), *extra]
    if single_call:
        argv += [
            "--implement", "--single-call",
            "--budget-usd-per-instance", "1",
            "--lifecycle-out", str(root / "lifecycle.jsonl"),
        ]
    else:
        argv += ["--implement", "--planner-count", "1"]
    ns = wf._parse_args(argv)
    inst = wf._load_and_filter(ns)[0]
    _patch_container_lifecycle(monkeypatch, root, {})
    stub = wf.populate_workspace_from_image

    def _populate(image, ws, **kwargs):
        result = stub(image, ws, **kwargs)
        if populate is not None and Path(ws).name == "candidate":
            populate(Path(ws))
        return result

    monkeypatch.setattr(wf, "populate_workspace_from_image", _populate)
    if command is not None:
        monkeypatch.setattr(
            bp, "resolve_dev_verify_command", lambda **_kwargs: command,
        )
    if not guard:
        monkeypatch.setattr(wf, "judge_gate_setting_paths", lambda *a, **k: None)
    seen: dict[str, object] = {}

    def _preflight(**kwargs):
        seen["preflight"] = copy.deepcopy(kwargs["extra_parameters"])
        return BuildVerifyOutcome(
            "success",
            build=None,
            verify=None,
            dev_verify=RunnerResult(
                role="dev_verify",
                runner="crucible.products.deepswe.runners.deepswe_dev_verify",
                returncode=0,
                values={"returncode": 0.0},
                raw_output=b"{}",
                stderr=b"",
                duration_s=0.0,
            ),
        )

    def _architect(**kwargs):
        seen["architect"] = copy.deepcopy(kwargs["extra_parameters"])
        return 0

    def _single_call(**_kwargs):
        seen["single_call"] = True
        return None

    def _operation_id(task_id):
        seen["architect_operation_id"] = True
        return f"architect-{task_id}"

    monkeypatch.setattr(wf, "_run_dev_verify_preflight", _preflight)
    monkeypatch.setattr("crucible.workflows.architect.run_architect", _architect)
    monkeypatch.setattr(wf, "_run_single_call_authoring", _single_call)
    monkeypatch.setattr(wf, "_architect_operation_id", _operation_id)
    summary = wf._run_task_cascade(
        inst,
        args=ns,
        run_dir=_prepare_parent_run(root / "s" / "runs" / "gate-paths"),
        cost=CostAccumulator(),
    )
    return summary, seen


def _populate_present(workspace: Path) -> None:
    (workspace / "made" / "up").mkdir(parents=True, exist_ok=True)
    (workspace / _PRESENT).write_text("present\n")


def _assert_no_made_up_name(summary, caplog, *names):
    texts = (
        json.dumps(summary, sort_keys=True, default=str),
        str(summary.get("error")),
        caplog.text,
    )
    for name in names:
        for stem in (name, Path(name).name, Path(name).stem):
            for text in texts:
                assert stem not in text


@pytest.mark.parametrize("single_call", [False, True])
def test_a_made_up_entry_naming_absent_files_is_refused_before_any_play(
    tmp_path: Path, monkeypatch, caplog, single_call: bool,
):
    caplog.set_level(logging.DEBUG)
    command = f"cd /app && made-run {_PRESENT} {_ABSENT_ONE} {_ABSENT_TWO}"
    summary, seen = _run(
        tmp_path, monkeypatch, command=command, populate=_populate_present,
        single_call=single_call,
    )

    # No play, no Architect, no single call, no operation id, no backend.
    assert seen == {}
    assert summary.get("architect_operation_id") is None
    assert summary.get("single_call_operation_id") is None
    assert summary["dev_verify_preflight"] is None
    assert summary["status"] == "setup_failed"
    assert summary["failure_phase"] == "dev_verify_preflight"
    assert summary["failure_kind"] == "gate_names_absent_path"
    assert summary["rc"] == 2
    assert summary["cascade_status"] == "failed"
    assert summary["authoring_status"] == "failed"
    assert summary["cost_usd"] == 0.0
    assert summary["error"] == (
        "the task's gate settings name 2 path(s) absent from the unchanged "
        "checkout (4 read); refused before provider invocation"
    )
    assert summary["gate_setting_paths"] == {
        "schema_version": "crucible.deepswe-gate-setting-paths.v1",
        "state": "refused",
        "reason": "absent",
        "source": ["task_entry"],
        "paths_read": 4,
        "paths_absent": 2,
        "paths_unjudged": 0,
        "settings_module_sha256": _settings_module_sha256(),
    }
    # The refused command's digest could confirm a guessed absent name.
    command_digest = hashlib.sha256(command.encode("utf-8")).hexdigest()
    assert command_digest not in json.dumps(summary)
    assert command_digest not in caplog.text
    assert wf._is_typed_setup_refusal(summary) is True
    _assert_no_made_up_name(summary, caplog, _ABSENT_ONE, _ABSENT_TWO)


def test_a_file_named_only_inside_a_guarded_form_is_refused(
    tmp_path: Path, monkeypatch, caplog,
):
    caplog.set_level(logging.DEBUG)
    command = (
        f"cd /app && made-run {_PRESENT} "
        f"$(test -f {_GUARDED} && echo {_GUARDED})"
    )
    summary, seen = _run(
        tmp_path, monkeypatch, command=command, populate=_populate_present,
    )
    assert seen == {}
    assert summary["failure_kind"] == "gate_names_absent_path"
    record = summary["gate_setting_paths"]
    assert (record["paths_read"], record["paths_absent"]) == (3, 1)
    _assert_no_made_up_name(summary, caplog, _GUARDED)


@pytest.mark.parametrize(
    "command",
    [None, f"cd /app && made-run {_PRESENT} made/up"],
)
def test_a_decided_run_with_nothing_absent_is_unchanged_key_for_key(
    tmp_path: Path, monkeypatch, command,
):
    root = tmp_path / "run"
    # Without the adversarial phase a command entry on a Python task reaches
    # the next phase, so both runs show what that phase receives.
    extra = ("--no-include-breach",)
    guarded, guarded_seen = _run(
        root, monkeypatch, command=command, populate=_populate_present,
        extra=extra,
    )
    # The second run takes the same folder, so every recorded path and every
    # digest over one is the same.
    root.rename(tmp_path / "first-run")
    unguarded, unguarded_seen = _run(
        root, monkeypatch, command=command, populate=_populate_present,
        guard=False, extra=extra,
    )

    assert "gate_setting_paths" not in guarded
    assert list(guarded) == list(unguarded)
    differing = [
        key for key in guarded
        if json.dumps(guarded[key], sort_keys=True, default=str)
        != json.dumps(unguarded[key], sort_keys=True, default=str)
    ]
    # Only the wall time and the ids of records written per run differ
    # between any two runs; each such id is a string on both sides.
    for key in differing:
        assert key == "wall_seconds" or (
            key.endswith("_ref")
            and isinstance(guarded[key], str)
            and isinstance(unguarded[key], str)
        ), key
    # The first check and the next phase receive identical parameters.
    assert guarded_seen["preflight"] == unguarded_seen["preflight"]
    assert guarded_seen["architect"] == unguarded_seen["architect"]
    assert set(guarded_seen["preflight"]["deepswe_metadata"]) == set(
        unguarded_seen["preflight"]["deepswe_metadata"]
    )


def test_a_permission_error_leaves_the_task_running_with_an_undecided_record(
    tmp_path: Path, monkeypatch, caplog,
):
    caplog.set_level(logging.DEBUG)
    real = os.lstat

    def _lstat(path, *args, **kwargs):
        if str(path).endswith(_PRESENT):
            raise PermissionError(13, "denied", _SECRET_FILENAME)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(bp.os, "lstat", _lstat)
    command = f"cd /app && made-run {_PRESENT}"
    summary, seen = _run(
        tmp_path, monkeypatch, command=command, populate=_populate_present,
    )
    monkeypatch.setattr(bp.os, "lstat", real)

    # The first check ran: the task went on unchanged.
    assert "preflight" in seen
    assert summary.get("failure_kind") != "gate_names_absent_path"
    record = summary["gate_setting_paths"]
    assert record["state"] == "undecided"
    assert record["reason"] == "unjudged"
    assert (record["paths_read"], record["paths_absent"], record["paths_unjudged"]) == (
        2, 0, 1,
    )
    assert "gate_setting_paths" not in json.dumps(seen["preflight"])
    _assert_no_made_up_name(summary, caplog, _SECRET_FILENAME, _PRESENT)


def test_an_error_inside_the_guard_leaves_the_task_running_without_its_text(
    tmp_path: Path, monkeypatch, caplog,
):
    caplog.set_level(logging.DEBUG)

    def _broken(*_args, **_kwargs):
        raise OSError(2, "made-up failure", _SECRET_FILENAME)

    monkeypatch.setattr(bp, "gate_setting_paths", _broken)
    summary, seen = _run(tmp_path, monkeypatch)

    assert "preflight" in seen and "architect" in seen
    assert summary["gate_setting_paths"] == {
        "schema_version": "crucible.deepswe-gate-setting-paths.v1",
        "state": "undecided",
        "reason": "internal_error",
        "source": [],
        "paths_read": 0,
        "paths_absent": 0,
        "paths_unjudged": 0,
        "settings_module_sha256": _settings_module_sha256(),
    }
    _assert_no_made_up_name(summary, caplog, _SECRET_FILENAME)
    assert "made-up failure" not in caplog.text


def test_an_unfollowable_command_runs_with_an_undecided_record(
    tmp_path: Path, monkeypatch,
):
    summary, seen = _run(
        tmp_path, monkeypatch, command="made-run made/up/absent_epsilon_case.py",
    )
    assert "preflight" in seen
    assert summary.get("failure_kind") != "gate_names_absent_path"
    record = summary["gate_setting_paths"]
    assert (record["state"], record["reason"]) == ("undecided", "unfollowable")
    assert record["paths_absent"] == 0
