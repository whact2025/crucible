# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Fail-closed Cargo selection at the breach command boundary."""

from __future__ import annotations

import copy
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import ProjectContext, Spec
from assay.corpus.store import Corpus

from crucible.constraints import LanguagesConstraint
from crucible.workflows import breach as breach_workflow


def _git(repo: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _write_crate(root: Path, directory: str, package_name: str) -> None:
    crate = root / "crates" / directory
    (crate / "src").mkdir(parents=True)
    (crate / "src" / "lib.rs").write_text("pub fn value() -> u8 { 1 }\n")
    (crate / "Cargo.toml").write_text(
        f'[package]\nname = "{package_name}"\nversion = "0.1.0"\n'
        'edition = "2021"\n',
        encoding="utf-8",
    )


def _setup_rust_command(
    tmp_path: Path,
    *,
    crates: tuple[tuple[str, str], ...] = (("foo", "foo-package"),),
    diff_paths: tuple[str, ...] = ("crates/foo/src/lib.rs",),
    runner_parameters: dict[str, object] | None = None,
) -> tuple[Path, Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    members = ", ".join(f'"crates/{directory}"' for directory, _ in crates)
    (repo / "Cargo.toml").write_text(
        f"[workspace]\nmembers = [{members}]\nresolver = \"2\"\n",
        encoding="utf-8",
    )
    for directory, package_name in crates:
        _write_crate(repo, directory, package_name)
    for rendered in diff_paths:
        target = repo / rendered
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("old\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "breach@example.invalid")
    _git(repo, "config", "user.name", "Breach Safety")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")

    spec_dir = tmp_path / "corpus" / "rust-breach"
    spec_dir.mkdir(parents=True)
    corpus = Corpus(spec_dir)
    corpus.put_spec(Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="rust-breach",
            repo_url="https://example.invalid/rust-breach.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={
                "build": "crucible.common.runners.polyglot",
                "verify": "crucible.common.runners.polyglot",
            },
            runner_parameters=runner_parameters or {},
        ),
        execution=None,
        intent="test Rust breach setup",
        constraints=(LanguagesConstraint(languages=("rust",)),),
        done_criteria=(),
        plan_policy=None,
    ))
    diff = tmp_path / "change.diff"
    for rendered in diff_paths:
        target = repo / rendered
        target.write_text(
            target.read_text(encoding="utf-8") + "// changed\n",
            encoding="utf-8",
        )
    import subprocess

    diff.write_bytes(subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout)
    return repo, spec_dir, diff


def _forbid_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("breach execution started before setup rejection")

    monkeypatch.setattr(breach_workflow, "backend_pool", _forbidden)


def _bind_hermetic_cargo_metadata(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
) -> None:
    """Return the fixture workspace from Cargo without requiring a toolchain."""
    manifest = (repo / "crates/foo/Cargo.toml").resolve()
    package_id = (
        f"path+file://{manifest.parent.as_posix()}#foo-package@0.1.0"
    )
    payload = {
        "workspace_members": [package_id],
        "packages": [{
            "id": package_id,
            "name": "foo-package",
            "manifest_path": str(manifest),
        }],
    }

    def _cargo_metadata(argv, **kwargs):
        assert argv == [
            "cargo", "metadata", "--no-deps", "--format-version", "1",
        ]
        assert Path(kwargs["cwd"]).resolve() == repo.resolve()
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        assert kwargs["check"] is False
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )

    monkeypatch.setattr(
        breach_workflow,
        "subprocess",
        SimpleNamespace(run=_cargo_metadata),
    )


def _run(
    repo: Path,
    spec_dir: Path,
    diff: Path,
    *extra_args: str,
) -> int:
    return breach_workflow.main([
        "--spec", str(spec_dir),
        "--diff", str(diff),
        "--cwd", str(repo),
        *extra_args,
    ])


@pytest.mark.parametrize(
    "unsafe_test_args",
    [
        ("--test", "protocol"),
        ("--", "protocol"),
        ("--", "--skip", "attack_name"),
        ("--", "--ignored"),
    ],
)
def test_standalone_breach_rejects_test_selectors_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_test_args: tuple[str, ...],
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        runner_parameters={
            "per_language": {
                "rust": {
                    "crate": "foo-package",
                    "cargo_test_args": list(unsafe_test_args),
                },
            },
        },
    )
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2
    assert not (repo / "crates/foo/tests/breach_round.rs").exists()


def test_tier_child_filter_retains_only_safe_serial_output_controls():
    assert breach_workflow.safe_breach_cargo_test_args((
        "--test", "protocol", "--",
        "--nocapture", "attack_name", "--skip",
        "--show-output", "--test-threads=1", "--ignored",
    )) == ("--", "--test-threads=1")


def test_spec_bound_legacy_rust_test_args_rejected_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        runner_parameters={
            "per_language": {
                "rust": {
                    "crate": "foo-package",
                    "test_args": ["--test", "unrelated_target"],
                },
            },
        },
    )
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2


def test_recursive_rust_parameter_layer_cannot_bypass_breach_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        runner_parameters={
            "per_language": {
                "rust": {
                    "crate": "foo-package",
                    "cargo_test_args": ["--", "--test-threads=1"],
                    "per_language": {
                        "rust": {
                            "crate": "wrong-package",
                            "cargo_test_args": [
                                "--test", "unrelated_target",
                            ],
                        },
                    },
                },
            },
        },
    )
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2


def test_explicit_crate_mismatch_rejected_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        runner_parameters={
            "per_language": {"rust": {"crate": "wrong-package"}},
        },
    )
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2


def test_multi_crate_diff_rejected_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        crates=(("foo", "foo-package"), ("bar", "bar-package")),
        runner_parameters={
            "per_language": {"rust": {"crate": "foo-package"}},
        },
        diff_paths=("crates/foo/src/lib.rs", "crates/bar/src/lib.rs"),
    )
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2


def test_ambiguous_virtual_workspace_target_rejected_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        diff_paths=("README.md",),
    )
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2


def test_custom_breach_test_in_other_crate_rejected_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        crates=(("foo", "foo-package"), ("bar", "bar-package")),
    )
    _forbid_execution(monkeypatch)

    assert _run(
        repo,
        spec_dir,
        diff,
        "--breach-tests=crates/bar/tests/custom.rs",
    ) == 2


def test_exact_package_name_is_proven_from_generated_test_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _bind_hermetic_cargo_metadata(monkeypatch, repo)

    assert breach_workflow._resolve_rust_breach_crate(
        cwd=str(repo),
        diff_files=("crates/foo/src/lib.rs",),
        test_file=repo / "crates/foo/tests/breach_round.rs",
        explicit_crate="foo-package",
    ) == "foo-package"


def test_excluded_same_name_package_is_not_a_workspace_member(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _bind_hermetic_cargo_metadata(monkeypatch, repo)
    root_manifest = repo / "Cargo.toml"
    root_manifest.write_text(
        root_manifest.read_text(encoding="utf-8")
        + 'exclude = ["excluded"]\n',
        encoding="utf-8",
    )
    excluded = repo / "excluded"
    (excluded / "src").mkdir(parents=True)
    (excluded / "src" / "lib.rs").write_text(
        "pub fn excluded() {}\n",
        encoding="utf-8",
    )
    (excluded / "Cargo.toml").write_text(
        '[package]\nname = "foo-package"\nversion = "0.1.0"\n'
        'edition = "2021"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not an exact member"):
        breach_workflow._resolve_rust_breach_crate(
            cwd=str(repo),
            diff_files=("excluded/src/lib.rs",),
            test_file=excluded / "tests/breach_round.rs",
            explicit_crate="foo-package",
        )


def test_recovery_precedes_locked_preflight_and_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        runner_parameters={
            "per_language": {"rust": {"crate": "wrong-package"}},
        },
    )
    order: list[str] = []
    original_recover = breach_workflow.recover_mutation_journals
    original_prepare = breach_workflow._prepare_breach_execution

    def _recover(*args, **kwargs):
        order.append("recover")
        return original_recover(*args, **kwargs)

    def _prepare(*args, **kwargs):
        order.append("preflight")
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(breach_workflow, "recover_mutation_journals", _recover)
    monkeypatch.setattr(breach_workflow, "_prepare_breach_execution", _prepare)
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2
    assert order == ["recover", "preflight"]


@pytest.mark.parametrize("operation", ["delete", "rename"])
def test_old_path_in_second_package_prevents_single_package_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
):
    repo, spec_dir, diff = _setup_rust_command(
        tmp_path,
        crates=(("foo", "foo-package"), ("bar", "bar-package")),
        runner_parameters={
            "per_language": {"rust": {"crate": "foo-package"}},
        },
    )
    bar_source = repo / "crates/bar/src/lib.rs"
    if operation == "delete":
        bar_source.unlink()
    else:
        _git(repo, "mv", "crates/bar/src/lib.rs", "crates/foo/src/from_bar.rs")
    import subprocess

    diff.write_bytes(subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout)
    _forbid_execution(monkeypatch)

    assert _run(repo, spec_dir, diff) == 2


def test_autotests_false_requires_explicit_generated_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _bind_hermetic_cargo_metadata(monkeypatch, repo)
    manifest = repo / "crates/foo/Cargo.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8") + "autotests = false\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="autotests=false"):
        breach_workflow._resolve_rust_breach_crate(
            cwd=str(repo),
            diff_files=("crates/foo/src/lib.rs",),
            test_file=repo / "crates/foo/tests/breach_round.rs",
            explicit_crate="foo-package",
        )

    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + "\n[[test]]\nname = \"breach_round\"\n"
        + "path = \"tests/breach_round.rs\"\n",
        encoding="utf-8",
    )
    assert breach_workflow._resolve_rust_breach_crate(
        cwd=str(repo),
        diff_files=("crates/foo/src/lib.rs",),
        test_file=repo / "crates/foo/tests/breach_round.rs",
        explicit_crate="foo-package",
    ) == "foo-package"


@pytest.mark.parametrize(
    "parameters",
    [
        {"test_args": ["--test", "other"]},
        {"cargo_test_args": ["--test", "other"]},
        {"per_language": {"rust": {"test_args": ["--test", "other"]}}},
        {"per_language": {"rust": {"role": "build"}}},
        {"working_dir": "/different/checkout"},
        {"crate": "legacy-untyped"},
        {"breach_rust_packages": ["first-pkg", "second-pkg"]},
        {"breach_rust_targets": [{
            "package": "first-pkg",
            "target": "breach_round",
            "test_file": "first/tests/breach_round.rs",
        }]},
        {"breach_rust_isolate_discovery": True},
    ],
)
def test_legacy_rust_parameter_bypasses_are_rejected(
    tmp_path: Path,
    parameters: dict,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    with pytest.raises(ValueError):
        breach_workflow.validate_breach_rust_parameters(
            parameters,
            cwd=str(repo),
        )


def test_seal_breach_rust_parameters_strips_only_command_without_mutation(
    tmp_path: Path,
):
    parameters = {
        "deepswe_metadata": {
            "container_id": "container",
            "language": "rust",
            "task_id": "rust-task",
            "dev_verify_command": "cargo test --test project_suite",
            "baseline": {"container_id": "baseline-container"},
        },
        "unrelated_runtime_value": "preserved",
        "per_language": {
            "rust": {
                "crate": "runtime-crate",
                "cargo_features": ["runtime-feature"],
                "cargo_test_args": ["--test", "runtime-target"],
                "adapter_option": "preserved",
            },
            "python": {"adapter_option": "untouched"},
        },
    }
    original = copy.deepcopy(parameters)

    sealed = breach_workflow.seal_breach_rust_parameters(
        parameters,
        cwd=str(tmp_path),
        selection=breach_workflow._RustRunnerSelection(
            crate="resolved-crate",
            features=("resolved-feature",),
            test_args=("--", "--test-threads=1"),
        ),
    )

    assert parameters == original
    assert sealed["deepswe_metadata"] is not parameters["deepswe_metadata"]
    assert sealed["deepswe_metadata"] == {
        key: value
        for key, value in original["deepswe_metadata"].items()
        if key != "dev_verify_command"
    }
    assert sealed["unrelated_runtime_value"] == "preserved"
    assert sealed["per_language"]["python"] == {
        "adapter_option": "untouched",
    }
    assert sealed["per_language"]["rust"] == {
        "adapter_option": "preserved",
        "crate": "resolved-crate",
        "cargo_features": ["resolved-feature"],
        "cargo_test_args": ["--", "--test-threads=1"],
    }


def test_rust_runner_contract_matrix(tmp_path: Path):
    _repo, spec_dir, _diff = _setup_rust_command(tmp_path)
    spec = Corpus(spec_dir).latest_spec()
    assert spec is not None
    breach_workflow.validate_rust_breach_runners(spec, gate="verify")

    direct = replace(
        spec,
        project_context=replace(
            spec.project_context,
            runners={
                "build": "crucible.common.runners.lang.rust",
                "verify": "crucible.common.runners.lang.rust",
            },
        ),
    )
    breach_workflow.validate_rust_breach_runners(direct, gate="verify")

    unsupported = replace(
        spec,
        project_context=replace(
            spec.project_context,
            runners={"build": "custom.build", "verify": "custom.verify"},
        ),
    )
    with pytest.raises(ValueError, match="unsupported/missing"):
        breach_workflow.validate_rust_breach_runners(
            unsupported,
            gate="verify",
        )

    deepswe = replace(
        spec,
        project_context=replace(
            spec.project_context,
            runners={
                "dev_verify": (
                    "crucible.products.deepswe.runners.deepswe_dev_verify"
                ),
            },
        ),
    )
    breach_workflow.validate_rust_breach_runners(
        deepswe,
        gate="dev_verify",
        deepswe_metadata={"container_id": "container"},
    )
    breach_workflow.validate_rust_breach_runners(
        deepswe,
        gate="dev_verify",
        deepswe_metadata={
            "container_id": "container",
            "dev_verify_command": "cargo test --test project_suite",
        },
    )


def test_deepswe_rust_runner_preserves_named_output_and_sealed_selection(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    observed: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        assert container_id == "container"
        observed.append(command)
        if command.endswith("-- --list"):
            return 0, "test_attack_race_contract: test\n", ""
        return 0, (
            "test test_attack_race_contract ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n"
        ), ""

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)
    stdout = io.StringIO()
    parameters = breach_workflow.seal_breach_rust_parameters(
        {
            "deepswe_metadata": {
                "container_id": "container",
                "language": "rust",
                "dev_verify_command": "cargo test -p wrong-crate --test wrong",
            },
            "breach_observations": True,
            "breach_attack_ids": ["attack_race_contract"],
        },
        cwd="/workspace",
        selection=breach_workflow._RustRunnerSelection(
            crate="fabric-render-ovrtx",
            features=("ovrtx",),
            test_args=("--", "--test-threads=1"),
        ),
    )
    assert deepswe_dev_verify._run_dev_verify(parameters, stdout) == 0
    assert "cargo test -p fabric-render-ovrtx --features ovrtx" in observed[0]
    assert "-- --test-threads=1" in observed[0]
    assert "cargo test --quiet" not in observed[0]
    assert all("wrong-crate" not in command for command in observed)
    assert all(
        "cargo test" not in command
        or "cargo test -p fabric-render-ovrtx --features ovrtx" in command
        for command in observed
    )
    payload = json.loads(stdout.getvalue())
    assert "test_attack_race_contract" in payload["raw_output"]
    assert payload["test_observations"][0]["status"] == "passed"


@pytest.mark.parametrize(
    ("listed_stdout", "exact_output", "expected", "expected_calls"),
    [
        ("unrelated_test: test\n", "", "runner_error", 1),
        (
            "test_attack_race_contract: test\n",
            "test test_attack_race_contract ... ignored, SAFETY: unavailable\n",
            "not_observed",
            2,
        ),
    ],
)
def test_deepswe_rust_exact_observer_distinguishes_missing_from_ignored(
    monkeypatch: pytest.MonkeyPatch,
    listed_stdout: str,
    exact_output: str,
    expected: str,
    expected_calls: int,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        assert container_id == "container"
        calls.append(command)
        if command.endswith("-- --list"):
            return 0, listed_stdout, ""
        return 0, exact_output, ""

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)
    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {"breach_attack_ids": ["attack_race_contract"]},
    )

    assert len(calls) == expected_calls
    assert observations[0]["id"] == "test_attack_race_contract"
    assert observations[0]["status"] == expected


@pytest.mark.parametrize(
    ("action", "returncode", "expected"),
    [
        ("pass", 0, "passed"),
        ("fail", 1, "failed"),
        ("skip", 0, "not_observed"),
    ],
)
def test_deepswe_go_exact_observation_is_package_scoped_and_consistent(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    returncode: int,
    expected: str,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    observed: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        assert container_id == "container"
        observed.append(command)
        if "go list" in command:
            return 0, "example/pkg\n", ""
        event = json.dumps({
            "Action": action,
            "Package": "example/pkg",
            "Test": "TestBreachRaceA",
        })
        return returncode, event + "\n", ""

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)
    observations = deepswe_dev_verify._go_exact_observations(
        "container",
        {
            "breach_test_file": "pkg/breach_test.go",
            "breach_attack_ids": ["race_a"],
        },
    )
    assert "go list -f '{{.ImportPath}}' ./pkg" in observed[0]
    assert "go test -json ./pkg" in observed[1]
    assert "-run '^TestBreachRaceA$'" in observed[1]
    assert observations[0]["status"] == expected


def test_deepswe_go_missing_exact_event_is_runner_error(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    def _docker_exec(  # noqa: ARG001
        container_id: str, command: str, **_kwargs,
    ):
        if "go list" in command:
            return 0, "example/pkg\n", ""
        return 0, "", ""

    monkeypatch.setattr(
        deepswe_dev_verify,
        "_run_docker_exec",
        _docker_exec,
    )
    observations = deepswe_dev_verify._go_exact_observations(
        "container",
        {
            "breach_test_file": "pkg/breach_test.go",
            "breach_attack_ids": ["race_a"],
        },
    )
    assert observations[0]["status"] == "runner_error"


def _without_host_programs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make every host program lookup fail, as on a host without Cargo."""
    empty = tmp_path / "no-host-programs"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))


def test_missing_host_cargo_is_the_typed_membership_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _without_host_programs(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="program 'cargo' was not found"):
        breach_workflow._cargo_workspace_members(str(repo))


_CONTAINER_ID = "c" * 64
_CONTAINED_CARGO_METADATA = (
    "set -eu; toolchain=\"$(cd / && rustup default)\"; "
    "toolchain=\"${toolchain%% *}\"; test -n \"$toolchain\"; "
    "cd /app && RUSTUP_TOOLCHAIN=\"$toolchain\" "
    "cargo metadata --no-deps --format-version 1 --offline"
)


def _bind_contained_cargo_metadata(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
    *,
    returncode: int = 0,
) -> list[tuple[str, str]]:
    """Answer the contained Cargo query as the task container would."""
    calls: list[tuple[str, str]] = []

    def _contained(container_id: str, command: str, *, timeout: float):
        assert timeout > 0
        calls.append((container_id, command))
        return returncode, json.dumps(payload), "contained diagnostic"

    monkeypatch.setattr(
        breach_workflow,
        "run_contained_docker_exec",
        _contained,
        raising=False,
    )
    return calls


def _container_payload(*manifests: tuple[str, str]) -> dict:
    packages = [
        {
            "id": f"path+file:///app/{directory}#{name}@0.1.0",
            "name": name,
            "manifest_path": f"/app/{directory}/Cargo.toml",
        }
        for directory, name in manifests
    ]
    return {
        "workspace_members": [package["id"] for package in packages],
        "packages": packages,
    }


def test_container_run_resolves_members_with_the_task_cargo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _without_host_programs(tmp_path, monkeypatch)
    payload = _container_payload(("crates/foo", "foo-package"))
    calls = _bind_contained_cargo_metadata(monkeypatch, payload)

    assert breach_workflow._cargo_workspace_members(
        str(repo), container_id=_CONTAINER_ID,
    ) == {
        (repo / "crates/foo/Cargo.toml").resolve(): (
            "foo-package",
            "path+file:///app/crates/foo#foo-package@0.1.0",
        ),
    }
    assert breach_workflow._resolve_rust_breach_crate(
        cwd=str(repo),
        diff_files=("crates/foo/src/lib.rs",),
        test_file=repo / "crates/foo/tests/breach_round.rs",
        explicit_crate="foo-package",
        container_id=_CONTAINER_ID,
    ) == "foo-package"
    assert calls == [(_CONTAINER_ID, _CONTAINED_CARGO_METADATA)] * 2


def test_container_cargo_failure_is_the_typed_membership_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _without_host_programs(tmp_path, monkeypatch)
    _bind_contained_cargo_metadata(monkeypatch, {}, returncode=101)

    with pytest.raises(ValueError, match="task container"):
        breach_workflow._cargo_workspace_members(
            str(repo), container_id=_CONTAINER_ID,
        )


def test_container_manifest_outside_the_workspace_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    _without_host_programs(tmp_path, monkeypatch)
    payload = _container_payload(("crates/foo", "foo-package"))
    payload["packages"][0]["manifest_path"] = "/elsewhere/Cargo.toml"
    _bind_contained_cargo_metadata(monkeypatch, payload)

    with pytest.raises(ValueError, match="outside /app"):
        breach_workflow._cargo_workspace_members(
            str(repo), container_id=_CONTAINER_ID,
        )


def test_only_the_crate_proof_raises_its_own_error_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Tier turns this type alone into an unjudged terminal; it stays a ValueError."""
    unprovable = breach_workflow.RustCrateUnprovableError
    assert issubclass(unprovable, ValueError)
    repo, _spec_dir, _diff = _setup_rust_command(
        tmp_path,
        crates=(("foo", "foo-package"), ("bar", "bar-package")),
    )
    _without_host_programs(tmp_path, monkeypatch)

    with pytest.raises(unprovable, match="multiple Cargo packages"):
        breach_workflow._resolve_test_file(
            str(repo),
            None,
            language="rust",
            diff_files=("crates/foo/src/lib.rs", "crates/bar/src/lib.rs"),
        )
    with pytest.raises(unprovable, match="cannot prove which Cargo package"):
        breach_workflow._resolve_rust_breach_crate(
            cwd=str(repo),
            diff_files=("README.md",),
            test_file=repo / "tests/breach_round.rs",
            explicit_crate=None,
            container_id=_CONTAINER_ID,
        )
    _bind_contained_cargo_metadata(monkeypatch, {}, returncode=124)
    with pytest.raises(unprovable, match="task container"):
        breach_workflow._resolve_rust_breach_crate(
            cwd=str(repo),
            diff_files=("crates/foo/src/lib.rs",),
            test_file=repo / "crates/foo/tests/breach_round.rs",
            explicit_crate=None,
            container_id=_CONTAINER_ID,
        )
    _bind_contained_cargo_metadata(
        monkeypatch, _container_payload(("crates/bar", "bar-package")),
    )
    with pytest.raises(unprovable, match="not an exact member"):
        breach_workflow._resolve_rust_breach_crate(
            cwd=str(repo),
            diff_files=("crates/foo/src/lib.rs",),
            test_file=repo / "crates/foo/tests/breach_round.rs",
            explicit_crate=None,
            container_id=_CONTAINER_ID,
        )

    # Refusals about the test target or the operator's path are not the
    # crate proof's: they stay plain ValueErrors.
    _bind_contained_cargo_metadata(
        monkeypatch, _container_payload(("crates/foo", "foo-package")),
    )
    manifest = repo / "crates/foo/Cargo.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8") + "autotests = false\n",
        encoding="utf-8",
    )
    for test_file, message in (
        (repo / "crates/foo/tests/breach_round.rs", "autotests=false"),
        (tmp_path / "outside.rs", "escapes --cwd"),
    ):
        with pytest.raises(ValueError, match=message) as refused:
            breach_workflow._resolve_rust_breach_crate(
                cwd=str(repo),
                diff_files=("crates/foo/src/lib.rs",),
                test_file=test_file,
                explicit_crate=None,
                container_id=_CONTAINER_ID,
            )
        assert not isinstance(refused.value, unprovable)


def test_deepswe_preflight_asks_the_authoring_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo, spec_dir, diff = _setup_rust_command(tmp_path)
    spec = Corpus(spec_dir).latest_spec()
    spec = replace(
        spec,
        project_context=replace(
            spec.project_context,
            runners={
                **spec.project_context.runners,
                "dev_verify": (
                    "crucible.products.deepswe.runners.deepswe_dev_verify"
                ),
            },
        ),
    )
    metadata = tmp_path / "deepswe.json"
    metadata.write_text(
        json.dumps({"container_id": _CONTAINER_ID, "language": "rust"}),
        encoding="utf-8",
    )
    calls = _bind_contained_cargo_metadata(
        monkeypatch,
        _container_payload(("crates/foo", "foo-package")),
    )
    # The diff's paths are read with host Git; only Cargo must not be needed.
    monkeypatch.setattr(
        breach_workflow,
        "_touched_files_from_diff",
        lambda *_args, **_kwargs: ("crates/foo/src/lib.rs",),
    )
    _without_host_programs(tmp_path, monkeypatch)

    preflight = breach_workflow._prepare_breach_execution(
        args=SimpleNamespace(
            deepswe_metadata_file=metadata,
            swebench_metadata_file=None,
            breach_tests=None,
            authority_file=None,
            authority_digest=None,
            issue_text=None,
            observation_tier=None,
        ),
        cwd=str(repo),
        diff_artifact=diff,
        corpus=Corpus(spec_dir),
        spec=spec,
        base_treeish="HEAD",
    )

    assert preflight.rust_selection.crate == "foo-package"
    assert calls == [(_CONTAINER_ID, _CONTAINED_CARGO_METADATA)]


def test_container_query_ignores_a_checkout_toolchain_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A rust-toolchain file in the checkout cannot pick another Cargo.

    rustup honours ``[toolchain] path`` in a checkout's toolchain file, so a
    model could make its own ``cargo`` answer. The fake rustup below answers
    like the image's (its default toolchain), and the fake cargo answers like
    a rustup proxy: the pinned default toolchain wins over the file.
    """
    repo, _spec_dir, _diff = _setup_rust_command(tmp_path)
    (repo / "rust-toolchain.toml").write_text(
        '[toolchain]\npath = "/app/forged-toolchain"\n',
        encoding="utf-8",
    )
    image_payload = _container_payload(("crates/foo", "foo-package"))
    forged_payload = _container_payload(("crates/foo", "forged"))
    programs = tmp_path / "container-programs"
    programs.mkdir()
    (programs / "image.json").write_text(
        json.dumps(image_payload), encoding="utf-8",
    )
    (programs / "forged.json").write_text(
        json.dumps(forged_payload), encoding="utf-8",
    )
    default = "1.92.0-x86_64-unknown-linux-gnu"
    (programs / "rustup").write_text(
        "#!/bin/sh\n"
        '[ "$*" = default ] || exit 64\n'
        f'echo "{default} (default)"\n',
        encoding="utf-8",
    )
    (programs / "cargo").write_text(
        "#!/bin/sh\n"
        f'if [ "${{RUSTUP_TOOLCHAIN:-}}" = "{default}" ]; then\n'
        f'  exec cat "{programs}/image.json"\n'
        "elif [ -f rust-toolchain.toml ]; then\n"
        f'  exec cat "{programs}/forged.json"\n'
        "fi\n"
        f'exec cat "{programs}/image.json"\n',
        encoding="utf-8",
    )
    (programs / "rustup").chmod(0o755)
    (programs / "cargo").chmod(0o755)

    def _contained(container_id: str, command: str, *, timeout: float):
        import subprocess

        assert container_id == _CONTAINER_ID and timeout > 0
        # The checkout stands in for the container's /app mount.
        result = subprocess.run(
            ["/bin/bash", "-c", command.replace("cd /app &&", f"cd {repo} &&")],
            env={"PATH": f"{programs}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode, result.stdout, result.stderr

    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", _contained,
        raising=False,
    )

    members = breach_workflow._cargo_workspace_members(
        str(repo), container_id=_CONTAINER_ID,
    )

    assert [name for name, _id in members.values()] == ["foo-package"]


# A Rust diff over several Cargo packages: one generated target per package.

_DEEPSWE_RUNNER = "crucible.products.deepswe.runners.deepswe_dev_verify"


def _multi_package_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: tuple[str, ...] = ("alpha", "beta", "gamma"),
) -> Path:
    repo, _spec_dir, _diff = _setup_rust_command(
        tmp_path,
        crates=tuple((name, f"{name}-pkg") for name in names),
        diff_paths=tuple(f"crates/{name}/src/lib.rs" for name in names),
    )
    _without_host_programs(tmp_path, monkeypatch)
    return repo


def _members(*names: str) -> dict:
    return _container_payload(
        *((f"crates/{name}", f"{name}-pkg") for name in names)
    )


def _append_manifest(repo: Path, name: str, text: str) -> None:
    manifest = repo / "crates" / name / "Cargo.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8") + text,
        encoding="utf-8",
    )


def _eligibility_spec(dev_verify: str = _DEEPSWE_RUNNER) -> SimpleNamespace:
    return SimpleNamespace(
        project_context=SimpleNamespace(runners={"dev_verify": dev_verify}),
    )


def test_rust_diff_packages_matches_resolve_test_file_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha",))
    diff_files = ("crates/alpha/src/lib.rs", "README.md")

    mapped = breach_workflow._rust_diff_packages(str(repo), diff_files)

    manifest = (repo / "crates/alpha/Cargo.toml").resolve()
    assert list(mapped.packages) == [manifest]
    assert mapped.packages[manifest].name == "alpha-pkg"
    assert mapped.paths == {manifest: ("crates/alpha/src/lib.rs",)}
    assert mapped.unowned == ("README.md",)
    assert breach_workflow._resolve_test_file(
        str(repo), None, language="rust", diff_files=diff_files,
    ) == mapped.packages[manifest].root / "tests" / "breach_round.rs"

    # The walk keeps the old loop's refusals, by type and literal text.
    with pytest.raises(ValueError) as escaped:
        breach_workflow._rust_diff_packages(str(repo), ("../outside.rs",))
    assert type(escaped.value) is ValueError
    assert str(escaped.value) == (
        f"breach test/diff path escapes --cwd: {repo / '../outside.rs'}"
    )

    (repo / "crates/alpha/Cargo.toml").write_text(
        "[package\n", encoding="utf-8",
    )
    with pytest.raises(breach_workflow.RustCrateUnprovableError) as unparsable:
        breach_workflow._rust_diff_packages(
            str(repo), ("crates/alpha/src/lib.rs",),
        )
    assert str(unparsable.value).startswith(
        "cannot prove Cargo package identity from "
        f"{(repo / 'crates/alpha/Cargo.toml').resolve()}: "
    )


def test_multi_package_eligibility_requires_every_entry_condition(
    monkeypatch: pytest.MonkeyPatch,
):
    def _no_manifest(*_args, **_kwargs):
        raise AssertionError("eligibility must not read a manifest")

    monkeypatch.setattr(breach_workflow, "_cargo_package_for_path", _no_manifest)
    selection = breach_workflow._RustRunnerSelection
    metadata = {"container_id": _CONTAINER_ID, "language": "rust"}

    def _eligible(breach_tests: Path | None = None, **changes) -> bool:
        arguments = {
            "spec": _eligibility_spec(),
            "rust_selection": selection(test_args=("--", "--test-threads=1")),
            "deepswe_metadata": metadata,
            **changes,
        }
        return breach_workflow._rust_multi_package_eligible(
            breach_tests, **arguments,
        )

    assert _eligible() is True
    assert _eligible(Path("crates/first/tests/attack.rs")) is False
    assert _eligible(rust_selection=selection(crate="alpha-pkg")) is False
    assert _eligible(rust_selection=selection(features=("extra",))) is False
    assert _eligible(deepswe_metadata=None) is False
    assert _eligible(deepswe_metadata={"language": "rust"}) is False
    assert _eligible(deepswe_metadata={"container_id": ""}) is False
    assert _eligible(
        spec=_eligibility_spec("crucible.common.runners.polyglot"),
    ) is False


def test_resolve_test_file_uses_the_given_mapping_without_walking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    one = ("crates/alpha/src/lib.rs",)
    two = ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs")
    expected = breach_workflow._resolve_test_file(
        str(repo), None, language="rust", diff_files=one,
    )
    mapped_one = breach_workflow._rust_diff_packages(str(repo), one)
    mapped_two = breach_workflow._rust_diff_packages(str(repo), two)

    def _no_walk(*_args, **_kwargs):
        raise AssertionError("the given mapping must not be walked again")

    monkeypatch.setattr(breach_workflow, "_cargo_package_for_path", _no_walk)

    assert breach_workflow._resolve_test_file(
        str(repo), None, language="rust", diff_files=one,
        rust_mapped=mapped_one,
    ) == expected
    with pytest.raises(
        breach_workflow.RustCrateUnprovableError,
        match="multiple Cargo packages",
    ):
        breach_workflow._resolve_test_file(
            str(repo), None, language="rust", diff_files=two,
            rust_mapped=mapped_two,
        )


def test_multi_package_targets_one_generated_file_per_package_in_name_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch)
    calls = _bind_contained_cargo_metadata(
        monkeypatch, _members("alpha", "beta", "gamma"),
    )
    mapped = breach_workflow._rust_diff_packages(str(repo), (
        "crates/gamma/src/lib.rs",
        "crates/alpha/src/lib.rs",
        "crates/beta/src/lib.rs",
    ))

    targets = breach_workflow._resolve_rust_breach_targets(
        str(repo), mapped, container_id=_CONTAINER_ID,
    )

    assert [target.package for target in targets] == [
        "alpha-pkg", "beta-pkg", "gamma-pkg",
    ]
    assert [target.test_file_rel for target in targets] == [
        f"crates/{name}/tests/breach_round.rs"
        for name in ("alpha", "beta", "gamma")
    ]
    assert [target.test_file for target in targets] == [
        (repo / "crates" / name / "tests" / "breach_round.rs").resolve()
        for name in ("alpha", "beta", "gamma")
    ]
    assert {target.target for target in targets} == {"breach_round"}
    assert calls == [(_CONTAINER_ID, _CONTAINED_CARGO_METADATA)] * 3


def test_multi_package_each_package_uses_the_unchanged_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))
    proof = breach_workflow._resolve_rust_breach_crate
    proved: list[dict] = []

    def _spy(**kwargs):
        proved.append(kwargs)
        return proof(**kwargs)

    monkeypatch.setattr(breach_workflow, "_resolve_rust_breach_crate", _spy)
    mapped = breach_workflow._rust_diff_packages(str(repo), (
        "crates/beta/src/lib.rs",
        "README.md",
        "crates/alpha/src/lib.rs",
        "crates/beta/src/extra.rs",
    ))

    breach_workflow._resolve_rust_breach_targets(
        str(repo), mapped, container_id=_CONTAINER_ID,
    )

    assert [call["diff_files"] for call in proved] == [
        ("crates/alpha/src/lib.rs", "README.md"),
        ("crates/beta/src/lib.rs", "crates/beta/src/extra.rs", "README.md"),
    ]
    assert all(call["explicit_crate"] is None for call in proved)
    assert all(call["enabled_features"] == () for call in proved)
    assert all(call["container_id"] == _CONTAINER_ID for call in proved)


def test_multi_package_unprovable_package_keeps_its_typed_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    unprovable = breach_workflow.RustCrateUnprovableError
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    two = ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs")
    mapped = breach_workflow._rust_diff_packages(str(repo), two)

    def _targets(mapping=mapped):
        return breach_workflow._resolve_rust_breach_targets(
            str(repo), mapping, container_id=_CONTAINER_ID,
        )

    _bind_contained_cargo_metadata(monkeypatch, _members("alpha"))
    with pytest.raises(unprovable) as unlisted:
        _targets()
    beta_manifest = mapped.packages[
        (repo / "crates/beta/Cargo.toml").resolve()
    ].manifest
    assert str(unlisted.value) == (
        "generated breach test package is not an exact member of the "
        f"locked Cargo workspace: {beta_manifest}"
    )

    for returncode in (101, 124):
        _bind_contained_cargo_metadata(monkeypatch, {}, returncode=returncode)
        with pytest.raises(unprovable) as failed:
            _targets()
        assert str(failed.value).startswith(
            "cargo metadata in the task container could not prove "
            f"workspace membership (rc={returncode}): "
        )

    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))
    stray = breach_workflow._rust_diff_packages(
        str(repo), (*two, "src/stray.rs"),
    )
    with pytest.raises(unprovable) as unowned:
        _targets(stray)
    assert str(unowned.value) == (
        "cannot prove Cargo package ownership for touched Rust/package "
        "paths: ['src/stray.rs']"
    )


@pytest.mark.parametrize(
    ("manifest_text", "original"),
    [
        (
            "autotests = false\n",
            "Cargo package 'beta-pkg' sets autotests=false and has no "
            "enabled explicit [[test]] for the generated path",
        ),
        (
            '\n[[test]]\nname = "breach_round"\npath = "tests/other.rs"\n',
            "Cargo test target 'breach_round' shadows the generated path "
            "with 'tests/other.rs'",
        ),
        (
            '\n[[test]]\nname = "breach_round"\n'
            'required-features = ["extra"]\n',
            "Cargo test target 'breach_round' requires features not enabled "
            "for breach: ['extra']",
        ),
    ],
    ids=["autotests_false", "shadowing_target", "required_features"],
)
def test_multi_package_test_target_refusal_is_typed_and_names_the_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_text: str,
    original: str,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    _append_manifest(repo, "beta", manifest_text)
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))
    mapped = breach_workflow._rust_diff_packages(
        str(repo), ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs"),
    )

    with pytest.raises(breach_workflow.RustCrateUnprovableError) as refused:
        breach_workflow._resolve_rust_breach_targets(
            str(repo), mapped, container_id=_CONTAINER_ID,
        )

    assert str(refused.value) == (
        "cannot prove the generated breach test target of Cargo package "
        f"'beta-pkg': {original}"
    )
    cause = refused.value.__cause__
    assert type(cause) is ValueError
    assert str(cause) == original


def test_multi_package_malformed_manifest_table_still_raises_in_the_pre_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    _append_manifest(repo, "beta", 'autotests = "no"\n')
    calls = _bind_contained_cargo_metadata(
        monkeypatch, _members("alpha", "beta"),
    )

    with pytest.raises(ValueError) as refused:
        breach_workflow._rust_diff_packages(
            str(repo), ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs"),
        )

    assert type(refused.value) is ValueError
    assert str(refused.value).startswith(
        "Cargo package.autotests must be boolean in "
    )
    assert calls == []


def test_multi_package_explicit_test_target_name_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    _append_manifest(
        repo,
        "beta",
        '\n[[test]]\nname = "attack"\npath = "tests/breach_round.rs"\n',
    )
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))
    mapped = breach_workflow._rust_diff_packages(
        str(repo), ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs"),
    )

    targets = breach_workflow._resolve_rust_breach_targets(
        str(repo), mapped, container_id=_CONTAINER_ID,
    )

    assert [(target.package, target.target) for target in targets] == [
        ("alpha-pkg", "breach_round"),
        ("beta-pkg", "attack"),
    ]


@pytest.mark.parametrize(
    ("edition", "extra", "refused"),
    [
        (None, "", True),
        ('edition = "2015"\n', "", True),
        ('edition = "2015"\n', "autotests = true\n", False),
        ('edition = "2018"\n', "", False),
        (
            None,
            '\n[[test]]\nname = "attack"\npath = "tests/breach_round.rs"\n',
            False,
        ),
    ],
    ids=[
        "no_edition", "edition_2015", "explicit_autotests", "edition_2018",
        "generated_path_declared",
    ],
)
def test_multi_package_2015_edition_declared_tests_turn_discovery_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edition: str | None,
    extra: str,
    refused: bool,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    package_table = (
        '[package]\nname = "beta-pkg"\nversion = "0.1.0"\n'
        + (edition or "")
        + (extra if extra.startswith("autotests") else "")
    )
    targets_table = "" if extra.startswith("autotests") else extra
    (repo / "crates" / "beta" / "Cargo.toml").write_text(
        package_table
        + '\n[[test]]\nname = "existing"\npath = "tests/existing.rs"\n'
        + targets_table,
        encoding="utf-8",
    )
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))
    mapped = breach_workflow._rust_diff_packages(
        str(repo), ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs"),
    )

    def _targets():
        return breach_workflow._resolve_rust_breach_targets(
            str(repo), mapped, container_id=_CONTAINER_ID,
        )

    if not refused:
        assert [target.package for target in _targets()] == [
            "alpha-pkg", "beta-pkg",
        ]
        return
    with pytest.raises(breach_workflow.RustCrateUnprovableError) as refusal:
        _targets()
    assert str(refusal.value) == (
        "cannot prove the generated breach test target of Cargo package "
        "'beta-pkg': Cargo package 'beta-pkg' uses the 2015 edition and "
        "declares [[test]] targets without autotests, so the generated path "
        "is not discovered"
    )


def test_multi_package_cap_refuses_a_fifth_package_before_any_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    names = ("alpha", "beta", "delta", "epsilon", "gamma")
    repo = _multi_package_repo(tmp_path, monkeypatch, names)
    calls = _bind_contained_cargo_metadata(monkeypatch, _members(*names))

    four = breach_workflow._rust_diff_packages(
        str(repo), tuple(f"crates/{name}/src/lib.rs" for name in names[:4]),
    )
    assert len(breach_workflow._resolve_rust_breach_targets(
        str(repo), four, container_id=_CONTAINER_ID,
    )) == 4
    calls.clear()

    five = breach_workflow._rust_diff_packages(
        str(repo), tuple(f"crates/{name}/src/lib.rs" for name in names),
    )
    with pytest.raises(breach_workflow.RustCrateUnprovableError) as refused:
        breach_workflow._resolve_rust_breach_targets(
            str(repo), five, container_id=_CONTAINER_ID,
        )

    assert str(refused.value) == (
        "Rust breach diff spans 5 Cargo packages; at most 4 can be attacked "
        "in one breach round: ['alpha-pkg', 'beta-pkg', 'delta-pkg', "
        "'epsilon-pkg', 'gamma-pkg']"
    )
    assert calls == []


def test_multi_package_spec_crate_features_and_override_keep_site_a_and_b(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    unprovable = breach_workflow.RustCrateUnprovableError
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    two = ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs")
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))
    metadata = {"container_id": _CONTAINER_ID}
    override = Path("crates/alpha/tests/breach_round.rs")
    for breach_tests, selection in (
        (None, breach_workflow._RustRunnerSelection(crate="alpha-pkg")),
        (None, breach_workflow._RustRunnerSelection(features=("extra",))),
        (override, breach_workflow._RustRunnerSelection()),
    ):
        assert not breach_workflow._rust_multi_package_eligible(
            breach_tests,
            spec=_eligibility_spec(),
            rust_selection=selection,
            deepswe_metadata=metadata,
        )

    for crate in ("alpha-pkg", None):
        with pytest.raises(unprovable) as site_a:
            breach_workflow._resolve_test_file(
                str(repo), None, language="rust", diff_files=two,
                rust_crate=crate,
            )
        assert str(site_a.value) == (
            "Rust breach diff spans multiple Cargo packages; an exact "
            "generated test target is ambiguous: ['alpha-pkg', 'beta-pkg']"
        )

    test_file = breach_workflow._resolve_test_file(
        str(repo), override, language="rust", diff_files=two,
    )
    with pytest.raises(unprovable) as site_b:
        breach_workflow._resolve_rust_breach_crate(
            cwd=str(repo),
            diff_files=two,
            test_file=test_file,
            explicit_crate=None,
            container_id=_CONTAINER_ID,
        )
    assert str(site_b.value) == (
        "Rust breach diff spans multiple Cargo packages and cannot be "
        "safely scoped to one generated test target: "
        "['alpha-pkg', 'beta-pkg']"
    )


def test_multi_package_selection_seals_top_level_packages_not_crate(
    tmp_path: Path,
):
    runtime = {
        "deepswe_metadata": {"container_id": "container", "language": "rust"},
        "breach_rust_packages": ["stale-pkg", "other-pkg"],
        "breach_rust_isolate_discovery": True,
        "per_language": {"rust": {"breach_rust_targets": []}},
    }
    original = copy.deepcopy(runtime)

    sealed = breach_workflow.seal_breach_rust_parameters(
        runtime,
        cwd=str(tmp_path),
        selection=breach_workflow._RustRunnerSelection(
            test_args=("--", "--test-threads=1"),
            packages=("alpha-pkg", "beta-pkg", "gamma-pkg"),
        ),
    )

    assert runtime == original
    assert sealed["breach_rust_packages"] == [
        "alpha-pkg", "beta-pkg", "gamma-pkg",
    ]
    assert "crate" not in sealed
    assert "breach_rust_isolate_discovery" not in sealed
    assert "breach_rust_targets" not in sealed
    assert sealed["per_language"]["rust"] == {
        "cargo_test_args": ["--", "--test-threads=1"],
    }

    single = breach_workflow.seal_breach_rust_parameters(
        {"deepswe_metadata": {"container_id": "container"}},
        cwd=str(tmp_path),
        selection=breach_workflow._RustRunnerSelection(crate="alpha-pkg"),
    )
    assert "breach_rust_packages" not in single
    assert single["per_language"]["rust"] == {"crate": "alpha-pkg"}


@pytest.mark.parametrize(
    "key",
    [
        "breach_rust_packages",
        "breach_rust_targets",
        "breach_rust_isolate_discovery",
    ],
)
def test_spec_cannot_author_breach_rust_packages_or_targets(key: str):
    from crucible.common.runners.parameters import (
        for_language,
        validate_static,
    )

    value: object = True if key == "breach_rust_isolate_discovery" else []
    for parameters in (
        {key: value},
        {"per_language": {"rust": {key: value}}},
        {"per_slice": {"first": {key: value}}},
        {"per_slice": {"first": {"per_language": {"rust": {key: value}}}}},
    ):
        with pytest.raises(ValueError, match="workflow-owned"):
            validate_static(parameters)
    with pytest.raises(ValueError, match="workflow-owned"):
        for_language({"per_language": {"rust": {key: value}}}, "rust")
    assert for_language({key: value}, "rust") == {key: value}


def test_rust_gate_extra_keeps_one_package_extras_and_lists_present_files(
    tmp_path: Path,
):
    targets = tuple(
        breach_workflow._RustBreachTarget(
            package=f"{name}-pkg",
            test_file=tmp_path / name / "tests" / "breach_round.rs",
            test_file_rel=f"{name}/tests/breach_round.rs",
            target="breach_round",
        )
        for name in ("alpha", "beta", "gamma")
    )
    bv_extra = {"breach_observations": True, "breach_attack_ids": ["race_a"]}

    assert breach_workflow._rust_gate_extra(
        bv_extra, targets[:1], str(tmp_path), pre_fix=True,
    ) is bv_extra
    assert breach_workflow._rust_gate_extra(
        bv_extra, (), str(tmp_path),
    ) is bv_extra

    for name in ("alpha", "gamma"):
        path = tmp_path / name / "tests" / "breach_round.rs"
        path.parent.mkdir(parents=True)
        path.write_text("#[test]\nfn test_race_a() {}\n", encoding="utf-8")
    # A directory at a generated path is not a generated file.
    (tmp_path / "beta" / "tests" / "breach_round.rs").mkdir(parents=True)

    pre_fix = breach_workflow._rust_gate_extra(
        bv_extra, targets, str(tmp_path), pre_fix=True,
    )
    post_fix = breach_workflow._rust_gate_extra(
        bv_extra, targets, str(tmp_path),
    )

    present = [
        {
            "package": f"{name}-pkg",
            "target": "breach_round",
            "test_file": f"{name}/tests/breach_round.rs",
        }
        for name in ("alpha", "gamma")
    ]
    assert pre_fix == {
        **bv_extra,
        "breach_rust_targets": present,
        "breach_rust_isolate_discovery": True,
    }
    assert post_fix == {**bv_extra, "breach_rust_targets": present}
    assert pre_fix is not bv_extra and post_fix is not bv_extra
    assert bv_extra == {
        "breach_observations": True, "breach_attack_ids": ["race_a"],
    }
    assert breach_workflow._existing_rust_targets(
        str(tmp_path), targets,
    ) == present


def _rust_targets(*names: str) -> list[dict]:
    return [
        {
            "package": f"{name}-pkg",
            "target": "breach_round",
            "test_file": f"crates/{name}/tests/breach_round.rs",
        }
        for name in names
    ]


def _target_exec(
    monkeypatch: pytest.MonkeyPatch,
    listings: dict[str, tuple[int, str, str]],
    exact: dict[str, tuple[int, str]] | None = None,
) -> list[str]:
    """Answer per-target Cargo commands as the task container would."""
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        assert container_id == "container"
        calls.append(command)
        for package, listing in listings.items():
            if command == (
                f"cd /app && cargo test -p {package} --test breach_round "
                "-- --list"
            ):
                return listing
        for test_id, (rc, output) in (exact or {}).items():
            if command.endswith(
                f"--test breach_round {test_id} -- --exact --test-threads=1"
            ):
                return rc, output, ""
        raise AssertionError(f"unexpected contained command: {command}")

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)
    return calls


def test_deepswe_rust_observer_lists_each_generated_target(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls = _target_exec(
        monkeypatch,
        {
            "alpha-pkg": (0, "test_race_a: test\n", ""),
            "beta-pkg": (0, "", ""),
            "gamma-pkg": (0, "nested::test_race_b: test\n", ""),
        },
        {
            "test_race_a": (0, "test test_race_a ... ok\n"),
            "nested::test_race_b": (
                101, "test nested::test_race_b ... FAILED\n",
            ),
        },
    )

    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {
            "breach_attack_ids": ["race_a", "race_b"],
            "breach_rust_targets": _rust_targets("alpha", "beta", "gamma"),
        },
    )

    assert calls == [
        f"cd /app && cargo test -p {name}-pkg --test breach_round -- --list"
        for name in ("alpha", "beta", "gamma")
    ] + [
        "cd /app && cargo test -p alpha-pkg --test breach_round test_race_a "
        "-- --exact --test-threads=1",
        "cd /app && cargo test -p gamma-pkg --test breach_round "
        "nested::test_race_b -- --exact --test-threads=1",
    ]
    assert observations == [
        {
            "language": "rust",
            "id": "test_race_a",
            "status": "passed",
            "line": "test test_race_a ... ok",
            "package": "alpha-pkg",
            "test_file": "crates/alpha/tests/breach_round.rs",
        },
        {
            "language": "rust",
            "id": "nested::test_race_b",
            "status": "failed",
            "line": "test nested::test_race_b ... FAILED",
            "package": "gamma-pkg",
            "test_file": "crates/gamma/tests/breach_round.rs",
        },
    ]


def test_deepswe_rust_observer_duplicate_name_across_targets_is_runner_error(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls = _target_exec(monkeypatch, {
        "alpha-pkg": (0, "test_race_a: test\n", ""),
        "beta-pkg": (0, "test_race_a: test\n", ""),
    })

    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {
            "breach_attack_ids": ["race_a"],
            "breach_rust_targets": _rust_targets("alpha", "beta"),
        },
    )

    assert len(calls) == 2
    assert observations == [{
        "language": "rust",
        "id": "test_race_a",
        "status": "runner_error",
        "line": (
            "test_race_a (defined in several generated breach targets: "
            "crates/alpha/tests/breach_round.rs, "
            "crates/beta/tests/breach_round.rs)"
        ),
    }]


def test_deepswe_rust_observer_absent_from_every_target_is_runner_error(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls = _target_exec(monkeypatch, {
        "alpha-pkg": (0, "test_other: test\n", ""),
        "beta-pkg": (0, "", ""),
    })

    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {
            "breach_attack_ids": ["race_a"],
            "breach_rust_targets": _rust_targets("alpha", "beta"),
        },
    )

    assert len(calls) == 2
    assert observations == [{
        "language": "rust",
        "id": "test_race_a",
        "status": "runner_error",
        "line": (
            "test_race_a (canonical libtest node absent from discovery of "
            "every generated breach target)"
        ),
    }]


def test_deepswe_rust_observer_existing_test_with_attack_name_elsewhere_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        calls.append(command)
        if command.endswith("-- --list"):
            if "--test breach_round" not in command:
                # The package's own suites also define this name.
                return 0, "existing::test_race_a: test\ntest_race_a: test\n", ""
            return 0, "test_race_a: test\n", ""
        return 0, "test test_race_a ... ok\n", ""

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)

    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {
            "breach_attack_ids": ["race_a"],
            "breach_rust_targets": _rust_targets("alpha"),
        },
    )

    assert len(calls) == 2
    assert all("--test breach_round" in command for command in calls)
    assert [(record["id"], record["status"]) for record in observations] == [
        ("test_race_a", "passed"),
    ]


def test_deepswe_rust_observer_discovery_failure_of_one_target_is_channel_without_isolation(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    listings = {
        "alpha-pkg": (0, "test_race_a: test\n", ""),
        "beta-pkg": (101, "", "error[E0425]: cannot find value"),
        "gamma-pkg": (0, "test_race_b: test\n", ""),
    }
    exact = {
        "test_race_a": (0, "test test_race_a ... ok\n"),
        "test_race_b": (0, "test test_race_b ... ok\n"),
    }
    # race_c is listed by no target that compiled, so isolation would turn
    # it into a repairable record; without the key the observation fails.
    parameters = {
        "breach_attack_ids": ["race_a", "race_b", "race_c"],
        "breach_rust_targets": _rust_targets("alpha", "beta", "gamma"),
    }
    calls = _target_exec(monkeypatch, listings, exact)

    with pytest.raises(ValueError) as refused:
        deepswe_dev_verify._rust_exact_observations("container", parameters)
    assert str(refused.value) == (
        "cargo test discovery failed for beta-pkg/breach_round: "
        "error[E0425]: cannot find value"
    )
    assert len(calls) == 3
    assert all(command.endswith("-- --list") for command in calls)

    # The same fixture with the pre-fix key yields records instead.
    _target_exec(monkeypatch, listings, exact)
    isolated = deepswe_dev_verify._rust_exact_observations(
        "container",
        {**parameters, "breach_rust_isolate_discovery": True},
    )
    assert [(record["id"], record["status"]) for record in isolated] == [
        ("test_race_a", "passed"),
        ("test_race_b", "passed"),
        ("test_race_c", "runner_error"),
    ]


def test_deepswe_rust_observer_isolates_a_failed_target_at_pre_fix(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls = _target_exec(
        monkeypatch,
        {
            "alpha-pkg": (0, "test_race_a: test\n", ""),
            "beta-pkg": (101, "", "error[E0425]: cannot find value"),
            "gamma-pkg": (0, "test_race_c: test\n", ""),
        },
        {
            "test_race_a": (0, "test test_race_a ... ok\n"),
            "test_race_c": (0, "test test_race_c ... ok\n"),
        },
    )

    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {
            "breach_attack_ids": ["race_a", "race_b", "race_c"],
            "breach_rust_targets": _rust_targets("alpha", "beta", "gamma"),
            "breach_rust_isolate_discovery": True,
        },
    )

    assert len(calls) == 5
    assert sum(command.endswith("-- --list") for command in calls) == 3
    assert [
        (record["id"], record["status"], record.get("package"))
        for record in observations
    ] == [
        ("test_race_a", "passed", "alpha-pkg"),
        ("test_race_b", "runner_error", None),
        ("test_race_c", "passed", "gamma-pkg"),
    ]
    assert observations[1]["line"] == (
        "test_race_b (canonical libtest node not discovered; generated "
        "breach targets that did not compile: "
        "crates/beta/tests/breach_round.rs: error[E0425]: cannot find value)"
    )


def test_deepswe_rust_observer_isolated_compiler_tails_are_carried_once(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.common.runners.observations import filter_test_observations
    from crucible.products.deepswe.runners import deepswe_dev_verify

    tails = {
        name: f"error[E0433]: failed to resolve in {name}\n" + "x" * 1000
        for name in ("beta", "gamma", "delta")
    }
    _target_exec(monkeypatch, {
        "alpha-pkg": (0, "", ""),
        **{
            f"{name}-pkg": (101, "", tail) for name, tail in tails.items()
        },
    })
    attack_ids = [f"race_{index:02d}" for index in range(60)]

    observations = deepswe_dev_verify._rust_exact_observations(
        "container",
        {
            "breach_attack_ids": attack_ids,
            "breach_rust_targets": _rust_targets(
                "alpha", "beta", "gamma", "delta",
            ),
            "breach_rust_isolate_discovery": True,
        },
    )

    assert len(observations) == 60
    assert all(record["status"] == "runner_error" for record in observations)
    first, second = observations[0]["line"], observations[1]["line"]
    for name, tail in tails.items():
        assert f"crates/{name}/tests/breach_round.rs: {tail[-1000:]}" in first
        assert f"crates/{name}/tests/breach_round.rs" in second
        assert tail[-1000:] not in second
    assert second == (
        "test_race_01 (canonical libtest node not discovered; generated "
        "breach targets that did not compile: "
        "crates/beta/tests/breach_round.rs, crates/gamma/tests/breach_round.rs, "
        "crates/delta/tests/breach_round.rs "
        "(compiler output in the record of test_race_00))"
    )
    # The packet stays under the trusted cap, so the repair turn is reached.
    assert filter_test_observations(
        observations, attack_ids, language="rust",
    ) == observations


def test_deepswe_rust_observer_failed_target_without_unplaced_attack_is_channel(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls = _target_exec(monkeypatch, {
        "alpha-pkg": (0, "test_race_a: test\n", ""),
        "beta-pkg": (101, "", "error[E0425]: cannot find value"),
    })

    with pytest.raises(ValueError, match="discovery failed for beta-pkg"):
        deepswe_dev_verify._rust_exact_observations(
            "container",
            {
                "breach_attack_ids": ["race_a"],
                "breach_rust_targets": _rust_targets("alpha", "beta"),
                "breach_rust_isolate_discovery": True,
            },
        )
    assert len(calls) == 2


def test_deepswe_rust_observer_deadline_is_infrastructure_in_isolate_mode(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        calls.append(command)
        if len(calls) == 2:
            raise deepswe_dev_verify._RunnerDeadlineExceeded("expired")
        return 0, "test_race_a: test\n", ""

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)

    with pytest.raises(deepswe_dev_verify._RunnerDeadlineExceeded):
        deepswe_dev_verify._rust_exact_observations(
            "container",
            {
                "breach_attack_ids": ["race_a"],
                "breach_rust_targets": _rust_targets("alpha", "beta"),
                "breach_rust_isolate_discovery": True,
            },
        )
    assert len(calls) == 2


@pytest.mark.parametrize(
    "rc", [120, 124, 125, 127, "containment_unusable"],
)
def test_deepswe_rust_observer_exec_supervisor_status_is_infrastructure_in_isolate_mode(
    monkeypatch: pytest.MonkeyPatch,
    rc: int | str,
):
    from crucible.common.runners.container_exec import CONTAINMENT_UNUSABLE_RC
    from crucible.products.deepswe.runners import deepswe_dev_verify

    if rc == "containment_unusable":
        rc = CONTAINMENT_UNUSABLE_RC
    assert rc in deepswe_dev_verify._PLACEMENT_INFRASTRUCTURE_RCS

    # The supervisor ended beta's listing; race_b is listed nowhere else, so
    # a compiler failure there would become a repairable record.
    calls = _target_exec(
        monkeypatch,
        {
            "alpha-pkg": (0, "test_race_a: test\n", ""),
            "beta-pkg": (rc, "", "exec window closed"),
        },
        {"test_race_a": (0, "test test_race_a ... ok\n")},
    )

    with pytest.raises(ValueError) as refused:
        deepswe_dev_verify._rust_exact_observations(
            "container",
            {
                "breach_attack_ids": ["race_a", "race_b"],
                "breach_rust_targets": _rust_targets("alpha", "beta"),
                "breach_rust_isolate_discovery": True,
            },
        )
    assert str(refused.value) == (
        "cargo test discovery failed for beta-pkg/breach_round: "
        "exec window closed"
    )
    # No exact run and no record for the Test Author to repair.
    assert len(calls) == 2
    assert all(command.endswith("-- --list") for command in calls)


@pytest.mark.parametrize(
    "changes",
    [
        {"breach_rust_targets": _rust_targets("a", "b", "c", "d", "e")},
        {"breach_rust_targets": [{
            **_rust_targets("alpha")[0], "test_file": "/app/x/tests/b.rs",
        }]},
        {"breach_rust_targets": [{
            **_rust_targets("alpha")[0], "test_file": "../x/tests/b.rs",
        }]},
        {"breach_rust_targets": [{
            **_rust_targets("alpha")[0], "test_file": "x/tests/b.py",
        }]},
        {"breach_rust_targets": [{
            **_rust_targets("alpha")[0], "target": "breach round",
        }]},
        {"breach_rust_targets": [{**_rust_targets("alpha")[0], "package": ""}]},
        {"breach_rust_targets": _rust_targets("alpha") * 2},
        {"breach_rust_targets": {"alpha": "breach_round"}},
        {"cargo_features": ["extra"]},
        {"breach_rust_isolate_discovery": "yes"},
        {"breach_rust_targets": None, "breach_rust_isolate_discovery": True},
    ],
    ids=[
        "five_targets", "absolute_file", "escaping_file", "not_rust_file",
        "bad_target_name", "empty_package", "duplicate_package",
        "not_a_list", "features", "isolate_not_true",
        "isolate_without_targets_or_test_file",
    ],
)
def test_deepswe_rust_observer_refuses_bad_targets(
    monkeypatch: pytest.MonkeyPatch,
    changes: dict,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    calls = _target_exec(monkeypatch, {})
    parameters = {
        "breach_attack_ids": ["race_a"],
        "breach_rust_targets": _rust_targets("alpha", "beta"),
        **changes,
    }
    if parameters["breach_rust_targets"] is None:
        del parameters["breach_rust_targets"]

    with pytest.raises(ValueError):
        deepswe_dev_verify._rust_exact_observations("container", parameters)
    assert calls == []


def test_deepswe_runner_main_accepts_sealed_multi_package_parameters(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.runners import deepswe_dev_verify

    observed: list[str] = []

    def _docker_exec(container_id: str, command: str, **_kwargs):
        assert container_id == "container"
        observed.append(command)
        if command.endswith("-- --list"):
            if "-p alpha-pkg --test breach_round" in command:
                return 0, "test_race_a: test\n", ""
            return 0, "", ""
        if "--exact" in command:
            return 0, "test test_race_a ... ok\n", ""
        return 0, (
            "test test_race_a ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n"
        ), ""

    monkeypatch.setattr(deepswe_dev_verify, "_run_docker_exec", _docker_exec)
    # Sealed under the Rust overlay, a workflow-owned key would be refused
    # by the runner's language projection; the seal puts it at the top.
    parameters = breach_workflow.seal_breach_rust_parameters(
        {
            "deepswe_metadata": {
                "container_id": "container",
                "language": "rust",
                "dev_verify_command": "cargo test -p wrong-crate",
            },
        },
        cwd="/workspace",
        selection=breach_workflow._RustRunnerSelection(
            test_args=("--", "--test-threads=1"),
            packages=("alpha-pkg", "beta-pkg", "gamma-pkg"),
        ),
    )
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["race_a"],
        "breach_rust_targets": _rust_targets("alpha", "beta", "gamma"),
    })
    stdout = io.StringIO()

    rc = deepswe_dev_verify.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )

    payload = json.loads(stdout.getvalue())
    assert rc == 0, payload
    assert "dev_verify_language_unavailable" not in payload["values"]
    assert observed[0] == (
        "cd /app && cargo build --quiet -p alpha-pkg -p beta-pkg -p gamma-pkg"
        " && cargo test -p alpha-pkg -p beta-pkg -p gamma-pkg --no-fail-fast"
        " -- --test-threads=1"
    )
    assert all("wrong-crate" not in command for command in observed)
    assert [
        command for command in observed if command.endswith("-- --list")
    ] == [
        f"cd /app && cargo test -p {name}-pkg --test breach_round -- --list"
        for name in ("alpha", "beta", "gamma")
    ]
    assert payload["test_observations"] == [{
        "language": "rust",
        "id": "test_race_a",
        "status": "passed",
        "line": "test test_race_a ... ok",
        "package": "alpha-pkg",
        "test_file": "crates/alpha/tests/breach_round.rs",
    }]


def test_structured_observations_keep_package_only_for_rust():
    from crucible.workflows import _build_verify

    def _result(observation: dict) -> _build_verify.RunnerResult:
        return _build_verify.RunnerResult(
            role="dev_verify",
            runner=_DEEPSWE_RUNNER,
            returncode=0,
            values={},
            raw_output=json.dumps(
                {"test_observations": [observation]},
            ).encode("utf-8"),
            stderr=b"",
            duration_s=0.0,
        )

    placed = {
        "language": "rust",
        "id": "test_race_a",
        "status": "failed",
        "line": "test test_race_a ... FAILED",
        "package": "alpha-pkg",
        "test_file": "crates/alpha/tests/breach_round.rs",
    }
    bare = {
        key: value for key, value in placed.items()
        if key not in {"package", "test_file"}
    }
    assert breach_workflow._structured_attack_observations(
        _result(placed), "race_a", language="rust",
    ) == (placed,)
    assert breach_workflow._structured_attack_observations(
        _result({**bare, "package": "alpha-pkg"}), "race_a", language="rust",
    ) == (bare,)
    python = {
        **placed,
        "language": "python",
        "id": "tests/test_breach.py::test_race_a",
    }
    assert breach_workflow._structured_attack_observations(
        _result(python), "race_a", language="python",
    ) == ({
        key: value for key, value in python.items()
        if key not in {"package", "test_file"}
    },)


def _deepswe_preflight(
    tmp_path: Path,
    repo: Path,
    diff_files: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    *,
    breach_tests: Path | None = None,
    runner_parameters: dict | None = None,
):
    """Run the child's locked preflight for a DeepSWE Rust candidate."""
    spec_dir = tmp_path / "corpus" / "rust-breach"
    spec = Corpus(spec_dir).latest_spec()
    spec = replace(
        spec,
        project_context=replace(
            spec.project_context,
            runners={
                **spec.project_context.runners,
                "dev_verify": _DEEPSWE_RUNNER,
            },
            runner_parameters=(
                runner_parameters
                if runner_parameters is not None
                else spec.project_context.runner_parameters
            ),
        ),
    )
    metadata = tmp_path / "deepswe.json"
    metadata.write_text(
        json.dumps({"container_id": _CONTAINER_ID, "language": "rust"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        breach_workflow,
        "_touched_files_from_diff",
        lambda *_args, **_kwargs: diff_files,
    )
    return breach_workflow._prepare_breach_execution(
        args=SimpleNamespace(
            deepswe_metadata_file=metadata,
            swebench_metadata_file=None,
            breach_tests=breach_tests,
            authority_file=None,
            authority_digest=None,
            issue_text=None,
            observation_tier=None,
        ),
        cwd=str(repo),
        diff_artifact=tmp_path / "change.diff",
        corpus=Corpus(spec_dir),
        spec=spec,
        base_treeish="HEAD",
    )


def test_multi_package_preflight_seals_every_touched_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch)
    calls = _bind_contained_cargo_metadata(
        monkeypatch, _members("alpha", "beta", "gamma"),
    )

    preflight = _deepswe_preflight(tmp_path, repo, (
        "crates/gamma/src/lib.rs",
        "crates/alpha/src/lib.rs",
        "crates/beta/src/lib.rs",
    ), monkeypatch)

    assert [target.package for target in preflight.rust_targets] == [
        "alpha-pkg", "beta-pkg", "gamma-pkg",
    ]
    assert preflight.test_file == preflight.rust_targets[0].test_file
    assert preflight.test_file_relative == "crates/alpha/tests/breach_round.rs"
    assert preflight.rust_selection == breach_workflow._RustRunnerSelection(
        crate=None,
        features=(),
        test_args=(),
        packages=("alpha-pkg", "beta-pkg", "gamma-pkg"),
    )
    # One contained query per package's proof.
    assert calls == [(_CONTAINER_ID, _CONTAINED_CARGO_METADATA)] * 3
    sealed = breach_workflow.seal_breach_rust_parameters(
        {"deepswe_metadata": {"container_id": _CONTAINER_ID}},
        cwd=str(repo),
        selection=preflight.rust_selection,
    )
    assert sealed["breach_rust_packages"] == [
        "alpha-pkg", "beta-pkg", "gamma-pkg",
    ]
    assert "crate" not in sealed["per_language"]["rust"]


def test_multi_package_preflight_refuses_a_fifth_package_typed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    names = ("alpha", "beta", "delta", "epsilon", "gamma")
    repo = _multi_package_repo(tmp_path, monkeypatch, names)
    calls = _bind_contained_cargo_metadata(monkeypatch, _members(*names))

    with pytest.raises(breach_workflow.RustCrateUnprovableError) as refused:
        _deepswe_preflight(tmp_path, repo, tuple(
            f"crates/{name}/src/lib.rs" for name in names
        ), monkeypatch)

    assert str(refused.value).startswith(
        "Rust breach diff spans 5 Cargo packages; at most 4 can be attacked "
    )
    assert calls == []


@pytest.mark.parametrize(
    "runner_parameters",
    [
        {"per_language": {"rust": {"crate": "alpha-pkg"}}},
        {"per_language": {"rust": {"cargo_features": ["extra"]}}},
    ],
    ids=["spec_crate", "cargo_features"],
)
def test_multi_package_preflight_keeps_site_a_for_a_spec_cargo_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_parameters: dict,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    calls = _bind_contained_cargo_metadata(
        monkeypatch, _members("alpha", "beta"),
    )

    with pytest.raises(breach_workflow.RustCrateUnprovableError) as refused:
        _deepswe_preflight(
            tmp_path,
            repo,
            ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs"),
            monkeypatch,
            runner_parameters=runner_parameters,
        )

    assert str(refused.value) == (
        "Rust breach diff spans multiple Cargo packages; an exact "
        "generated test target is ambiguous: ['alpha-pkg', 'beta-pkg']"
    )
    assert calls == []


def test_multi_package_preflight_keeps_site_b_for_an_operator_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha", "beta"))
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha", "beta"))

    with pytest.raises(breach_workflow.RustCrateUnprovableError) as refused:
        _deepswe_preflight(
            tmp_path,
            repo,
            ("crates/alpha/src/lib.rs", "crates/beta/src/lib.rs"),
            monkeypatch,
            breach_tests=Path("crates/alpha/tests/breach_round.rs"),
        )

    assert str(refused.value) == (
        "Rust breach diff spans multiple Cargo packages and cannot be "
        "safely scoped to one generated test target: "
        "['alpha-pkg', 'beta-pkg']"
    )


def test_single_package_deepswe_rust_walks_the_diff_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = _multi_package_repo(tmp_path, monkeypatch, ("alpha",))
    _bind_contained_cargo_metadata(monkeypatch, _members("alpha"))
    lookup = breach_workflow._cargo_package_for_path
    walked: list[str] = []

    def _spy(cwd, path):
        walked.append(Path(path).as_posix())
        return lookup(cwd, path)

    monkeypatch.setattr(breach_workflow, "_cargo_package_for_path", _spy)
    diff_files = ("crates/alpha/src/lib.rs", "README.md")

    eligible = _deepswe_preflight(tmp_path, repo, diff_files, monkeypatch)
    eligible_walk = list(walked)
    walked.clear()
    # The path a run took before several packages were possible.
    monkeypatch.setattr(
        breach_workflow,
        "_rust_multi_package_eligible",
        lambda *_args, **_kwargs: False,
    )
    before = _deepswe_preflight(tmp_path, repo, diff_files, monkeypatch)

    assert eligible_walk == walked
    # Once per diff path for the generated path, then the proof's own walk.
    assert eligible_walk[:2] == [
        (repo / path).as_posix() for path in diff_files
    ]
    assert eligible.rust_selection == before.rust_selection
    assert eligible.rust_selection.crate == "alpha-pkg"
    assert eligible.rust_targets == ()
    assert eligible.test_file == before.test_file
