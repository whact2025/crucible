# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A DeepSWE Rust tier whose diff touches several Cargo packages.

The tier proves one generated test target per touched package, journals
every generated file, records the targets, and restores the files on
success, failure, cancel and recovery. The contained Cargo query, the
breach child and the gates are deterministic fakes; nothing runs Cargo, a
container or a model.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from assay import Implementation
from assay.corpus.runs import RunResult
from assay.primitives.implement import capture_workspace_delta

from crucible.workflows import _partition
from crucible.workflows._run import exec_ctx_now, open_run_with_capture

from .test_workflows_tier_final_binding import (
    _DEEPSWE_DEV_VERIFY_RUNNER,
    _UnusedBackend,
    _contract_aware_build_verify_stub,
    _install_successful_final_gate,
    _run_tier,
    _settle_fake_breach_writer_epoch,
    _setup,
)


_CONTAINER_ID = "c" * 64


def _manifest(name: str) -> str:
    return (
        f'[package]\nname = "{name}-pkg"\nversion = "0.1.0"\n'
        'edition = "2021"\n'
    )


def _multi_package_tier(
    tmp_path: Path,
    names: tuple[str, ...],
    *,
    listed: tuple[str, ...] | None = None,
    plan_owned: tuple[str, ...] = (),
    dev_verify: str = _DEEPSWE_DEV_VERIFY_RUNNER,
):
    """A tier whose slice touches one source file in each named package."""

    sources = tuple(f"crates/{name}/src/lib.rs" for name in names)
    owned = tuple(f"crates/{name}/tests/breach_round.rs" for name in plan_owned)
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        runners={"dev_verify": dev_verify},
        extra_creates_paths=(*sources, *owned),
        seed_files={source: "pub fn value() -> u8 { 1 }\n" for source in sources},
    )
    members = ", ".join(f'"crates/{name}"' for name in names)
    (repo / "Cargo.toml").write_text(
        f"[workspace]\nmembers = [{members}]\nresolver = \"2\"\n",
        encoding="utf-8",
    )
    for name in names:
        (repo / "crates" / name / "Cargo.toml").write_text(
            _manifest(name), encoding="utf-8",
        )
    return repo, corpus, tier, slice_, _contained_members(
        names if listed is None else listed,
    )


def _contained_members(names: tuple[str, ...]):
    calls: list[str] = []

    def _contained(container: str, command: str, *, timeout: float):
        assert container == _CONTAINER_ID and timeout > 0
        calls.append(command)
        packages = [
            {
                "id": f"path+file:///app/crates/{name}#{name}-pkg@0.1.0",
                "name": f"{name}-pkg",
                "manifest_path": f"/app/crates/{name}/Cargo.toml",
            }
            for name in names
        ]
        return 0, json.dumps({
            "workspace_members": [package["id"] for package in packages],
            "packages": packages,
        }), ""

    _contained.calls = calls  # type: ignore[attr-defined]
    return _contained


def _bind(monkeypatch: pytest.MonkeyPatch, contained) -> None:
    from crucible.workflows import breach as breach_workflow

    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", contained,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )


def _install_rust_breach(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    corpus,
    *,
    writes: tuple[str, ...],
    argv_sink: list[tuple[str, ...]],
    raise_after_write: BaseException | None = None,
    seen_scopes: list[tuple[str, ...]] | None = None,
    admitted_attack_ids: tuple[str, ...] = (),
) -> None:
    """An accepted breach child that writes the generated Rust files."""

    def _child(argv, *, fresh_lineage: bool, development_budget_ledger):
        argv_sink.append(tuple(argv))
        if seen_scopes is not None:
            from crucible.workflows import _mutation_journal

            parent_id = argv[
                argv.index("--parent-mutation-transaction-id") + 1
            ]
            parent = _mutation_journal._require_live_parent_transaction(  # noqa: SLF001
                parent_id
            )
            seen_scopes.append(tuple(parent._manifest["scope"]))  # noqa: SLF001
        with open_run_with_capture(corpus, "breach") as handle:
            (repo / "a.py").write_text("value = 'defender final'\n")
            for relative in writes:
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    "#[test]\nfn test_race_a() {}\n", encoding="utf-8",
                )
            if raise_after_write is not None:
                raise raise_after_write
            _settle_fake_breach_writer_epoch(argv)
            diff, files, base = capture_workspace_delta(
                cwd=str(repo), path_scope=("a.py",),
            )
            committed = corpus.commit(implementations=(Implementation(
                slice_id="breach_defender_r0",
                base_commit=base,
                result_commit=None,
                diff_ref=corpus.put_artifact(
                    diff, kind="diffs", name_hint="breach-final.diff",
                ),
                transcript_ref=corpus.put_artifact(
                    b"[]", kind="transcripts", name_hint="breach-final.json",
                ),
                files_modified=files,
                classification="success",
                execution=exec_ctx_now("test_breach"),
                scope_escapes=(),
                artifacts={},
            ),))
            handle.write_summary({
                "status": "proceed",
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": [
                    str(committed.refs.implementation_refs[0]),
                ],
                "rounds": ([{
                    "attack_ledger": [
                        {
                            "attack_id": attack_id,
                            "post_fix": {"status": "passed"},
                        }
                        for attack_id in admitted_attack_ids
                    ],
                }] if admitted_attack_ids else []),
                "test_file": None,
            })
            handle.finalize(RunResult(status="proceed", cost_usd=0.0))
        return 0

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _child,
    )


def _run(repo, corpus, tier, **options) -> int:
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )

    return _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={
            "deepswe_metadata": {
                "container_id": _CONTAINER_ID,
                "language": "rust",
            },
        },
        **options,
    )


def _record_journal_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, tuple[str, ...]]]:
    """Record each tier journal's slice id and scope as it begins."""

    from crucible.workflows._mutation_journal import WorkspaceMutationJournal

    began: list[tuple[str, tuple[str, ...]]] = []
    original = WorkspaceMutationJournal.begin

    def _begin(*args, **kwargs):
        began.append((str(kwargs["slice_id"]), tuple(kwargs["scope"])))
        return original(*args, **kwargs)

    monkeypatch.setattr(WorkspaceMutationJournal, "begin", staticmethod(_begin))
    return began


def _assert_sealed_final_gates(
    gates: list[dict], repo: Path, packages: tuple[str, ...],
) -> None:
    """The final and shipping gates seal the proven package scope."""

    from crucible.workflows._build_verify import _TrustedRunnerOverrides

    assert len(gates) == 2
    for call in gates:
        parameters = call["extra_parameters"]
        assert isinstance(parameters, _TrustedRunnerOverrides)
        assert parameters["working_dir"] == str(repo.resolve())
        rust = parameters["per_language"]["rust"]
        if len(packages) > 1:
            # Every proven package, never the whole workspace.
            assert parameters["breach_rust_packages"] == list(packages)
            assert "crate" not in rust
        else:
            assert rust["crate"] == packages[0]
            assert "breach_rust_packages" not in parameters


def _summary(corpus) -> dict:
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    return json.loads((tier_run / "summary.json").read_text())


def _generated(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"crates/{name}/tests/breach_round.rs" for name in names)


@pytest.mark.parametrize(
    "names",
    [("alpha", "beta"), ("alpha", "beta", "gamma")],
    ids=["two_packages", "three_packages"],
)
def test_deepswe_multi_package_tier_reaches_the_breach_phase_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: tuple[str, ...],
):
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names,
    )
    _bind(monkeypatch, contained)
    generated = _generated(names)
    argv_sink: list[tuple[str, ...]] = []
    scopes: list[tuple[str, ...]] = []
    _install_rust_breach(
        monkeypatch, repo, corpus,
        writes=generated, argv_sink=argv_sink, seen_scopes=scopes,
    )
    began = _record_journal_scopes(monkeypatch)
    at_final_gate: list[bool] = []
    gates = _install_successful_final_gate(
        monkeypatch,
        on_gate=lambda _kwargs: at_final_gate.append(
            all((repo / path).is_file() for path in generated)
        ),
    )

    assert _run(repo, corpus, tier) == 0

    assert len(argv_sink) == 1
    # The post-breach journal covers the surface and every generated file.
    assert set(generated) <= set(scopes[0])
    # The generated files were live through the final gate and removed
    # before the shipping gate.
    assert at_final_gate == [True, False]
    for path in generated:
        assert not (repo / path).exists()
    assert (repo / "a.py").read_text() == "value = 'defender final'\n"
    # One contained query per package in the tier's proof.
    assert len(contained.calls) == len(names)
    # One nested journal owns exactly the generated files.
    assert [scope for slice_id, scope in began if slice_id.endswith(
        "__breach_test"
    )] == [generated]
    post_breach = [
        scope for slice_id, scope in began
        if slice_id.endswith("__post_breach")
    ]
    assert len(post_breach) == 1 and set(generated) <= set(post_breach[0])
    _assert_sealed_final_gates(
        gates, repo, tuple(f"{name}-pkg" for name in names),
    )
    # The graded candidate holds the slice's files and no generated file.
    landed, pending = _partition.partition_for_resume(
        corpus, tier, spec=corpus.latest_spec(),
    )
    assert pending == ()
    graded = corpus.get_artifact(landed[_slice.id].diff_ref)
    assert b"defender final" in graded
    for path in generated:
        assert path.encode() not in graded
    summary = _summary(corpus)
    assert summary["phase_3_breach"]["rust_breach_targets"] == [
        {
            "package": f"{name}-pkg",
            "test_file": f"crates/{name}/tests/breach_round.rs",
            "target": "breach_round",
            "plan_owned": False,
        }
        for name in names
    ]


def test_deepswe_multi_package_failure_restores_every_generated_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import BuildVerifyOutcome

    names = ("alpha", "beta", "gamma")
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names,
    )
    _bind(monkeypatch, contained)
    generated = _generated(names)
    _install_rust_breach(
        monkeypatch, repo, corpus, writes=generated, argv_sink=[],
    )
    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(
            lambda *args, **kwargs: BuildVerifyOutcome(
                "verify_failed", build=None, verify=None,
            )
        ),
    )

    assert _run(repo, corpus, tier) == 1

    for path in generated:
        assert not (repo / path).exists()
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"


class _Cancelled(BaseException):
    """A cancellation raised by the breach child; the tier does not keep it."""


@pytest.mark.parametrize(
    "names",
    [("alpha",), ("alpha", "beta", "gamma")],
    ids=["one_package", "three_packages"],
)
def test_deepswe_multi_package_cancel_restores_every_generated_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: tuple[str, ...],
):
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names,
    )
    _bind(monkeypatch, contained)
    generated = _generated(names)
    _install_rust_breach(
        monkeypatch, repo, corpus,
        writes=generated, argv_sink=[],
        raise_after_write=_Cancelled(),
    )
    _install_successful_final_gate(monkeypatch)

    with pytest.raises(_Cancelled):
        _run(repo, corpus, tier)

    # Unwinding the tier restores every generated file, as for one package.
    for path in generated:
        assert not (repo / path).exists()
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"


def test_deepswe_multi_package_mixed_plan_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    names = ("alpha", "beta")
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names, plan_owned=("beta",),
    )
    # The plan-owned file's directory exists before the phase, so the
    # nested journal over the restored file can hand it back to its parent.
    (repo / "crates" / "beta" / "tests").mkdir()
    (repo / "crates" / "beta" / "tests" / "kept.rs").write_text(
        "#[test]\nfn kept() {}\n", encoding="utf-8",
    )
    _bind(monkeypatch, contained)
    generated = _generated(names)
    _install_rust_breach(
        monkeypatch, repo, corpus, writes=generated, argv_sink=[],
    )
    _install_successful_final_gate(monkeypatch)

    assert _run(repo, corpus, tier) == 0

    # The file no slice owns is restored; the plan-owned one ships.
    assert not (repo / generated[0]).exists()
    assert (repo / generated[1]).is_file()
    assert [
        (row["package"], row["plan_owned"])
        for row in _summary(corpus)["phase_3_breach"]["rust_breach_targets"]
    ] == [("alpha-pkg", False), ("beta-pkg", True)]


@pytest.mark.parametrize(
    "case", ["absent", "alpha_tests_exist", "ignored_directory"],
)
def test_deepswe_multi_package_mixed_plan_ownership_in_a_new_directory_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
):
    names = ("alpha", "beta")
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names, plan_owned=("beta",),
    )
    if case == "alpha_tests_exist":
        (repo / "crates" / "alpha" / "tests").mkdir()
    if case == "ignored_directory":
        # The directory exists on disk but holds only an ignored file, so
        # the nested journal's directory inventory leaves it out.
        (repo / "crates" / "beta" / "tests").mkdir()
        (repo / "crates" / "beta" / "tests" / "kept.rs").write_text(
            "#[test]\nfn kept() {}\n", encoding="utf-8",
        )
        exclude = repo / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open("a", encoding="utf-8") as handle:
            handle.write("crates/beta/tests/kept.rs\n")
    _bind(monkeypatch, contained)

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial call may follow a refused package set")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    assert _run(repo, corpus, tier) == 1

    summary = _summary(corpus)
    assert summary["status"] == "breach_inconclusive"
    assert summary["phase_3_breach"] == {
        "status": "not_started",
        "reason": "crate_unprovable",
        "message": (
            "plan-owned generated breach test files cannot ship beside "
            "restored ones from a directory the restore journal did not "
            "capture: ['crates/beta/tests/breach_round.rs']"
        ),
    }
    # Refused before the child: nothing was written or left behind.
    if case == "ignored_directory":
        assert sorted(
            path.name for path in (repo / "crates" / "beta" / "tests").iterdir()
        ) == ["kept.rs"]
    else:
        assert not (repo / "crates" / "beta" / "tests").exists()
    for path in _generated(names):
        assert not (repo / path).exists()


def test_deepswe_multi_package_every_file_plan_owned_ships_from_new_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    names = ("alpha", "beta")
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names, plan_owned=names,
    )
    _bind(monkeypatch, contained)
    generated = _generated(names)
    _install_rust_breach(
        monkeypatch, repo, corpus, writes=generated, argv_sink=[],
    )
    _install_successful_final_gate(monkeypatch)

    # No generated file is restored, so no nested journal needs a handoff.
    assert _run(repo, corpus, tier) == 0

    for path in generated:
        assert (repo / path).is_file()


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (
            "above_cap",
            "Rust breach diff spans 5 Cargo packages; at most 4 can be "
            "attacked in one breach round: ['alpha-pkg', 'beta-pkg', "
            "'delta-pkg', 'epsilon-pkg', 'gamma-pkg']",
        ),
        (
            "unprovable_test_target",
            "cannot prove the generated breach test target of Cargo package "
            "'beta-pkg': Cargo package 'beta-pkg' sets autotests=false and "
            "has no enabled explicit [[test]] for the generated path",
        ),
    ],
)
def test_deepswe_multi_package_refusal_ends_breach_inconclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected: str,
):
    names = (
        ("alpha", "beta", "delta", "epsilon", "gamma")
        if case == "above_cap" else ("alpha", "beta")
    )
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names,
    )
    if case == "unprovable_test_target":
        manifest = repo / "crates" / "beta" / "Cargo.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8") + "autotests = false\n",
            encoding="utf-8",
        )
    _bind(monkeypatch, contained)

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial call may follow a refused package set")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    assert _run(repo, corpus, tier) == 1

    summary = _summary(corpus)
    assert summary["status"] == "breach_inconclusive"
    assert summary["phase_3_breach"] == {
        "status": "not_started",
        "reason": "crate_unprovable",
        "message": expected,
    }
    if case == "above_cap":
        assert contained.calls == []


@pytest.mark.parametrize(
    "case",
    ["spec_crate", "cargo_features", "operator_path", "native_runner"],
)
def test_deepswe_multi_package_kept_refusals_end_breach_inconclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
):
    import dataclasses

    from crucible.common.policies import ReviewPolicy
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows.tier import run_tier

    names = ("alpha", "beta")
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path,
        names,
        dev_verify=(
            "crucible.common.runners.polyglot"
            if case == "native_runner" else _DEEPSWE_DEV_VERIFY_RUNNER
        ),
    )
    _bind(monkeypatch, contained)
    if case in {"spec_crate", "cargo_features"}:
        # The Spec's Rust selection, as the tier reads it.
        original = tier_workflow._tier_rust_selection
        change = (
            {"crate": "alpha-pkg"} if case == "spec_crate"
            else {"features": ("extra",)}
        )
        monkeypatch.setattr(
            tier_workflow,
            "_tier_rust_selection",
            lambda *args: dataclasses.replace(original(*args), **change),
        )

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial call may follow a refused package set")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    rc = run_tier(
        spec=corpus.spec_dir,
        tier_id=tier.tier_id,
        cwd=str(repo),
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        review_policy=ReviewPolicy(rubrics=()),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": _CONTAINER_ID,
                "language": "rust",
            },
        },
        breach_tests=(
            repo / "crates" / "alpha" / "tests" / "attack.rs"
            if case == "operator_path" else None
        ),
    )

    assert rc == 1
    summary = _summary(corpus)
    assert summary["status"] == "breach_inconclusive"
    if case == "operator_path":
        # Site B: the one-package proof of the operator's path.
        expected = (
            "Rust breach diff spans multiple Cargo packages and cannot be "
            "safely scoped to one generated test target: "
            "['alpha-pkg', 'beta-pkg']"
        )
        assert len(contained.calls) == 1
    else:
        # Site A: refused while the diff is mapped, before any query.
        expected = (
            "Rust breach diff spans multiple Cargo packages; an exact "
            "generated test target is ambiguous: ['alpha-pkg', 'beta-pkg']"
        )
        assert contained.calls == []
    assert summary["phase_3_breach"] == {
        "status": "not_started",
        "reason": "crate_unprovable",
        "message": expected,
    }


def _single_package_tier_trace(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    eligible: bool,
) -> dict:
    """Run a one-package tier and keep what the path change could alter."""

    from crucible.workflows import breach as breach_workflow

    root.mkdir()
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        root, ("alpha",),
    )
    _bind(monkeypatch, contained)
    if not eligible:
        # The call sequence before several-package mode existed.
        monkeypatch.setattr(
            breach_workflow,
            "_rust_multi_package_eligible",
            lambda *_args, **_kwargs: False,
        )
    walked: list[str] = []
    original_walk = breach_workflow._cargo_package_for_path

    def _walk(cwd, path):
        walked.append(
            Path(path).resolve().relative_to(Path(cwd).resolve()).as_posix()
        )
        return original_walk(cwd, path)

    monkeypatch.setattr(breach_workflow, "_cargo_package_for_path", _walk)
    proofs: list[dict] = []
    original_proof = breach_workflow._resolve_rust_breach_crate

    def _proof(**kwargs):
        proofs.append({
            **kwargs,
            "test_file": Path(kwargs["test_file"]).resolve().relative_to(
                repo.resolve()
            ).as_posix(),
            "cwd": None,
        })
        return original_proof(**kwargs)

    monkeypatch.setattr(
        breach_workflow, "_resolve_rust_breach_crate", _proof,
    )
    generated = _generated(("alpha",))
    argv_sink: list[tuple[str, ...]] = []
    _install_rust_breach(
        monkeypatch, repo, corpus, writes=generated, argv_sink=argv_sink,
    )
    began = _record_journal_scopes(monkeypatch)
    gates = _install_successful_final_gate(monkeypatch)

    assert _run(repo, corpus, tier) == 0

    assert not (repo / generated[0]).exists()
    _assert_sealed_final_gates(gates, repo, ("alpha-pkg",))
    root_text = str(repo.resolve())
    phase = _summary(corpus)["phase_3_breach"]
    trace = {
        "walked": walked,
        "proofs": proofs,
        "contained": list(contained.calls),
        "options": [
            [option for option in argv if option.startswith("--")]
            for argv in argv_sink
        ],
        "journals": [
            (slice_id.split("__", 1)[-1], scope) for slice_id, scope in began
        ],
        "phase_keys": sorted(phase),
        "gates": [
            json.dumps(
                dict(call["extra_parameters"]), sort_keys=True, default=str,
            ).replace(root_text, "<repo>")
            for call in gates
        ],
    }
    monkeypatch.undo()
    return trace


# Two whole tier runs in one test: about 100 seconds on a hosted runner, and
# past the suite's 120-second default on a slow one.
@pytest.mark.timeout(300)
def test_single_package_rust_tier_records_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    current = _single_package_tier_trace(
        tmp_path / "current", monkeypatch, eligible=True,
    )
    before = _single_package_tier_trace(
        tmp_path / "before", monkeypatch, eligible=False,
    )

    # The diff is walked once, the proof, queries, child options, journals,
    # record keys and gate parameters are those of the path before.
    assert current == before
    assert "crates/alpha/src/lib.rs" in current["walked"]
    assert len(current["contained"]) == 1
    generated = _generated(("alpha",))
    assert ("breach_test", generated) in current["journals"]
    assert "rust_breach_targets" not in current["phase_keys"]


def test_deepswe_multi_package_amended_review_reproves_each_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.common.policies import ReviewPolicy
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        RunnerResult,
        _TrustedRunnerOverrides,
    )

    from .test_workflows_tier_final_binding import _ReviewRetryBackend

    names = ("alpha", "beta")
    repo, corpus, tier, _slice, contained = _multi_package_tier(
        tmp_path, names,
    )
    _bind(monkeypatch, contained)
    backend = _ReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    # Only the alpha package received an attack.
    _install_rust_breach(
        monkeypatch, repo, corpus,
        writes=_generated(("alpha",)),
        argv_sink=[],
        admitted_attack_ids=("race_a",),
    )
    calls: list[dict] = []
    # Every gate answers as a successful development verifier; the re-proof
    # gate's result also carries the exact observation of the attack.
    _install_successful_final_gate(monkeypatch)
    successful = tier_workflow._build_verify.build_and_verify
    observations = [{
        "language": "rust",
        "id": "test_race_a",
        "status": "passed",
        "line": "test test_race_a ... ok",
        "package": "alpha-pkg",
        "test_file": "crates/alpha/tests/breach_round.rs",
    }]

    def _gate(*args, **kwargs):
        parameters = kwargs.get("extra_parameters")
        calls.append(parameters)
        outcome = successful(*args, **kwargs)
        if not (parameters and parameters.get("breach_observations") is True):
            return outcome
        if outcome.dev_verify is None:
            return dataclasses.replace(outcome, verify=RunnerResult(
                role="verify",
                runner="test.runner",
                returncode=0,
                values={"returncode": 0.0},
                raw_output=json.dumps({
                    "test_observations": observations,
                }).encode(),
                stderr=b"",
                duration_s=0.0,
            ))
        payload = json.loads(outcome.dev_verify.raw_output)
        payload["test_observations"] = observations
        return dataclasses.replace(
            outcome,
            dev_verify=dataclasses.replace(
                outcome.dev_verify,
                raw_output=json.dumps(payload).encode(),
            ),
        )

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", _gate)

    rc = _run(
        repo, corpus, tier,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",), retry_budget=1,
        ),
    )
    assert rc == 0, json.dumps(_summary(corpus), default=str)[:6000]

    reproof = [
        parameters for parameters in calls
        if parameters and parameters.get("breach_observations") is True
    ]
    assert len(reproof) == 1
    assert isinstance(reproof[0], _TrustedRunnerOverrides)
    # Each obligation is re-proved in the generated target that exists.
    assert reproof[0]["breach_rust_targets"] == [{
        "package": "alpha-pkg",
        "target": "breach_round",
        "test_file": "crates/alpha/tests/breach_round.rs",
    }]
    assert reproof[0]["breach_attack_ids"] == ["race_a"]
    assert "breach_test_file" not in reproof[0]
    # The re-proving final gate and the shipping gate both build every
    # proven package.
    assert reproof[0]["breach_rust_packages"] == ["alpha-pkg", "beta-pkg"]
    assert [
        parameters["breach_rust_packages"]
        for parameters in calls
        if isinstance(parameters, _TrustedRunnerOverrides)
    ] == [["alpha-pkg", "beta-pkg"]] * 2
    summary = _summary(corpus)
    assert summary["phase_5_breach_obligation_reproof"]["passed"] is True
    for path in _generated(names):
        assert not (repo / path).exists()


def test_final_binding_parameters_with_rust_targets(tmp_path: Path):
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows.tier import _final_binding_runner_parameters

    from .test_workflows_breach import _starter_spec

    spec = _starter_spec(runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER})
    targets = tuple(
        breach_workflow._RustBreachTarget(
            package=f"{name}-pkg",
            test_file=tmp_path / "crates" / name / "tests" / "breach_round.rs",
            test_file_rel=f"crates/{name}/tests/breach_round.rs",
            target="breach_round",
        )
        for name in ("alpha", "beta")
    )
    extra = {"deepswe_metadata": {"container_id": _CONTAINER_ID}}

    def _parameters(**kwargs):
        return _final_binding_runner_parameters(
            spec,
            extra,
            cwd=str(tmp_path),
            breach_language="rust",
            breach_executed=True,
            **kwargs,
        )

    # Targets without an existing generated file cannot re-prove anything.
    with pytest.raises(ValueError, match="executed breach test"):
        _parameters(breach_attack_ids=("race_a",), rust_breach_targets=targets)

    alpha = targets[0].test_file
    alpha.parent.mkdir(parents=True)
    alpha.write_text("#[test]\nfn test_race_a() {}\n", encoding="utf-8")
    reproof = _parameters(
        breach_attack_ids=("race_a",), rust_breach_targets=targets,
    )
    assert reproof["breach_rust_targets"] == [{
        "package": "alpha-pkg",
        "target": "breach_round",
        "test_file": "crates/alpha/tests/breach_round.rs",
    }]
    assert reproof["breach_attack_ids"] == ["race_a"]
    assert "breach_test_file" not in reproof
    # The proven packages are passed separately; targets alone seal none.
    assert "breach_rust_packages" not in reproof
    # Without obligations, targets change nothing.
    assert _parameters(rust_breach_targets=targets) == _parameters()
    single = _parameters(
        breach_attack_ids=("race_a",),
        breach_test_file="crates/alpha/tests/breach_round.rs",
    )
    assert single["breach_test_file"] == "crates/alpha/tests/breach_round.rs"
    assert "breach_rust_targets" not in single

    # Several proven packages scope the suite to every one of them; the one
    # proven crate is not used.
    several = _parameters(
        proven_rust_crate="stale-pkg",
        proven_rust_packages=("alpha-pkg", "beta-pkg"),
    )
    assert several["breach_rust_packages"] == ["alpha-pkg", "beta-pkg"]
    assert "crate" not in several["per_language"]["rust"]
    one = _parameters(
        proven_rust_crate="alpha-pkg", proven_rust_packages=("alpha-pkg",),
    )
    assert one["per_language"]["rust"]["crate"] == "alpha-pkg"
    assert "breach_rust_packages" not in one
    # A tier without an authoring container keeps its Spec-bound selection.
    native = _final_binding_runner_parameters(
        spec,
        {},
        cwd=str(tmp_path),
        breach_language="rust",
        breach_executed=True,
        proven_rust_packages=("alpha-pkg", "beta-pkg"),
    )
    assert "breach_rust_packages" not in native
    assert "crate" not in native["per_language"]["rust"]


@pytest.mark.parametrize("several", [True, False])
def test_deepswe_multi_package_provider_cleanup_record_keeps_targets(
    tmp_path: Path,
    several: bool,
):
    from crucible.common.cost import CostAccumulator
    from crucible.workflows.tier import _checkpoint_live_breach_cleanup

    targets = (
        {
            "package": "alpha-pkg",
            "test_file": "crates/alpha/tests/breach_round.rs",
            "target": "breach_round",
            "plan_owned": False,
        },
        {
            "package": "beta-pkg",
            "test_file": "crates/beta/tests/breach_round.rs",
            "target": "breach_round",
            "plan_owned": False,
        },
    )
    written: list[dict] = []
    summary: dict = {}

    class _Handle:
        def write_summary(self, value: dict) -> None:
            written.append(json.loads(json.dumps(value)))

    _checkpoint_live_breach_cleanup(
        error=RuntimeError("provider cleanup still live"),
        parent_run_dir=tmp_path,
        costs=CostAccumulator(),
        summary=summary,
        handle=_Handle(),
        **({"rust_breach_targets": targets} if several else {}),
    )

    record = written[-1]["phase_3_breach"]
    assert record["status"] == "provider_cleanup_pending"
    if several:
        assert record["rust_breach_targets"] == list(targets)
    else:
        assert "rust_breach_targets" not in record


def test_deepswe_multi_package_journal_recovery_restores_every_generated_file(
    tmp_path: Path,
):
    from crucible.workflows._mutation_journal import (
        WorkspaceMutationJournal,
        _unregister_live,
    )
    from crucible.workflows._reaper import reap_orphaned_dirt

    repo, corpus, _tier, _slice = _setup(tmp_path, seed_initial=False)
    generated = _generated(("alpha", "beta", "gamma"))
    spec = corpus.latest_spec()
    parent = WorkspaceMutationJournal.begin(
        cwd=repo,
        journal_root=corpus.spec_dir / "runs" / "dead_tier" / "post_breach_mutations",
        slice_id="t0__post_breach",
        scope=("a.py", *generated),
        sequence=1,
        spec=spec,
    )
    nested = WorkspaceMutationJournal.begin(
        cwd=repo,
        journal_root=corpus.spec_dir / "runs" / "dead_tier" / "breach_test_mutations",
        slice_id="t0__breach_test",
        scope=generated,
        sequence=2,
        spec=spec,
        parent_transaction_id=parent.transaction_id,
    )
    for relative in generated:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#[test]\nfn test_race_a() {}\n", encoding="utf-8")
    # The process dies after the child wrote every generated file.
    _unregister_live(nested.transaction_id)
    _unregister_live(parent.transaction_id)

    report = reap_orphaned_dirt(corpus, repo)

    assert report.failures == ()
    for relative in generated:
        assert not (repo / relative).exists()
    assert not nested.journal_dir.exists()
    assert not parent.journal_dir.exists()
