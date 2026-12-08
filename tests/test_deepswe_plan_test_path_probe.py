# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The DeepSWE side of the plan test-path probe: paths, plays and replay."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from assay import ImplementationDirective, Slice, Tier, TierDAG

from crucible.products.deepswe import plan_test_path_probe as product
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
from crucible.workflows._mutation_journal import MutationJournalError
from crucible.workflows._plan_test_path_probe import (
    PLAY_PLACEHOLDER_WRITE_FAILED,
    PLAY_PROBE_ERROR,
    PlanTestPathProbeEngine,
    PlanTestPathProbeRestoreError,
)


_LISTS = "tests/test_cfg.py::test_lists_every_suite"
_TRACKED = ("pkg/mod.py", "tests/test_cfg.py", "tests/unit/test_mod.py")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def _repo(root: Path, files=_TRACKED) -> Path:
    root.mkdir(parents=True)
    _git(root, "init", "-q")
    for relative in files:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("value = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(
        root,
        "-c", "user.name=Probe Test",
        "-c", "user.email=probe@example.invalid",
        "commit", "-qm", "base",
    )
    return root


def _values(*, failing: int = 0, **changes):
    values = {
        "returncode": float(bool(failing)),
        "dev_verify_structurally_valid": 1.0,
        "dev_verify_candidate_incomparable": 0.0,
        "dev_verify_failure_set_complete": 1.0,
        "dev_verify_new_failures": float(failing),
        "dev_verify_worsened_failures": 0.0,
        "dev_verify_tests_run": 40.0,
        "dev_verify_baseline_cache_hit": 1.0,
        "tests_skipped": 2.0,
    }
    values.update(changes)
    return values


def _outcome(ids=(), **changes) -> BuildVerifyOutcome:
    values = _values(failing=len(ids), **changes)
    return BuildVerifyOutcome(
        "dev_verify_failed" if ids else "success",
        build=None,
        verify=None,
        dev_verify=RunnerResult(
            role="dev_verify",
            runner="crucible.products.deepswe.runners.deepswe_dev_verify",
            returncode=1 if ids else 0,
            values=values,
            raw_output=json.dumps(
                {"values": values, "failing_test_ids": list(ids)}
            ).encode(),
            stderr=b"",
            duration_s=0.5,
        ),
    )


class _Receipt:
    @property
    def fingerprint(self) -> str:
        return "sha256:" + "a" * 64


def _snapshot(root: Path) -> set[Path]:
    found = set()
    for directory, names, files in os.walk(root):
        if ".git" in Path(directory).relative_to(root).parts:
            continue
        for name in (*names, *files):
            found.add(Path(directory) / name)
    return found


def _fake_preflight(outcome=None, *, raised=None, leave=False, receipt=True):
    """A preflight transaction that removes what its caller wrote."""

    calls: list[dict] = []

    def preflight(**kwargs):
        calls.append(kwargs)
        root = Path(kwargs["candidate_workspace"]).resolve()
        before = _snapshot(root)
        try:
            kwargs["before_gate"](root)
            calls[-1]["seen"] = sorted(
                str(path.relative_to(root)) for path in _snapshot(root) - before
            )
            if raised is not None:
                raise raised
            return outcome
        finally:
            if not leave:
                for path in sorted(_snapshot(root) - before, reverse=True):
                    path.rmdir() if path.is_dir() else path.unlink()
            if receipt:
                kwargs["restoration_callback"](_Receipt())

    return preflight, calls


def _host(tmp_path, *, preflight=None, kind="pytest", language="python"):
    root = tmp_path / "candidate"
    if not root.exists():
        _repo(root)
    baseline = tmp_path / "baseline"
    if not baseline.exists():
        _repo(baseline)
    return product.DeepSWEPlanTestPathProbeHost(
        spec=None,
        host_workspace=root,
        baseline_workspace=baseline,
        corpus_spec_dir=tmp_path / "task-corpus",
        log_root=tmp_path / "probe-logs",
        journal_root=tmp_path / "task-corpus" / "runs" / "probe",
        extra_parameters={"deepswe_metadata": {"language": language}},
        language=language,
        parser_kind=kind,
        control=product.probe_control(_values()),
        preflight=preflight,
    )


def _dag(*creates: str, in_scope: tuple[str, ...] = ("pkg/mod.py",)) -> TierDAG:
    return TierDAG(
        tiers=(
            Tier(
                tier_id="t0",
                depends_on=(),
                slices=(
                    Slice(
                        id="s0",
                        directive=ImplementationDirective(
                            slice_id="s0",
                            intent="work of s0",
                            requirement_refs=("update the implementation",),
                            files_in_scope=in_scope,
                            creates_paths=creates,
                            verify_mode="tests",
                            blast_radius={"max_files": 3},
                        ),
                    ),
                ),
            ),
        )
    )


# ---------- paths ----------


def test_test_paths_and_tracked_files_come_from_the_checkout(tmp_path):
    host = _host(tmp_path)

    assert host.tracked_files() == _TRACKED
    assert host.is_new_test_path("tests/ci/test_new.py")
    assert not host.is_new_test_path("pkg/new.py")
    assert not host.is_new_test_path("../tests/test_new.py")
    assert host.exists("tests/test_cfg.py") and not host.exists("tests/ci")
    assert host.may_hold_tests("tests/test_cfg.py")
    assert host.may_hold_tests("pkg/spec/helpers.py")
    assert not host.may_hold_tests("pkg/mod.py")
    assert host.placeholder_adds_tests("tests/ci/test_new.py") == 0
    assert host.identity == {
        "product": "deepswe",
        "placeholders": "crucible.deepswe.test-path-placeholders.v1",
        "parser_kind": "pytest",
        "language": "python",
    }


@pytest.mark.parametrize(
    "path",
    [
        "../outside/test_x.py",
        "tests/../../test_x.py",
        "/tmp/tests/test_x.py",
        "./tests/test_x.py",
        "tests//test_x.py",
        ".git/hooks/test_x.py",
        "vendored/.GIT/test_x.py",
        "linked/test_x.py",
        "tests/test_cfg.py",
        "pkg/mod.py/test_x.py",
        "tests\\test_x.py",
    ],
)
def test_an_unsafe_path_is_refused_and_nothing_is_written(tmp_path, path):
    host = _host(tmp_path)
    root = tmp_path / "candidate"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "linked").symlink_to(elsewhere, target_is_directory=True)
    before = _snapshot(root)
    cfg = (root / "tests/test_cfg.py").read_bytes()

    assert host.safe_path(path) is False
    with pytest.raises(ValueError):
        host.write_placeholders(root, (path,))

    assert _snapshot(root) == before
    assert (root / "tests/test_cfg.py").read_bytes() == cfg
    assert list(elsewhere.iterdir()) == []


def test_a_safe_path_is_written_only_into_the_candidate_checkout(tmp_path):
    host = _host(tmp_path)
    root = tmp_path / "candidate"

    assert host.safe_path("tests/ci/deep/test_new.py")
    host.write_placeholders(root, ("tests/ci/deep/test_new.py",))
    assert (root / "tests/ci/deep/test_new.py").read_bytes() == b""
    # Never overwrite: the same path a second time is refused.
    with pytest.raises((ValueError, FileExistsError)):
        host.write_placeholders(root, ("tests/ci/deep/test_new.py",))
    # The baseline checkout never receives a placeholder.
    with pytest.raises(ValueError, match="candidate checkout only"):
        host.write_placeholders(tmp_path / "baseline", ("tests/ci/test_other.py",))
    assert not (tmp_path / "baseline" / "tests/ci").exists()


# ---------- one play ----------


def test_a_play_reads_the_gate_and_verifies_the_restore(tmp_path):
    preflight, calls = _fake_preflight(_outcome((_LISTS,)))
    host = _host(tmp_path, preflight=preflight)
    root = tmp_path / "candidate"

    play = host.play(("tests/ci/test_new.py",), purpose="probe", index=3)

    (call,) = calls
    assert call["candidate_workspace"] == root
    assert call["baseline_workspace"] == tmp_path / "baseline"
    assert call["clean_probe"] is False
    assert call["journal_label"] == "plan_test_path_probe"
    assert call["gate_slice_id"] == "__plan_test_path_probe__"
    assert call["log_dir"] == tmp_path / "probe-logs" / "play-003"
    assert call["journal_root"] == (
        tmp_path / "task-corpus" / "runs" / "probe" / "play-003"
    )
    assert call["seen"] == ["tests/ci", "tests/ci/test_new.py"]
    assert not (root / "tests/ci").exists()
    assert play.classification == "dev_verify_failed"
    assert play.gate_available and play.comparable
    assert (play.returncode, play.tests_run, play.new_failures) == (1, 40, 1)
    assert play.failing_test_ids == (_LISTS,) and play.ids_complete
    assert play.non_passing_counts == (("tests_skipped", 2),)
    assert play.baseline_cache_hit is True
    assert play.restoration_receipt_sha256 == "sha256:" + "a" * 64
    assert play.state_digest_before == play.state_digest_after


@pytest.mark.parametrize(
    "fault",
    ["placeholder_left", "no_receipt", "journal_error"],
)
def test_a_play_whose_restore_is_not_verified_raises(tmp_path, fault):
    preflight, _calls = _fake_preflight(
        _outcome(),
        leave=fault == "placeholder_left",
        receipt=fault != "no_receipt",
        raised=MutationJournalError("did not exactly restore")
        if fault == "journal_error"
        else None,
    )
    host = _host(tmp_path, preflight=preflight)

    with pytest.raises(PlanTestPathProbeRestoreError):
        host.play(("tests/ci/test_new.py",), purpose="probe", index=1)


def test_a_placeholder_left_where_the_digest_cannot_see_it_raises(tmp_path):
    # An ignored folder is outside the state digest: only the check for a
    # placeholder still present sees what the transaction left there.
    root = _repo(tmp_path / "candidate")
    (root / ".gitignore").write_text("generated/\n", encoding="utf-8")
    _git(root, "add", ".gitignore")
    _git(
        root,
        "-c", "user.name=Probe Test",
        "-c", "user.email=probe@example.invalid",
        "commit", "-qm", "ignore",
    )
    preflight, _calls = _fake_preflight(_outcome(), leave=True, receipt=True)
    host = _host(tmp_path, preflight=preflight)
    path = "generated/test_new.py"

    with pytest.raises(PlanTestPathProbeRestoreError) as raised:
        host.play((path,), purpose="probe", index=1)

    assert "state_equal=True" in str(raised.value)
    assert "placeholders_left=1" in str(raised.value)
    assert (root / path).exists()


def test_a_file_appearing_outside_the_transaction_fails_the_digest(tmp_path):
    root = tmp_path / "candidate"

    def preflight(**kwargs):
        kwargs["restoration_callback"](_Receipt())
        # Written beside the journals' reach: the state digest differs.
        (root / "stray.txt").write_text("stray\n", encoding="utf-8")
        return _outcome()

    host = _host(tmp_path, preflight=preflight)

    with pytest.raises(PlanTestPathProbeRestoreError, match="state_equal=False"):
        host.play(("tests/ci/test_new.py",), purpose="probe", index=1)


def test_a_restored_play_without_a_gate_outcome_is_classified(tmp_path):
    host = _host(tmp_path)
    root = tmp_path / "candidate"
    preflight, _ = _fake_preflight(raised=RuntimeError("gate run raised"))
    host._preflight = preflight

    errored = host.play(("tests/ci/test_new.py",), purpose="probe", index=1)

    assert errored.classification == PLAY_PROBE_ERROR
    assert not errored.gate_available

    def refuse(_root, _paths):
        raise OSError("disk refused the placeholder")

    preflight, _ = _fake_preflight(_outcome())
    host._preflight = preflight
    host.write_placeholders = refuse  # type: ignore[method-assign]
    refused = host.play(("tests/ci/test_new.py",), purpose="probe", index=2)

    assert refused.classification == PLAY_PLACEHOLDER_WRITE_FAILED
    assert not (root / "tests/ci").exists()


@pytest.mark.parametrize(
    ("ids", "changes", "expect"),
    [
        ((_LISTS,), {}, {"ids_complete": True, "comparable": True}),
        # Shortened by the runner's bound.
        (("x" * 297 + "...",), {}, {"ids_complete": False}),
        # More failures counted than named.
        ((_LISTS,), {"dev_verify_new_failures": 2.0}, {"ids_complete": False}),
        ((_LISTS,), {"dev_verify_failure_set_complete": 0.0}, {"ids_complete": False}),
        ((), {"dev_verify_candidate_incomparable": 1.0}, {"comparable": False}),
        ((), {"dev_verify_structurally_valid": 0.0}, {"comparable": False}),
        ((), {"dev_verify_baseline_unavailable": 1.0}, {"gate_available": False}),
        ((), {"dev_verify_source_unusable": 1.0}, {"gate_available": False}),
        ((), {"tests_skipped": 2.5}, {"non_passing_counts": None}),
    ],
)
def test_an_observed_play_is_read_failing_toward_unsure(ids, changes, expect):
    play = product.observed_play(
        _outcome(ids, **changes),
        {
            "index": 1,
            "purpose": "probe",
            "placeholder_paths": ("tests/ci/test_new.py",),
            "duration_s": 1.0,
            "log_dir": "logs",
            "restoration_receipt_sha256": "r",
            "state_digest_before": "d",
            "state_digest_after": "d",
        },
    )

    for name, value in expect.items():
        assert getattr(play, name) == value, name


def test_a_runner_without_values_is_unavailable():
    play = product.observed_play(
        BuildVerifyOutcome("build_failed", build=None, verify=None, dev_verify=None),
        {
            "index": 1,
            "purpose": "probe",
            "placeholder_paths": (),
            "duration_s": 1.0,
            "log_dir": "logs",
            "restoration_receipt_sha256": "r",
            "state_digest_before": "d",
            "state_digest_after": "d",
        },
    )

    assert play.classification == "build_failed"
    assert not play.gate_available and not play.comparable


# ---------- the probe over a real preflight transaction ----------


def test_a_real_preflight_play_flags_a_trip_and_restores_both_checkouts(
    tmp_path, monkeypatch,
):
    from crucible.workflows import _build_verify
    from tests.test_deepswe_gate_residue import _Preflight

    def tests_tree(workspace: Path) -> None:
        for relative in ("tests/test_cfg.py", "tests/unit/test_mod.py"):
            (workspace / relative).parent.mkdir(parents=True, exist_ok=True)
            (workspace / relative).write_text("value = 1\n", encoding="utf-8")
        _git(workspace, "add", "tests")
        _git(
            workspace,
            "-c", "user.name=Probe Test",
            "-c", "user.email=probe@example.invalid",
            "commit", "-qm", "tests",
        )

    preflight = _Preflight(tmp_path, monkeypatch, inherit=tests_tree)
    seen: list[dict[str, list[str]]] = []

    def gate(*_args, **kwargs):
        seen.append({
            workspace.name: sorted(
                str(path.relative_to(workspace))
                for path in workspace.rglob("test_new*.py")
            )
            for workspace in preflight.workspaces
        })
        candidate = preflight.candidate
        ids = (_LISTS,) if (candidate / "tests/ci").exists() else ()
        return _outcome(ids)

    monkeypatch.setattr(_build_verify, "build_and_verify", gate)
    host = product.DeepSWEPlanTestPathProbeHost(
        spec=None,
        host_workspace=preflight.candidate,
        baseline_workspace=preflight.baseline,
        corpus_spec_dir=tmp_path / "task-corpus",
        log_root=tmp_path / "probe-logs",
        journal_root=tmp_path / "task-corpus" / "runs" / "probe",
        extra_parameters={
            "deepswe_metadata": {
                "language": "python",
                "container_id": "candidate-container",
                "baseline_container_id": "baseline-container",
            },
        },
        language="python",
        parser_kind="pytest",
        control=product.probe_control(_values()),
    )
    engine = PlanTestPathProbeEngine(host)

    result = engine.probe(_dag("tests/ci/test_new.py"))

    assert (result.verdict, result.reason) == ("hit", "trip_confirmed"), result
    (group,) = result.groups
    assert group.failing_test_ids == (_LISTS,)
    assert group.test_files == ("tests/test_cfg.py",)
    assert group.alternatives == ("tests/test_new.py", "tests/unit/test_new.py")
    assert [play.purpose for play in result.plays] == ["probe", "group", "alternatives"]
    assert all(
        play.state_digest_before == play.state_digest_after for play in result.plays
    )
    # Only the candidate ever held a placeholder, and none is left.
    assert [entry["baseline"] for entry in seen] == [[], [], []]
    assert seen[0]["candidate"] == ["tests/ci/test_new.py"]
    preflight.assert_restored()
    assert not (preflight.candidate / "tests/ci").exists()
    report = product.correction_grant_check(_dag("tests/ci/test_new.py"), result)
    assert report["passed"] is True
    assert report["slices"] == [{
        "tier": "t0",
        "slice": "s0",
        "fields": ["creates_paths", "intent"],
        "targets": ["tests/test_new.py", "tests/unit/test_new.py"],
        "granted": True,
    }]
    assert report["guard_admits_move"] is True


def test_the_replay_record_names_the_result_and_the_correction_check(tmp_path):
    from tests.test_workflows_plan_validation import _FakeHost

    engine = PlanTestPathProbeEngine(_FakeHost())
    dag = _dag("tests/ci/test_new.py")
    result = engine.probe(dag)

    record = product.replay_record(
        dag, plan_sha256="sha256:" + "b" * 64, result=result, restore_error=None,
    )

    assert record["schema"] == product.REPLAY_SCHEMA
    assert record["restore_verified"] is True
    assert record["result"]["verdict"] == "hit"
    assert record["first_play_failing_test_ids"] == [
        "tests/test_cfg.py::test_lists_every_suite"
    ]
    assert record["correction"]["passed"] is True
    clean = engine.probe(_dag("tests/unit/test_other.py"))
    assert product.correction_grant_check(_dag(), clean)["passed"] is None
    failed = product.replay_record(
        dag, plan_sha256="x", result=None, restore_error="journal restore failed",
    )
    assert failed["restore_verified"] is False and failed["correction"] is None


def test_the_control_is_the_clean_preflights_own_run():
    control = product.probe_control(_values())

    assert control.tests_run == 40
    assert control.non_passing_counts == (("tests_skipped", 2),)
    assert product.probe_control({}).tests_run is None
