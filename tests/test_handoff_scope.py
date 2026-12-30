# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Strict handoff patch identity and executed test evidence."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from assay import Spec
from assay.corpus.store import Corpus

from crucible.workflows import handoff

from .test_workflows_handoff import (
    MINIMAL_YAML,
    _contract_aware_gate_stub,
    _gate_outcome,
    _init_repo,
    _latest_impls,
    _spec_with_dag,
)


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=repo)


def _case(tmp_path: Path, *, build: bool = True, test_command: list[str] | None = None):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "other.txt").write_text("other\n")
    _init_repo(repo)
    corpus = Corpus(tmp_path / "corpus")
    base = Spec.from_yaml(MINIMAL_YAML)
    context = replace(
        base.project_context,
        base_commit=_git(repo, "rev-parse", "HEAD").decode().strip(),
    )
    if build:
        context = replace(
            context,
            runners={"build": "crucible.common.runners.lang.python"},
            runner_parameters={
                "build_command": [
                    sys.executable,
                    "-c",
                    "from pathlib import Path\n"
                    "assert Path('seed.txt').is_file() or Path('gen.py').is_file()",
                ]
            },
        )
    dag = _spec_with_dag().tier_dag
    if test_command is not None:
        context = replace(
            context,
            runners={**context.runners, "verify": "crucible.common.runners.lang.python"},
            runner_parameters={**context.runner_parameters, "test_command": test_command},
        )
        (tier,) = dag.tiers
        target = tier.slices[0]
        target = replace(target, directive=replace(target.directive, verify_mode="tests"))
        dag = replace(dag, tiers=(replace(tier, slices=(target,)),))
    base = replace(base, project_context=context)
    corpus.put_spec(base)
    corpus.put_spec(base.with_tier_dag(dag))
    (repo / "seed.txt").write_text("edit\n")
    return repo, corpus, ["--spec", str(corpus.spec_dir), "--cwd", str(repo)]


def _checkout(repo: Path):
    files = {
        path.name: (
            path.lstat().st_mode,
            path.readlink() if path.is_symlink() else path.read_bytes(),
        )
        for path in repo.iterdir()
        if path.name != ".git"
    }
    index = _git(repo, "ls-files", "--stage", "-z")
    return _git(repo, "rev-parse", "HEAD"), index, files


@pytest.mark.parametrize(
    ("change", "unauthorized"),
    [
        ("rename-in", ["other.txt"]),
        ("rename-out", ["moved.txt"]),
        ("untracked", ["seed.txt.extra"]),
        ("staged", ["other.txt"]),
        ("staged-restored", ["other.txt"]),
        ("in-scope-staged-restored", []),
        ("symlink", []),
        ("index-symlink", []),
    ],
)
def test_strict_refuses_before_verification_or_recording(
    tmp_path, capsys, monkeypatch, change, unauthorized
):
    repo, corpus, args = _case(tmp_path)
    seed, created, other = (repo / name for name in ("seed.txt", "gen.py", "other.txt"))
    outside = tmp_path / "external"
    outside.write_bytes(b"untouched")
    if change == "rename-in":
        _git(repo, "mv", "other.txt", "gen.py")
    elif change == "rename-out":
        seed.write_text("seed\n")
        _git(repo, "mv", "seed.txt", "moved.txt")
        created.write_text("valid = True\n")
    elif change == "untracked":
        (repo / "seed.txt.extra").write_text("unrelated\n")
    elif change in ("staged", "staged-restored"):
        other.write_text("staged\n")
        _git(repo, "add", "other.txt")
        if change == "staged-restored":
            other.write_text("other\n")
    elif change == "in-scope-staged-restored":
        _git(repo, "add", "seed.txt")
        seed.write_text("seed\n")
        created.write_text("valid = True\n")
    else:
        created.symlink_to(outside)
        if change == "index-symlink":
            _git(repo, "add", "gen.py")
            created.unlink()
            created.write_text(str(outside))  # Same blob, different mode.

    verify = Mock(side_effect=AssertionError("refused patch reached verification"))
    monkeypatch.setattr(handoff, "build_and_verify", verify)
    checkout, original = _checkout(repo), corpus.latest_spec()
    assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["strict_scope"] is True
    assert summary["status"] == "failed" and summary["landed"] is False
    (row,) = summary["targets"]
    assert row["action"] == "failed" and row["reason"]
    assert row["out_of_scope_changes"] == unauthorized
    verify.assert_not_called()
    assert corpus.latest_spec() == original and not _latest_impls(corpus)
    assert _checkout(repo) == checkout
    assert outside.read_bytes() == b"untouched"


def test_strict_reverifies_the_current_scoped_patch(tmp_path, capsys, monkeypatch):
    repo, corpus, args = _case(tmp_path)
    _git(repo, "add", "seed.txt")
    (repo / "gen.py").write_text("valid = True\n")
    checkout = _checkout(repo)
    verify = Mock(wraps=handoff.build_and_verify)
    monkeypatch.setattr(handoff, "build_and_verify", verify)
    for attempt in (1, 2):
        assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["strict_scope"] is True
        assert summary["status"] == "complete" and verify.call_count == attempt
        (row,) = summary["targets"]
        assert row["action"] == "recorded" and row["verify"] == "success"
        assert row["verification_evidence_ref"]
        assert set(row["files_modified"]) == {"seed.txt", "gen.py"}
        assert _checkout(repo) == checkout
    impl = _latest_impls(corpus)["s0"]
    assert b"+valid = True" in corpus.get_artifact(impl.diff_ref)
    assert json.loads(corpus.get_artifact(impl.transcript_ref))["strict_scope"] is True


def test_strict_tests_require_counts_even_after_an_ordinary_capture(tmp_path, capsys):
    repo, corpus, args = _case(tmp_path, test_command=[sys.executable, "-c", "pass"])
    assert handoff.main([*args, "--slice", "s0"]) == 0
    capsys.readouterr()
    original, checkout = corpus.latest_spec(), _checkout(repo)
    assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == 1
    (row,) = json.loads(capsys.readouterr().out)["targets"]
    assert row["action"] == "failed" and "executed test" in row["reason"]
    assert corpus.latest_spec() == original and _checkout(repo) == checkout


def test_strict_rejects_wrong_change_then_accepts_fix_against_same_check(tmp_path, capsys):
    check = tmp_path / "test_expected_result.py"
    source = (
        "from pathlib import Path\n"
        "def test_expected_result():\n"
        "    assert Path('seed.txt').read_text() == 'edit\\n'\n"
    )
    check.write_text(source)
    repo, corpus, args = _case(
        tmp_path,
        test_command=[sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(check)],
    )
    command = [*args, "--slice", "s0", "--strict-scope"]
    before = corpus.latest_spec()
    (repo / "seed.txt").write_text("wrong\n")
    assert handoff.main(command) == 1
    assert corpus.latest_spec() == before
    capsys.readouterr()
    (repo / "seed.txt").write_text("edit\n")
    assert handoff.main(command) == 0
    (row,) = json.loads(capsys.readouterr().out)["targets"]
    assert row["action"] == "recorded"
    assert check.read_text() == source


def test_strict_tests_accept_real_pytest_passes_with_skips(tmp_path, capsys):
    repo, corpus, args = _case(
        tmp_path,
        test_command=[sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "gen.py"],
    )
    (repo / "gen.py").write_text(
        "import pytest\nfrom pathlib import Path\n"
        "def test_edit(): assert Path('seed.txt').read_text().strip() == 'edit'\n"
        "def test_optional(): pytest.skip()\n"
    )
    assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == 0
    (row,) = json.loads(capsys.readouterr().out)["targets"]
    evidence = json.loads(corpus.get_artifact(row["verification_evidence_ref"]))
    assert evidence["verify"]["values"]["tests_passed"] == 1
    assert evidence["verify"]["values"]["tests_skipped"] == 1


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        (None, 1),
        ({}, 1),
        ({"tests_failed": 0}, 1),
        ({"tests_run": 2, "tests_skipped": 2}, 1),
        ({"tests_run": 2, "tests_skipped": 1, "tests_ignored": 1}, 1),
        ({"tests_run": 2, "tests_skipped": 1}, 0),
        ({"tests_passed": True}, 1),
        ({"tests_passed": 1, "tests_failed": 1}, 1),
        ({"tests_passed": 1, "tests_ignored": 2}, 0),
        ({"tests_passed": 1, "tests_ignored": -1}, 1),
        ({"tests_run": 3, "tests_ignored": 0.5}, 1),
    ],
)
def test_strict_tests_check_the_verify_report_despite_success(
    tmp_path, capsys, monkeypatch, counts, expected,
):
    _, corpus, args = _case(tmp_path, test_command=[sys.executable, "-c", "pass"])
    outcome = _gate_outcome("success")
    build = replace(outcome.build, values={"tests_passed": 7})
    verify = None if counts is None else replace(
        build, role="verify", values=counts, raw_output=json.dumps({"values": counts}).encode()
    )
    gate = Mock(return_value=replace(outcome, build=build, verify=verify))
    monkeypatch.setattr(handoff, "build_and_verify", _contract_aware_gate_stub(gate))
    assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == expected
    gate.assert_called_once()
    (row,) = json.loads(capsys.readouterr().out)["targets"]
    if expected:
        assert row["action"] == "failed" and "executed test" in row["reason"]
        assert not _latest_impls(corpus)
    else:
        assert row["action"] == "recorded" and row["verification_evidence_ref"]


def test_strict_previews_in_scope_rename(tmp_path, capsys):
    repo, corpus, args = _case(tmp_path)
    (repo / "seed.txt").write_text("seed\n")
    _git(repo, "mv", "seed.txt", "gen.py")
    checkout = _checkout(repo)
    assert handoff.main([*args, "--slice", "s0", "--strict-scope", "--dry-run"]) == 0
    summary = json.loads(capsys.readouterr().out)
    (row,) = summary["targets"]
    assert summary["status"] == "dry-run" and row["action"] == "would-record"
    assert "gen.py" in row["files_modified"] and not row["out_of_scope_changes"]
    assert _checkout(repo) == checkout and not _latest_impls(corpus)


def test_strict_rechecks_verified_bytes_at_publication(tmp_path, capsys, monkeypatch):
    repo, corpus, args = _case(tmp_path)
    original, commit = corpus.latest_spec(), Corpus.commit

    def race(self, **kwargs):
        if kwargs.get("implementations"):
            (repo / "seed.txt").write_text("changed after verification\n")
        return commit(self, **kwargs)

    monkeypatch.setattr(Corpus, "commit", race)
    assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    assert (repo / "seed.txt").read_text() == "changed after verification\n"
    assert corpus.latest_spec() == original


def test_strict_requires_a_build_runner(tmp_path, capsys):
    _, corpus, args = _case(tmp_path, build=False)
    assert handoff.main([*args, "--slice", "s0", "--strict-scope"]) == 1
    (row,) = json.loads(capsys.readouterr().out)["targets"]
    assert row["action"] == "failed" and "runner_missing" in row["reason"]
    assert not _latest_impls(corpus)


@pytest.mark.parametrize(
    "target",
    [
        "--slice s0 --skip-verify",
        "--slice s0 --allow-empty",
        "--slice s0 --land",
        "--slice s0 --with-review",
        "--slice s0 --with-breach",
        "--all",
        "--tier t0",
    ],
)
def test_strict_rejects_incompatible_modes(tmp_path, target, monkeypatch, capsys):
    _, corpus, args = _case(tmp_path)
    verify = Mock()
    monkeypatch.setattr(handoff, "build_and_verify", verify)
    with pytest.raises(SystemExit) as error:
        handoff.main([*args, "--strict-scope", *target.split()])
    assert error.value.code == 2
    assert "--strict-scope requires" in capsys.readouterr().err
    verify.assert_not_called()
    assert not _latest_impls(corpus)


def test_default_handoff_still_reports_and_omits_unrelated_edits(tmp_path, capsys):
    repo, corpus, args = _case(tmp_path)
    (repo / "unrelated.txt").write_text("unrelated\n")
    assert handoff.main([*args, "--slice", "s0"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert "strict_scope" not in summary
    (row,) = summary["targets"]
    assert row["action"] == "recorded"
    assert row["out_of_scope_changes"] == ["unrelated.txt"]
    impl = _latest_impls(corpus)["s0"]
    assert "strict_scope" not in json.loads(corpus.get_artifact(impl.transcript_ref))
    diff = corpus.get_artifact(impl.diff_ref)
    assert b"+edit" in diff and b"unrelated" not in diff
