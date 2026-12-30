# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Retrieve the latest attached handoff without dispatch or publication."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from assay import Implementation, Spec
from assay.corpus.store import Corpus
from crucible.workflows._gate_evidence import HANDOFF_VERIFICATION_ARTIFACT
from crucible.workflows.handoff import HandoffReceiptError, main, read_handoff
from tests.test_workflows_handoff import MINIMAL_YAML, _init_repo, _spec_with_dag


def _capture(tmp_path: Path, verification: str = "passed"):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "seed.txt").write_text("private-source-marker\n")
    corpus = Corpus(tmp_path / "corpus")
    base = Spec.from_yaml(MINIMAL_YAML)
    if verification == "passed":
        base = replace(base, project_context=replace(
            base.project_context,
            runners={"build": "crucible.common.runners.lang.python"},
            runner_parameters={"build_command": [
                sys.executable, "-c",
                "from pathlib import Path\nassert Path('seed.txt').read_text() != 'seed\\n'",
            ]},
        ))
    corpus.put_spec(base)
    corpus.put_spec(base.with_tier_dag(_spec_with_dag().tier_dag))
    args = ["--skip-verify"] if verification == "waived" else []
    assert main([
        "--spec", str(corpus.spec_dir), "--slice", "s0", "--cwd", str(repo),
        "--note", "private-note-marker", *args,
    ]) == 0
    ref, = corpus.latest_spec().implementation_refs
    return corpus, ref, corpus.get_record(ref, as_type=Implementation)


def test_documented_receipt_example_runs_from_capture(tmp_path, capsys):
    corpus, ref, _ = _capture(tmp_path)
    (tmp_path / "handoff.json").write_text(capsys.readouterr().out, encoding="utf-8")
    page = Path(__file__).resolve().parents[1] / "docs" / "PUBLIC_API.md"
    section = page.read_text(encoding="utf-8").split("## Inspect a direct handoff", 1)[1]
    snippet = section.split("```python\n", 1)[1].split("\n```", 1)[0]
    example = subprocess.run(
        [sys.executable, "-I", "-c", snippet],
        cwd=tmp_path, env={"HOME": str(tmp_path), "PATH": os.defpath},
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(example.stdout) == read_handoff(
        spec_dir=corpus.spec_dir, slice_id="s0", implementation_ref=ref,
    ).to_mapping()


def _inspect(spec_dir, *args):
    return subprocess.run(
        [sys.executable, "-m", "crucible", "handoff", "inspect",
         "--spec", str(spec_dir), "--slice", "s0", *args],
        cwd=spec_dir.parent, capture_output=True, text=True, timeout=30, check=False,
    )


def _snapshot(root):
    return {
        path.relative_to(root): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.mark.parametrize("verification, rc", [("passed", 0), ("waived", 1), ("unavailable", 1)])
def test_fresh_client_reads_exact_receipt_without_writes(tmp_path, verification, rc):
    corpus, ref, impl = _capture(tmp_path, verification)
    spec, digest = corpus.get_spec_with_digest(corpus.latest_spec().version)
    # An orphan may be newer on disk but has no authority over this slice.
    corpus.put_record(replace(impl, classification="pending_gates"), kind="implementations")
    before = _snapshot(corpus.spec_dir)
    receipt = read_handoff(spec_dir=corpus.spec_dir, slice_id="s0")
    assert receipt.to_mapping() == {
        "schema_version": "crucible.handoff-receipt.v1",
        "spec_version": spec.version,
        "spec_digest": digest,
        "tier_id": "t0",
        "slice_id": "s0",
        "implementation_ref": ref,
        "diff_ref": impl.diff_ref,
        "verification_evidence_ref": impl.artifacts[HANDOFF_VERIFICATION_ARTIFACT],
        "verification": verification,
    }
    inspected = _inspect(corpus.spec_dir, "--implementation-ref", str(ref))
    assert inspected.returncode == rc
    assert json.loads(inspected.stdout) == receipt.to_mapping()
    for marker in ("private-source-marker", "private-note-marker"):
        assert marker not in inspected.stdout + inspected.stderr
    assert _snapshot(corpus.spec_dir) == before


@pytest.mark.parametrize("change", ["pending_gates", "hard_fail_gate", "tier", "corrupt"])
def test_latest_attempt_cannot_be_bypassed(tmp_path, change):
    corpus, old_ref, impl = _capture(tmp_path)
    if change == "tier":
        newer = replace(impl, execution=replace(impl.execution, recipe="tier"))
    else:
        status = "pending_gates" if change == "corrupt" else change
        newer = replace(impl, classification=status)
    committed = corpus.commit(implementations=(newer,))
    if change == "corrupt":
        latest = committed.refs.implementation_refs[0]
        _artifact(corpus, latest).write_bytes(b"corrupt")
    for requested in (None, old_ref):
        with pytest.raises(HandoffReceiptError):
            read_handoff(spec_dir=corpus.spec_dir, slice_id="s0", implementation_ref=requested)
    assert _inspect(corpus.spec_dir, "--implementation-ref", str(old_ref)).returncode == 2


def _artifact(corpus, ref):
    path, = (corpus.spec_dir / "artifacts").rglob(f"{str(ref).split(':')[1]}.bin")
    return path


@pytest.mark.parametrize("change", ["intent", "diff", "verification", "runner"])
def test_missing_or_stale_evidence_is_not_a_receipt(tmp_path, change):
    from crucible.workflows._gate_evidence import load_verification_evidence

    corpus, _, impl = _capture(tmp_path)
    evidence_ref = impl.artifacts[HANDOFF_VERIFICATION_ARTIFACT]
    if change == "intent":
        corpus.commit(transform=lambda spec: replace(spec, intent="new objective"))
    elif change == "runner":
        evidence = load_verification_evidence(corpus, str(evidence_ref))
        _artifact(corpus, evidence.build.raw_output_ref).unlink()
    else:
        _artifact(corpus, impl.diff_ref if change == "diff" else evidence_ref).unlink()
    with pytest.raises(HandoffReceiptError):
        read_handoff(spec_dir=corpus.spec_dir, slice_id="s0")


def test_inspection_does_not_initialize_a_missing_corpus(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(HandoffReceiptError):
        read_handoff(spec_dir=missing, slice_id="s0")
    assert _inspect(missing).returncode == 2
    assert not missing.exists()
    missing.mkdir()
    with pytest.raises(HandoffReceiptError):
        read_handoff(spec_dir=missing, slice_id="s0")
    assert not list(missing.iterdir())


def test_inspection_rejects_another_pin_or_mutating_flags(tmp_path):
    corpus, ref, _ = _capture(tmp_path)
    before = _snapshot(corpus.spec_dir)
    for args in (("--implementation-ref", "other"), ("--land",), ("--skip-verify",)):
        result = _inspect(corpus.spec_dir, *args)
        assert result.returncode == 2
        assert not result.stdout and str(ref) not in result.stderr
    assert _snapshot(corpus.spec_dir) == before


def test_inspection_cannot_return_a_stale_spec(tmp_path, monkeypatch):
    from crucible.workflows import _handoff_receipt

    corpus, _, _ = _capture(tmp_path)
    read_history = _handoff_receipt._attached_implementation_history

    def advance_spec(store, spec):
        history = read_history(store, spec)
        corpus.commit(transform=lambda current: replace(current, intent="changed during read"))
        return history

    monkeypatch.setattr(_handoff_receipt, "_attached_implementation_history", advance_spec)
    with pytest.raises(HandoffReceiptError, match="Spec changed"):
        read_handoff(spec_dir=corpus.spec_dir, slice_id="s0")


def test_inspection_refuses_an_empty_patch(tmp_path, monkeypatch):
    corpus, _, impl = _capture(tmp_path)
    read = Corpus.get_artifact_bounded

    def empty_patch(store, key, *, max_bytes):
        if key == impl.diff_ref:
            return b""
        return read(store, key, max_bytes=max_bytes)

    monkeypatch.setattr(Corpus, "get_artifact_bounded", empty_patch)
    with pytest.raises(HandoffReceiptError, match="empty"):
        read_handoff(spec_dir=corpus.spec_dir, slice_id="s0")
