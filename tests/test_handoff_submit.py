# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""The first reply and every replay must describe the same durable, current work."""

import json
from unittest.mock import Mock

import pytest

from crucible.workflows import handoff
from crucible.workflows import _handoff_requests, _outcome
from tests.test_handoff_scope import _case, _git


def _preview(tmp_path, capsys):
    repo, corpus, args = _case(tmp_path)
    assert handoff.main([*args, "--slice", "s0", "--strict-scope", "--dry-run"]) == 0
    row, = json.loads(capsys.readouterr().out)["targets"]
    return corpus, dict(
        spec_dir=corpus.spec_dir, cwd=repo, slice_id="s0", request_id="first",
        expected_spec_ref=row["spec_ref"], candidate_ref=row["candidate_ref"],
    )


def test_preview_withholds_request_pins_at_an_unexpected_base(tmp_path, capsys):
    repo, _, args = _case(tmp_path)
    _git(repo, "commit", "--allow-empty", "-m", "different base")
    assert handoff.main([*args, "--slice", "s0", "--strict-scope", "--dry-run"]) == 0
    row, = json.loads(capsys.readouterr().out)["targets"]
    assert row["submission_blocked"] and "candidate_ref" not in row and "spec_ref" not in row


def test_stale_candidate_on_first_arrival_never_starts_a_gate(tmp_path, capsys, monkeypatch):
    corpus, request = _preview(tmp_path, capsys)
    (request["cwd"] / "seed.txt").write_text("changed after preview\n")
    gate = Mock()
    monkeypatch.setattr(handoff, "build_and_verify", gate)
    with pytest.raises(handoff.RequestConflict):
        handoff.submit_handoff(**request)
    gate.assert_not_called()
    assert not corpus.latest_spec().implementation_refs
    assert not capsys.readouterr().out


def test_exact_parent_is_required_even_if_only_evidence_changed(tmp_path, capsys, monkeypatch):
    corpus, request = _preview(tmp_path, capsys)
    original = handoff._persist_implementation_guarded

    def advance(store, impl, **kwargs):
        store.commit(transform=lambda spec: spec)
        return original(store, impl, **kwargs)

    monkeypatch.setattr(handoff, "_persist_implementation_guarded", advance)
    before = corpus.latest_spec()
    with pytest.raises(handoff.RequestUncertain):
        handoff.submit_handoff(**request)
    after = corpus.latest_spec()
    assert after.version == before.version + 1 and not after.implementation_refs
    assert not capsys.readouterr().out


@pytest.mark.parametrize(("file", "workspace_change"), [
    ("summary", None), ("run_manifest", None), ("result", None), ("outcome", None),
    ("run_manifest", {"binding": "implicit_ambient_legacy"}),
    ("run_manifest", {"root": "/other-checkout"}),
    ("run_manifest", {"git_root": "/other-checkout"}),
    ("run_manifest", {"commit": "0" * 40}),
    ("run_manifest", {"identity_complete": False}),
    ("run_manifest", {"workspace_state_complete": False}),
    ("run_manifest", {"workspace_state_sha256": "sha256:" + "0" * 64}),
])
def test_mixed_terminal_cannot_become_the_first_reply(
    tmp_path, capsys, monkeypatch, file, workspace_change,
):
    corpus, request = _preview(tmp_path, capsys)
    finalize = _outcome.finalize_run

    def mixed(path, **kwargs):
        outcome = finalize(path, **kwargs)
        record = path / f"{file}.json"
        data = json.loads(record.read_text())
        if workspace_change:
            data["provenance"]["source"]["workspace"].update(workspace_change)
        elif file == "summary":
            data["targets"][0]["diff_ref"] = request["candidate_ref"]
        elif file == "run_manifest":
            data["provenance"]["inputs"]["directives"] = {}
        elif file == "result":
            data["duration_s"] = -1.0
        else:
            data["refs"].append(data["refs"][0])
        record.write_text(json.dumps(data))
        return outcome

    monkeypatch.setattr(_outcome, "finalize_run", mixed)
    with pytest.raises(handoff.RequestUncertain):
        handoff.submit_handoff(**request)
    assert len(corpus.latest_spec().implementation_refs) == 1
    assert not capsys.readouterr().out
    gate = Mock()
    monkeypatch.setattr(handoff, "build_and_verify", gate)
    with pytest.raises(handoff.RequestUncertain):
        handoff.submit_handoff(**request)
    gate.assert_not_called()


def test_failure_to_publish_receipt_never_repeats_attachment(tmp_path, capsys, monkeypatch):
    corpus, request = _preview(tmp_path, capsys)
    with monkeypatch.context() as context:
        context.setattr(_handoff_requests._Claim, "complete", Mock(side_effect=OSError))
        with pytest.raises(handoff.RequestUncertain):
            handoff.submit_handoff(**request)
    spec = corpus.latest_spec()
    assert len(spec.implementation_refs) == 1
    with pytest.raises(handoff.RequestUncertain):
        handoff.submit_handoff(**request)
    assert corpus.latest_spec() == spec
    assert not capsys.readouterr().out


@pytest.mark.parametrize("change", ["result", "unrelated", "spec", "missing", "other_id_input"])
def test_replay_needs_unchanged_evidence_and_scope(tmp_path, capsys, monkeypatch, change):
    corpus, request = _preview(tmp_path, capsys)
    receipt = handoff.submit_handoff(**request)
    assert receipt.verification == "passed"
    operation, = [
        summary.parent for summary in (corpus.spec_dir / "runs").glob("*/summary.json")
        if "request_ref" in json.loads(summary.read_text())
    ]
    if change == "result":
        path = operation / "result.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif change == "unrelated":
        (request["cwd"] / "other.txt").write_text("new unrelated change")
    elif change == "spec":
        corpus.commit(transform=lambda spec: spec)
    elif change == "missing":
        (operation / "outcome.json").unlink()
    else:
        request["slice_id"] = "another-slice"
    before = corpus.latest_spec()
    gate = Mock()
    monkeypatch.setattr(handoff, "build_and_verify", gate)
    with pytest.raises((handoff.RequestConflict, handoff.RequestUncertain)):
        handoff.submit_handoff(**request)
    gate.assert_not_called()
    assert corpus.latest_spec() == before
    assert not capsys.readouterr().out
