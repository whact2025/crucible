# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The settlement play's note, handed in process to a tier's sink."""

from __future__ import annotations

import json
from pathlib import Path

from tests.test_workflows_breach import (
    ScriptedBackend,
    _authority_cli,
    _breaker_clean,
    _breaker_with_severity_attacks,
    _contract_aware_build_verify_stub,
    _patch_backend,
    _patch_successful_shipping_gate,
    _setup_authority_corpus,
    _setup_corpus,
)

_FACT_KEYS = {
    "final_status",
    "rounds",
    "stripped_count",
    "admitted_not_observed",
    "generated_test_paths_present",
}


def _latest_breach_summary(corpus) -> dict:
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    return json.loads((run_dir / "summary.json").read_text())


def _run_clean_breach(tmp_path: Path, monkeypatch, **kwargs) -> tuple[int, dict]:
    from crucible.workflows.breach import main

    corpus, diff = _setup_corpus(tmp_path)
    _patch_backend(monkeypatch, ScriptedBackend([_breaker_clean()]))
    _patch_successful_shipping_gate(monkeypatch)
    monkeypatch.chdir(tmp_path)
    rc = main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
    ], **kwargs)
    return rc, _latest_breach_summary(corpus)


def test_a_green_settlement_play_is_noted_in_the_sink(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows._flaky_gate_replay import SettlementPlaySink

    sink = SettlementPlaySink()
    rc, summary = _run_clean_breach(
        tmp_path, monkeypatch, settlement_play_sink=sink,
    )

    assert rc == 0
    assert summary["status"] == "no_attacks"
    note = summary["settlement_play_note"]
    assert note == sink.record
    assert sink.outcome is not None
    assert sink.outcome.classification == "success"
    assert note["classification"] == "success"
    assert note["binding_key"] == sink.key
    assert set(note["facts"]) == _FACT_KEYS
    assert note["facts"]["final_status"] == "no_attacks"
    assert note["facts"]["generated_test_paths_present"] is False
    assert not (tmp_path / "tests" / "test_breach.py").exists()


def test_an_authority_bound_settlement_play_gets_a_binding_key(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows._flaky_gate_replay import SettlementPlaySink
    from crucible.workflows.breach import main

    corpus, diff = _setup_authority_corpus(tmp_path)
    authority_args, _ = _authority_cli(tmp_path)
    _patch_backend(monkeypatch, ScriptedBackend([
        _breaker_with_severity_attacks({"style_only": "Low"}, decision="pass"),
    ]))
    _patch_successful_shipping_gate(monkeypatch)
    monkeypatch.chdir(tmp_path)
    sink = SettlementPlaySink()

    assert main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *authority_args,
    ], settlement_play_sink=sink) == 0
    summary = _latest_breach_summary(corpus)
    assert summary["status"] == "no_attacks"
    assert isinstance(sink.key, str) and sink.key.startswith("sha256:")
    assert summary["settlement_play_note"]["binding_key"] == sink.key


def test_without_a_sink_the_summary_has_no_note(tmp_path: Path, monkeypatch):
    rc, summary = _run_clean_breach(tmp_path, monkeypatch)

    assert rc == 0
    assert summary["status"] == "no_attacks"
    assert "settlement_play_note" not in summary


def test_a_sink_that_raises_changes_nothing(tmp_path: Path, monkeypatch):
    class _RaisingSink:
        calls = 0

        def note(self, *args, **kwargs):  # noqa: ARG002
            type(self).calls += 1
            raise RuntimeError("sink fault")

    rc, summary = _run_clean_breach(
        tmp_path, monkeypatch, settlement_play_sink=_RaisingSink(),
    )

    assert _RaisingSink.calls == 1
    assert rc == 0
    assert summary["status"] == "no_attacks"
    assert "settlement_play_note" not in summary


def test_a_red_settlement_play_is_never_noted(tmp_path: Path, monkeypatch):
    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
    from crucible.workflows._flaky_gate_replay import SettlementPlaySink

    corpus, diff = _setup_corpus(tmp_path)
    _patch_backend(monkeypatch, ScriptedBackend([_breaker_clean()]))

    def _red(*_args, **_kwargs):
        return BuildVerifyOutcome(
            "dev_verify_failed",
            build=None,
            verify=None,
            dev_verify=RunnerResult(
                role="dev_verify",
                runner="crucible.products.deepswe.runners.deepswe_dev_verify",
                returncode=1,
                values={"dev_verify_infrastructure_unavailable": 0.0},
                raw_output=b'{"raw_output":"final shipping gate"}',
                stderr=b"",
                duration_s=0.01,
            ),
        )

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_red),
    )
    monkeypatch.chdir(tmp_path)
    sink = SettlementPlaySink()

    assert breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
    ], settlement_play_sink=sink) == 3
    summary = _latest_breach_summary(corpus)
    assert summary["status"] == "inconclusive_post_strip_verify"
    assert "settlement_play_note" not in summary
    assert (sink.key, sink.outcome, sink.record) == (None, None, None)
