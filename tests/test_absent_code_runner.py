# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The absence probe of the DeepSWE Rust runner and its workflow-owned keys."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from crucible.common.runners import absent_code as ac
from crucible.products.deepswe.runners import deepswe_dev_verify as dv

from .test_deepswe_dev_verify import (
    _ATTACK_FILE,
    _ATTACK_FILE_ERRORS,
    _LISTING,
    _located,
    _one_package_parameters,
    _params,
    _run,
)

_PROBE = "cd /app && cargo test -p alpha-pkg --no-run --message-format=json"
_PROBE_STDOUT = "\n".join((
    json.dumps({
        "reason": "compiler-message",
        "message": {
            "level": "error",
            "message": "cannot find function `rank_by` in crate `alpha`",
            "code": {"code": "E0425"},
            "spans": [{
                "file_name": _ATTACK_FILE,
                "line_start": 4,
                "line_end": 4,
                "is_primary": True,
            }],
            "children": [],
        },
    }),
    json.dumps({"reason": "build-finished", "success": False}),
)) + "\n"


def _exec(monkeypatch, listing: tuple[int, str, str]) -> list[str]:
    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if command == _LISTING:
            return listing
        if command == _PROBE:
            return 101, _PROBE_STDOUT, "   Compiling alpha-pkg\n"
        raise AssertionError(f"unexpected contained command: {command}")

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    return calls


def test_probe_carries_the_compiler_record_and_leaves_the_records(
    monkeypatch,
) -> None:
    _exec(monkeypatch, (101, "", _ATTACK_FILE_ERRORS))
    plain = dv._rust_exact_observations("candidate", _one_package_parameters())

    calls = _exec(monkeypatch, (101, "", _ATTACK_FILE_ERRORS))
    diagnostics: list[dict] = []
    probed = dv._rust_exact_observations(
        "candidate",
        _one_package_parameters(breach_rust_absence_probe=True),
        absence_diagnostics=diagnostics,
    )

    assert probed == plain
    assert calls == [_LISTING, _PROBE]
    assert diagnostics == [ac.parse_cargo_json_diagnostics(
        _PROBE_STDOUT, 101, test_file=_ATTACK_FILE,
    )]
    assert diagnostics[0]["complete"] is True
    assert diagnostics[0]["errors"][0]["code"] == "E0425"


def test_probe_record_rides_in_the_runner_payload(monkeypatch) -> None:
    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if command.endswith("-- --list"):
            return 101, "", _ATTACK_FILE_ERRORS
        if "--message-format=json" in command:
            return 101, _PROBE_STDOUT, ""
        return 101, "", _ATTACK_FILE_ERRORS

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    parameters = _params(language="rust")
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["race_a", "race_b"],
        "breach_test_file": _ATTACK_FILE,
        "breach_rust_isolate_discovery": True,
    })
    rc_plain, plain = _run(parameters)
    plain_calls = list(calls)
    calls.clear()

    rc, payload = _run({**parameters, "breach_rust_absence_probe": True})

    assert rc == rc_plain
    assert payload[ac.ABSENCE_DIAGNOSTICS_KEY]["errors"][0]["code"] == "E0425"
    assert ac.ABSENCE_DIAGNOSTICS_KEY not in plain
    assert {
        key: value for key, value in payload.items()
        if key not in {ac.ABSENCE_DIAGNOSTICS_KEY, "wall_seconds"}
    } == {key: value for key, value in plain.items() if key != "wall_seconds"}
    assert calls == [*plain_calls[:2], calls[2], *plain_calls[2:]]
    assert calls[2].endswith("--no-run --message-format=json")
    assert not any("--message-format=json" in command for command in plain_calls)


@pytest.mark.parametrize(
    "changes",
    [
        {"breach_rust_absence_probe": "yes"},
        {"breach_rust_absence_probe": False},
        {"breach_rust_absence_probe": True,
         "breach_rust_isolate_discovery": None},
        {"breach_rust_absence_probe": True, "breach_rust_targets": []},
    ],
    ids=["not_true", "false", "without_isolate", "with_targets"],
)
def test_probe_key_outside_its_one_form_is_refused_before_any_exec(
    monkeypatch, changes: dict,
) -> None:
    calls = _exec(monkeypatch, (101, "", _ATTACK_FILE_ERRORS))

    with pytest.raises(ValueError, match="breach_rust_absence_probe"):
        dv._rust_exact_observations(
            "candidate",
            _one_package_parameters(**changes),
            absence_diagnostics=[],
        )
    assert calls == []


def test_without_the_probe_key_nothing_more_runs(monkeypatch) -> None:
    calls = _exec(monkeypatch, (101, "", _ATTACK_FILE_ERRORS))
    diagnostics: list[dict] = []

    dv._rust_exact_observations(
        "candidate", _one_package_parameters(), absence_diagnostics=diagnostics,
    )

    assert calls == [_LISTING]
    assert diagnostics == []


def test_a_listing_failing_outside_the_attack_file_is_refused_as_today(
    monkeypatch,
) -> None:
    stderr = (
        _located("error[E0308]: mismatched types", "crates/alpha/src/lib.rs")
        + "error: could not compile `alpha-pkg` (lib) due to 1 previous "
        "error\n"
    )
    calls = _exec(monkeypatch, (101, "", stderr))
    diagnostics: list[dict] = []

    with pytest.raises(ValueError, match="cargo test discovery failed"):
        dv._rust_exact_observations(
            "candidate",
            _one_package_parameters(breach_rust_absence_probe=True),
            absence_diagnostics=diagnostics,
        )
    assert calls == [_LISTING]
    assert diagnostics == []


# ----------------------------------------------------------------------
# The held-out suite play keeps the single-thread command
# ----------------------------------------------------------------------


def test_held_out_suite_play_keeps_the_single_thread_command() -> None:
    observed = dv._rust_breach_command({
        "crate": "alpha-pkg",
        "breach_observations": True,
        "breach_attack_ids": ["race_a"],
        "breach_test_file": _ATTACK_FILE,
    })
    held_out = dv._rust_breach_command({
        "crate": "alpha-pkg",
        "breach_rust_held_out_suite": True,
    })

    assert held_out == observed == (
        "cd /app && cargo build --quiet -p alpha-pkg && "
        "cargo test -p alpha-pkg --no-fail-fast -- --test-threads=1"
    )
    assert dv._rust_breach_command({"crate": "alpha-pkg"}) == (
        "cd /app && cargo build --quiet -p alpha-pkg && "
        "cargo test -p alpha-pkg --no-fail-fast"
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"breach_rust_held_out_suite": "yes"},
        {"breach_rust_held_out_suite": True, "breach_observations": True},
        {
            "breach_rust_held_out_suite": True,
            "breach_rust_packages": ["alpha-pkg", "beta-pkg"],
        },
    ],
    ids=["not_true", "with_observations", "several_packages"],
)
def test_held_out_suite_key_outside_its_one_form_is_refused(parameters) -> None:
    with pytest.raises(ValueError, match="breach_rust_held_out_suite"):
        dv._rust_breach_command(parameters)


# ----------------------------------------------------------------------
# Both keys are workflow-owned everywhere else
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "key", [ac.ABSENCE_PROBE_PARAMETER, ac.HELD_OUT_SUITE_PARAMETER],
)
def test_no_spec_layer_or_host_runner_accepts_the_keys(
    tmp_path: Path, key: str,
) -> None:
    from crucible.common.runners.lang.rust import _build_cmd
    from crucible.common.runners.parameters import for_language, validate_static
    from crucible.workflows import breach as breach_mod

    for parameters in (
        {key: True},
        {"per_language": {"rust": {key: True}}},
        {"per_slice": {"first": {key: True}}},
        {"per_slice": {"first": {"per_language": {"rust": {key: True}}}}},
    ):
        with pytest.raises(ValueError, match="workflow-owned"):
            validate_static(parameters)
    with pytest.raises(ValueError, match="workflow-owned"):
        for_language({"per_language": {"rust": {key: True}}}, "rust")
    with pytest.raises(ValueError, match="several-package keys"):
        _build_cmd({key: True})
    for layer in ({key: True}, {"per_language": {"rust": {key: True}}}):
        with pytest.raises(ValueError, match="workflow-owned at the Rust breach"):
            breach_mod.validate_breach_rust_parameters(layer, cwd=str(tmp_path))
    sealed = breach_mod.seal_breach_rust_parameters(
        {key: True, "per_language": {"rust": {key: True}}},
        cwd=str(tmp_path),
        selection=breach_mod._RustRunnerSelection(crate="alpha-pkg"),
    )
    assert key not in sealed
    assert key not in sealed["per_language"]["rust"]


def test_checkpoint_fingerprint_binds_the_absence_module(
    tmp_path: Path, monkeypatch,
) -> None:
    from crucible.workflows import deepswe as wf

    from .test_workflows_deepswe import _build_corpus

    manifest = _build_corpus(tmp_path)
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement", "--planner-count", "1",
    ])
    inst = wf._load_and_filter(ns)[0]
    baseline = wf._deepswe_checkpoint_fingerprint(
        inst, args=ns, child_budget_usd=3.0,
    )
    original = wf.file_digest

    def _changed(path):
        digest = original(path)
        if Path(path).as_posix().endswith("common/runners/absent_code.py"):
            return {**digest, "sha256": "b" * 64}
        return digest

    monkeypatch.setattr(wf, "file_digest", _changed)

    assert wf._deepswe_checkpoint_fingerprint(
        inst, args=ns, child_budget_usd=3.0,
    ) != baseline
