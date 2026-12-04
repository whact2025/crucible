# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Admitted, not observed in the Rust, Go and JavaScript lanes, in a task
container.

The locked preflight is replaced by one that names the lane and its
generated file(s), as the Rust several-package tests do; no Cargo, Go,
Node, container or model runs. Gates are deterministic stubs returning the
runner-owned records the exact observers emit.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from crucible.workflows import breach as breach_mod
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

from .test_workflows_breach import _breach_run_files, _implementation_response
from .test_workflows_breach_rust_packages import _in_container, _targets
from .test_workflows_breach_unobserved_flow import (
    SAFETY,
    _admission,
    _defender_calls,
    _judge_pass,
    _patch_gates,
    _run,
    _setup,
)
from .test_workflows_breach import _finding, _review_v2


def _dev_outcome(*records: dict, classification: str = "success",
                 returncode: int = 0) -> BuildVerifyOutcome:
    values = {"dev_verify_structurally_valid": 1.0}
    payload = {
        "values": values,
        "raw_output": "\n".join(str(record["line"]) for record in records),
        "test_observations": list(records),
    }
    return BuildVerifyOutcome(
        classification,
        build=None,
        verify=None,
        dev_verify=RunnerResult(
            role="dev_verify",
            runner="crucible.products.deepswe.runners.deepswe_dev_verify",
            returncode=returncode,
            values=values,
            raw_output=json.dumps(payload).encode("utf-8"),
            stderr=b"",
            duration_s=0.01,
        ),
    )


def _patch_lane(
    monkeypatch, *, language: str, rel: str, targets=(),
) -> None:
    original = breach_mod._prepare_breach_execution
    several = len(targets) > 1

    def _prepare(**kwargs):
        preflight = original(**kwargs)
        replaced = dict(
            language=language,
            test_file=Path.cwd() / rel,
            test_file_relative=rel,
        )
        if language == "rust":
            replaced.update(
                rust_selection=breach_mod._RustRunnerSelection(
                    crate=None if several else targets[0].package,
                    packages=(
                        tuple(t.package for t in targets) if several else ()
                    ),
                ),
                rust_targets=tuple(targets) if several else (),
            )
        return dataclasses.replace(preflight, **replaced)

    monkeypatch.setattr(breach_mod, "_prepare_breach_execution", _prepare)


def _final_gate(check):
    def _gate(_kwargs):
        if check():
            return _dev_outcome()
        return _dev_outcome(classification="dev_verify_failed", returncode=1)

    return _gate


# ----------------------------------------------------------------------
# Rust
# ----------------------------------------------------------------------

_RUST_SAFETY = (
    "#[test]\nfn test_race_a() {\n    assert_eq!(1, 1);\n}\n\n"
    f'#[test]\n#[ignore = "{SAFETY}"]\n'
    "fn test_race_b() {\n    panic!(\"not run\");\n}\n"
)
_RUST_PASSING = "#[test]\nfn test_race_c() {\n    assert_eq!(2, 2);\n}\n"


def _rust_record(aid: str, status: str, package: str) -> dict:
    line = (
        f"test test_{aid} ... ignored, {SAFETY}"
        if status == "not_observed" else f"test test_{aid} ... ok"
    )
    return {
        "language": "rust",
        "id": f"test_{aid}",
        "status": status,
        "line": line,
        "package": f"{package}-pkg",
        "test_file": f"crates/{package}/tests/breach_round.rs",
    }


def _no_safety_in(tmp_path: Path, *rels: str):
    return lambda: all(
        not (tmp_path / rel).exists()
        or "SAFETY" not in (tmp_path / rel).read_text(encoding="utf-8")
        for rel in rels
    )


def test_rust_safety_ignore_in_a_container_proceeds_and_strips(
    tmp_path: Path, monkeypatch,
):
    targets = _targets(tmp_path, ("alpha",))
    rel = targets[0].test_file_rel
    _in_container(monkeypatch)
    _patch_lane(monkeypatch, language="rust", rel=rel, targets=targets)
    records = (
        _rust_record("race_a", "passed", "alpha"),
        _rust_record("race_b", "not_observed", "alpha"),
    )
    corpus, diff, authority_args, scripted, calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{rel: _RUST_SAFETY}],
        gates=[
            _dev_outcome(*records, classification="dev_verify_failed",
                         returncode=1),
            _dev_outcome(*records, classification="dev_verify_failed",
                         returncode=1),
            _final_gate(_no_safety_in(tmp_path, rel)),
        ],
    )

    assert _run(corpus, diff, authority_args) == 0

    assert _defender_calls(scripted) == []
    summary, _outcome, _events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    (record,) = summary["admitted_not_observed"]
    assert record["lane"] == "rust"
    assert record["test_file"] == rel
    assert record["post_fix_line"] == f"test test_race_b ... ignored, {SAFETY}"
    assert record["stripped"] is True
    shipped = (tmp_path / rel).read_text(encoding="utf-8")
    assert "test_race_b" not in shipped and "#[ignore" not in shipped
    assert "fn test_race_a()" in shipped
    assert len(calls) - 1 == 3


def test_rust_several_packages_strip_only_the_file_of_the_node(
    tmp_path: Path, monkeypatch,
):
    targets = _targets(tmp_path, ("alpha", "beta"))
    alpha, beta = (target.test_file_rel for target in targets)
    _in_container(monkeypatch)
    _patch_lane(monkeypatch, language="rust", rel=alpha, targets=targets)
    alpha_source = _RUST_PASSING.replace("race_c", "race_a")
    records = (
        _rust_record("race_a", "passed", "alpha"),
        _rust_record("race_b", "not_observed", "beta"),
    )
    beta_source = (
        "#[test]\nfn test_race_d() {\n    assert_eq!(3, 3);\n}\n\n"
        f'#[test]\n#[ignore = "{SAFETY}"]\n'
        "fn test_race_b() {\n    panic!(\"not run\");\n}\n"
    )
    corpus, diff, authority_args, _scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{alpha: alpha_source, beta: beta_source}],
        gates=[
            _dev_outcome(*records),
            _dev_outcome(*records),
            _final_gate(_no_safety_in(tmp_path, alpha, beta)),
        ],
    )

    assert _run(corpus, diff, authority_args) == 0

    summary, _outcome, _events = _breach_run_files(corpus)
    (record,) = summary["admitted_not_observed"]
    assert record["test_file"] == beta
    assert (tmp_path / alpha).read_text(encoding="utf-8") == alpha_source
    shipped_beta = (tmp_path / beta).read_text(encoding="utf-8")
    assert "test_race_b" not in shipped_beta
    assert "fn test_race_d()" in shipped_beta


# ----------------------------------------------------------------------
# Go (F5): the strip leaves an import only the stripped body used; the
# unchanged final gate refuses and the breach restores
# ----------------------------------------------------------------------

_GO_FILE = "widget/breach_test.go"
_GO_SOURCE = (
    "package widget\n\n"
    "import (\n\t\"os\"\n\t\"testing\"\n)\n\n"
    "func TestBreachRaceA(t *testing.T) {\n"
    "\tif 1 != 1 {\n\t\tt.Fatal(\"unreachable\")\n\t}\n}\n\n"
    "func TestBreachRaceB(t *testing.T) {\n"
    f"\tt.Skip(\"{SAFETY}\")\n"
    "\t_ = os.RemoveAll(\"scratch\")\n}\n"
)


def _go_record(test: str, status: str) -> dict:
    action = {"passed": "pass", "not_observed": "skip"}[status]
    return {
        "language": "go",
        "id": f"example.invalid/widget::{test}",
        "status": status,
        "line": json.dumps({
            "Action": action,
            "Package": "example.invalid/widget",
            "Test": test,
        }),
    }


def _go_compiles(tmp_path: Path):
    def _check() -> bool:
        text = (tmp_path / _GO_FILE).read_text(encoding="utf-8")
        body = text.split(")\n", 1)[1]
        return '"os"' not in text or "os." in body

    return _check


def test_go_strip_that_orphans_an_import_fails_closed_with_a_restore(
    tmp_path: Path, monkeypatch,
):
    _in_container(monkeypatch)
    _patch_lane(monkeypatch, language="go", rel=_GO_FILE)
    records = (
        _go_record("TestBreachRaceA", "passed"),
        _go_record("TestBreachRaceB", "not_observed"),
    )
    final_gate_saw: list[str] = []

    def _final(_kwargs):
        final_gate_saw.append(
            (tmp_path / _GO_FILE).read_text(encoding="utf-8")
        )
        return _final_gate(_go_compiles(tmp_path))(_kwargs)

    corpus, diff, authority_args, _scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_pass("race_a", "race_b"),
        ],
        writes=[{_GO_FILE: _GO_SOURCE}],
        gates=[_dev_outcome(*records), _dev_outcome(*records), _final],
    )

    assert _run(corpus, diff, authority_args) == 3

    summary, _outcome, _events = _breach_run_files(corpus)
    assert summary["status"] == "inconclusive_post_strip_verify"
    # The node was stripped (the post-strip check passed) and the import
    # stayed, so the final gate ran on a file that no longer compiles.
    (seen,) = final_gate_saw
    assert "TestBreachRaceB" not in seen and '"os"' in seen
    assert not (tmp_path / _GO_FILE).exists()
    assert "admitted_not_observed_count" not in summary


# ----------------------------------------------------------------------
# JavaScript (F2): a node both dismissed and exempt is still stripped
# ----------------------------------------------------------------------

_JS_FILE = "tests/breach.test.js"
_JS_SOURCE = (
    "test('race_a', () => {\n  expect(1).toBe(1);\n});\n\n"
    f"// {SAFETY}\n"
    "// and would need a network the gate does not have\n"
    "test.skip('race_b', () => {\n  expect(true).toBe(false);\n});\n"
)


def _js_record(aid: str, status: str) -> dict:
    return {
        "language": "javascript",
        "id": f"{_JS_FILE}::{aid}",
        "status": status,
        "line": json.dumps(
            {
                "status": "passed" if status == "passed" else "pending",
                "title": aid,
            },
            sort_keys=True,
        ),
    }


def _judge_dismisses_and_keeps(dismissed: str, kept: str) -> str:
    return _review_v2(
        "pass",
        "No confirmed blocking attack remains.",
        [
            _finding(
                finding_id=f"{kept}_ruled",
                criterion_id="attack_execution",
                severity="Medium",
                disposition="addressed",
                category="surviving_test",
                excerpt=f'"attack_id":"{kept}"',
                targets=[kept],
            ),
            _finding(
                finding_id=f"{dismissed}_dismissed",
                criterion_id="attack_execution",
                severity="Medium",
                disposition="dismissed",
                category="dismissed_attack",
                excerpt=f'"attack_id":"{dismissed}"',
                targets=[dismissed],
            ),
        ],
        sources_reviewed=[
            "artifact", f"prior:breaker:{kept}", f"prior:breaker:{dismissed}",
        ],
    )


def test_javascript_node_dismissed_and_exempt_is_stripped_once(
    tmp_path: Path, monkeypatch,
):
    monkeypatch.setattr(
        breach_mod,
        "_load_deepswe_metadata",
        lambda _path: {
            "container_id": "cid",
            "language": "javascript",
            breach_mod.DEEPSWE_CLEAN_PARSER_KIND_KEY: "jest",
        },
    )
    monkeypatch.setattr(
        breach_mod, "validate_breach_observation_runner",
        lambda *args, **kwargs: None,
    )

    def _persist(test_file, new_source, container_id, container_path):
        Path(test_file).write_text(new_source, encoding="utf-8")

    monkeypatch.setattr(breach_mod, "_persist_stripped", _persist)
    _patch_lane(monkeypatch, language="javascript", rel=_JS_FILE)
    records = (_js_record("race_a", "passed"), _js_record("race_b", "not_observed"))
    corpus, diff, authority_args, _scripted, _calls = _setup(
        tmp_path, monkeypatch,
        [
            *_admission("race_a", "race_b"),
            _implementation_response(),
            _judge_dismisses_and_keeps("race_b", "race_a"),
        ],
        writes=[{_JS_FILE: _JS_SOURCE}],
        gates=[
            _dev_outcome(*records),
            _dev_outcome(*records),
            _final_gate(_no_safety_in(tmp_path, _JS_FILE)),
        ],
    )

    assert _run(corpus, diff, authority_args) == 0

    summary, _outcome, _events = _breach_run_files(corpus)
    assert summary["rounds"][0]["dismissed_attack_ids"] == ["race_b"]
    # The dismissed locator does not match ``test.skip``; the exempt strip
    # removed the node and its whole comment block.
    assert summary["stripped_dismissed_tests"] == 0
    assert summary["stripped_admitted_not_observed_tests"] == 1
    (record,) = summary["admitted_not_observed"]
    assert record["stripped"] is True and record["lane"] == "javascript"
    assert record["reason_text"] == (
        f"{SAFETY} and would need a network the gate does not have"
    )
    shipped = (tmp_path / _JS_FILE).read_text(encoding="utf-8")
    assert "race_b" not in shipped and "//" not in shipped
    assert "test('race_a'" in shipped


def test_dismissed_strip_removing_the_node_leaves_nothing_for_the_exempt_strip(
    tmp_path: Path,
):
    """Python: the dismissed strip removes the node; the exempt strip finds
    no node left, strips nothing, and the check passes."""

    path = tmp_path / "tests" / "test_breach.py"
    path.parent.mkdir()
    path.write_text(
        "import pytest\n\n\n"
        f'@pytest.mark.skip(reason="{SAFETY}")\n'
        "def test_race_b():\n    assert False\n",
        encoding="utf-8",
    )
    assert breach_mod._strip_dismissed_tests(
        path, {"race_b"}, language="python",
    ) == 1
    assert breach_mod._strip_admitted_not_observed(
        {"race_b": "tests/test_breach.py"},
        {"tests/test_breach.py": path},
        language="python",
        container_id=None,
        lib0=False,
    ) == 0


def test_exempt_strip_check_raises_on_an_unknown_file(tmp_path: Path):
    path = tmp_path / "breach.test.js"
    path.write_text(_JS_SOURCE, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown file"):
        breach_mod._strip_admitted_not_observed(
            {"race_b": "x.js"},
            {"breach.test.js": path},
            language="javascript",
            container_id=None,
            lib0=False,
        )
    assert path.read_text(encoding="utf-8") == _JS_SOURCE


def test_exempt_strip_check_raises_on_a_node_left_in_place(tmp_path: Path):
    """A supported lane whose node the exempt strip cannot remove: the
    ``.skip`` node is nested (not at column 0), so the skip locator does not
    match it, while the node count still finds it. The post-strip check,
    not the strip, raises."""

    source = _JS_SOURCE.replace(
        f"// {SAFETY}\n// and would need a network the gate does not have\n"
        "test.skip('race_b', () => {\n  expect(true).toBe(false);\n});\n",
        "describe('group', () => {\n"
        f"  // {SAFETY}\n"
        "  test.skip('race_b', () => {\n    expect(true).toBe(false);\n  });\n"
        "});\n",
    )
    assert source != _JS_SOURCE
    path = tmp_path / "breach.test.js"
    path.write_text(source, encoding="utf-8")
    assert breach_mod._strip_exempt_tests(
        path, {"race_b"}, language="javascript",
    ) == 0
    with pytest.raises(ValueError, match="still present"):
        breach_mod._strip_admitted_not_observed(
            {"race_b": "breach.test.js"},
            {"breach.test.js": path},
            language="javascript",
            container_id=None,
            lib0=False,
        )
    assert path.read_text(encoding="utf-8") == source
