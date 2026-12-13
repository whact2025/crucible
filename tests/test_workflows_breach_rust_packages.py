# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Breach rounds over a Rust diff that touches several Cargo packages.

The child is driven through ``main`` with the scripted backend of the
breach tests. Its locked preflight is replaced by one that names the
generated targets the several-package proof would return, so no Cargo,
container or model runs; the gates are deterministic stubs that return the
per-target records the DeepSWE observer emits.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from crucible.workflows import breach as breach_mod
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

from .test_workflows_breach import (
    ScriptedBackend,
    _breach_run_files,
    _breaker_with_attacks,
    _build_break_envelope,
    _contract_aware_build_verify_stub,
    _finding,
    _implementation_response,
    _patch_backend,
    _prompt_safety_finding,
    _review_v2,
    _setup_corpus,
    _suppress_test_author_writes,
    _with_new_failures,
)


_PACKAGES = ("alpha", "beta", "gamma")


def _targets(
    root: Path, names: tuple[str, ...] = _PACKAGES,
) -> tuple[breach_mod._RustBreachTarget, ...]:
    return tuple(
        breach_mod._RustBreachTarget(
            package=f"{name}-pkg",
            test_file=root / "crates" / name / "tests" / "breach_round.rs",
            test_file_rel=f"crates/{name}/tests/breach_round.rs",
            target="breach_round",
        )
        for name in names
    )


def _patch_rust_preflight(
    monkeypatch: pytest.MonkeyPatch,
    targets: tuple[breach_mod._RustBreachTarget, ...],
) -> None:
    """Return the preflight the several-package proof would build."""

    original = breach_mod._prepare_breach_execution
    several = len(targets) > 1

    def _prepare(**kwargs):
        preflight = original(**kwargs)
        return dataclasses.replace(
            preflight,
            language="rust",
            test_file=targets[0].test_file,
            test_file_relative=targets[0].test_file_rel,
            rust_selection=breach_mod._RustRunnerSelection(
                crate=None if several else targets[0].package,
                packages=(
                    tuple(target.package for target in targets)
                    if several else ()
                ),
            ),
            rust_targets=targets if several else (),
        )

    monkeypatch.setattr(breach_mod, "_prepare_breach_execution", _prepare)


def _record_tool_contexts(monkeypatch: pytest.MonkeyPatch) -> list:
    contexts: list = []
    original = breach_mod.ToolContext

    def _context(*args, **kwargs):
        context = original(*args, **kwargs)
        contexts.append(context)
        return context

    monkeypatch.setattr(breach_mod, "ToolContext", _context)
    return contexts


def _record_directives(monkeypatch: pytest.MonkeyPatch) -> list:
    """Record each role directive handed to the implementer."""

    directives: list = []
    original = breach_mod.implement

    def _implement(*args, **kwargs):
        directives.append(kwargs["directive"])
        return original(*args, **kwargs)

    monkeypatch.setattr(breach_mod, "implement", _implement)
    return directives


def _in_container(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Run the round as in a task container; record container writes."""

    monkeypatch.setattr(
        breach_mod,
        "_load_deepswe_metadata",
        lambda _path: {"container_id": "cid", "language": "python"},
    )
    monkeypatch.setattr(
        breach_mod,
        "validate_breach_observation_runner",
        lambda *args, **kwargs: None,
    )
    persisted: list[tuple] = []

    def _persist(test_file, new_source, container_id, container_path):
        persisted.append((Path(test_file), container_id, container_path))
        Path(test_file).write_text(new_source, encoding="utf-8")

    monkeypatch.setattr(breach_mod, "_persist_stripped", _persist)
    return persisted


def _dev_verify(
    *records: dict,
    valid: bool = True,
    returncode: int = 0,
    classification: str = "success",
    observation_failure: dict | None = None,
    extra_values: dict[str, float] | None = None,
) -> BuildVerifyOutcome:
    """A DeepSWE dev-verify gate result carrying per-target records."""

    values = {"dev_verify_structurally_valid": 1.0 if valid else 0.0}
    values.update(extra_values or {})
    payload: dict = {
        "values": values,
        "raw_output": "\n".join(str(record["line"]) for record in records)
        or "error[E0425]: cannot find value in this scope",
        "test_observations": list(records),
    }
    if observation_failure is not None:
        payload["breach_observation_failure"] = observation_failure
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


class _RustAuthorBackend(ScriptedBackend):
    """Write the scripted Rust files on each Test Author turn."""

    def __init__(
        self,
        responses: list[str | None],
        *,
        author_writes: list[dict[str, str]],
        contexts: list,
        mutate_production: bool = False,
    ):
        super().__init__(responses, mutate_production=mutate_production)
        self.author_writes = list(author_writes)
        self.contexts = contexts
        self.role_scopes: list[tuple[str, tuple, tuple]] = []
        self.defender_turns = 0

    def invoke(self, invocation):
        author = "# BREACH TEST AUTHOR" in invocation.user
        defender = "# BREACH DEFENDER — production fix" in invocation.user
        if (author or defender) and self.contexts:
            context = self.contexts[-1]
            self.role_scopes.append((
                "author" if author else "defender",
                tuple(context.write_scope),
                tuple(context.write_deny_scope),
            ))
        result = super().invoke(invocation)
        if defender and self.mutate_production:
            # Each later Defender turn (a recovery turn) changes the
            # production file again, so it is never an empty edit.
            self.defender_turns += 1
            if self.defender_turns > 1:
                (Path.cwd() / "file").write_text(
                    f"defender-repaired-{self.defender_turns}\n",
                    encoding="utf-8",
                )
        if author:
            # The base fixture writes a Python test file; a Rust round has
            # none, so only the scripted files remain.
            python_tests = Path.cwd() / "tests"
            (python_tests / "test_breach.py").unlink(missing_ok=True)
            if python_tests.is_dir() and not any(python_tests.iterdir()):
                python_tests.rmdir()
            writes = self.author_writes.pop(0) if self.author_writes else {}
            for relative, text in writes.items():
                path = Path.cwd() / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
        return result


def _rust_result(*records: dict, returncode: int = 0) -> RunnerResult:
    payload = {
        "values": {},
        "raw_output": "\n".join(str(record["line"]) for record in records),
        "test_observations": list(records),
    }
    return RunnerResult(
        role="verify",
        runner="tests.named_attack_runner",
        returncode=returncode,
        values={},
        raw_output=json.dumps(payload).encode("utf-8"),
        stderr=b"",
        duration_s=0.01,
    )


def _exact(test_id: str, status: str, package: str) -> dict:
    return {
        "language": "rust",
        "id": test_id,
        "status": status,
        "line": f"test {test_id} ... {status}",
        "package": f"{package}-pkg",
        "test_file": f"crates/{package}/tests/breach_round.rs",
    }


def _patch_gates(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[BuildVerifyOutcome],
) -> list[dict]:
    """Serve the scripted outcomes in order; record each call's extras."""

    calls: list[dict] = []
    queue = list(outcomes)

    def _gate(*_args, **kwargs):
        calls.append({
            "slice_id": kwargs.get("slice_id"),
            "extra": json.loads(json.dumps(dict(
                kwargs.get("extra_parameters") or {}
            ))),
        })
        return queue.pop(0)

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )
    return calls


def _judge_dismisses(*ids: str, ledger_excerpt: bool = False) -> str:
    """Dismiss each attack; in a container round, quote the ledger.

    A container round's artifact is the Defender's edit, which does not
    carry the diff's own ``+new`` line; the attack ledger names each attack.
    """

    return _review_v2(
        "pass",
        "No confirmed blocking attack remains.",
        [
            _finding(
                finding_id=f"{attack_id}_closed",
                criterion_id="attack_execution",
                severity="High",
                disposition="dismissed",
                category="dismissed_attack",
                excerpt=(
                    f'"attack_id":"{attack_id}"' if ledger_excerpt else "+new"
                ),
                targets=[attack_id],
            )
            for attack_id in ids
        ],
        sources_reviewed=[
            "artifact", *(f"prior:breaker:{attack_id}" for attack_id in ids),
        ],
    )


_ALPHA_FILE = (
    "fn helper() -> u8 { 1 }\n\n"
    "#[test]\nfn test_race_a() {\n    assert_eq!(helper(), 2);\n}\n"
)
_GAMMA_FILE = "#[test]\nfn test_race_b() {\n    assert!(false);\n}\n"


def _run(corpus, diff) -> int:
    return breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
    ])


def test_multi_package_round_declares_every_file_and_records_placement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", "race_b"),
        ],
        author_writes=[{
            "crates/alpha/tests/breach_round.rs": _ALPHA_FILE,
            "crates/gamma/tests/breach_round.rs": _GAMMA_FILE,
        }],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    directives = _record_directives(monkeypatch)
    gates = _patch_gates(monkeypatch, [
        BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            _exact("test_race_a", "failed", "alpha"),
            _exact("test_race_b", "failed", "gamma"),
            returncode=1,
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result(
            _exact("test_race_a", "passed", "alpha"),
            _exact("test_race_b", "passed", "gamma"),
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result()),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    rels = tuple(target.test_file_rel for target in targets)
    author = next(
        call.user for call in scripted.calls
        if "# BREACH TEST AUTHOR — round directive" in call.user
    )
    assert "## Generated test files" in author
    for name in _PACKAGES:
        assert (
            f"- Cargo package `{name}-pkg`: "
            f"`crates/{name}/tests/breach_round.rs`"
        ) in author
    assert "the file whose package can reach every item" in author
    assert "Define each `test_id` in exactly one file." in author
    assert (
        "Do not edit any file except the declared generated breach test "
        "files."
    ) in author
    defender = next(
        call.user for call in scripted.calls
        if "# BREACH DEFENDER — production fix" in call.user
    )
    assert (
        "The adversarial tests are already authored in "
        "`crates/alpha/tests/breach_round.rs`, "
        "`crates/beta/tests/breach_round.rs` and "
        "`crates/gamma/tests/breach_round.rs`."
    ) in defender

    # The author directive declares the set, creates the absent files and
    # may touch every one of them.
    author_directive = next(
        directive for directive in directives
        if tuple(directive.files_in_scope) == rels
    )
    assert tuple(author_directive.creates_paths) == rels
    assert author_directive.blast_radius["max_files"] == 3

    # The Test Author writes exactly the set; the Defender is denied it.
    assert scripted.role_scopes[0] == ("author", rels, ())
    role, defender_scope, denied = scripted.role_scopes[1]
    assert role == "defender"
    assert denied == rels
    assert not set(defender_scope) & set(rels)

    # Each gate call lists the generated files present at that moment.
    present = [
        {
            "package": f"{name}-pkg",
            "target": "breach_round",
            "test_file": f"crates/{name}/tests/breach_round.rs",
        }
        for name in ("alpha", "gamma")
    ]
    pre_fix, post_fix, shipping = (call["extra"] for call in gates)
    assert pre_fix["breach_rust_targets"] == present
    assert pre_fix["breach_rust_isolate_discovery"] is True
    assert post_fix["breach_rust_targets"] == present
    assert "breach_rust_isolate_discovery" not in post_fix
    for extra in (pre_fix, post_fix):
        assert "breach_test_file" not in extra
    assert "breach_rust_targets" not in shipping
    for extra in (pre_fix, post_fix, shipping):
        assert extra["breach_rust_packages"] == [
            "alpha-pkg", "beta-pkg", "gamma-pkg",
        ]

    summary, _outcome, _events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    assert summary["test_file"] is None
    assert summary["test_files"] == [str(target.test_file) for target in targets]
    assert summary["rust_breach_targets"] == [
        {
            "package": f"{name}-pkg",
            "target": "breach_round",
            "test_file": f"crates/{name}/tests/breach_round.rs",
        }
        for name in _PACKAGES
    ]
    # Each file is stripped on its own; the counts are summed.
    assert summary["stripped_dismissed_tests"] == 2
    alpha = (tmp_path / "crates/alpha/tests/breach_round.rs").read_text()
    assert "test_race_a" not in alpha and "fn helper()" in alpha
    assert "test_race_b" not in (
        tmp_path / "crates/gamma/tests/breach_round.rs"
    ).read_text()
    assert not (tmp_path / "crates/beta/tests/breach_round.rs").exists()

    ledger = summary["rounds"][0]["attack_ledger"]
    assert [row["placement"] for row in ledger] == [
        {
            "package": "alpha-pkg",
            "test_file": "crates/alpha/tests/breach_round.rs",
        },
        {
            "package": "gamma-pkg",
            "test_file": "crates/gamma/tests/breach_round.rs",
        },
    ]
    records = ledger[0]["post_fix"]["evidence"]["records"]
    assert records[0]["package"] == "alpha-pkg"
    assert records[0]["test_file"] == "crates/alpha/tests/breach_round.rs"
    # The settled delta covers every generated file the round kept.
    assert set(summary["final_workspace_files"]) >= {
        "crates/alpha/tests/breach_round.rs",
        "crates/gamma/tests/breach_round.rs",
    }


def test_multi_package_author_cannot_write_outside_the_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    # Existing test directories: of a touched package and of a package the
    # diff does not touch.
    kept = tmp_path / "crates" / "delta" / "tests" / "kept.rs"
    for directory in (kept.parent, tmp_path / "crates" / "alpha" / "tests"):
        directory.mkdir(parents=True)
        (directory / "kept.rs").write_text(
            "#[test]\nfn kept() {}\n", encoding="utf-8",
        )
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a"),
        ],
        author_writes=[{
            "crates/alpha/tests/breach_round.rs": _ALPHA_FILE,
            # Another test file of a touched package, and a file of a package
            # the diff does not touch.
            "crates/alpha/tests/other.rs": "#[test]\nfn stray() {}\n",
            "crates/delta/tests/breach_round.rs": "#[test]\nfn stray() {}\n",
        }],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    _patch_gates(monkeypatch, [
        BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            _exact("test_race_a", "failed", "alpha"), returncode=1,
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result(
            _exact("test_race_a", "passed", "alpha"),
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result()),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    assert not (tmp_path / "crates/alpha/tests/other.rs").exists()
    assert not (tmp_path / "crates/delta/tests/breach_round.rs").exists()
    assert kept.read_text() == "#[test]\nfn kept() {}\n"
    assert (tmp_path / "crates/alpha/tests/breach_round.rs").is_file()
    summary, _outcome, _events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    assert "crates/alpha/tests/other.rs" not in summary["final_workspace_files"]


def test_multi_package_non_compiling_attack_file_gets_one_repair_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
        ],
        author_writes=[
            {
                "crates/alpha/tests/breach_round.rs": _ALPHA_FILE,
                "crates/gamma/tests/breach_round.rs": _GAMMA_FILE,
            },
            {"crates/beta/tests/breach_round.rs": _GAMMA_FILE},
        ],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    not_compiled = {
        "language": "rust",
        "id": "test_race_b",
        "status": "runner_error",
        "line": (
            "test_race_b (canonical libtest node not discovered; generated "
            "breach targets that did not compile: "
            "crates/gamma/tests/breach_round.rs: error[E0425]: cannot find "
            "value)"
        ),
    }

    def _pre_fix():
        return BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            _exact("test_race_a", "failed", "alpha"),
            not_compiled,
            returncode=1,
        ))

    gates = _patch_gates(monkeypatch, [_pre_fix(), _pre_fix()])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3

    repair = [
        call.user for call in scripted.calls
        if "# BREACH TEST AUTHOR — bounded repair" in call.user
    ]
    assert len(repair) == 1
    assert "## Generated test files" in repair[0]
    assert (
        "Edit only the generated test files listed under 'Generated\n"
        "test files'."
    ) in repair[0]
    assert "canonical libtest node not discovered" in repair[0]
    # The repair may create the file of another package.
    assert scripted.role_scopes[1][1] == tuple(
        target.test_file_rel for target in targets
    )
    # Every pre-fix gate, the repair re-gate too, isolates discovery.
    assert [call["extra"]["breach_rust_isolate_discovery"] for call in gates] == [
        True, True,
    ]
    assert [
        [entry["package"] for entry in call["extra"]["breach_rust_targets"]]
        for call in gates
    ] == [["alpha-pkg", "gamma-pkg"], ["alpha-pkg", "beta-pkg", "gamma-pkg"]]

    summary, _outcome, events = _breach_run_files(corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"
    statuses = [event.get("status") for event in events]
    assert "test_author_repair" in statuses
    assert "test_author_repair_exhausted" in statuses
    # A failed round restores every generated file.
    for target in targets:
        assert not target.test_file.exists()


def test_multi_package_author_terminal_needs_one_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a"),
        ],
        # One package receives the attack; the others keep no file.
        author_writes=[{"crates/beta/tests/breach_round.rs": _GAMMA_FILE}],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    gates = _patch_gates(monkeypatch, [
        BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            _exact("test_race_a", "failed", "beta"), returncode=1,
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result(
            _exact("test_race_a", "passed", "beta"),
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result()),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0
    assert [
        entry["package"]
        for entry in gates[0]["extra"]["breach_rust_targets"]
    ] == ["beta-pkg"]


def test_single_package_rust_child_keeps_its_one_file_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path, ("alpha",))
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a"),
        ],
        author_writes=[{"crates/alpha/tests/breach_round.rs": _ALPHA_FILE}],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    directives = _record_directives(monkeypatch)
    # Each prompt builder's text equals its text without the new keyword.
    built: list[str] = []
    for builder, keyword in (
        ("_build_defender_intent", "rust_test_files"),
        ("_build_fix_intent", "test_files_rel"),
    ):
        original = getattr(breach_mod, builder)

        def _unchanged(*args, _original=original, _keyword=keyword,
                       _builder=builder, **kwargs):
            result = _original(*args, **kwargs)
            plain = {
                name: value for name, value in kwargs.items()
                if name != _keyword
            }
            assert result == _original(*args, **plain)
            built.append(_builder)
            return result

        monkeypatch.setattr(breach_mod, builder, _unchanged)
    extras: list[tuple[dict, dict]] = []
    original_extra = breach_mod._rust_gate_extra

    def _gate_extra(bv_extra, *args, **kwargs):
        result = original_extra(bv_extra, *args, **kwargs)
        extras.append((bv_extra, result))
        return result

    monkeypatch.setattr(breach_mod, "_rust_gate_extra", _gate_extra)
    single = {
        "language": "rust",
        "id": "test_race_a",
        "status": "failed",
        "line": "test test_race_a ... FAILED",
    }
    gates = _patch_gates(monkeypatch, [
        BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            single, returncode=1,
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result(
            {**single, "status": "passed", "line": "test test_race_a ... ok"},
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result()),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    rel = "crates/alpha/tests/breach_round.rs"
    assert scripted.role_scopes[0] == ("author", (rel,), ())
    assert scripted.role_scopes[1][2] == (rel,)
    author = next(
        call.user for call in scripted.calls
        if "# BREACH TEST AUTHOR — round directive" in call.user
    )
    assert "## Generated test files" not in author
    assert f"   in `{rel}`." in author
    assert "Do not edit any file except the declared breach test file." in author
    defender = next(
        call.user for call in scripted.calls
        if "# BREACH DEFENDER — production fix" in call.user
    )
    assert f"The adversarial tests are already authored in `{rel}`." in defender
    for call in gates[:2]:
        assert call["extra"]["breach_test_file"] == rel
        for key in breach_mod._RUST_BREACH_SEVERAL_PACKAGE_KEYS:
            assert key not in call["extra"]
    # The gate extras are the very object the one-package round built.
    assert extras and all(result is given for given, result in extras)
    assert {"_build_defender_intent", "_build_fix_intent"} <= set(built)
    author_directive = next(
        directive for directive in directives
        if tuple(directive.files_in_scope) == (rel,)
    )
    assert tuple(author_directive.creates_paths) == (rel,)
    assert author_directive.blast_radius["max_files"] == 1
    summary, _outcome, events = _breach_run_files(corpus)
    assert set(summary) - {"final_finding"} == {
        "status",
        "lifecycle_deferred_to_parent",
        "authority_digest",
        "authority_view",
        "rounds_run",
        "max_rounds",
        "response_retry_budget",
        "spent_usd",
        "costs",
        "persistence",
        "test_file",
        "stripped_dismissed_tests",
        "final_workspace_diff_ref",
        "final_workspace_files",
        "implementation_refs",
        "transport_failure_rounds",
        "rounds",
        "version",
    }
    assert summary["test_file"] == str(targets[0].test_file)
    assert all("test_files" not in event for event in events)
    ledger = summary["rounds"][0]["attack_ledger"]
    assert all("placement" not in row for row in ledger)


def test_multi_package_prompts_name_every_generated_file():
    files = (
        "crates/alpha/tests/breach_round.rs",
        "crates/beta/tests/breach_round.rs",
    )
    completion = breach_mod._build_missing_test_file_completion_intent(
        "ORIGINAL",
        test_file_rel=files[0],
        test_files_rel=files,
    )
    assert (
        "declared generated test files (`crates/alpha/tests/breach_round.rs`, "
        "`crates/beta/tests/breach_round.rs`)."
    ) in completion
    assert "each attack in the file of the package" in completion
    assert (
        "Return only after at least one declared file exists on disk and "
        "every attack is in one."
    ) in completion
    one = breach_mod._build_missing_test_file_completion_intent(
        "ORIGINAL", test_file_rel=files[0],
    )
    assert one == breach_mod._build_missing_test_file_completion_intent(
        "ORIGINAL", test_file_rel=files[0], test_files_rel=files[:1],
    )
    assert f"the declared canonical test file `{files[0]}`." in one
    assert "Return only after the declared file exists on disk." in one

    finding = _prompt_safety_finding()
    several = breach_mod._build_missing_canonical_node_completion_intent(
        breaker_findings=(finding,),
        missing_attack_ids=(finding.id,),
        test_file_rel=files[0],
        language="rust",
        test_files_rel=files,
    )
    assert (
        "absent from every\ngenerated breach file "
        "(`crates/alpha/tests/breach_round.rs`, "
        "`crates/beta/tests/breach_round.rs`)."
    ) in several
    assert "the generated file of the package each attack exercises." in (
        several
    )
    assert "Edit no other\npath." in several
    assert several != breach_mod._build_missing_canonical_node_completion_intent(
        breaker_findings=(finding,),
        missing_attack_ids=(finding.id,),
        test_file_rel=files[0],
        language="rust",
    )

    fix = breach_mod._build_fix_intent(
        (finding,), files[0], ("src/lib.rs",), "", "", "", "",
        test_files_rel=files,
    )
    assert (
        "The adversarial tests are already authored in "
        "`crates/alpha/tests/breach_round.rs` and "
        "`crates/beta/tests/breach_round.rs`."
    ) in fix


def test_multi_package_missing_node_proof_reads_every_file(tmp_path: Path):
    alpha = tmp_path / "alpha.rs"
    beta = tmp_path / "beta.rs"
    absent = tmp_path / "absent.rs"
    alpha.write_text("#[test]\nfn test_race_a() {}\n", encoding="utf-8")
    beta.write_text("fn helper() {}\n", encoding="utf-8")

    def _blocker(attack_id: str) -> dict:
        test_id = f"test_{attack_id}"
        return {
            "attack_id": attack_id,
            "test_id": test_id,
            "observation": {
                "status": "runner_error",
                "evidence": {
                    "source": "runner_structured_observations",
                    "records": [{
                        "language": "rust",
                        "id": test_id,
                        "status": "runner_error",
                        "line": f"{test_id} (canonical libtest node absent)",
                    }],
                },
            },
        }

    files = (alpha, beta, absent)
    # Present in one generated file: not provably missing.
    assert breach_mod._observer_proven_missing_canonical_ids(
        (_blocker("race_a"),),
        test_file=beta,
        language="rust",
        test_files=files,
    ) == ()
    # Absent from every generated file that exists.
    assert breach_mod._observer_proven_missing_canonical_ids(
        (_blocker("race_b"),),
        test_file=beta,
        language="rust",
        test_files=files,
    ) == ("race_b",)
    # No generated file exists: nothing is proven.
    assert breach_mod._observer_proven_missing_canonical_ids(
        (_blocker("race_b"),),
        test_file=absent,
        language="rust",
        test_files=(absent,),
    ) == ()


def test_multi_package_post_fix_target_break_is_defender_build_break(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    persisted = _in_container(monkeypatch)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", "race_b", ledger_excerpt=True),
        ],
        author_writes=[{
            "crates/alpha/tests/breach_round.rs": _ALPHA_FILE,
            "crates/gamma/tests/breach_round.rs": _GAMMA_FILE,
        }],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)
    gates = _patch_gates(monkeypatch, [
        _dev_verify(
            _exact("test_race_a", "failed", "alpha"),
            _exact("test_race_b", "failed", "gamma"),
            returncode=1,
            classification="dev_verify_failed",
        ),
        # One target stopped compiling after the Defender's edit: the
        # strict post-fix observer fails the observation.
        _dev_verify(
            valid=False,
            returncode=101,
            classification="dev_verify_failed",
            observation_failure=_build_break_envelope(
                "cargo test discovery failed for gamma-pkg/breach_round: "
                "error[E0425]: cannot find value"
            ),
            extra_values={"dev_verify_candidate_process_returncode": 101.0},
        ),
        _dev_verify(
            _exact("test_race_a", "passed", "alpha"),
            _exact("test_race_b", "passed", "gamma"),
        ),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    summary, _outcome, events = _breach_run_files(corpus)
    statuses = [event.get("status") for event in events]
    assert "post_fix_build_break" in statuses
    assert "defender_build_break_repair" in statuses
    assert "post_fix_observation_failure" not in statuses
    assert summary["rounds"][0]["defender_recovery_attempts"] == 1
    assert gates[2]["slice_id"].endswith("_post_fix_build_break_1")
    # Only the pre-fix gate isolates discovery; every later gate is strict.
    assert gates[0]["extra"]["breach_rust_isolate_discovery"] is True
    for call in gates[1:3]:
        assert "breach_rust_isolate_discovery" not in call["extra"]
        assert [
            entry["package"] for entry in call["extra"]["breach_rust_targets"]
        ] == ["alpha-pkg", "gamma-pkg"]

    # The Judge sees every generated file in its workspace capture.
    judged = corpus.get_artifact(summary["rounds"][0]["workspace_diff_ref"])
    assert b"crates/alpha/tests/breach_round.rs" in judged
    assert b"crates/gamma/tests/breach_round.rs" in judged
    # Each file is stripped through its own path in the task container.
    assert persisted == [
        (
            targets[0].test_file,
            "cid",
            "/app/crates/alpha/tests/breach_round.rs",
        ),
        (
            targets[2].test_file,
            "cid",
            "/app/crates/gamma/tests/breach_round.rs",
        ),
    ]
    assert summary["stripped_dismissed_tests"] == 2


def test_multi_package_no_progress_post_fix_gate_is_strict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    _in_container(monkeypatch)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", ledger_excerpt=True),
        ],
        author_writes=[{"crates/alpha/tests/breach_round.rs": _ALPHA_FILE}],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)

    def _still_failing():
        return _dev_verify(
            _exact("test_race_a", "failed", "alpha"),
            returncode=1,
            classification="dev_verify_failed",
        )

    gates = _patch_gates(monkeypatch, [
        _still_failing(),
        _still_failing(),
        _dev_verify(_exact("test_race_a", "passed", "alpha")),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    _summary, _outcome, events = _breach_run_files(corpus)
    assert "defender_no_progress_repair" in [
        event.get("status") for event in events
    ]
    assert gates[2]["slice_id"].endswith("_post_fix_no_progress_1")
    assert gates[0]["extra"]["breach_rust_isolate_discovery"] is True
    for call in gates[1:3]:
        assert "breach_rust_isolate_discovery" not in call["extra"]
        assert "breach_test_file" not in call["extra"]
        assert [
            entry["package"] for entry in call["extra"]["breach_rust_targets"]
        ] == ["alpha-pkg"]


def test_multi_package_still_failing_turn_keeps_every_file_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    _in_container(monkeypatch)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", "race_b", ledger_excerpt=True),
        ],
        author_writes=[{
            "crates/alpha/tests/breach_round.rs": _ALPHA_FILE,
            "crates/gamma/tests/breach_round.rs": _GAMMA_FILE,
        }],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)
    gates = _patch_gates(monkeypatch, [
        _dev_verify(
            _exact("test_race_a", "failed", "alpha"),
            _exact("test_race_b", "failed", "gamma"),
            returncode=1,
            classification="dev_verify_failed",
        ),
        # A partial fix: one attack passes, the other still fails.
        _dev_verify(
            _exact("test_race_a", "passed", "alpha"),
            _exact("test_race_b", "failed", "gamma"),
            returncode=1,
            classification="dev_verify_failed",
        ),
        _dev_verify(
            _exact("test_race_a", "passed", "alpha"),
            _exact("test_race_b", "passed", "gamma"),
        ),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    rels = tuple(target.test_file_rel for target in targets)
    defender_scopes = [
        scope for scope in scripted.role_scopes if scope[0] == "defender"
    ]
    # Both Defender turns of the round are denied every generated file.
    assert len(defender_scopes) == 2
    for _role, write_scope, denied in defender_scopes:
        assert denied == rels
        assert not set(write_scope) & set(rels)
    _summary, _outcome, events = _breach_run_files(corpus)
    assert [
        event.get("attack_ids") for event in events
        if event.get("status") == "defender_still_failing_repair"
    ] == [["race_b"]]
    assert gates[2]["slice_id"].endswith("_post_fix_still_failing_1")
    # The replay plays the same targets as the post-fix play, strictly.
    assert gates[2]["extra"]["breach_rust_targets"] == (
        gates[1]["extra"]["breach_rust_targets"]
    )
    assert "breach_rust_isolate_discovery" not in gates[2]["extra"]


def test_single_package_still_failing_turn_keeps_its_file_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path, ("alpha",))
    _patch_rust_preflight(monkeypatch, targets)
    _in_container(monkeypatch)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", "race_b", ledger_excerpt=True),
        ],
        author_writes=[{
            "crates/alpha/tests/breach_round.rs": _ALPHA_FILE + _GAMMA_FILE,
        }],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)

    def record(test_id: str, status: str) -> dict:
        return {
            "language": "rust",
            "id": test_id,
            "status": status,
            "line": f"test {test_id} ... {status}",
        }

    gates = _patch_gates(monkeypatch, [
        _dev_verify(
            record("test_race_a", "failed"),
            record("test_race_b", "failed"),
            returncode=1,
            classification="dev_verify_failed",
        ),
        _dev_verify(
            record("test_race_a", "passed"),
            record("test_race_b", "failed"),
            returncode=1,
            classification="dev_verify_failed",
        ),
        _dev_verify(
            record("test_race_a", "passed"),
            record("test_race_b", "passed"),
        ),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    rel = "crates/alpha/tests/breach_round.rs"
    defender_scopes = [
        scope for scope in scripted.role_scopes if scope[0] == "defender"
    ]
    assert len(defender_scopes) == 2
    for _role, write_scope, denied in defender_scopes:
        assert denied == (rel,)
        assert rel not in write_scope
    assert gates[2]["slice_id"].endswith("_post_fix_still_failing_1")
    assert gates[2]["extra"]["breach_test_file"] == rel


_SIBLING_FAILURE = "crates/beta/src/lib.rs::tests::keeps_insertion_order"
_ATTACK_FILE_FAILURE = "crates/alpha/tests/breach_round.rs::helper_case"


def test_multi_package_new_failure_in_a_sibling_package_takes_the_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    _in_container(monkeypatch)
    contexts = _record_tool_contexts(monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a", "race_b"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", "race_b", ledger_excerpt=True),
        ],
        author_writes=[{
            "crates/alpha/tests/breach_round.rs": _ALPHA_FILE,
            "crates/gamma/tests/breach_round.rs": _GAMMA_FILE,
        }],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)
    gates = _patch_gates(monkeypatch, [
        _dev_verify(
            _exact("test_race_a", "failed", "alpha"),
            _exact("test_race_b", "failed", "gamma"),
            returncode=1,
            classification="dev_verify_failed",
        ),
        # Both attacks pass; the sealed play fails a test of a sibling
        # package, and one in an attack file, both new on the clean base.
        _with_new_failures(
            _dev_verify(
                _exact("test_race_a", "passed", "alpha"),
                _exact("test_race_b", "passed", "gamma"),
                returncode=1,
                classification="dev_verify_failed",
            ),
            _SIBLING_FAILURE,
            _ATTACK_FILE_FAILURE,
        ),
        _dev_verify(
            _exact("test_race_a", "passed", "alpha"),
            _exact("test_race_b", "passed", "gamma"),
        ),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    rels = tuple(target.test_file_rel for target in targets)
    defender_scopes = [
        scope for scope in scripted.role_scopes if scope[0] == "defender"
    ]
    # The new turn is denied every generated file, like the main turn.
    assert len(defender_scopes) == 2
    for _role, write_scope, denied in defender_scopes:
        assert denied == rels
        assert not set(write_scope) & set(rels)
    defender_prompts = [
        call.user for call in scripted.calls
        if "# BREACH DEFENDER — production fix" in call.user
    ]
    assert "NEW-FAILURE REPAIR (attempt 1)" in defender_prompts[1]
    assert all(
        _ATTACK_FILE_FAILURE not in prompt for prompt in defender_prompts
    )
    summary, _outcome, events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    # Only the sibling package's id is named; the attack file's is removed.
    assert [
        event.get("failing_test_ids") for event in events
        if event.get("status") == "defender_new_failure_repair"
    ] == [[_SIBLING_FAILURE]]
    record = summary["rounds"][0]["defender_new_failure_repair"]
    assert record["ids_before"] == [_SIBLING_FAILURE]
    assert record["result"] == "passed"
    assert gates[2]["slice_id"].endswith("_post_fix_new_failure_1")
    # The replay plays the same targets as the post-fix play, strictly.
    assert gates[2]["extra"]["breach_rust_targets"] == (
        gates[1]["extra"]["breach_rust_targets"]
    )
    assert "breach_rust_isolate_discovery" not in gates[2]["extra"]


def test_multi_package_duplicate_name_gets_one_repair_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    duplicated = "#[test]\nfn test_race_a() {\n    assert!(false);\n}\n"
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
        ],
        author_writes=[
            {
                "crates/alpha/tests/breach_round.rs": duplicated,
                "crates/beta/tests/breach_round.rs": duplicated,
            },
            {},
        ],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    line = (
        "test_race_a (defined in several generated breach targets: "
        "crates/alpha/tests/breach_round.rs, "
        "crates/beta/tests/breach_round.rs)"
    )

    def _pre_fix():
        return BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            {
                "language": "rust",
                "id": "test_race_a",
                "status": "runner_error",
                "line": line,
            },
            returncode=1,
        ))

    _patch_gates(monkeypatch, [_pre_fix(), _pre_fix()])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3

    repair = [
        " ".join(call.user.split()) for call in scripted.calls
        if "# BREACH TEST AUTHOR — bounded repair" in call.user
    ]
    assert len(repair) == 1
    assert (
        "A diagnostic that a `test_id` is defined in several generated "
        "breach targets means: keep it in exactly one file, the one whose "
        "package the attack exercises, and delete the other copies."
    ) in repair[0]
    assert "defined in several generated breach targets: " in repair[0]
    summary, _outcome, _events = _breach_run_files(corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"


@pytest.mark.parametrize("completes", [True, False])
def test_multi_package_missing_file_completion_declares_the_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completes: bool,
):
    corpus, diff = _setup_corpus(tmp_path)
    targets = _targets(tmp_path)
    rels = tuple(target.test_file_rel for target in targets)
    _patch_rust_preflight(monkeypatch, targets)
    contexts = _record_tool_contexts(monkeypatch)
    responses = [
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # first author turn, no file
        _implementation_response(),  # bounded completion
    ]
    if completes:
        responses += [_implementation_response(), _judge_dismisses("race_a")]
    scripted = _RustAuthorBackend(
        responses,
        author_writes=[{"crates/beta/tests/breach_round.rs": _GAMMA_FILE}],
        contexts=contexts,
    )
    _suppress_test_author_writes(
        scripted, attempts=1 if completes else 2, stop_reason="end_turn",
    )
    _patch_backend(monkeypatch, scripted)
    directives = _record_directives(monkeypatch)
    gates = _patch_gates(monkeypatch, [
        BuildVerifyOutcome("verify_failed", build=None, verify=_rust_result(
            _exact("test_race_a", "failed", "beta"), returncode=1,
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result(
            _exact("test_race_a", "passed", "beta"),
        )),
        BuildVerifyOutcome("success", build=None, verify=_rust_result()),
    ] if completes else [])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == (0 if completes else 3)

    completion = next(
        call.user for call in scripted.calls
        if "# BREACH TEST AUTHOR — bounded missing-file completion"
        in call.user
    )
    assert (
        "declared generated test files (`crates/alpha/tests/breach_round.rs`, "
        "`crates/beta/tests/breach_round.rs`, "
        "`crates/gamma/tests/breach_round.rs`)."
    ) in completion
    # The completion directive declares the whole set, creates the files
    # that are absent and may touch each of them.
    completion_directive = next(
        directive for directive in directives
        if directive.slice_id.startswith("breach_test_author_complete_")
    )
    assert tuple(completion_directive.files_in_scope) == rels
    assert tuple(completion_directive.creates_paths) == rels
    assert completion_directive.blast_radius["max_files"] == 3

    summary, _outcome, events = _breach_run_files(corpus)
    started = next(
        event for event in events
        if event.get("status") == "test_author_missing_file_completion"
    )
    assert started["test_files"] == list(rels)
    assert "test_file" not in started
    if completes:
        assert summary["status"] == "proceed"
        assert [
            entry["package"]
            for entry in gates[0]["extra"]["breach_rust_targets"]
        ] == ["beta-pkg"]
        return
    exhausted = next(
        event for event in events
        if event.get("status")
        == "test_author_missing_file_completion_exhausted"
    )
    assert exhausted["test_files"] == list(rels)
    assert "test_file" not in exhausted
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == (
        "test_author_completion_exhausted"
    )
    for target in targets:
        assert not target.test_file.exists()


_DEEPSWE_GATE = "crucible.products.deepswe.runners.deepswe_dev_verify"
_ONE_FILE = "crates/alpha/tests/breach_round.rs"
_BROKEN_ALPHA_FILE = (
    "#[test]\nfn test_race_a() {\n    let rows = alpha::Rows;\n"
    "    rows.rank_by(1);\n}\n"
)
_NOT_COMPILED = {
    "language": "rust",
    "id": "test_race_a",
    "status": "runner_error",
    "line": (
        "test_race_a (canonical libtest node not discovered; generated breach "
        f"test file that did not compile: {_ONE_FILE}: error[E0599]: no "
        "method named `rank_by` found for struct `Rows`)"
    ),
}
_ONE_PACKAGE_RESULT = {
    "language": "rust",
    "id": "test_race_a",
    "status": "failed",
    "line": "test test_race_a ... FAILED",
}


def _one_package_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dev_verify_runner: str = _DEEPSWE_GATE,
    in_container: bool = True,
):
    corpus, diff = _setup_corpus(tmp_path, runners={
        "build": "crucible.common.runners.polyglot",
        "verify": "crucible.common.runners.polyglot",
        "dev_verify": dev_verify_runner,
    })
    _patch_rust_preflight(monkeypatch, _targets(tmp_path, ("alpha",)))
    if in_container:
        _in_container(monkeypatch)
    return corpus, diff, _record_tool_contexts(monkeypatch)


def test_single_package_deepswe_attack_file_that_does_not_compile_gets_one_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff, contexts = _one_package_round(tmp_path, monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", ledger_excerpt=True),
        ],
        author_writes=[
            {_ONE_FILE: _BROKEN_ALPHA_FILE},
            {_ONE_FILE: _ALPHA_FILE},
        ],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)
    gates = _patch_gates(monkeypatch, [
        # The runner's records for a file that alone did not compile: no
        # observation-failure envelope.
        _dev_verify(
            _NOT_COMPILED,
            valid=False,
            returncode=101,
            classification="dev_verify_failed",
        ),
        _dev_verify(
            _ONE_PACKAGE_RESULT,
            returncode=1,
            classification="dev_verify_failed",
        ),
        _dev_verify({
            **_ONE_PACKAGE_RESULT,
            "status": "passed",
            "line": "test test_race_a ... ok",
        }),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    repair = [
        call.user for call in scripted.calls
        if "# BREACH TEST AUTHOR — bounded repair" in call.user
    ]
    assert len(repair) == 1
    assert "generated breach test file that did not compile" in repair[0]
    assert any(
        "# BREACH DEFENDER — production fix" in call.user
        for call in scripted.calls
    )
    assert len(scripted.calls) == 5
    # The pre-fix gate and its re-gate after the repair carry the key on a
    # copy; no gate after the Defender does.
    for call in gates[:2]:
        assert call["extra"]["breach_rust_isolate_discovery"] is True
        assert call["extra"]["breach_test_file"] == _ONE_FILE
        assert "breach_rust_targets" not in call["extra"]
    for call in gates[2:]:
        assert "breach_rust_isolate_discovery" not in call["extra"]
    summary, _outcome, events = _breach_run_files(corpus)
    assert summary["status"] == "proceed"
    assert summary["rounds"][0]["test_author_repair_attempts"] == 1
    statuses = [event.get("status") for event in events]
    assert "test_author_repair" in statuses
    assert "pre_fix_observation_failure" not in statuses


def test_single_package_deepswe_attack_file_still_not_compiling_is_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff, contexts = _one_package_round(tmp_path, monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
        ],
        author_writes=[
            {_ONE_FILE: _BROKEN_ALPHA_FILE},
            {_ONE_FILE: _BROKEN_ALPHA_FILE},
        ],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)

    def _not_compiled():
        return _dev_verify(
            _NOT_COMPILED,
            valid=False,
            returncode=101,
            classification="dev_verify_failed",
        )

    gates = _patch_gates(monkeypatch, [_not_compiled(), _not_compiled()])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3

    assert len([
        call for call in scripted.calls
        if "# BREACH TEST AUTHOR — bounded repair" in call.user
    ]) == 1
    assert not any(
        "# BREACH DEFENDER — production fix" in call.user
        for call in scripted.calls
    )
    assert [
        call["extra"]["breach_rust_isolate_discovery"] for call in gates
    ] == [True, True]
    summary, _outcome, events = _breach_run_files(corpus)
    assert summary["status"] == "incomplete"
    assert summary["rounds"][0]["skip_reason"] == "test_author_repair_exhausted"
    assert summary["rounds"][0]["defender_classification"] == (
        "round_skipped_test_author_repair_exhausted"
    )
    assert "test_author_repair_exhausted" in [
        event.get("status") for event in events
    ]


def test_single_package_deepswe_no_progress_post_fix_gate_has_no_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    corpus, diff, contexts = _one_package_round(tmp_path, monkeypatch)
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            _implementation_response(),
            _judge_dismisses("race_a", ledger_excerpt=True),
        ],
        author_writes=[{_ONE_FILE: _ALPHA_FILE}],
        contexts=contexts,
        mutate_production=True,
    )
    _patch_backend(monkeypatch, scripted)

    def _still_failing():
        return _dev_verify(
            _ONE_PACKAGE_RESULT,
            returncode=1,
            classification="dev_verify_failed",
        )

    gates = _patch_gates(monkeypatch, [
        _still_failing(),
        _still_failing(),
        _dev_verify({
            **_ONE_PACKAGE_RESULT,
            "status": "passed",
            "line": "test test_race_a ... ok",
        }),
        _dev_verify(),
    ])
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0

    _summary, _outcome, events = _breach_run_files(corpus)
    assert "defender_no_progress_repair" in [
        event.get("status") for event in events
    ]
    assert gates[2]["slice_id"].endswith("_post_fix_no_progress_1")
    assert gates[0]["extra"]["breach_rust_isolate_discovery"] is True
    for call in gates[1:]:
        assert "breach_rust_isolate_discovery" not in call["extra"]
    for call in gates[1:3]:
        assert call["extra"]["breach_test_file"] == _ONE_FILE


@pytest.mark.parametrize(
    ("dev_verify_runner", "in_container", "operator_path"),
    [
        ("crucible.common.runners.lang.rust", True, False),
        (_DEEPSWE_GATE, False, False),
        (_DEEPSWE_GATE, True, True),
    ],
    ids=["native_runner", "no_container", "operator_breach_tests"],
)
def test_single_package_round_without_the_deepswe_container_gate_gets_no_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dev_verify_runner: str,
    in_container: bool,
    operator_path: bool,
):
    corpus, diff, contexts = _one_package_round(
        tmp_path,
        monkeypatch,
        dev_verify_runner=dev_verify_runner,
        in_container=in_container,
    )
    scripted = _RustAuthorBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
        ],
        author_writes=[{_ONE_FILE: _ALPHA_FILE}],
        contexts=contexts,
    )
    _patch_backend(monkeypatch, scripted)
    # Whatever the gate returns, only its extras matter here: the pre-fix
    # observation fails and the round ends before the Defender.
    gates = _patch_gates(monkeypatch, [
        _dev_verify(
            valid=False,
            returncode=101,
            classification="dev_verify_failed",
            observation_failure=_build_break_envelope(
                "cargo test discovery failed: error[E0599]: no method named"
            ),
        ),
    ])
    monkeypatch.chdir(tmp_path)
    argv = [
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
    ]
    if operator_path:
        argv.append(f"--breach-tests={_ONE_FILE}")

    assert breach_mod.main(argv) == 3

    assert len(gates) == 1
    assert gates[0]["extra"]["breach_test_file"] == _ONE_FILE
    assert "breach_rust_isolate_discovery" not in gates[0]["extra"]
