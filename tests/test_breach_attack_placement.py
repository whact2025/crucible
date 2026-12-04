# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Where the adversarial phase places a generated JavaScript/TypeScript test.

With no test file in the folder of the diff's first source file, the
generated file mirrors a test file the tier's gate ran before any other one
the tree holds: a folder that merely sorts first can be one the configured
runner never collects.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from crucible.common.policies import BreachPolicy
from crucible.workflows import breach as breach_workflow
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult


_DEEPSWE_DEV_VERIFY = "crucible.products.deepswe.runners.deepswe_dev_verify"

# Two test folders: the first in sorted order is not the one the gate ran.
_TREE = (
    "__e2e__/flow.test.ts",
    "__tests__/widget.test.ts",
    "src/widget.ts",
)
_RAN = "__tests__/widget.test.ts"


def _tree(root: Path, files=_TREE) -> Path:
    for relative in files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// fixture\n", encoding="utf-8")
    return root


def _placed(root: Path, *, language="typescript", diff=("src/widget.ts",), **kw):
    path = breach_workflow._resolve_test_file(
        str(root), None, language=language, diff_files=diff, **kw,
    )
    return path.relative_to(root).as_posix()


def test_executed_test_folder_wins_over_the_folder_that_sorts_first(tmp_path):
    root = _tree(tmp_path)

    assert _placed(root, executed_test_paths=(_RAN,)) == (
        "__tests__/breach.test.ts"
    )
    # JavaScript follows the same rule, with the mirrored suffix.
    _tree(root, ("__e2e__/flow.spec.js", "__tests__/widget.spec.js"))
    assert _placed(
        root,
        language="javascript",
        diff=("src/widget.js",),
        executed_test_paths=("__tests__/widget.spec.js",),
    ) == "__tests__/breach.spec.js"


def test_no_executed_test_file_keeps_the_shallowest_sorted_choice(tmp_path):
    root = _tree(tmp_path)

    # Pinned: today's order, with and without the parameter.
    assert _placed(root, executed_test_paths=()) == (
        "__e2e__/breach.test.ts"
    )
    assert _placed(root) == "__e2e__/breach.test.ts"


def test_a_test_file_beside_the_changed_source_still_wins(tmp_path):
    root = _tree(tmp_path, (*_TREE, "src/__tests__/widget.test.ts"))

    assert _placed(root, executed_test_paths=(_RAN,)) == (
        "src/__tests__/breach.test.ts"
    )
    assert _placed(root) == "src/__tests__/breach.test.ts"


@pytest.mark.parametrize(
    "recorded",
    (
        "../outside/widget.test.ts",  # outside the project
        "OUTSIDE_ABSOLUTE",  # absolute path of a real file outside it
        "__tests__/absent.test.ts",  # absent
        "__tests__/helper.ts",  # present, not a test file by name
        "node_modules/pkg/__tests__/widget.test.ts",  # a folder the walk skips
        ".hidden/widget.test.ts",  # a hidden folder the walk skips
    ),
)
def test_an_executed_path_the_walk_does_not_find_is_ignored(
    tmp_path, recorded,
):
    root = _tree(tmp_path / "repo", (
        *_TREE,
        "__tests__/helper.ts",
        "node_modules/pkg/__tests__/widget.test.ts",
        ".hidden/widget.test.ts",
    ))
    outside = _tree(tmp_path, ("outside/widget.test.ts",)) / "outside"
    if recorded == "OUTSIDE_ABSOLUTE":
        recorded = str(outside / "widget.test.ts")

    assert _placed(root, executed_test_paths=(recorded,)) == (
        "__e2e__/breach.test.ts"
    )
    # A valid entry beside an ignored one still decides.
    assert _placed(root, executed_test_paths=(recorded, _RAN)) == (
        "__tests__/breach.test.ts"
    )


def test_other_languages_ignore_executed_test_paths(tmp_path):
    root = _tree(tmp_path)

    assert _placed(
        root, language="python", diff=("src/widget.py",),
        executed_test_paths=(_RAN,),
    ) == "tests/test_breach.py"
    assert _placed(
        root, language="go", diff=("pkg/widget.go",),
        executed_test_paths=(_RAN,),
    ) == "pkg/breach_test.go"


def _surface(paths: tuple[str, ...]) -> tuple[dict, str]:
    surface = {
        "schema_version": "crucible.declared-verification-surface.v1",
        "slices": [{
            "slice_id": "s0",
            "files_in_scope": sorted(paths),
            "creates_paths": [],
        }],
    }
    digest = hashlib.sha256(json.dumps(
        surface, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return surface, digest


def _gate_outcome(runs: dict[str, int | None]) -> BuildVerifyOutcome:
    surface, digest = _surface(tuple(runs))
    payload = {
        "raw_output": "",
        "declared_verification_reference": {
            "schema_version": (
                "crucible.accepted-declared-verification-reference.v1"
            ),
            "language": "typescript",
            "parser_kind": "jest",
            "predecessor_surface": surface,
            "predecessor_surface_sha256": digest,
            "outcomes": [
                {
                    "path": path,
                    "command_sha256": "c" * 64,
                    "outcome": {"tests_run": tests_run},
                }
                for path, tests_run in runs.items()
            ],
        },
    }
    return BuildVerifyOutcome(
        "success",
        build=None,
        verify=None,
        dev_verify=RunnerResult(
            role="dev_verify",
            runner=_DEEPSWE_DEV_VERIFY,
            returncode=0,
            values={},
            raw_output=json.dumps(payload).encode("utf-8"),
            stderr=b"",
            duration_s=0.0,
        ),
    )


def test_executed_paths_are_read_from_the_declared_verification_outcomes():
    outcome = _gate_outcome({
        _RAN: 4,
        "__tests__/other.test.ts": 0,
        "__tests__/unparsed.test.ts": None,
    })

    assert breach_workflow.executed_declared_test_paths(outcome) == (_RAN,)
    # No reference, or one that does not parse, names no path.
    assert breach_workflow.executed_declared_test_paths(
        BuildVerifyOutcome("success", build=None, verify=None)
    ) == ()
    broken = _gate_outcome({_RAN: 4})
    broken = BuildVerifyOutcome(
        "success", build=None, verify=None,
        dev_verify=RunnerResult(
            role="dev_verify", runner=_DEEPSWE_DEV_VERIFY, returncode=0,
            values={}, raw_output=b"{not json", stderr=b"", duration_s=0.0,
        ),
    )
    assert breach_workflow.executed_declared_test_paths(broken) == ()


def test_the_role_write_scope_follows_the_preferred_path(
    tmp_path, monkeypatch,
):
    """The breach preflight places the file as the tier predicts it; the
    Test Author's one writable file is the preflight's resolved path."""

    from tests.test_workflows_breach import _setup_corpus

    corpus, diff = _setup_corpus(
        tmp_path, runners={"dev_verify": _DEEPSWE_DEV_VERIFY},
    )
    _tree(tmp_path)
    metadata = tmp_path / "deepswe.json"
    metadata.write_text(json.dumps({
        "container_id": "authoring",
        "language": "typescript",
    }), encoding="utf-8")
    monkeypatch.setattr(
        breach_workflow,
        "_touched_files_from_diff",
        lambda *_args, **_kwargs: ("src/widget.ts",),
    )
    monkeypatch.setattr(
        breach_workflow, "validate_breach_admission",
        lambda *_args, **_kwargs: None,
    )

    def _preflight(executed):
        return breach_workflow._prepare_breach_execution(
            args=SimpleNamespace(
                deepswe_metadata_file=metadata,
                swebench_metadata_file=None,
                breach_tests=None,
                authority_file=None,
                authority_digest=None,
                issue_text=None,
                observation_tier=None,
                executed_test_path=executed,
            ),
            cwd=str(tmp_path),
            diff_artifact=diff,
            corpus=corpus,
            spec=corpus.latest_spec(),
            base_treeish="HEAD",
        )

    preferred = _preflight([_RAN])
    assert preferred.test_file_relative == "__tests__/breach.test.ts"
    assert preferred.test_file == tmp_path / "__tests__" / "breach.test.ts"
    # The tier's prediction (the scope its journal opens for the file) is the
    # same resolution with the same paths.
    assert _placed(tmp_path, executed_test_paths=(_RAN,)) == (
        preferred.test_file_relative
    )
    assert _preflight(None).test_file_relative == (
        "__e2e__/breach.test.ts"
    )
    # The tier hands the paths over on the child's command line.
    parsed = breach_workflow._parse_args([
        "--spec", "spec", "--diff", str(diff),
        "--executed-test-path", _RAN,
        "--executed-test-path", "__tests__/other.test.ts",
    ])
    assert parsed.executed_test_path == [_RAN, "__tests__/other.test.ts"]
    assert breach_workflow._parse_args(
        ["--spec", "spec", "--diff", str(diff)]
    ).executed_test_path is None


class _BreachChildReached(BaseException):
    """Raised by a stub breach child; the tier does not keep it."""


def test_tier_predicts_and_passes_the_folder_its_gate_ran(
    tmp_path, monkeypatch,
):
    """A fresh slice's gate ran a test file; the tier's prediction of the
    attack file, the journal scope it opens for it, and the paths handed to
    the breach child all follow that file's folder."""

    from crucible.workflows import _mutation_journal
    from crucible.workflows import tier as tier_mod
    from tests.test_workflows_tier_final_binding import (
        _WritePlanBackend,
        _contract_aware_build_verify_stub,
        _run_tier,
        _setup,
    )

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY},
        seed_initial=False,
        base_files={
            relative: b"// fixture\n"
            for relative in ("__e2e__/flow.test.ts", _RAN)
        },
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _WritePlanBackend(repo),
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        tier_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(
            lambda *args, **kwargs: _gate_outcome({_RAN: 3})
        ),
    )
    reached: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def _breach_child(argv, **_kwargs):
        parent = _mutation_journal._require_live_parent_transaction(  # noqa: SLF001
            argv[argv.index("--parent-mutation-transaction-id") + 1]
        )
        reached.append((
            tuple(argv),
            tuple(parent._manifest["scope"]),  # noqa: SLF001
        ))
        raise _BreachChildReached

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _breach_child,
    )

    with pytest.raises(_BreachChildReached):
        _run_tier(
            repo,
            corpus,
            tier,
            skip_build=False,
            breach_policy=BreachPolicy(enabled=True, max_rounds=1),
            extra_parameters={
                "deepswe_metadata": {
                    "container_id": "c" * 64,
                    "language": "typescript",
                },
            },
        )

    assert len(reached) == 1
    argv, scope = reached[0]
    assert argv[argv.index("--executed-test-path") + 1] == _RAN
    assert argv.count("--executed-test-path") == 1
    assert "__tests__/breach.test.ts" in scope
    assert "__e2e__/breach.test.ts" not in scope
