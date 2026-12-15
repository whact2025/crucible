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


# ---------------------------------------------------------------------------
# Seeding when the tier's own slices declare no test file and its gate ran
# none: test files an accepted earlier tier's gate ran, and (once recorded)
# the clean preflight's listing of collected test files.
# ---------------------------------------------------------------------------

_LISTED_KEY = "dev_verify_clean_listed_test_files"


def _listing(paths, **overrides) -> dict:
    record = {
        "schema_version": "crucible.deepswe-clean-listed-test-files.v1",
        "source": "list_tests",
        "workdir": "",
        "probe_profile": False,
        "paths": list(paths),
        "path_count": len(paths),
        "paths_truncated": False,
    }
    record.update(overrides)
    return record


def _reference(runs: dict[str, int | None]) -> dict:
    payload = json.loads(_gate_outcome(runs).dev_verify.raw_output)
    return payload["declared_verification_reference"]


def test_the_listing_key_is_the_build_verify_constant():
    from crucible.workflows import _build_verify

    assert _build_verify.CLEAN_LISTED_TEST_FILES_KEY == _LISTED_KEY


def test_no_observed_path_keeps_today_placement_on_every_fixture_tree(tmp_path):
    trees = (
        _TREE,
        (*_TREE, "src/__tests__/widget.test.ts"),
        ("src/widget.ts",),
        ("__e2e__/flow.spec.js", "__tests__/widget.spec.js", "src/widget.js"),
    )
    for index, files in enumerate(trees):
        root = _tree(tmp_path / f"t{index}", files)
        for language, diff in (
            ("typescript", ("src/widget.ts",)),
            ("javascript", ("src/widget.js",)),
        ):
            assert _placed(
                root, language=language, diff=diff, observed_test_paths=(),
            ) == _placed(root, language=language, diff=diff)
            assert _placed(
                root, language=language, diff=diff,
                executed_test_paths=(_RAN,), observed_test_paths=(),
            ) == _placed(
                root, language=language, diff=diff,
                executed_test_paths=(_RAN,),
            )


def test_an_observed_test_folder_wins_over_the_folder_that_sorts_first(
    tmp_path,
):
    root = _tree(tmp_path)

    assert _placed(root, observed_test_paths=(_RAN,)) == (
        "__tests__/breach.test.ts"
    )
    # The tier's own executed paths, when present, decide alone.
    assert _placed(
        root,
        executed_test_paths=("__e2e__/flow.test.ts",),
        observed_test_paths=(_RAN,),
    ) == "__e2e__/breach.test.ts"


def test_a_test_file_near_the_source_still_wins_over_an_observed_one(tmp_path):
    root = _tree(tmp_path, (*_TREE, "src/__tests__/widget.test.ts"))

    assert _placed(root, observed_test_paths=(_RAN,)) == (
        "src/__tests__/breach.test.ts"
    )
    assert breach_workflow.attack_placement_basis(
        "src/__tests__/breach.test.ts",
        language="typescript",
        diff_files=("src/widget.ts",),
        observed=(_RAN,),
    ) == ("near_source", False)
    # Without a near file, beside the observed one.
    plain = _tree(tmp_path / "plain")
    assert _placed(plain, observed_test_paths=(_RAN,)) == (
        "__tests__/breach.test.ts"
    )
    assert breach_workflow.attack_placement_basis(
        "__tests__/breach.test.ts",
        language="typescript",
        diff_files=("src/widget.ts",),
        observed=(_RAN,),
    ) == ("beside_observed", True)


def test_other_languages_ignore_observed_test_paths(tmp_path):
    root = _tree(tmp_path)

    assert _placed(
        root, language="python", diff=("src/widget.py",),
        observed_test_paths=(_RAN,),
    ) == "tests/test_breach.py"
    assert _placed(
        root, language="go", diff=("pkg/widget.go",),
        observed_test_paths=(_RAN,),
    ) == "pkg/breach_test.go"
    assert _placed(
        root, language="rust", diff=("crates/widget/src/lib.rs",),
        observed_test_paths=(_RAN,),
    ) == _placed(root, language="rust", diff=("crates/widget/src/lib.rs",))


@pytest.mark.parametrize(
    "observed",
    (
        "lib/__tests__/widget.test.ts",  # a folder the walk skips
        ".hidden/widget.test.ts",  # a hidden folder
        "linked/widget.test.ts",  # through a symlinked folder
        "__tests__/absent.test.ts",  # absent
        "../outside/widget.test.ts",  # outside the project
    ),
)
def test_an_observed_path_that_cannot_be_placed_keeps_today_choice(
    tmp_path, observed,
):
    root = _tree(tmp_path / "repo", (
        *_TREE,
        "lib/__tests__/widget.test.ts",
        ".hidden/widget.test.ts",
        "__tests__/helper.ts",
    ))
    outside = _tree(tmp_path, ("outside/widget.test.ts",)) / "outside"
    (root / "linked").symlink_to(outside, target_is_directory=True)

    placed = _placed(root, observed_test_paths=(observed,))
    assert placed == _placed(root) == "__e2e__/breach.test.ts"
    assert breach_workflow.attack_placement_basis(
        placed,
        language="typescript",
        diff_files=("src/widget.ts",),
        observed=(observed,),
    ) == ("observed_not_placeable", False)


def test_an_observed_file_beyond_the_walk_bound_is_placed_beside(tmp_path):
    root = _tree(tmp_path, (
        "__e2e__/flow.test.ts",
        "zz/__tests__/widget.test.ts",
        "src/widget.ts",
    ))
    for index in range(4001):
        (root / f"a{index:04d}").mkdir()

    # Today's walk stops before the observed folder.
    assert _placed(root) == "__e2e__/breach.test.ts"
    assert _placed(
        root, observed_test_paths=("zz/__tests__/widget.test.ts",),
    ) == "zz/__tests__/breach.test.ts"


def test_the_basis_uses_the_resolver_source_extensions_and_root_rule():
    basis = breach_workflow.attack_placement_basis
    # Only a .tsx (or .mjs) source names the source folder.
    assert basis(
        "src/__tests__/breach.test.ts", language="typescript",
        diff_files=("src/widget.tsx",), observed=(_RAN,),
    ) == ("near_source", False)
    assert basis(
        "src/__tests__/breach.test.js", language="javascript",
        diff_files=("src/widget.mjs",), observed=(_RAN,),
    ) == ("near_source", False)
    assert basis(
        "src/__tests__/breach.test.ts", language="typescript",
        diff_files=("src/widget.mjs",), observed=(_RAN,),
    ) == ("observed_not_placeable", False)
    # A root-level source folder is near nothing, as in the walk.
    assert basis(
        "breach.test.ts", language="typescript",
        diff_files=("widget.ts",), observed=(_RAN,),
    ) == ("observed_not_placeable", False)
    assert basis(
        "breach.test.ts", language="typescript",
        diff_files=("widget.ts",), observed=("root.test.ts",),
    ) == ("beside_observed", True)
    assert basis(
        "__e2e__/breach.test.ts", language="typescript",
        diff_files=("src/widget.ts",), observed=(),
    ) == ("no_observation", False)


def test_the_resolver_extensions_name_the_same_source_folder(tmp_path):
    """The basis repeats the resolver's source extensions; a tree whose only
    source is a .tsx or .mjs file shows both read the same folder."""

    for language, source, test_name in (
        ("typescript", "src/widget.tsx", "src/__tests__/widget.test.ts"),
        ("javascript", "src/widget.mjs", "src/__tests__/widget.test.js"),
    ):
        root = _tree(tmp_path / language, (source, test_name, _RAN))
        placed = _placed(
            root, language=language, diff=(source,),
            observed_test_paths=(_RAN,),
        )
        assert placed.startswith("src/__tests__/breach.test.")
        assert breach_workflow.attack_placement_basis(
            placed, language=language, diff_files=(source,), observed=(_RAN,),
        )[0] == "near_source"


def test_the_child_places_as_the_tier_predicts_with_observed_paths(
    tmp_path, monkeypatch,
):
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

    def _preflight(observed):
        return breach_workflow._prepare_breach_execution(
            args=SimpleNamespace(
                deepswe_metadata_file=metadata,
                swebench_metadata_file=None,
                breach_tests=None,
                authority_file=None,
                authority_digest=None,
                issue_text=None,
                observation_tier=None,
                executed_test_path=None,
                observed_test_path=observed,
            ),
            cwd=str(tmp_path),
            diff_artifact=diff,
            corpus=corpus,
            spec=corpus.latest_spec(),
            base_treeish="HEAD",
        )

    preferred = _preflight([_RAN])
    assert preferred.test_file_relative == "__tests__/breach.test.ts"
    assert _placed(tmp_path, observed_test_paths=(_RAN,)) == (
        preferred.test_file_relative
    )
    assert _preflight(None).test_file_relative == "__e2e__/breach.test.ts"
    parsed = breach_workflow._parse_args([
        "--spec", "spec", "--diff", str(diff),
        "--observed-test-path", _RAN,
        "--observed-test-path", "__tests__/other.test.ts",
    ])
    assert parsed.observed_test_path == [_RAN, "__tests__/other.test.ts"]
    assert breach_workflow._parse_args(
        ["--spec", "spec", "--diff", str(diff)]
    ).observed_test_path is None


def test_the_handoff_prediction_takes_the_unseeded_branch(
    tmp_path, monkeypatch,
):
    from tests.test_workflows_breach import _setup_corpus

    corpus, diff = _setup_corpus(
        tmp_path, runners={"dev_verify": _DEEPSWE_DEV_VERIFY},
    )
    _tree(tmp_path)
    monkeypatch.setattr(
        breach_workflow,
        "_touched_files_from_diff",
        lambda *_args, **_kwargs: ("src/widget.ts",),
    )
    monkeypatch.setattr(
        breach_workflow,
        "_breach_language_for_run",
        lambda *_args, **_kwargs: "typescript",
    )

    def _not_reached(*_args, **_kwargs):
        raise AssertionError("the seeded branch is not Handoff's")

    monkeypatch.setattr(
        breach_workflow, "_mirror_js_ts_test_file_observed", _not_reached,
    )

    target = breach_workflow.resolve_breach_test_target(
        spec=corpus.latest_spec(),
        cwd=str(tmp_path),
        diff_bytes=diff.read_bytes(),
    )
    assert target == _placed(tmp_path) == "__e2e__/breach.test.ts"


@pytest.mark.parametrize(
    "mutate",
    (
        lambda r: r.update(schema_version="crucible.other.v1"),
        lambda r: r.update(source="parsed_output"),
        lambda r: r.update(extra=True),
        lambda r: r.pop("path_count"),
        lambda r: r.update(
            paths=["__tests__/b.test.ts", "__tests__/a.test.ts"], path_count=2,
        ),
        lambda r: r.update(
            paths=["__tests__/a.test.ts", "b.test.ts"], path_count=2,
        ),
        lambda r: r.update(
            paths=["__tests__/a.test.ts", "__tests__/a.test.ts"], path_count=2,
        ),
        lambda r: r.update(workdir="pkg"),
        lambda r: r.update(workdir="/app"),
        lambda r: r.update(paths=["../x/a.test.ts"]),
        lambda r: r.update(paths=["/abs/a.test.ts"]),
        lambda r: r.update(paths=["./__tests__/a.test.ts"]),
        lambda r: r.update(paths=[], path_count=0),
        lambda r: r.update(
            paths=[f"t/{i:03d}.test.ts" for i in range(257)], path_count=257,
        ),
        lambda r: r.update(  # more than 65,536 bytes in all
            paths=[f"t/{i:02d}{'x' * 4_000}.test.ts" for i in range(20)],
            path_count=20,
        ),
        lambda r: r.update(path_count=5),
        lambda r: r.update(path_count=True),
        lambda r: r.update(paths_truncated=True),
        lambda r: r.update(probe_profile=1),
        lambda r: r.update(paths=[3]),
        lambda r: r.update(paths="__tests__/a.test.ts"),
    ),
)
def test_a_malformed_listing_is_invalid_and_names_no_path(mutate):
    record = _listing(["__tests__/a.test.ts"])
    mutate(record)

    assert breach_workflow.clean_listed_test_paths({_LISTED_KEY: record}) == (
        (), "invalid", False, "", False,
    )


def test_a_listing_is_read_only_when_recorded_in_its_exact_shape():
    read = breach_workflow.clean_listed_test_paths
    paths = ["a.test.ts", "__tests__/a.test.ts", "__tests__/b.test.ts"]

    assert read({_LISTED_KEY: _listing(paths)}) == (
        tuple(paths), "recorded", False, "", False,
    )
    assert read({_LISTED_KEY: _listing(
        ["pkg/__tests__/a.test.ts"], workdir="pkg", probe_profile=True,
        path_count=4, paths_truncated=True,
    )}) == (("pkg/__tests__/a.test.ts",), "recorded", True, "pkg", True)
    for absent in (None, [], "x", {}, {"container_id": "c"}):
        assert read(absent) == ((), "absent", False, "", False)
    assert read({_LISTED_KEY: "listed"})[1] == "invalid"


def test_an_unreadable_predecessor_reference_names_no_path():
    read = breach_workflow.accepted_reference_executed_paths

    assert read(None) == ()
    assert read({"schema_version": "x"}) == ()
    assert read([]) == ()
    reference = _reference({_RAN: 7, "__tests__/none.test.ts": 0})
    assert read(reference) == (_RAN,)
    broken = dict(reference, predecessor_surface_sha256="0" * 64)
    assert read(broken) == ()


def _seed_tier(*, verify_mode="build_only", files=("src/widget.ts",)):
    from assay.types.dag import ImplementationDirective as Directive

    directive = Directive(
        slice_id="s0",
        intent="change the widget",
        files_in_scope=files,
        creates_paths=(),
        verify_mode=verify_mode,
        blast_radius={"max_files": 2, "languages": ["typescript"]},
    )
    return SimpleNamespace(slices=(SimpleNamespace(directive=directive),))


def _seeds(tmp_path, **overrides):
    from crucible.workflows import tier as tier_mod

    arguments = {
        "tier": _seed_tier(),
        "cwd": str(tmp_path),
        "breach_language": "typescript",
        "breach_tests": None,
        "breach_metadata": {"container_id": "c"},
        "own_executed": (),
        "accepted_predecessor_reference": _reference({_RAN: 3}),
        "in_container": True,
    }
    arguments.update(overrides)
    return tier_mod._attack_placement_seeds(**arguments)


def test_seeds_come_from_the_predecessor_then_the_listing(tmp_path):
    _tree(tmp_path)
    seeds, record = _seeds(tmp_path, breach_metadata={
        "container_id": "c",
        _LISTED_KEY: _listing(["__e2e__/flow.test.ts", _RAN]),
    })

    assert seeds == (_RAN, "__e2e__/flow.test.ts")
    assert record == {
        "schema_version": "crucible.tier-attack-file-placement.v1",
        "seeded_from_accepted_tiers": 1,
        "seeded_from_clean_preflight": 2,
        "clean_preflight_listing": "recorded",
        "clean_preflight_truncated": False,
        "clean_preflight_dropped_nested_package": 0,
    }
    seeds, record = _seeds(tmp_path)
    assert seeds == (_RAN,)
    assert record["clean_preflight_listing"] == "absent"
    seeds, record = _seeds(
        tmp_path,
        accepted_predecessor_reference=None,
        breach_metadata={"container_id": "c", _LISTED_KEY: {"bad": 1}},
    )
    assert seeds == ()
    assert record["clean_preflight_listing"] == "invalid"


def test_no_seed_and_no_record_where_today_placement_holds(tmp_path):
    _tree(tmp_path)
    declared = _seed_tier(
        verify_mode="tests", files=("src/widget.ts", "__tests__/widget.test.ts"),
    )
    none = ((), None)

    # A slice declares a test file (even one that ran no test).
    assert _seeds(tmp_path, tier=declared) == none
    # The tier's own gate ran a test file.
    assert _seeds(tmp_path, own_executed=(_RAN,)) == none
    # Other languages, an operator path, a lib0 task.
    for language in ("python", "rust", "go"):
        assert _seeds(tmp_path, breach_language=language) == none
    assert _seeds(tmp_path, breach_tests=Path("x.test.ts")) == none
    assert _seeds(
        tmp_path,
        breach_language="javascript",
        breach_metadata={"dev_verify_clean_parser_kind": "lib0"},
    ) == none
    # No seed source: a first tier without a listing, or a host-mode tier.
    assert _seeds(tmp_path, accepted_predecessor_reference=None) == none
    assert _seeds(
        tmp_path, accepted_predecessor_reference=None, breach_metadata=None,
    ) == none
    # Any failure fails closed to today's placement.
    assert _seeds(tmp_path, tier=SimpleNamespace()) == none
    # A declared file under a slice that does not run tests is no declaration.
    assert _seeds(
        tmp_path,
        tier=_seed_tier(files=("src/widget.ts", "__tests__/widget.test.ts")),
    )[0] == (_RAN,)


def test_a_host_tier_takes_no_seed_from_any_source(tmp_path):
    _tree(tmp_path)
    metadata = {
        "container_id": "c",
        _LISTED_KEY: _listing(["__tests__/y.test.ts"]),
    }

    assert _seeds(tmp_path, breach_metadata=metadata)[0] == (
        _RAN, "__tests__/y.test.ts",
    )
    assert _seeds(
        tmp_path, breach_metadata=metadata, in_container=False,
    ) == ((), None)


def test_a_listed_file_under_a_nested_package_is_dropped_without_a_profile(
    tmp_path,
):
    _tree(tmp_path, ("packages/x/package.json", "package.json"))
    listing = _listing(["__tests__/b.test.ts", "packages/x/__tests__/a.test.ts"])

    seeds, record = _seeds(
        tmp_path,
        accepted_predecessor_reference=None,
        breach_metadata={_LISTED_KEY: listing},
    )
    assert seeds == ("__tests__/b.test.ts",)
    assert record["clean_preflight_dropped_nested_package"] == 1
    assert record["seeded_from_clean_preflight"] == 1
    profiled = dict(listing, probe_profile=True)
    seeds, record = _seeds(
        tmp_path,
        accepted_predecessor_reference=None,
        breach_metadata={_LISTED_KEY: profiled},
    )
    assert seeds == ("__tests__/b.test.ts", "packages/x/__tests__/a.test.ts")
    assert record["clean_preflight_dropped_nested_package"] == 0


# --- through the tier --------------------------------------------------------

_STOPPED_SHAPE = {
    relative: b"// fixture\n"
    for relative in ("__integration__/x.test.ts", "__tests__/y.test.ts")
}
_CONTAINER = {"container_id": "c" * 64, "language": "typescript"}


def _reach_breach_child(monkeypatch, run) -> tuple:
    """Run ``run`` up to the tier's breach child; return the child's argv,
    its parent journal's scope and the text of its metadata file."""

    from crucible.workflows import _mutation_journal

    reached: list = []

    def _breach_child(argv, **_kwargs):
        parent = _mutation_journal._require_live_parent_transaction(  # noqa: SLF001
            argv[argv.index("--parent-mutation-transaction-id") + 1]
        )
        metadata_file = Path(argv[argv.index("--deepswe-metadata-file") + 1])
        reached.append((
            tuple(argv),
            tuple(parent._manifest["scope"]),  # noqa: SLF001
            metadata_file.read_text(encoding="utf-8"),
        ))
        raise _BreachChildReached

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _breach_child,
    )
    with pytest.raises(_BreachChildReached):
        run()
    assert len(reached) == 1
    return reached[0]


def _run_seeded_tier(
    tmp_path,
    monkeypatch,
    *,
    metadata: dict,
    reference: dict | None = None,
    owns_breach_test: bool = False,
    base_files: dict[str, bytes] = _STOPPED_SHAPE,
):
    """A resumed container tier whose slice declares no test file, run up to
    its breach child; also returns the placement record."""

    from crucible.workflows import tier as tier_mod
    from tests.test_workflows_tier_final_binding import (
        _UnusedBackend,
        _run_tier,
        _setup,
    )

    owned = ("__tests__/breach.test.ts",) if owns_breach_test else ()
    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="build_only",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY},
        base_files=base_files,
        extra_creates_paths=owned,
        seed_files={path: "// plan-owned\n" for path in owned},
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    if reference is not None:
        monkeypatch.setattr(
            tier_mod._build_verify,
            "accepted_predecessor_verification_reference",
            lambda *args, **kwargs: reference,
        )
    records: list = []
    seeds_helper = tier_mod._attack_placement_seeds

    def _spy(**kwargs):
        result = seeds_helper(**kwargs)
        records.append(result[1])
        return result

    monkeypatch.setattr(tier_mod, "_attack_placement_seeds", _spy)
    reached = _reach_breach_child(monkeypatch, lambda: _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        extra_parameters={"deepswe_metadata": metadata},
    ))
    assert len(records) == 1
    return (*reached, records[0])


def test_a_listing_seeds_the_tier_placement_and_never_reaches_the_child(
    tmp_path, monkeypatch,
):
    metadata = {**_CONTAINER, _LISTED_KEY: _listing(["__tests__/y.test.ts"])}

    argv, scope, child_metadata, record = _run_seeded_tier(
        tmp_path, monkeypatch, metadata=metadata,
    )

    assert argv[argv.index("--observed-test-path") + 1] == "__tests__/y.test.ts"
    assert argv.count("--observed-test-path") == 1
    assert "--executed-test-path" not in argv
    # Unowned by the plan: the breach-test journal is the child's parent.
    assert scope == ("__tests__/breach.test.ts",)
    assert child_metadata == json.dumps(_CONTAINER, indent=2)
    assert record == {
        "schema_version": "crucible.tier-attack-file-placement.v1",
        "seeded_from_accepted_tiers": 0,
        "seeded_from_clean_preflight": 1,
        "clean_preflight_listing": "recorded",
        "clean_preflight_truncated": False,
        "clean_preflight_dropped_nested_package": 0,
        "test_file": "__tests__/breach.test.ts",
        "beside_observed": True,
        "basis": "beside_observed",
    }


def test_an_accepted_earlier_tier_seeds_the_tier_placement(
    tmp_path, monkeypatch,
):
    reference = _reference({"__tests__/y.test.ts": 22})

    argv, scope, _child, record = _run_seeded_tier(
        tmp_path, monkeypatch, metadata=dict(_CONTAINER), reference=reference,
    )

    assert argv[argv.index("--observed-test-path") + 1] == "__tests__/y.test.ts"
    assert scope == ("__tests__/breach.test.ts",)
    assert record["seeded_from_accepted_tiers"] == 1
    assert record["clean_preflight_listing"] == "absent"
    assert record["basis"] == "beside_observed"


def test_a_first_tier_without_a_listing_keeps_today_placement(
    tmp_path, monkeypatch,
):
    argv, scope, child_metadata, record = _run_seeded_tier(
        tmp_path, monkeypatch, metadata=dict(_CONTAINER),
    )

    assert "--observed-test-path" not in argv
    assert scope == ("__integration__/breach.test.ts",)
    assert child_metadata == json.dumps(_CONTAINER, indent=2)
    assert record is None


def test_a_seeded_file_in_a_plan_owned_place_ships_by_the_ownership_rule(
    tmp_path, monkeypatch,
):
    reference = _reference({"__tests__/y.test.ts": 22})

    _argv, scope, _child, record = _run_seeded_tier(
        tmp_path, monkeypatch, metadata=dict(_CONTAINER), reference=reference,
        owns_breach_test=True,
    )

    # Plan-owned: no breach-test journal; the post-breach journal (the tier
    # surface and the file) is the child's parent, so the file ships.
    assert "__tests__/breach.test.ts" in scope
    assert "a.py" in scope
    assert record["test_file"] == "__tests__/breach.test.ts"


def test_a_tier_whose_gate_ran_a_test_file_is_unchanged_by_seed_sources(
    tmp_path, monkeypatch,
):
    """With the tier's own executed file, a listing and a predecessor
    reference change nothing the child receives."""

    from crucible.workflows import tier as tier_mod
    from tests.test_workflows_tier_final_binding import (
        _WritePlanBackend,
        _contract_aware_build_verify_stub,
        _run_tier,
        _setup,
    )

    def _run(root: Path, metadata: dict, reference: dict | None):
        repo, corpus, tier, _slice = _setup(
            root,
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
        monkeypatch.setattr(
            tier_mod._build_verify,
            "accepted_predecessor_verification_reference",
            lambda *args, **kwargs: reference,
        )
        records: list = []
        seeds_helper = tier_mod._attack_placement_seeds

        def _spy(**kwargs):
            result = seeds_helper(**kwargs)
            records.append(result[1])
            return result

        monkeypatch.setattr(tier_mod, "_attack_placement_seeds", _spy)
        argv, scope, child_metadata = _reach_breach_child(
            monkeypatch,
            lambda: _run_tier(
                repo, corpus, tier, skip_build=False,
                breach_policy=BreachPolicy(enabled=True, max_rounds=1),
                extra_parameters={"deepswe_metadata": metadata},
            ),
        )
        flags = tuple(
            (item, argv[index + 1]) for index, item in enumerate(argv)
            if item in ("--executed-test-path", "--observed-test-path")
        )
        # No placement record is written, so the tier summary is unchanged.
        assert records == [None]
        return flags, scope, child_metadata

    root = tmp_path / "seeded"
    root.mkdir()
    seeded = _run(
        root,
        {**_CONTAINER, _LISTED_KEY: _listing(["__e2e__/flow.test.ts"])},
        _reference({"__e2e__/flow.test.ts": 9}),
    )
    root = tmp_path / "plain"
    root.mkdir()
    plain = _run(root, dict(_CONTAINER), None)

    assert seeded == plain
    assert plain[0] == (("--executed-test-path", _RAN),)
    assert "__tests__/breach.test.ts" in plain[1]
    assert plain[2] == json.dumps(_CONTAINER, indent=2)



# ---------------------------------------------------------------------------
# A file the runner ran decides the folder whatever its name: today's choice
# stands when it is near the source or beside such a file; otherwise the
# attack file goes beside the shallowest one, under a name copied from it.
# ---------------------------------------------------------------------------

_PLAIN = "test/unit/widget.js"  # a test file without a test-name suffix


def test_today_choice_stands_where_it_uses_the_evidence(tmp_path):
    """S1-1: wherever today's walk is near the source or beside evidence,
    and wherever there is no evidence, the resolver returns today's path."""

    import os

    trees = (
        _TREE,
        (*_TREE, "src/__tests__/widget.test.ts"),
        ("src/widget.ts",),
        ("__e2e__/flow.spec.js", "__tests__/widget.spec.js", "src/widget.js"),
        (*_TREE, _PLAIN),
        ("test/unit/a.js", "test/unit/b.js", "src/core/widget.ts"),
    )
    evidences = (
        (),
        (_RAN,),
        ("__e2e__/flow.test.ts",),
        ("__tests__/widget.spec.js",),
        (_PLAIN,),
        (_RAN, _PLAIN),
        ("test/unit/b.js",),
    )
    checked = 0
    for index, files in enumerate(trees):
        root = _tree(tmp_path / f"t{index}", files)
        for language, diff, exts in (
            ("typescript", ("src/widget.ts",), (".ts", ".tsx")),
            ("javascript", ("src/widget.js",), (".js", ".jsx", ".mjs", ".cjs")),
        ):
            src_dir = breach_workflow._first_source_dir(diff, exts)
            for evidence in evidences:
                today = breach_workflow._mirror_js_ts_test_file(
                    str(root), src_dir, evidence,
                )
                if evidence and today is None:
                    continue
                if today is not None:
                    rel = os.path.relpath(today.parent, root)
                    folder = "" if rel == "." else rel.replace(os.sep, "/")
                    near = rel == src_dir or rel.startswith(src_dir + os.sep)
                    beside = folder in {p.rsplit("/", 1)[0] for p in evidence}
                    if evidence and not (near or beside):
                        continue
                for key in ("executed_test_paths", "observed_test_paths"):
                    placed = _placed(
                        root, language=language, diff=diff, **{key: evidence},
                    )
                    if today is not None:
                        assert placed == today.relative_to(root).as_posix()
                    else:
                        assert placed == _placed(
                            root, language=language, diff=diff,
                        )
                    checked += 1
    assert checked > 40


def test_a_suffix_less_executed_file_decides_over_a_suffixed_unevidenced_one(
    tmp_path,
):
    """S1-2."""

    root = _tree(tmp_path, ("__e2e__/flow.test.ts", _PLAIN, "src/widget.ts"))

    assert _placed(root) == "__e2e__/breach.test.ts"
    assert _placed(root, executed_test_paths=(_PLAIN,)) == "test/unit/breach.js"


def test_only_suffix_less_test_files_place_beside_the_executed_one(tmp_path):
    """S1-3: no test file carries a test-name suffix; the tier's gate ran
    one; the fallback under the source folder is not used."""

    root = _tree(tmp_path, (
        "test/unit/a.js", "test/unit/b.js", "src/core/widget.ts",
    ))
    diff = ("src/core/widget.ts",)

    assert _placed(root, diff=diff) == "src/core/breach.test.ts"
    assert _placed(
        root, diff=diff, executed_test_paths=("test/unit/b.js",),
    ) == "test/unit/breach.js"
    assert _placed(
        root, diff=diff, observed_test_paths=("test/unit/b.js",),
    ) == "test/unit/breach.js"


@pytest.mark.parametrize(
    ("name", "expected"),
    (
        ("flow.e2e.ts", ("breach.e2e.ts", "breach_attack.e2e.ts")),
        ("test_widget.js", ("test_breach.js", "test_breach_attack.js")),
        ("Test-widget.mjs", ("Test-breach.mjs", "Test-breach_attack.mjs")),
        ("test.widget.js", ("test.breach.js", "test.breach_attack.js")),
        ("widget.cjs", ("breach.cjs", "breach_attack.cjs")),
        ("test.js", ("breach.js", "breach_attack.js")),
        ("widget.test.ts", ("breach.test.ts", "breach_attack.test.ts")),
        ("widget_tests.js", ("breach_tests.js", "breach_attack_tests.js")),
        # A test token at the end of the part before the first dot is kept.
        ("widget-test.js", ("breach-test.js", "breach_attack-test.js")),
        ("widget_spec.js", ("breach_spec.js", "breach_attack_spec.js")),
        ("widget-spec.ts", ("breach-spec.ts", "breach_attack-spec.ts")),
        ("widget-TESTS.jsx", ("breach-TESTS.jsx", "breach_attack-TESTS.jsx")),
        ("widget_Specs.tsx", ("breach_Specs.tsx", "breach_attack_Specs.tsx")),
        ("WidgetTest.js", ("BreachTest.js", "BreachAttackTest.js")),
        ("WidgetSpecs.ts", ("BreachSpecs.ts", "BreachAttackSpecs.ts")),
        (
            "test_widget-spec.js",
            ("test_breach-spec.js", "test_breach_attack-spec.js"),
        ),
        (
            "widget-test.e2e.js",
            ("breach-test.e2e.js", "breach_attack-test.e2e.js"),
        ),
        # Not placeable.
        ("types.d.ts", None),
        (".eslintrc.js", None),
        ("widget.json", None),
        ("widget.coffee", None),
    ),
)
def test_the_sibling_name_is_copied_from_the_evidence(name, expected):
    """S1-4."""

    assert breach_workflow._sibling_breach_names(name) == expected


def test_a_token_named_sibling_is_placed_through_the_resolver(tmp_path):
    root = _tree(tmp_path, ("spec/widget_spec.js", "src/widget.js"))

    assert _placed(
        root, language="javascript", diff=("src/widget.js",),
        executed_test_paths=("spec/widget_spec.js",),
    ) == "spec/breach_spec.js"


def test_a_test_file_near_the_source_still_wins_over_a_suffix_less_one(
    tmp_path,
):
    """S1-5."""

    root = _tree(tmp_path, (
        "src/__tests__/widget.test.ts", _PLAIN, "src/widget.ts",
    ))

    assert _placed(root, executed_test_paths=(_PLAIN,)) == (
        "src/__tests__/breach.test.ts"
    )
    assert _placed(root, observed_test_paths=(_PLAIN,)) == (
        "src/__tests__/breach.test.ts"
    )


def test_the_handoff_prediction_is_unchanged_on_a_suffix_less_tree(
    tmp_path, monkeypatch,
):
    """S1-6: Handoff passes no evidence, so the fallback holds."""

    from tests.test_workflows_breach import _setup_corpus

    corpus, diff = _setup_corpus(
        tmp_path, runners={"dev_verify": _DEEPSWE_DEV_VERIFY},
    )
    _tree(tmp_path, (_PLAIN, "src/widget.ts"))
    monkeypatch.setattr(
        breach_workflow,
        "_touched_files_from_diff",
        lambda *_args, **_kwargs: ("src/widget.ts",),
    )
    monkeypatch.setattr(
        breach_workflow,
        "_breach_language_for_run",
        lambda *_args, **_kwargs: "typescript",
    )

    def _not_reached(*_args, **_kwargs):
        raise AssertionError("Handoff names no evidence")

    monkeypatch.setattr(
        breach_workflow, "_beside_evidenced_test_file", _not_reached,
    )

    target = breach_workflow.resolve_breach_test_target(
        spec=corpus.latest_spec(),
        cwd=str(tmp_path),
        diff_bytes=diff.read_bytes(),
    )
    assert target == _placed(tmp_path) == "src/breach.test.ts"


@pytest.mark.parametrize(
    "recorded",
    (
        "lib/unit/widget.js",  # a folder the walk skips
        "node_modules/pkg/test/widget.js",  # a folder the walk skips
        ".hidden/widget.js",  # a hidden folder
        "linked/widget.js",  # through a symlinked folder
        "test/unit/absent.js",  # absent
        "../outside/widget.js",  # outside the project
        "OUTSIDE_ABSOLUTE",  # absolute path of a real file outside it
        "test/unit/notes.json",  # not a JS/TS file
        "test/unit/types.d.ts",  # a declaration file
        "test/unit",  # a folder, not a file
    ),
)
def test_a_suffix_less_path_that_cannot_be_placed_keeps_today_choice(
    tmp_path, recorded,
):
    """S1-7."""

    root = _tree(tmp_path / "repo", (
        *_TREE,
        "lib/unit/widget.js",
        "node_modules/pkg/test/widget.js",
        ".hidden/widget.js",
        "test/unit/notes.json",
        "test/unit/types.d.ts",
    ))
    outside = _tree(tmp_path, ("outside/widget.js",)) / "outside"
    (root / "linked").symlink_to(outside, target_is_directory=True)
    if recorded == "OUTSIDE_ABSOLUTE":
        recorded = str(outside / "widget.js")

    today = _placed(root)
    assert today == "__e2e__/breach.test.ts"
    assert _placed(root, executed_test_paths=(recorded,)) == today
    assert _placed(root, observed_test_paths=(recorded,)) == today
    # A placeable file beside the unplaceable one still decides.
    _tree(root, (_PLAIN,))
    assert _placed(root, executed_test_paths=(recorded, _PLAIN)) == (
        "test/unit/breach.js"
    )


def test_an_existing_file_of_the_copied_name_gets_the_alternative_stem(
    tmp_path,
):
    """S1-8b: a file of the copied name already sits in the folder (for
    example an attack file an earlier tier shipped); the alternative stem
    in the same folder is used, not the unevidenced fallback."""

    root = _tree(tmp_path, (_PLAIN, "test/unit/breach.js", "src/core/widget.ts"))
    diff = ("src/core/widget.ts",)

    assert _placed(root, diff=diff, executed_test_paths=(_PLAIN,)) == (
        "test/unit/breach_attack.js"
    )
    assert _placed(root, diff=diff, observed_test_paths=(_PLAIN,)) == (
        "test/unit/breach_attack.js"
    )
    assert (root / "test/unit/breach.js").read_text(encoding="utf-8") == (
        "// fixture\n"
    )


def test_both_names_taken_moves_to_the_next_evidence_file(tmp_path):
    """S1-8: never placed over an existing file."""

    root = _tree(tmp_path, (
        _PLAIN,
        "test/unit/breach.js",
        "test/unit/breach_attack.js",
        "test/more/deeper/other.js",
        "src/core/widget.ts",
    ))
    diff = ("src/core/widget.ts",)

    assert _placed(
        root, diff=diff,
        executed_test_paths=(_PLAIN, "test/more/deeper/other.js"),
    ) == "test/more/deeper/breach.js"
    # With no other evidence file, today's choice.
    assert _placed(root, diff=diff, executed_test_paths=(_PLAIN,)) == (
        _placed(root, diff=diff)
    ) == "src/core/breach.test.ts"


def test_a_symlink_of_the_copied_name_is_not_placed_over(tmp_path):
    root = _tree(tmp_path, (_PLAIN, "src/core/widget.ts"))
    (root / "test/unit/breach.js").symlink_to(tmp_path / "nowhere.js")

    assert _placed(
        root, diff=("src/core/widget.ts",), executed_test_paths=(_PLAIN,),
    ) == "test/unit/breach_attack.js"


def test_the_shallowest_then_first_evidence_file_decides(tmp_path):
    """S1-9."""

    root = _tree(tmp_path, (
        "test/unit/deep/z.js", "test/unit/b.js", "test/other/a.js",
        "src/core/widget.ts",
    ))
    diff = ("src/core/widget.ts",)

    assert _placed(
        root, diff=diff,
        executed_test_paths=("test/unit/deep/z.js", "test/unit/b.js"),
    ) == "test/unit/breach.js"
    assert _placed(
        root, diff=diff,
        executed_test_paths=("test/unit/b.js", "test/other/a.js"),
    ) == "test/other/breach.js"


def test_a_ran_file_without_a_test_name_is_evidence(tmp_path):
    """S1-10: the two arms that pinned the old fallback ("present, not a
    test file by name") now place beside that file."""

    root = _tree(tmp_path, (*_TREE, "__tests__/helper.ts"))

    assert _placed(root, executed_test_paths=("__tests__/helper.ts",)) == (
        "__tests__/breach.ts"
    )
    placed = _placed(root, observed_test_paths=("__tests__/helper.ts",))
    assert placed == "__tests__/breach.ts"
    assert breach_workflow.attack_placement_basis(
        placed,
        language="typescript",
        diff_files=("src/widget.ts",),
        observed=("__tests__/helper.ts",),
    ) == ("beside_observed", True)


def test_other_languages_ignore_suffix_less_evidence(tmp_path):
    """S1-11."""

    root = _tree(tmp_path, (*_TREE, _PLAIN))

    for key in ("executed_test_paths", "observed_test_paths"):
        assert _placed(
            root, language="python", diff=("src/widget.py",),
            **{key: (_PLAIN,)},
        ) == "tests/test_breach.py"
        assert _placed(
            root, language="go", diff=("pkg/widget.go",), **{key: (_PLAIN,)},
        ) == "pkg/breach_test.go"
        assert _placed(
            root, language="rust", diff=("crates/widget/src/lib.rs",),
            **{key: (_PLAIN,)},
        ) == _placed(root, language="rust", diff=("crates/widget/src/lib.rs",))


def test_tier_predicts_and_passes_a_suffix_less_ran_file(
    tmp_path, monkeypatch,
):
    """S1-12: a tests-mode slice's gate ran a suffix-less test file and no
    file in the tree carries a test-name suffix; the tier's prediction and
    the journal scope it opens follow that file's folder."""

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
            for relative in (_PLAIN, "test/unit/other.js")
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
            lambda *args, **kwargs: _gate_outcome({_PLAIN: 3})
        ),
    )
    records: list = []
    seeds_helper = tier_mod._attack_placement_seeds

    def _spy(**kwargs):
        result = seeds_helper(**kwargs)
        records.append(result[1])
        return result

    monkeypatch.setattr(tier_mod, "_attack_placement_seeds", _spy)
    argv, scope, _child = _reach_breach_child(monkeypatch, lambda: _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        extra_parameters={"deepswe_metadata": dict(_CONTAINER)},
    ))

    assert argv[argv.index("--executed-test-path") + 1] == _PLAIN
    assert argv.count("--executed-test-path") == 1
    assert "test/unit/breach.js" in scope
    assert "tests/breach.test.ts" not in scope
    # No placement record: the tier's own gate ran a file.
    assert records == [None]


def test_the_child_places_as_the_tier_predicts_beside_a_suffix_less_file(
    tmp_path, monkeypatch,
):
    """S1-12 (the child's half) and the name clash: the breach child's
    preflight resolves the same path as the tier's prediction."""

    from tests.test_workflows_breach import _setup_corpus

    corpus, diff = _setup_corpus(
        tmp_path, runners={"dev_verify": _DEEPSWE_DEV_VERIFY},
    )
    _tree(tmp_path, (_PLAIN, "src/core/widget.ts"))
    metadata = tmp_path / "deepswe.json"
    metadata.write_text(json.dumps({
        "container_id": "authoring",
        "language": "typescript",
    }), encoding="utf-8")
    monkeypatch.setattr(
        breach_workflow,
        "_touched_files_from_diff",
        lambda *_args, **_kwargs: ("src/core/widget.ts",),
    )
    monkeypatch.setattr(
        breach_workflow, "validate_breach_admission",
        lambda *_args, **_kwargs: None,
    )

    def _preflight(executed, observed=None):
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
                observed_test_path=observed,
            ),
            cwd=str(tmp_path),
            diff_artifact=diff,
            corpus=corpus,
            spec=corpus.latest_spec(),
            base_treeish="HEAD",
        )

    diff_files = ("src/core/widget.ts",)
    assert _preflight([_PLAIN]).test_file_relative == "test/unit/breach.js"
    assert _placed(
        tmp_path, diff=diff_files, executed_test_paths=(_PLAIN,),
    ) == "test/unit/breach.js"
    assert _preflight(None, [_PLAIN]).test_file_relative == (
        "test/unit/breach.js"
    )
    assert _preflight(None).test_file_relative == "src/core/breach.test.ts"
    # A file of the copied name in the tree: both take the alternative stem.
    _tree(tmp_path, ("test/unit/breach.js",))
    assert _preflight([_PLAIN]).test_file_relative == (
        "test/unit/breach_attack.js"
    )
    assert _placed(
        tmp_path, diff=diff_files, executed_test_paths=(_PLAIN,),
    ) == "test/unit/breach_attack.js"


def test_a_suffix_less_seed_places_the_seeded_tier_beside_it(
    tmp_path, monkeypatch,
):
    """S1-13: an accepted earlier tier ran a suffix-less test file."""

    seed = "test/unit/y.js"
    base = {
        relative: b"// fixture\n"
        for relative in ("__integration__/x.test.ts", seed)
    }

    argv, scope, _child, record = _run_seeded_tier(
        tmp_path, monkeypatch, metadata=dict(_CONTAINER),
        reference=_reference({seed: 22}), base_files=base,
    )

    assert argv[argv.index("--observed-test-path") + 1] == seed
    assert scope == ("test/unit/breach.js",)
    assert record["test_file"] == "test/unit/breach.js"
    assert record["basis"] == "beside_observed"
    assert record["beside_observed"] is True
