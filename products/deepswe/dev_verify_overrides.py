# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Crucible-owned per-project ``dev_verify`` command overrides.

The deep-swe corpus is cloned read-only (``datacurve-ai/deep-swe``), so
per-project test-command overrides live HERE, under crucible's control,
rather than as a dataset fork. The per-language defaults in
``deepswe_dev_verify._LANG_TO_COMMAND`` (bounded ``pytest`` / ``cargo test``
/ …) mis-fire on the ~10-20% of projects whose native test orchestrator
they bypass — e.g. adaptix / mashumaro drive their matrices through
``nox`` / ``tox``, which a plain ``pytest`` invocation skips.

Entries are added only when a project requires a narrower or differently
orchestrated command than the language default.

Resolution precedence: an exact ``task_id`` entry wins over a
``repo``-level entry (some overrides apply to a whole repo, some to a
single task). A resolved command is threaded into
``deepswe_metadata["dev_verify_command"]`` by the deepswe worker
(``workflows/deepswe.py::_build_run_architect_kwargs``) and honored by
``deepswe_dev_verify`` over the per-language default.

Command contract: identical to ``_LANG_TO_COMMAND`` entries — the string
runs as ``bash -c <command>`` inside the AUTHORING container, so it must
``cd /app`` itself (the wrapper prepends nothing).
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class JavaScriptProbeProfile:
    """Sealed exact-test invocation for a project with non-root tooling."""

    parser_kind: str
    workdir: str
    executable: tuple[str, ...]
    setup_command: str = ""

# task_id → command. Most specific; wins over a repo-level entry.
_TASK_OVERRIDES: dict[str, str] = {
    # testem/testem (js): `npm test` runs the full mocha suite, but the
    # browser-launcher / parallel-instance / executable-hook integration
    # tests can't pass headless under --network=none. Scope to the bail
    # task's domain + deterministic core units (incl. the hidden
    # adapter_abort_tests.js) → green at baseline (114 passing). Task-level
    # because the file set is bail-specific; a launcher-domain testem task
    # would need its own subset. (calibrated 2026-06-16)
    # NOTE: this is an EXPLICIT-file list (not a glob), so it must include
    # the breach Defender's test file. breach.py mirrors the project's
    # *_tests.js convention → tests/breach_tests.js; list it here so the
    # per-round breach gate actually runs the adversarial tests. The
    # trailing file is harmless when absent (mocha skips a missing path
    # arg via the shell glob? no — list it only if present): we pass it
    # unconditionally; mocha errors on a truly-missing file, but the
    # Defender writes it before the gate runs, and a no-attack round
    # writes nothing — so guard with a shell test.
    "testem-bail-on-test-failure": (
        "cd /app && npx mocha tests/bail_on_test_failure_tests.js "
        "tests/reporter_bail_output_tests.js tests/adapter_abort_tests.js "
        "tests/client_abort_tests.js tests/server_abort_tests.js "
        "tests/config_tests.js tests/fileutils_tests.js "
        "tests/strutils_tests.js tests/process-ctl_tests.js "
        "tests/mocha_adapter_tests.js "
        "$(test -f tests/breach_tests.js && echo tests/breach_tests.js)"
    ),
    # boa-dev/boa (rust): the whole workspace grows target/ by ~20 GB per
    # checkout and takes ~16 min; the task's storage quota is 20 GiB over
    # all checkouts. Scope to boa_engine, the task's crate. Left out: the
    # other 19 workspace members (green at base_commit) and CI's
    # annex-b,intl_bundled,experimental,embedded_lz4 features (+7 tests).
    # The reason is the storage quota and time, not the network or the
    # image, which is the reason the other entries leave tests out; it is
    # accepted for this task only. Green at base_commit offline: 1247
    # passed, 3 ignored (calibrated 2026-11-28).
    "boa-hierarchical-evaluation-cancellation": (
        "cd /app && cargo build --quiet -p boa_engine && "
        "cargo test -p boa_engine --no-fail-fast"
    ),
}


# Exact probes cannot safely reverse-engineer arbitrary shell scripts. Profiles
# pin only the projects whose package/workspace context or runtime flags differ
# from a normal nearest-package invocation. Dynamic test file/title arguments
# are appended and shell-quoted by the runner.
_JAVASCRIPT_PROBE_PROFILES: dict[str, JavaScriptProbeProfile] = {
    "clack-async-autocomplete-options": JavaScriptProbeProfile(
        parser_kind="vitest",
        workdir="/app/packages/prompts",
        executable=("pnpm", "exec", "vitest"),
    ),
    "optique-conditional-option-dependencies": JavaScriptProbeProfile(
        parser_kind="node-tap",
        workdir="/app/packages/core",
        executable=("node", "--experimental-transform-types"),
        setup_command="pnpm exec tsdown",
    ),
    "ink-grid-box-layout": JavaScriptProbeProfile(
        parser_kind="ava-tap",
        workdir="/app",
        executable=("npx", "--no-install", "ava"),
    ),
    # keajs/kea: the image sets NODE_ENV=production and jest's transform
    # needs BABEL_ENV=test (see the repository entry); without them the
    # default probe fails with a SyntaxError and runs no test.
    "kea-atomic-signal-selectors": JavaScriptProbeProfile(
        parser_kind="jest",
        workdir="/app",
        executable=(
            "env", "NODE_ENV=test", "BABEL_ENV=test", "pnpm", "exec", "jest",
        ),
    ),
}

# repo (``owner/name`` short form, matching ``DeepSWEInstance.repo``) →
# command. Applies to every task in the repo unless a ``task_id`` entry
# overrides it.
_REPO_OVERRIDES: dict[str, str] = {
    # --- Go (calibrated 2026-06-16; the per-language default `go test
    #     ./...` fails at BASELINE on these repos, making the gate a
    #     false-negative — see benchmark_logs/dev_verify_calib). ---
    #
    # abs-lang/abs: TestEnv + TestCommand expect CONTEXT=abs in the env
    # (the dataset's test.sh sets it; the dep-baked container does not);
    # util/TestUpdateAvailable is a version/update check; the `js` package
    # is a gopherjs build the container's build constraints exclude. Set
    # the env var, drop js, skip the update check → green at base_commit
    # (evaluator/parser/ast/etc. — the packages both abs tasks touch — run).
    # evaluator/TestMisc (cd, pwd) calls user.Current(); the runtime uid has
    # no passwd entry, so cgo's lookup fails ("unknown userid"). The
    # osusergo tag selects Go's pure os/user, which falls back to $USER and
    # $HOME; cgo stays on for the rest. evaluator/TestCommand starts a
    # background `sleep 10` that it never ends (`echo 123; sleep 10 &`), and
    # the exec supervisor fails a command that leaves a descendant behind,
    # so that test cannot pass in the supervised container: left out, by
    # its whole name. Green at base_commit with TestMisc included
    # (recalibrated 2026-11-28).
    "abs-lang/abs": (
        'cd /app && CONTEXT=abs USER=crucible go test -tags osusergo -json '
        '$(go list ./... | grep -v "/js$") '
        "-skip '^(TestUpdateAvailable|TestCommand)$'"
    ),
    # alecthomas/participle: lexer/internal/conformance
    # TestLexerConformanceGenerated `go run`s a program of the nested
    # _examples module, which requires github.com/alecthomas/kong v1.6.1;
    # the image never downloaded it, so the test cannot pass without
    # network (it fails as root in the image too). Skip that one test →
    # green at base_commit (168 passed; calibrated 2026-11-27).
    "alecthomas/participle": (
        "cd /app && go build ./... && go test -json ./... "
        "-skip TestLexerConformanceGenerated"
    ),
    # rhysd/actionlint: the network-dependent scripts/generate-* codegen
    # tests (fetch remote YAML / detect releases) fail under
    # --network=none. Scope past scripts/ — the main package (where
    # rule_action_pinning + its hidden test live) is green at baseline.
    "rhysd/actionlint": (
        'cd /app && go test -json '
        '$(go list ./... | grep -v "/scripts/")'
    ),
    # --- TypeScript (calibrated 2026-06-16; the `npm test` default
    #     mis-fires per-project — it runs typechecks/bundle tests that
    #     fail at baseline. Each project's real unit-test runner is green). ---
    #
    # jeffijoe/awilix: `npm test` = `npm run check && jest` — the `check`
    # typecheck fails on a deliberately-broken examples/ file. Run jest
    # directly, ignoring rollup.test.ts (it imports the built lib/ bundle,
    # which needs a build step the dev_verify gate shouldn't require).
    "jeffijoe/awilix": "cd /app && npx jest --testPathIgnorePatterns rollup",
    # arktypeio/arktype: mocha via `pnpm test` (= testTyped --skipTypes).
    # Green at baseline (1693 passing); pin pnpm to avoid npm→pnpm drift.
    "arktypeio/arktype": "cd /app && pnpm test",
    # bombshell-dev/clack: pnpm workspace monorepo; `pnpm test` builds then
    # runs every package's vitest suite (packages/core + packages/prompts,
    # where the task's hidden tests live). Green at baseline.
    "bombshell-dev/clack": "cd /app && pnpm test",
    # dahlia/optique: no root package.json. The affected @optique/core
    # workspace package builds then runs Node's TAP-emitting test runner.
    "dahlia/optique": "cd /app/packages/core && pnpm test",
    # vadimdemedes/ink: npm test includes a base-red typecheck/lint phase.
    # AVA's TAP reporter is deterministic and covers the project's real tests.
    "vadimdemedes/ink": "cd /app && npx ava --tap",
    # platers/obsidian-linter (ts): `npm run build` (esbuild) cannot pass in
    # the image, as root too: the image installs with pnpm, whose isolated
    # node_modules does not hoist the phantom imports
    # micromark-extension-frontmatter (src/utils/mdast.ts) and expect
    # (__integration__), and esbuild ignores NODE_PATH. A failed build also
    # leaves esbuild's service process behind. `npm test` is jest, which
    # needs no build. Run jest on its whole configured set (59 suites).
    # --silent drops the "● Console" blocks; --reporters=summary prints each
    # failure once. Left out: the esbuild bundle only (not buildable from
    # the image). Green at base_commit (1177 passed; calibrated 2026-11-28).
    "platers/obsidian-linter": (
        "cd /app && npx --no-install jest --silent --reporters=summary"
    ),
    # keajs/kea (ts): the image sets NODE_ENV=production (mars-base), so
    # React's act() refuses to run and 45 of 156 jest tests fail at base;
    # the package script's BABEL_ENV=test is needed for jest's transform.
    # Same steps as `npm test` (jest, tsd, tsc); --silent drops the
    # "● Console" blocks. No test is left out. Green at base_commit offline
    # as the runtime uid: 156 passed (calibrated 2026-11-28).
    "keajs/kea": (
        "cd /app && npm run build --if-present && "
        "NODE_ENV=test BABEL_ENV=test pnpm exec jest --silent && "
        "pnpm run test:tsd && pnpm run test:types"
    ),
    # --- Per-project default mis-fires found in the 6-default
    #     verification (calibrated 2026-06-16; defaults fail/no-op at
    #     baseline even in "validated" languages — dev_verify is
    #     per-project, not per-language). ---
    #
    # PyCQA/bandit (py) has no entry, on purpose. A root `pytest` collects
    # one of bandit's lint-sample files (bandit/core/test_properties.py) and
    # reports one error for it; the default command prints failed and
    # errored ids, so that error is compared as one that was there before.
    # A command override would keep the task out of the adversarial phase,
    # which refuses one on a Python task.
    # noahbald/oxvg (rust): a cargo WORKSPACE — root `cargo test` collects
    # 0 tests (no-op gate). --workspace runs the member crates' tests.
    "noahbald/oxvg": "cd /app && cargo test --workspace",
    # pest-parser/pest (rust): default features fail at base:
    # vm/tests/surround.rs `quote` needs grammar-extras ("PUSH_LITERAL
    # requires feature grammar-extras"), and pest's miette_error asserts
    # colored output. The project's CI test command (ci.yml) sets both;
    # `--release` is dropped (the image warmed debug). --all-features cannot
    # build (not-bootstrap-in-src pulls cargo-util, which needs a newer rustc
    # than the image's 1.92). Of the 28 ignored tests, 1 is #[ignore] and 27
    # are ```ignore doc blocks, all marked by the authors. Green at
    # base_commit offline: 608 passed, 28 ignored (calibrated 2026-11-28).
    "pest-parser/pest": (
        "cd /app && cargo build --quiet && FORCE_COLOR=1 cargo test "
        "--workspace --no-fail-fast --features "
        "pretty-print,const_prec_climber,memchr,grammar-extras,miette-error"
    ),
    # KaTeX/KaTeX (js): `npm test` = `yarn test:lint && test:ts &&
    # test:jest`; lint/ts + a yarn-version pin (yarn@4 vs global yarn 1)
    # break it. jest alone is the unit suite → 1254 passed.
    "KaTeX/KaTeX": "cd /app && npx jest",
}


def resolve_dev_verify_command(*, task_id: str, repo: str = "") -> str | None:
    """Return the crucible-owned ``dev_verify`` command override for a
    task, or ``None`` when none is registered (the caller falls back to
    the per-language default in ``deepswe_dev_verify._LANG_TO_COMMAND``).

    An exact ``task_id`` match takes precedence over a ``repo`` match.
    """
    if task_id in _TASK_OVERRIDES:
        return _TASK_OVERRIDES[task_id]
    if repo and repo in _REPO_OVERRIDES:
        return _REPO_OVERRIDES[repo]
    return None


def resolve_javascript_probe_profile(
    *, task_id: str,
) -> JavaScriptProbeProfile | None:
    """Return a runner-owned exact-probe profile for one calibrated task."""

    return _JAVASCRIPT_PROBE_PROFILES.get(task_id)


__all__ = [
    "JavaScriptProbeProfile",
    "resolve_dev_verify_command",
    "resolve_javascript_probe_profile",
]
