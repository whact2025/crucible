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

Provenance rule. It covers every gate setting of this module: task and
repository command entries, Go forms (environment, build tags, skipped
test names, excluded packages) and probe profiles (working directory,
executable, setup command). Every entry states its visible ground in one
comment line of the form ``# Ground: <kind>: <text>`` directly above its
key, where ``<kind>`` is ``repository-configuration`` (the repository's
own scripts, manifests or CI configuration at the task's base commit name
this command or setting), ``measured-unchanged`` (a play of the gate on
the unchanged repository showed the behaviour the setting answers, with
its count and date), ``public-description`` (the public task description
states it), or ``none-stated-yet`` (no visible ground is stated yet; such
entries may only become fewer). Each selection, filter, environment
setting and left-out test in the entry is explained by that ground.
Nothing is derived from a grader's files, a grader's results, a solution,
or where hidden tests live, and a comment never states such facts. An
entry does not list test files; the gate runs the repository's own
selection. Test fixtures, documents and role instructions are not gate
settings and are outside this rule.

A gate setting that names a path absent from the unchanged checkout is
refused before any model call (``gate_names_absent_path``), a guarded form
such as ``$(test -f <file> && echo <file>)`` included. Not admissible for
that reason, although they could be legitimate: a command naming a file
that an earlier step of the same command generates, a path the command
creates, and an option value or positional word with a ``/`` that is not
a path (a pattern or a module name) written as its own word.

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
import re
import shlex
from pathlib import PurePosixPath


@dataclasses.dataclass(frozen=True)
class JavaScriptProbeProfile:
    """Sealed exact-test invocation for a project with non-root tooling."""

    parser_kind: str
    workdir: str
    executable: tuple[str, ...]
    setup_command: str = ""


# The only environment a Go form may set: each name with the values the
# calibrated entries need.  Nothing that changes the toolchain, the module
# cache, the proxy or the go command's own flags.
_GO_FORM_ENVIRONMENT: dict[str, frozenset[str]] = {
    "CONTEXT": frozenset({"abs"}),
    "USER": frozenset({"crucible"}),
}
_GO_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_GO_TAG_RE = re.compile(r"[A-Za-z0-9_.]+")
_GO_PACKAGE_PREFIX_RE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
# One plan-recorded build setting is one Go build tag: the gate's tag regex.
GO_BUILD_TAG_RE = _GO_TAG_RE
MAX_BUILD_SETTINGS = 8
_MAX_BUILD_SETTING_CHARS = 64
_GO_RELEASE_TAG_RE = re.compile(r"go1\.\d+")
# Words the Go toolchain itself satisfies or reserves in build constraints
# (go/build's known operating systems and architectures, and the toolchain
# words): as a recorded setting each would change file selection wholesale.
_GO_RESERVED_BUILD_WORDS = frozenset({
    # GOOS
    "aix", "android", "darwin", "dragonfly", "freebsd", "hurd", "illumos",
    "ios", "js", "linux", "nacl", "netbsd", "openbsd", "plan9", "solaris",
    "wasip1", "windows", "zos",
    # GOARCH
    "386", "amd64", "amd64p32", "arm", "arm64", "arm64be", "armbe",
    "loong64", "mips", "mipsle", "mips64", "mips64le", "mips64p32",
    "mips64p32le", "ppc", "ppc64", "ppc64le", "riscv", "riscv64", "s390",
    "s390x", "sparc", "sparc64", "wasm",
    # toolchain words
    "cgo", "gc", "gccgo", "ignore", "unix",
})


def go_build_setting_refusal(tag: object) -> str | None:
    """Why ``tag`` is not an admissible plan-recorded build setting, or None.

    A setting is one Go build tag token, at most 64 characters, starting
    with a letter, a digit or ``_``, and not a word the Go toolchain itself
    satisfies (an operating system, an architecture, a toolchain word or a
    release tag such as ``go1.21``).
    """

    if not isinstance(tag, str):
        return f"build setting {tag!r} is not a string"
    if GO_BUILD_TAG_RE.fullmatch(tag) is None:
        return f"build setting {tag!r} is not one build tag token"
    if len(tag) > _MAX_BUILD_SETTING_CHARS:
        return (
            f"build setting {tag!r} is longer than "
            f"{_MAX_BUILD_SETTING_CHARS} characters"
        )
    if tag[0] == ".":
        return f"build setting {tag!r} does not start with a letter, digit or _"
    if tag in _GO_RESERVED_BUILD_WORDS or _GO_RELEASE_TAG_RE.fullmatch(tag):
        return (
            f"build setting {tag!r} is a word the Go toolchain itself sets "
            "(an operating system, an architecture, a toolchain word or a "
            "release tag)"
        )
    return None


@dataclasses.dataclass(frozen=True)
class GoTestForm:
    """Runner-owned Go gate: the runner renders the gate command from it,
    and the exact observation of one attack runs ``go list`` and ``go test``
    with the same environment and build tags.

    ``skip_tests`` are exact top-level test names (one anchored ``-skip``);
    ``exclude_packages`` are package directories relative to /app, each
    leaving out itself and everything below it.
    """

    env: tuple[tuple[str, str], ...] = ()
    build_tags: tuple[str, ...] = ()
    skip_tests: tuple[str, ...] = ()
    exclude_packages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("build_tags", "skip_tests", "exclude_packages"):
            values = getattr(self, field)
            if not isinstance(values, tuple) or not all(
                isinstance(value, str) for value in values
            ):
                raise ValueError(
                    f"Go form {field} is not a tuple of str: {values!r}"
                )
        if not isinstance(self.env, tuple) or not all(
            isinstance(item, tuple)
            and len(item) == 2
            and all(isinstance(part, str) for part in item)
            for item in self.env
        ):
            raise ValueError(
                f"Go form env is not a tuple of str pairs: {self.env!r}"
            )
        names = [name for name, _value in self.env]
        if len(set(names)) != len(names):
            raise ValueError(f"Go form names a variable twice: {names!r}")
        for name, value in self.env:
            if value not in _GO_FORM_ENVIRONMENT.get(name, frozenset()):
                raise ValueError(
                    f"Go form environment is not allowed: {name}={value!r}"
                )
        for tag in self.build_tags:
            if _GO_TAG_RE.fullmatch(tag) is None:
                raise ValueError(f"Go form build tag is not one tag: {tag!r}")
        for name in self.skip_tests:
            if _GO_IDENTIFIER_RE.fullmatch(name) is None:
                raise ValueError(f"Go form skip is not a test name: {name!r}")
            # Every Go attack is named TestBreach<Name>: a form never skips
            # one, so no attack is left out of the suite yet observed alone.
            if name.startswith("TestBreach"):
                raise ValueError(
                    f"Go form skip is named like a breach attack: {name!r}"
                )
        for prefix in self.exclude_packages:
            if (
                _GO_PACKAGE_PREFIX_RE.fullmatch(prefix) is None
                or PurePosixPath(prefix).as_posix() != prefix
                or any(part in {".", ".."} for part in prefix.split("/"))
            ):
                raise ValueError(
                    f"Go form package exclusion is not a clean path: {prefix!r}"
                )

    def go(self, verb: str) -> str:
        """``go <verb>`` with the form's environment and build tags."""

        environment = "".join(
            f"{name}={shlex.quote(value)} " for name, value in self.env
        )
        tags = (
            " -tags " + shlex.quote(",".join(self.build_tags))
            if self.build_tags else ""
        )
        return f"{environment}go {verb}{tags}"

    def with_build_setting(self, tag: str) -> GoTestForm:
        """This form with one more build tag, validated as every tag is."""

        return dataclasses.replace(
            self, build_tags=tuple(dict.fromkeys((*self.build_tags, tag))),
        )

    def excludes_directory(self, directory: str) -> bool:
        """True when a package directory (relative to /app) is left out."""

        return any(
            directory == prefix or directory.startswith(prefix + "/")
            for prefix in self.exclude_packages
        )

    def gate_command(self) -> str:
        """The gate: build and test every package the form keeps."""

        if self.exclude_packages:
            alternatives = "|".join(
                prefix.replace(".", "\\.") for prefix in self.exclude_packages
            )
            kept = f" ./... | grep -v -E '^/app/({alternatives})(/|$)'"
            # -e: a package left out may not load (abs's js imports
            # syscall/js); one that is kept and does not load fails the build.
            # Only packages with non-test files are built: go build refuses
            # a named directory of test files only, which ./... passes over.
            head = (
                "cd /app && set -o pipefail && "
                f"pkgs=$({self.go('list')} -e -f '{{{{.Dir}}}}'{kept}) && "
                f"built=$({self.go('list')} -e -f "
                f"'{{{{if or .GoFiles .CgoFiles}}}}{{{{.Dir}}}}{{{{end}}}}'"
                f"{kept}) && "
            )
            built, packages = "$built", "$pkgs"
        else:
            head = "cd /app && "
            built = packages = "./..."
        command = (
            f"{head}{self.go('build')} {built} && "
            f"{self.go('test')} -json {packages}"
        )
        if self.skip_tests:
            command += " -skip " + shlex.quote(
                "^(" + "|".join(self.skip_tests) + ")$"
            )
        return command

# task_id → command. Most specific; wins over a repo-level entry.
_TASK_OVERRIDES: dict[str, str] = {
    # boa-dev/boa (rust): the whole workspace grows target/ by ~20 GB per
    # checkout and takes ~16 min; the task's storage quota is 20 GiB over
    # all checkouts. Scope to boa_engine (calibrated on the unchanged
    # repository). Left out: the
    # other 19 workspace members (green at base_commit) and CI's
    # annex-b,intl_bundled,experimental,embedded_lz4 features (+7 tests).
    # The reason is the storage quota and time, not the network or the
    # image, which is the reason the other entries leave tests out; it is
    # accepted for this task only. Green at base_commit offline: 1247
    # passed, 3 ignored (calibrated 2026-11-28).
    # Ground: none-stated-yet: the choice of crate is calibrated on the unchanged repository.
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
    # Ground: none-stated-yet: no visible ground is stated yet.
    "clack-async-autocomplete-options": JavaScriptProbeProfile(
        parser_kind="vitest",
        workdir="/app/packages/prompts",
        executable=("pnpm", "exec", "vitest"),
    ),
    # Ground: none-stated-yet: no visible ground is stated yet.
    "optique-conditional-option-dependencies": JavaScriptProbeProfile(
        parser_kind="node-tap",
        workdir="/app/packages/core",
        executable=("node", "--experimental-transform-types"),
        setup_command="pnpm exec tsdown",
    ),
    # Ground: none-stated-yet: no visible ground is stated yet.
    "ink-grid-box-layout": JavaScriptProbeProfile(
        parser_kind="ava-tap",
        workdir="/app",
        executable=("npx", "--no-install", "ava"),
    ),
    # keajs/kea: the image sets NODE_ENV=production and jest's transform
    # needs BABEL_ENV=test (see the repository entry); without them the
    # default probe fails with a SyntaxError and runs no test.
    # Ground: none-stated-yet: NODE_ENV=test rests on the image's NODE_ENV=production, not on the repository's configuration; BABEL_ENV=test is the repository entry's.
    "kea-atomic-signal-selectors": JavaScriptProbeProfile(
        parser_kind="jest",
        workdir="/app",
        executable=(
            "env", "NODE_ENV=test", "BABEL_ENV=test", "pnpm", "exec", "jest",
        ),
    ),
}

# repo (``owner/name`` short form) → runner-owned Go form.  A Go entry is a
# form, not a command string: the gate is rendered from it, and the
# adversarial phase observes each attack with the same environment and tags
# and refuses an attack file in an excluded package; a form cannot skip a
# test named like an attack.  A free Go command string is refused by that
# phase.
_GO_TEST_FORMS: dict[str, GoTestForm] = {
    # --- Go (calibrated 2026-06-16; the per-language default `go test
    #     ./...` fails at BASELINE on these repos, making the gate a
    #     false-negative — see benchmark_logs/dev_verify_calib). ---
    #
    # abs-lang/abs: CONTEXT=abs in the env is calibrated on the unchanged
    # repository; util/TestUpdateAvailable is a version/update check; the `js` package
    # is a gopherjs build the container's build constraints exclude. Set
    # the env var, drop js, skip the update check → green at base_commit
    # (evaluator/parser/ast/etc. run).
    # evaluator/TestMisc (cd, pwd) calls user.Current(); the runtime uid has
    # no passwd entry, so cgo's lookup fails ("unknown userid"). The
    # osusergo tag selects Go's pure os/user, which falls back to $USER and
    # $HOME; cgo stays on for the rest. evaluator/TestCommand starts a
    # background `sleep 10` that it never ends (`echo 123; sleep 10 &`), and
    # the exec supervisor fails a command that leaves a descendant behind,
    # so that test cannot pass in the supervised container: left out, by
    # its whole name. Green at base_commit with TestMisc included
    # (recalibrated 2026-11-28; 168 passed as a form, 2026-11-29).
    # Ground: none-stated-yet: CONTEXT=abs is calibrated on the unchanged repository.
    "abs-lang/abs": GoTestForm(
        env=(("CONTEXT", "abs"), ("USER", "crucible")),
        build_tags=("osusergo",),
        skip_tests=("TestUpdateAvailable", "TestCommand"),
        exclude_packages=("js",),
    ),
    # alecthomas/participle: lexer/internal/conformance
    # TestLexerConformanceGenerated `go run`s a program of the nested
    # _examples module, which requires github.com/alecthomas/kong v1.6.1;
    # the image never downloaded it, so the test cannot pass without
    # network (it fails as root in the image too). Skip that one test →
    # green at base_commit (168 passed; calibrated 2026-11-27; the same as
    # a form, 2026-11-29).
    # Ground: measured-unchanged: the skipped test needs a module the image never downloaded; green at base_commit (168 passed; 2026-11-27, as a form 2026-11-29).
    "alecthomas/participle": GoTestForm(
        skip_tests=("TestLexerConformanceGenerated",),
    ),
    # rhysd/actionlint: the network-dependent scripts/generate-* codegen
    # tests (fetch remote YAML / detect releases) fail under
    # --network=none. Scope past scripts/ — the main package is green at
    # baseline (1732 passed, 16 skipped as a form, offline, 2026-11-29).
    # Ground: measured-unchanged: the scripts/ codegen tests fail under --network=none; green at baseline (1732 passed, 16 skipped as a form, offline, 2026-11-29).
    "rhysd/actionlint": GoTestForm(exclude_packages=("scripts",)),
}

# repo (``owner/name`` short form, matching ``DeepSWEInstance.repo``) →
# command. Applies to every task in the repo unless a ``task_id`` entry
# overrides it.
_REPO_OVERRIDES: dict[str, str] = {
    # --- TypeScript (calibrated 2026-06-16; the `npm test` default
    #     mis-fires per-project — it runs typechecks/bundle tests that
    #     fail at baseline. Each project's real unit-test runner is green). ---
    #
    # jeffijoe/awilix: `npm test` = `npm run check && jest` — the `check`
    # typecheck fails on a deliberately-broken examples/ file. Run jest
    # directly, ignoring rollup.test.ts (it imports the built lib/ bundle,
    # which needs a build step the dev_verify gate shouldn't require).
    # Ground: repository-configuration: `npm test` is `npm run check && jest`; the check fails at base; the left-out test imports the built bundle.
    "jeffijoe/awilix": "cd /app && npx jest --testPathIgnorePatterns rollup",
    # arktypeio/arktype: mocha via `pnpm test` (= testTyped --skipTypes).
    # Green at baseline (1693 passing); pin pnpm to avoid npm→pnpm drift.
    # Ground: repository-configuration: `pnpm test` runs the project's mocha suite; green at baseline (1693 passing).
    "arktypeio/arktype": "cd /app && pnpm test",
    # bombshell-dev/clack: pnpm workspace monorepo; `pnpm test` builds then
    # runs every package's vitest suite. Green at baseline.
    # Ground: repository-configuration: `pnpm test` builds then runs every package's vitest suite; green at baseline.
    "bombshell-dev/clack": "cd /app && pnpm test",
    # dahlia/optique: no root package.json. The @optique/core workspace
    # package builds then runs Node's TAP-emitting test runner; the choice
    # of that package is calibrated on the unchanged repository.
    # Ground: none-stated-yet: the choice of the @optique/core package is calibrated on the unchanged repository.
    "dahlia/optique": "cd /app/packages/core && pnpm test",
    # vadimdemedes/ink: npm test includes a base-red typecheck/lint phase.
    # AVA's TAP reporter is deterministic and covers the project's real tests.
    # Ground: repository-configuration: `npm test` includes a typecheck/lint phase that is red at base; AVA covers the project's tests.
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
    # Ground: repository-configuration: `npm test` is jest, which needs no build; the build cannot pass in the image; green at base_commit (1177 passed; 2026-11-28).
    "platers/obsidian-linter": (
        "cd /app && npx --no-install jest --silent --reporters=summary"
    ),
    # keajs/kea (ts): the image sets NODE_ENV=production (mars-base), so
    # React's act() refuses to run and 45 of 156 jest tests fail at base;
    # the package script's BABEL_ENV=test is needed for jest's transform.
    # Same steps as `npm test` (jest, tsd, tsc); --silent drops the
    # "● Console" blocks. No test is left out. Green at base_commit offline
    # as the runtime uid: 156 passed (calibrated 2026-11-28).
    # Ground: none-stated-yet: NODE_ENV=test rests on the image's NODE_ENV=production, not on the repository's configuration; the steps of `npm test` (jest, tsd, tsc) and BABEL_ENV=test are the package script's.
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
    # Ground: repository-configuration: the repository is a cargo workspace; root `cargo test` collects 0 tests, --workspace runs the member crates' tests.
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
    # Ground: repository-configuration: the project's CI test command (ci.yml) sets both; green at base_commit offline (608 passed, 28 ignored; 2026-11-28).
    "pest-parser/pest": (
        "cd /app && cargo build --quiet && FORCE_COLOR=1 cargo test "
        "--workspace --no-fail-fast --features "
        "pretty-print,const_prec_climber,memchr,grammar-extras,miette-error"
    ),
    # KaTeX/KaTeX (js): `npm test` = `yarn test:lint && test:ts &&
    # test:jest`; lint/ts + a yarn-version pin (yarn@4 vs global yarn 1)
    # break it. jest alone is the unit suite → 1254 passed.
    # Ground: repository-configuration: `npm test` is lint, ts and jest; lint, ts and a yarn version pin break it; jest alone is the unit suite (1254 passed).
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
    if repo and repo in _GO_TEST_FORMS:
        return _GO_TEST_FORMS[repo].gate_command()
    if repo and repo in _REPO_OVERRIDES:
        return _REPO_OVERRIDES[repo]
    return None


def resolve_go_test_form(command: str) -> GoTestForm | None:
    """Return the Go form whose rendered gate is exactly ``command``.

    A Go gate command that is not one form's rendering is a free command
    string, which the adversarial phase refuses.
    """

    for form in _GO_TEST_FORMS.values():
        if form.gate_command() == command:
            return form
    return None


def resolve_javascript_probe_profile(
    *, task_id: str,
) -> JavaScriptProbeProfile | None:
    """Return a runner-owned exact-probe profile for one calibrated task."""

    return _JAVASCRIPT_PROBE_PROFILES.get(task_id)


__all__ = [
    "GO_BUILD_TAG_RE",
    "GoTestForm",
    "JavaScriptProbeProfile",
    "MAX_BUILD_SETTINGS",
    "go_build_setting_refusal",
    "resolve_dev_verify_command",
    "resolve_go_test_form",
    "resolve_javascript_probe_profile",
]
