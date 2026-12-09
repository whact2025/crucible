# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Decisions of the narrow replay of a now-and-then failing test at a gate.

A tier's shipping gate plays the project's suite once.  A repository test that
fails now and then on unchanged code can therefore fail that gate after the
same test passed at the tier's final gate on byte-identical candidate bytes.
This module decides, without I/O of its own (file content reaches it only
through the one bounded reader the tier hands to ``changed_path_reason``),
whether such a red play may be replayed and whether the replay may stand in
for it:

* ``select_replay_ids`` names the new failures of the red play that are
  eligible: at most ``FLAKY_REPLAY_CAP`` ids of a comparable regression with no
  worsened failure, the same runner envelope and test counts as the earlier
  green play, and no other check of the gate failed.
* ``changed_path_reason`` refuses an id unless it can be excluded that the
  run itself changed the file that holds its test (base-side evidence would
  be about another version of it).  It recognises a fixed table of id shapes
  (``RECOGNISED_ID_SHAPES``); any other shape cannot be excluded and is
  refused.  Refusing costs one replay; passing wrongly would let a run's own
  breakage through.  An id that names a file must also be verified from
  content: its leaf title is in the unchanged named file and in no file the
  run changed or added.
* ``FlakyEvidenceRecord`` keeps, for one run, the base evidence plays already
  spent per test id and the first evidence play found per clean base, so a
  later decision on the same id consults it instead of playing again.
* ``plan_request`` gives the per-id play budgets of one evidence call.
* ``judge`` tolerates the red play only on base-side evidence about each id on
  the unchanged code (a fresh evidence play, or the run's own earlier one with
  its original record) and a fully green second play of the whole gate.

Everything else fails as the gate fails today.  The tier owns the runner calls,
the workspace re-proof and the gate record; ``replay_record`` builds that
record.  The switch ``FLAKY_GATE_REPLAY_ENABLED`` ships on; the tier consults
it only at its shipping gate.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.runners.capabilities import (
    FLAKY_BASE_EVIDENCE_V1,
    trusted_runner_has_capability,
)
from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_OUTPUT_KEY,
    FLAKY_BASE_EVIDENCE_VALUE,
    FLAKY_BASE_PLAYS_PER_ID,
    FLAKY_ID_MAX_CHARS,
    FLAKY_REPLAY_CAP,
    BaseEvidenceRecord,
    base_identity_key,
    parse_record,
    record_payload,
)
from crucible.common.runners.repair_progress import (
    FAILING_TEST_IDS_OUTPUT_KEY,
    bounded_failing_test_ids,
)

from . import _build_verify
from ._build_verify import BuildVerifyOutcome, RunnerResult

# The workflow switch, on: the tier's shipping gate may replay an eligible red
# play.  Off (still supported): the shipping gate behaves exactly as it did
# before this module existed (no record, no runner call, no git read).
FLAKY_GATE_REPLAY_ENABLED = True

GATE_RECORD_SCHEMA = "crucible.tier.flaky-gate-replay.v2"
GATE_RECORD_SUMMARY_KEY = "phase_5_flaky_gate_replay"
GATE_RECORD_STATUSES = frozenset({
    "tolerated",
    "not_tolerated",
    "no_base_evidence",
    "workspace_changed",
    "replay_unavailable",
    "replay_timeout",
    "base_unavailable",
})

IdentityKey = tuple[str, str, str, str, str]

# Counts that must be equal between the plays compared (besides tests run).
_NEUTRAL_COUNTS = (
    "tests_skipped",
    "tests_deselected",
    "tests_expected_failed",
    "tests_unexpected_successes",
    "tests_rerun",
)
# The red play must be one comparable regression of the suite command.
_RED_PLAY_EXACT = (
    ("returncode", 1.0),
    ("dev_verify_candidate_process_returncode", 1.0),
    ("dev_verify_candidate_returncode", 1.0),
    ("dev_verify_structurally_valid", 1.0),
    ("dev_verify_failure_set_complete", 1.0),
    ("dev_verify_baseline_attempted", 1.0),
    ("dev_verify_baseline_passed", 0.0),
    ("dev_verify_candidate_incomparable", 0.0),
    ("dev_verify_baseline_unavailable", 0.0),
)
# Other checks of the gate: each absent or zero on the red play.
_OTHER_CHECKS = (
    "dev_verify_infrastructure_unavailable",
    "dev_verify_gate_residue_unavailable",
    "dev_verify_declared_probe_unavailable",
    "dev_verify_source_unusable",
    "dev_verify_clean_probe_unavailable",
    "dev_verify_command_not_started",
    "dev_verify_declared_test_files_failed",
    "dev_verify_declared_test_files_structural_failures",
    "dev_verify_go_added_test_floor_unavailable",
    "dev_verify_go_added_test_floor_structural_failures",
    "dev_verify_go_test_deps_unavailable",
    "dev_verify_go_test_deps_incomplete",
    "dev_verify_build_settings_unavailable",
    "dev_verify_build_setting_runs_failed",
)
# Any other runner flag of a failed or unusable check (over-strict on purpose:
# a refusal here fails the gate as today).
_OTHER_CHECK_SUFFIXES = (
    "_unavailable",
    "_unusable",
    "_incomplete",
    "_refused",
    "_structural_failures",
    "_missing",
)


@dataclass(frozen=True)
class GatePlay:
    """One play of a gate on one captured candidate."""

    label: str
    candidate: tuple[bytes, tuple[str, ...], str]
    play_key: str | None
    outcome: BuildVerifyOutcome


@dataclass(frozen=True)
class EvidenceOrigin:
    """The first evidence play of one id on one clean base in this run."""

    play: int
    fingerprint: str
    output_sha256: str
    parser_kind: str
    tests_run: int
    wall_seconds: float
    runner_stdout_sha256: str
    runner_log_name: str | None
    process_settlement_digest: str | None
    gate: str
    tier_id: str


@dataclass
class FlakyEvidenceRecord:
    """Base evidence of one run, kept in memory only.

    Fed only by base evidence calls (``note_base_evidence``, the one writer);
    read only by ``plan_request`` and ``judge`` (through ``lookup`` and
    ``plays_used``).  No candidate play writes it; it is never persisted and
    starts empty in every process.
    """

    _plays_used: dict[str, int] = field(default_factory=dict)
    _identities: set[IdentityKey] = field(default_factory=set)
    _origins: dict[IdentityKey, dict[str, EvidenceOrigin]] = field(
        default_factory=dict,
    )

    def note_base_evidence(
        self,
        *,
        ids: tuple[str, ...],
        budgets: tuple[int, ...],
        runner_record: BaseEvidenceRecord | None,
        result: RunnerResult | None,
        gate: str,
        tier_id: str,
    ) -> None:
        """Book one base evidence call (also one that raised or was refused).

        Every requested id is charged the plays the call reports for it, or
        its full requested budget when the call has no record of its plays.
        An id's first evidence play on a clean base shown clean afterwards is
        kept as its original; it is never replaced.
        """

        entries = (
            {entry.id: entry for entry in runner_record.ids}
            if runner_record is not None and runner_record.status != "refused"
            else {}
        )
        matched = (
            tuple(entries) == tuple(ids)
            and tuple(entries[test_id].budget for test_id in ids)
            == tuple(budgets)
        )
        for test_id, budget in zip(ids, budgets, strict=True):
            charged = entries[test_id].plays if matched else budget
            self._plays_used[test_id] = (
                self._plays_used.get(test_id, 0) + charged
            )
        if (
            not matched
            or runner_record is None
            or runner_record.base_identity is None
        ):
            return
        key = base_identity_key(runner_record.base_identity)
        self._identities.add(key)
        if (
            runner_record.status not in {"complete", "time_exhausted"}
            or runner_record.clean_after is not True
            or result is None
        ):
            return
        origins = self._origins.setdefault(key, {})
        stdout_sha256 = hashlib.sha256(result.raw_output).hexdigest()
        for test_id in ids:
            entry = entries[test_id]
            if (
                entry.status != "found"
                or entry.evidence is None
                or test_id in origins
            ):
                continue
            origins[test_id] = EvidenceOrigin(
                play=entry.evidence.play,
                fingerprint=entry.evidence.fingerprint,
                output_sha256=entry.evidence.output_sha256,
                parser_kind=entry.evidence.parser_kind,
                tests_run=entry.evidence.tests_run,
                wall_seconds=entry.evidence.wall_seconds,
                runner_stdout_sha256=stdout_sha256,
                runner_log_name=result.log_name,
                process_settlement_digest=result.process_settlement_digest,
                gate=gate,
                tier_id=tier_id,
            )

    def plays_used(self, test_id: str) -> int:
        """Base evidence plays spent on ``test_id`` in this run, any base."""

        return self._plays_used.get(test_id, 0)

    def identities(self) -> frozenset[IdentityKey]:
        """The clean bases evidence calls of this run reported."""

        return frozenset(self._identities)

    def lookup(self, key: IdentityKey, test_id: str) -> EvidenceOrigin | None:
        """The original evidence play of ``test_id`` on base ``key``."""

        return self._origins.get(key, {}).get(test_id)


def play_key(
    spec,
    extra_parameters: dict | None,
    *,
    slice_id: str | None,
    slice_directive,
    gate: str,
) -> str | None:
    """Fingerprint of a gate's runner and merged parameter envelope."""

    try:
        runner = (spec.project_context.runners or {}).get("dev_verify")
        parameters = _build_verify.runner_parameters(
            spec,
            extra_parameters,
            languages=_build_verify._resolve_languages(spec, slice_directive),
            slice_id=slice_id,
        )
        return canonical_fingerprint({
            "gate": gate,
            "runner": runner,
            "parameters": parameters,
        })
    except Exception:  # noqa: BLE001 - an unknown envelope is ineligible
        return None


def _payload(result: RunnerResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    try:
        payload = json.loads(result.raw_output.decode("utf-8"))
    except (AttributeError, RecursionError, UnicodeDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _integral(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if float(value) != float(int(value)) or value < 0:
        return None
    return int(value)


def _red_play_reason(values: dict) -> str | None:
    for key, expected in _RED_PLAY_EXACT:
        if values.get(key) != expected:
            return "not_a_comparable_regression"
    if "dev_verify_build_setting_runs" in values:
        return "plan_build_settings"
    for key in _OTHER_CHECKS:
        if values.get(key, 0.0) != 0.0:
            return "other_check_failed"
    for key, value in values.items():
        if (
            isinstance(key, str)
            and key.startswith("dev_verify_")
            and key.endswith(_OTHER_CHECK_SUFFIXES)
            and value != 0.0
        ):
            return "other_check_failed"
    return None


def _counts_equal(left: dict, right: dict) -> bool:
    return all(
        left.get(key, 0.0) == right.get(key, 0.0) for key in _NEUTRAL_COUNTS
    )


def select_replay_ids(
    *,
    failing: BuildVerifyOutcome,
    earlier: GatePlay | None,
    current_key: str | None,
    runner: object,
    breach_paths_present: bool,
) -> tuple[tuple[str, ...], str]:
    """Return the eligible ids of a red play and ``"eligible"``, or why not."""

    try:
        return _select_replay_ids(
            failing=failing,
            earlier=earlier,
            current_key=current_key,
            runner=runner,
            breach_paths_present=breach_paths_present,
        )
    except Exception:  # noqa: BLE001 - anything unexpected is ineligible
        return (), "ids_incomplete"


def _select_replay_ids(
    *,
    failing: BuildVerifyOutcome,
    earlier: GatePlay | None,
    current_key: str | None,
    runner: object,
    breach_paths_present: bool,
) -> tuple[tuple[str, ...], str]:
    if not trusted_runner_has_capability(runner, FLAKY_BASE_EVIDENCE_V1):
        return (), "unsupported_runner"
    red = failing.dev_verify
    if (
        failing.classification != "dev_verify_failed"
        or red is None
        or red.returncode != 1
    ):
        return (), "not_a_comparable_regression"
    red_values = red.values
    reason = _red_play_reason(red_values)
    if reason is not None:
        return (), reason
    if (
        earlier is None
        or earlier.outcome.classification != "success"
        or earlier.outcome.dev_verify is None
        or earlier.outcome.dev_verify.returncode != 0
    ):
        return (), "no_earlier_pass"
    if current_key is None or current_key != earlier.play_key:
        return (), "command_differs"
    if red_values.get("dev_verify_worsened_failures", 0.0) != 0.0:
        return (), "worsened_failure"
    new = _integral(red_values.get("dev_verify_new_failures"))
    if new is None or new < 1:
        return (), "ids_incomplete"
    if new > FLAKY_REPLAY_CAP:
        return (), "over_cap"
    failed = _integral(red_values.get("tests_failed", 0.0))
    errored = _integral(red_values.get("tests_errored", 0.0))
    preexisting = _integral(
        red_values.get("dev_verify_preexisting_failures", 0.0)
    )
    if (
        failed is None
        or errored is None
        or preexisting is None
        or failed + errored != new + preexisting
    ):
        return (), "ids_incomplete"
    payload = _payload(red)
    if payload is None:
        return (), "ids_incomplete"
    raw_ids = payload.get(FAILING_TEST_IDS_OUTPUT_KEY)
    ids = bounded_failing_test_ids(raw_ids)
    if (
        not isinstance(raw_ids, list)
        or len(raw_ids) != new
        or len(ids) != new
        or len(set(ids)) != new
        or any(
            len(test_id) >= FLAKY_ID_MAX_CHARS and test_id.endswith("...")
            for test_id in ids
        )
    ):
        return (), "ids_incomplete"
    earlier_values = earlier.outcome.dev_verify.values
    tests_run = red_values.get("dev_verify_tests_run")
    if (
        _integral(tests_run) is None
        or tests_run <= 0
        or tests_run != earlier_values.get("dev_verify_tests_run")
        or not _counts_equal(red_values, earlier_values)
    ):
        return (), "test_set_differs"
    if (
        earlier_values.get("dev_verify_structurally_valid") != 1.0
        or earlier_values.get("dev_verify_new_failures", 0.0) != 0.0
        or earlier_values.get("dev_verify_worsened_failures", 0.0) != 0.0
    ):
        return (), "earlier_not_clean"
    if breach_paths_present:
        return (), "breach_restored_existing_file"
    return tuple(ids), "eligible"


_CARGO_HARNESS_RE = re.compile(r"(?P<kind>.+)@(?P<binary>[^@/\\]*)")
_CARGO_FALLBACK_HARNESS_RE = re.compile(r"harness\[\d+\]")
# Older Cargo prints "Running <artifact path>" with no source path: the
# parser keeps that path, "target/debug/deps/<crate or target>-<hash>".
_CARGO_LEGACY_HARNESS_RE = re.compile(
    r"(?:.*/)?deps/[^/@]+-[0-9a-fA-F]{8,}(?:\.exe)?"
)
# File extensions of test and source files the runner's parsers name.  A
# head before "::" whose last token has none of these names no file: a Go
# import path ("example.com/kv/v2"), a suite title ("Buffer.from",
# "lib/encoder").
_SOURCE_EXTENSIONS = frozenset({
    "c", "cc", "cjs", "cpp", "cs", "cts", "cxx", "go", "h", "hpp", "java",
    "js", "jsx", "kt", "mjs", "mts", "php", "py", "rb", "rs", "scala",
    "svelte", "swift", "ts", "tsx", "vue",
})
# One segment of a path the rule accepts as a path: plain characters only.
_PATH_SEGMENT_RE = re.compile(r"[A-Za-z0-9._@+~=,$\[\]-]+")

# The changed-path rule answers one question: can it be excluded that the
# run changed the file that holds the failing test?  It answers "excluded"
# only for an id whose shape it positively recognises, and only when no
# changed path could plausibly hold the test.  Any other id shape is
# "unrecognised" and is refused beside any changed path: refusing costs one
# replay (the gate fails as it does without the replay), passing wrongly
# would let a run's own breakage through.  The shapes it recognises, with
# the rules that refuse them (on top of the rules every id gets: a changed
# path equal to or a "/"-boundary suffix of the id's file part, or of the
# directory it names, and any changed "*_test.go"):
RECOGNISED_ID_SHAPES = {
    # pytest, Jest, node test, a pytest doctest: "<path>::<title>", the
    # path's last token ending in a source extension (a test tool may print
    # a project name before it).  When that file looks like a test file (a
    # segment containing "test" or "spec"), the id names it, and a changed
    # test-looking path whose file-name stem occurs in the id also refuses
    # it.  Otherwise the head may be free text (a Mocha, node test, AVA or
    # lib0 suite or module title that begins with a product file's name),
    # and the id gets the rules for ids that name no file.
    "file_title": "path with a source extension, '::', title",
    # Cargo integration target "<x>.rs@<binary>::<test>": also any changed
    # Rust file under the first directory of <x>.rs (its module files).
    "cargo_target": "Cargo '<x>.rs@<binary>::<test>'",
    # Cargo unit tests "unittests <x>.rs[@<binary>]::<test>": also any
    # changed Rust file under the first directory of <x>.rs.
    "cargo_unittests": "Cargo 'unittests <x>.rs[@<binary>]::<test>'",
    # Cargo doc-tests "doc-tests <crate>::<x>.rs - <item> (line N)": also any
    # changed Rust file under the first directory of <x>.rs, and any changed
    # path without a source extension (a doc-test may be included from a
    # text document, which then holds it).
    "cargo_doctest": "Cargo 'doc-tests <crate>::<x>.rs - <item>'",
    # Cargo without a source path ("harness[N]", an older Cargo's
    # "deps/<name>-<hash>", a doc-test without a path): any changed Rust
    # file, and the rules for ids that name no file; from the doc-test
    # harness, also any changed path without a source extension.
    "cargo_any": "Cargo id that names no source path",
    # "<head>::<rest>" whose head's last token has no source extension (a
    # Go import path, a suite title holding "::"), and an id without "::"
    # (a suite or module title, a bare title, a path printed alone): names
    # no file.  Refused when any changed path has a segment containing
    # "test" or "spec", or a changed path's file-name stem occurs in the id,
    # both ignoring case.
    "package_or_suite": "head without a source extension, '::', rest",
    "title": "id without '::'",
}
# Named limits of the rule (not handled; the switch-on checks and the gap
# list carry them):
# - a title that itself names another test-looking path
#   ("test/config.test.js::load > works" as a suite title) is read as naming
#   that file, so a changed test file elsewhere whose stem is not in the id
#   does not refuse it;
# - a test whose body is inherited from a changed base module, test
#   generators (a build script, a fixture file that generates cases) and a
#   suite's shared fixtures and helpers are not seen as holding the test;
# - a Rust module loaded through a path attribute from outside the
#   harness's tree is not seen as holding the test;
# - the stem rule matches substrings ("render" in "renders"; a one-letter
#   stem in almost any id): it can refuse more than needed, over-strict but
#   not unsafe.


@dataclass(frozen=True)
class _IdScope:
    """What an id says about the file its test lives in.

    ``shape`` is a key of ``RECOGNISED_ID_SHAPES`` or ``"unrecognised"``;
    ``file_part`` is the path the id names (or its text when it names
    none); ``names_file`` is false when the id names no file (a bare
    title, a suite or module name); ``rust_tree`` is set for a Cargo
    harness whose tests may live in other source files than the one it
    names (a crate's unit tests, its doc-tests, an integration target's
    modules): the first directory of the harness's source path ("" for any
    Rust file); ``doc_tests`` is set for an id of Cargo's doc-test harness,
    whose test may be included from any text document.
    """

    shape: str
    file_part: str
    names_file: bool
    rust_tree: str | None = None
    doc_tests: bool = False


_UNRECOGNISED = _IdScope("unrecognised", "", names_file=False)


def _first_directory(path: str) -> str:
    return path.split("/", 1)[0] if "/" in path else ""


def _has_source_extension(path: str) -> bool:
    name = posixpath.basename(path)
    _stem, dot, extension = name.rpartition(".")
    return bool(dot) and extension.lower() in _SOURCE_EXTENSIONS


def _is_plain_path(path: str) -> bool:
    """A relative or absolute path of plain, non-empty segments."""

    segments = path.removeprefix("/").split("/")
    return all(
        _PATH_SEGMENT_RE.fullmatch(segment) is not None
        and segment not in {".", ".."}
        for segment in segments
    )


def _has_word(text: str) -> bool:
    return any(character.isalnum() for character in text)


def _id_scope(test_id: str) -> _IdScope:
    text = test_id.strip()
    if not text or not text.isprintable() or not _has_word(text):
        return _UNRECOGNISED
    if "::" not in text:
        return _IdScope("title", text, names_file=False)
    parts = text.split("::")
    if ":::" in text or any(not part.strip() for part in parts):
        return _UNRECOGNISED
    head = parts[0].strip()
    rest = text.partition("::")[2]
    if "\\" in head or not _has_word(head):
        return _UNRECOGNISED
    if head.startswith("doc-tests "):
        # Cargo's doc-test harness names the crate; the test's own id begins
        # with the source file that holds it ("src/x.rs - item (line N)").
        path = rest.split(" - ", 1)[0].strip()
        if path.endswith(".rs") and _is_plain_path(path):
            return _IdScope(
                "cargo_doctest", path, names_file=True,
                rust_tree=_first_directory(path), doc_tests=True,
            )
        return _IdScope(
            "cargo_any", head, names_file=False, rust_tree="", doc_tests=True,
        )
    if _CARGO_FALLBACK_HARNESS_RE.fullmatch(head) or (
        _CARGO_LEGACY_HARNESS_RE.fullmatch(head)
    ):
        return _IdScope("cargo_any", head, names_file=False, rust_tree="")
    kind = head
    if (match := _CARGO_HARNESS_RE.fullmatch(head)) is not None and (
        match.group("kind").endswith(".rs")
    ):
        # Cargo's harness label "<kind>@<binary>": the kind is the target's
        # source path, with "unittests " in front for a crate's unit tests.
        # An integration target's tests may live in its module files
        # ("tests/<target>/*.rs"): every Rust file under the kind's first
        # directory counts (over-strict).
        kind = match.group("kind").strip()
        if not kind.startswith("unittests "):
            if not _is_plain_path(kind):
                return _UNRECOGNISED
            return _IdScope(
                "cargo_target", kind, names_file=True,
                rust_tree=_first_directory(kind),
            )
    if kind.startswith("unittests "):
        path = kind.removeprefix("unittests ").strip()
        if not (path.endswith(".rs") and _is_plain_path(path)):
            return _UNRECOGNISED
        return _IdScope(
            "cargo_unittests", path, names_file=True,
            rust_tree=_first_directory(path),
        )
    last_token = head.split()[-1]
    if not _has_source_extension(last_token):
        # A Go import path (even "example.com/redis.go" is caught by the
        # "*_test.go" rule every id gets) or a suite title holding "::".
        return _IdScope("package_or_suite", head, names_file=False)
    if not _is_plain_path(last_token):
        return _UNRECOGNISED
    # The same string shape is a test file with its location
    # ("test/widget.test.js::Widget > renders") and a free-text title that
    # begins with a product file's name ("lib/config.js::load > works", a
    # suite or module key).  Only a test-looking file is taken as naming
    # the file that holds the test; any other gets the rules for ids that
    # name no file.
    return _IdScope(
        "file_title", head, names_file=_looks_like_test_file(last_token),
    )


def _looks_like_test_file(path: str) -> bool:
    return any(
        "test" in segment or "spec" in segment
        for segment in path.lower().split("/")
    )


def _suffix_match(left: str, right: str) -> bool:
    """Equal, or one is a ``/``-boundary suffix of the other."""

    if not left or not right:
        return False
    return (
        left == right
        or left.endswith("/" + right)
        or right.endswith("/" + left)
    )


def _stems(path: str) -> tuple[str, ...]:
    name = posixpath.basename(path)
    stems = {name.split(".", 1)[0], name.rsplit(".", 1)[0]}
    return tuple(stem for stem in stems if stem)


# Positive verification from content.  A runner can name a file that does
# not hold the test: Jest names the entry file it ran while the test is
# declared in a module that file loads, node test reports a location in a
# built bundle while the test's source is another file, pytest names the
# module that collected a test defined in another one, and a Cargo harness
# names the crate root or target file whose modules hold the tests.  No rule
# on paths alone tells these apart from the real shape, so every id that the
# path rules let through and that names a file (``names_file``: the
# ``file_title`` row with a test-looking file, and the ``cargo_target``,
# ``cargo_unittests`` and ``cargo_doctest`` rows) stays eligible only when,
# read through the reader the tier hands in:
# (1) the named file is a regular file inside the checkout (no link on the
#     way, no path outside), not among the changed paths, at most
#     CONTENT_FILE_MAX_BYTES, and UTF-8 text;
# (2) the id's leaf title, at least CONTENT_TITLE_MIN_CHARS characters, occurs
#     literally in it;
# (3) the leaf title occurs literally in no changed or added file (each read
#     the same way; one that cannot be read refuses, a deleted path holds
#     nothing);
# (4) at most CONTENT_READ_MAX_FILES reads and CONTENT_READ_MAX_BYTES bytes in
#     one decision.
# The leaf title, per row of RECOGNISED_ID_SHAPES, from the outcome parser's
# own id construction (the title path is the text after the id's first
# "::"):
# - file_title naming a JavaScript or TypeScript file
#   (CONTENT_VERIFIED_EXTENSIONS: Jest, node test and AVA with a location, a
#   Mocha or lib0 head that is a test-looking file): Jest joins its describe
#   blocks and the test title with " › " (the "●" header), node test and AVA
#   (TAP subtests) and Mocha join them with " > ".  A title path holding
#   " › " is split there, any other at " > "; the last part is the leaf.
# - file_title naming a Python file (pytest, "<file>::[<Class>::]<function>"
#   with an optional "[<parameters>]"): the function's name without its
#   parameter brackets; every "::" part before the brackets must be a Python
#   identifier.  A pytest doctest ("<file>::<module>.<name>") yields the last
#   element of its dotted name.
# - file_title naming a Rust file (a Cargo harness printed without its
#   artifact), cargo_target and cargo_unittests ("<harness>::<path>::<test>",
#   libtest's test path): the last "::" segment, which must be a Rust
#   identifier (libtest's " - should panic" or any other suffix yields none).
# - cargo_doctest ("doc-tests <crate>::<file> - <item path> (line N)"): the
#   last "::" segment of the item path, a Rust identifier; a doc-test without
#   an item (a crate's or an included document's) yields none.
# - file_title naming a file of any other extension: no parser of the
#   runner builds such an id with a known title path, so it yields none.
# - cargo_any, package_or_suite and title name no file and are not read.
# An id whose leaf is not defined is refused (``test_title_undefined``),
# never guessed.
# Named limits (not unsafe; the replay's other conditions carry them): a test
# whose title is in the unchanged named file while its behaviour depends on a
# changed helper or changed product code; a title that occurs as text in an
# unrelated changed file refuses (over-strict); a title written in the source
# with escapes, concatenation or a template, a macro-generated or inherited
# test, and a test declared in another module of a Cargo crate or target are
# not found in the named file, so the id is refused (over-strict).
CONTENT_VERIFIED_EXTENSIONS = frozenset({
    "cjs", "cts", "js", "jsx", "mjs", "mts", "ts", "tsx",
})
_PYTHON_EXTENSIONS = frozenset({"py"})
_RUST_EXTENSIONS = frozenset({"rs"})
_RUST_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# rustdoc's name of a doc-test: "<file> - <item path> (line N)", optionally
# followed by " - <attribute>" ("compile fail").
_DOCTEST_NAME_RE = re.compile(
    r"(?P<file>\S+) - (?P<item>\S.*?) \(line \d+\)(?: - .+)?"
)
CONTENT_FILE_MAX_BYTES = 4 * 1024 * 1024
CONTENT_READ_MAX_FILES = 512
CONTENT_READ_MAX_BYTES = 32 * 1024 * 1024
CONTENT_TITLE_MIN_CHARS = 4
# Why a replay was refused by the content verification.
CONTENT_REFUSAL_REASONS = frozenset({
    "content_reader_missing",
    "content_check_failed",
    "content_read_budget_exceeded",
    "test_title_undefined",
    "test_title_too_short",
    "named_test_file_changed",
    "named_test_file_missing",
    "named_test_file_link",
    "named_test_file_outside_checkout",
    "named_test_file_not_regular",
    "named_test_file_too_large",
    "named_test_file_not_text",
    "named_test_file_not_checkout_root",
    "test_title_not_in_named_file",
    "changed_file_not_checkout_root",
    "changed_file_link",
    "changed_file_outside_checkout",
    "changed_file_not_regular",
    "changed_file_too_large",
    "changed_file_not_text",
    "test_title_in_changed_file",
})
# Why the reader could not give a file's bytes.
READ_FAILURES = frozenset({
    "missing", "link", "outside_checkout", "not_regular", "too_large",
    "not_checkout_root",
})

CheckoutRead = Callable[[str, int], bytes]


class CheckoutReadError(Exception):
    """A checkout file the reader will not give; ``kind`` says why."""

    def __init__(self, kind: str) -> None:
        if kind not in READ_FAILURES:
            raise ValueError(f"unknown read failure {kind!r}")
        super().__init__(kind)
        self.kind = kind


def _python_leaf(title_path: str) -> str | None:
    """pytest: the function's name without its parameter brackets."""

    path = title_path.strip()
    bracket = path.find("[")
    if bracket >= 0:
        if not path.endswith("]"):
            return None
        path = path[:bracket]
    parts = path.split("::")
    if all(part.isidentifier() for part in parts):
        return parts[-1]
    if len(parts) == 1 and bracket < 0:
        # A doctest: "<module>.<name>".
        elements = path.split(".")
        if len(elements) > 1 and all(
            element.isidentifier() for element in elements
        ):
            return elements[-1]
    return None


def _rust_leaf(test_path: str) -> str | None:
    """libtest: the last ``::`` segment of a test path, a Rust identifier."""

    leaf = test_path.strip().rpartition("::")[2]
    if _RUST_IDENTIFIER_RE.fullmatch(leaf) is None or leaf == "_":
        return None
    return leaf


def _content_target(
    scope: _IdScope, test_id: str,
) -> tuple[str, str | None] | None:
    """The named file and leaf title of an id the content rule verifies.

    None for an id that names no file (it is not read); a leaf of None
    when the id names a file but its row yields no leaf (refused).
    """

    if not scope.names_file:
        return None
    rest = test_id.strip().partition("::")[2]
    if scope.shape == "file_title":
        named = scope.file_part.split()[-1]
        _stem, dot, extension = posixpath.basename(named).rpartition(".")
        extension = extension.lower() if dot else ""
        if extension in CONTENT_VERIFIED_EXTENSIONS:
            separator = " › " if " › " in rest else " > "
            return named, rest.rpartition(separator)[2].strip()
        if extension in _PYTHON_EXTENSIONS:
            return named, _python_leaf(rest)
        if extension in _RUST_EXTENSIONS:
            return named, _rust_leaf(rest)
        return named, None
    if scope.shape in {"cargo_target", "cargo_unittests"}:
        return scope.file_part, _rust_leaf(rest)
    if scope.shape == "cargo_doctest":
        match = _DOCTEST_NAME_RE.fullmatch(rest.strip())
        if match is None or match.group("file") != scope.file_part:
            return scope.file_part, None
        return scope.file_part, _rust_leaf(match.group("item"))
    # No other row names a file; should one ever, it is refused.
    return scope.file_part, None


class _ContentRefusal(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _content_reason(
    targets: list[tuple[str, str | None]],
    changed_paths: tuple[str, ...],
    reader: CheckoutRead | None,
) -> str | None:
    if not targets:
        return None
    if reader is None:
        return "content_reader_missing"
    spent = {"files": 0, "bytes": 0}
    texts: dict[str, tuple[str, str]] = {}

    def text_of(path: str) -> tuple[str, str]:
        """("text", the text) or ("failure", a read failure or not_text)."""

        if path in texts:
            return texts[path]
        if spent["files"] >= CONTENT_READ_MAX_FILES:
            raise _ContentRefusal("content_read_budget_exceeded")
        spent["files"] += 1
        try:
            data = reader(path, CONTENT_FILE_MAX_BYTES)
        except CheckoutReadError as exc:
            texts[path] = ("failure", exc.kind)
            return texts[path]
        if not isinstance(data, bytes):
            raise _ContentRefusal("content_check_failed")
        if len(data) > CONTENT_FILE_MAX_BYTES:
            texts[path] = ("failure", "too_large")
            return texts[path]
        spent["bytes"] += len(data)
        if spent["bytes"] > CONTENT_READ_MAX_BYTES:
            raise _ContentRefusal("content_read_budget_exceeded")
        try:
            texts[path] = ("text", data.decode("utf-8"))
        except UnicodeDecodeError:
            texts[path] = ("failure", "not_text")
        return texts[path]

    changed = tuple(dict.fromkeys(
        path for path in changed_paths if path
    ))
    changed_names = set(changed) | {
        path.strip().strip("/") for path in changed
    }
    try:
        for named, leaf in targets:
            if leaf is None:
                return "test_title_undefined"
            if len(leaf) < CONTENT_TITLE_MIN_CHARS:
                return "test_title_too_short"
            if named in changed_names:
                return "named_test_file_changed"
            kind, value = text_of(named)
            if kind != "text":
                return (
                    "named_test_file_outside_checkout"
                    if value == "outside_checkout"
                    else f"named_test_file_{value}"
                )
            if leaf not in value:
                return "test_title_not_in_named_file"
            for path in changed:
                kind, value = text_of(path)
                if kind != "text":
                    if value == "missing":
                        continue  # deleted: holds nothing
                    return (
                        "changed_file_outside_checkout"
                        if value == "outside_checkout"
                        else f"changed_file_{value}"
                    )
                if leaf in value:
                    return "test_title_in_changed_file"
    except _ContentRefusal as refusal:
        return refusal.reason
    except Exception:  # noqa: BLE001 - anything unexpected refuses
        return "content_check_failed"
    return None


def changed_path_reason(
    ids: tuple[str, ...],
    changed_paths: tuple[str, ...],
    *,
    reader: CheckoutRead | None = None,
) -> str | None:
    """``"test_file_in_run_changes"`` unless it can be excluded that the run
    changed the file that holds a failing id's test.

    ``changed_paths`` are the paths the run changed from the project base
    (tracked and untracked).  Each id is read by ``_id_scope`` into one of
    ``RECOGNISED_ID_SHAPES`` (the rules of each are written there); an id of
    any other shape is refused beside any changed path.  Every id is refused
    when its file part (or the file part's last whitespace-separated token:
    a test tool may print a project name before the path) and a changed
    path are equal or one is a ``/``-boundary suffix of the other, when it
    names a changed path's directory, or when any ``*_test.go`` changed (a
    Go id names an import path, which need not match a directory of the
    repository and may itself end in ``.go``).  An id names a file only when
    that file looks like a test file (a segment containing ``test`` or
    ``spec``); it is then also refused when a changed test-looking path has
    a file-name stem occurring in the id, ignoring case.  A Cargo
    unit-test, doc-test or integration-target id is also refused when a
    changed ``.rs`` path lies under the first directory of the harness's
    source path (anywhere, when the id names no source path); an id of the
    doc-test harness also beside any changed path without a source
    extension.  An id that names no file is also refused when a changed
    path looks like a test file, or when a changed path's file-name stem
    occurs in the id, both ignoring case.  Over-strict on purpose; the
    named limits are listed under ``RECOGNISED_ID_SHAPES``.

    Every id these rules let through that names a file (whatever its
    extension or row) is then verified from content through ``reader``, the
    one bounded reader of the candidate checkout the tier hands in
    (``read(path, limit) -> bytes``, raising ``CheckoutReadError``; the
    conditions and the leaf title of each row are in the comment above
    ``CONTENT_VERIFIED_EXTENSIONS``); any condition that cannot be
    established, a leaf the row does not define included, refuses it with
    one of ``CONTENT_REFUSAL_REASONS``.  Without a reader such an id is
    refused (``content_reader_missing``).
    """

    targets: list[tuple[str, str]] = []
    for test_id in ids:
        scope = _id_scope(test_id)
        file_part = scope.file_part
        file_parts = {file_part}
        if scope.names_file and file_part.split():
            file_parts.add(file_part.split()[-1])
        for changed in changed_paths:
            changed = changed.strip().strip("/")
            if not changed:
                continue
            if scope.shape not in RECOGNISED_ID_SHAPES:
                return "test_file_in_run_changes"
            directory = posixpath.dirname(changed)
            for part in file_parts:
                if _suffix_match(part, changed) or (
                    directory and _suffix_match(part, directory)
                ):
                    return "test_file_in_run_changes"
            if changed.endswith("_test.go"):
                return "test_file_in_run_changes"
            if (
                scope.names_file
                and _looks_like_test_file(changed)
                and any(
                    stem.lower() in test_id.lower()
                    for stem in _stems(changed)
                )
            ):
                return "test_file_in_run_changes"
            if (
                scope.rust_tree is not None
                and changed.endswith(".rs")
                and (
                    not scope.rust_tree
                    or scope.rust_tree in directory.split("/")
                )
            ):
                return "test_file_in_run_changes"
            if scope.doc_tests and not _has_source_extension(changed):
                return "test_file_in_run_changes"
            if not scope.names_file and (
                _looks_like_test_file(changed)
                or any(
                    stem.lower() in test_id.lower()
                    for stem in _stems(changed)
                )
            ):
                return "test_file_in_run_changes"
        if (target := _content_target(scope, test_id)) is not None:
            targets.append(target)
    return _content_reason(targets, changed_paths, reader)


def plan_request(
    evidence: FlakyEvidenceRecord,
    ids: tuple[str, ...],
) -> tuple[tuple[int, ...], IdentityKey | None, str]:
    """Per-id play budgets of one evidence call, the assumed base, and why.

    With exactly one clean base known in the run, an id already found on it
    gets budget 0 (the runner then reports the base afresh and the judge
    accepts the kept original only under that same base).  Every other id
    gets the plays the run has left for it, counted over every base; an id
    with none left ends the decision (``evidence_budget_used``).
    """

    identities = evidence.identities()
    assumed = next(iter(identities)) if len(identities) == 1 else None
    budgets: list[int] = []
    for test_id in ids:
        if assumed is not None and evidence.lookup(assumed, test_id) is not None:
            budgets.append(0)
            continue
        left = FLAKY_BASE_PLAYS_PER_ID - evidence.plays_used(test_id)
        if left <= 0:
            return (), None, "evidence_budget_used"
        budgets.append(left)
    return tuple(budgets), assumed, "planned"


def parse_evidence_result(result: RunnerResult) -> BaseEvidenceRecord:
    """The record of one base evidence call; ``ValueError`` on any deviation."""

    if not isinstance(result, RunnerResult) or result.returncode not in {0, 1}:
        raise ValueError("base evidence call did not complete")
    if result.values.get(FLAKY_BASE_EVIDENCE_VALUE) != 1.0:
        raise ValueError("base evidence call is not of the evidence mode")
    payload = _payload(result)
    if payload is None:
        raise ValueError("base evidence call emitted no JSON record")
    return parse_record(payload.get(FLAKY_BASE_EVIDENCE_OUTPUT_KEY))


def judge(
    *,
    ids: tuple[str, ...],
    budgets: tuple[int, ...],
    assumed_key: IdentityKey | None,
    evidence_result: RunnerResult | None,
    evidence: FlakyEvidenceRecord,
    replay: BuildVerifyOutcome | None,
    failing: BuildVerifyOutcome,
    earlier: GatePlay,
) -> tuple[bool, list[dict[str, Any]], str]:
    """Whether the red play is tolerated, the per-id evidence, and why.

    Tolerated only when the evidence call is a valid, complete record of the
    requested ids and budgets on a base shown clean afterwards; every id has
    exactly one of two sources of base-side evidence (a fresh evidence play
    of this call, or the run's kept original under the same base the call
    reports); and the second play of the whole gate is green with the same
    test counts as the red play and the earlier green play.
    """

    entries: list[dict[str, Any]] = [
        {
            "id": test_id,
            "source": None,
            "plays_used_in_run": evidence.plays_used(test_id),
            "original": None,
        }
        for test_id in ids
    ]
    if evidence_result is None:
        return False, entries, "record_invalid"
    try:
        runner_record = parse_evidence_result(evidence_result)
    except (TypeError, ValueError):
        return False, entries, "record_invalid"
    if runner_record.status == "refused" or (
        tuple(entry.id for entry in runner_record.ids) != tuple(ids)
        or tuple(entry.budget for entry in runner_record.ids) != tuple(budgets)
    ):
        return False, entries, "record_invalid"
    if runner_record.clean_after is not True:
        return False, entries, "base_unavailable"
    if runner_record.status != "complete":
        return False, entries, (
            "replay_timeout"
            if runner_record.status in {"deadline", "time_exhausted"}
            else "base_unavailable"
        )
    reported_key = (
        base_identity_key(runner_record.base_identity)
        if runner_record.base_identity is not None
        else None
    )
    for slot, entry in zip(entries, runner_record.ids, strict=True):
        if entry.status == "found" and entry.evidence is not None:
            slot["source"] = "fresh_base_plays"
            slot["original"] = {
                "play": entry.evidence.play,
                "fingerprint": entry.evidence.fingerprint,
                "output_sha256": entry.evidence.output_sha256,
            }
            continue
        if (
            entry.status == "not_requested"
            and entry.budget == 0
            and assumed_key is not None
            and reported_key == assumed_key
        ):
            origin = evidence.lookup(assumed_key, entry.id)
            if origin is not None:
                slot["source"] = "run_record"
                slot["original"] = {
                    "play": origin.play,
                    "fingerprint": origin.fingerprint,
                    "output_sha256": origin.output_sha256,
                    "runner_stdout_sha256": origin.runner_stdout_sha256,
                    "runner_log_name": origin.runner_log_name,
                    "process_settlement_digest": (
                        origin.process_settlement_digest
                    ),
                    "gate": origin.gate,
                    "tier_id": origin.tier_id,
                }
                continue
        return False, entries, "no_base_evidence"
    if (
        replay is None
        or replay.classification != "success"
        or replay.dev_verify is None
        or replay.dev_verify.returncode != 0
    ):
        return False, entries, "replay_red"
    replay_values = replay.dev_verify.values
    if (
        FLAKY_BASE_EVIDENCE_VALUE in replay_values
        or replay_values.get("dev_verify_baseline_attempted") != 1.0
        or replay_values.get("dev_verify_baseline_passed") != 1.0
        or replay_values.get("dev_verify_new_failures", 0.0) != 0.0
        or replay_values.get("dev_verify_worsened_failures", 0.0) != 0.0
    ):
        return False, entries, "replay_red"
    red_values = failing.dev_verify.values if failing.dev_verify else {}
    earlier_values = (
        earlier.outcome.dev_verify.values if earlier.outcome.dev_verify else {}
    )
    tests_run = replay_values.get("dev_verify_tests_run")
    if (
        tests_run is None
        or tests_run != red_values.get("dev_verify_tests_run")
        or tests_run != earlier_values.get("dev_verify_tests_run")
        or not _counts_equal(replay_values, red_values)
        or not _counts_equal(replay_values, earlier_values)
    ):
        return False, entries, "replay_test_set_differs"
    return True, entries, "tolerated"


def _sha256(data: bytes | None) -> str | None:
    return None if data is None else hashlib.sha256(data).hexdigest()


def _float_or_none(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int_or_none(value: object) -> int | None:
    number = _integral(value)
    return number


def _play_summary(outcome: BuildVerifyOutcome | None) -> dict[str, Any]:
    result = outcome.dev_verify if outcome is not None else None
    values = result.values if result is not None else {}
    return {
        "classification": (
            outcome.classification if outcome is not None else None
        ),
        "returncode": result.returncode if result is not None else None,
        "tests_run": _int_or_none(values.get("dev_verify_tests_run")),
        "log_name": result.log_name if result is not None else None,
        "stdout_sha256": (
            _sha256(result.raw_output) if result is not None else None
        ),
        "process_settlement_digest": (
            result.process_settlement_digest if result is not None else None
        ),
    }


def replay_record(
    *,
    gate: str,
    status: str,
    reason: str,
    ids: tuple[str, ...],
    earlier: GatePlay,
    failing: BuildVerifyOutcome,
    budgets: tuple[int, ...] | None,
    evidence_result: RunnerResult | None,
    evidence_entries: list[dict[str, Any]],
    replay: BuildVerifyOutcome | None,
    workspace: dict[str, Any] | None,
) -> dict[str, Any]:
    """The tier's gate record of one taken replay decision."""

    if status not in GATE_RECORD_STATUSES:
        raise ValueError(f"unknown flaky gate replay status {status!r}")
    red = failing.dev_verify
    red_values = red.values if red is not None else {}
    red_payload = _payload(red) or {}
    runner_record: dict[str, Any] | None = None
    if evidence_result is not None:
        try:
            runner_record = record_payload(
                parse_evidence_result(evidence_result)
            )
        except (TypeError, ValueError):
            runner_record = None
    replay_result = replay.dev_verify if replay is not None else None
    replay_values = replay_result.values if replay_result is not None else {}
    candidate_diff, candidate_paths, base_treeish = earlier.candidate
    earlier_summary = _play_summary(earlier.outcome)
    failing_summary = _play_summary(failing)
    replay_summary = _play_summary(replay)
    return {
        "schema_version": GATE_RECORD_SCHEMA,
        "gate": gate,
        "status": status,
        "reason": reason,
        "cap": FLAKY_REPLAY_CAP,
        "max_base_plays_per_id": FLAKY_BASE_PLAYS_PER_ID,
        "ids": list(ids),
        "earlier_pass": "derived_from_counts",
        "identity": {
            "candidate_diff_sha256": hashlib.sha256(candidate_diff).hexdigest(),
            "candidate_paths": list(candidate_paths),
            "base_treeish": base_treeish,
            "play_key": earlier.play_key,
            "tests_run": failing_summary["tests_run"],
        },
        "earlier_play": {"gate": earlier.label, **earlier_summary},
        "failing_play": {
            **failing_summary,
            "new_failures": _int_or_none(
                red_values.get("dev_verify_new_failures")
            ),
            "preexisting_failures": _int_or_none(
                red_values.get("dev_verify_preexisting_failures", 0.0)
            ),
            "failing_test_ids": bounded_failing_test_ids(
                red_payload.get(FAILING_TEST_IDS_OUTPUT_KEY)
            ),
        },
        "evidence_call": {
            "budgets": list(budgets) if budgets is not None else [],
            "returncode": (
                evidence_result.returncode
                if evidence_result is not None else None
            ),
            "duration_s": (
                _float_or_none(evidence_result.duration_s)
                if evidence_result is not None else None
            ),
            "log_name": (
                evidence_result.log_name
                if evidence_result is not None else None
            ),
            "stdout_sha256": (
                _sha256(evidence_result.raw_output)
                if evidence_result is not None else None
            ),
            "process_settlement_digest": (
                evidence_result.process_settlement_digest
                if evidence_result is not None else None
            ),
            "record": runner_record,
        },
        "baseline_clean_after": (
            runner_record.get("clean_after")
            if runner_record is not None else None
        ),
        "evidence": [dict(entry) for entry in evidence_entries],
        "replay_play": {
            **replay_summary,
            "new_failures": _int_or_none(
                replay_values.get("dev_verify_new_failures")
            ),
            "worsened_failures": _int_or_none(
                replay_values.get("dev_verify_worsened_failures")
            ),
            "duration_s": (
                _float_or_none(replay_result.duration_s)
                if replay_result is not None else None
            ),
        },
        "workspace_after_replay": (
            dict(workspace) if workspace is not None else None
        ),
    }


__all__ = [
    "CONTENT_REFUSAL_REASONS",
    "CheckoutReadError",
    "EvidenceOrigin",
    "FLAKY_GATE_REPLAY_ENABLED",
    "FlakyEvidenceRecord",
    "GATE_RECORD_SCHEMA",
    "GATE_RECORD_STATUSES",
    "GATE_RECORD_SUMMARY_KEY",
    "GatePlay",
    "changed_path_reason",
    "judge",
    "parse_evidence_result",
    "plan_request",
    "play_key",
    "replay_record",
    "select_replay_ids",
]
