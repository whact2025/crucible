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
* The replay is a series of pairs.  A pair is one base evidence call (exactly
  one play of the gate's suite on the unchanged code, serving every replayed
  id) followed by one whole-gate play on the candidate.  ``plan_pair`` gives
  each pair's request (a budget of one play per id), ``series_should_continue``
  is the stopping rule (at least ``FLAKY_REPLAY_MIN_PAIRS`` pairs, at most
  ``FLAKY_REPLAY_MAX_PAIRS``, stopping at the first pair from the minimum on
  in which every replayed id has failed on a base play of its own), and
  ``pair_may_start`` and ``call_window_s`` bound the series in time.
* ``base_call_check`` reads one evidence call; ``candidate_play_check`` is the
  exact validity test of a candidate play before the last, whose untruncated
  new-failure id list is the only source of an id's candidate failures.
* ``judge_series`` tolerates the red play only on base-side evidence about
  each id from the series' own pairs, equal numbers of base calls and
  candidate plays (at least the minimum), no candidate excess
  (``excess_flags``), every earlier candidate play valid, and a fully green
  last candidate play compared with the cached clean-base outcome.

Everything else fails as the gate fails today.  The tier owns the runner calls,
the workspace re-proof, the progress record (``progress_line``), the gate
record (``replay_record``) and the stop note (``shipping_stop_note``).  The
switch ``FLAKY_GATE_REPLAY_ENABLED`` ships on.  The post-attack final gate's
own switch ``FLAKY_FINAL_GATE_REPLAY_ENABLED`` ships off and acts only with
the first one on; there the earlier green play is the attack phase's
settlement play, admitted only by ``final_gate_admission``.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    FLAKY_BASE_PLAYS_PER_CALL,
    FLAKY_BASE_PLAYS_PER_ID,
    FLAKY_ID_MAX_CHARS,
    FLAKY_REPLAY_CAP,
    RECORD_STATUSES,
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
# The final gate's switch, off: the post-attack final gate behaves exactly as
# before (no capture, key, record or runner call of this step).  On, it may
# replay an eligible red play, and only while the switch above is on too.
FLAKY_FINAL_GATE_REPLAY_ENABLED = False

# The final gate's records, written only with both switches on.
CALL_ORIGIN_SCHEMA = "crucible.tier.call-origin.v1"
CALL_ORIGIN_SUMMARY_KEY = "phase_1_call_origin"
SETTLEMENT_PLAY_SCHEMA = "crucible.tier.settlement-play.v1"
SETTLEMENT_PLAY_SUMMARY_KEY = "phase_3_settlement_play"
SETTLEMENT_NOTE_SUMMARY_KEY = "settlement_play_note"
FINAL_GATE_CANDIDATE_SCHEMA = "crucible.tier.final-gate-candidate.v1"
FINAL_GATE_CANDIDATE_SUMMARY_KEY = "phase_5_final_gate_candidate"
FINAL_GATE_STOP_NOTE_SCHEMA = "crucible.tier.final-gate-stop-note.v1"
FINAL_GATE_STOP_NOTE_SUMMARY_KEY = "phase_5_final_gate_stop_note"


def final_gate_replay_on() -> bool:
    """Both switches: the landed one stops every replay, at either gate."""

    return bool(FLAKY_FINAL_GATE_REPLAY_ENABLED and FLAKY_GATE_REPLAY_ENABLED)


GATE_RECORD_SCHEMA = "crucible.tier.flaky-gate-replay.v3"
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

# The series: a pair is one base evidence call and the candidate play after
# it.  At least the minimum and at most the maximum of pairs per replayed id
# and evidence record (one tier call).
FLAKY_REPLAY_MIN_PAIRS = 15
FLAKY_REPLAY_MAX_PAIRS = FLAKY_BASE_PLAYS_PER_ID
# The no-excess rule, evaluated once at the end of a series: an id whose
# candidate failures are at least the minimum and at least its base failures
# plus the margin fails the decision closed.
FLAKY_EXCESS_MIN_CANDIDATE = 3
FLAKY_EXCESS_MARGIN = 3
# The whole series runs inside this many verify windows; an unbounded verify
# window counts as the fallback.  A pair after the first starts only while
# twice the longest pair so far plus the margin remain.
FLAKY_SERIES_WINDOW_FACTOR = 2
FLAKY_SERIES_FALLBACK_VERIFY_S = _build_verify.DEFAULT_VERIFY_TIMEOUT_S
FLAKY_PAIR_MARGIN_S = 30.0

# Why the judge of a series decided as it did (the gate record's ``reason``).
SERIES_REASONS = frozenset({
    "tolerated",
    "record_invalid",
    "base_unavailable",
    "no_base_evidence",
    "evidence_budget_used",
    "evidence_call_raised",
    "replay_raised",
    "replay_red",
    "replay_test_set_differs",
    "workspace_changed",
    "window_exhausted",
    "pairs_unequal",
    "candidate_play_invalid",
    "candidate_excess",
})
# The validity test's closed words for a candidate play before the last.
CANDIDATE_PLAY_WORDS = frozenset({
    "evidence_value",
    "class_other",
    "invalid_parse",
    "baseline_differs",
    "plan_build_settings",
    "other_check_failed",
    "worsened",
    "counts_differ",
    "preexisting_differs",
    "parser_differs",
    "ids_truncated",
    "ids_invalid",
    "id_shortened",
})
# The two words of a valid candidate play (its form).
CANDIDATE_PLAY_FORMS = frozenset({"green", "red_valid"})

# The progress record: one JSON line per finished pair, in the tier's run
# directory.  A record only: no product code reads it.
PROGRESS_SCHEMA = "crucible.tier.flaky-gate-replay-progress.v1"
PROGRESS_FILE_NAME = "flaky_gate_replay_progress.jsonl"

# The shipping gate's structured stop note: counts, booleans, seconds and
# closed words only.  A record only: no product code reads it.
STOP_NOTE_SCHEMA = "crucible.tier.shipping-stop-note.v1"
STOP_NOTE_SUMMARY_KEY = "phase_5_shipping_stop_note"
STOP_NOTE_BEFORE_DECISION = frozenset({
    "unchanged", "delta_changed", "scope_escape", "integrity_error",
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


@dataclass
class FlakyEvidenceRecord:
    """Base evidence plays of one evidence record, kept in memory only.

    Fed only by base evidence calls (``note_base_evidence``, the one writer);
    read only by ``plan_pair`` (through ``plays_used``).  It counts the plays
    charged per id and the clean bases the calls reported; it keeps no
    evidence for a later decision (each decision counts only the base
    failures of its own pairs).  No candidate play writes it; it is never
    persisted and starts empty in every process.
    """

    _plays_used: dict[str, int] = field(default_factory=dict)
    _identities: set[IdentityKey] = field(default_factory=set)

    def note_base_evidence(
        self,
        *,
        ids: tuple[str, ...],
        budgets: tuple[int, ...],
        runner_record: BaseEvidenceRecord | None,
    ) -> None:
        """Book one base evidence call (also one that raised or was refused).

        Every requested id is charged the plays the call reports for it, or
        its full requested budget when the call has no record of its plays.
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
            matched
            and runner_record is not None
            and runner_record.base_identity is not None
        ):
            self._identities.add(base_identity_key(runner_record.base_identity))

    def plays_used(self, test_id: str) -> int:
        """Base evidence plays spent on ``test_id`` in this record, any base."""

        return self._plays_used.get(test_id, 0)

    def identities(self) -> frozenset[IdentityKey]:
        """The clean bases the evidence calls of this record reported."""

        return frozenset(self._identities)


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


def binding_play_key(
    spec, extra_parameters: dict | None, *, slice_id: str | None,
    slice_directive, gate: str, verification_directives: tuple,
    accepted_reference: dict | None,
) -> str | None:
    """``play_key`` plus what ``_build_verify.dev_verify`` adds to the request
    (the declared surface, the accepted reference, the plan's build
    settings); None when it cannot be formed."""

    try:
        directives = tuple(verification_directives or ()) or (
            (slice_directive,) if slice_directive is not None else ()
        )
        checkpoint = _build_verify.supports_declared_verification_checkpoints
        return canonical_fingerprint({
            "gate": gate,
            "runner": (spec.project_context.runners or {}).get("dev_verify"),
            "parameters": _build_verify.runner_parameters(
                spec,
                extra_parameters,
                languages=_build_verify._resolve_languages(spec, slice_directive),
                slice_id=slice_id,
            ),
            "declared_surface": (
                _build_verify.surface_from_directives(directives)
                if directives and checkpoint(spec) else None
            ),
            "accepted_reference": accepted_reference,
            "plan_build_settings": list(
                _build_verify._admitted_plan_build_settings(spec)
            ),
        })
    except Exception:  # noqa: BLE001 - an unknown request is never equal
        return None


def candidate_digest(candidate: object) -> str | None:
    """Digest of a tier candidate triple (bytes, paths, base), or None."""

    try:
        diff, paths, base = candidate  # type: ignore[misc]
        if not isinstance(diff, bytes):
            return None
        return canonical_fingerprint({
            "diff": diff, "paths": list(paths), "base": str(base),
        })
    except Exception:  # noqa: BLE001 - no digest fails closed
        return None


class SettlementPlaySink:
    """Where a breach child hands its green settlement play to the tier: its
    binding key (``binding_play_key`` of ``request``), outcome and record."""

    key: str | None = None
    outcome: BuildVerifyOutcome | None = None
    record: dict[str, Any] | None = None

    def note(self, outcome: BuildVerifyOutcome, facts: dict, **request) -> dict:
        key = binding_play_key(**request)
        result = outcome.dev_verify
        record = {
            "binding_key": key,
            "classification": outcome.classification,
            "returncode": result.returncode if result is not None else None,
            "tests_run": _integral(
                result.values.get("dev_verify_tests_run")
            ) if result is not None else None,
            "facts": json.loads(json.dumps(facts)),
        }
        self.key, self.outcome, self.record = key, outcome, record
        return dict(record)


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
    return _other_check_reason(values)


def _other_check_reason(values: dict) -> str | None:
    """The other-check part of a comparable play, shared by the red play's
    admission and the validity test of candidate plays (no plan build
    settings, no other check of the gate failed)."""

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


# Every word the shipping gate's admission can give for a red play it did not
# replay: the literal refusals of ``select_replay_ids``, the tier's own
# refusals before and around it, and the content rule's reasons.  The stop
# note writes a word outside the set as ``unlisted``, never as free text.
ADMISSION_WORDS = frozenset({
    "unsupported_runner",
    "not_a_comparable_regression",
    "plan_build_settings",
    "other_check_failed",
    "no_earlier_pass",
    "command_differs",
    "worsened_failure",
    "ids_incomplete",
    "over_cap",
    "test_set_differs",
    "earlier_not_clean",
    "breach_restored_existing_file",
    "no_earlier_play",
    "capture_failed",
    "candidate_differs",
    "changed_paths_unavailable",
    "test_file_in_run_changes",
    "content_reader_missing",
    "decision_raised",
    "not_asked",
    # The final gate's own refusals, and two that guard both gates.
    "obligations_required", "candidate_carried", "attack_phase_wrote",
    "attack_phase_bytes_differ", "final_digest_missing",
    "final_digest_differs", "writer_between", "empty_tier_scope",
    "tolerated_already",
}) | CONTENT_REFUSAL_REASONS


def admission_word(word: object) -> str:
    """``admitted``, a member of ``ADMISSION_WORDS``, or ``unlisted``."""

    if word == "admitted" or word in ADMISSION_WORDS:
        return str(word)
    return "unlisted"


def tolerated_before(summary: dict) -> bool:
    """Whether a gate of this tier call has already tolerated a red play."""

    return any(
        not isinstance(record, dict) or record.get("status") == "tolerated"
        for record in summary.get(GATE_RECORD_SUMMARY_KEY) or ()
    )


def candidate_carried(origin: object, gate_digest: str | None) -> bool:
    """Whether an earlier tier call may have seen the candidate at a gate:
    true unless the call started with no lineage-attached Implementation of
    the tier's slices, no unreadable ref and a known start digest other than
    the gate's (a missing gate digest is refused by its own check)."""

    return not (
        isinstance(origin, dict)
        and origin.get("prior_implementations") == 0
        and origin.get("unreadable_refs") == 0
        and isinstance(origin.get("start_candidate_sha256"), str)
        and origin["start_candidate_sha256"] != gate_digest
    )


def _attack_phase_wrote(facts: object, deferred: bool) -> bool:
    if deferred or not isinstance(facts, dict):
        return True
    rounds = facts.get("rounds")
    if facts.get("final_status") != "no_attacks" or not isinstance(rounds, list):
        return True
    for state in rounds:
        if not isinstance(state, dict) or state != {
            "test_author_impl": False,
            "test_author_attempts": 0,
            "defender_impl": False,
            "defender_classification": "not_run",
            "defender_files_modified": 0,
            "defender_recovery_attempts": 0,
            "admitted_findings": 0,
        }:
            return True
    return not (
        facts.get("stripped_count") == 0
        and facts.get("admitted_not_observed") == 0
        and facts.get("generated_test_paths_present") is False
    )


def final_gate_admission(
    summary: dict,
    *,
    sink_key: str | None,
    sink_outcome: BuildVerifyOutcome | None,
    deferred: bool,
) -> str | None:
    """The first refusal of a red post-attack final play, or None, from
    records the tier wrote before the decision; a missing one refuses."""

    reproof = summary.get("phase_5_breach_obligation_reproof")
    if not isinstance(reproof, dict) or reproof.get("required") is not False:
        return "obligations_required"
    final = summary.get(FINAL_GATE_CANDIDATE_SUMMARY_KEY)
    final = final if isinstance(final, dict) else {}
    final_digest = final.get("candidate_sha256")
    if candidate_carried(summary.get(CALL_ORIGIN_SUMMARY_KEY), final_digest):
        return "candidate_carried"
    play = summary.get(SETTLEMENT_PLAY_SUMMARY_KEY)
    play = play if isinstance(play, dict) else {}
    note = play.get("note")
    note = note if isinstance(note, dict) else {}
    if (
        note.get("binding_key") is None
        or note.get("binding_key") != sink_key
        or note.get("classification") != "success"
        or note.get("returncode") != 0
        or sink_outcome is None
        or sink_outcome.classification != "success"
        or play.get("child_returncode") != 0
        or play.get("child_detail_status") != "no_attacks"
    ):
        return "no_earlier_play"
    if _attack_phase_wrote(note.get("facts"), deferred):
        return "attack_phase_wrote"
    after_child = play.get("candidate_sha256_after_child")
    if (
        not isinstance(after_child, str)
        or play.get("candidate_sha256_before_child") != after_child
    ):
        return "attack_phase_bytes_differ"
    if not isinstance(final_digest, str):
        return "final_digest_missing"
    if final_digest != after_child:
        return "final_digest_differs"
    invocations = final.get("implementer_invocations")
    if (
        not isinstance(invocations, int)
        or invocations != play.get("implementer_invocations_after_child")
        or any(
            not isinstance(row, dict) or row.get("review_attempt") != 0
            for row in summary.get("phase_4_reviews") or []
        )
        or any(key in summary for key in (
            "phase_4_review_retry_gates", "phase_4_review_conflict_authority",
            "phase_4_pre_breach_fallback",
        ))
    ):
        return "writer_between"
    scope_paths = final.get("tier_scope_paths")
    if not isinstance(scope_paths, int) or scope_paths <= 0:
        return "empty_tier_scope"
    if final.get("binding_key") is None or (
        final.get("binding_key") != note.get("binding_key")
    ):
        return "command_differs"
    return None


def plan_pair(
    evidence: FlakyEvidenceRecord,
    ids: tuple[str, ...],
    *,
    pairs_done: int,
) -> tuple[tuple[int, ...], str]:
    """The request budgets of the next pair, and ``"planned"`` or why not.

    Every replayed id gets exactly one play (``FLAKY_BASE_PLAYS_PER_CALL``)
    in every pair, also an id already found, so that its base count is known
    over every pair.  Every id must have left, in the evidence record, at
    least the plays the series still needs to reach the minimum of pairs
    (and at least one); otherwise the decision ends ``evidence_budget_used``
    with no call.
    """

    needed = max(1, FLAKY_REPLAY_MIN_PAIRS - pairs_done)
    for test_id in ids:
        if FLAKY_BASE_PLAYS_PER_ID - evidence.plays_used(test_id) < needed:
            return (), "evidence_budget_used"
    return (FLAKY_BASE_PLAYS_PER_CALL,) * len(ids), "planned"


def series_window_s(verify_timeout: object) -> tuple[float, float]:
    """``(verify window of one call, the whole series' window)``.

    An unbounded or unusable verify window counts as the fallback, so every
    call of a series is bounded.
    """

    if (
        isinstance(verify_timeout, (int, float))
        and not isinstance(verify_timeout, bool)
        and math.isfinite(float(verify_timeout))
        and float(verify_timeout) > 0.0
    ):
        window = float(verify_timeout)
    else:
        window = float(FLAKY_SERIES_FALLBACK_VERIFY_S)
    return window, FLAKY_SERIES_WINDOW_FACTOR * window


def call_window_s(verify_window_s: float, left_s: float) -> float:
    """One base call's or candidate play's own window inside the series."""

    return max(0.0, min(verify_window_s, left_s))


def pair_may_start(
    *, pairs_done: int, left_s: float, longest_pair_s: float,
) -> bool:
    """Whether the next pair may start with ``left_s`` of the window left.

    After the first pair, only while twice the longest pair so far plus
    ``FLAKY_PAIR_MARGIN_S`` remain (the runner's own next-play rule, per
    pair).
    """

    if left_s <= 0.0:
        return False
    if pairs_done == 0:
        return True
    return left_s >= 2.0 * longest_pair_s + FLAKY_PAIR_MARGIN_S


def series_should_continue(
    *,
    pairs_done: int,
    every_id_found: bool,
    pairs_max: int = FLAKY_REPLAY_MAX_PAIRS,
) -> bool:
    """The stopping rule, asked after each finished pair.

    The series stops after the first pair from ``FLAKY_REPLAY_MIN_PAIRS`` on
    in which every replayed id has had a counted base failure of itself, and
    at ``pairs_max`` pairs (never more than ``FLAKY_REPLAY_MAX_PAIRS``).
    """

    if pairs_done >= min(pairs_max, FLAKY_REPLAY_MAX_PAIRS):
        return False
    return not (pairs_done >= FLAKY_REPLAY_MIN_PAIRS and every_id_found)


def excess_flags(
    base_failures: tuple[int, ...],
    candidate_failures: tuple[int, ...],
) -> tuple[bool, ...]:
    """Per id: set when its candidate failures are at least
    ``FLAKY_EXCESS_MIN_CANDIDATE`` and at least its base failures plus
    ``FLAKY_EXCESS_MARGIN``.  Evaluated once, at the end of a series."""

    return tuple(
        candidate >= FLAKY_EXCESS_MIN_CANDIDATE
        and candidate >= base + FLAKY_EXCESS_MARGIN
        for base, candidate in zip(
            base_failures, candidate_failures, strict=True,
        )
    )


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


@dataclass(frozen=True)
class BaseCallCheck:
    """What one base evidence call of a pair gives the series.

    ``word`` is ``complete`` (a valid one-play record of exactly the
    requested ids, on a base shown clean afterwards), ``record_invalid``,
    ``base_unavailable`` or ``replay_timeout``.  ``found`` holds the replayed
    ids the call's one counted play failed (each the evidence of that id
    only); ``other_ids`` says whether the play failed any other id.
    """

    word: str
    record_status: str | None = None
    clean_after: bool | None = None
    counted: bool = False
    parser_kind: str | None = None
    identity: IdentityKey | None = None
    found: frozenset[str] = frozenset()
    other_ids: bool = False
    first: tuple[tuple[str, str, str], ...] = ()


def base_call_check(
    ids: tuple[str, ...],
    result: RunnerResult | None,
) -> BaseCallCheck:
    """Read one base evidence call of a pair (see ``BaseCallCheck``)."""

    if not isinstance(result, RunnerResult):
        return BaseCallCheck("record_invalid")
    if result.returncode == 124:
        return BaseCallCheck("replay_timeout")
    if result.returncode == 2:
        return BaseCallCheck("base_unavailable")
    try:
        record = parse_evidence_result(result)
    except (TypeError, ValueError):
        return BaseCallCheck("record_invalid")
    status = record.status
    if status == "refused" or (
        tuple(entry.id for entry in record.ids) != tuple(ids)
        or tuple(entry.budget for entry in record.ids)
        != (FLAKY_BASE_PLAYS_PER_CALL,) * len(ids)
    ):
        return BaseCallCheck(
            "record_invalid", record_status=status,
            clean_after=record.clean_after,
        )
    if status in {"deadline", "time_exhausted"}:
        return BaseCallCheck(
            "replay_timeout", record_status=status,
            clean_after=record.clean_after,
        )
    if record.clean_after is not True or status != "complete":
        return BaseCallCheck(
            "base_unavailable", record_status=status,
            clean_after=record.clean_after,
        )
    if len(record.plays) != 1 or record.base_identity is None:
        return BaseCallCheck(
            "record_invalid", record_status=status, clean_after=True,
        )
    (play,) = record.plays
    found = frozenset(
        entry.id for entry in record.ids
        if entry.status == "found" and entry.evidence is not None
    )
    first = tuple(
        (entry.id, entry.evidence.fingerprint, entry.evidence.output_sha256)
        for entry in record.ids
        if entry.status == "found" and entry.evidence is not None
    )
    return BaseCallCheck(
        "complete",
        record_status=status,
        clean_after=True,
        counted=play.counted,
        parser_kind=play.parser_kind if play.counted else None,
        identity=base_identity_key(record.base_identity),
        found=found if play.counted else frozenset(),
        other_ids=play.counted and (
            play.failing_ids_truncated
            or any(test_id not in ids for test_id in play.failing_ids)
        ),
        first=first if play.counted else (),
    )


# The runner's diagnostic note of a whole-gate play ends its output text:
# this marker line, then the parser kind, the structural flags and the
# comparison block.  The note follows the suite's own output in the same
# text, so the suite can print the same lines; a note is read only when the
# text holds exactly one well-formed block, and two or more blocks are read
# as a kind that equals no other (``parser_differs``), never as either.
_NOTE_MARKER = "[crucible dev-verify outcome]"
_NOTE_AMBIGUOUS = "\x00ambiguous"


def note_parser_kind(result: RunnerResult | None) -> str | None:
    """The parser kind a whole-gate play's own diagnostic note names.

    None when the play carries no note block (no payload key carries a
    parser kind on an ordinary whole-gate play); a value that equals no
    parser kind when the text holds more than one block.
    """

    payload = _payload(result)
    text = payload.get("raw_output") if payload is not None else None
    if not isinstance(text, str):
        return None
    lines = text.split("\n")
    kinds = [
        lines[index + 1][len("parser="):]
        for index in range(len(lines) - 3)
        if lines[index] == _NOTE_MARKER
        and lines[index + 1].startswith("parser=")
        and lines[index + 2].startswith("structurally_valid=")
        and lines[index + 3].startswith("structural_error=")
    ]
    if not kinds:
        return None
    if len(kinds) > 1:
        return _NOTE_AMBIGUOUS
    return kinds[0]


def _parser_kinds_equal(left: str | None, right: str | None) -> bool:
    if left is None and right is None:
        return True
    return (
        left is not None
        and left == right
        and left != _NOTE_AMBIGUOUS
    )


@dataclass(frozen=True)
class CandidatePlayCheck:
    """The validity test's answer for one candidate play.

    ``word`` is ``green`` or ``red_valid`` for a valid play (its form), or
    one of ``CANDIDATE_PLAY_WORDS``.  ``failed`` holds the replayed ids the
    play's untruncated new-failure id list names; ``other_ids`` says whether
    it names any other id (counted as a play that failed other ids, never
    in any id's counts).
    """

    word: str
    failed: frozenset[str] = frozenset()
    other_ids: bool = False

    @property
    def valid(self) -> bool:
        return self.word in CANDIDATE_PLAY_FORMS


def candidate_play_check(
    play: BuildVerifyOutcome | None,
    red: BuildVerifyOutcome,
    earlier: GatePlay,
    ids: tuple[str, ...],
) -> CandidatePlayCheck:
    """The exact validity test of a candidate play before the last.

    The items in order, each with its closed word: (1) a development-gate
    result without the base evidence mode's value (``evidence_value``);
    (2) exactly the green form (``success``, rc 0, baseline attempted and
    passed, zero new failures) or the red form (``dev_verify_failed``, rc 1,
    the red play's exact runner values, an integral count of at least one
    new failure), else ``class_other``; (3) structurally valid with a
    complete failure set (``invalid_parse``); (3b) compared with the cached
    clean-base outcome, not a fresh base play (``baseline_differs``); (4) no
    plan build settings and no other check failed (``plan_build_settings``,
    ``other_check_failed``); (5) no worsened failure (``worsened``); (6) tests
    run and neutral counts equal to the red and the earlier play's
    (``counts_differ``); (7) preexisting failures integral and equal to the
    red play's, and in the red form failed plus errored equal to new plus
    preexisting (``preexisting_differs``); (7b) the parser kind of its note
    equal to the red play's, both absent included (``parser_differs``);
    (8) the new-failure id list: a JSON object payload (``ids_invalid``),
    absent or empty at zero (``ids_invalid``), present at one or more
    (``ids_truncated``), a list (``ids_invalid``) whose length equals the
    count (``ids_truncated``), unique strings kept exactly as the bounding
    function keeps them (``ids_invalid``), none shortened (``id_shortened``);
    (9) the replayed ids it fails are those the list names, by exact
    equality.  Every word stops the series and leaves the red play standing.
    """

    result = play.dev_verify if play is not None else None
    if play is None or result is None:
        return CandidatePlayCheck("evidence_value")
    values = result.values
    if FLAKY_BASE_EVIDENCE_VALUE in values:
        return CandidatePlayCheck("evidence_value")
    new = _integral(values.get("dev_verify_new_failures", 0.0))
    green = (
        play.classification == "success"
        and result.returncode == 0
        and values.get("dev_verify_baseline_attempted") == 1.0
        and values.get("dev_verify_baseline_passed") == 1.0
        and values.get("dev_verify_new_failures", 0.0) == 0.0
    )
    red_form = (
        play.classification == "dev_verify_failed"
        and result.returncode == 1
        and all(values.get(key) == expected for key, expected in _RED_PLAY_EXACT)
        and new is not None
        and new >= 1
    )
    if not (green or red_form):
        return CandidatePlayCheck("class_other")
    if (
        values.get("dev_verify_structurally_valid") != 1.0
        or values.get("dev_verify_failure_set_complete") != 1.0
    ):
        return CandidatePlayCheck("invalid_parse")
    if values.get("dev_verify_baseline_cache_hit") != 1.0:
        return CandidatePlayCheck("baseline_differs")
    other = _other_check_reason(values)
    if other is not None:
        return CandidatePlayCheck(other)
    if values.get("dev_verify_worsened_failures", 0.0) != 0.0:
        return CandidatePlayCheck("worsened")
    red_values = red.dev_verify.values if red.dev_verify is not None else {}
    earlier_values = (
        earlier.outcome.dev_verify.values
        if earlier.outcome.dev_verify is not None else {}
    )
    tests_run = values.get("dev_verify_tests_run")
    if (
        _integral(tests_run) is None
        or tests_run <= 0
        or tests_run != red_values.get("dev_verify_tests_run")
        or tests_run != earlier_values.get("dev_verify_tests_run")
        or not _counts_equal(values, red_values)
        or not _counts_equal(values, earlier_values)
    ):
        return CandidatePlayCheck("counts_differ")
    preexisting = _integral(values.get("dev_verify_preexisting_failures", 0.0))
    red_preexisting = _integral(
        red_values.get("dev_verify_preexisting_failures", 0.0)
    )
    if preexisting is None or red_preexisting is None or (
        preexisting != red_preexisting
    ):
        return CandidatePlayCheck("preexisting_differs")
    if red_form:
        failed = _integral(values.get("tests_failed", 0.0))
        errored = _integral(values.get("tests_errored", 0.0))
        if (
            failed is None
            or errored is None
            or new is None
            or failed + errored != new + preexisting
        ):
            return CandidatePlayCheck("preexisting_differs")
    if not _parser_kinds_equal(
        note_parser_kind(result), note_parser_kind(red.dev_verify),
    ):
        return CandidatePlayCheck("parser_differs")
    # Item 8: the id list, the one source of an id's candidate failures.
    if new is None:
        return CandidatePlayCheck("class_other")
    payload = _payload(result)
    if payload is None:
        return CandidatePlayCheck("ids_invalid")
    present = FAILING_TEST_IDS_OUTPUT_KEY in payload
    raw = payload.get(FAILING_TEST_IDS_OUTPUT_KEY)
    if new == 0:
        if present and (not isinstance(raw, list) or raw):
            return CandidatePlayCheck("ids_invalid")
        listed: list[str] = []
    else:
        if not present:
            return CandidatePlayCheck("ids_truncated")
        if not isinstance(raw, list):
            return CandidatePlayCheck("ids_invalid")
        if len(raw) != new:
            return CandidatePlayCheck("ids_truncated")
        if not all(isinstance(entry, str) for entry in raw):
            return CandidatePlayCheck("ids_invalid")
        if len(set(raw)) != len(raw) or raw != bounded_failing_test_ids(raw):
            return CandidatePlayCheck("ids_invalid")
        if any(
            len(entry) >= FLAKY_ID_MAX_CHARS and entry.endswith("...")
            for entry in raw
        ):
            return CandidatePlayCheck("id_shortened")
        listed = list(raw)
    return CandidatePlayCheck(
        "green" if green else "red_valid",
        failed=frozenset(test_id for test_id in ids if test_id in listed),
        other_ids=any(entry not in ids for entry in listed),
    )


@dataclass(frozen=True)
class SeriesPair:
    """One pair of a series: its base call and, once played, its candidate
    play.  ``earlier`` marks a candidate play judged as one before the last
    (its failures count towards the no-excess rule)."""

    index: int
    base_result: RunnerResult | None
    base: BaseCallCheck
    candidate: BuildVerifyOutcome | None = None
    check: CandidatePlayCheck | None = None
    seconds: float = 0.0
    earlier: bool = False


def per_id_counts(
    ids: tuple[str, ...],
    pairs: tuple[SeriesPair, ...] | list[SeriesPair],
    *,
    candidate_pairs: tuple[SeriesPair, ...] | list[SeriesPair],
) -> list[dict[str, Any]]:
    """Per replayed id, never pooled: its base failures over every pair, its
    candidate failures over ``candidate_pairs`` (from their id lists only),
    the pair of its first base failure and its flag."""

    base = tuple(
        sum(
            1 for pair in pairs
            if pair.base.word == "complete" and test_id in pair.base.found
        )
        for test_id in ids
    )
    candidate = tuple(
        sum(
            1 for pair in candidate_pairs
            if pair.check is not None
            and pair.check.valid
            and test_id in pair.check.failed
        )
        for test_id in ids
    )
    flags = excess_flags(base, candidate)
    entries: list[dict[str, Any]] = []
    for position, test_id in enumerate(ids):
        first_pair = next(
            (
                pair for pair in pairs
                if pair.base.word == "complete" and test_id in pair.base.found
            ),
            None,
        )
        first = None
        if first_pair is not None:
            fingerprint, output_sha256 = next(
                (entry[1], entry[2])
                for entry in first_pair.base.first
                if entry[0] == test_id
            )
            first = {
                "pair": first_pair.index,
                "fingerprint": fingerprint,
                "output_sha256": output_sha256,
            }
        entries.append({
            "id": test_id,
            "base_failures": base[position],
            "candidate_failures": candidate[position],
            "first_base_failure": first,
            "flag": flags[position],
        })
    return entries


def _last_play_reason(
    replay: BuildVerifyOutcome | None,
    failing: BuildVerifyOutcome,
    earlier: GatePlay,
) -> str | None:
    """The green requirements of the series' last candidate play.

    The requirements of the single replay play before the series, kept
    word for word, and in addition a comparison with the cached clean-base
    outcome (a fresh base play could class a failure of a replayed id as
    preexisting).
    """

    if (
        replay is None
        or replay.classification != "success"
        or replay.dev_verify is None
        or replay.dev_verify.returncode != 0
    ):
        return "replay_red"
    replay_values = replay.dev_verify.values
    if (
        FLAKY_BASE_EVIDENCE_VALUE in replay_values
        or replay_values.get("dev_verify_baseline_attempted") != 1.0
        or replay_values.get("dev_verify_baseline_passed") != 1.0
        or replay_values.get("dev_verify_new_failures", 0.0) != 0.0
        or replay_values.get("dev_verify_worsened_failures", 0.0) != 0.0
    ):
        return "replay_red"
    if replay_values.get("dev_verify_baseline_cache_hit") != 1.0:
        return "replay_red"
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
        return "replay_test_set_differs"
    return None


def judge_series(
    *,
    ids: tuple[str, ...],
    pairs: tuple[SeriesPair, ...] | list[SeriesPair],
    failing: BuildVerifyOutcome,
    earlier: GatePlay,
    pairs_max: int = FLAKY_REPLAY_MAX_PAIRS,
) -> tuple[str, str]:
    """``(status, reason)`` of a finished series; ``tolerated`` only when all
    of the following hold.

    Base calls equal candidate plays (``pairs_unequal``), and number from
    ``FLAKY_REPLAY_MIN_PAIRS`` to the maximum; every base call is complete
    on one and the same clean base, with one parser kind across its counted
    plays, equal to the red play's when its note carries one; every
    replayed id has a base failure of itself in the series' own pairs; every
    candidate play before the last passed the validity test; no id's excess
    flag is set; and the last candidate play is fully green, as before, and
    was compared with the cached clean-base outcome.
    """

    pairs = tuple(pairs)
    candidate_plays = sum(1 for pair in pairs if pair.candidate is not None)
    if len(pairs) != candidate_plays:
        return "not_tolerated", "pairs_unequal"
    if len(pairs) < FLAKY_REPLAY_MIN_PAIRS:
        return "replay_timeout", "window_exhausted"
    if len(pairs) > min(pairs_max, FLAKY_REPLAY_MAX_PAIRS):
        return "no_base_evidence", "record_invalid"
    for pair in pairs:
        if pair.base.word == "replay_timeout":
            return "replay_timeout", "window_exhausted"
        if pair.base.word == "base_unavailable":
            return "base_unavailable", "base_unavailable"
        if pair.base.word != "complete":
            return "no_base_evidence", "record_invalid"
    identities = {pair.base.identity for pair in pairs}
    if len(identities) != 1 or None in identities:
        return "no_base_evidence", "record_invalid"
    kinds = {pair.base.parser_kind for pair in pairs if pair.base.counted}
    if len(kinds) > 1:
        return "no_base_evidence", "record_invalid"
    red_kind = note_parser_kind(failing.dev_verify)
    if red_kind is not None and kinds and kinds != {red_kind}:
        return "no_base_evidence", "record_invalid"
    counts = per_id_counts(ids, pairs, candidate_pairs=pairs[:-1])
    if any(entry["base_failures"] < 1 for entry in counts):
        return "no_base_evidence", "no_base_evidence"
    if any(
        pair.check is None or not pair.check.valid for pair in pairs[:-1]
    ):
        return "not_tolerated", "candidate_play_invalid"
    if any(entry["flag"] for entry in counts):
        return "not_tolerated", "candidate_excess"
    reason = _last_play_reason(pairs[-1].candidate, failing, earlier)
    if reason is not None:
        return "not_tolerated", reason
    return "tolerated", "tolerated"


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


def _pair_entry(pair: SeriesPair) -> dict[str, Any]:
    call = pair.base_result
    runner_record: dict[str, Any] | None = None
    if call is not None:
        try:
            runner_record = record_payload(parse_evidence_result(call))
        except (TypeError, ValueError):
            runner_record = None
    candidate = pair.candidate
    candidate_result = candidate.dev_verify if candidate is not None else None
    values = candidate_result.values if candidate_result is not None else {}
    return {
        "pair": pair.index,
        "seconds": pair.seconds,
        "evidence_call": {
            "returncode": call.returncode if call is not None else None,
            "duration_s": (
                _float_or_none(call.duration_s) if call is not None else None
            ),
            "log_name": call.log_name if call is not None else None,
            "stdout_sha256": (
                _sha256(call.raw_output) if call is not None else None
            ),
            "process_settlement_digest": (
                call.process_settlement_digest if call is not None else None
            ),
            "record": runner_record,
        },
        "base": {
            "word": pair.base.word,
            "status": pair.base.record_status,
            "clean_after": pair.base.clean_after,
            "counted": pair.base.counted,
            "found": sorted(pair.base.found),
            "failing_other_ids": pair.base.other_ids,
        },
        "candidate": None if candidate is None else {
            **_play_summary(candidate),
            "new_failures": _int_or_none(values.get("dev_verify_new_failures")),
            "worsened_failures": _int_or_none(
                values.get("dev_verify_worsened_failures")
            ),
            "preexisting_failures": _int_or_none(
                values.get("dev_verify_preexisting_failures")
            ),
            "cache_hit": _float_or_none(
                values.get("dev_verify_baseline_cache_hit")
            ),
            "duration_s": (
                _float_or_none(candidate_result.duration_s)
                if candidate_result is not None else None
            ),
            "word": pair.check.word if pair.check is not None else None,
            "failed": (
                sorted(pair.check.failed) if pair.check is not None else []
            ),
            "failing_other_ids": (
                pair.check.other_ids if pair.check is not None else None
            ),
            "counted_in_excess_rule": pair.earlier,
        },
    }


def replay_record(
    *,
    gate: str,
    status: str,
    reason: str,
    ids: tuple[str, ...],
    earlier: GatePlay,
    failing: BuildVerifyOutcome,
    pairs: tuple[SeriesPair, ...] | list[SeriesPair],
    pairs_max: int,
    workspace: dict[str, Any] | None,
    window_s: float,
    used_s: float,
    longest_pair_s: float,
    progress_faults: int,
    candidate_play_word: str | None,
) -> dict[str, Any]:
    """The tier's gate record of one taken replay decision."""

    if status not in GATE_RECORD_STATUSES:
        raise ValueError(f"unknown flaky gate replay status {status!r}")
    if reason not in SERIES_REASONS:
        raise ValueError(f"unknown flaky gate replay reason {reason!r}")
    if candidate_play_word is not None and (
        candidate_play_word not in CANDIDATE_PLAY_WORDS
    ):
        raise ValueError("unknown candidate play word")
    pairs = tuple(pairs)
    red = failing.dev_verify
    red_values = red.values if red is not None else {}
    red_payload = _payload(red) or {}
    last = pairs[-1].candidate if pairs else None
    last_result = last.dev_verify if last is not None else None
    last_values = last_result.values if last_result is not None else {}
    candidate_diff, candidate_paths, base_treeish = earlier.candidate
    earlier_summary = _play_summary(earlier.outcome)
    failing_summary = _play_summary(failing)
    return {
        "schema_version": GATE_RECORD_SCHEMA,
        "gate": gate,
        "status": status,
        "reason": reason,
        "cap": FLAKY_REPLAY_CAP,
        "max_base_plays_per_id": FLAKY_BASE_PLAYS_PER_ID,
        "base_plays_per_call": FLAKY_BASE_PLAYS_PER_CALL,
        "pairs_min": FLAKY_REPLAY_MIN_PAIRS,
        "pairs_max": pairs_max,
        "excess_min_candidate": FLAKY_EXCESS_MIN_CANDIDATE,
        "excess_margin": FLAKY_EXCESS_MARGIN,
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
        "pairs": [_pair_entry(pair) for pair in pairs],
        "per_id": per_id_counts(
            ids, pairs,
            candidate_pairs=[pair for pair in pairs if pair.earlier],
        ),
        "candidate_play_word": candidate_play_word,
        "baseline_clean_after": (
            all(pair.base.clean_after is True for pair in pairs)
            if pairs else None
        ),
        "last_candidate_green": (
            _last_play_reason(last, failing, earlier) is None
            if last is not None else None
        ),
        "replay_play": {
            **_play_summary(last),
            "new_failures": _int_or_none(
                last_values.get("dev_verify_new_failures")
            ),
            "worsened_failures": _int_or_none(
                last_values.get("dev_verify_worsened_failures")
            ),
            "duration_s": (
                _float_or_none(last_result.duration_s)
                if last_result is not None else None
            ),
        },
        "workspace_after_replay": (
            dict(workspace) if workspace is not None else None
        ),
        "window_s": float(window_s),
        "used_s": float(used_s),
        "longest_pair_s": float(longest_pair_s),
        "progress_faults": int(progress_faults),
    }


def progress_line(
    *,
    ids: tuple[str, ...],
    pairs: tuple[SeriesPair, ...] | list[SeriesPair],
    pairs_max: int,
    window_s: float,
    used_s: float,
    longest_pair_s: float,
    gate: str = "shipping",
) -> dict[str, Any]:
    """One line of the progress record, after the last pair of ``pairs``.

    Counts, seconds and closed words only: per position (no id text) the
    base failures, the candidate failures counted so far and the pair of
    the first base failure.
    """

    pairs = tuple(pairs)
    last = pairs[-1]
    counts = per_id_counts(
        ids, pairs, candidate_pairs=[pair for pair in pairs if pair.earlier],
    )
    record_status = last.base.record_status
    return {
        "schema_version": PROGRESS_SCHEMA,
        "gate": "final" if gate == "final" else "shipping",
        "pair": last.index,
        "pairs_min": FLAKY_REPLAY_MIN_PAIRS,
        "pairs_max": pairs_max,
        "base_status": (
            record_status if record_status in RECORD_STATUSES else None
        ),
        "base_counted": last.base.counted,
        "candidate_play": (
            last.check.word
            if last.check is not None
            and (
                last.check.word in CANDIDATE_PLAY_FORMS
                or last.check.word in CANDIDATE_PLAY_WORDS
            )
            else None
        ),
        "per_id": [
            {
                "base_failures": entry["base_failures"],
                "candidate_failures": entry["candidate_failures"],
                "first_base_failure_pair": (
                    entry["first_base_failure"]["pair"]
                    if entry["first_base_failure"] is not None else None
                ),
            }
            for entry in counts
        ],
        "window_s": float(window_s),
        "used_s": float(used_s),
        "longest_pair_s": float(longest_pair_s),
    }


def _note_count(values: dict, key: str, default: float | None) -> int | None:
    return _integral(values.get(key, default))


def shipping_stop_note(
    *,
    classification: str,
    before_decision: str,
    admission: str,
    failing: BuildVerifyOutcome,
    earlier_play_green: bool | None,
    candidate_equal_to_earlier: bool | None,
    gate_record: dict[str, Any] | None,
    tolerated: bool,
) -> dict[str, Any]:
    """The shipping gate's structured stop note (counts and closed words).

    Built from the gate's own outcome and, when a replay decision was
    planned, its gate record; it copies counts, booleans, seconds and
    closed words only, never an id, a digest of one, a path or output text.
    ``tolerated`` is copied from the decision; nothing is decided here.
    """

    if before_decision not in STOP_NOTE_BEFORE_DECISION:
        raise ValueError("unknown state before the decision")
    result = failing.dev_verify
    values = result.values if result is not None else {}
    note: dict[str, Any] = {
        "schema_version": STOP_NOTE_SCHEMA,
        "gate": "shipping",
        "play": "red" if classification == "dev_verify_failed" else "unusable",
        "classification": classification,
        "before_decision": before_decision,
        "admission": admission_word(admission),
        "new_failures": _note_count(values, "dev_verify_new_failures", None),
        "preexisting_failures": _note_count(
            values, "dev_verify_preexisting_failures", None,
        ),
        "worsened_failures": _note_count(
            values, "dev_verify_worsened_failures", None,
        ),
        "replayed_ids": 0,
        "earlier_play_green": earlier_play_green,
        "candidate_equal_to_earlier": candidate_equal_to_earlier,
        "outcome": "not_planned",
        "reason": None,
        "candidate_play_word": None,
        "pairs": 0,
        "pairs_min": FLAKY_REPLAY_MIN_PAIRS,
        "pairs_max": FLAKY_REPLAY_MAX_PAIRS,
        "base_plays_counted": 0,
        "candidate_plays_valid": 0,
        "per_id": [],
        "base_plays_failing_other_ids": 0,
        "candidate_plays_failing_other_ids": 0,
        "last_candidate_green": None,
        "window_s": None,
        "used_s": None,
        "longest_pair_s": None,
        "progress_faults": 0,
        "tolerated": bool(tolerated),
        "note_fault": None,
    }
    if gate_record is None:
        return note
    status = gate_record["status"]
    reason = gate_record["reason"]
    word = gate_record["candidate_play_word"]
    pairs = gate_record["pairs"]
    note.update({
        "replayed_ids": len(gate_record["ids"]),
        "outcome": status if status in GATE_RECORD_STATUSES else None,
        "reason": reason if reason in SERIES_REASONS else None,
        "candidate_play_word": word if word in CANDIDATE_PLAY_WORDS else None,
        "pairs": len(pairs),
        "pairs_min": int(gate_record["pairs_min"]),
        "pairs_max": int(gate_record["pairs_max"]),
        "base_plays_counted": sum(
            1 for pair in pairs if pair["base"]["counted"] is True
        ),
        "candidate_plays_valid": sum(
            1 for pair in pairs
            if pair["candidate"] is not None
            and pair["candidate"]["word"] in CANDIDATE_PLAY_FORMS
        ),
        "per_id": [
            {
                "base_failures": int(entry["base_failures"]),
                "candidate_failures": int(entry["candidate_failures"]),
                "first_base_failure_pair": (
                    int(entry["first_base_failure"]["pair"])
                    if entry["first_base_failure"] is not None else None
                ),
                "flag": bool(entry["flag"]),
            }
            for entry in gate_record["per_id"]
        ],
        "base_plays_failing_other_ids": sum(
            1 for pair in pairs if pair["base"]["failing_other_ids"] is True
        ),
        "candidate_plays_failing_other_ids": sum(
            1 for pair in pairs
            if pair["candidate"] is not None
            and pair["candidate"]["failing_other_ids"] is True
        ),
        "last_candidate_green": gate_record["last_candidate_green"],
        "window_s": float(gate_record["window_s"]),
        "used_s": float(gate_record["used_s"]),
        "longest_pair_s": float(gate_record["longest_pair_s"]),
        "progress_faults": int(gate_record["progress_faults"]),
    })
    return note


def stop_note_after_fault(*, tolerated: bool) -> dict[str, Any]:
    """The minimal stop note written when building the note failed."""

    return {
        "schema_version": STOP_NOTE_SCHEMA,
        "gate": "shipping",
        "tolerated": bool(tolerated),
        "note_fault": "note_build_failed",
    }


def final_gate_stop_note(
    *,
    admission: str,
    failing: BuildVerifyOutcome,
    gate_record: dict[str, Any] | None,
    tolerated: bool,
) -> dict[str, Any]:
    """The final gate's stop note: the shipping note's counts and closed
    words under its own schema and gate word; a fault gives a minimal note.
    It decides nothing."""

    try:
        note = shipping_stop_note(
            classification=failing.classification, before_decision="unchanged",
            admission=admission, failing=failing, earlier_play_green=None,
            candidate_equal_to_earlier=None, gate_record=gate_record,
            tolerated=tolerated,
        )
        del note["before_decision"]
    except Exception:  # noqa: BLE001 - a record only: the outcome stands
        note = stop_note_after_fault(tolerated=tolerated)
    note.update({"schema_version": FINAL_GATE_STOP_NOTE_SCHEMA, "gate": "final"})
    return note


__all__ = [
    "ADMISSION_WORDS",
    "BaseCallCheck",
    "CANDIDATE_PLAY_FORMS",
    "CANDIDATE_PLAY_WORDS",
    "CONTENT_REFUSAL_REASONS",
    "CandidatePlayCheck",
    "CheckoutReadError",
    "FLAKY_EXCESS_MARGIN",
    "FLAKY_EXCESS_MIN_CANDIDATE",
    "FLAKY_GATE_REPLAY_ENABLED",
    "FLAKY_PAIR_MARGIN_S",
    "FLAKY_REPLAY_MAX_PAIRS",
    "FLAKY_REPLAY_MIN_PAIRS",
    "FLAKY_SERIES_FALLBACK_VERIFY_S",
    "FLAKY_SERIES_WINDOW_FACTOR",
    "FlakyEvidenceRecord",
    "GATE_RECORD_SCHEMA",
    "GATE_RECORD_STATUSES",
    "GATE_RECORD_SUMMARY_KEY",
    "GatePlay",
    "PROGRESS_FILE_NAME",
    "PROGRESS_SCHEMA",
    "SERIES_REASONS",
    "STOP_NOTE_SCHEMA",
    "STOP_NOTE_SUMMARY_KEY",
    "SeriesPair",
    "admission_word",
    "base_call_check",
    "call_window_s",
    "candidate_play_check",
    "changed_path_reason",
    "excess_flags",
    "judge_series",
    "note_parser_kind",
    "pair_may_start",
    "parse_evidence_result",
    "per_id_counts",
    "plan_pair",
    "play_key",
    "progress_line",
    "replay_record",
    "select_replay_ids",
    "series_should_continue",
    "series_window_s",
    "shipping_stop_note",
    "stop_note_after_fault",
]
