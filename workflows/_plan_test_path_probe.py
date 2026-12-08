# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A model-free probe of the new test paths a plan candidate creates.

A candidate plan names the new files each slice creates. When one of them is
a test file, its location alone can make existing tests of the repository
fail: a runner or a test that lists a folder finds the new file there. No
later slice can recover from that, because the plan fixes the path.

Before the candidate is reviewed, the probe writes placeholder files at the
candidate's new test paths, plays the repository's own development check once
with them present, restores the checkout exactly, and compares the result with
the clean check. A test counts against a path only when it did not fail on the
clean base, fails with the placeholders present, and lives in a file that no
slice of the candidate may write. Anything it cannot establish is inconclusive
and changes nothing. A confirmed trip becomes one deterministic finding per
declaring slice; each finding names alternative paths where placeholders broke
no existing test, as the only paths a correction may move the file to.

This module holds the product-neutral part: the records, the classification of
a play, the order of plays and the finding. A product supplies a
:class:`PlanTestPathProbeHost` that writes the placeholders, plays its gate
through its own restoring transaction and answers questions about the
checkout. Nothing here touches the file system.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import posixpath
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, Protocol

from assay.types.findings import Evidence, Finding


PLAN_TEST_PATH_PROBE_SCHEMA = "crucible.plan-test-path-probe.v1"
PROBE_FINDING_CATEGORY = "test_path_trips_existing"
PROBE_EVIDENCE_KIND = "test_path_probe"
# Fresh gate plays one probe may spend over a whole plan competition, and the
# wall time they may take together. Past either the probe answers
# inconclusive and the candidate is reviewed as it would be without it.
PROBE_PLAY_CAP = 12
PROBE_WALL_SECONDS_CAP = 3600.0
# More directory groups than this are played as one group.
PROBE_GROUP_LIMIT = 4
PROBE_ALTERNATIVES_PER_PATH = 3
PROBE_EXCERPT_IDS = 10
# The test-file entry of a trip whose failing ids name no file.
NO_FILE_TEST_FILES = "<no slice may write a test file>"

# The closed set of reasons a result carries.
PROBE_REASONS = frozenset({
    "no_new_test_paths",
    "clean",
    "trip_confirmed",
    "no_safe_placeholder",
    "unsafe_path",
    "parser_unknown",
    "gate_unavailable",
    "incomparable",
    "build_failed",
    "worsened_failures",
    "ids_incomplete",
    "tests_run_delta",
    "skip_delta",
    "placeholder_failed",
    "attribution_unavailable",
    "flaky_or_interacting",
    "no_safe_alternative",
    "play_cap",
    "wall_cap",
    "placeholder_write_failed",
    "probe_error",
    "restore_failed",
})

ProbeVerdict = Literal["not_applicable", "clean", "hit", "inconclusive"]
PlayPurpose = Literal["probe", "group", "alternatives"]

# Parser kinds whose failing-test ids name the test's file, and those whose
# ids are titles only. Any other kind is unknown to the probe.
_FILE_NAMING_KINDS = frozenset({"pytest", "jest", "vitest", "rust-libtest", "node-tap"})
_FILELESS_KINDS = frozenset({"mocha", "ava-tap", "lib0", "go-json"})
KNOWN_PARSER_KINDS = _FILE_NAMING_KINDS | _FILELESS_KINDS

# The play classifications a product reports for a play that did not reach a
# gate outcome, after it verified the exact restore.
PLAY_PLACEHOLDER_WRITE_FAILED = "placeholder_write_failed"
PLAY_PROBE_ERROR = "probe_error"
PLAY_BUILD_FAILED = "build_failed"


def _counts(
    counts: Mapping[str, int] | Iterable[tuple[str, int]] | None,
) -> tuple[tuple[str, int], ...] | None:
    if counts is None:
        return None
    items = counts.items() if isinstance(counts, Mapping) else counts
    return tuple(sorted((str(key), int(value)) for key, value in items))


@dataclasses.dataclass(frozen=True)
class ProbeControl:
    """The clean check of the unchanged candidate checkout.

    ``tests_run`` and ``non_passing_counts`` (skipped and other non-passing
    summary counts) come from the clean preflight's candidate side, which ran
    the same check on the same tree without placeholders.
    """

    tests_run: int | None
    non_passing_counts: tuple[tuple[str, int], ...] | None

    @classmethod
    def of(
        cls,
        *,
        tests_run: int | None,
        non_passing_counts: Mapping[str, int] | None,
    ) -> "ProbeControl":
        return cls(tests_run=tests_run, non_passing_counts=_counts(non_passing_counts))


@dataclasses.dataclass(frozen=True)
class ProbePlay:
    """One gate play with placeholders present, as the product observed it.

    ``classification`` is the gate outcome's classification, or one of
    ``placeholder_write_failed`` and ``probe_error`` for a play that did not
    reach a gate outcome after its restore was verified. ``gate_available``
    is false when the gate's infrastructure, clean base, residue check or
    clean-probe evidence was unavailable. ``comparable`` is false when the
    outcome was structurally invalid or not comparable with the clean base.
    ``returncode`` is the comparison's return code (0 or 1 when it ran).
    ``failing_test_ids`` are the regressed ids and ``ids_complete`` says
    whether they are all of them, unshortened.
    """

    index: int
    purpose: str
    placeholder_paths: tuple[str, ...]
    classification: str
    gate_available: bool
    comparable: bool
    returncode: int
    tests_run: int | None
    new_failures: int
    worsened_failures: int
    failing_test_ids: tuple[str, ...]
    ids_complete: bool
    non_passing_counts: tuple[tuple[str, int], ...] | None
    duration_s: float
    baseline_cache_hit: bool
    log_dir: str
    restoration_receipt_sha256: str
    state_digest_before: str
    state_digest_after: str
    cached: bool = False

    def to_payload(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["placeholder_paths"] = list(self.placeholder_paths)
        payload["failing_test_ids"] = list(self.failing_test_ids)
        payload["non_passing_counts"] = (
            None
            if self.non_passing_counts is None
            else dict(self.non_passing_counts)
        )
        return payload


@dataclasses.dataclass(frozen=True)
class TripGroup:
    """New test paths whose placeholders together made existing tests fail."""

    paths: tuple[str, ...]
    slices: tuple[tuple[str, str], ...]
    failing_test_ids: tuple[str, ...]
    test_files: tuple[str, ...]
    path_alternatives: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def alternatives(self) -> tuple[str, ...]:
        return tuple(
            sorted({
                alternative
                for _path, alternatives in self.path_alternatives
                for alternative in alternatives
            })
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "paths": list(self.paths),
            "slices": [list(pair) for pair in self.slices],
            "failing_test_ids": list(self.failing_test_ids),
            "test_files": list(self.test_files),
            "alternatives": list(self.alternatives),
            "path_alternatives": {
                path: list(alternatives)
                for path, alternatives in self.path_alternatives
            },
        }


@dataclasses.dataclass(frozen=True)
class ProbeResult:
    """What the probe found for one candidate."""

    verdict: ProbeVerdict
    reason: str
    new_test_paths: tuple[str, ...]
    groups: tuple[TripGroup, ...]
    plays: tuple[ProbePlay, ...]
    identity_sha256: str
    restore_error: str | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.reason not in PROBE_REASONS:
            raise ValueError(f"unknown test-path probe reason: {self.reason!r}")
        if (self.verdict == "hit") != bool(self.groups):
            raise ValueError("a test-path probe hit carries trip groups")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": PLAN_TEST_PATH_PROBE_SCHEMA,
            "verdict": self.verdict,
            "reason": self.reason,
            "new_test_paths": list(self.new_test_paths),
            "groups": [group.to_payload() for group in self.groups],
            "plays": [play.to_payload() for play in self.plays],
            "identity_sha256": self.identity_sha256,
            "restore_error": self.restore_error,
            "detail": self.detail,
        }


class PlanTestPathProbeRestoreError(RuntimeError):
    """A probe play did not verifiably restore the candidate checkout.

    The checkout may hold placeholder residue, so the run must end closed:
    no later review, gate or grading may use that checkout. ``result`` is
    the probe's record up to the failure, for the caller to keep.
    """

    def __init__(self, message: str, *, result: ProbeResult | None = None) -> None:
        super().__init__(message)
        self.result = result


class PlanTestPathProbe(Protocol):
    """What the plan gate calls: one probe of one candidate DAG."""

    @property
    def identity(self) -> Mapping[str, object]: ...

    @property
    def restore_error(self) -> str | None: ...

    def probe(self, dag: Any) -> ProbeResult: ...


class PlanTestPathProbeHost(Protocol):
    """The product side of a probe: the checkout, the gate and the table.

    ``play`` writes a placeholder at each of ``paths`` in the candidate
    checkout only, plays the product's gate once through its restoring
    transaction, and verifies that the checkout is exactly as before. It
    raises :class:`PlanTestPathProbeRestoreError` when that cannot be
    verified; any other exception it raises is treated the same way. A play
    that failed before a gate outcome but restored exactly is returned with
    classification ``placeholder_write_failed`` or ``probe_error``.
    ``placeholder_adds_tests`` is the number of tests the placeholder for a
    path can add at most, or ``None`` when no safe placeholder exists.
    """

    @property
    def identity(self) -> Mapping[str, object]: ...

    @property
    def parser_kind(self) -> str | None: ...

    @property
    def control(self) -> ProbeControl: ...

    def is_new_test_path(self, path: str) -> bool: ...

    def may_hold_tests(self, path: str) -> bool: ...

    def placeholder_adds_tests(self, path: str) -> int | None: ...

    def safe_path(self, path: str) -> bool: ...

    def exists(self, path: str) -> bool: ...

    def tracked_files(self) -> tuple[str, ...]: ...

    def play(
        self, paths: tuple[str, ...], *, purpose: str, index: int,
    ) -> ProbePlay: ...


def _slices(dag: Any) -> Iterable[tuple[str, str, Any]]:
    for tier in dag.tiers:
        for candidate_slice in tier.slices:
            yield tier.tier_id, candidate_slice.id, candidate_slice.directive


def write_scope(dag: Any) -> frozenset[str]:
    """Every path any slice of ``dag`` may write."""

    return frozenset(
        path
        for _tier_id, _slice_id, directive in _slices(dag)
        for path in (*directive.files_in_scope, *directive.creates_paths)
    )


def new_test_paths(
    dag: Any, is_new_test_path: Callable[[str], bool],
) -> tuple[str, ...]:
    """The sorted new test paths the slices of ``dag`` create."""

    return tuple(
        sorted({
            path
            for _tier_id, _slice_id, directive in _slices(dag)
            for path in directive.creates_paths
            if is_new_test_path(path)
        })
    )


def _declaring_slices(dag: Any, paths: Iterable[str]) -> tuple[tuple[str, str], ...]:
    wanted = set(paths)
    return tuple(
        sorted({
            (tier_id, slice_id)
            for tier_id, slice_id, directive in _slices(dag)
            if wanted.intersection(directive.creates_paths)
        })
    )


def _relative_name(name: str) -> str | None:
    name = name.strip().removeprefix("./")
    if not name or name.startswith("/") or "\\" in name:
        return None
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return name


def named_test_file(test_id: str, parser_kind: str) -> str | None:
    """The file a failing-test id names, as the parser kind spells it.

    ``None`` when the id names no file. ``pytest`` and ``jest`` ids are
    ``<file>::<title>`` (a title may hold ``::``, a path does not);
    ``vitest`` ids are ``<file> > <title>``; ``node-tap`` ids carry
    ``<source>::`` when the report gave a location; ``rust-libtest`` ids are
    ``<harness>::<test>`` and name a file only for an integration target
    ``tests/<name>.rs``.
    """

    if parser_kind in {"pytest", "jest", "node-tap"}:
        head, separator, _title = test_id.partition("::")
        return _relative_name(head) if separator else None
    if parser_kind == "vitest":
        head, separator, _title = test_id.partition(" > ")
        return _relative_name(head) if separator else None
    if parser_kind == "rust-libtest":
        harness, separator, _test = test_id.partition("::")
        target = harness.split("@", 1)[0].split()[-1] if harness.split() else ""
        if (
            separator
            and target.startswith("tests/")
            and target.endswith(".rs")
            and target.count("/") == 1
        ):
            return _relative_name(target)
        return None
    return None


def _common_prefix(first: str, second: str) -> int:
    count = 0
    for left, right in zip(
        [part for part in first.split("/") if part],
        [part for part in second.split("/") if part],
        strict=False,
    ):
        if left != right:
            break
        count += 1
    return count


@dataclasses.dataclass(frozen=True)
class _Classified:
    verdict: ProbeVerdict
    reason: str
    hit_ids: frozenset[str] = frozenset()
    test_files: frozenset[str] = frozenset()


class PlanTestPathProbeEngine:
    """The probe over a whole plan competition, for one product host.

    One engine probes every candidate of one competition: it caches plays by
    purpose and placeholder set, counts fresh plays and their wall time
    against the caps, and latches the first restore failure, after which
    every call raises.
    """

    def __init__(
        self,
        host: PlanTestPathProbeHost,
        *,
        play_cap: int = PROBE_PLAY_CAP,
        wall_seconds_cap: float = PROBE_WALL_SECONDS_CAP,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._host = host
        self._play_cap = play_cap
        self._wall_seconds_cap = wall_seconds_cap
        self._clock = clock
        self.plays_used = 0
        self.wall_seconds = 0.0
        self.restore_error: str | None = None
        self._cache: dict[tuple[str, frozenset[str]], ProbePlay] = {}
        # Paths whose placeholders made no test fail at all.
        self._clean_paths: set[str] = set()

    @property
    def identity(self) -> Mapping[str, object]:
        return {
            "schema": PLAN_TEST_PATH_PROBE_SCHEMA,
            **dict(self._host.identity),
            "play_cap": self._play_cap,
            "wall_seconds_cap": self._wall_seconds_cap,
        }

    @property
    def identity_sha256(self) -> str:
        encoded = json.dumps(
            self.identity, sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _result(
        self,
        verdict: ProbeVerdict,
        reason: str,
        paths: tuple[str, ...],
        plays: list[ProbePlay],
        *,
        groups: tuple[TripGroup, ...] = (),
        detail: str = "",
    ) -> ProbeResult:
        return ProbeResult(
            verdict=verdict,
            reason=reason,
            new_test_paths=paths,
            groups=groups,
            plays=tuple(plays),
            identity_sha256=self.identity_sha256,
            restore_error=self.restore_error,
            detail=detail,
        )

    def _restore_failed(
        self, paths: tuple[str, ...], plays: list[ProbePlay],
    ) -> PlanTestPathProbeRestoreError:
        assert self.restore_error is not None
        return PlanTestPathProbeRestoreError(
            self.restore_error,
            result=self._result("inconclusive", "restore_failed", paths, plays),
        )

    def probe(self, dag: Any) -> ProbeResult:
        """Probe one candidate; raise when a restore was not verified."""

        plays: list[ProbePlay] = []
        paths: tuple[str, ...] = ()
        if self.restore_error is not None:
            raise self._restore_failed(paths, plays)
        try:
            paths = new_test_paths(dag, self._host.is_new_test_path)
            return self._probe(dag, paths, plays)
        except PlanTestPathProbeRestoreError:
            raise
        except Exception as error:
            # Every play so far restored exactly, so the checkout is clean;
            # a defect of the probe itself leaves the candidate as today.
            return self._result(
                "inconclusive",
                "probe_error",
                paths,
                plays,
                detail=f"{type(error).__name__}: {error}"[:500],
            )

    def _play(
        self,
        paths: tuple[str, ...],
        purpose: PlayPurpose,
        plays: list[ProbePlay],
        new_paths: tuple[str, ...],
    ) -> ProbePlay | str:
        """One play, from the cache or fresh; a reason string past a cap."""

        key = (purpose, frozenset(paths))
        cached = self._cache.get(key)
        if cached is not None:
            play = dataclasses.replace(cached, cached=True)
            plays.append(play)
            return play
        if self.plays_used >= self._play_cap:
            return "play_cap"
        if self.wall_seconds >= self._wall_seconds_cap:
            return "wall_cap"
        self.plays_used += 1
        started = self._clock()
        try:
            play = self._host.play(paths, purpose=purpose, index=self.plays_used)
        except PlanTestPathProbeRestoreError as error:
            self.restore_error = str(error)[:500] or type(error).__name__
            raise self._restore_failed(new_paths, plays) from error
        except Exception as error:
            # The product could not say that the checkout was restored.
            self.restore_error = (
                f"probe play raised {type(error).__name__}; restore not "
                f"verified: {error}"
            )[:500]
            raise self._restore_failed(new_paths, plays) from error
        finally:
            self.wall_seconds += max(0.0, self._clock() - started)
        play = dataclasses.replace(
            play,
            index=self.plays_used,
            purpose=purpose,
            placeholder_paths=tuple(paths),
            cached=False,
        )
        self._cache[key] = play
        plays.append(play)
        return play

    def _probe(
        self, dag: Any, paths: tuple[str, ...], plays: list[ProbePlay],
    ) -> ProbeResult:
        host = self._host
        if not paths:
            return self._result("not_applicable", "no_new_test_paths", paths, plays)
        if host.parser_kind not in KNOWN_PARSER_KINDS:
            return self._result("inconclusive", "parser_unknown", paths, plays)
        if not all(host.safe_path(path) for path in paths):
            return self._result("inconclusive", "unsafe_path", paths, plays)
        if any(host.placeholder_adds_tests(path) is None for path in paths):
            return self._result("inconclusive", "no_safe_placeholder", paths, plays)
        writable = write_scope(dag)
        context = _ClassifyContext(host, dag, writable)

        first = self._play(paths, "probe", plays, paths)
        if isinstance(first, str):
            return self._result("inconclusive", first, paths, plays)
        classified = context.classify(first)
        if classified.verdict != "hit":
            if _no_failure(first) and classified.verdict == "clean":
                self._clean_paths.update(paths)
            return self._result(classified.verdict, classified.reason, paths, plays)

        # Confirm the trip and find which directories cause it. Group plays
        # are never answered by the first play, so a flaky failure is not
        # confirmed by itself.
        by_directory: dict[str, list[str]] = {}
        for path in paths:
            by_directory.setdefault(posixpath.dirname(path), []).append(path)
        groups = [
            tuple(group)
            for _directory, group in sorted(by_directory.items())
            if not all(path in self._clean_paths for path in group)
        ]
        if len(groups) > PROBE_GROUP_LIMIT:
            groups = [paths]
        group_hits: dict[tuple[str, ...], _Classified] = {}
        for group in groups:
            played = self._play(group, "group", plays, paths)
            if isinstance(played, str):
                return self._result("inconclusive", played, paths, plays)
            result = context.classify(played)
            if result.verdict == "inconclusive":
                return self._result("inconclusive", result.reason, paths, plays)
            if result.verdict == "hit":
                group_hits[group] = result
            elif _no_failure(played):
                self._clean_paths.update(group)
        confirmed = frozenset().union(*(hit.hit_ids for hit in group_hits.values()))
        if not group_hits or confirmed != classified.hit_ids:
            return self._result("inconclusive", "flaky_or_interacting", paths, plays)

        # Alternatives: existing test directories that are not a tripping
        # one, nearest first, each shown harmless by one play together.
        tripping = sorted(path for group in group_hits for path in group)
        tripping_directories = {posixpath.dirname(path) for path in tripping}
        test_directories = sorted(
            {
                posixpath.dirname(path)
                for path in host.tracked_files()
                if host.is_new_test_path(path)
            }
            - tripping_directories
        )
        taken: set[str] = set()
        chosen: dict[str, tuple[str, ...]] = {}
        for path in tripping:
            directory, name = posixpath.split(path)
            picks: list[str] = []
            for candidate_directory in sorted(
                test_directories,
                key=lambda item: (-_common_prefix(item, directory), item),
            ):
                candidate = posixpath.join(candidate_directory, name)
                if (
                    candidate in taken
                    or candidate in writable
                    or host.exists(candidate)
                    or not host.is_new_test_path(candidate)
                    or not host.safe_path(candidate)
                    or host.placeholder_adds_tests(candidate) is None
                ):
                    continue
                picks.append(candidate)
                taken.add(candidate)
                if len(picks) == PROBE_ALTERNATIVES_PER_PATH:
                    break
            if not picks:
                return self._result(
                    "inconclusive", "no_safe_alternative", paths, plays,
                )
            chosen[path] = tuple(picks)
        alternatives = tuple(sorted(taken))
        checked = self._play(alternatives, "alternatives", plays, paths)
        if isinstance(checked, str):
            return self._result("inconclusive", checked, paths, plays)
        if not _no_failure(checked) or context.classify(checked).verdict != "clean":
            return self._result("inconclusive", "no_safe_alternative", paths, plays)

        trip_groups = tuple(
            TripGroup(
                paths=group,
                slices=_declaring_slices(dag, group),
                failing_test_ids=tuple(sorted(hit.hit_ids)),
                test_files=tuple(sorted(hit.test_files)),
                path_alternatives=tuple((path, chosen[path]) for path in group),
            )
            for group, hit in sorted(group_hits.items())
        )
        return self._result(
            "hit", "trip_confirmed", paths, plays, groups=trip_groups,
        )


def _no_failure(play: ProbePlay) -> bool:
    return (
        play.returncode == 0
        and play.new_failures == 0
        and play.worsened_failures == 0
        and not play.failing_test_ids
    )


class _ClassifyContext:
    """Classify plays of one candidate against its write scope."""

    def __init__(
        self, host: PlanTestPathProbeHost, dag: Any, writable: frozenset[str],
    ) -> None:
        self._host = host
        self._kind = host.parser_kind or ""
        self._writable = writable
        self._dag = dag
        self._tracked: tuple[str, ...] | None = None
        self._slice_may_edit_tests: bool | None = None

    def _resolve(self, name: str) -> str | None:
        if self._host.exists(name):
            return name
        if self._tracked is None:
            self._tracked = tuple(self._host.tracked_files())
        matches = [path for path in self._tracked if path.endswith("/" + name)]
        return matches[0] if len(matches) == 1 else None

    def _any_slice_may_edit_tests(self) -> bool:
        if self._slice_may_edit_tests is None:
            self._slice_may_edit_tests = any(
                self._host.exists(path) and self._host.may_hold_tests(path)
                for _tier_id, _slice_id, directive in _slices(self._dag)
                for path in directive.files_in_scope
            )
        return self._slice_may_edit_tests

    def classify(self, play: ProbePlay) -> _Classified:
        """Decide what one play shows, failing toward inconclusive."""

        host = self._host
        control = host.control
        if play.classification == PLAY_BUILD_FAILED:
            return _Classified("inconclusive", "build_failed")
        if play.classification == PLAY_PLACEHOLDER_WRITE_FAILED:
            return _Classified("inconclusive", "placeholder_write_failed")
        if (
            play.classification == PLAY_PROBE_ERROR
            or not play.gate_available
            or play.returncode not in (0, 1)
        ):
            return _Classified("inconclusive", "gate_unavailable")
        if not play.comparable:
            return _Classified("inconclusive", "incomparable")
        adds = 0
        for path in play.placeholder_paths:
            added = host.placeholder_adds_tests(path)
            if added is None:
                return _Classified("inconclusive", "no_safe_placeholder")
            adds += added
        if (
            play.tests_run is None
            or control.tests_run is None
            or not 0 <= play.tests_run - control.tests_run <= adds
        ):
            return _Classified("inconclusive", "tests_run_delta")
        # A test skipped or otherwise not passing on the clean tree that now
        # fails would count as new; only tests that passed there may count.
        if (
            play.non_passing_counts is None
            or control.non_passing_counts is None
            or {
                key: value
                for key, value in play.non_passing_counts
                if value
            }
            != {
                key: value
                for key, value in control.non_passing_counts
                if value
            }
        ):
            return _Classified("inconclusive", "skip_delta")
        if play.new_failures == 0 and play.worsened_failures == 0:
            if play.returncode == 0 and not play.failing_test_ids:
                return _Classified("clean", "clean")
            return _Classified("inconclusive", "incomparable")
        if play.worsened_failures > 0:
            return _Classified("inconclusive", "worsened_failures")
        ids = play.failing_test_ids
        if (
            not play.ids_complete
            or len(ids) != play.new_failures
            or len(set(ids)) != len(ids)
            or any(test_id.endswith("...") for test_id in ids)
        ):
            return _Classified("inconclusive", "ids_incomplete")
        stems = {
            form
            for path in play.placeholder_paths
            for form in (path, posixpath.splitext(path)[0])
        }
        if any(form in test_id for test_id in ids for form in stems):
            return _Classified("inconclusive", "placeholder_failed")

        hits: set[str] = set()
        files: set[str] = set()
        unattributed = False
        for test_id in ids:
            if self._kind in _FILELESS_KINDS or (
                self._kind == "node-tap" and "::" not in test_id
            ):
                if self._any_slice_may_edit_tests():
                    unattributed = True
                else:
                    hits.add(test_id)
                    files.add(NO_FILE_TEST_FILES)
                continue
            name = named_test_file(test_id, self._kind)
            resolved = None if name is None else self._resolve(name)
            if resolved is None:
                unattributed = True
            elif resolved not in self._writable:
                hits.add(test_id)
                files.add(resolved)
        if hits:
            return _Classified(
                "hit", "trip_confirmed", frozenset(hits), frozenset(files),
            )
        if unattributed:
            return _Classified("inconclusive", "attribution_unavailable")
        # Every failing test is one a slice of this plan may edit.
        return _Classified("clean", "clean")


def _bounded(items: Iterable[str], limit: int = PROBE_EXCERPT_IDS) -> str:
    listed = list(items)
    shown = ", ".join(listed[:limit])
    if len(listed) > limit:
        shown += f", +{len(listed) - limit} more"
    return shown


def probe_findings(dag: Any, result: ProbeResult) -> tuple[Finding, ...]:
    """One Critical finding per slice that declares a tripping path.

    Only a ``hit`` yields findings. Each is located at
    ``<tier>.<slice>.creates_paths`` and carries, as ``targets``, the
    alternative paths the probe showed harmless for that slice's tripping
    paths: the only paths a correction may move them to.

    A target is kept only when it is a non-empty path that an alternatives
    play of ``result`` held as a placeholder with no failure at all; a slice
    left with no such target yields no finding. The correction grant takes
    targets as given, so an unverified one must never reach it.
    """

    if result.verdict != "hit":
        return ()
    verified = {
        path
        for play in result.plays
        if play.purpose == "alternatives"
        and play.gate_available
        and play.comparable
        and _no_failure(play)
        for path in play.placeholder_paths
        if path and path == path.strip()
    }
    created = {
        (tier_id, slice_id): set(directive.creates_paths)
        for tier_id, slice_id, directive in _slices(dag)
    }
    by_slice: dict[tuple[str, str], dict[str, set[str]]] = {}
    for group in result.groups:
        alternatives = dict(group.path_alternatives)
        for pair in group.slices:
            entry = by_slice.setdefault(
                pair, {"paths": set(), "ids": set(), "files": set(), "targets": set()},
            )
            for path in group.paths:
                if path in created.get(pair, ()):
                    entry["paths"].add(path)
                    entry["targets"].update(
                        target
                        for target in alternatives.get(path, ())
                        if target in verified
                    )
            entry["ids"].update(group.failing_test_ids)
            entry["files"].update(group.test_files)
    findings: list[Finding] = []
    for (tier_id, slice_id), entry in sorted(by_slice.items()):
        if not entry["paths"] or not entry["targets"]:
            continue
        paths = sorted(entry["paths"])
        targets = tuple(sorted(entry["targets"]))
        findings.append(
            Finding(
                id=f"{PROBE_FINDING_CATEGORY}__{tier_id}__{slice_id}",
                severity="Critical",
                category=PROBE_FINDING_CATEGORY,
                evidence=(
                    Evidence(
                        kind=PROBE_EVIDENCE_KIND,
                        location=f"{tier_id}.{slice_id}.creates_paths",
                        excerpt=(
                            "Placeholder files at this slice's planned new "
                            f"test path(s) {', '.join(paths)} made existing tests "
                            "fail that pass on the unchanged repository, in files "
                            "no slice of this plan may write: "
                            f"{_bounded(sorted(entry['ids']))}. Their test "
                            f"file(s): {_bounded(sorted(entry['files']))}. Only "
                            "the location was probed: the placeholders had no "
                            "content of yours."
                        ),
                    ),
                ),
                suggested_action=(
                    f"Move this slice's new test file(s) {', '.join(paths)} to "
                    f"one of {', '.join(targets)}, where placeholders broke no "
                    "existing test, and update the intent where it names the old "
                    "path. Change nothing else."
                ),
                source="deterministic",
                targets=targets,
            )
        )
    return tuple(findings)


__all__ = [
    "KNOWN_PARSER_KINDS",
    "NO_FILE_TEST_FILES",
    "PLAN_TEST_PATH_PROBE_SCHEMA",
    "PLAY_BUILD_FAILED",
    "PLAY_PLACEHOLDER_WRITE_FAILED",
    "PLAY_PROBE_ERROR",
    "PROBE_ALTERNATIVES_PER_PATH",
    "PROBE_EVIDENCE_KIND",
    "PROBE_FINDING_CATEGORY",
    "PROBE_GROUP_LIMIT",
    "PROBE_PLAY_CAP",
    "PROBE_REASONS",
    "PROBE_WALL_SECONDS_CAP",
    "PlanTestPathProbe",
    "PlanTestPathProbeEngine",
    "PlanTestPathProbeHost",
    "PlanTestPathProbeRestoreError",
    "ProbeControl",
    "ProbePlay",
    "ProbeResult",
    "TripGroup",
    "named_test_file",
    "new_test_paths",
    "probe_findings",
    "write_scope",
]
