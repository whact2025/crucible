# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The DeepSWE side of the plan test-path probe.

The plan competition's candidate validator asks the probe whether a
candidate's new test paths make existing tests fail by their location alone
(see ``crucible.workflows._plan_test_path_probe``). This module answers the
questions that need the task's checkout and gate: which paths are test paths,
which placeholder a path takes, whether a path can be written safely, and one
play of the development gate with placeholders present.

A play is one transaction of the clean preflight
(``run_development_verifier_preflight``): it journals both checkouts, writes
the placeholders into the candidate checkout only, runs the same gate the
slices run, and restores both checkouts exactly. The play then checks the
candidate's workspace state digest and that no placeholder is left. Anything
it cannot verify raises ``PlanTestPathProbeRestoreError``, which ends the
task closed. A play therefore costs a whole preflight transaction, not only
the gate run: its recorded duration is the transaction's.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import stat
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from crucible.common.runners.repair_progress import (
    FAILING_TEST_IDS_MAX_COUNT,
    runner_failing_test_ids,
)
from crucible.products.deepswe.git_safety import git_argv, sanitized_git_env
from crucible.products.deepswe.plan_test_path_placeholders import (
    PLACEHOLDER_TABLE_VERSION,
    placeholder_for,
)
from crucible.products.deepswe.runners.deepswe_dev_verify import (
    _is_declared_native_test_path,
)
from crucible.products.deepswe.runners.dev_verify_outcome import (
    NON_PASSING_SUMMARY_KEYS,
)
from crucible.workflows._plan_test_path_probe import (
    PLAN_TEST_PATH_PROBE_SCHEMA,
    PLAY_PLACEHOLDER_WRITE_FAILED,
    PLAY_PROBE_ERROR,
    PlanTestPathProbeEngine,
    PlanTestPathProbeRestoreError,
    ProbeControl,
    ProbePlay,
    ProbeResult,
    probe_findings,
)

PROBE_JOURNAL_LABEL = "plan_test_path_probe"
PROBE_GATE_SLICE_ID = "__plan_test_path_probe__"
REPLAY_SCHEMA = "crucible.deepswe.plan-test-path-probe-replay.v1"

# Directories whose files a project's runner may treat as tests although the
# native predicate does not name them: a slice that may write one may edit a
# test a title-only failure id points at.
_LOOSE_TEST_DIRECTORIES = frozenset({"spec", "specs", "__tests__", "e2e"})
_SOURCE_SUFFIXES: Mapping[str, frozenset[str]] = {
    "python": frozenset({".py"}),
    "javascript": frozenset({".js", ".jsx", ".mjs", ".cjs"}),
    "typescript": frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}),
    "rust": frozenset({".rs"}),
    "go": frozenset({".go"}),
}


def _normal_relative(path: str) -> PurePosixPath | None:
    if not isinstance(path, str) or not path or "\\" in path or "\0" in path:
        return None
    parsed = PurePosixPath(path)
    if parsed.is_absolute() or any(part in {"", ".", ".."} for part in parsed.parts):
        return None
    if parsed.as_posix() != path:
        return None
    return parsed


def _count(values: Mapping[str, Any], name: str) -> int | None:
    value = values.get(name)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
        or not float(value).is_integer()
    ):
        return None
    return int(value)


def non_passing_counts(values: Mapping[str, Any]) -> dict[str, int] | None:
    """The skipped and other non-passing counts a gate run reported."""

    counts: dict[str, int] = {}
    for name in NON_PASSING_SUMMARY_KEYS:
        if name in values:
            count = _count(values, name)
            if count is None:
                return None
            counts[name] = count
    return counts


def probe_control(values: Mapping[str, Any]) -> ProbeControl:
    """The control of a probe: the clean preflight's own candidate run."""

    return ProbeControl.of(
        tests_run=_count(values, "dev_verify_tests_run"),
        non_passing_counts=non_passing_counts(values),
    )


class DeepSWEPlanTestPathProbeHost:
    """One task's checkouts and gate, as the probe engine needs them."""

    def __init__(
        self,
        *,
        spec: Any,
        host_workspace: Path,
        baseline_workspace: Path,
        corpus_spec_dir: Path,
        log_root: Path,
        journal_root: Path,
        extra_parameters: Mapping[str, Any],
        language: str,
        parser_kind: str | None,
        control: ProbeControl,
        preflight: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._spec = spec
        self._root = Path(host_workspace)
        self._baseline = Path(baseline_workspace)
        self._corpus_spec_dir = Path(corpus_spec_dir)
        self._log_root = Path(log_root)
        self._journal_root = Path(journal_root)
        self._extra_parameters = dict(extra_parameters)
        self._language = language
        self._parser_kind = parser_kind
        self._control = control
        self._preflight = preflight
        self._clock = clock
        self._tracked: tuple[str, ...] | None = None

    @property
    def identity(self) -> Mapping[str, object]:
        return {
            "product": "deepswe",
            "placeholders": PLACEHOLDER_TABLE_VERSION,
            "parser_kind": self._parser_kind,
            "language": self._language,
        }

    @property
    def parser_kind(self) -> str | None:
        return self._parser_kind

    @property
    def control(self) -> ProbeControl:
        return self._control

    def is_new_test_path(self, path: str) -> bool:
        return _normal_relative(path) is not None and _is_declared_native_test_path(
            path, self._language
        )

    def may_hold_tests(self, path: str) -> bool:
        parsed = _normal_relative(path)
        if parsed is None:
            return False
        if _is_declared_native_test_path(path, self._language, include_type_tests=True):
            return True
        return parsed.suffix.casefold() in _SOURCE_SUFFIXES.get(
            self._language, frozenset()
        ) and any(
            part.casefold() in _LOOSE_TEST_DIRECTORIES for part in parsed.parts[:-1]
        )

    def placeholder_adds_tests(self, path: str) -> int | None:
        placeholder = placeholder_for(self._parser_kind, path)
        return None if placeholder is None else placeholder.adds_tests

    def safe_path(self, path: str) -> bool:
        """Whether a placeholder may be created at ``path`` and only there."""

        parsed = _normal_relative(path)
        if parsed is None or any(
            part.casefold() == ".git" for part in parsed.parts
        ):
            return False
        try:
            root = self._root.resolve(strict=True)
        except OSError:
            return False
        target = root / parsed
        try:
            target.lstat()
            return False
        except FileNotFoundError:
            pass
        except OSError:
            return False
        current = root
        for part in parsed.parts[:-1]:
            current = current / part
            try:
                info = current.lstat()
            except FileNotFoundError:
                break
            except OSError:
                return False
            if not stat.S_ISDIR(info.st_mode):
                return False
        try:
            target.resolve(strict=False).relative_to(root)
        except (OSError, ValueError):
            return False
        return True

    def exists(self, path: str) -> bool:
        parsed = _normal_relative(path)
        return parsed is not None and os.path.lexists(self._root / parsed)

    def tracked_files(self) -> tuple[str, ...]:
        if self._tracked is None:
            try:
                listed = subprocess.run(
                    git_argv("-C", str(self._root), "ls-files", "-z"),
                    env=sanitized_git_env(),
                    capture_output=True,
                    check=True,
                    timeout=60,
                ).stdout
                self._tracked = tuple(
                    sorted(
                        os.fsdecode(item) for item in listed.split(b"\0") if item
                    )
                )
            except (OSError, subprocess.SubprocessError):
                # Nothing can be attributed or offered: the probe then
                # answers inconclusive.
                self._tracked = ()
        return self._tracked

    def write_placeholders(self, candidate_root: Path, paths: tuple[str, ...]) -> None:
        """Create each placeholder; never follow a link, never overwrite."""

        root = self._root.resolve(strict=True)
        if Path(candidate_root).resolve(strict=True) != root:
            raise ValueError("placeholders go into the candidate checkout only")
        for path in paths:
            parsed = _normal_relative(path)
            placeholder = placeholder_for(self._parser_kind, path)
            if parsed is None or placeholder is None or not self.safe_path(path):
                raise ValueError(f"no safe placeholder at {path!r}")
            current = root
            for part in parsed.parts[:-1]:
                current = current / part
                try:
                    info = current.lstat()
                except FileNotFoundError:
                    os.mkdir(current, 0o755)
                    continue
                if not stat.S_ISDIR(info.st_mode):
                    raise ValueError(f"placeholder parent is not a directory: {path!r}")
            descriptor = os.open(
                root / parsed,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o644,
            )
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(placeholder.content)

    def _digest(self) -> str:
        from crucible.workflows._outcome import workspace_state_digest  # noqa: PLC0415

        return str(
            workspace_state_digest(
                self._root, excluded_roots=(self._corpus_spec_dir,)
            )
        )

    def play(
        self, paths: tuple[str, ...], *, purpose: str, index: int,
    ) -> ProbePlay:
        from crucible.workflows import _mutation_journal  # noqa: PLC0415

        preflight = self._preflight
        if preflight is None:
            from crucible.workflows._deepswe_baseline_preflight import (  # noqa: PLC0415
                run_development_verifier_preflight,
            )

            preflight = run_development_verifier_preflight
        label = f"play-{index:03d}"
        before = self._digest()
        receipts: list[Any] = []
        write_failed = False

        def writer(candidate_root: Path) -> None:
            nonlocal write_failed
            try:
                self.write_placeholders(candidate_root, tuple(paths))
            except BaseException:
                write_failed = True
                raise

        started = self._clock()
        outcome: Any = None
        failed: Exception | None = None
        try:
            outcome = preflight(
                spec=self._spec,
                candidate_workspace=self._root,
                baseline_workspace=self._baseline,
                log_dir=self._log_root / label,
                journal_root=self._journal_root / label,
                extra_parameters=self._extra_parameters,
                restoration_callback=receipts.append,
                before_gate=writer,
                clean_probe=False,
                journal_label=PROBE_JOURNAL_LABEL,
                gate_slice_id=PROBE_GATE_SLICE_ID,
            )
        except _mutation_journal.MutationJournalError as error:
            raise PlanTestPathProbeRestoreError(
                f"probe play {index} did not restore the checkouts: {error}"[:500]
            ) from error
        except Exception as error:  # noqa: BLE001 - judged after the restore check
            failed = error
        duration = max(0.0, self._clock() - started)
        try:
            after = self._digest()
        except Exception as error:  # noqa: BLE001 - an unreadable tree is unverified
            raise PlanTestPathProbeRestoreError(
                f"probe play {index} could not read the checkout state: {error}"[:500]
            ) from error
        left = [path for path in paths if self.exists(path)]
        if not receipts or after != before or left:
            raise PlanTestPathProbeRestoreError(
                f"probe play {index} did not verify its restore "
                f"(receipt={bool(receipts)}, state_equal={after == before}, "
                f"placeholders_left={len(left)})"
            )
        common: dict[str, Any] = {
            "index": index,
            "purpose": purpose,
            "placeholder_paths": tuple(paths),
            "duration_s": duration,
            "log_dir": str(self._log_root / label),
            "restoration_receipt_sha256": str(receipts[-1].fingerprint),
            "state_digest_before": before,
            "state_digest_after": after,
        }
        if failed is not None or outcome is None:
            return ProbePlay(
                classification=(
                    PLAY_PLACEHOLDER_WRITE_FAILED if write_failed else PLAY_PROBE_ERROR
                ),
                gate_available=False,
                comparable=False,
                returncode=-1,
                tests_run=None,
                new_failures=0,
                worsened_failures=0,
                failing_test_ids=(),
                ids_complete=False,
                non_passing_counts=None,
                baseline_cache_hit=False,
                **common,
            )
        return observed_play(outcome, common)


def observed_play(outcome: Any, common: Mapping[str, Any]) -> ProbePlay:
    """Read one gate outcome into a play record; unsure means unavailable."""

    runner = getattr(outcome, "dev_verify", None)
    values: Mapping[str, Any] = (
        runner.values if runner is not None and isinstance(runner.values, Mapping) else {}
    )
    try:
        payload = json.loads(bytes(runner.raw_output).decode("utf-8")) if runner else {}
    except (TypeError, ValueError, RecursionError):
        payload = {}
    ids = tuple(runner_failing_test_ids(payload))
    new = _count(values, "dev_verify_new_failures")
    worsened = _count(values, "dev_verify_worsened_failures")
    unavailable = runner is None or any(
        (name.endswith("_unavailable") or name.endswith("_unusable"))
        and value == 1.0
        for name, value in values.items()
    )
    comparable = (
        values.get("dev_verify_structurally_valid") == 1.0
        and values.get("dev_verify_candidate_incomparable") == 0.0
        and new is not None
        and worsened is not None
    )
    ids_complete = (
        new is not None
        and worsened is not None
        and values.get("dev_verify_failure_set_complete") == 1.0
        and len(ids) == new + worsened
        and len(ids) <= FAILING_TEST_IDS_MAX_COUNT
        and not any(test_id.endswith("...") for test_id in ids)
    )
    counts = non_passing_counts(values)
    return ProbePlay(
        classification=str(getattr(outcome, "classification", "")),
        gate_available=not unavailable,
        comparable=comparable,
        returncode=int(runner.returncode) if runner is not None else -1,
        tests_run=_count(values, "dev_verify_tests_run"),
        new_failures=new or 0,
        worsened_failures=worsened or 0,
        failing_test_ids=ids,
        ids_complete=ids_complete,
        non_passing_counts=(
            None if counts is None else tuple(sorted(counts.items()))
        ),
        baseline_cache_hit=values.get("dev_verify_baseline_cache_hit") == 1.0,
        **common,
    )


def build_plan_test_path_probe(
    *,
    spec: Any,
    host_workspace: Path,
    baseline_workspace: Path,
    corpus_spec_dir: Path,
    log_root: Path,
    journal_root: Path,
    extra_parameters: Mapping[str, Any],
    language: str,
    parser_kind: str | None,
    preflight_values: Mapping[str, Any],
    preflight: Callable[..., Any] | None = None,
) -> PlanTestPathProbeEngine:
    """One probe engine for one task's plan competition."""

    return PlanTestPathProbeEngine(
        DeepSWEPlanTestPathProbeHost(
            spec=spec,
            host_workspace=host_workspace,
            baseline_workspace=baseline_workspace,
            corpus_spec_dir=corpus_spec_dir,
            log_root=log_root,
            journal_root=journal_root,
            extra_parameters=extra_parameters,
            language=language,
            parser_kind=parser_kind,
            control=probe_control(preflight_values),
            preflight=preflight,
        )
    )


def correction_grant_check(dag: Any, result: ProbeResult) -> dict[str, Any]:
    """Whether the guarded correction could act on the probe's findings.

    For a hit: every finding's slice is granted ``creates_paths`` and at
    least one target, and the guard admits moving each tripping path to its
    first verified alternative. Model-free; used by the replay.
    """

    from assay.primitives import (  # noqa: PLC0415
        candidate_correction_grants,
        candidate_correction_guard,
    )

    findings = probe_findings(dag, result)
    if not findings:
        return {"findings": 0, "slices": [], "guard_admits_move": None, "passed": None}
    grants = {
        (grant.tier_id, grant.slice_id): grant
        for grant in candidate_correction_grants(dag, findings)
    }
    moves: dict[str, str] = {}
    for group in result.groups:
        for path, alternatives in group.path_alternatives:
            if alternatives:
                moves[path] = alternatives[0]
    slices = []
    for finding in findings:
        tier_id, slice_id = finding.evidence[0].location.split(".")[:2]
        grant = grants.get((tier_id, slice_id))
        slices.append({
            "tier": tier_id,
            "slice": slice_id,
            "fields": sorted(grant.fields) if grant is not None else [],
            "targets": sorted(grant.scope_paths) if grant is not None else [],
            "granted": grant is not None
            and "creates_paths" in grant.fields
            and bool(grant.scope_paths),
        })
    moved = dataclasses.replace(
        dag,
        tiers=tuple(
            dataclasses.replace(
                tier,
                slices=tuple(
                    dataclasses.replace(
                        item,
                        directive=dataclasses.replace(
                            item.directive,
                            creates_paths=tuple(
                                moves.get(path, path)
                                for path in item.directive.creates_paths
                            ),
                        ),
                    )
                    for item in tier.slices
                ),
            )
            for tier in dag.tiers
        ),
    )
    guard = candidate_correction_guard(before=dag, after=moved, findings=findings)
    admits = not guard
    return {
        "findings": len(findings),
        "slices": slices,
        "guard_admits_move": admits,
        "guard_findings": [finding.id for finding in guard],
        "passed": admits and all(entry["granted"] for entry in slices),
    }


def replay_record(
    dag: Any,
    *,
    plan_sha256: str,
    result: ProbeResult | None,
    restore_error: str | None,
) -> dict[str, Any]:
    """The record a model-free replay of one kept plan writes."""

    return {
        "schema": REPLAY_SCHEMA,
        "probe_schema": PLAN_TEST_PATH_PROBE_SCHEMA,
        "plan_sha256": plan_sha256,
        "restore_verified": restore_error is None,
        "restore_error": restore_error,
        "result": None if result is None else result.to_payload(),
        "first_play_failing_test_ids": (
            list(result.plays[0].failing_test_ids)
            if result is not None and result.plays
            else []
        ),
        "correction": (
            correction_grant_check(dag, result)
            if result is not None and restore_error is None
            else None
        ),
    }


__all__ = [
    "DeepSWEPlanTestPathProbeHost",
    "PROBE_GATE_SLICE_ID",
    "PROBE_JOURNAL_LABEL",
    "REPLAY_SCHEMA",
    "build_plan_test_path_probe",
    "correction_grant_check",
    "non_passing_counts",
    "observed_play",
    "probe_control",
    "replay_record",
]
