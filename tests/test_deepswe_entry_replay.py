# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The entry check's re-play of unchanged code after a one-sided red.

Before any model call the development gate plays the untouched candidate
checkout and the clean base of the same commit once each.  A repository test
that fails now and then can make the candidate play red while the clean base
is green; the comparison reads that as a regression although nothing was
changed.  The entry check then re-plays the candidate side, within named
bounds, inside the candidate's journal and with the checkout proved between
plays, and passes only when every differing id has been seen passing there
and at least one re-play was entirely green.  These tests pin when that
happens, when it does not, what is recorded, that the clean-base cache is
never written and that nothing reaches a later gate.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import inspect
import io
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from crucible.common.runners import container_exec
from crucible.common.runners.capabilities import (
    CLEAN_PROBE_PLAY_V1,
    trusted_runner_has_capability,
)
from crucible.products.deepswe import dev_verify_overrides as overrides
from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.workflows import _build_verify
from crucible.workflows import _mutation_journal as mutation_journal
from crucible.workflows import breach
from crucible.workflows import _deepswe_baseline_preflight as baseline_preflight
from crucible.workflows import deepswe as wf
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
from tests.test_deepswe_gate_residue import _init_checkout
from tests.test_workflows_deepswe import (
    _add_preflight_submodule,
    _build_corpus,
    _patch_container_lifecycle,
    _preflight_checkout_image,
    _prepare_parent_run,
)

_RUNNER = "crucible.products.deepswe.runners.deepswe_dev_verify"
_REAL_SEAM = wf._run_dev_verify_preflight
_K = baseline_preflight.ENTRY_REPLAY_MAX_IDS
_N = baseline_preflight.ENTRY_REPLAY_MAX_PLAYS
_IDENTITY = {
    "baseline_container_id": "baseline-container",
    "image_digest": "registry.test/image@sha256:" + "a" * 64,
    "base_commit": "b" * 40,
}
# Made-up test ids.
_A = "tests/test_clock.py::test_window"
_B = "tests/test_clock.py::test_interval"
_C = "tests/test_queue.py::test_order"
_D = "tests/test_queue.py::test_drain"
# One made-up test whose id carries a parameter value that changes per play.
_P1 = "tests/test_clock.py::test_tick[one]"
_P2 = "tests/test_clock.py::test_tick[two]"
_P3 = "tests/test_clock.py::test_tick[three]"


def test_named_bounds():
    assert (_K, _N) == (3, 10)
    assert trusted_runner_has_capability(_RUNNER, CLEAN_PROBE_PLAY_V1)


# ---------- scripted plays ----------


def _side(
    failing=(),
    *,
    tests_run: int = 8,
    parser: str = "pytest",
    skipped: int = 0,
    complete: bool = True,
) -> dict:
    failing = list(failing)
    return {
        "returncode": 1 if failing else 0,
        "parser_kind": parser,
        "structurally_valid": True,
        "failure_set_complete": complete,
        "tests_run": tests_run,
        "summary": {
            "tests_failed": len(failing),
            "tests_passed": tests_run - len(failing),
            "tests_skipped": skipped,
        },
        "failures_total": len(failing),
        "failing_ids": failing,
    }


def _play(
    candidate: dict,
    baseline: dict | None = None,
    *,
    mode: str | None = None,
    worsened: int = 0,
    values: dict | None = None,
    runner: str = _RUNNER,
) -> BuildVerifyOutcome:
    rc = candidate["returncode"]
    kpi = {
        "returncode": float(rc),
        "dev_verify_candidate_process_returncode": float(rc),
        "dev_verify_candidate_returncode": float(rc),
        "dev_verify_baseline_attempted": float(baseline is not None),
        "dev_verify_worsened_failures": float(worsened),
        **(values or {}),
    }
    payload = {
        "values": kpi,
        "wall_seconds": 1.0,
        "raw_output": "",
        dv.CLEAN_PROBE_PLAY_KEY: {
            "schema": dv.CLEAN_PROBE_PLAY_SCHEMA,
            "process_returncode": rc,
            "candidate": candidate,
            "baseline": baseline,
            "comparison_mode": mode,
        },
    }
    return BuildVerifyOutcome(
        "dev_verify_failed" if rc else "success",
        build=None,
        verify=None,
        dev_verify=RunnerResult(
            role="dev_verify",
            runner=runner,
            returncode=rc,
            values=kpi,
            raw_output=json.dumps(payload).encode("utf-8"),
            stderr=b"",
            duration_s=1.0,
        ),
    )


def _red_entry(
    candidate_ids,
    base_ids=(),
    **kwargs,
) -> BuildVerifyOutcome:
    """The entry check's first call: a regression on the unchanged commit."""

    candidate_kwargs = {
        key: kwargs.pop(key) for key in ("tests_run",) if key in kwargs
    }
    base_kwargs = {
        key[len("base_"):]: kwargs.pop(key)
        for key in ("base_tests_run", "base_skipped")
        if key in kwargs
    }
    return _play(
        _side(candidate_ids, **candidate_kwargs),
        _side(base_ids, **base_kwargs),
        mode="regressed",
        **kwargs,
    )


def _replay(failing=(), **kwargs) -> BuildVerifyOutcome:
    """One re-play of the candidate side: no clean-base comparison."""

    return _play(_side(failing, **kwargs))


def _assert_added_values(
    first: BuildVerifyOutcome, outcome: BuildVerifyOutcome,
) -> None:
    """The rule adds exactly its two documented KPI values, nothing more."""

    assert set(outcome.dev_verify.values) - set(first.dev_verify.values) == {
        baseline_preflight.ENTRY_REPLAY_PLAYS_VALUE,
        baseline_preflight.ENTRY_REPLAY_TOLERATED_VALUE,
    }


class _EntryCheck:
    """One entry check over two real journaled checkouts, gate calls scripted."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch,
        plays: list[BuildVerifyOutcome],
        *,
        effect: Callable[[int, Path], None] | None = None,
        extra: dict | None = None,
        on_record: Callable[[Path], None] | None = None,
        spec: object = None,
        metadata: dict | None = None,
        listen: bool = False,
    ) -> None:
        self.spec = spec
        self.metadata = dict(metadata or {})
        self.listings: list[dict] | None = [] if listen else None
        self.candidate = tmp_path / "candidate"
        self.baseline = tmp_path / "baseline"
        _init_checkout(self.candidate, label="candidate")
        _init_checkout(self.baseline, label="baseline")
        self.image = {
            workspace: _preflight_checkout_image(workspace)
            for workspace in (self.candidate, self.baseline)
        }
        self.plays = list(plays)
        self.effect = effect
        self.extra = dict(extra or {})
        self.on_record = on_record
        self.calls: list[dict] = []
        self.receipts: list = []
        self.records: list[dict] = []
        self._tmp_path = tmp_path
        monkeypatch.setattr(_build_verify, "build_and_verify", self._gate)

    def reimage(self) -> None:
        """Take the checkouts' image again after a test prepared them."""

        self.image = {
            workspace: _preflight_checkout_image(workspace)
            for workspace in (self.candidate, self.baseline)
        }

    def _record(self, record: dict) -> None:
        self.records.append(record)
        if self.on_record is not None:
            self.on_record(self.candidate)

    def _gate(self, *_args, **kwargs) -> BuildVerifyOutcome:
        self.calls.append(copy.deepcopy(kwargs))
        if self.effect is not None:
            self.effect(len(self.calls), self.candidate)
        return self.plays[len(self.calls) - 1]

    def run(self) -> BuildVerifyOutcome:
        return baseline_preflight.run_development_verifier_preflight(
            spec=self.spec,
            candidate_workspace=self.candidate,
            baseline_workspace=self.baseline,
            log_dir=self._tmp_path / "logs",
            journal_root=(
                self._tmp_path / "task-corpus" / "runs" / "attempt"
                / "final_gate_mutations"
            ),
            extra_parameters={
                "deepswe_metadata": {
                    "language": "python",
                    "container_id": "candidate-container",
                    **_IDENTITY,
                    **self.metadata,
                },
                **self.extra,
            },
            restoration_callback=self.receipts.append,
            entry_replay_callback=self._record,
            **(
                {"clean_listing_callback": self.listings.append}
                if self.listings is not None
                else {}
            ),
        )

    def assert_restored(self) -> None:
        for workspace, image in self.image.items():
            assert _preflight_checkout_image(workspace) == image
        assert len(self.receipts) == 1

    @property
    def record(self) -> dict:
        assert len(self.records) == 1
        return self.records[0]


# ---------- when the plays agree nothing changes ----------


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(_play(_side(), _side(), mode="baseline_match"), id="green"),
        pytest.param(
            _play(
                _side([_A]),
                _side([_A]),
                mode="preexisting_only",
                values={"returncode": 0.0},
            ),
            id="same_red",
        ),
    ],
)
def test_agreeing_plays_cost_no_replay(tmp_path, monkeypatch, first):
    if first.dev_verify.values["returncode"] == 0.0:
        first = BuildVerifyOutcome(
            "success", None, None,
            RunnerResult(**{
                **first.dev_verify.__dict__,
                "returncode": 0,
            }),
        )
    check = _EntryCheck(tmp_path, monkeypatch, [first])

    outcome = check.run()

    assert outcome is first
    assert len(check.calls) == 1
    assert check.records == []
    check.assert_restored()


def test_base_red_candidate_green_passes_as_today_without_replay(
    tmp_path, monkeypatch,
):
    # The other way round alone: the comparison already passes it.
    first = _play(_side(), _side([_A]), mode="baseline_match")
    check = _EntryCheck(tmp_path, monkeypatch, [first])

    outcome = check.run()

    assert outcome is first
    assert outcome.classification == "success"
    assert len(check.calls) == 1
    assert check.records == []


# ---------- a now-and-then id is tolerated and recorded ----------


def test_now_and_then_id_is_replayed_tolerated_and_recorded(
    tmp_path, monkeypatch,
):
    first = _red_entry([_A])
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [first, _replay([_A]), _replay()],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 3
    values = outcome.dev_verify.values
    assert values[baseline_preflight.ENTRY_REPLAY_PLAYS_VALUE] == 2.0
    assert values[baseline_preflight.ENTRY_REPLAY_TOLERATED_VALUE] == 1.0
    _assert_added_values(first, outcome)
    record = check.record
    assert record["schema"] == baseline_preflight.ENTRY_REPLAY_SCHEMA
    assert (record["status"], record["reason"]) == ("tolerated", "seen_passing")
    assert record["ids"] == [_A]
    assert record["seen_passing"] == [_A]
    assert record["green_replays"] == 1
    assert (record["max_ids"], record["max_replays"]) == (_K, _N)
    assert record["first_play"]["candidate"] == {
        "result": "red", "tests_run": 8, "failing_ids": [_A],
    }
    assert record["first_play"]["baseline"] == {
        "result": "green", "tests_run": 8, "failing_ids": [],
    }
    assert [
        (play["index"], play["result"], play["failing_ids"])
        for play in record["replays"]
    ] == [(1, "red", [_A]), (2, "green", [])]
    assert all(
        isinstance(play["seconds"], float) for play in record["replays"]
    )
    # The re-plays are clean probes of the candidate side only: without the
    # clean-base identity the runner neither plays the base nor touches its
    # cache.  The first call is made exactly as before.
    first_metadata = check.calls[0]["extra_parameters"]["deepswe_metadata"]
    assert {key: first_metadata[key] for key in _IDENTITY} == _IDENTITY
    for call in check.calls[1:]:
        metadata = call["extra_parameters"]["deepswe_metadata"]
        assert not set(_IDENTITY) & set(metadata)
        assert metadata["dev_verify_clean_probe"] is True
        assert call["gate"] == "dev_verify"
        assert call["slice_id"] == "__preflight__"
        assert 0.0 < call["verify_timeout"] <= (
            _build_verify.DEFAULT_VERIFY_TIMEOUT_S
        )
    assert "verify_timeout" not in check.calls[0]
    check.assert_restored()


def test_tolerated_outcome_without_a_record_sink(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path, monkeypatch, [_red_entry([_A]), _replay()],
    )
    check.records = None  # type: ignore[assignment]

    outcome = baseline_preflight.run_development_verifier_preflight(
        spec=None,
        candidate_workspace=check.candidate,
        baseline_workspace=check.baseline,
        log_dir=tmp_path / "logs",
        journal_root=tmp_path / "corpus" / "runs" / "a" / "final_gate_mutations",
        extra_parameters={
            "deepswe_metadata": {
                "language": "python",
                "container_id": "candidate-container",
                **_IDENTITY,
            },
        },
        restoration_callback=check.receipts.append,
    )

    assert outcome.classification == "success"
    assert len(check.calls) == 2
    check.assert_restored()


# ---------- every other case refuses as today ----------


def _assert_refused(
    check: _EntryCheck,
    outcome: BuildVerifyOutcome,
    *,
    calls: int,
    reason: str | None,
) -> None:
    assert outcome.classification == "dev_verify_failed"
    assert outcome.dev_verify.returncode == 1
    assert len(check.calls) == calls
    if reason is None:
        assert check.records == []
    else:
        assert (check.record["status"], check.record["reason"]) == (
            "refused", reason,
        )
        values = outcome.dev_verify.values
        assert values[baseline_preflight.ENTRY_REPLAY_TOLERATED_VALUE] == 0.0
        assert values[baseline_preflight.ENTRY_REPLAY_PLAYS_VALUE] == calls - 1
    check.assert_restored()


def test_an_id_that_never_passes_refuses_after_the_bound(
    tmp_path, monkeypatch,
):
    first = _red_entry([_A])
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [first, *[_replay([_A]) for _ in range(_N + 1)]],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1 + _N, reason="not_seen_passing")
    assert check.record["seen_passing"] == []
    _assert_added_values(first, outcome)


def test_more_than_k_differing_ids_refuse_without_replay(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path, monkeypatch, [_red_entry([_A, _B, _C, _D]), _replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="too_many_ids")


def test_k_differing_ids_are_replayed(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _red_entry([_A, _B, _C]),
            _replay([_B]),
            _replay([_A, _C]),
            _replay(),
        ],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["ids"] == sorted([_A, _B, _C])
    assert check.record["green_replays"] == 1
    assert len(check.calls) == 4


def test_unequal_tests_run_refuses_without_replay(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A], tests_run=9, base_tests_run=8), _replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="tests_run_differs")


def test_another_count_difference_refuses_without_replay(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A], base_skipped=1), _replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="other_difference")


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(
            _play(_side([_A], complete=False), _side(), mode="regressed"),
            id="incomplete_candidate",
        ),
        pytest.param(
            _play(_side([_A]), _side(complete=False), mode="regressed"),
            id="incomplete_base",
        ),
        pytest.param(
            _play(_side([_A]), _side([_B]), mode="regressed", worsened=1),
            id="worsened",
        ),
        pytest.param(
            _play(
                _side([_A]), _side(), mode="regressed",
                values={"dev_verify_infrastructure_unavailable": 1.0},
            ),
            id="unavailable",
        ),
        pytest.param(_play(_side([_A]), None), id="no_base"),
        pytest.param(
            _play(_side([_A]), _side(), mode="regressed", runner="other.runner"),
            id="untrusted_runner",
        ),
        pytest.param(
            BuildVerifyOutcome("dev_verify_failed", None, None, None),
            id="no_runner",
        ),
    ],
)
def test_an_invalid_or_incomplete_first_play_refuses_as_today(
    tmp_path, monkeypatch, first,
):
    check = _EntryCheck(tmp_path, monkeypatch, [first, _replay()])

    outcome = check.run()

    assert outcome is first
    assert len(check.calls) == 1
    assert check.records == []
    check.assert_restored()


@pytest.mark.parametrize(
    ("replay", "reason"),
    [
        pytest.param(_replay(tests_run=7), "invalid_play", id="tests_run"),
        pytest.param(_replay(parser="unittest"), "invalid_play", id="parser"),
        pytest.param(_replay(skipped=1), "invalid_play", id="other_count"),
        pytest.param(_replay(complete=False), "invalid_play", id="incomplete"),
        pytest.param(
            _play(_side(), _side(), mode="baseline_match"),
            "invalid_play",
            id="compared_with_a_base",
        ),
        pytest.param(
            _play(_side(), _side()),
            "invalid_play",
            id="base_side_without_mode",
        ),
        pytest.param(
            _play(
                _side(), values={"dev_verify_clean_probe_unavailable": 1.0},
            ),
            "invalid_play",
            id="unavailable",
        ),
        pytest.param(
            BuildVerifyOutcome(
                "dev_verify_failed", None, None,
                RunnerResult(
                    role="dev_verify", runner=_RUNNER, returncode=124,
                    values={"returncode": 124.0}, raw_output=b"{}",
                    stderr=b"", duration_s=1.0,
                ),
            ),
            "deadline",
            id="timed_out",
        ),
    ],
)
def test_an_invalid_replay_refuses(tmp_path, monkeypatch, replay, reason):
    check = _EntryCheck(
        tmp_path, monkeypatch, [_red_entry([_A]), replay, _replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=2, reason=reason)
    assert check.record["replays"][0]["result"] == "invalid"


def test_a_replay_that_raises_refuses(tmp_path, monkeypatch):
    check = _EntryCheck(tmp_path, monkeypatch, [_red_entry([_A])])

    outcome = check.run()

    _assert_refused(check, outcome, calls=2, reason="replay_raised")


def _fake_clock(monkeypatch, step: float) -> None:
    """Each reading of the preflight's clock advances it by ``step``."""

    now = [0.0]

    def monotonic() -> float:
        now[0] += step
        return now[0]

    monkeypatch.setattr(
        baseline_preflight,
        "time",
        SimpleNamespace(monotonic=monotonic),
    )


def test_the_deadline_refuses(tmp_path, monkeypatch):
    # Each play takes a quarter of the window: no re-play fits twice that
    # plus the margin in what is left after the first call.
    _fake_clock(monkeypatch, _build_verify.DEFAULT_VERIFY_TIMEOUT_S / 4)
    check = _EntryCheck(
        tmp_path, monkeypatch, [_red_entry([_A]), _replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="deadline")


def test_replays_stop_at_the_deadline(tmp_path, monkeypatch):
    _fake_clock(monkeypatch, _build_verify.DEFAULT_VERIFY_TIMEOUT_S / 40)
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), *[_replay([_A]) for _ in range(_N)]],
    )

    outcome = check.run()

    assert outcome.classification == "dev_verify_failed"
    assert check.record["reason"] == "deadline"
    assert 1 < len(check.calls) < 1 + _N


# ---------- a new red id in a re-play is counted and must pass ----------


def test_a_new_red_id_in_a_replay_joins_the_ids_and_must_pass(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay([_B]), _replay()],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["ids"] == sorted([_A, _B])
    assert check.record["seen_passing"] == sorted([_A, _B])
    assert check.record["green_replays"] == 1
    assert len(check.calls) == 3


def test_a_new_red_id_that_never_passes_refuses(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), *[_replay([_B]) for _ in range(_N)]],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1 + _N, reason="not_seen_passing")
    assert check.record["ids"] == sorted([_A, _B])
    assert check.record["seen_passing"] == [_A]


def test_new_red_ids_beyond_k_refuse(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A, _B]), _replay([_C, _D]), _replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=2, reason="too_many_ids")


# ---------- one re-play must be entirely green ----------


@pytest.mark.parametrize(
    "cycle",
    [
        pytest.param([_P2, _P1], id="two_values"),
        pytest.param([_P2, _P3, _P1], id="three_values"),
    ],
)
def test_an_id_alternating_between_values_never_green_refuses(
    tmp_path, monkeypatch, cycle,
):
    # Each value is missing from some re-play's failing list, but the suite
    # is red on every play: never a pass.
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _red_entry([_P1]),
            *[_replay([cycle[index % len(cycle)]]) for index in range(_N + 1)],
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1 + _N, reason="no_green_replay")
    assert check.record["ids"] == sorted({_P1, *cycle})
    assert check.record["seen_passing"] == check.record["ids"]
    assert check.record["green_replays"] == 0
    assert all(play["result"] == "red" for play in check.record["replays"])


def test_ids_seen_passing_on_different_replays_without_a_green_one_refuse(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _red_entry([_A, _B]),
            *[_replay([(_A, _B)[index % 2]]) for index in range(_N + 1)],
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1 + _N, reason="no_green_replay")
    assert check.record["seen_passing"] == sorted([_A, _B])
    assert check.record["green_replays"] == 0


def test_a_later_green_replay_passes(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay([_A]), _replay([_A]), _replay(), _replay()],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 4
    assert check.record["green_replays"] == 1
    assert [play["result"] for play in check.record["replays"]] == [
        "red", "red", "green",
    ]


def test_a_green_replay_after_new_red_ids_still_obeys_k(tmp_path, monkeypatch):
    # The ids are all seen passing after the third re-play, with no green
    # one; the fourth brings a fourth id, which refuses on K before the
    # green fifth.
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _red_entry([_A]),
            _replay([_B]),
            _replay([_C]),
            _replay([_A]),
            _replay([_D]),
            _replay(),
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=5, reason="too_many_ids")
    assert check.record["green_replays"] == 0


def test_without_a_green_replay_the_deadline_refuses(tmp_path, monkeypatch):
    _fake_clock(monkeypatch, _build_verify.DEFAULT_VERIFY_TIMEOUT_S / 40)
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _red_entry([_A, _B]),
            *[_replay([(_B, _A)[index % 2]]) for index in range(_N)],
        ],
    )

    outcome = check.run()

    assert outcome.classification == "dev_verify_failed"
    assert check.record["reason"] == "no_green_replay"
    assert check.record["green_replays"] == 0
    assert 3 <= len(check.calls) < 1 + _N


@pytest.mark.parametrize(
    ("plays", "late_proof", "reason"),
    [
        pytest.param(
            [_red_entry([_A]), _replay()], 1, "deadline", id="ids_pending",
        ),
        pytest.param(
            [_red_entry([_A, _B]), _replay([_B]), _replay([_A]), _replay()],
            3,
            "no_green_replay",
            id="none_pending",
        ),
    ],
)
def test_the_window_running_out_during_the_proof_refuses(
    tmp_path, monkeypatch, plays, late_proof, reason,
):
    # The clock advances one second per reading, and the window's whole
    # length during the proof numbered ``late_proof``: the time check before
    # that proof passes, the one after it does not, and no play follows.
    now = [0.0]

    def monotonic() -> float:
        now[0] += 1.0
        return now[0]

    monkeypatch.setattr(
        baseline_preflight, "time", SimpleNamespace(monotonic=monotonic),
    )
    real_reprove = baseline_preflight._entry_replay_reprove
    proofs: list[bool] = []

    def _reprove(*args, **kwargs) -> bool:
        proved = real_reprove(*args, **kwargs)
        proofs.append(proved)
        if len(proofs) == late_proof:
            now[0] += _build_verify.DEFAULT_VERIFY_TIMEOUT_S
        return proved

    monkeypatch.setattr(baseline_preflight, "_entry_replay_reprove", _reprove)
    check = _EntryCheck(tmp_path, monkeypatch, plays)

    outcome = check.run()

    assert proofs == [True] * late_proof
    _assert_refused(check, outcome, calls=late_proof, reason=reason)
    assert check.record["green_replays"] == 0


# ---------- checks the rule does not read ----------


def _plan_spec(settings: tuple[str, ...]) -> SimpleNamespace:
    # The gate injects the accepted plan's build settings from this attribute
    # of the spec it is given (the entry check passes its own spec through).
    return SimpleNamespace(
        version=1, tier_dag=SimpleNamespace(build_settings=settings),
    )


def test_an_accepted_plans_build_settings_keep_the_rule_out(
    tmp_path, monkeypatch,
):
    first = _red_entry([_A])
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [first, _replay()],
        spec=_plan_spec(("made-up-setting",)),
    )

    outcome = check.run()

    assert outcome is first
    _assert_refused(check, outcome, calls=1, reason=None)


def test_a_plan_without_build_settings_leaves_the_rule_acting(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay()],
        spec=_plan_spec(()),
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 2
    assert check.record["reason"] == "seen_passing"


def _getattr_chains(function: Callable) -> set[tuple[str, ...]]:
    """The attribute chains a function reads through nested ``getattr``.

    A local name bound to a ``getattr`` result carries its chain on.
    """

    tree = ast.parse(inspect.getsource(function))
    bound: dict[str, tuple[str, ...]] = {}

    def _chain(node: ast.AST) -> tuple[str, ...] | None:
        if isinstance(node, ast.Name):
            return bound.get(node.id, ())
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            inner = _chain(node.args[0])
            return None if inner is None else (*inner, node.args[1].value)
        return None

    chains: set[tuple[str, ...]] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            chain = _chain(node.value)
            if chain:
                bound[node.targets[0].id] = chain
        chain = _chain(node) if isinstance(node, ast.Call) else None
        if chain:
            chains.add(chain)
    return chains


def test_the_guard_reads_the_attribute_the_gate_reads():
    # The guard tests above use a stand-in spec; this ties the guard's
    # attribute to the one the gate reads before it adds the settings.
    read = ("tier_dag", "build_settings")
    guard = baseline_preflight._replay_unchanged_candidate
    gate = _build_verify._admitted_plan_build_settings
    assert read in _getattr_chains(guard)
    assert read in _getattr_chains(gate)


# ---------- the mirror case ----------


# The other way round alone (base red, candidate green) passes as today:
# test_base_red_candidate_green_passes_as_today_without_replay.  A clean base
# red on failures of its own is re-played too: the differing ids are the
# candidate's failures the clean base did not fail.


@pytest.mark.parametrize(
    ("candidate_ids", "base_ids"),
    [
        pytest.param([_A], [_C], id="disjoint_reds"),
        pytest.param([_A, _C], [_C], id="base_red_kept_and_one_more"),
    ],
)
def test_a_red_clean_base_is_replayed_on_the_ids_it_did_not_fail(
    tmp_path, monkeypatch, candidate_ids, base_ids,
):
    first = _red_entry(candidate_ids, base_ids)
    check = _EntryCheck(tmp_path, monkeypatch, [first, _replay()])

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 2
    record = check.record
    assert (record["status"], record["reason"]) == ("tolerated", "seen_passing")
    assert record["ids"] == [_A]
    assert (record["units"], record["max_raw_ids"]) == (1, 10)
    assert record["leftover_plays"] == 0
    assert record["green_replays"] == 1
    _assert_added_values(first, outcome)
    check.assert_restored()


# ---------- the checkout between plays ----------


def test_what_a_play_creates_is_removed_and_proved_between_plays(
    tmp_path, monkeypatch,
):
    seen_before_play: list[tuple[bool, bool]] = []

    def _creates(call: int, candidate: Path) -> None:
        seen_before_play.append((
            (candidate / "gate-report").exists(),
            (candidate / "pkg" / "build").exists(),
        ))
        (candidate / "gate-report").mkdir()
        (candidate / "gate-report" / "index.html").write_text(str(call))
        (candidate / "pkg" / "build").mkdir()
        (candidate / "pkg" / "build" / "out.txt").write_text(str(call))

    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay([_A]), _replay()],
        effect=_creates,
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert seen_before_play == [(False, False)] * 3
    check.assert_restored()
    assert check.receipts[0].workspaces[0].gate_created_paths == (
        "gate-report",
        "pkg/build",
    )


@pytest.mark.parametrize("change", ["tracked", "inherited_untracked"])
def test_a_play_that_changes_the_checkout_refuses(
    tmp_path, monkeypatch, change,
):
    def _changes(call: int, candidate: Path) -> None:
        if call != 1:
            return
        name = "tracked.txt" if change == "tracked" else (
            "inherited-untracked.txt"
        )
        (candidate / name).write_text("changed by a play\n")

    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay()],
        effect=_changes,
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="workspace_unproven")


def test_a_play_that_removes_an_ignored_directory_refuses(
    tmp_path, monkeypatch,
):
    # Git's status does not show ignored content and the cleaning cannot put
    # back what a play removed: only the residue listing sees it.
    kept = Path("pkg") / "build" / "keep.bin"

    def _put_back(candidate: Path) -> None:
        (candidate / kept).parent.mkdir(exist_ok=True)
        (candidate / kept).write_bytes(b"kept")

    def _removes(call: int, candidate: Path) -> None:
        if call == 1:
            shutil.rmtree(candidate / kept.parent)

    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay()],
        effect=_removes,
        on_record=_put_back,
    )
    _put_back(check.candidate)
    check.reimage()

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="workspace_unproven")


def _nested_origin(root: Path) -> Path:
    origin = root / "nested-origin"
    origin.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=origin, check=True)
    (origin / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (origin / "lib.txt").write_text("nested\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=origin, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Crucible Test",
            "-c",
            "user.email=crucible@example.invalid",
            "commit",
            "-qm",
            "nested baseline",
        ],
        cwd=origin,
        check=True,
    )
    return origin


def test_a_play_that_leaves_a_file_in_a_submodule_refuses(
    tmp_path, monkeypatch,
):
    # An ignored file inside an initialized submodule: the superproject's
    # status and listing do not show it, and the cleaning does not enter the
    # submodule.  It is removed when the record is written, before the
    # restore, which would otherwise fail on it.
    residue = Path("existing") / "nested" / "out.log"

    def _leaves(call: int, candidate: Path) -> None:
        if call == 1:
            (candidate / residue).write_text("left by a play\n")

    def _remove(candidate: Path) -> None:
        (candidate / residue).unlink(missing_ok=True)

    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_A]), _replay()],
        effect=_leaves,
        on_record=_remove,
    )
    _add_preflight_submodule(check.candidate, origin=_nested_origin(tmp_path))
    check.reimage()

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="workspace_unproven")


def test_without_the_residue_listing_no_replay_is_made(tmp_path, monkeypatch):
    check = _EntryCheck(
        tmp_path, monkeypatch, [_red_entry([_A]), _replay()],
    )
    records: list[dict] = []

    outcome = baseline_preflight.run_development_verifier_preflight(
        spec=None,
        candidate_workspace=check.candidate,
        baseline_workspace=check.baseline,
        log_dir=tmp_path / "logs",
        journal_root=tmp_path / "corpus" / "runs" / "a" / "final_gate_mutations",
        extra_parameters={
            "deepswe_metadata": {
                "language": "python",
                "container_id": "candidate-container",
                **_IDENTITY,
            },
        },
        entry_replay_callback=records.append,
    )

    assert outcome.classification == "dev_verify_failed"
    assert len(check.calls) == 1
    assert records[0]["reason"] == "workspace_unproven"


# ---------- the runner's record of a clean-probe play ----------


_PYTEST_GREEN = "3 passed in 0.10s\n"


def _pytest_red(*ids: str) -> str:
    lines = ["================ short test summary info ================"]
    lines.extend(f"FAILED {test_id} - AssertionError: window" for test_id in ids)
    lines.append(
        f"================ {len(ids)} failed, {3 - len(ids)} passed "
        "in 0.10s ================"
    )
    return "\n".join(lines) + "\n"


def _runner_parameters(*, clean_probe: bool = True, identity: bool = True):
    metadata = {"language": "python", "container_id": "candidate-container"}
    if identity:
        metadata.update(_IDENTITY)
    if clean_probe:
        metadata["dev_verify_clean_probe"] = True
    return {"role": "dev_verify", "deepswe_metadata": metadata}


def _run_runner(parameters: dict) -> tuple[int, dict]:
    stdout = io.StringIO()
    rc = dv.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    return rc, json.loads(stdout.getvalue())


class _Containers:
    """Fake contained execution: scripted candidate plays, one base output."""

    def __init__(self, monkeypatch, candidate_outputs, base_output) -> None:
        self.candidate_outputs = list(candidate_outputs)
        self.base_output = base_output
        self.execs: list[str] = []
        monkeypatch.setattr(dv, "_run_docker_exec", self._exec)
        monkeypatch.setattr(
            dv,
            "_probe_clean_baseline_container",
            lambda _baseline, **_kwargs: "",
        )

    def _exec(self, container_id, _command, **_kwargs):
        self.execs.append(container_id)
        if container_id == "baseline-container":
            output = self.base_output
        else:
            output = self.candidate_outputs.pop(0)
        return (0 if " failed" not in output else 1), output, ""


def test_runner_records_both_sides_of_a_clean_probe_play(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    _Containers(monkeypatch, [_pytest_red(_A)], _PYTEST_GREEN)

    rc, payload = _run_runner(_runner_parameters())

    assert rc == 1
    record = payload[dv.CLEAN_PROBE_PLAY_KEY]
    assert record["schema"] == dv.CLEAN_PROBE_PLAY_SCHEMA
    assert record["process_returncode"] == 1
    assert record["comparison_mode"] == "regressed"
    assert record["candidate"]["failing_ids"] == [_A]
    assert record["candidate"]["tests_run"] == 3
    assert record["baseline"]["failing_ids"] == []
    assert record["baseline"]["tests_run"] == 3
    result = RunnerResult(
        role="dev_verify", runner=_RUNNER, returncode=rc,
        values=payload["values"], raw_output=json.dumps(payload).encode(),
        stderr=b"", duration_s=1.0,
    )
    candidate, base, mode = baseline_preflight._entry_play(result)
    assert (candidate.failing, base.failing, mode) == (
        frozenset({_A}), frozenset(), "regressed",
    )


def test_runner_records_no_side_beyond_its_id_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    long_id = "tests/test_long.py::test_" + "x" * 400
    _Containers(monkeypatch, [_pytest_red(long_id)], _PYTEST_GREEN)

    _rc, payload = _run_runner(_runner_parameters())

    assert payload[dv.CLEAN_PROBE_PLAY_KEY]["candidate"]["failing_ids"] is None


def test_an_ordinary_gate_play_carries_no_record(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    _Containers(monkeypatch, [_pytest_red(_A)], _PYTEST_GREEN)

    _rc, payload = _run_runner(_runner_parameters(clean_probe=False))

    assert dv.CLEAN_PROBE_PLAY_KEY not in payload


def _cache_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _through_the_runner(containers: _Containers):
    """``build_and_verify`` as the real runner answers it."""

    def _gate(*_args, **kwargs) -> BuildVerifyOutcome:
        parameters = {"role": "dev_verify", **kwargs["extra_parameters"]}
        rc, payload = _run_runner(parameters)
        values = payload["values"]
        classification = (
            "success" if rc == 0
            else "dev_verify_unavailable"
            if values.get("dev_verify_infrastructure_unavailable") == 1.0
            else "dev_verify_failed"
        )
        return BuildVerifyOutcome(
            classification, None, None,
            RunnerResult(
                role="dev_verify", runner=_RUNNER, returncode=rc,
                values=values, raw_output=json.dumps(payload).encode(),
                stderr=b"", duration_s=1.0,
            ),
        )

    return _gate


def test_a_tolerated_entry_check_leaves_the_base_cache_byte_identical(
    tmp_path, monkeypatch,
):
    cache = tmp_path / "base-cache"
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(cache))
    # The clean base of this commit was played before: the first call reads
    # it from the cache, as a second task on the same image would.
    containers = _Containers(monkeypatch, [_PYTEST_GREEN], _PYTEST_GREEN)
    rc, _payload = _run_runner(_runner_parameters())
    assert rc == 0 and containers.execs == ["candidate-container", "baseline-container"]
    before = _cache_bytes(cache)
    assert before

    containers.candidate_outputs = [
        _pytest_red(_A), _pytest_red(_A), _PYTEST_GREEN,
    ]
    containers.execs = []
    check = _EntryCheck(tmp_path / "entry", monkeypatch, [])
    monkeypatch.setattr(
        _build_verify, "build_and_verify", _through_the_runner(containers),
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["status"] == "tolerated"
    assert containers.execs == ["candidate-container"] * 3
    assert _cache_bytes(cache) == before
    check.assert_restored()


def test_through_the_runner_an_id_that_never_passes_refuses(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path / "c"))
    containers = _Containers(
        monkeypatch, [_pytest_red(_A)] * (1 + _N), _PYTEST_GREEN,
    )
    check = _EntryCheck(tmp_path / "entry", monkeypatch, [])
    monkeypatch.setattr(
        _build_verify, "build_and_verify", _through_the_runner(containers),
    )

    outcome = check.run()

    assert outcome.classification == "dev_verify_failed"
    assert check.record["reason"] == "not_seen_passing"
    assert containers.execs.count("baseline-container") == 1
    assert containers.execs.count("candidate-container") == 1 + _N


# ---------- both paths reach the rule; nothing reaches a later gate ----------


def _tolerating_preflight(seen: dict):
    """The real rule over a scripted one-sided red, as the seam calls it."""

    def _preflight(**kwargs):
        seen["preflight"] = copy.deepcopy(kwargs["extra_parameters"])
        plays = iter([_replay([_A]), _replay()])
        return baseline_preflight._replay_unchanged_candidate(
            _red_entry([_A]),
            spec=kwargs["spec"],
            first_seconds=1.0,
            play=lambda _timeout: next(plays),
            reprove=lambda: True,
            clock=lambda: 0.0,
            started=0.0,
            window=_build_verify.DEFAULT_VERIFY_TIMEOUT_S,
            record_sink=kwargs["entry_replay_callback"],
        )

    return _preflight


def _green_preflight(seen: dict):
    def _preflight(**kwargs):
        seen["preflight"] = copy.deepcopy(kwargs["extra_parameters"])
        return _play(_side(), _side(), mode="baseline_match")

    return _preflight


def _run_task(
    tmp_path: Path, monkeypatch, preflight, *, single_call: bool, seam=None,
):
    from crucible.common.cost import CostAccumulator

    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest = _build_corpus(tmp_path)
    argv = ["--spec", str(tmp_path / "s"), "--dataset", str(manifest)]
    if single_call:
        argv += [
            "--implement", "--single-call",
            "--budget-usd-per-instance", "1",
            "--lifecycle-out", str(tmp_path / "lifecycle.jsonl"),
        ]
    else:
        argv += ["--implement", "--planner-count", "1"]
    ns = wf._parse_args(argv)
    inst = wf._load_and_filter(ns)[0]
    _patch_container_lifecycle(monkeypatch, tmp_path, {})
    # The real seam, which the lifecycle double replaces, over a double of
    # the extracted preflight.
    monkeypatch.setattr(wf, "_run_dev_verify_preflight", _REAL_SEAM)
    seen: dict[str, object] = {}

    def _architect(**kwargs):
        seen["next_phase"] = copy.deepcopy(kwargs["extra_parameters"])
        return 0

    def _single_call(**kwargs):
        seen["next_phase"] = "single_call"
        return None

    monkeypatch.setattr(
        wf,
        "run_development_verifier_preflight",
        (seam or _seam)(preflight(seen)),
    )
    monkeypatch.setattr("crucible.workflows.architect.run_architect", _architect)
    monkeypatch.setattr(wf, "_run_single_call_authoring", _single_call)
    summary = wf._run_task_cascade(
        inst,
        args=ns,
        run_dir=_prepare_parent_run(tmp_path / "s" / "runs" / "entry"),
        cost=CostAccumulator(),
    )
    return summary, seen


def _seam(preflight):
    """Map the seam's keywords onto the preflight double."""

    def _call(*, spec, extra_parameters, entry_replay_callback, **_kwargs):
        return preflight(
            spec=spec,
            extra_parameters=extra_parameters,
            entry_replay_callback=entry_replay_callback,
        )

    return _call


@pytest.mark.parametrize("single_call", [False, True])
def test_both_paths_reach_the_rule_and_hand_nothing_on(
    tmp_path, monkeypatch, single_call,
):
    summary, seen = _run_task(
        tmp_path / "replayed",
        monkeypatch,
        _tolerating_preflight,
        single_call=single_call,
    )

    record = summary["dev_verify_preflight"][
        baseline_preflight.ENTRY_REPLAY_SUMMARY_KEY
    ]
    assert record["status"] == "tolerated"
    assert record["ids"] == [_A]
    assert summary["dev_verify_preflight"]["classification"] == "success"
    assert summary.get("failure_phase") != "dev_verify_preflight"
    assert "next_phase" in seen
    if single_call:
        assert seen["next_phase"] == "single_call"
        return
    # What the next phase receives is exactly what a green entry check hands
    # on, and no recorded id is in it.
    green_summary, green_seen = _run_task(
        tmp_path / "green",
        monkeypatch,
        _green_preflight,
        single_call=False,
    )
    assert baseline_preflight.ENTRY_REPLAY_SUMMARY_KEY not in (
        green_summary["dev_verify_preflight"]
    )
    replayed = json.dumps(seen["next_phase"], sort_keys=True)
    green = json.dumps(green_seen["next_phase"], sort_keys=True)
    assert replayed.replace(str(tmp_path / "replayed"), "<root>") == (
        green.replace(str(tmp_path / "green"), "<root>")
    )
    assert _A not in replayed


def test_the_run_summary_counts_tolerated_entry_checks(tmp_path: Path):
    from crucible.common.cost import CostAccumulator

    manifest = _build_corpus(tmp_path)
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--planner-count", "1",
    ])

    def _task(index: int, status: str | None) -> dict:
        preflight = {} if status is None else {
            baseline_preflight.ENTRY_REPLAY_SUMMARY_KEY: {"status": status},
        }
        return {
            "task_id": f"t{index}",
            "ext_id": f"e{index}",
            "status": "cascade_error",
            "dev_verify_preflight": preflight,
        }

    tasks = [
        _task(1, "tolerated"),
        _task(2, "refused"),
        _task(3, None),
        _task(4, "tolerated"),
        {"task_id": "t5", "ext_id": "e5", "status": "cascade_error"},
    ]
    corpus = wf._open_or_create_corpus(ns.spec)
    with wf.open_run_with_capture(corpus, "deepswe") as handle:
        out = wf._emit_summary(
            handle=handle,
            args=ns,
            task_summaries=tasks,
            cost=CostAccumulator(),
            status="tasks_failed",
            halt_reason=None,
            tasks_selected=5,
            tasks_not_started=0,
        )

    assert json.loads(out.read_text())["tasks_entry_check_tolerated"] == 2


def test_no_later_comparison_or_gate_reads_the_recorded_ids():
    # The record is written to the task summary and counted in the run
    # summary, and read nowhere else: no gate, tier, replay or comparison
    # module names it.  This is a tripwire on names only: a reader that
    # spells the key otherwise or builds it from parts would not trip it.
    root = Path(wf.__file__).resolve().parents[1]
    names = (
        "ENTRY_REPLAY_SUMMARY_KEY",
        "ENTRY_REPLAY_SCHEMA",
        "entry_replay_callback",
        "_replay_unchanged_candidate",
        '"entry_replay"',
        "deepswe-entry-replay",
        "ENTRY_REPLAY_PLAYS_VALUE",
        "ENTRY_REPLAY_TOLERATED_VALUE",
        "dev_verify_entry_replays",
        "dev_verify_entry_replay_tolerated",
        "green_replays",
        "no_green_replay",
        "too_many_units",
        "ENTRY_REPLAY_MAX_RAW_IDS",
        '"leftover_plays"',
    )
    readers: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(("tests/", ".venv/")) or "/.venv/" in relative:
            continue
        text = path.read_text(encoding="utf-8")
        hits = [name for name in names if name in text]
        if hits:
            readers[relative] = hits
    assert set(readers) == {
        "workflows/_deepswe_baseline_preflight.py",
        "workflows/deepswe.py",
    }
    source = (root / "workflows" / "deepswe.py").read_text(encoding="utf-8")
    uses = [
        line.strip()
        for line in source.splitlines()
        if re.search(r"ENTRY_REPLAY_SUMMARY_KEY|entry_replays\b", line)
    ]
    assert uses == [
        "ENTRY_REPLAY_SUMMARY_KEY,",
        "entry_replays: list[dict[str, Any]] = []",
        "entry_replay_callback=entry_replays.append,",
        "{ENTRY_REPLAY_SUMMARY_KEY: entry_replays[-1]}",
        "if entry_replays",
        "s[\"dev_verify_preflight\"].get(ENTRY_REPLAY_SUMMARY_KEY),",
        "and s[\"dev_verify_preflight\"][ENTRY_REPLAY_SUMMARY_KEY].get(",
    ]


# ---------- the clean check's listing of collected test files ----------
#
# Once the entry check has finished (after any re-play), a jest task's clean
# check lists the test files jest collects, once, from the host and outside
# every play.  These tests pin when that happens, what it records, that no
# play and no input of the rule contains it, and which outcomes stop.

_LISTED_STDOUT = (
    "/app/__tests__/b.test.ts\n"
    "/app/__tests__/a.test.ts\n"
    "a warning line\n"
    "/opt/elsewhere/c.test.ts\n"
    "\x1b[2m/app/src/c.test.ts\x1b[22m\n"
)
_LISTED_PATHS = ["__tests__/a.test.ts", "__tests__/b.test.ts", "src/c.test.ts"]
_JEST_METADATA = {"language": "typescript"}


def _jside(failing=(), **kwargs) -> dict:
    return _side(failing, parser="jest", **kwargs)


def _jest_green() -> BuildVerifyOutcome:
    return _play(_jside(), _jside(), mode="baseline_match")


def _jest_red_entry(ids) -> BuildVerifyOutcome:
    return _play(_jside(ids), _jside(), mode="regressed")


def _jest_replay(failing=()) -> BuildVerifyOutcome:
    return _play(_jside(failing))


class _Lister:
    """The listing exec, scripted; each call is recorded with the number of
    gate calls made before it."""

    def __init__(
        self,
        monkeypatch,
        check: _EntryCheck,
        answer: object = (0, _LISTED_STDOUT, ""),
        effect: Callable[[Path], None] | None = None,
    ) -> None:
        self.check = check
        self.answer = answer
        self.effect = effect
        self.execs: list[dict] = []
        monkeypatch.setattr(baseline_preflight, "_run_listing_exec", self._exec)

    def _exec(self, container_id: str, command: str):
        self.execs.append({
            "after_gate_calls": len(self.check.calls),
            "container_id": container_id,
            "command": command,
        })
        if self.effect is not None:
            self.effect(self.check.candidate)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def _listing_check(
    tmp_path, monkeypatch, plays, *, metadata=None, listen=True, **kwargs,
) -> _EntryCheck:
    return _EntryCheck(
        tmp_path,
        monkeypatch,
        plays,
        metadata={**_JEST_METADATA, **(metadata or {})},
        listen=listen,
        **kwargs,
    )


def _one_listing(check: _EntryCheck) -> dict:
    assert check.listings is not None and len(check.listings) == 1
    return check.listings[0]


def _projection(record: dict) -> dict:
    return {
        field: record[field]
        for field in baseline_preflight.CLEAN_LISTING_PLACEMENT_FIELDS
    }


def _placement_reads(record: dict) -> tuple:
    return breach.clean_listed_test_paths(
        {_build_verify.CLEAN_LISTED_TEST_FILES_KEY: _projection(record)}
    )


def test_a_green_jest_entry_check_takes_one_listing_after_its_play(
    tmp_path, monkeypatch,
):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    lister = _Lister(monkeypatch, check)

    outcome = check.run()

    assert outcome is first
    assert len(check.calls) == 1
    assert [item["after_gate_calls"] for item in lister.execs] == [1]
    assert lister.execs[0]["container_id"] == "candidate-container"
    command = lister.execs[0]["command"]
    for part in (
        "cd /app ", "npx --no-install jest", "--listTests", "--no-watchman",
        "--cacheDirectory", "mktemp -d /tmp/",
    ):
        assert part in command
    record = _one_listing(check)
    assert record == {
        "schema_version": baseline_preflight.CLEAN_LISTING_SCHEMA,
        "source": "list_tests",
        "state": "listed",
        "absent_reason": None,
        "returncode": 0,
        "workdir": "",
        "probe_profile": False,
        "paths": _LISTED_PATHS,
        "path_count": 3,
        "paths_truncated": False,
        "listing_seconds": record["listing_seconds"],
        "container_id": "candidate-container",
    }
    assert isinstance(record["listing_seconds"], float)
    paths, state, *_rest = _placement_reads(record)
    assert (paths, state) == (tuple(_LISTED_PATHS), "recorded")
    # The gate call carries nothing of the listing.
    metadata = check.calls[0]["extra_parameters"]["deepswe_metadata"]
    assert _build_verify.CLEAN_LISTED_TEST_FILES_KEY not in metadata
    check.assert_restored()


def _tolerated_plays() -> list[BuildVerifyOutcome]:
    return [_jest_red_entry([_A]), _jest_replay([_A]), _jest_replay()]


def _without_seconds(record: dict) -> dict:
    return {
        **record,
        "first_play": {**record["first_play"], "seconds": None},
        "replays": [{**play, "seconds": None} for play in record["replays"]],
    }


def test_a_replay_never_takes_a_listing(tmp_path, monkeypatch):
    # The listing follows the LAST play, once; no play carries it, and the
    # rule's record, classification and values equal the run without it.
    plain = _listing_check(
        tmp_path / "plain", monkeypatch, _tolerated_plays(), listen=False,
    )
    plain_outcome = plain.run()
    check = _listing_check(tmp_path / "listed", monkeypatch, _tolerated_plays())
    lister = _Lister(monkeypatch, check)

    outcome = check.run()

    assert outcome.classification == plain_outcome.classification == "success"
    assert outcome.dev_verify.values == plain_outcome.dev_verify.values
    assert len(check.calls) == 3
    assert [item["after_gate_calls"] for item in lister.execs] == [3]
    assert _one_listing(check)["state"] == "listed"
    for call in check.calls:
        metadata = call["extra_parameters"]["deepswe_metadata"]
        assert _build_verify.CLEAN_LISTED_TEST_FILES_KEY not in metadata
        assert "listTests" not in json.dumps(call, default=str)
    assert _without_seconds(check.record) == _without_seconds(plain.record)
    check.assert_restored()


def test_through_the_runner_no_play_runs_a_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path / "c"))
    containers = _Containers(
        monkeypatch,
        [_pytest_red(_A), _pytest_red(_A), _PYTEST_GREEN],
        _PYTEST_GREEN,
    )
    commands: list[str] = []
    containers_exec = containers._exec

    def _recording(container_id, command, **kwargs):
        commands.append(command)
        return containers_exec(container_id, command, **kwargs)

    monkeypatch.setattr(dv, "_run_docker_exec", _recording)
    check = _EntryCheck(tmp_path / "entry", monkeypatch, [], listen=True)
    lister = _Lister(monkeypatch, check)
    monkeypatch.setattr(
        _build_verify, "build_and_verify", _through_the_runner(containers),
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["status"] == "tolerated"
    assert commands and not any("listTests" in command for command in commands)
    # A pytest play is not listed at all.
    assert lister.execs == [] and check.listings == []


def _clock(monkeypatch, step: float) -> list[float]:
    now = [0.0]

    def monotonic() -> float:
        now[0] += step
        return now[0]

    monkeypatch.setattr(
        baseline_preflight, "time", SimpleNamespace(monotonic=monotonic),
    )
    return now


@pytest.mark.parametrize(
    ("step", "status"),
    [(1.0, "tolerated"), (_build_verify.DEFAULT_VERIFY_TIMEOUT_S / 4, "refused")],
)
def test_the_listing_time_is_in_no_input_of_the_rule(
    tmp_path, monkeypatch, step, status,
):
    _clock(monkeypatch, step)
    plain = _listing_check(
        tmp_path / "plain", monkeypatch, _tolerated_plays(), listen=False,
    )
    plain.run()
    now = _clock(monkeypatch, step)
    check = _listing_check(tmp_path / "listed", monkeypatch, _tolerated_plays())

    def _slow(_candidate: Path) -> None:
        now[0] += 3000.0

    lister = _Lister(monkeypatch, check, effect=_slow)

    outcome = check.run()

    assert check.record == plain.record
    assert check.record["status"] == status
    if status == "tolerated":
        assert outcome.classification == "success"
        assert len(lister.execs) == 1
        assert _one_listing(check)["listing_seconds"] >= 3000.0
    else:
        assert outcome.classification == "dev_verify_failed"
        assert lister.execs == [] and check.listings == []


def test_a_listing_that_leaves_the_container_unusable_is_recorded(
    tmp_path, monkeypatch,
):
    plain = _listing_check(
        tmp_path / "plain", monkeypatch, _tolerated_plays(), listen=False,
    )
    plain.run()
    check = _listing_check(tmp_path / "listed", monkeypatch, _tolerated_plays())
    _Lister(
        monkeypatch, check,
        answer=(container_exec.CONTAINMENT_UNUSABLE_RC, "", "quarantined"),
    )

    outcome = check.run()

    record = _one_listing(check)
    assert (record["state"], record["absent_reason"], record["returncode"]) == (
        "absent", "container_unusable", container_exec.CONTAINMENT_UNUSABLE_RC,
    )
    assert record["absent_reason"] in baseline_preflight.CLEAN_LISTING_STOP_REASONS
    assert outcome.classification == "success"
    assert _without_seconds(check.record) == _without_seconds(plain.record)
    check.assert_restored()


@pytest.mark.parametrize(
    "plays",
    [
        pytest.param(
            [_jest_red_entry([_A]), *[_jest_replay([_A]) for _ in range(_N)]],
            id="never_passes",
        ),
        pytest.param([_jest_red_entry([_A, _B, _C, _D])], id="too_many_ids"),
        pytest.param(
            [_jest_red_entry([_A]), _play(_jside(), _jside())],
            id="invalid_replay",
        ),
    ],
)
def test_a_refused_entry_check_takes_no_listing(tmp_path, monkeypatch, plays):
    check = _listing_check(tmp_path, monkeypatch, plays)
    lister = _Lister(monkeypatch, check)

    outcome = check.run()

    assert outcome.classification == "dev_verify_failed"
    assert check.record["status"] == "refused"
    assert lister.execs == [] and check.listings == []
    check.assert_restored()


@pytest.mark.parametrize(
    ("first", "metadata"),
    [
        pytest.param(
            _play(_side(), _side(), mode="baseline_match"), {}, id="pytest",
        ),
        pytest.param(
            _play(
                _side(parser="vitest"), _side(parser="vitest"),
                mode="baseline_match",
            ),
            {},
            id="vitest",
        ),
        pytest.param(
            _play(
                _side(parser="mocha"), _side(parser="mocha"),
                mode="baseline_match",
            ),
            {},
            id="mocha",
        ),
        pytest.param(
            _play(_jside(complete=False), _jside(), mode="baseline_match"),
            {},
            id="unreadable_play",
        ),
        pytest.param(
            _play(
                _jside(), _jside(), mode="baseline_match", runner="other.runner",
            ),
            {},
            id="untrusted_runner",
        ),
        pytest.param(_jest_green(), {"container_id": ""}, id="no_container"),
        pytest.param(_jest_green(), {"container_id": None}, id="null_container"),
    ],
)
def test_no_listing_outside_a_readable_jest_play_with_a_container(
    tmp_path, monkeypatch, first, metadata,
):
    check = _listing_check(tmp_path, monkeypatch, [first], metadata=metadata)
    lister = _Lister(monkeypatch, check)

    outcome = check.run()

    assert outcome is first
    assert lister.execs == [] and check.listings == []
    check.assert_restored()


def test_without_the_callback_no_listing_is_taken(tmp_path, monkeypatch):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first], listen=False)
    lister = _Lister(monkeypatch, check)

    assert check.run() is first
    assert lister.execs == []
    assert baseline_preflight.CLEAN_LISTING_SCHEMA == (
        breach._CLEAN_LISTED_TEST_FILES_SCHEMA
    )
    assert set(baseline_preflight.CLEAN_LISTING_PLACEMENT_FIELDS) == (
        breach._CLEAN_LISTED_TEST_FILES_FIELDS
    )


@pytest.mark.parametrize(
    ("answer", "reason", "returncode"),
    [
        # The listing command's own status: no listing, the task goes on.
        ((1, "", "config error"), "returncode", 1),
        ((119, "", ""), "returncode", 119),
        ((123, "", ""), "returncode", 123),
        ((0, "", ""), "no_paths", 0),
        ((0, "a.test.ts\nrelative/b.test.ts\n", ""), "no_paths", 0),
        ((0, "/opt/elsewhere/a.test.ts\n", ""), "no_paths", 0),
        # Every verdict of the exec supervisor: the task stops.
        ((120, "", ""), "signal", 120),
        ((122, "", ""), "not_started", 122),
        ((124, "", ""), "timeout", 124),
        ((125, "", ""), "descendants", 125),
        ((126, "", ""), "container_unusable", 126),
        ((127, "", ""), "no_docker", 127),
        ((121, "", ""), "supervisor_verdict", 121),
        ((-9, "", ""), "supervisor_verdict", -9),
        # A host error from the exec call on: the task stops.
        (OSError("no docker client"), "host_error", None),
        (RuntimeError("attestation"), "host_error", None),
        ((0, None, ""), "host_error", 0),
    ],
)
def test_every_listing_failure_is_typed_and_leaves_the_outcome(
    tmp_path, monkeypatch, answer, reason, returncode,
):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    _Lister(monkeypatch, check, answer=answer)

    outcome = check.run()

    assert outcome is first
    record = _one_listing(check)
    assert (record["state"], record["absent_reason"], record["returncode"]) == (
        "absent", reason, returncode,
    )
    assert (record["paths"], record["path_count"]) == ([], 0)
    stops = reason in baseline_preflight.CLEAN_LISTING_STOP_REASONS
    assert stops == (reason not in {"returncode", "no_paths"})
    check.assert_restored()


def test_the_listing_command_codes_and_the_supervisor_verdicts_are_disjoint():
    reason = baseline_preflight._clean_listing_absent_reason
    stops = baseline_preflight.CLEAN_LISTING_STOP_REASONS
    assert reason(0) is None
    assert all(reason(rc) == "returncode" for rc in (*range(1, 120), 123))
    assert all(
        reason(rc) in stops
        for rc in (120, 121, 122, 124, 125, 126, 127, 128, 255, -1)
    )


@pytest.mark.parametrize("raising", ["residue", "rewrites"])
def test_a_raising_read_after_the_listing_exec_is_a_host_error(
    tmp_path, monkeypatch, raising,
):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    executed: list[bool] = []
    _Lister(monkeypatch, check, effect=lambda _candidate: executed.append(True))
    raised: list[bool] = []
    if raising == "residue":
        real = baseline_preflight._preflight_gate_residue

        def _residue(worktree):
            if executed and not raised:
                raised.append(True)
                raise OSError("listing failed")
            return real(worktree)

        monkeypatch.setattr(
            baseline_preflight, "_preflight_gate_residue", _residue,
        )
    else:
        journal_class = mutation_journal.WorkspaceMutationJournal
        real_rewrites = journal_class.same_content_tracked_rewrites

        def _rewrites(self):
            if executed and not raised:
                raised.append(True)
                raise ValueError("unreadable")
            return real_rewrites(self)

        monkeypatch.setattr(
            journal_class, "same_content_tracked_rewrites", _rewrites,
        )

    outcome = check.run()

    assert outcome is first
    assert raised == [True]
    record = _one_listing(check)
    assert (record["absent_reason"], record["returncode"]) == ("host_error", 0)


def test_an_error_before_the_exec_continues_without_a_listing(
    tmp_path, monkeypatch,
):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    lister = _Lister(monkeypatch, check)

    def _broken(**_kwargs):
        raise RuntimeError("profile table unreadable")

    monkeypatch.setattr(overrides, "resolve_javascript_probe_profile", _broken)

    outcome = check.run()

    assert outcome is first
    assert lister.execs == []
    record = _one_listing(check)
    assert (record["absent_reason"], record["returncode"]) == (
        "internal_error", None,
    )
    assert "internal_error" not in baseline_preflight.CLEAN_LISTING_STOP_REASONS


def test_a_raising_eligibility_read_takes_no_listing(tmp_path, monkeypatch):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    lister = _Lister(monkeypatch, check)

    def _raises(_result):
        raise RecursionError("unreadable record")

    monkeypatch.setattr(baseline_preflight, "_entry_play", _raises)

    outcome = check.run()

    assert outcome is first
    assert lister.execs == [] and check.listings == []
    check.assert_restored()


_PROFILE = overrides.JavaScriptProbeProfile(
    parser_kind="jest",
    workdir="/app/packages/widget",
    executable=("env", "NODE_ENV=test", "pnpm", "exec", "jest"),
)


@pytest.mark.parametrize(
    ("profile", "command", "reason", "expected"),
    [
        pytest.param(
            _PROFILE, "", None, "cd /app/packages/widget && ",
            id="sealed_profile",
        ),
        pytest.param(
            overrides.JavaScriptProbeProfile(
                parser_kind="jest", workdir="/app", executable=("jest",),
                setup_command="pnpm exec build",
            ),
            "", "profile_setup", None,
            id="profile_setup",
        ),
        pytest.param(
            overrides.JavaScriptProbeProfile(
                parser_kind="vitest", workdir="/app",
                executable=("pnpm", "exec", "vitest"),
            ),
            "", "profile_parser", None,
            id="profile_parser",
        ),
        pytest.param(
            overrides.JavaScriptProbeProfile(
                parser_kind="jest", workdir="/srv/elsewhere",
                executable=("jest",),
            ),
            "", "internal_error", None,
            id="profile_outside_the_checkout",
        ),
        pytest.param(None, "bun test", "unsupported_launcher", None, id="bun"),
        pytest.param(
            None, "pnpm test", None, "pnpm exec jest --listTests", id="pnpm",
        ),
        pytest.param(
            None, "yarn test", None, "yarn exec jest --listTests", id="yarn",
        ),
    ],
)
def test_the_probe_profile_and_launcher_choose_the_listing(
    tmp_path, monkeypatch, profile, command, reason, expected,
):
    monkeypatch.setattr(
        overrides,
        "resolve_javascript_probe_profile",
        lambda *, task_id: profile if task_id == "made-up-task" else None,
    )
    stdout = (
        "/app/packages/widget/__tests__/w.test.ts\n"
        "/app/packages/other/__tests__/o.test.ts\n"
        "/app/__tests__/root.test.ts\n"
    )
    first = _jest_green()
    check = _listing_check(
        tmp_path,
        monkeypatch,
        [first],
        metadata={"task_id": "made-up-task", "dev_verify_command": command},
    )
    lister = _Lister(monkeypatch, check, answer=(0, stdout, ""))

    assert check.run() is first

    record = _one_listing(check)
    assert record["probe_profile"] is (profile is not None)
    if reason is not None:
        assert lister.execs == []
        assert (record["state"], record["absent_reason"]) == ("absent", reason)
        return
    assert expected in lister.execs[0]["command"]
    assert record["state"] == "listed"
    if profile is not None:
        assert "env NODE_ENV=test pnpm exec jest --listTests" in (
            lister.execs[0]["command"]
        )
        assert record["workdir"] == "packages/widget"
        assert record["paths"] == ["packages/widget/__tests__/w.test.ts"]
    else:
        assert record["workdir"] == ""
        assert record["paths"] == [
            "__tests__/root.test.ts",
            "packages/other/__tests__/o.test.ts",
            "packages/widget/__tests__/w.test.ts",
        ]
    assert _placement_reads(record)[1] == "recorded"


def _listed(tmp_path, monkeypatch, stdout: str) -> dict:
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    _Lister(monkeypatch, check, answer=(0, stdout, ""))
    assert check.run() is first
    record = _one_listing(check)
    if record["state"] == "listed":
        assert _placement_reads(record)[1] == "recorded"
    return record


def test_the_listing_is_capped_shallowest_first(tmp_path, monkeypatch):
    names = [f"/app/deep/er/t{index:03d}.test.ts" for index in range(290)] + [
        f"/app/top/t{index:02d}.test.ts" for index in range(10)
    ]
    record = _listed(tmp_path, monkeypatch, "\n".join(reversed(names)) + "\n")

    assert record["path_count"] == 300
    assert len(record["paths"]) == 256
    assert record["paths_truncated"] is True
    assert record["paths"][:10] == [
        f"top/t{index:02d}.test.ts" for index in range(10)
    ]
    assert record["paths"][10] == "deep/er/t000.test.ts"


def test_the_listing_is_capped_by_its_bytes(tmp_path, monkeypatch):
    names = [f"/app/{'d' * 280}/t{index:03d}.test.ts" for index in range(240)]
    record = _listed(tmp_path, monkeypatch, "\n".join(names) + "\n")

    kept_bytes = sum(len(path.encode("utf-8")) for path in record["paths"])
    assert kept_bytes <= 65_536
    assert kept_bytes + len(names[0]) - len("/app/") > 65_536
    assert record["path_count"] == 240
    assert record["paths_truncated"] is True
    assert record["paths"] == sorted(record["paths"])


def test_dash_led_and_repeated_listing_paths_are_dropped_or_kept_once(
    tmp_path, monkeypatch,
):
    record = _listed(
        tmp_path,
        monkeypatch,
        "/app/-x/a.test.ts\n/app/src/--b.test.ts\n/app/src/a.test.ts\n"
        "/app/src/a.test.ts\n/app/src/../up.test.ts\n",
    )

    assert record["paths"] == ["src/a.test.ts"]
    assert record["path_count"] == 1


def test_a_listing_that_creates_a_file_in_the_checkout_stops(
    tmp_path, monkeypatch,
):
    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])

    def _stray(candidate: Path) -> None:
        (candidate / "stray.txt").write_text("left by a listing\n")

    _Lister(monkeypatch, check, effect=_stray)

    assert check.run() is first

    record = _one_listing(check)
    assert (record["absent_reason"], record["returncode"]) == (
        "checkout_changed", 0,
    )
    assert record["absent_reason"] in baseline_preflight.CLEAN_LISTING_STOP_REASONS
    # The stated exception: a stopped run's restoration names the file.
    assert "stray.txt" in check.receipts[0].workspaces[0].gate_created_paths
    check.assert_restored()


def test_a_same_bytes_rewrite_by_the_listing_stops(tmp_path, monkeypatch):
    from tests.test_mutation_journal_recorded_rewrites import _rewrite

    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first])
    _Lister(
        monkeypatch,
        check,
        effect=lambda candidate: _rewrite(candidate / "tracked.txt", "recreate"),
    )

    assert check.run() is first

    record = _one_listing(check)
    assert (record["absent_reason"], record["returncode"]) == (
        "checkout_changed", 0,
    )
    check.assert_restored()


def test_a_file_the_last_play_created_is_not_in_the_listing(tmp_path, monkeypatch):
    def _creates(_call: int, candidate: Path) -> None:
        (candidate / "gen" / "__tests__").mkdir(parents=True)
        (candidate / "gen" / "__tests__" / "x.test.ts").write_text("// gen\n")

    first = _jest_green()
    check = _listing_check(tmp_path, monkeypatch, [first], effect=_creates)
    _Lister(
        monkeypatch,
        check,
        answer=(
            0, "/app/gen/__tests__/x.test.ts\n/app/__tests__/a.test.ts\n", "",
        ),
    )

    assert check.run() is first

    record = _one_listing(check)
    assert record["paths"] == ["__tests__/a.test.ts"]
    assert check.receipts[0].workspaces[0].gate_created_paths == ("gen",)
    check.assert_restored()


def _capturing_seam(seen_kwargs: list):
    def _make(preflight):
        def _call(*, spec, extra_parameters, entry_replay_callback, **kwargs):
            seen_kwargs.append(kwargs)
            return preflight(
                spec=spec,
                extra_parameters=extra_parameters,
                entry_replay_callback=entry_replay_callback,
            )

        return _call

    return _make


@pytest.mark.parametrize("single_call", [False, True])
def test_only_the_cascade_asks_for_a_listing(
    tmp_path, monkeypatch, single_call,
):
    seen_kwargs: list[dict] = []
    summary, _seen = _run_task(
        tmp_path / "task",
        monkeypatch,
        _green_preflight,
        single_call=single_call,
        seam=_capturing_seam(seen_kwargs),
    )

    assert len(seen_kwargs) == 1
    callback = seen_kwargs[0]["clean_listing_callback"]
    assert (callback is None) is single_call
    assert baseline_preflight.CLEAN_LISTING_SUMMARY_KEY not in (
        summary["dev_verify_preflight"]
    )


# ---------- a clean base red on failures of its own ----------
#
# The entry check's two plays run the same commit, so a clean base red on
# failures of its own is re-played too.  The differing ids are the
# candidate's failures the clean base did not fail, a re-play matches when it
# fails nothing but clean-base failures, and the bound counts units: a go-json
# top-level test and its failing sub-tests, as the runner records them, are
# one unit; any other id is one.  Made-up Go packages under paths holding "/".

_GO = "example.test/kit"


def _gid(package: str, test: str) -> str:
    return f"{_GO}/{package}::{test}"


_G_BASE = (
    _gid("alpha", "TestOne"),
    _gid("beta", "TestTwo"),
    _gid("gamma", "TestThree"),
)
_G_SUITE = _gid("delta", "TestSuite")
_G_STEPS = tuple(
    f"{_G_SUITE}/{step}"
    for step in ("Step_0_Open", "Step_1_Write", "Step_2_Read", "Step_3_List")
)
_G_SHAPE = (_G_SUITE, *_G_STEPS)
_G_OTHER = _gid("epsilon", "TestOther")
_LEFTOVER_RC = 125


def test_named_raw_cap():
    assert baseline_preflight.ENTRY_REPLAY_MAX_RAW_IDS == 10
    assert dv._SUPERVISOR_LEFTOVER_RC == _LEFTOVER_RC


def _go_parent(failing_id: str) -> str | None:
    package, _separator, test = failing_id.partition("::")
    top, slash, _rest = test.partition("/")
    return f"{package}::{top}" if slash else None


def _go_side(
    failing=(),
    *,
    parents: list | None = None,
    tests_run: int = 40,
    skipped: int = 4,
) -> dict:
    """A go-json side; ``failing_parents`` as the runner writes it."""

    side = _side(failing, tests_run=tests_run, parser="go-json", skipped=skipped)
    derived = (
        [_go_parent(failing_id) for failing_id in side["failing_ids"]]
        if parents is None
        else parents
    )
    if parents is not None or any(parent is not None for parent in derived):
        side["failing_parents"] = derived
    return side


def _go_entry(candidate_ids, base_ids=_G_BASE, **kwargs) -> BuildVerifyOutcome:
    candidate_kwargs = {
        key: kwargs.pop(key) for key in ("tests_run",) if key in kwargs
    }
    return _play(
        _go_side(candidate_ids, **candidate_kwargs),
        _go_side(base_ids),
        mode="regressed",
        **kwargs,
    )


def _go_replay(failing=()) -> BuildVerifyOutcome:
    return _play(_go_side(failing))


def _with_process(
    outcome: BuildVerifyOutcome,
    process: int,
    *,
    returncode: int | None = None,
) -> BuildVerifyOutcome:
    """The same play with another process status (and gate status)."""

    runner = outcome.dev_verify
    payload = json.loads(runner.raw_output.decode("utf-8"))
    payload[dv.CLEAN_PROBE_PLAY_KEY]["process_returncode"] = process
    values = {
        **runner.values,
        "dev_verify_candidate_process_returncode": float(process),
    }
    payload["values"] = values
    return dataclasses.replace(
        outcome,
        dev_verify=dataclasses.replace(
            runner,
            returncode=runner.returncode if returncode is None else returncode,
            values=values,
            raw_output=json.dumps(payload).encode("utf-8"),
        ),
    )


_RED_BASE_RECORD_KEYS = {
    "schema", "status", "reason", "max_ids", "max_replays", "max_raw_ids",
    "units", "leftover_plays", "ids", "seen_passing", "green_replays",
    "first_play", "replays",
}
_GREEN_BASE_RECORD_KEYS = {
    "schema", "status", "reason", "max_ids", "max_replays", "ids",
    "seen_passing", "green_replays", "first_play", "replays",
}


def test_a_parent_and_its_sub_tests_are_one_unit_on_a_red_clean_base(
    tmp_path, monkeypatch,
):
    # Three clean-base failures, and on the candidate side one more parent
    # with its four sub-tests: five differing ids, one unit.
    first = _go_entry([*_G_BASE, *_G_SHAPE])
    check = _EntryCheck(tmp_path, monkeypatch, [first, _go_replay(_G_BASE)])

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 2
    _assert_added_values(first, outcome)
    record = check.record
    assert set(record) == _RED_BASE_RECORD_KEYS
    assert (record["status"], record["reason"]) == ("tolerated", "seen_passing")
    assert record["ids"] == sorted(_G_SHAPE)
    assert record["seen_passing"] == sorted(_G_SHAPE)
    assert (record["units"], record["max_raw_ids"]) == (1, 10)
    assert record["leftover_plays"] == 0
    # The matching re-play fails the clean base's own failures: it is red,
    # and counted as the matching re-play.
    assert record["green_replays"] == 1
    assert [
        (play["result"], play["failing_ids"]) for play in record["replays"]
    ] == [("red", sorted(_G_BASE))]
    assert record["first_play"]["baseline"]["failing_ids"] == sorted(_G_BASE)
    check.assert_restored()


def test_a_sub_test_still_red_in_a_replay_must_pass_in_a_later_one(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _go_entry([*_G_BASE, *_G_SHAPE]),
            _go_replay([*_G_BASE, _G_STEPS[2]]),
            _go_replay(_G_BASE),
        ],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 3
    assert check.record["units"] == 1
    assert check.record["green_replays"] == 1
    assert [play["result"] for play in check.record["replays"]] == ["red", "red"]


def test_an_unrelated_test_is_a_second_unit_and_passes(tmp_path, monkeypatch):
    # b1: the extra top-level test passes in the re-play.
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_go_entry([*_G_BASE, *_G_SHAPE, _G_OTHER]), _go_replay(_G_BASE)],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["status"] == "tolerated"
    assert check.record["units"] == 2
    assert len(check.record["ids"]) == 6


def test_an_unrelated_test_that_never_passes_refuses(tmp_path, monkeypatch):
    # b2: the extra top-level test is not absorbed into the parent's unit
    # and never passes.
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _go_entry([*_G_BASE, *_G_SHAPE, _G_OTHER]),
            *[_go_replay([*_G_BASE, _G_OTHER]) for _ in range(_N + 1)],
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1 + _N, reason="not_seen_passing")
    assert check.record["units"] == 2
    assert check.record["seen_passing"] == sorted(_G_SHAPE)
    assert check.record["green_replays"] == 0


def test_more_than_k_units_refuse_without_replay(tmp_path, monkeypatch):
    # b3: the shape plus three unrelated top-level tests is four units.
    extra = (_G_OTHER, _gid("epsilon", "TestMore"), _gid("zeta", "TestLast"))
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_go_entry([*_G_BASE, *_G_SHAPE, *extra]), _go_replay(_G_BASE)],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="too_many_units")
    assert check.record["units"] == 4
    assert check.record["replays"] == []


def test_the_same_test_name_in_another_package_is_another_unit(
    tmp_path, monkeypatch,
):
    # b4: a package whose path extends the first one's holds a test of the
    # same name; no unit spans two packages.
    inner = f"{_GO}/delta/inner::TestSuite/Step_0_Open"
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_go_entry([*_G_BASE, _G_STEPS[0], inner]), _go_replay(_G_BASE)],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["ids"] == sorted([_G_STEPS[0], inner])
    assert check.record["units"] == 2


@pytest.mark.parametrize(
    ("sub_tests", "reason", "calls"),
    [
        pytest.param(10, "too_many_ids", 1, id="eleven_ids"),
        pytest.param(9, "seen_passing", 2, id="ten_ids"),
    ],
)
def test_the_raw_id_cap_holds_however_the_ids_group(
    tmp_path, monkeypatch, sub_tests, reason, calls,
):
    unit = (_G_SUITE, *(f"{_G_SUITE}/Step_{index}" for index in range(sub_tests)))
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_go_entry([*_G_BASE, *unit]), _go_replay(_G_BASE)],
    )

    outcome = check.run()

    assert len(check.calls) == calls
    assert check.record["reason"] == reason
    assert check.record["units"] == 1
    assert len(check.record["ids"]) == len(unit)
    assert (outcome.classification == "success") is (reason == "seen_passing")


@pytest.mark.parametrize(
    ("base_ids", "differing"),
    [
        pytest.param((*_G_BASE, _G_SUITE), _G_STEPS, id="base_fails_the_parent"),
        pytest.param(
            (*_G_BASE, _G_STEPS[0]),
            (_G_SUITE, *_G_STEPS[1:]),
            id="base_fails_one_sub_test",
        ),
    ],
)
def test_a_clean_base_failure_never_shapes_a_unit(
    tmp_path, monkeypatch, base_ids, differing,
):
    first = _go_entry([*_G_BASE, *_G_SHAPE], base_ids)
    check = _EntryCheck(tmp_path, monkeypatch, [first, _go_replay(base_ids)])

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["ids"] == sorted(differing)
    assert check.record["seen_passing"] == sorted(differing)
    assert check.record["units"] == 1


def test_a_side_beyond_the_runners_id_bound_is_not_read(tmp_path, monkeypatch):
    # Twelve clean-base failures and nine more on the candidate side: the
    # runner writes no ids for a side of more than 20, so the rule cannot act.
    base_ids = tuple(_gid("alpha", f"TestBase{index}") for index in range(12))
    unit = (_G_SUITE, *(f"{_G_SUITE}/Step_{index}" for index in range(8)))
    candidate = _go_side([*base_ids, *unit])
    candidate["failing_ids"] = None
    candidate.pop("failing_parents")
    first = _play(candidate, _go_side(base_ids), mode="regressed")
    check = _EntryCheck(tmp_path, monkeypatch, [first, _go_replay(base_ids)])

    outcome = check.run()

    assert outcome is first
    assert len(check.calls) == 1
    assert check.records == []


def test_a_new_sub_test_under_a_differing_parent_joins_its_unit(
    tmp_path, monkeypatch,
):
    late = f"{_G_SUITE}/Step_4_Close"
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _go_entry([*_G_BASE, *_G_SHAPE]),
            _go_replay([*_G_BASE, late]),
            _go_replay(_G_BASE),
        ],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["ids"] == sorted([*_G_SHAPE, late])
    assert check.record["seen_passing"] == check.record["ids"]
    assert check.record["units"] == 1
    assert len(check.calls) == 3


def test_new_top_level_tests_in_replays_beyond_k_units_refuse(
    tmp_path, monkeypatch,
):
    third = _gid("zeta", "TestLast")
    fourth = _gid("eta", "TestMore")
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _go_entry([*_G_BASE, *_G_SHAPE, _G_OTHER]),
            _go_replay([*_G_BASE, third]),
            _go_replay([*_G_BASE, fourth]),
            _go_replay(_G_BASE),
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=3, reason="too_many_units")
    assert check.record["units"] == 4


def test_a_green_clean_base_still_counts_ids(tmp_path, monkeypatch):
    # The same parent with four sub-tests against a green clean base: five
    # ids, refused on the id bound as before, with today's record.
    check = _EntryCheck(
        tmp_path, monkeypatch, [_go_entry(_G_SHAPE, ()), _go_replay()],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="too_many_ids")
    assert set(check.record) == _GREEN_BASE_RECORD_KEYS


def test_a_green_clean_base_record_keeps_its_keys_with_recorded_parents(
    tmp_path, monkeypatch,
):
    first = _go_entry(_G_SHAPE[:3], ())
    assert json.loads(first.dev_verify.raw_output)[dv.CLEAN_PROBE_PLAY_KEY][
        "candidate"
    ]["failing_parents"] == [None, _G_SUITE, _G_SUITE]
    check = _EntryCheck(tmp_path, monkeypatch, [first, _go_replay()])

    outcome = check.run()

    assert outcome.classification == "success"
    assert set(check.record) == _GREEN_BASE_RECORD_KEYS
    assert check.record["ids"] == sorted(_G_SHAPE[:3])


@pytest.mark.parametrize(
    ("differing", "reason", "calls"),
    [
        pytest.param([_A, _B, _C, _D], "too_many_units", 1, id="four_ids"),
        pytest.param([_A, _B, _C], "seen_passing", 2, id="three_ids"),
    ],
)
def test_another_parser_kind_counts_each_id_as_a_unit_on_a_red_clean_base(
    tmp_path, monkeypatch, differing, reason, calls,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [_red_entry([_P1, *differing], [_P1]), _replay([_P1])],
    )

    outcome = check.run()

    assert len(check.calls) == calls
    assert check.record["reason"] == reason
    assert check.record["units"] == len(differing)
    assert (outcome.classification == "success") is (reason == "seen_passing")


_DEEP = f"{_G_STEPS[0]}/Deep"


def _malformed(change: str) -> BuildVerifyOutcome:
    candidate = _go_side([*_G_BASE, *_G_SHAPE, _DEEP])
    baseline = _go_side(_G_BASE)
    parents = candidate["failing_parents"]
    index = candidate["failing_ids"].index(_G_STEPS[1])
    if change == "wrong_length":
        candidate["failing_parents"] = parents[:-1]
    elif change == "not_a_prefix":
        parents[index] = _gid("delta", "TestOther")
    elif change == "another_package":
        parents[index] = _gid("gamma", "TestSuite")
    elif change == "slash_in_the_test_part":
        parents[candidate["failing_ids"].index(_DEEP)] = _G_STEPS[0]
    elif change == "another_parser":
        candidate["parser_kind"] = "pytest"
    elif change == "all_null":
        candidate["failing_parents"] = [None] * len(parents)
    elif change == "not_a_string":
        parents[index] = 7
    elif change == "empty_string":
        parents[index] = ""
    elif change == "baseline_side":
        baseline["failing_parents"] = [_G_SUITE]
    return _play(candidate, baseline, mode="regressed")


def test_a_well_formed_parent_field_is_read(tmp_path, monkeypatch):
    # The fixture the malformed cases change, unchanged: one unit of six ids.
    check = _EntryCheck(
        tmp_path, monkeypatch, [_malformed("none"), _go_replay(_G_BASE)],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["units"] == 1
    assert len(check.record["ids"]) == 6


@pytest.mark.parametrize(
    "change",
    [
        "wrong_length",
        "not_a_prefix",
        "another_package",
        "slash_in_the_test_part",
        "another_parser",
        "all_null",
        "not_a_string",
        "empty_string",
        "baseline_side",
    ],
)
def test_a_malformed_parent_field_refuses_as_today(
    tmp_path, monkeypatch, change,
):
    first = _malformed(change)
    check = _EntryCheck(tmp_path, monkeypatch, [first, _go_replay(_G_BASE)])

    outcome = check.run()

    assert outcome is first
    assert len(check.calls) == 1
    assert check.records == []


def test_only_the_runner_and_the_entry_check_name_the_parent_field():
    # A tripwire on names, over source files only (the workflow document
    # names the field too): the runner writes the field and the entry check
    # alone reads it; the parser module's function is called by the runner
    # alone.
    root = Path(wf.__file__).resolve().parents[1]
    expected = {
        "failing_parents": {
            "products/deepswe/runners/deepswe_dev_verify.py",
            "workflows/_deepswe_baseline_preflight.py",
        },
        "failure_parents": {
            "products/deepswe/runners/deepswe_dev_verify.py",
            "products/deepswe/runners/dev_verify_outcome.py",
        },
        "go_json_failure_parent": {
            "products/deepswe/runners/dev_verify_outcome.py",
        },
    }
    found: dict[str, set[str]] = {name: set() for name in expected}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(("tests/", ".venv/")) or "/.venv/" in relative:
            continue
        text = path.read_text(encoding="utf-8")
        for name in expected:
            if name in text:
                found[name].add(relative)
    assert found == expected


# ---------- the runner's parent field ----------


def _go_events(results: dict[str, str]) -> str:
    lines = []
    for failing_id, action in results.items():
        package, _separator, test = failing_id.partition("::")
        lines.append(json.dumps({
            "Action": "output", "Package": package, "Test": test,
            "Output": f"=== RUN   {test}\n",
        }))
        lines.append(json.dumps({
            "Action": action, "Package": package, "Test": test,
        }))
    return "\n".join(lines) + "\n"


class _GoContainers(_Containers):
    def _exec(self, container_id, _command, **_kwargs):
        self.execs.append(container_id)
        if container_id == "baseline-container":
            output = self.base_output
        else:
            output = self.candidate_outputs.pop(0)
        return (1 if '"fail"' in output else 0), output, ""


_GO_TESTS = (*_G_BASE, *_G_SHAPE)
_EIGHT_KEYS = [
    "returncode", "parser_kind", "structurally_valid", "failure_set_complete",
    "tests_run", "summary", "failures_total", "failing_ids",
]


def _go_runner_parameters() -> dict:
    parameters = _runner_parameters()
    parameters["deepswe_metadata"]["language"] = "go"
    return parameters


def test_runner_records_go_parents_aligned_with_the_failing_ids(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    failing = {*_G_STEPS[:2], _G_SUITE}
    candidate = _go_events({
        test: "fail" if test in failing else "pass" for test in _GO_TESTS
    })
    base = _go_events({test: "pass" for test in _GO_TESTS})
    _GoContainers(monkeypatch, [candidate], base)

    rc, payload = _run_runner(_go_runner_parameters())

    assert rc == 1
    record = payload[dv.CLEAN_PROBE_PLAY_KEY]
    side = record["candidate"]
    assert side["parser_kind"] == "go-json"
    assert sorted(side["failing_ids"]) == sorted(failing)
    assert side["failing_parents"] == [
        _go_parent(failing_id) for failing_id in side["failing_ids"]
    ]
    assert list(record["baseline"]) == _EIGHT_KEYS
    result = RunnerResult(
        role="dev_verify", runner=_RUNNER, returncode=rc,
        values=payload["values"], raw_output=json.dumps(payload).encode(),
        stderr=b"", duration_s=1.0,
    )
    read_candidate, _base, _mode = baseline_preflight._entry_play(result)
    assert read_candidate.parents == tuple(sorted(
        (failing_id, _G_SUITE) for failing_id in _G_STEPS[:2]
    ))


def test_runner_records_no_parents_for_top_level_go_failures(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    candidate = _go_events({
        test: "fail" if test == _G_BASE[0] else "pass" for test in _GO_TESTS
    })
    base = _go_events({test: "pass" for test in _GO_TESTS})
    _GoContainers(monkeypatch, [candidate], base)

    _rc, payload = _run_runner(_go_runner_parameters())

    record = payload[dv.CLEAN_PROBE_PLAY_KEY]
    assert record["candidate"]["failing_ids"] == [_G_BASE[0]]
    assert list(record["candidate"]) == _EIGHT_KEYS


def test_runner_records_no_parents_for_another_parser(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    _Containers(monkeypatch, [_pytest_red(_A)], _PYTEST_GREEN)

    _rc, payload = _run_runner(_runner_parameters())

    record = payload[dv.CLEAN_PROBE_PLAY_KEY]
    assert list(record["candidate"]) == _EIGHT_KEYS
    assert list(record["baseline"]) == _EIGHT_KEYS


# ---------- a jest red clean base meets the listing ----------


def test_a_tolerated_red_base_jest_check_takes_one_listing_after_the_rule(
    tmp_path, monkeypatch,
):
    check = _listing_check(
        tmp_path,
        monkeypatch,
        [
            _play(_jside([_A, _C]), _jside([_C]), mode="regressed"),
            _jest_replay([_C]),
        ],
    )
    lister = _Lister(monkeypatch, check)

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["status"] == "tolerated"
    assert [item["after_gate_calls"] for item in lister.execs] == [2]
    assert _one_listing(check)["state"] == "listed"
    check.assert_restored()


# ---------- the supervisor's leftover verdict on a red clean base ----------
#
# The supervisor ends a play whose descendants it had to terminate with its
# own verdict, which hides the foreground command's exit status.  On a red
# clean base, and for go-json plays only, such a play is read on its valid
# red parse (code 1, equal to the gate status); nowhere else.


def test_a_leftover_verdict_play_is_read_on_its_red_parse_on_a_red_base(
    tmp_path, monkeypatch,
):
    first = _with_process(_go_entry([*_G_BASE, *_G_SHAPE]), _LEFTOVER_RC)
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            first,
            _with_process(_go_replay([*_G_BASE, _G_STEPS[2]]), _LEFTOVER_RC),
            _with_process(_go_replay(_G_BASE), _LEFTOVER_RC),
        ],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert len(check.calls) == 3
    _assert_added_values(first, outcome)
    record = check.record
    assert (record["status"], record["reason"]) == ("tolerated", "seen_passing")
    assert (record["units"], len(record["ids"])) == (1, 5)
    assert record["leftover_plays"] == 3
    # The first call's own values are kept, its process status included.
    assert outcome.dev_verify.values[
        "dev_verify_candidate_process_returncode"
    ] == float(_LEFTOVER_RC)
    check.assert_restored()


def test_leftover_plays_count_only_the_plays_under_the_verdict(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _with_process(_go_entry([*_G_BASE, *_G_SHAPE]), _LEFTOVER_RC),
            _go_replay(_G_BASE),
        ],
    )

    outcome = check.run()

    assert outcome.classification == "success"
    assert check.record["leftover_plays"] == 1


def test_a_leftover_verdict_replay_without_a_failing_id_is_invalid(
    tmp_path, monkeypatch,
):
    # Every failure passed, the clean base's own included: the runner's parse
    # of a play under the verdict with no failing test is structurally
    # invalid, so it is no matching re-play.
    side = _go_side()
    side.update(
        returncode=2, structurally_valid=False, failure_set_complete=False,
    )
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _with_process(_go_entry([*_G_BASE, *_G_SHAPE]), _LEFTOVER_RC),
            _with_process(_play(side), _LEFTOVER_RC),
            _go_replay(_G_BASE),
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=2, reason="invalid_play")
    assert check.record["leftover_plays"] == 1


def test_replays_repeating_the_candidates_failures_refuse(tmp_path, monkeypatch):
    candidate_ids = [*_G_BASE, *_G_SHAPE]
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _with_process(_go_entry(candidate_ids), _LEFTOVER_RC),
            *[
                _with_process(_go_replay(candidate_ids), _LEFTOVER_RC)
                for _ in range(_N + 1)
            ],
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1 + _N, reason="not_seen_passing")
    assert check.record["seen_passing"] == []
    assert check.record["leftover_plays"] == 1 + _N


def test_a_lower_tests_run_under_the_verdict_refuses_without_replay(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _with_process(
                _go_entry([*_G_BASE, *_G_SHAPE], tests_run=39), _LEFTOVER_RC,
            ),
            _go_replay(_G_BASE),
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=1, reason="tests_run_differs")
    assert check.record["leftover_plays"] == 1


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(
            _with_process(_go_entry([_G_SUITE], ()), _LEFTOVER_RC),
            id="green_base",
        ),
        pytest.param(
            _with_process(_red_entry([_A, _C], [_C]), _LEFTOVER_RC),
            id="red_base_another_parser",
        ),
        pytest.param(
            _with_process(
                _go_entry([*_G_BASE, *_G_SHAPE]), _LEFTOVER_RC, returncode=0,
            ),
            id="gate_status_0",
        ),
        pytest.param(
            _with_process(
                _go_entry([*_G_BASE, *_G_SHAPE]), _LEFTOVER_RC, returncode=2,
            ),
            id="gate_status_2",
        ),
        pytest.param(
            _with_process(
                _go_entry([*_G_BASE, *_G_SHAPE]),
                _LEFTOVER_RC,
                returncode=_LEFTOVER_RC,
            ),
            id="gate_status_of_the_verdict",
        ),
        pytest.param(
            _with_process(_go_entry([*_G_BASE, *_G_SHAPE]), 2),
            id="another_process_status",
        ),
        pytest.param(
            _with_process(
                _go_entry(
                    [*_G_BASE, *_G_SHAPE],
                    values={"dev_verify_clean_probe_unavailable": 1.0},
                ),
                _LEFTOVER_RC,
            ),
            id="unavailable",
        ),
        pytest.param(
            _with_process(
                _go_entry(
                    [*_G_BASE, *_G_SHAPE],
                    values={"dev_verify_baseline_incomparable": 1.0},
                ),
                _LEFTOVER_RC,
            ),
            id="incomparable",
        ),
    ],
)
def test_the_leftover_verdict_is_read_nowhere_else(tmp_path, monkeypatch, first):
    check = _EntryCheck(
        tmp_path, monkeypatch, [first, _go_replay(_G_BASE), _replay([_C])],
    )

    outcome = check.run()

    assert outcome is first
    assert len(check.calls) == 1
    assert check.records == []
    check.assert_restored()


def test_a_green_base_replay_under_the_verdict_stays_invalid(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _go_entry([_G_SUITE], ()),
            _with_process(_go_replay([_G_SUITE]), _LEFTOVER_RC),
            _go_replay(),
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=2, reason="invalid_play")
    assert set(check.record) == _GREEN_BASE_RECORD_KEYS


def test_another_parser_kinds_replay_under_the_verdict_is_invalid(
    tmp_path, monkeypatch,
):
    check = _EntryCheck(
        tmp_path,
        monkeypatch,
        [
            _red_entry([_A, _C], [_C]),
            _with_process(_replay([_A, _C]), _LEFTOVER_RC),
            _replay([_C]),
        ],
    )

    outcome = check.run()

    _assert_refused(check, outcome, calls=2, reason="invalid_play")
    assert check.record["leftover_plays"] == 0
