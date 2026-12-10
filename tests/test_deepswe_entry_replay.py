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

from crucible.common.runners.capabilities import (
    CLEAN_PROBE_PLAY_V1,
    trusted_runner_has_capability,
)
from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.workflows import _build_verify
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
    ) -> None:
        self.spec = spec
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
                },
                **self.extra,
            },
            restoration_callback=self.receipts.append,
            entry_replay_callback=self._record,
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
# that is red itself is never re-played, whatever the candidate fails.


@pytest.mark.parametrize(
    ("candidate_ids", "base_ids"),
    [
        pytest.param([_A], [_C], id="disjoint_reds"),
        pytest.param([_A, _C], [_C], id="base_red_kept_and_one_more"),
    ],
)
def test_a_red_clean_base_is_refused_as_today_without_replay(
    tmp_path, monkeypatch, candidate_ids, base_ids,
):
    first = _red_entry(candidate_ids, base_ids)
    check = _EntryCheck(tmp_path, monkeypatch, [first, _replay()])

    outcome = check.run()

    assert outcome is first
    _assert_refused(check, outcome, calls=1, reason=None)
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


def _run_task(tmp_path: Path, monkeypatch, preflight, *, single_call: bool):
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
        wf, "run_development_verifier_preflight", _seam(preflight(seen)),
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
