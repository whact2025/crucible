# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for the shared pre-review executable-plan candidate gate."""

from __future__ import annotations

import dataclasses
import posixpath
from pathlib import Path

import pytest
from assay import (
    Evidence,
    Finding,
    ImplementationDirective,
    PlanPolicy,
    ProjectContext,
    Slice,
    Spec,
    Tier,
    TierDAG,
)

from crucible.workflows._plan_test_path_probe import (
    NO_FILE_TEST_FILES,
    PROBE_EVIDENCE_KIND,
    PROBE_FINDING_CATEGORY,
    PlanTestPathProbeEngine,
    PlanTestPathProbeRestoreError,
    ProbeControl,
    ProbePlay,
    named_test_file,
    probe_findings,
)
from crucible.workflows._plan_validation import (
    build_pre_review_candidate_validator,
    with_test_path_probe,
)


def _spec(dag: TierDAG) -> Spec:
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="demo",
            repo_url="https://example.invalid/demo.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent="update the implementation",
        constraints=(),
        done_criteria=(),
        plan_policy=PlanPolicy(),
        depends_on=(),
        tier_dag=dag,
        implementation_refs=(),
        verdict_refs=(),
        measurement_refs=(),
        lifecycle_event_refs=(),
    )


def _dag(
    *,
    intent: str,
    files_in_scope: tuple[str, ...],
    creates_paths: tuple[str, ...] = (),
) -> TierDAG:
    return TierDAG(tiers=(
        Tier(
            tier_id="t0",
            depends_on=(),
            slices=(
                Slice(
                    id="s0",
                    directive=ImplementationDirective(
                        slice_id="s0",
                        intent=intent,
                        requirement_refs=("update the implementation",),
                        files_in_scope=files_in_scope,
                        creates_paths=creates_paths,
                        verify_mode="tests",
                        blast_radius={"max_files": 1},
                    ),
                ),
            ),
        ),
    ))


def test_pre_review_candidate_gate_blocks_phantom_path(tmp_path: Path):
    dag = _dag(
        intent="update src/phantom.py",
        files_in_scope=("src/phantom.py",),
    )
    validator = build_pre_review_candidate_validator(
        spec=_spec(dag),
        project_root=tmp_path,
    )

    findings = validator(dag)

    assert [finding.id for finding in findings] == [
        "missing_files_in_scope__s0__src/phantom.py",
    ]
    assert all(
        finding.severity in ("Critical", "High")
        for finding in findings
    )


def test_pre_review_candidate_gate_allows_grounded_path(tmp_path: Path):
    source = tmp_path / "src" / "thing.py"
    source.parent.mkdir()
    source.write_text("VALUE = 1\n", encoding="utf-8")
    dag = _dag(
        intent="update src/thing.py",
        files_in_scope=("src/thing.py",),
    )
    validator = build_pre_review_candidate_validator(
        spec=_spec(dag),
        project_root=tmp_path,
    )

    assert validator(dag) == ()


def test_pre_review_candidate_gate_blocks_project_root_escape(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text("VALUE = 1\n", encoding="utf-8")
    dag = _dag(
        intent="update the outside file",
        files_in_scope=("../" + outside.name,),
    )
    validator = build_pre_review_candidate_validator(
        spec=_spec(dag),
        project_root=tmp_path,
    )

    findings = validator(dag)

    assert any(
        finding.category == "scope_escape"
        and finding.severity == "Critical"
        for finding in findings
    )


def test_pre_review_candidate_gate_does_not_spend_repair_on_medium_nudge(
    tmp_path: Path,
):
    source = tmp_path / "src" / "thing.py"
    source.parent.mkdir()
    source.write_text("VALUE = 1\n", encoding="utf-8")
    dag = _dag(
        intent="create src/thing.py",
        files_in_scope=("src/thing.py",),
    )
    validator = build_pre_review_candidate_validator(
        spec=_spec(dag),
        project_root=tmp_path,
    )

    # creates_declaration reports a Medium advisory finding, but only
    # Critical/High defects consume the bounded candidate correction.
    assert validator(dag) == ()


# ---------- the test-path probe in the pre-review gate ----------


_ENUMERATING = "tests/test_cfg.py::test_lists_every_suite"
_NEW = "tests/ci/test_new.py"
_SKIPS = (("tests_skipped", 2),)


def _slice(
    slice_id: str,
    *,
    files_in_scope: tuple[str, ...] = (),
    creates_paths: tuple[str, ...] = (),
) -> Slice:
    return Slice(
        id=slice_id,
        directive=ImplementationDirective(
            slice_id=slice_id,
            intent=f"work of {slice_id}",
            requirement_refs=("update the implementation",),
            files_in_scope=files_in_scope,
            creates_paths=creates_paths,
            verify_mode="tests",
            blast_radius={"max_files": 3},
        ),
    )


def _probe_dag(*slices: Slice) -> TierDAG:
    return TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=slices),))


def _plain_dag(*, also_in_scope: tuple[str, ...] = ()) -> TierDAG:
    return _probe_dag(
        _slice("s0", files_in_scope=("pkg/mod.py",), creates_paths=(_NEW,)),
        _slice("s1", files_in_scope=("pkg/other.py", *also_in_scope)),
    )


def _is_test_path(kind: str):
    def predicate(path: str) -> bool:
        name = posixpath.basename(path)
        if kind == "pytest":
            return name.startswith("test_") and name.endswith(".py")
        return name.endswith("_tests.js")

    return predicate


class _FakeHost:
    """A product side whose gate makes listed tests fail per placeholder."""

    def __init__(
        self,
        *,
        kind: str | None = "pytest",
        tracked: tuple[str, ...] = (
            "pkg/mod.py",
            "pkg/other.py",
            "tests/test_cfg.py",
            "tests/unit/test_mod.py",
        ),
        trips: dict[str, tuple[str, ...]] | None = None,
        adds: int | None = 0,
        unsafe: tuple[str, ...] = (),
        play_edit=None,
    ) -> None:
        self.parser_kind = kind
        self.identity = {"product": "fake"}
        self.control = ProbeControl.of(
            tests_run=40, non_passing_counts=dict(_SKIPS),
        )
        self._tracked = tracked
        # The tests a placeholder in each directory makes fail.
        self._trips = {"tests/ci": (_ENUMERATING,)} if trips is None else trips
        self._adds = adds
        self._unsafe = unsafe
        self._play_edit = play_edit
        self._predicate = _is_test_path("mocha" if kind == "mocha" else "pytest")
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def is_new_test_path(self, path: str) -> bool:
        return self._predicate(path)

    def may_hold_tests(self, path: str) -> bool:
        return self._predicate(path)

    def placeholder_adds_tests(self, path: str) -> int | None:
        return self._adds

    def safe_path(self, path: str) -> bool:
        return path not in self._unsafe

    def exists(self, path: str) -> bool:
        return path in self._tracked

    def tracked_files(self) -> tuple[str, ...]:
        return self._tracked

    def play(self, paths, *, purpose, index) -> ProbePlay:
        self.calls.append((purpose, tuple(paths)))
        ids = tuple(
            sorted({
                test_id
                for path in paths
                for test_id in self._trips.get(posixpath.dirname(path), ())
            })
        )
        play = _observed(paths, ids)
        if self._play_edit is not None:
            play = self._play_edit(play, purpose, len(self.calls))
        return play


def _observed(paths, ids, **changes) -> ProbePlay:
    play = ProbePlay(
        index=0,
        purpose="probe",
        placeholder_paths=tuple(paths),
        classification="regressed" if ids else "success",
        gate_available=True,
        comparable=True,
        returncode=1 if ids else 0,
        tests_run=40,
        new_failures=len(ids),
        worsened_failures=0,
        failing_test_ids=tuple(ids),
        ids_complete=True,
        non_passing_counts=_SKIPS,
        duration_s=1.5,
        baseline_cache_hit=True,
        log_dir="logs/play",
        restoration_receipt_sha256="0" * 64,
        state_digest_before="1" * 64,
        state_digest_after="1" * 64,
    )
    return dataclasses.replace(play, **changes)


def _gate(host, *, validator=lambda _dag: (), mode="blocking", **engine):
    records = []
    probe = PlanTestPathProbeEngine(host, **engine)
    gate = with_test_path_probe(
        validator, probe, mode=lambda: mode, record=records.append,
    )
    return gate, probe, records


def test_validator_without_a_probe_is_returned_unchanged():
    def validator(_dag):
        return ()

    assert (
        with_test_path_probe(
            validator, None, mode=lambda: "blocking", record=lambda _r: None,
        )
        is validator
    )


def test_probe_flags_a_new_test_path_that_trips_an_enumerating_test():
    from assay.primitives.plan import (
        candidate_correction_grants,
        candidate_correction_guard,
    )

    host = _FakeHost()
    gate, probe, records = _gate(host)
    dag = _plain_dag()

    findings = gate(dag)

    assert [record.verdict for record in records] == ["hit"]
    assert records[0].reason == "trip_confirmed"
    # The first play, a fresh confirming play of the same set, and one
    # play of the alternatives together.
    assert host.calls == [
        ("probe", (_NEW,)),
        ("group", (_NEW,)),
        ("alternatives", ("tests/test_new.py", "tests/unit/test_new.py")),
    ]
    assert [play.cached for play in records[0].plays] == [False, False, False]
    assert len(findings) == 1
    finding = findings[0]
    assert finding.id == "test_path_trips_existing__t0__s0"
    assert finding.severity == "Critical"
    assert finding.source == "deterministic"
    assert finding.category == PROBE_FINDING_CATEGORY
    assert [
        (evidence.kind, evidence.location) for evidence in finding.evidence
    ] == [(PROBE_EVIDENCE_KIND, "t0.s0.creates_paths")]
    excerpt = finding.evidence[0].excerpt
    assert _ENUMERATING in excerpt and "tests/test_cfg.py" in excerpt
    assert _NEW in excerpt
    assert finding.targets == ("tests/test_new.py", "tests/unit/test_new.py")
    assert all(target in finding.suggested_action for target in finding.targets)
    # The finding is what the gate's one guarded correction can act on:
    # the declaring slice may move the path to a target and nothing more.
    grants = candidate_correction_grants(dag, findings)
    assert [(g.slice_id, g.fields, g.scope_paths) for g in grants] == [
        ("s0", frozenset({"creates_paths", "intent"}), frozenset(finding.targets)),
    ]
    moved = _probe_dag(
        _slice(
            "s0", files_in_scope=("pkg/mod.py",),
            creates_paths=("tests/unit/test_new.py",),
        ),
        _slice("s1", files_in_scope=("pkg/other.py",)),
    )
    assert candidate_correction_guard(before=dag, after=moved, findings=findings) == ()
    assert probe.plays_used == 3
    assert probe.restore_error is None


def test_probe_finding_per_declaring_slice():
    host = _FakeHost()
    gate, _probe, records = _gate(host)
    dag = _probe_dag(
        _slice("s0", files_in_scope=("pkg/mod.py",), creates_paths=(_NEW,)),
        _slice("s1", creates_paths=("tests/ci/test_more.py",)),
        _slice("s2", creates_paths=("tests/unit/test_fine.py",)),
    )

    findings = gate(dag)

    assert records[0].verdict == "hit"
    assert [finding.id for finding in findings] == [
        "test_path_trips_existing__t0__s0",
        "test_path_trips_existing__t0__s1",
    ]
    assert [f.evidence[0].location for f in findings] == [
        "t0.s0.creates_paths",
        "t0.s1.creates_paths",
    ]
    assert findings[0].targets == ("tests/test_new.py", "tests/unit/test_new.py")
    assert findings[1].targets == (
        "tests/test_more.py", "tests/unit/test_more.py",
    )


def test_probe_does_not_flag_a_test_a_slice_of_the_plan_may_edit():
    host = _FakeHost()
    gate, _probe, records = _gate(host)

    findings = gate(_plain_dag(also_in_scope=("tests/test_cfg.py",)))

    assert findings == ()
    assert [(r.verdict, r.reason) for r in records] == [("clean", "clean")]
    assert host.calls == [("probe", (_NEW,))]


def test_probe_does_not_flag_a_plan_whose_placeholders_break_nothing():
    host = _FakeHost(trips={})
    gate, _probe, records = _gate(host)

    assert gate(_plain_dag()) == ()
    assert [(r.verdict, r.reason) for r in records] == [("clean", "clean")]


def test_probe_is_not_applicable_without_new_test_paths():
    host = _FakeHost()
    gate, _probe, records = _gate(host)
    dag = _probe_dag(_slice("s0", files_in_scope=("pkg/mod.py",)))

    assert gate(dag) == ()
    assert [(r.verdict, r.reason) for r in records] == [
        ("not_applicable", "no_new_test_paths"),
    ]
    assert host.calls == []


_TITLE = "Registry > listFiles > lists every plugin file"
_JS_TRACKED = (
    "lib/config.js",
    "tests/config_tests.js",
    "tests/unit/runner_tests.js",
)


def test_probe_flags_title_only_ids_when_no_slice_may_edit_a_test():
    host = _FakeHost(
        kind="mocha", tracked=_JS_TRACKED, trips={"tests/ci": (_TITLE,)},
    )
    gate, _probe, records = _gate(host)
    dag = _probe_dag(
        _slice(
            "s0", files_in_scope=("lib/config.js",),
            creates_paths=("tests/ci/extra_tests.js",),
        ),
    )

    findings = gate(dag)

    assert records[0].verdict == "hit"
    assert records[0].groups[0].test_files == (NO_FILE_TEST_FILES,)
    assert [f.id for f in findings] == ["test_path_trips_existing__t0__s0"]
    assert _TITLE in findings[0].evidence[0].excerpt


def test_probe_is_inconclusive_for_title_only_ids_when_a_slice_may_edit_a_test():
    host = _FakeHost(
        kind="mocha", tracked=_JS_TRACKED, trips={"tests/ci": (_TITLE,)},
    )
    gate, _probe, records = _gate(host)
    dag = _probe_dag(
        _slice(
            "s0", files_in_scope=("lib/config.js", "tests/config_tests.js"),
            creates_paths=("tests/ci/extra_tests.js",),
        ),
    )

    assert gate(dag) == ()
    assert [(r.verdict, r.reason) for r in records] == [
        ("inconclusive", "attribution_unavailable"),
    ]


def _edit_first(**changes):
    def edit(play, purpose, call):
        return dataclasses.replace(play, **changes) if call == 1 else play

    return edit


def _edit_purpose(wanted, **changes):
    def edit(play, purpose, call):
        return dataclasses.replace(play, **changes) if purpose == wanted else play

    return edit


@pytest.mark.parametrize(("host_options", "engine_options", "reason"), [
    ({"play_edit": _edit_first(classification="build_failed")}, {}, "build_failed"),
    ({"play_edit": _edit_first(comparable=False)}, {}, "incomparable"),
    ({"play_edit": _edit_first(gate_available=False)}, {}, "gate_unavailable"),
    ({"play_edit": _edit_first(returncode=2)}, {}, "gate_unavailable"),
    ({"play_edit": _edit_first(classification="probe_error")}, {}, "gate_unavailable"),
    (
        {"play_edit": _edit_first(classification="placeholder_write_failed")},
        {},
        "placeholder_write_failed",
    ),
    ({"play_edit": _edit_first(worsened_failures=1)}, {}, "worsened_failures"),
    (
        {"play_edit": _edit_first(
            failing_test_ids=("tests/test_cfg.py::test_li...",),
        )},
        {},
        "ids_incomplete",
    ),
    ({"play_edit": _edit_first(ids_complete=False)}, {}, "ids_incomplete"),
    ({"play_edit": _edit_first(new_failures=2)}, {}, "ids_incomplete"),
    (
        {"trips": {"tests/ci": (f"{_NEW}::test_placeholder",)}},
        {},
        "placeholder_failed",
    ),
    ({"play_edit": _edit_first(tests_run=41)}, {}, "tests_run_delta"),
    ({"play_edit": _edit_first(tests_run=39)}, {}, "tests_run_delta"),
    ({"play_edit": _edit_first(tests_run=None)}, {}, "tests_run_delta"),
    # A test skipped on the clean tree that fails with the placeholders
    # lowers the skip count; it did not pass at base, so it cannot count.
    (
        {"play_edit": _edit_first(non_passing_counts=(("tests_skipped", 1),))},
        {},
        "skip_delta",
    ),
    ({"play_edit": _edit_first(non_passing_counts=None)}, {}, "skip_delta"),
    (
        {"play_edit": _edit_first(new_failures=0, failing_test_ids=())},
        {},
        "incomparable",
    ),
    (
        {"trips": {"tests/ci": ("gone/test_cfg.py::test_lists",)}},
        {},
        "attribution_unavailable",
    ),
    # The confirming play of the same placeholder set does not reproduce it.
    (
        {"play_edit": _edit_purpose(
            "group",
            classification="success", returncode=0, new_failures=0,
            failing_test_ids=(),
        )},
        {},
        "flaky_or_interacting",
    ),
    (
        {"play_edit": _edit_purpose(
            "group", failing_test_ids=("tests/unit/test_mod.py::test_other",),
        )},
        {},
        "flaky_or_interacting",
    ),
    (
        {
            "tracked": ("pkg/mod.py", "pkg/other.py", "tests/ci/test_cfg.py"),
            "trips": {"tests/ci": ("tests/ci/test_cfg.py::test_lists",)},
        },
        {},
        "no_safe_alternative",
    ),
    (
        {"play_edit": _edit_purpose(
            "alternatives",
            classification="regressed", returncode=1, new_failures=1,
            failing_test_ids=(_ENUMERATING,),
        )},
        {},
        "no_safe_alternative",
    ),
    ({}, {"play_cap": 1}, "play_cap"),
    ({"adds": None}, {}, "no_safe_placeholder"),
    ({"unsafe": (_NEW,)}, {}, "unsafe_path"),
    ({"kind": None}, {}, "parser_unknown"),
    ({"kind": "unknown-runner"}, {}, "parser_unknown"),
])
def test_probe_is_inconclusive_and_raises_nothing_when_unsure(
    host_options, engine_options, reason,
):
    host = _FakeHost(**host_options)
    gate, probe, records = _gate(host, **engine_options)

    assert gate(_plain_dag()) == ()
    assert [(r.verdict, r.reason) for r in records] == [("inconclusive", reason)]
    assert records[0].groups == ()
    assert probe.restore_error is None


def test_probe_stops_playing_past_its_wall_time_cap():
    ticks = iter(range(0, 10_000, 100))
    host = _FakeHost()
    gate, probe, records = _gate(
        host, wall_seconds_cap=150.0, clock=lambda: float(next(ticks)),
    )

    assert gate(_plain_dag()) == ()
    assert [(r.verdict, r.reason) for r in records] == [
        ("inconclusive", "wall_cap"),
    ]
    assert [purpose for purpose, _paths in host.calls] == ["probe", "group"]
    assert probe.wall_seconds == 200.0


def test_probe_defect_leaves_the_candidate_as_today():
    host = _FakeHost()

    def broken(_path):
        raise KeyError("table")

    host.placeholder_adds_tests = broken
    gate, _probe, records = _gate(host)

    assert gate(_plain_dag()) == ()
    assert [(r.verdict, r.reason) for r in records] == [
        ("inconclusive", "probe_error"),
    ]
    assert "KeyError" in records[0].detail


def test_one_directory_trip_is_played_twice_and_then_served_from_the_cache():
    host = _FakeHost()
    gate, probe, records = _gate(host)
    other = _probe_dag(
        _slice("d1", files_in_scope=("pkg/other.py",), creates_paths=(_NEW,)),
    )

    first = gate(_plain_dag())
    second = gate(other)

    assert [r.verdict for r in records] == ["hit", "hit"]
    # Fresh plays only for the first candidate; the second reuses them.
    assert [purpose for purpose, _paths in host.calls] == [
        "probe", "group", "alternatives",
    ]
    assert [play.cached for play in records[1].plays] == [True, True, True]
    assert probe.plays_used == 3
    assert [f.id for f in first] == ["test_path_trips_existing__t0__s0"]
    assert [f.id for f in second] == ["test_path_trips_existing__t0__d1"]


def test_probe_runs_beside_other_findings_and_sends_them_together():
    other = Finding(
        id="missing_files_in_scope__s1__pkg/other.py",
        severity="Critical",
        category="phantom_reference",
        evidence=(Evidence(
            kind="filesystem_check", location="t0.s1.files_in_scope",
            excerpt="missing",
        ),),
        suggested_action="drop it",
        source="deterministic",
    )
    gate, _probe, records = _gate(_FakeHost(), validator=lambda _dag: (other,))

    findings = gate(_plain_dag())

    assert [f.id for f in findings] == [
        other.id, "test_path_trips_existing__t0__s0",
    ]
    assert [r.verdict for r in records] == ["hit"]


@pytest.mark.parametrize(("mode", "plays", "recorded"), [
    ("record_only", 3, ["hit"]),
    ("off", 0, []),
])
def test_probe_mode_decides_whether_its_findings_block(mode, plays, recorded):
    host = _FakeHost()
    gate, _probe, records = _gate(host, mode=mode)

    assert gate(_plain_dag()) == ()
    assert len(host.calls) == plays
    assert [r.verdict for r in records] == recorded


@pytest.mark.parametrize("failure", [
    PlanTestPathProbeRestoreError("placeholder left in the checkout"),
    OSError("journal unreadable"),
], ids=["restore_failed", "unverified"])
def test_failed_restore_keeps_the_record_and_ends_every_later_probe(failure):
    def edit(play, purpose, call):
        if purpose == "group":
            raise failure
        return play

    host = _FakeHost(play_edit=edit)
    gate, probe, records = _gate(host)

    with pytest.raises(PlanTestPathProbeRestoreError) as caught:
        gate(_plain_dag())

    # The record of the failed probe reaches the caller before the raise.
    assert [(r.verdict, r.reason) for r in records] == [
        ("inconclusive", "restore_failed"),
    ]
    assert probe.restore_error is not None
    assert str(failure) in probe.restore_error
    assert records[0].restore_error == probe.restore_error
    assert [p.purpose for p in records[0].plays] == ["probe"]
    assert caught.value.result == records[0]
    assert records[0].to_payload()["restore_error"] == probe.restore_error
    # The latch: nothing more is played on that checkout.
    calls = list(host.calls)
    with pytest.raises(PlanTestPathProbeRestoreError) as again:
        gate(_plain_dag())
    assert host.calls == calls
    assert again.value.result is not None
    assert again.value.result.reason == "restore_failed"
    assert [r.reason for r in records] == ["restore_failed", "restore_failed"]


def test_probe_result_payload_is_complete():
    host = _FakeHost()
    gate, _probe, records = _gate(host)
    gate(_plain_dag())

    payload = records[0].to_payload()

    assert payload["schema"] == "crucible.plan-test-path-probe.v1"
    assert payload["verdict"] == "hit"
    assert payload["groups"] == [{
        "paths": [_NEW],
        "slices": [["t0", "s0"]],
        "failing_test_ids": [_ENUMERATING],
        "test_files": ["tests/test_cfg.py"],
        "alternatives": ["tests/test_new.py", "tests/unit/test_new.py"],
        "path_alternatives": {
            _NEW: ["tests/test_new.py", "tests/unit/test_new.py"],
        },
    }]
    assert [play["purpose"] for play in payload["plays"]] == [
        "probe", "group", "alternatives",
    ]
    assert payload["plays"][0]["non_passing_counts"] == {"tests_skipped": 2}
    assert len(payload["identity_sha256"]) == 64


def test_probe_findings_come_only_from_a_hit():
    host = _FakeHost(trips={})
    gate, _probe, records = _gate(host)
    gate(_plain_dag())

    assert probe_findings(_plain_dag(), records[0]) == ()


def _hit_record():
    host = _FakeHost()
    gate, _probe, records = _gate(host)
    gate(_plain_dag())
    assert [record.verdict for record in records] == ["hit"]
    return records[0]


def _with_alternatives(result, path_alternatives):
    group = dataclasses.replace(
        result.groups[0], path_alternatives=path_alternatives,
    )
    return dataclasses.replace(result, groups=(group,))


@pytest.mark.parametrize(("path_alternatives", "kept"), [
    pytest.param(
        ((_NEW, ("", "tests/test_new.py")),), ("tests/test_new.py",),
        id="empty_target_dropped",
    ),
    pytest.param(
        ((_NEW, (" tests/test_new.py", "tests/unit/test_new.py")),),
        ("tests/unit/test_new.py",),
        id="padded_target_dropped",
    ),
    pytest.param(
        ((_NEW, ("tests/other/test_new.py", "tests/unit/test_new.py")),),
        ("tests/unit/test_new.py",),
        id="unplayed_target_dropped",
    ),
    pytest.param(((_NEW, ("",)),), None, id="only_empty_target"),
    pytest.param(((_NEW, ()),), None, id="no_target"),
    pytest.param(
        ((_NEW, ("tests/other/test_new.py",)),), None, id="only_unplayed_target",
    ),
])
def test_probe_findings_carry_only_non_empty_verified_targets(
    path_alternatives, kept,
):
    from assay.primitives.plan import candidate_correction_grants

    dag = _plain_dag()
    findings = probe_findings(
        dag, _with_alternatives(_hit_record(), path_alternatives),
    )

    if kept is None:
        assert findings == ()
        return
    assert [finding.targets for finding in findings] == [kept]
    grants = candidate_correction_grants(dag, findings)
    assert [(g.slice_id, g.scope_paths) for g in grants] == [
        ("s0", frozenset(kept)),
    ]


def test_probe_findings_need_an_alternatives_play_without_failure():
    result = _hit_record()
    plays = tuple(
        _observed(play.placeholder_paths, (_ENUMERATING,), purpose=play.purpose)
        if play.purpose == "alternatives"
        else play
        for play in result.plays
    )

    assert probe_findings(_plain_dag(), dataclasses.replace(result, plays=plays)) == ()
    assert probe_findings(
        _plain_dag(),
        dataclasses.replace(
            result,
            plays=tuple(p for p in result.plays if p.purpose != "alternatives"),
        ),
    ) == ()


def test_probe_finding_meets_the_library_row_exactly():
    """The emitted finding is what the library's correction row admits.

    Category and evidence kind are the row's key, the one evidence item sits
    at ``<tier>.<slice>.creates_paths``, the grant is ``creates_paths`` and
    ``intent`` of that slice, and the write scope may gain only the targets.
    The library takes targets as given (an empty one would be granted), which
    is why the emitter keeps only verified ones.
    """

    from assay.primitives.plan import (
        _CANDIDATE_CORRECTION_FIELD_GRANTS,
        _CANDIDATE_CORRECTION_LOCATION_FORMS,
        candidate_correction_grants,
        candidate_correction_guard,
    )

    key = (PROBE_FINDING_CATEGORY, PROBE_EVIDENCE_KIND)
    assert _CANDIDATE_CORRECTION_FIELD_GRANTS[key] == frozenset(
        {"creates_paths", "intent"},
    )
    assert _CANDIDATE_CORRECTION_LOCATION_FORMS[key] == "<tier>.<slice>.creates_paths"

    dag = _plain_dag()
    (finding,) = probe_findings(dag, _hit_record())
    assert (finding.category, finding.source) == (PROBE_FINDING_CATEGORY, "deterministic")
    assert [(e.kind, e.location) for e in finding.evidence] == [
        (PROBE_EVIDENCE_KIND, "t0.s0.creates_paths"),
    ]
    assert finding.targets and all(finding.targets)
    (grant,) = candidate_correction_grants(dag, (finding,))
    assert grant.slice_id == "s0"
    assert grant.fields == frozenset({"creates_paths", "intent"})
    assert grant.scope_paths == frozenset(finding.targets)

    def moved_to(path: str, *, intent: str = "work of s0") -> TierDAG:
        return _probe_dag(
            Slice(
                id="s0",
                directive=dataclasses.replace(
                    dag.tiers[0].slices[0].directive,
                    creates_paths=(path,),
                    intent=intent,
                ),
            ),
            dag.tiers[0].slices[1],
        )

    assert candidate_correction_guard(
        before=dag, after=moved_to(finding.targets[0]), findings=(finding,),
    ) == ()
    assert candidate_correction_guard(
        before=dag, after=moved_to("tests/other/test_new.py"), findings=(finding,),
    ) != ()
    # A finding without targets grants nothing; one with an empty target is
    # granted as given: the library trusts the emitter's targets.
    assert candidate_correction_grants(
        dag, (dataclasses.replace(finding, targets=()),),
    ) == ()
    (trusted,) = candidate_correction_grants(
        dag, (dataclasses.replace(finding, targets=("",)),),
    )
    assert trusted.scope_paths == frozenset({""})


def test_probe_emits_one_evidence_item_per_finding_across_trip_groups():
    result = _hit_record()
    group = result.groups[0]
    second_new = "tests/ci/test_second.py"
    dag = _probe_dag(
        _slice(
            "s0", files_in_scope=("pkg/mod.py",), creates_paths=(_NEW, second_new),
        ),
        _slice("s1", files_in_scope=("pkg/other.py",)),
    )
    second = dataclasses.replace(
        group,
        paths=(second_new,),
        path_alternatives=((second_new, ("tests/unit/test_second.py",)),),
    )
    alternatives_play = next(p for p in result.plays if p.purpose == "alternatives")
    plays = (
        *result.plays,
        dataclasses.replace(
            alternatives_play, placeholder_paths=("tests/unit/test_second.py",),
        ),
    )

    findings = probe_findings(
        dag, dataclasses.replace(result, groups=(group, second), plays=plays),
    )

    assert [finding.id for finding in findings] == ["test_path_trips_existing__t0__s0"]
    assert len(findings[0].evidence) == 1
    assert findings[0].targets == (
        "tests/test_new.py", "tests/unit/test_new.py", "tests/unit/test_second.py",
    )


@pytest.mark.parametrize(("test_id", "kind", "named"), [
    ("tests/test_cfg.py::TestCfg::test_lists", "pytest", "tests/test_cfg.py"),
    ("src/cfg.test.js::lists :: every suite", "jest", "src/cfg.test.js"),
    ("tests/cfg.test.ts > Config > lists", "vitest", "tests/cfg.test.ts"),
    ("test/cfg.js::Config > lists", "node-tap", "test/cfg.js"),
    ("Config > lists", "node-tap", None),
    ("tests/api.rs@api::lists", "rust-libtest", "tests/api.rs"),
    ("unittests src/lib.rs@demo::lists", "rust-libtest", None),
    ("Registry > listFiles > lists", "mocha", None),
    ("../outside.py::test_x", "pytest", None),
    ("/abs/test_x.py::test_x", "pytest", None),
    ("test_x", "pytest", None),
])
def test_named_test_file_reads_each_parser_family(test_id, kind, named):
    assert named_test_file(test_id, kind) == named
