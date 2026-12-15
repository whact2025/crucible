# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Contained requirement fragments in the breach authority view.

An earlier slice's requirement ref that is a strict contiguous substring of a
strict-descendant slice's ref, where both occur exactly once in the
whitespace-normalised root sources and the earlier occurrence lies inside the
later one, is deferred off the earlier slice exactly as an exact duplicate is.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from assay import (
    AttackSpec,
    ContentHash,
    Evidence,
    Finding,
    ProjectContext,
    ReviewCoverage,
    Spec,
    Verdict,
)
from assay.canonical import hash_record
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG

from crucible.workflows import breach as breach_mod


# An existing directory holding only plain files: the checkout the ownership
# view normalises declared paths against.  The classifier reads the declared
# paths; the checkout only roots them and their escape checks.
_CHECKOUT = str(Path(__file__).resolve().parent / "fixtures")

# Made-up root clauses.  The raw intent breaks lines inside the clauses, as a
# hand-written issue does; the library normalises whitespace before matching.
_OWN = "The catalogue reader rejects an entry whose season is unknown."
_REVERSE = (
    "A seed count given as a fraction rounds down, and "
    "the planting chart shows every bed."
)
_LATER_CHART = "the planting chart shows every bed"
_FRAGMENT = "waters the beds before the frost arrives"
_CONTAINER = (
    "When the trim option is chosen in the planner menu, the helper "
    "waters the beds before the frost arrives and prints the watered total."
)
_OWN_LAST = "Trim and print never overlap in one session."
_RAW_INTENT = (
    "Keep a seasonal seed catalogue for the garden planner.\n"
    "The catalogue reader rejects an entry whose\nseason is unknown.\n"
    "A seed count given as a fraction rounds down, and\n"
    "the planting chart shows every bed.\n"
    "When the trim option is chosen in the planner menu, the helper waters\n"
    "the beds before the frost arrives and prints the watered total.\n"
    "Trim and print never\noverlap in one session.\n"
)


def _directive(slice_id: str, refs: tuple[str, ...]) -> ImplementationDirective:
    return ImplementationDirective(
        slice_id=slice_id,
        intent=f"Implement {slice_id}.",
        files_in_scope=(f"{slice_id}.py",),
        creates_paths=(),
        verify_mode="tests",
        blast_radius={"max_files": 1},
        requirement_refs=refs,
    )


def _tier(
    tier_id: str,
    slice_id: str,
    refs: tuple[str, ...],
    depends_on: tuple[str, ...] = (),
) -> Tier:
    directive = _directive(slice_id, refs)
    return Tier(
        tier_id=tier_id,
        slices=(Slice(id=slice_id, directive=directive),),
        depends_on=depends_on,
    )


def _spec(dag: TierDAG, intent: str = _RAW_INTENT) -> Spec:
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="fragment_ownership",
            repo_url="https://example.invalid/fragment.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={
                "build": "crucible.common.runners.polyglot",
                "verify": "crucible.common.runners.polyglot",
            },
            runner_parameters={},
        ),
        execution=None,
        intent=intent,
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        tier_dag=dag,
    )


def _authority(spec: Spec, tier_id: str) -> breach_mod.BreachAuthority:
    tier = next(
        item for item in spec.tier_dag.topo_order() if item.tier_id == tier_id
    )
    encoded, digest = breach_mod.encode_breach_authority(
        tier_id=tier_id,
        issue_text=spec.intent,
        slice_directives=tuple(item.directive for item in tier.slices),
    )
    authority = breach_mod._parse_breach_authority_payload(
        json.loads(encoded),
        encoded=encoded,
        digest=digest,
    )
    breach_mod._validate_authority_canonical_tier(authority, spec)
    return authority


def _motivating_dag() -> TierDAG:
    return TierDAG(tiers=(
        _tier("t0", "s0", (_OWN, _REVERSE, _FRAGMENT, _OWN_LAST)),
        _tier("t1", "s1", (_CONTAINER, _LATER_CHART), ("t0",)),
    ))


def _owned(spec: Spec, tier_id: str = "t0") -> breach_mod.BreachAuthority:
    return breach_mod._apply_requirement_completion_ownership(
        _authority(spec, tier_id),
        spec,
        cwd=_CHECKOUT,
    )


def _deferred(owned: breach_mod.BreachAuthority) -> set[tuple[str, str]]:
    return {
        (item.source_slice_id, item.requirement_ref)
        for item in owned.deferred_requirements
    }


def _without_fragment_rule(monkeypatch) -> None:
    """Disable only the fragment extension, for differential comparison."""

    monkeypatch.setattr(
        breach_mod,
        "_contained_requirement_fragments",
        lambda *args, **kwargs: {},
        raising=False,
    )


def test_fragment_of_strict_descendant_ref_is_deferred_like_an_exact_duplicate():
    spec = _spec(_motivating_dag())
    owned = _owned(spec)

    assert _deferred(owned) == {("s0", _FRAGMENT)}
    record = owned.deferred_requirements[0]
    owner = breach_mod.BreachRequirementOwner("t1", "s1")
    assert record == breach_mod.BreachDeferredRequirement(
        requirement_ref=_FRAGMENT,
        source_slice_id="s0",
        downstream_owners=(owner,),
        completion_owners=(owner,),
    )
    # Same consumers as an exact duplicate: the active refs, the audit view,
    # and the attack authority view all drop the fragment off the slice.
    slice_authority = owned.slices[0]
    assert breach_mod._active_slice_requirement_refs(
        owned, slice_authority,
    ) == (_OWN, _REVERSE, _OWN_LAST)
    view = breach_mod._authority_audit_view(owned)
    assert view["active_slices"] == [{
        "slice_id": "s0",
        "requirement_refs": [_OWN, _REVERSE, _OWN_LAST],
    }]
    assert view["deferred_requirements"] == [{
        "requirement_ref": _FRAGMENT,
        "source_slice_id": "s0",
        "downstream_owners": [{"tier_id": "t1", "slice_id": "s1"}],
        "completion_owners": [{"tier_id": "t1", "slice_id": "s1"}],
    }]
    root_view = breach_mod._root_only_attack_authority(owned)
    assert root_view["slices"][0]["requirement_refs"] == [
        _OWN, _REVERSE, _OWN_LAST,
    ]
    assert "empty_active_root_sentinel" not in root_view


def test_transitive_descendant_owns_the_fragment():
    dag = TierDAG(tiers=(
        _tier("t0", "s0", (_OWN, _FRAGMENT)),
        _tier("t1", "s1", (_OWN_LAST,), ("t0",)),
        _tier("t2", "s2", (_CONTAINER,), ("t1",)),
    ))
    owned = _owned(_spec(dag))

    assert _deferred(owned) == {("s0", _FRAGMENT)}
    owner = breach_mod.BreachRequirementOwner("t2", "s2")
    assert owned.deferred_requirements[0].downstream_owners == (owner,)
    assert owned.deferred_requirements[0].completion_owners == (owner,)


@pytest.mark.parametrize(("tb_depends_on", "expected"), [
    (("t0",), set()),
    (("ta",), {("sa", _FRAGMENT)}),
])
def test_sibling_tier_container_does_not_defer(tb_depends_on, expected):
    dag = TierDAG(tiers=(
        _tier("t0", "s0", (_OWN,)),
        _tier("ta", "sa", (_FRAGMENT,), ("t0",)),
        _tier("tb", "sb", (_CONTAINER,), tb_depends_on),
    ))
    owned = _owned(_spec(dag), "ta")

    # A sibling never takes the fragment; the same tier as a dependant does.
    assert _deferred(owned) == expected


def test_reverse_direction_never_defers_the_containing_earlier_ref():
    owned = _owned(_spec(_motivating_dag()))

    # The earlier ref contains a later ref: it stays active on its slice,
    # while the fragment in the forward direction is deferred.
    assert _LATER_CHART in _REVERSE
    assert _deferred(owned) == {("s0", _FRAGMENT)}
    assert ("s0", _REVERSE) not in _deferred(owned)
    assert _REVERSE in breach_mod._active_slice_requirement_refs(
        owned, owned.slices[0],
    )


@pytest.mark.parametrize(("t1_depends_on", "expected"), [
    ((), set()),
    (("t0",), {("s0", _FRAGMENT)}),
])
def test_later_index_without_dependence_does_not_defer(t1_depends_on, expected):
    dag = TierDAG(tiers=(
        _tier("t0", "s0", (_OWN, _FRAGMENT)),
        _tier("t1", "s1", (_CONTAINER,), t1_depends_on),
    ))
    owned = _owned(_spec(dag))

    assert _deferred(owned) == expected


@pytest.mark.parametrize(("repeated", "expected"), [
    (_FRAGMENT, set()),
    (_CONTAINER, set()),
    ("", {("s0", _FRAGMENT)}),
])
def test_ref_occurring_twice_in_root_sources_does_not_defer(repeated, expected):
    spec = _spec(
        _motivating_dag(),
        intent=_RAW_INTENT + "Also: " + repeated + "\n",
    )
    owned = _owned(spec)

    assert _deferred(owned) == expected


def test_exact_duplicate_behaves_as_today(monkeypatch):
    dag = TierDAG(tiers=(
        _tier("t0", "s0", (_OWN, _CONTAINER)),
        _tier("t1", "s1", (_CONTAINER,), ("t0",)),
    ))
    spec = _spec(dag)
    owned = _owned(spec)
    _without_fragment_rule(monkeypatch)
    today = _owned(spec)

    owner = breach_mod.BreachRequirementOwner("t1", "s1")
    assert owned.deferred_requirements == today.deferred_requirements == (
        breach_mod.BreachDeferredRequirement(
            requirement_ref=_CONTAINER,
            source_slice_id="s0",
            downstream_owners=(owner,),
            completion_owners=(owner,),
        ),
    )


def test_fragment_crossing_a_raw_line_break_matches_normalised_sources():
    # Neither ref occurs in the raw intent; both occur once after the
    # library's whitespace normalisation.
    assert _FRAGMENT not in _RAW_INTENT
    assert _CONTAINER not in _RAW_INTENT
    normalised = " ".join(_RAW_INTENT.split())
    assert normalised.count(_FRAGMENT) == 1
    assert normalised.count(_CONTAINER) == 1

    owned = _owned(_spec(_motivating_dag()))

    assert _deferred(owned) == {("s0", _FRAGMENT)}


def test_prose_mask_never_cuts_a_ref_still_active_on_the_same_slice():
    # ``partial`` overlaps the later clause without lying inside it, so it is
    # not a fragment and stays active.  ``inner`` lies inside both the later
    # clause and ``partial``; deferring it would mask part of the active
    # ``partial`` text, so it stays active.  ``tail`` lies only inside the
    # later clause and is deferred.
    partial = (
        "shows every bed. When the trim option is chosen in the planner "
        "menu, the helper waters"
    )
    inner = "the helper waters"
    tail = "prints the watered total"
    assert inner in partial and inner in _CONTAINER
    assert partial not in _CONTAINER
    dag = TierDAG(tiers=(
        _tier("t0", "s0", (partial, inner, tail)),
        _tier("t1", "s1", (_CONTAINER,), ("t0",)),
    ))
    owned = _owned(_spec(dag))

    assert _deferred(owned) == {("s0", tail)}
    assert breach_mod._active_slice_requirement_refs(
        owned, owned.slices[0],
    ) == (partial, inner)
    assert breach_mod._without_deferred_requirement_text(
        owned, partial,
    ) == partial
    issue = breach_mod._attack_authority_issue_text(owned)
    assert partial in issue
    assert tail not in issue


def test_all_fragment_slice_takes_the_unchanged_empty_root_path(monkeypatch):
    fragment_only = TierDAG(tiers=(
        _tier("t0", "s0", (_FRAGMENT,)),
        _tier("t1", "s1", (_CONTAINER,), ("t0",)),
    ))
    exact_only = TierDAG(tiers=(
        _tier("t0", "s0", (_CONTAINER,)),
        _tier("t1", "s1", (_CONTAINER,), ("t0",)),
    ))
    fragment_spec = _spec(fragment_only)
    exact_spec = _spec(exact_only)
    fragment_owned = _owned(fragment_spec)
    exact_owned = _owned(exact_spec)

    for owned, spec in (
        (fragment_owned, fragment_spec),
        (exact_owned, exact_spec),
    ):
        assert breach_mod._authority_has_empty_active_root(owned) is True
        # The empty active root never falls back to the umbrella spec text.
        assert breach_mod._active_root_requirement_refs(owned, spec) == ()
        root_view = breach_mod._root_only_attack_authority(owned)
        assert root_view["empty_active_root_sentinel"] == (
            breach_mod._BREACH_EMPTY_ROOT_SENTINEL
        )
        assert root_view["slices"] == [
            {"slice_id": "s0", "requirement_refs": []},
        ]

    # The exact-duplicate empty root is byte-identical with or without the
    # fragment extension.
    exact_view = json.dumps(breach_mod._root_only_attack_authority(exact_owned))
    _without_fragment_rule(monkeypatch)
    assert json.dumps(
        breach_mod._root_only_attack_authority(_owned(exact_spec))
    ) == exact_view
    assert breach_mod._authority_has_empty_active_root(
        _owned(fragment_spec),
    ) is False


def _attack(attack_id: str) -> Finding:
    return Finding(
        id=attack_id,
        severity="High",
        category="correctness",
        evidence=(),
        suggested_action="exercise the clause",
        source="llm",
        criterion_id="correctness",
        disposition="confirmed",
        attack_spec=AttackSpec("setup", "stimulus", "oracle"),
    )


def _compatible(attack_id: str, excerpt: str) -> Finding:
    return Finding(
        id=attack_id,
        severity="High",
        category="compatible",
        evidence=(Evidence(
            source_id="artifact",
            kind="authority_clause",
            location="slice:s0",
            excerpt=excerpt,
        ),),
        suggested_action=None,
        source="llm",
        criterion_id="attack_authority",
        confidence=0.99,
        disposition="addressed",
    )


def _admission(owned: breach_mod.BreachAuthority):
    attacks = (
        _attack("trim-before-frost"),
        _attack("fractional-seed-count"),
        _attack("trim-print-overlap"),
    )
    verdict = Verdict(
        rubric="breach_attack_authority",
        decision="pass",
        findings=(
            _compatible("trim-before-frost", _FRAGMENT),
            _compatible("fractional-seed-count", _REVERSE),
            _compatible("trim-print-overlap", _OWN_LAST),
        ),
        artifact_ref=ContentHash("sha256:" + "0" * 64),
        artifact_commit=None,
        reasoning="each attack cites its clause",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )
    return breach_mod._validate_attack_authority_verdict(
        authority=owned,
        breaker_findings=attacks,
        verdict=verdict,
    )


def _bound_refs(outcome) -> dict[str, list[tuple[str, str]]]:
    admitted = {finding.id for finding in outcome.admitted_findings}
    return {
        str(record["attack_id"]): [
            (str(item["slice_id"]), str(item["requirement_ref"]))
            for item in record["requirement_bindings"]
        ]
        for record in outcome.records
        if record["attack_id"] in admitted
    }


def test_attack_bound_only_to_the_fragment_leaves_the_earlier_slice(
    monkeypatch,
):
    spec = _spec(_motivating_dag())
    owned = _owned(spec)
    after = _admission(owned)

    assert _bound_refs(after) == {
        "fractional-seed-count": [("s0", _REVERSE)],
        "trim-print-overlap": [("s0", _OWN_LAST)],
    }

    _without_fragment_rule(monkeypatch)
    before = _admission(_owned(spec))
    assert _bound_refs(before) == {
        "trim-before-frost": [("s0", _FRAGMENT)],
        "fractional-seed-count": [("s0", _REVERSE)],
        "trim-print-overlap": [("s0", _OWN_LAST)],
    }


def _model_facing(owned: breach_mod.BreachAuthority) -> tuple[bytes, ...]:
    return (
        json.dumps(
            breach_mod._authority_audit_view(owned), sort_keys=True,
        ).encode("utf-8"),
        breach_mod._build_attack_authority_artifact(owned, (_attack("a"),)),
        breach_mod._authority_runtime_block(owned).encode("utf-8"),
        breach_mod._attack_authority_issue_text(owned).encode("utf-8"),
    )


@pytest.mark.parametrize("case", [
    "sibling", "reverse_only", "later_index", "repeated", "exact",
])
def test_round_without_a_fragment_is_byte_identical(monkeypatch, case: str):
    intent = _RAW_INTENT
    tier_id = "t0"
    if case == "sibling":
        dag = TierDAG(tiers=(
            _tier("t0", "s0", (_OWN,)),
            _tier("ta", "sa", (_FRAGMENT,), ("t0",)),
            _tier("tb", "sb", (_CONTAINER,), ("t0",)),
        ))
        tier_id = "ta"
    elif case == "reverse_only":
        dag = TierDAG(tiers=(
            _tier("t0", "s0", (_OWN, _REVERSE)),
            _tier("t1", "s1", (_LATER_CHART,), ("t0",)),
        ))
    elif case == "later_index":
        dag = TierDAG(tiers=(
            _tier("t0", "s0", (_OWN, _FRAGMENT)),
            _tier("t1", "s1", (_CONTAINER,)),
        ))
    elif case == "repeated":
        dag = _motivating_dag()
        intent = _RAW_INTENT + _FRAGMENT + "\n"
    else:
        dag = TierDAG(tiers=(
            _tier("t0", "s0", (_OWN, _CONTAINER)),
            _tier("t1", "s1", (_CONTAINER,), ("t0",)),
        ))
    spec = _spec(dag, intent)
    with_rule = _model_facing(_owned(spec, tier_id))
    _without_fragment_rule(monkeypatch)
    without_rule = _model_facing(_owned(spec, tier_id))

    assert with_rule == without_rule


def test_fragment_moves_only_the_view_fingerprint(monkeypatch):
    spec = _spec(_motivating_dag())
    plan_before = hash_record(spec.tier_dag)
    spec_before = hash_record(spec)
    authority = _authority(spec, "t0")
    owned = breach_mod._apply_requirement_completion_ownership(
        authority, spec, cwd=_CHECKOUT,
    )

    # Plan, spec, signed packet and directives are untouched.
    assert hash_record(spec.tier_dag) == plan_before
    assert hash_record(spec) == spec_before
    assert owned.encoded == authority.encoded
    assert owned.digest == authority.digest
    assert owned.slices == authority.slices
    assert owned.payload() == authority.payload()

    # Only the derived view (and what is shown from it) moves.
    with_rule = _model_facing(owned)
    _without_fragment_rule(monkeypatch)
    without_rule = _model_facing(
        breach_mod._apply_requirement_completion_ownership(
            authority, spec, cwd=_CHECKOUT,
        ),
    )
    assert with_rule[0] != without_rule[0]
    assert with_rule[1] != without_rule[1]


# Interplay with the two changes this one lands on: the typed decline reason
# of the blocked-attack deferral, and the absence row.  The fragment rule runs
# once, when the authority view is derived and before any round; it adds no
# exit to the proposal step and no branch to the terminal Defender path.


class _NoDag:
    tier_dag = None


def _proposal_inputs(
    authority: breach_mod.BreachAuthority,
    plan_spec: Spec,
    **overrides,
) -> dict:
    record = next(
        item for item in _admission(_owned(plan_spec)).records
        if item["attack_id"] == "fractional-seed-count"
    )
    inputs = {
        "capability": True,
        "authority": authority,
        "spec": plan_spec,
        "round_number": 0,
        "block_reason_ids": ("fractional-seed-count",),
        "block_reason": {"attack_reasons": [{
            "attack_id": "fractional-seed-count",
            "reason_kind": "cannot_fix",
            "reason_source": "defaulted",
        }]},
        "admitted_ids_all_rounds": frozenset({"fractional-seed-count"}),
        "owed_ids": frozenset(),
        "finding": _attack("fractional-seed-count"),
        "admission_record": record,
        "load_report": lambda: "BLOCKED: the fix belongs in s1.py.",
        "load_attack_test_text": lambda: "",
        "test_files_rel": ("tests/test_breach.py",),
    }
    inputs.update(overrides)
    return inputs


@pytest.mark.parametrize(("case", "code"), [
    ("proposal", None),
    ("not_enabled", "not_enabled"),
    ("selected_slices", "not_canonical_tier"),
    ("no_dag", "no_tier_dag"),
    ("no_blocked", "no_blocked_unchanged_failure"),
    ("dispute", "dispute_takes_judge_route"),
    ("owed", "tier_owes_attacks"),
    ("two_failed", "multiple_failed_attacks"),
    ("other_admitted", "other_admitted_attack"),
    ("no_finding", "finding_or_admission_missing"),
    ("no_reason", "reason_record_missing"),
    ("last_tier", "last_tier"),
    ("unnamed", "no_named_later_path"),
    ("invalid", "invalid_record"),
])
def test_fragment_view_changes_no_decline_code_and_no_proposal(
    monkeypatch, case: str, code: str | None,
):
    from crucible.workflows import _attack_deferral

    spec = _spec(_motivating_dag())
    tier_id = "t1" if case == "last_tier" else "t0"
    overrides: dict = {
        "not_enabled": {"capability": False},
        "no_dag": {"spec": _NoDag()},
        "no_blocked": {"block_reason_ids": ()},
        "owed": {"owed_ids": frozenset({"owed"})},
        "two_failed": {
            "block_reason_ids": (
                "fractional-seed-count", "trim-print-overlap",
            ),
            "admitted_ids_all_rounds": frozenset({
                "fractional-seed-count", "trim-print-overlap",
            }),
        },
        "other_admitted": {"admitted_ids_all_rounds": frozenset({
            "fractional-seed-count", "trim-print-overlap",
        })},
        "no_finding": {"finding": None},
        "no_reason": {"block_reason": None},
        "unnamed": {"load_report": lambda: "BLOCKED: needs more work."},
    }.get(case, {})
    if case == "dispute":
        monkeypatch.setattr(
            breach_mod, "_dispute_takes_judge_route", lambda _reason: True,
        )
    if case == "invalid":
        def reject(_payload):
            raise ValueError("rejected")

        monkeypatch.setattr(_attack_deferral, "validate_record", reject)

    plain = _authority(spec, tier_id)
    owned = _owned(spec, tier_id)
    if tier_id == "t0":
        assert _deferred(owned) == {("s0", _FRAGMENT)}
    results = []
    for authority in (plain, owned):
        if case == "selected_slices":
            authority = dataclasses.replace(
                authority, authority_kind="selected_slices",
            )
        results.append(breach_mod._blocked_attack_deferral_with_reason(
            **_proposal_inputs(authority, spec, **overrides),
        ))

    # The proposal step reads the authority's kind and tier only, so the
    # deferred fragment changes neither the code nor the proposal.
    assert results[0] == results[1]
    record, reason = results[1]
    assert reason == code
    assert (record is None) == (code is not None)
    if record is not None:
        assert record["destination_tier_id"] == "t1"


def _authority_verdict(*findings: Finding) -> Verdict:
    return Verdict(
        rubric="breach_attack_authority",
        decision="pass",
        findings=findings,
        artifact_ref=ContentHash("sha256:" + "0" * 64),
        artifact_commit=None,
        reasoning="each attack cites its clause",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )


def _admitted_records(outcome) -> tuple[dict[str, object], ...]:
    admitted = {finding.id for finding in outcome.admitted_findings}
    return tuple(
        record for record in outcome.records
        if record["attack_id"] in admitted
    )


def test_each_attack_is_disposed_of_once_and_a_fragment_only_round_halts():
    spec = _spec(_motivating_dag())
    owned = _owned(spec)
    outcome = _admission(owned)

    ids = ("trim-before-frost", "fractional-seed-count", "trim-print-overlap")
    admitted = sorted(finding.id for finding in outcome.admitted_findings)
    recorded = sorted(str(record["attack_id"]) for record in outcome.records)
    refused = [
        attack_id for attack_id in ids
        if any(repr(attack_id) in message for message in outcome.errors)
    ]
    # Admitted with one record, or refused with a citation error: never both,
    # never neither.
    assert admitted == recorded == ["fractional-seed-count",
                                    "trim-print-overlap"]
    assert refused == ["trim-before-frost"]
    assert outcome.status == "partially_admitted"

    # A round whose only attack cites the deferred fragment admits nothing and
    # halts at admission, before the Test Author, the absence row and the
    # Defender: it reaches no deferral and records no decline.
    alone = breach_mod._validate_attack_authority_verdict(
        authority=owned,
        breaker_findings=(_attack("trim-before-frost"),),
        verdict=_authority_verdict(
            _compatible("trim-before-frost", _FRAGMENT),
        ),
    )
    assert alone.status == "inconclusive"
    assert alone.admitted_findings == ()


def test_absence_row_reads_the_same_bound_requirements(monkeypatch):
    spec = _spec(_motivating_dag())
    after = _admitted_records(_admission(_owned(spec)))
    _without_fragment_rule(monkeypatch)
    before = _admitted_records(_admission(_owned(spec)))

    # The bound text and its tokens are the same.  The index is the position
    # in the slice's active list, so it shifts past a deferred fragment, as
    # it does past an exact duplicate today.
    positions = {
        "after": {_OWN: 0, _REVERSE: 1, _OWN_LAST: 2},
        "before": {_OWN: 0, _REVERSE: 1, _FRAGMENT: 2, _OWN_LAST: 3},
    }
    for attack_id, text in (
        ("fractional-seed-count", _REVERSE),
        ("trim-print-overlap", _OWN_LAST),
    ):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for label, records in (("after", after), ("before", before)):
            assert breach_mod._bound_requirements(attack_id, records) == ({
                "slice_id": "s0",
                "requirement_index": positions[label][text],
                "requirement_sha256": digest,
            },)
        assert breach_mod._bound_requirement_tokens(
            attack_id, after,
        ) == breach_mod._bound_requirement_tokens(attack_id, before)
    # The fragment's attack is not admitted in this tier, so the absence row
    # never sees it here: no bound requirement and no exemption.
    assert breach_mod._bound_requirements("trim-before-frost", after) == ()
    assert breach_mod._bound_requirement_tokens(
        "trim-before-frost", after,
    ) is None
    assert breach_mod._bound_requirements("trim-before-frost", before)


def test_every_role_sees_one_active_requirement_view():
    spec = _spec(_motivating_dag())
    owned = _owned(spec)
    active = [_OWN, _REVERSE, _OWN_LAST]
    admitted = _admitted_records(_admission(owned))
    findings = (
        _attack("fractional-seed-count"),
        _attack("trim-print-overlap"),
    )

    # Breaker and authority adjudicator.
    root_view = breach_mod._root_only_attack_authority(owned)
    assert root_view["slices"][0]["requirement_refs"] == active
    # Test Author and Defender: the runtime block of their intents.
    block = breach_mod._authority_runtime_block(owned, admitted)
    runtime = json.loads(block.splitlines()[-1])
    assert runtime["directives"][0]["authoritative_requirement_refs"] == active
    # Entailment reviewer.
    entailment = json.loads(breach_mod._build_attack_entailment_artifact(
        owned, findings, admitted,
    ))
    assert [
        item["requirement_ref"]
        for attack in entailment["attacks"]
        for item in attack["root_requirements"]
    ] == [_REVERSE, _OWN_LAST]
    # Judge.
    judge = json.loads(breach_mod._build_judge_evidence(
        breaker_findings=findings,
        defender_classification=None,
        defender_files=(),
        current_diff=b"",
        attack_ledger=(),
        pre_fix=None,
        post_fix=None,
        authority=owned,
        admission_records=admitted,
    ))
    assert judge["execution_authority"]["directives"][0][
        "authoritative_requirement_refs"
    ] == active
    # No binding names text the view no longer holds.
    assert all(
        binding["requirement_ref"] in active
        for record in admitted
        for binding in record["requirement_bindings"]
    )
    assert _FRAGMENT not in active


def _completion_owners_holding_the_fragment(
    spec: Spec,
    tier_id: str,
) -> list[tuple[str, str]]:
    """Completion owners whose own view keeps a ref holding the fragment."""

    held: list[tuple[str, str]] = []
    for record in _owned(spec, tier_id).deferred_requirements:
        needle = " ".join(record.requirement_ref.split())
        for owner in record.completion_owners:
            owner_view = _owned(spec, owner.tier_id)
            slice_authority = next(
                item for item in owner_view.slices
                if item.slice_id == owner.slice_id
            )
            refs = breach_mod._active_slice_requirement_refs(
                owner_view, slice_authority,
            )
            if any(needle in " ".join(ref.split()) for ref in refs):
                held.append((owner.tier_id, owner.slice_id))
    return held


def test_a_deferred_fragment_is_picked_up_by_its_completion_owner():
    assert _completion_owners_holding_the_fragment(
        _spec(_motivating_dag()), "t0",
    ) == [("t1", "s1")]

    # Through a chain: the container moves on to the last tier, which is the
    # fragment's completion owner and keeps the container active.
    spec = _spec(TierDAG(tiers=(
        _tier("t0", "s0", (_OWN, _FRAGMENT)),
        _tier("t1", "s1", (_CONTAINER,), ("t0",)),
        _tier("t2", "s2", (_CONTAINER, _OWN_LAST), ("t1",)),
    )))
    (record,) = _owned(spec, "t0").deferred_requirements
    assert record.requirement_ref == _FRAGMENT
    assert record.downstream_owners == (
        breach_mod.BreachRequirementOwner("t1", "s1"),
        breach_mod.BreachRequirementOwner("t2", "s2"),
    )
    assert record.completion_owners == (
        breach_mod.BreachRequirementOwner("t2", "s2"),
    )
    assert _deferred(_owned(spec, "t1")) == {("s1", _CONTAINER)}
    assert _completion_owners_holding_the_fragment(spec, "t0") == [
        ("t2", "s2"),
    ]


def _runtime_authority(user_prompt: str) -> dict[str, object]:
    """The one runtime authority payload a mutating role's prompt carries."""

    (line,) = [
        line for line in user_prompt.splitlines()
        if line.startswith('{"admissions":')
    ]
    return json.loads(line)


def test_a_cut_test_author_reply_goes_on_inside_the_fragment_view(
    tmp_path, monkeypatch, caplog,
):
    """A round with a deferred fragment whose Test Author reply is cut.

    The view is derived once before the round; the call that goes on after
    the cut sees the same active view as the Defender. An adjudication that
    cites only the fragment is refused by the adjudicator's response contract
    and asked again; the attack is then disposed of once, not admitted, and
    never reaches a writing role.
    """

    from tests.test_cascade_output_limit_continuation import (
        _AdapterAuthor,
        _breach_main,
        _breach_summary,
        _cut_forced_turn_then_write,
    )
    from tests.test_workflows_breach import (
        _AUTHORITY_ISSUE,
        _AUTHORITY_REQUIREMENT,
        _authority_directive,
        _authority_response,
        _breaker_with_attacks,
        _entailment_response,
        _implementation_response,
        _judge_proceed,
        _patch_backend,
        _patch_named_attack_runs,
        _setup_corpus,
    )

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n", encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))

    issue = f"{_AUTHORITY_ISSUE}\n{_CONTAINER}\n"
    own = _authority_directive(
        requirement_refs=(_AUTHORITY_REQUIREMENT, _FRAGMENT),
    )
    later = _directive("later", (_CONTAINER,))
    dag = TierDAG(tiers=(
        Tier(tier_id="t0", slices=(Slice(id=own.slice_id, directive=own),),
             depends_on=()),
        Tier(tier_id="t1", slices=(Slice(id="later", directive=later),),
             depends_on=("t0",)),
    ))
    corpus, diff = _setup_corpus(tmp_path, intent=issue, tier_dag=dag)
    encoded, digest = breach_mod.encode_breach_authority(
        tier_id="t0", issue_text=issue, slice_directives=(own,),
    )
    authority_path = tmp_path / "breach-authority.json"
    authority_path.write_bytes(encoded)
    owned = breach_mod._apply_requirement_completion_ownership(
        breach_mod._parse_breach_authority_payload(
            json.loads(encoded), encoded=encoded, digest=digest,
        ),
        corpus.latest_spec(),
        cwd=_CHECKOUT,
    )
    assert _deferred(owned) == {("source-fix", _FRAGMENT)}

    # The adjudicator's artifact holds the masked view, so the fragment text
    # reaches it only through a generated attack: frag_a's oracle quotes it.
    def quoting_the_fragment(response: str) -> str:
        return response.replace(
            "The frag_a invariant remains true.", f"The helper {_FRAGMENT}.",
        )

    breaker = quoting_the_fragment(_breaker_with_attacks("race_a", "frag_a"))
    assert _FRAGMENT in breaker
    backend = _AdapterAuthor(
        [
            breaker,
            # Cites the deferred fragment: refused, asked again.
            _authority_response(
                {"race_a": "compatible", "frag_a": "compatible"},
                excerpt_overrides={"frag_a": _FRAGMENT},
            ),
            _authority_response(
                {"race_a": "compatible", "frag_a": "unsupported"},
            ),
            quoting_the_fragment(_entailment_response(
                {"race_a": "entailed", "frag_a": "not_entailed"},
            )),
            _implementation_response(),  # Test Author (real tool loop)
            _implementation_response(),  # Defender
            _judge_proceed(),
        ],
        [_cut_forced_turn_then_write()],
    )
    _patch_backend(monkeypatch, backend)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _breach_main(
        corpus, diff,
        "--authority-file", str(authority_path),
        "--authority-digest", digest,
        "--issue-text", issue,
    ) == 0

    # The Test Author's reply was cut, its forced turn was cut, it wrote and
    # went on: one call, five requests.
    assert backend.author_requests == [5]
    # Breaker, authority twice, entailment, Test Author, Defender, Judge.
    assert len(backend.calls) == 7
    refusals = [
        record.getMessage() for record in caplog.records
        if "breach_attack_authority response attempt" in record.getMessage()
    ]
    assert len(refusals) == 1
    assert (
        "attack 'frag_a' citation does not identify exactly one complete "
        "root requirement in slice 'source-fix'"
    ) in refusals[0]
    author, defender = backend.calls[4], backend.calls[5]
    assert "# BREACH TEST AUTHOR" in author.user
    assert "# BREACH DEFENDER" in defender.user
    # One view for the continued call and the Defender: the fragment view.
    author_view = _runtime_authority(author.user)
    assert author_view == _runtime_authority(defender.user)
    (directive,) = author_view["directives"]
    assert directive["authoritative_requirement_refs"] == [
        _AUTHORITY_REQUIREMENT,
    ]
    assert "frag_a" not in author.user and "frag_a" not in defender.user

    summary, _events = _breach_summary(corpus)
    assert summary["status"] == "proceed"
    (round_summary,) = summary["rounds"]
    assert round_summary["test_author_attempts"] == 1
    assert round_summary["admitted_findings"] == 1
    # Disposed of exactly once: one record each; only race_a is admitted.
    # The second adjudication cites the slice's one active clause, so today's
    # exact-root recheck routes frag_a to entailment, which refuses it.
    assert {
        record["attack_id"]: record["classification"]
        for record in round_summary["authority_admissions"]
    } == {"race_a": "compatible", "frag_a": "exact_root_recheck_routed"}
    assert len(round_summary["authority_admissions"]) == 2
    assert round_summary["authority_errors"] == []


def test_bound_location_catalog_holds_only_the_active_fragment_view():
    from assay.primitives.review import _apply_bound_location_catalog

    # ``inner`` lies inside the active ``partial`` and stays active; ``tail``
    # lies only inside the later clause and is deferred off the slice.
    partial = (
        "shows every bed. When the trim option is chosen in the planner "
        "menu, the helper waters"
    )
    inner = "the helper waters"
    tail = "prints the watered total"
    owned = _owned(_spec(TierDAG(tiers=(
        _tier("t0", "s0", (partial, inner, tail)),
        _tier("t1", "s1", (_CONTAINER,), ("t0",)),
    ))))
    assert _deferred(owned) == {("s0", tail)}
    oracles = {
        "trim-menu": "the menu trims before watering",
        "helper-waters": "the helper reports each watered bed",
        "watered-total": "the printed total counts every bed",
    }
    attacks = tuple(
        dataclasses.replace(
            _attack(attack_id),
            attack_spec=AttackSpec("setup", "stimulus", oracle),
        )
        for attack_id, oracle in oracles.items()
    )
    verdict = Verdict(
        rubric="breach_attack_authority",
        decision="pass",
        findings=(
            _compatible("trim-menu", partial),
            _compatible("helper-waters", inner),
            _compatible("watered-total", tail),
        ),
        artifact_ref=ContentHash("sha256:" + "0" * 64),
        artifact_commit=None,
        reasoning="each attack cites its clause",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )
    structural = breach_mod._validate_attack_authority_verdict(
        authority=owned,
        breaker_findings=attacks,
        verdict=verdict,
    )
    packet = breach_mod._build_attack_entailment_artifact(
        owned, attacks, structural.records,
    )
    ref = "sha256:" + hashlib.sha256(packet).hexdigest()
    catalog = breach_mod._attack_entailment_bound_location_catalog(
        authority=owned,
        breaker_findings=attacks,
        structural_admission=structural,
        artifact_bytes=packet,
        artifact_ref=ContentHash(ref),
    )
    assert catalog is not None

    # Every entry is text the active view shows, at its active index; the
    # deferred fragment is neither an entry nor a further decoded text.
    active = breach_mod._active_slice_requirement_refs(owned, owned.slices[0])
    assert active == (partial, inner)
    assert {
        (entry.finding_id, entry.location, entry.decoded)
        for entry in catalog.entries
    } == {
        ("trim-menu", "attack:trim-menu:oracle", oracles["trim-menu"]),
        ("trim-menu", "requirement:s0:0", partial),
        (
            "helper-waters",
            "attack:helper-waters:oracle",
            oracles["helper-waters"],
        ),
        ("helper-waters", "requirement:s0:1", inner),
    }
    shown = packet.decode("utf-8")
    assert all(entry.excerpt in shown for entry in catalog.entries)
    assert tail not in shown
    assert tail not in catalog.other_decoded
    assert all(tail not in text for text in catalog.other_decoded)

    def cite(attack_id: str, location: str, excerpt: str):
        payload = {"findings": [{
            "id": attack_id,
            "evidence": [{
                "source_id": "artifact",
                "kind": "requirement",
                "location": location,
                "excerpt": excerpt,
            }],
        }]}
        return _apply_bound_location_catalog(
            payload,
            catalog=catalog,
            artifact_text=shown,
            full_prompt_artifact=shown,
            retained_artifact_text=shown,
        )

    # A fragment of the kept clause that does not reach the contained clause
    # is set to the kept clause's bytes.
    repaired, report = cite(
        "trim-menu", "requirement:s0:0", "every bed. When the trim option",
    )
    assert [action["excerpt_form"] for action in report["actions"]] == [
        "fragment_of_bound",
    ]
    assert repaired["findings"][0]["evidence"][0]["excerpt"] == partial
    # A quote that reaches the contained active clause is that clause's text
    # as well: it is declined either way round and stays refused.
    for attack_id, location, excerpt in (
        ("trim-menu", "requirement:s0:0", "planner menu, the helper waters"),
        ("helper-waters", "requirement:s0:1", "helper waters"),
    ):
        unchanged, report = cite(attack_id, location, excerpt)
        assert report["actions"] == []
        assert [item["reason"] for item in report["declined"]] == [
            "excerpt_is_other_bound_text",
        ]
        assert unchanged["findings"][0]["evidence"][0]["excerpt"] == excerpt
    # The deferred fragment has no location to be cited at.
    _, report = cite("watered-total", "requirement:s0:2", tail)
    assert report["actions"] == [] and report["declined"] == []
