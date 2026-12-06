# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A later slice that may write only test files is not a completion owner.

Requirement-completion ownership defers a current clause to a strict
descendant slice that carries the same clause (or a clause containing it).
Only a descendant slice with at least one declared write path that the tier's
test-path classifier does not call a test path counts as an owner.  A clause
whose only later carriers are tests-only (or unclassifiable) stays active in
the tier that builds the product, and the tests-only tier keeps it too.

The golden file holds the four model-facing renderings of every fixture below
as the function wrote them before this rule existed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from assay import AttackSpec, ContentHash
from assay.canonical import hash_record
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG

from crucible.workflows import breach as breach_mod

from .test_breach_fragment_ownership import (
    _CHECKOUT,
    _CONTAINER,
    _FRAGMENT,
    _OWN,
    _OWN_LAST,
    _RAW_INTENT,
    _attack,
    _authority,
    _authority_verdict,
    _compatible,
    _model_facing,
    _motivating_dag,
    _spec,
)


_GOLDEN = Path(__file__).parent / "fixtures" / "breach_ownership_golden_base.json"
_TESTS_ONLY = ("tests/test_planner.py",)
_FLAT_INTENT = " ".join(_RAW_INTENT.split())
# A second container of the fragment, itself inside the first container.
_INNER_CONTAINER = "the helper waters the beds before the frost arrives"


def _slice(
    slice_id: str,
    refs: tuple[str, ...],
    paths: tuple[str, ...] | None = None,
    creates: tuple[str, ...] = (),
    intent: str | None = None,
) -> Slice:
    return Slice(id=slice_id, directive=ImplementationDirective(
        slice_id=slice_id,
        intent=intent or f"Implement {slice_id}.",
        files_in_scope=(f"{slice_id}.py",) if paths is None else paths,
        creates_paths=creates,
        verify_mode="tests",
        blast_radius={"max_files": 4},
        requirement_refs=refs,
    ))


def _tier(tier_id: str, *slices: Slice, depends_on: tuple[str, ...] = ()) -> Tier:
    return Tier(tier_id=tier_id, slices=slices, depends_on=depends_on)


def _cases() -> dict[str, tuple[TierDAG, str, str]]:
    """Fixtures by name: (plan, authority tier, root intent)."""

    chain = TierDAG(tiers=(
        _tier("t0", _slice("s0", (_OWN, _FRAGMENT))),
        _tier("t1", _slice("s1", (_CONTAINER,)), depends_on=("t0",)),
        _tier("t2", _slice("s2", (_CONTAINER, _OWN_LAST)), depends_on=("t1",)),
    ))
    return {
        # No later carrier is tests-only or unclassified.
        "fragment_motivating": (_motivating_dag(), "t0", _RAW_INTENT),
        "fragment_chain_t0": (chain, "t0", _RAW_INTENT),
        "fragment_chain_t1": (chain, "t1", _RAW_INTENT),
        "exact_product": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice("s1", (_CONTAINER,)), depends_on=("t0",)),
        )), "t0", _RAW_INTENT),
        "unrelated_tests_only": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice("s1", (_CONTAINER,)), depends_on=("t0",)),
            _tier("t2", _slice("s2", (_OWN_LAST,), _TESTS_ONLY), depends_on=("t1",)),
        )), "t0", _RAW_INTENT),
        "mixed_owner": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice(
                "s1", (_CONTAINER,), ("planner.py", "tests/test_planner.py"),
            ), depends_on=("t0",)),
        )), "t0", _RAW_INTENT),
        "tests_and_manifest": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice(
                "s1", (_CONTAINER,), ("tests/test_planner.py", "pyproject.toml"),
            ), depends_on=("t0",)),
        )), "t0", _RAW_INTENT),
        # A tests-only owner beside a product owner for every affected clause.
        "middle_chain": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER, _OWN_LAST))),
            _tier("t1", _slice("s1", (_OWN, _CONTAINER)), depends_on=("t0",)),
            _tier("t2", _slice("s2", (_OWN, _CONTAINER), _TESTS_ONLY),
                  depends_on=("t1",)),
        )), "t0", _RAW_INTENT),
        "middle_fragment": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _FRAGMENT))),
            _tier("t1", _slice("s1", (_CONTAINER,)), depends_on=("t0",)),
            _tier("t2", _slice("s2", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t1",)),
        )), "t0", _RAW_INTENT),
        "middle_branches": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice("s1", (_CONTAINER,)), depends_on=("t0",)),
            _tier("t2", _slice("s2", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t0",)),
        )), "t0", _RAW_INTENT),
        # An exact clause deferred today only to a tests-only owner that is
        # also a fragment of a product owner's clause.
        "exact_to_fragment": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _FRAGMENT))),
            _tier("t1", _slice("s1", (_CONTAINER,)), depends_on=("t0",)),
            _tier("t2", _slice("s2", (_FRAGMENT,), _TESTS_ONLY),
                  depends_on=("t1",)),
        )), "t0", _RAW_INTENT),
        # The new rule keeps a clause active here.
        "kept_exact": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice("s1", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t0",)),
        )), "t0", _RAW_INTENT),
        "kept_fragment": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _FRAGMENT))),
            _tier("t1", _slice("s1", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t0",)),
        )), "t0", _RAW_INTENT),
        "kept_fixpoint": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_CONTAINER, _FRAGMENT))),
            _tier("t1", _slice("s1", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t0",)),
            _tier("t2", _slice("s2", (_INNER_CONTAINER,)), depends_on=("t1",)),
        )), "t0", _RAW_INTENT),
        "kept_around_deferred": (TierDAG(tiers=(
            _tier("t0", _slice(
                "s0", (_OWN, _CONTAINER, _FRAGMENT),
                intent="Implement s0: " + _CONTAINER,
            )),
            _tier("t1", _slice("s1", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t0",)),
            _tier("t2", _slice("s2", (_FRAGMENT,)), depends_on=("t1",)),
        )), "t0", _FLAT_INTENT),
        "kept_tests_only_tier": (TierDAG(tiers=(
            _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
            _tier("t1", _slice("s1", (_CONTAINER,), _TESTS_ONLY),
                  depends_on=("t0",)),
        )), "t1", _RAW_INTENT),
    }


def _render(case: str) -> dict[str, str]:
    dag, tier_id, intent = _cases()[case]
    spec = _spec(dag, intent)
    owned = breach_mod._apply_requirement_completion_ownership(
        _authority(spec, tier_id), spec, cwd=_CHECKOUT,
    )
    audit, artifact, runtime, issue = _model_facing(owned)
    return {
        "audit_view": audit.decode("utf-8"),
        "attack_authority_artifact": artifact.decode("utf-8"),
        "runtime_block": runtime.decode("utf-8"),
        "issue_text": issue.decode("utf-8"),
    }


def _golden(case: str) -> dict[str, str]:
    return json.loads(_GOLDEN.read_text(encoding="utf-8"))[case]


def _owned(case: str) -> breach_mod.BreachAuthority:
    dag, tier_id, intent = _cases()[case]
    spec = _spec(dag, intent)
    return breach_mod._apply_requirement_completion_ownership(
        _authority(spec, tier_id), spec, cwd=_CHECKOUT,
    )


def _active(owned: breach_mod.BreachAuthority) -> dict[str, list[str]]:
    return {
        item.slice_id: list(
            breach_mod._active_slice_requirement_refs(owned, item)
        )
        for item in owned.slices
    }


def _deferred_keys(view: dict) -> set[tuple[str, str]]:
    return {
        (item["source_slice_id"], item["requirement_ref"])
        for item in view["deferred_requirements"]
    }


def _owner(tier_id: str, slice_id: str) -> dict[str, str]:
    return {"tier_id": tier_id, "slice_id": slice_id}


# ---- Byte identity against the function before this rule (golden) ----


@pytest.mark.parametrize("case", [
    "fragment_motivating",
    "fragment_chain_t0",
    "fragment_chain_t1",
    "exact_product",
    "unrelated_tests_only",
    "mixed_owner",
    "tests_and_manifest",
])
def test_no_tests_only_carrier_writes_todays_bytes(case: str):
    assert _render(case) == _golden(case)
    assert "kept_active_requirements" not in json.loads(
        _render(case)["audit_view"]
    )


@pytest.mark.parametrize(("case", "owners"), [
    # The clause defers to the product owner; the tests-only owner leaves the
    # owner lists, and the product owner becomes the completion owner.
    ("middle_chain", {
        ("s0", _OWN): ([_owner("t1", "s1")], [_owner("t1", "s1")]),
        ("s0", _CONTAINER): ([_owner("t1", "s1")], [_owner("t1", "s1")]),
    }),
    ("middle_fragment", {
        ("s0", _FRAGMENT): ([_owner("t1", "s1")], [_owner("t1", "s1")]),
    }),
    ("middle_branches", {
        ("s0", _CONTAINER): ([_owner("t1", "s1")], [_owner("t1", "s1")]),
    }),
    # Today the fragment defers exactly to the tests-only slice; now it is a
    # fragment of the product owner's clause and defers there.
    ("exact_to_fragment", {
        ("s0", _FRAGMENT): ([_owner("t1", "s1")], [_owner("t1", "s1")]),
    }),
])
def test_tests_only_owner_beside_a_product_owner_moves_only_owner_ids(
    case: str, owners: dict,
):
    rendered = _render(case)
    golden = _golden(case)

    # Every model-facing rendering is today's.
    for key in ("attack_authority_artifact", "runtime_block", "issue_text"):
        assert rendered[key] == golden[key], key
    # The audit view differs only in the owner lists.
    new_view = json.loads(rendered["audit_view"])
    old_view = json.loads(golden["audit_view"])
    assert "kept_active_requirements" not in new_view
    assert new_view["active_slices"] == old_view["active_slices"]
    assert _deferred_keys(new_view) == _deferred_keys(old_view) == set(owners)
    assert [
        (item["source_slice_id"], item["requirement_ref"])
        for item in new_view["deferred_requirements"]
    ] == [
        (item["source_slice_id"], item["requirement_ref"])
        for item in old_view["deferred_requirements"]
    ]
    for item in new_view["deferred_requirements"]:
        key = (item["source_slice_id"], item["requirement_ref"])
        assert (
            item["downstream_owners"], item["completion_owners"],
        ) == owners[key]
    assert new_view != old_view


@pytest.mark.parametrize("case", [
    case for case in _cases() if case.startswith("kept_")
] + ["middle_chain", "middle_fragment", "middle_branches", "exact_to_fragment"])
def test_view_is_never_narrower_than_today(case: str):
    new_view = json.loads(_render(case)["audit_view"])
    old_view = json.loads(_golden(case)["audit_view"])

    assert _deferred_keys(new_view) <= _deferred_keys(old_view)
    old_active = {
        item["slice_id"]: item["requirement_refs"]
        for item in old_view["active_slices"]
    }
    for item in new_view["active_slices"]:
        assert set(old_active[item["slice_id"]]) <= set(item["requirement_refs"])


# ---- The rule: exact loop ----


def test_clause_shared_only_with_a_later_tests_only_slice_stays_active():
    owned = _owned("kept_exact")

    assert owned.deferred_requirements == ()
    assert _active(owned) == {"s0": [_OWN, _CONTAINER]}
    assert owned.kept_active_requirements == (
        breach_mod.BreachKeptActiveRequirement(
            requirement_ref=_CONTAINER,
            source_slice_id="s0",
            unfiltered_owners=(
                breach_mod.BreachClassifiedOwner("t1", "s1", "tests_only"),
            ),
        ),
    )
    view = breach_mod._authority_audit_view(owned)
    assert view["kept_active_requirements"] == [{
        "requirement_ref": _CONTAINER,
        "source_slice_id": "s0",
        "unfiltered_owners": [
            {"tier_id": "t1", "slice_id": "s1", "write_class": "tests_only"},
        ],
    }]
    root_view = breach_mod._root_only_attack_authority(owned)
    assert root_view["slices"][0]["requirement_refs"] == [_OWN, _CONTAINER]


def test_tests_only_tier_keeps_the_clause_in_its_own_view():
    owned = _owned("kept_tests_only_tier")

    assert owned.deferred_requirements == ()
    assert owned.kept_active_requirements == ()
    assert _active(owned) == {"s1": [_CONTAINER]}
    assert _render("kept_tests_only_tier") == _golden("kept_tests_only_tier")


def test_mixed_product_and_test_slice_stays_an_owner():
    owned = _owned("mixed_owner")

    owner = breach_mod.BreachRequirementOwner("t1", "s1")
    assert owned.deferred_requirements == (breach_mod.BreachDeferredRequirement(
        requirement_ref=_CONTAINER,
        source_slice_id="s0",
        downstream_owners=(owner,),
        completion_owners=(owner,),
    ),)
    assert owned.kept_active_requirements == ()


def _two_tier(paths: tuple[str, ...], creates: tuple[str, ...] = ()) -> TierDAG:
    return TierDAG(tiers=(
        _tier("t0", _slice("s0", (_OWN, _CONTAINER))),
        _tier("t1", _slice("s1", (_CONTAINER,), paths, creates),
              depends_on=("t0",)),
    ))


def _owned_dag(dag: TierDAG, tier_id: str = "t0", cwd: str = _CHECKOUT):
    spec = _spec(dag)
    return breach_mod._apply_requirement_completion_ownership(
        _authority(spec, tier_id), spec, cwd=cwd,
    )


@pytest.mark.parametrize(("paths", "creates"), [
    (("../outside.py",), ()),
    (("/srv/outside.py",), ()),
    (("planner.py",), ("../escape.py",)),
    ((), ()),
])
def test_unclassifiable_later_slice_is_not_an_owner(paths, creates):
    owned = _owned_dag(_two_tier(paths, creates))

    assert owned.deferred_requirements == ()
    assert _active(owned) == {"s0": [_OWN, _CONTAINER]}
    (row,) = owned.kept_active_requirements
    assert row.unfiltered_owners == (
        breach_mod.BreachClassifiedOwner("t1", "s1", "unclassified"),
    )


def test_classifier_error_of_any_kind_is_unclassified(monkeypatch):
    def broken(**_kwargs):
        raise RuntimeError("symlink loop")

    monkeypatch.setattr(breach_mod, "_tier_declared_test_paths", broken)
    owned = _owned_dag(_two_tier(("planner.py",)))

    assert owned.deferred_requirements == ()
    (row,) = owned.kept_active_requirements
    assert row.unfiltered_owners[0].write_class == "unclassified"


@pytest.mark.parametrize(("paths", "creates", "expected"), [
    (("tests/test_planner.py",), (), "tests_only"),
    (("test_root.py", "tests/test_planner.py"), (), "tests_only"),
    (("planner_test.go",), (), "tests_only"),
    (("planner.test.js",), (), "tests_only"),
    (("planner.spec.ts",), (), "tests_only"),
    ((), ("tests/test_new.py",), "tests_only"),
    (("tests/",), (), "tests_only"),
    (("tests/*.rs",), (), "tests_only"),
    (("**/*_test.go",), (), "tests_only"),
    (("src/planner.rs",), (), "product"),
    (("src/",), (), "product"),
    (("planner.py",), ("tests/test_planner.py",), "product"),
    # A test file plus a build manifest is product under the classifier: the
    # slice keeps today's deferral.
    (("tests/test_planner.py", "pyproject.toml"), (), "product"),
])
def test_write_class_of_a_later_slice(paths, creates, expected):
    directive = _slice("s1", (), paths, creates).directive

    assert breach_mod._owner_write_class(
        directive, cwd=str(Path.cwd()),
    ) == expected
    owned = _owned_dag(_two_tier(paths, creates))
    if expected == "product":
        assert [d.requirement_ref for d in owned.deferred_requirements] == [
            _CONTAINER,
        ]
        assert owned.kept_active_requirements == ()
    else:
        assert owned.deferred_requirements == ()
        assert [r.requirement_ref for r in owned.kept_active_requirements] == [
            _CONTAINER,
        ]


def test_clause_defers_to_the_product_owner_not_the_terminal_tests_only_tier():
    owned = _owned("middle_chain")

    product = breach_mod.BreachRequirementOwner("t1", "s1")
    assert {
        record.requirement_ref: (
            record.downstream_owners, record.completion_owners,
        )
        for record in owned.deferred_requirements
    } == {
        _OWN: ((product,), (product,)),
        _CONTAINER: ((product,), (product,)),
    }
    assert owned.kept_active_requirements == ()


def test_product_and_tests_only_sibling_branches_complete_on_product_only():
    owned = _owned("middle_branches")

    product = breach_mod.BreachRequirementOwner("t1", "s1")
    (record,) = owned.deferred_requirements
    assert record.downstream_owners == record.completion_owners == (product,)


def test_two_explicit_checkouts_agree(tmp_path):
    dag = _cases()["middle_chain"][0]

    assert _owned_dag(dag) == _owned_dag(dag, cwd=str(tmp_path))


def test_a_call_without_the_checkout_is_refused():
    spec = _spec(_cases()["middle_chain"][0])

    with pytest.raises(TypeError, match="cwd"):
        breach_mod._apply_requirement_completion_ownership(
            _authority(spec, "t0"), spec,
        )


def test_kept_row_moves_no_signed_byte():
    dag, tier_id, intent = _cases()["kept_exact"]
    spec = _spec(dag, intent)
    plan_before = hash_record(spec.tier_dag)
    spec_before = hash_record(spec)
    authority = _authority(spec, tier_id)
    owned = breach_mod._apply_requirement_completion_ownership(
        authority, spec, cwd=_CHECKOUT,
    )

    assert owned.kept_active_requirements
    assert hash_record(spec.tier_dag) == plan_before
    assert hash_record(spec) == spec_before
    assert owned.encoded == authority.encoded
    assert owned.digest == authority.digest
    assert owned.slices == authority.slices
    assert owned.payload() == authority.payload()


def test_filter_that_would_defer_more_than_today_fails_closed(monkeypatch):
    original = breach_mod._contained_requirement_fragments

    def wider_on_filtered_call(authority, spec, owners_by_ref, exact_deferred):
        found = dict(original(authority, spec, owners_by_ref, exact_deferred))
        if _CONTAINER not in owners_by_ref:
            found[("s0", _OWN)] = (breach_mod.BreachRequirementOwner("t1", "s1"),)
        return found

    monkeypatch.setattr(
        breach_mod, "_contained_requirement_fragments", wider_on_filtered_call,
    )
    with pytest.raises(ValueError, match="requirement ownership filter"):
        _owned("kept_exact")


# ---- The rule: fragment loop ----


def test_fragment_of_a_tests_only_clause_stays_active():
    owned = _owned("kept_fragment")

    assert owned.deferred_requirements == ()
    assert _active(owned) == {"s0": [_OWN, _FRAGMENT]}
    assert owned.kept_active_requirements == (
        breach_mod.BreachKeptActiveRequirement(
            requirement_ref=_FRAGMENT,
            source_slice_id="s0",
            unfiltered_owners=(
                breach_mod.BreachClassifiedOwner("t1", "s1", "tests_only"),
            ),
        ),
    )


def test_exact_clause_of_a_tests_only_owner_becomes_a_fragment_of_a_product_owner():
    owned = _owned("exact_to_fragment")

    product = breach_mod.BreachRequirementOwner("t1", "s1")
    assert owned.deferred_requirements == (breach_mod.BreachDeferredRequirement(
        requirement_ref=_FRAGMENT,
        source_slice_id="s0",
        downstream_owners=(product,),
        completion_owners=(product,),
    ),)
    assert owned.kept_active_requirements == ()
    assert _active(owned) == {"s0": [_OWN]}


def test_fragment_inside_a_kept_clause_stays_active_beside_a_product_container():
    assert _FRAGMENT in _INNER_CONTAINER and _INNER_CONTAINER in _CONTAINER
    owned = _owned("kept_fixpoint")

    assert owned.deferred_requirements == ()
    assert _active(owned) == {"s0": [_CONTAINER, _FRAGMENT]}
    assert owned.kept_active_requirements == (
        breach_mod.BreachKeptActiveRequirement(
            requirement_ref=_CONTAINER,
            source_slice_id="s0",
            unfiltered_owners=(
                breach_mod.BreachClassifiedOwner("t1", "s1", "tests_only"),
            ),
        ),
        # Kept by the fragment rule's fixpoint, not for want of a product
        # owner: the row lists the product owner.
        breach_mod.BreachKeptActiveRequirement(
            requirement_ref=_FRAGMENT,
            source_slice_id="s0",
            unfiltered_owners=(
                breach_mod.BreachClassifiedOwner("t1", "s1", "tests_only"),
                breach_mod.BreachClassifiedOwner("t2", "s2", "product"),
            ),
        ),
    )


def test_prose_mask_never_cuts_a_kept_clause_around_a_deferred_fragment():
    owned = _owned("kept_around_deferred")

    # The fragment stays deferred to its product owner; the clause around it
    # is active verbatim and its prose is shown whole.
    assert [
        (d.requirement_ref, d.downstream_owners)
        for d in owned.deferred_requirements
    ] == [(_FRAGMENT, (breach_mod.BreachRequirementOwner("t2", "s2"),))]
    assert _active(owned) == {"s0": [_OWN, _CONTAINER]}
    assert breach_mod._without_deferred_requirement_text(
        owned, _CONTAINER,
    ) == _CONTAINER
    assert _CONTAINER in breach_mod._attack_authority_issue_text(owned)
    runtime = json.loads(
        breach_mod._authority_runtime_block(owned).splitlines()[-1]
    )
    assert _CONTAINER in json.dumps(runtime, ensure_ascii=False)
    assert "[exact requirement deferred" not in json.dumps(runtime)


def test_bound_location_catalog_around_a_kept_clause_and_a_deferred_fragment():
    from assay.primitives.review import _apply_bound_location_catalog

    owned = _owned("kept_around_deferred")
    assert [r.requirement_ref for r in owned.kept_active_requirements] == [
        _CONTAINER,
    ]
    assert {
        (d.source_slice_id, d.requirement_ref, d.completion_owners)
        for d in owned.deferred_requirements
    } == {("s0", _FRAGMENT, (breach_mod.BreachRequirementOwner("t2", "s2"),))}
    assert _active(owned) == {"s0": [_OWN, _CONTAINER]}
    oracles = {
        "season-check": "an unknown season is refused",
        "full-watering": "the menu option ends with a printed count",
        "frost-only": "no bed is dry once it freezes",
    }
    attacks = tuple(
        dataclasses.replace(
            _attack(attack_id), attack_spec=AttackSpec("setup", "stimulus", oracle),
        )
        for attack_id, oracle in oracles.items()
    )
    structural = breach_mod._validate_attack_authority_verdict(
        authority=owned,
        breaker_findings=attacks,
        verdict=_authority_verdict(
            _compatible("season-check", _OWN),
            _compatible("full-watering", _CONTAINER),
            _compatible("frost-only", _FRAGMENT),
        ),
    )
    packet = breach_mod._build_attack_entailment_artifact(
        owned, attacks, structural.records,
    )
    catalog = breach_mod._attack_entailment_bound_location_catalog(
        authority=owned,
        breaker_findings=attacks,
        structural_admission=structural,
        artifact_bytes=packet,
        artifact_ref=ContentHash("sha256:" + hashlib.sha256(packet).hexdigest()),
    )
    assert catalog is not None

    # The kept clause is an entry at its active index; the clause deferred to
    # a product owner is in no entry and no further decoded text, although
    # its words are shown inside the kept clause.
    assert {
        (entry.finding_id, entry.location, entry.decoded)
        for entry in catalog.entries
    } == {
        ("season-check", "attack:season-check:oracle", oracles["season-check"]),
        ("season-check", "requirement:s0:0", _OWN),
        (
            "full-watering",
            "attack:full-watering:oracle",
            oracles["full-watering"],
        ),
        ("full-watering", "requirement:s0:1", _CONTAINER),
    }
    shown = packet.decode("utf-8")
    assert _FRAGMENT in shown
    assert _FRAGMENT not in catalog.other_decoded

    def cite(attack_id: str, location: str, excerpt: str):
        return _apply_bound_location_catalog(
            {"findings": [{"id": attack_id, "evidence": [{
                "source_id": "artifact",
                "kind": "requirement",
                "location": location,
                "excerpt": excerpt,
            }]}]},
            catalog=catalog,
            artifact_text=shown,
            full_prompt_artifact=shown,
            retained_artifact_text=shown,
        )

    # Quoting the deferred words at the kept clause's location cites the kept
    # clause: the excerpt becomes the kept clause's bytes, never the fragment.
    repaired, report = cite("full-watering", "requirement:s0:1", _FRAGMENT)
    assert [
        (action["location"], action["excerpt_form"])
        for action in report["actions"]
    ] == [("requirement:s0:1", "fragment_of_bound")]
    assert repaired["findings"][0]["evidence"][0]["excerpt"] == _CONTAINER
    # At another clause's location the deferred words are other source text.
    unchanged, report = cite("season-check", "requirement:s0:0", _FRAGMENT)
    assert report["actions"] == []
    assert [item["reason"] for item in report["declined"]] == [
        "excerpt_is_other_source_text",
    ]
    assert unchanged["findings"][0]["evidence"][0]["excerpt"] == _FRAGMENT
    # The attack that cites only the deferred clause has nothing to cite at.
    _, report = cite("frost-only", "requirement:s0:2", _FRAGMENT)
    assert report["actions"] == [] and report["declined"] == []


# ---- What stays as it is ----


def test_blocked_attack_names_a_tests_only_tier_and_is_proposed_there():
    """Pin today's deferral of a blocked failed attack: a tests-only
    destination is still proposed (its write scope is unchanged)."""

    dag = TierDAG(tiers=(
        _tier("t0", _slice("s0", (_OWN, _CONTAINER), ("planner.py",))),
        _tier("t1", _slice("s1", (_CONTAINER,), _TESTS_ONLY),
              depends_on=("t0",)),
    ))
    spec = _spec(dag)
    plain = _authority(spec, "t0")
    owned = breach_mod._apply_requirement_completion_ownership(
        plain, spec, cwd=_CHECKOUT,
    )
    outcome = breach_mod._validate_attack_authority_verdict(
        authority=owned,
        breaker_findings=(_attack("watering-order"),),
        verdict=_authority_verdict(_compatible("watering-order", _CONTAINER)),
    )
    (record,) = outcome.records
    results = []
    for authority in (plain, owned):
        results.append(breach_mod._blocked_attack_deferral_with_reason(
            capability=True,
            authority=authority,
            spec=spec,
            round_number=0,
            block_reason_ids=("watering-order",),
            block_reason={"attack_reasons": [{
                "attack_id": "watering-order",
                "reason_kind": "cannot_fix",
                "reason_source": "defaulted",
            }]},
            admitted_ids_all_rounds=frozenset({"watering-order"}),
            owed_ids=frozenset(),
            finding=_attack("watering-order"),
            admission_record=record,
            load_report=lambda: "BLOCKED: the fix belongs in tests/test_planner.py.",
            load_attack_test_text=lambda: "",
            test_files_rel=("tests/test_breach.py",),
        ))

    assert results[0] == results[1]
    proposal, reason = results[1]
    assert reason is None
    assert proposal is not None
    assert proposal["destination_tier_id"] == "t1"


# ---- The breach run ----


_MAIN_CLAUSE = "The lantern counter rounds a partial charge up to the next whole unit."
_MAIN_HELPER = "Add the charge display helper in the current tier."
_MAIN_OTHER = "The lantern log keeps one line per charge."
_MAIN_ISSUE = f"Lantern charge task. {_MAIN_CLAUSE} {_MAIN_HELPER} {_MAIN_OTHER}"


def _main_dag(later: str) -> TierDAG:
    current = _slice(
        "source-fix", (_MAIN_CLAUSE, _MAIN_HELPER), ("file",),
        intent="Add the helper.",
    )
    if later == "tests_only":
        tiers = (
            _tier("t0", current),
            _tier("t1", _slice(
                "check-only", (_MAIN_CLAUSE,), ("tests/test_file.py",),
            ), depends_on=("t0",)),
        )
    else:
        tiers = (
            _tier("t0", current),
            _tier("t1", _slice(
                "more", (_MAIN_CLAUSE,), ("lib/more.py",),
            ), depends_on=("t0",)),
            _tier("t2", _slice(
                "check-only", (_MAIN_OTHER,), ("tests/test_more.py",),
            ), depends_on=("t1",)),
        )
    return TierDAG(tiers=tiers)


def _main_audit_golden() -> str:
    """The audit view of the main run's authority (unrelated tests-only)."""

    dag = _main_dag("unrelated")
    spec = _spec(dag, _MAIN_ISSUE)
    owned = breach_mod._apply_requirement_completion_ownership(
        _authority(spec, "t0"), spec, cwd=_CHECKOUT,
    )
    return json.dumps(breach_mod._authority_audit_view(owned), sort_keys=True)


def _run_main(tmp_path, monkeypatch, later: str):
    from .test_workflows_breach import (
        ScriptedBackend,
        _breaker_clean,
        _patch_backend,
        _patch_successful_shipping_gate,
        _setup_corpus,
    )

    dag = _main_dag(later)
    current = dag.topo_order()[0].slices[0].directive
    corpus, diff = _setup_corpus(tmp_path, intent=_MAIN_ISSUE, tier_dag=dag)
    encoded, digest = breach_mod.encode_breach_authority(
        tier_id="t0",
        issue_text=_MAIN_ISSUE,
        slice_directives=(current,),
    )
    authority_path = tmp_path / "ownership-authority.json"
    authority_path.write_bytes(encoded)
    scripted = ScriptedBackend([_breaker_clean()])
    _patch_backend(monkeypatch, scripted)
    _patch_successful_shipping_gate(monkeypatch)
    monkeypatch.chdir(tmp_path)
    code = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        "--authority-file", str(authority_path),
        "--authority-digest", digest,
        "--issue-text", _MAIN_ISSUE,
    ])
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    return code, scripted, summary


def test_breach_run_attacks_a_clause_whose_later_owner_is_tests_only(
    tmp_path, monkeypatch,
):
    code, scripted, summary = _run_main(tmp_path, monkeypatch, "tests_only")

    assert code == 0
    breaker_prompt = scripted.calls[0].user
    assert _MAIN_CLAUSE in breaker_prompt
    view = summary["authority_view"]
    assert view["active_slices"] == [{
        "slice_id": "source-fix",
        "requirement_refs": [_MAIN_CLAUSE, _MAIN_HELPER],
    }]
    assert view["deferred_requirements"] == []
    assert view["kept_active_requirements"] == [{
        "requirement_ref": _MAIN_CLAUSE,
        "source_slice_id": "source-fix",
        "unfiltered_owners": [{
            "tier_id": "t1",
            "slice_id": "check-only",
            "write_class": "tests_only",
        }],
    }]


def test_breach_run_without_a_tests_only_carrier_writes_todays_view(
    tmp_path, monkeypatch,
):
    code, scripted, summary = _run_main(tmp_path, monkeypatch, "unrelated")

    assert code == 0
    assert _MAIN_CLAUSE not in scripted.calls[0].user
    assert json.dumps(summary["authority_view"], sort_keys=True) == (
        _golden("main_unrelated")["audit_view"]
    )
    assert _main_audit_golden() == _golden("main_unrelated")["audit_view"]


def test_breach_run_ends_in_setup_error_when_the_filter_guard_fires(
    tmp_path, monkeypatch,
):
    original = breach_mod._contained_requirement_fragments

    def wider_on_filtered_call(authority, spec, owners_by_ref, exact_deferred):
        found = dict(original(authority, spec, owners_by_ref, exact_deferred))
        if _MAIN_CLAUSE not in owners_by_ref:
            found[("source-fix", _MAIN_HELPER)] = (
                breach_mod.BreachRequirementOwner("t1", "check-only"),
            )
        return found

    monkeypatch.setattr(
        breach_mod, "_contained_requirement_fragments", wider_on_filtered_call,
    )
    code, scripted, summary = _run_main(tmp_path, monkeypatch, "tests_only")

    assert code != 0
    assert summary["status"] == "setup_error"
    assert scripted.calls == []


def _golden_record() -> dict[str, dict[str, str]]:
    """Render every fixture; used once to write the golden file."""

    record = {case: _render(case) for case in _cases()}
    record["main_unrelated"] = {"audit_view": _main_audit_golden()}
    return record


def test_golden_file_names_every_fixture():
    assert set(json.loads(_GOLDEN.read_text(encoding="utf-8"))) == (
        set(_cases()) | {"main_unrelated"}
    )
