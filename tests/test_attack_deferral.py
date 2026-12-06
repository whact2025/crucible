# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The pure rules that pick the tier a failed attack is deferred to."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from assay import ImplementationDirective, Slice, Tier, TierDAG

from crucible.workflows import _attack_deferral as ad


def _directive(slice_id: str, scope=(), creates=()) -> ImplementationDirective:
    return ImplementationDirective(
        slice_id=slice_id,
        intent="Build the slice.",
        files_in_scope=tuple(scope),
        creates_paths=tuple(creates),
        verify_mode="tests",
        blast_radius={"max_files": 4},
    )


def _tier(tier_id: str, depends_on=(), scope=(), creates=()) -> Tier:
    return Tier(
        tier_id=tier_id,
        slices=(Slice(id=f"s-{tier_id}", directive=_directive(
            f"s-{tier_id}", scope, creates,
        )),),
        depends_on=tuple(depends_on),
    )


def _chain() -> TierDAG:
    return TierDAG(tiers=(
        _tier("t0", creates=("quill/store.py", "tests/test_store.py")),
        _tier(
            "t1", ("t0",),
            scope=("quill/engine.py", "quill/settings.py", "tests/test_settings.py"),
            creates=("tests/test_store_flow.py",),
        ),
        _tier("t2", ("t1",), scope=("quill/report.py",)),
    ))


def _paths(dag: TierDAG) -> tuple[ad.TierPaths, ...]:
    return ad.tier_paths_from_dag(dag.topo_order())


def test_candidate_classes_equal_the_breach_constant() -> None:
    from crucible.workflows import breach

    assert ad.CANDIDATE_CLASSIFICATIONS == (
        breach._BREACH_ENTAILMENT_CANDIDATE_CLASSIFICATIONS
    )
    assert ad.TERMINAL_REPORT_MAX_BYTES == (
        breach._BREACH_DEFENDER_REPORT_MAX_BYTES
    )


@pytest.mark.parametrize("dag", [
    _chain(),
    TierDAG(tiers=(
        _tier("a"), _tier("b", ("a",)), _tier("c", ("a",)),
        _tier("d", ("b", "c")),
    )),
    TierDAG(tiers=(_tier("a"), _tier("b"), _tier("c", ("a",)))),
])
def test_strict_descendants_match_the_requirement_ownership_walk(
    dag, tmp_path,
) -> None:
    from crucible.workflows import breach

    paths = _paths(dag)
    for tier in dag.tiers:
        authority = breach.BreachAuthority(
            digest="sha256:" + "0" * 64,
            tier_id=tier.tier_id,
            issue_text="issue",
            slices=(breach.BreachAuthoritySlice(
                "probe", {"requirement_refs": ["probe clause"]},
            ),),
            encoded=b"{}",
        )
        # The ownership walk defers a clause exactly to strict descendants.
        probe_dag = TierDAG(tiers=tuple(
            Tier(
                tier_id=t.tier_id,
                slices=(Slice(id=f"x-{t.tier_id}", directive=ImplementationDirective(
                    slice_id=f"x-{t.tier_id}",
                    intent="i",
                    files_in_scope=(f"x-{t.tier_id}.py",),
                    creates_paths=(),
                    verify_mode="tests",
                    blast_radius={"max_files": 1},
                    requirement_refs=("probe clause",),
                )),),
                depends_on=t.depends_on,
            )
            for t in dag.tiers
        ))

        class _Spec:
            tier_dag = probe_dag

        owned = breach._apply_requirement_completion_ownership(
            authority, _Spec(), cwd=str(tmp_path),
        )
        walked = {
            owner.tier_id
            for item in owned.deferred_requirements
            for owner in item.downstream_owners
        }
        assert walked == set(ad.strict_descendants(paths, tier.tier_id))


@pytest.mark.parametrize(("text", "expected"), [
    ("needs quill/engine.py changed", {"quill/engine.py"}),
    ("edit /work/root/quill/engine.py first", {"quill/engine.py"}),
    ("edit engine.py first", {"quill/engine.py"}),
    ("edit store_flow.py and engine.py", {"quill/engine.py"}),
    ("see quill/settings.py, then", {"quill/settings.py"}),
    ("see quill\\settings.py.", {"quill/settings.py"}),
    ("anything under quill/report/ is fine", set()),
])
def test_named_plan_paths(text, expected) -> None:
    plan = {
        "quill/store.py", "quill/engine.py", "quill/settings.py",
        "tests/test_settings.py", "tests/test_store_flow.py", "pkg/",
    }
    assert ad.named_plan_paths(text, plan, ("tests/test_breach.py",)) == (
        frozenset(expected)
    )


def test_ambiguous_bare_name_and_directory_entry() -> None:
    plan = {"quill/settings.py", "other/settings.py", "pkg/"}
    assert ad.named_plan_paths("settings.py", plan, ()) == frozenset()
    assert ad.named_plan_paths("pkg/mod.py", plan, ()) == frozenset({"pkg/"})


@pytest.mark.parametrize("text", [
    "tests/test_breach.py fails",
    "tests/test_breach.py::test_x fails",
    "test_breach.py fails",
    "/work/tests/test_breach.py fails",
])
def test_generated_test_file_never_names_a_path(text) -> None:
    tiers = (
        ad.TierPaths("t0", (), ("quill/store.py",)),
        ad.TierPaths("t1", ("t0",), ("tests/",)),
    )
    assert ad.deferral_destination(
        tiers, "t0", {"defender_report": text}, ("tests/test_breach.py",),
    ) is None


@pytest.mark.parametrize(("report", "expected"), [
    ("needs quill/report.py", "t2"),
    ("needs quill/report.py and quill/settings.py", "t1"),
    ("needs quill/store.py", None),
    ("nothing named", None),
])
def test_deferral_destination_in_a_chain(report, expected) -> None:
    tiers = _paths(_chain())
    found = ad.deferral_destination(
        tiers, "t0", {"defender_report": report}, ("tests/test_breach.py",),
    )
    assert (found.tier_id if found else None) == expected
    if found is not None:
        assert ad.destination_from_named(
            tiers, "t0", found.named_paths,
        ) == expected
        assert found.name_sources == ("defender_report",)


def test_last_tier_and_non_descendant_have_no_destination() -> None:
    tiers = _paths(_chain())
    assert ad.deferral_destination(
        tiers, "t2", {"defender_report": "quill/engine.py"}, (),
    ) is None
    siblings = _paths(TierDAG(tiers=(
        _tier("t0", creates=("quill/store.py",)),
        _tier("t1", scope=("quill/engine.py",)),
    )))
    assert ad.deferral_destination(
        siblings, "t0", {"defender_report": "quill/engine.py"}, (),
    ) is None


def test_attack_test_alone_can_name_the_destination() -> None:
    found = ad.deferral_destination(
        _paths(_chain()), "t0",
        {"defender_report": "", "attack_test": "open('quill/settings.py')"},
        ("tests/test_breach.py",),
    )
    assert found is not None
    assert found.tier_id == "t1"
    assert found.name_sources == ("attack_test",)


def test_payload_order_is_the_dag_fifo_order() -> None:
    # Ready-set order differs between a FIFO queue and a lowest-index pick.
    dag = TierDAG(tiers=(
        _tier("a"), _tier("b"), _tier("c", ("b",)), _tier("d", ("a", "b")),
        _tier("e", ("a",)),
    ))
    payload = json.loads(json.dumps([
        {
            "tier_id": tier.tier_id,
            "depends_on": list(tier.depends_on),
            "slices": [{
                "directive": {
                    "files_in_scope": list(s.directive.files_in_scope),
                    "creates_paths": list(s.directive.creates_paths),
                },
            } for s in tier.slices],
        }
        for tier in dag.tiers
    ]))
    assert ad.tier_paths_from_payload(payload) == _paths(dag)
    # A lowest-index pick would give a, b, c, d, e.
    assert [t.tier_id for t in _paths(dag)] == ["a", "b", "e", "c", "d"]


def _record(**overrides) -> dict:
    record = {
        "schema_version": ad.ATTACK_DEFERRAL_SCHEMA,
        "attack_id": "intent_store_reset_flag_boundary",
        "source_tier_id": "t0",
        "source_round": 0,
        "destination_tier_id": "t1",
        "named_paths": ["quill/engine.py"],
        "name_sources": ["defender_report"],
        "reason_kind": "defender_blocked",
        "block_reason_kind": "cannot_fix",
        "block_reason_source": "typed",
        "tier_dag_digest": "sha256:" + "1" * 64,
        "finding": {
            "id": "intent_store_reset_flag_boundary",
            "severity": "High",
            "category": "correctness",
            "criterion_id": "correctness",
            "suggested_action": None,
            "evidence": [{
                "kind": "source_excerpt", "location": "quill/store.py",
                "excerpt": "+new", "source_id": "artifact",
            }],
            "attack_spec": {
                "setup": "Create a store.", "stimulus": "Run with --purge.",
                "oracle": "The store is empty before any input is read.",
            },
        },
        "admission_record": {
            "attack_id": "intent_store_reset_flag_boundary",
            "classification": "compatible",
            "entailment": "entailed",
            "requirement_bindings": [{
                "slice_id": "s-t0", "requirement_index": 0,
                "requirement_ref": (
                    "Running with --purge must empty the store before "
                    "reading any input."
                ),
            }],
        },
        "report_sha256": "a" * 64,
        "attack_test_sha256": None,
        "status": "pending",
        "status_reason": None,
        "observed_by_run": None,
    }
    record.update(overrides)
    return record


def test_validate_record_round_trip_and_rejections() -> None:
    assert ad.validate_record(_record()) == _record()
    for bad in (
        {k: v for k, v in _record().items() if k != "status"},
        {**_record(), "extra": 1},
        _record(source_round="0"),
        _record(schema_version="other"),
        _record(named_paths=[]),
        _record(named_paths=["b", "a"]),
        _record(destination_tier_id="t0"),
        _record(status="observed"),
        _record(block_reason_kind="other"),
        _record(report_sha256="zz"),
    ):
        with pytest.raises(ValueError):
            ad.validate_record(bad)
    broken = _record()
    broken["admission_record"] = {
        **broken["admission_record"], "requirement_bindings": [],
    }
    with pytest.raises(ValueError):
        ad.validate_record(broken)


def test_ledger_round_trip_and_failures(tmp_path: Path) -> None:
    path = ad.ledger_path(tmp_path)
    assert path == tmp_path / "attack_deferrals" / "ledger.v1.json"
    assert ad.load_ledger(path) == ()
    assert not path.parent.exists()
    ad.write_ledger(path, [_record(source_tier_id="t0"), _record(
        source_tier_id="ta", attack_id="other_attack",
        finding={**_record()["finding"], "id": "other_attack"},
        admission_record={
            **_record()["admission_record"], "attack_id": "other_attack",
        },
    )])
    loaded = ad.load_ledger(path)
    assert [r["source_tier_id"] for r in loaded] == ["t0", "ta"]
    assert not list(path.parent.glob(".ledger.*"))
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError):
        ad.load_ledger(path)
    doubled = {"schema_version": ad.LEDGER_SCHEMA, "records": [_record(), _record()]}
    path.write_text(json.dumps(doubled), encoding="utf-8")
    with pytest.raises(ValueError):
        ad.load_ledger(path)
    with pytest.raises(ValueError):
        ad.write_ledger(path, [_record(), _record()])


def _round(admitted: int, admissions: list[dict], **extra) -> dict:
    return {"admitted_findings": admitted, "authority_admissions": admissions, **extra}


def test_round_predicate_counts_only_admitted_records() -> None:
    record = _record(status="proposed")
    admitted = copy.deepcopy(record["admission_record"])
    not_entailed = {
        "attack_id": "nested_lock_split",
        "classification": "exact_root_recheck_routed",
        "entailment": "not_entailed",
        "requirement_bindings": [],
    }
    # One admitted attack beside a candidate-classified, not entailed one.
    assert ad.round_summaries_allow_deferral(
        [_round(1, [not_entailed, admitted])], record,
    ) is None
    other_entailed = {**not_entailed, "entailment": "entailed"}
    assert ad.round_summaries_allow_deferral(
        [_round(1, [other_entailed, admitted])], record,
    ) == "other_admitted_attack"
    assert ad.round_summaries_allow_deferral(
        [_round(2, [admitted])], record,
    ) == "multiple_admitted_attacks"
    assert ad.round_summaries_allow_deferral(
        [_round(1, [{**admitted, "classification": "compatible",
                     "requirement_bindings": []}])], record,
    ) == "admission_record_mismatch"


def test_report_and_test_text_extraction() -> None:
    transcript = json.dumps([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "BLOCKED: " + "é" * 20_000},
    ]).encode("utf-8")
    report = ad.terminal_report_from_transcript(transcript)
    assert report is not None
    assert len(report.encode("utf-8")) <= ad.TERMINAL_REPORT_MAX_BYTES
    assert ad.terminal_report_from_transcript(b"[]") is None
    diff = (
        "diff --git a/tests/test_breach.py b/tests/test_breach.py\n"
        "new file mode 100644\n--- /dev/null\n+++ b/tests/test_breach.py\n"
        "@@ -0,0 +1,2 @@\n+import quill.engine\n+def test_x(): pass\n"
    )
    blob = ad.added_file_bytes_from_diff(diff, "tests/test_breach.py")
    assert blob == b"import quill.engine\ndef test_x(): pass\n"
    assert ad.added_file_bytes_from_diff(diff, "other.py") is None
    assert ad.generated_test_text([blob, b"\xff"]) == (
        "import quill.engine\ndef test_x(): pass\n\n�"
    )


def test_report_extraction_equals_the_block_reason_reader() -> None:
    from types import SimpleNamespace

    from crucible.workflows import breach

    for transcript in (
        [{"role": "user", "content": "x"},
         {"role": "assistant", "content": "BLOCKED: " + "\u00e9" * 9_000}],
        [{"role": "assistant", "content": ["not", "text"]}],
        [{"role": "user", "content": "x"}],
        [],
    ):
        blob = json.dumps(transcript).encode("utf-8")
        corpus = SimpleNamespace(get_artifact=lambda _ref, blob=blob: blob)
        impl = SimpleNamespace(transcript_ref="sha256:" + "0" * 64)
        assert ad.terminal_report_from_transcript(blob) == (
            breach._terminal_assistant_report(corpus, impl)
        )
