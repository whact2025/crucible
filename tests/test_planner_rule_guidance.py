# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Planners are told every blocking rule they can break, in semantic form."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from assay.corpus.store import Corpus
from assay.types.policy import PlanPolicy

import crucible.rules as crucible_rules
from crucible.common import read_only_sources
from crucible.rubrics import load
from crucible.workflows import plan as workflow
from tests import test_plan_competition as harness
from tests.test_plan_competition_scope_paths import _compete
from tests.test_plan_review_response_retry import _Backend, _pass_response
from tests.test_workflows_plan_candidate_import import _candidate_payload, _spec

# Rules a planner is not told, each with the reason it cannot end a draft.
_UNSTATED = {
    "runner_path_prefix": "checks the root Spec's runners, which a planner does not author",
    "creates_declaration": "advisory only",
    "ungrounded_citation": "advisory only",
    "phantom_reference": "advisory only",
}

# The exact bytes every planner receives; a wording change updates this snapshot.
_GUIDANCE_SNAPSHOT = (
    "Crucible checks every plan against these rules before review; a plan that "
    "breaks any of them is rejected:\n"
    "- A slice intent mentions no file outside that slice's `files_in_scope` and "
    "`creates_paths` in any form: not by path, module name or file name, and not "
    "as context, ownership, contrast or negation (such as which slice owns a "
    "file, or that the slice leaves a file alone). Name another slice by its "
    "slice id only, and read-only evidence by its `reference_id` only. For this "
    "rule a file inside a directory of the write scope still counts as outside "
    "unless the file is listed itself; yet no file of the write scope, listed or "
    "inside a listed directory, may be a read-only reference of that slice. When "
    "a slice must edit a file, put that file in its write scope.\n"
    "- Every `files_in_scope` entry is an existing project path (a file, or a "
    "directory for a recursive scope), or a file that a slice in a tier this "
    "slice depends on creates. Every `creates_paths` "
    "entry is a new file that does not exist yet, never a directory. A slice "
    "that has read-only references writes each `files_in_scope` and "
    "`creates_paths` entry in exact project-relative form: relative, with no "
    "`\\`, no empty, `.` or `..` part, no repeated or trailing separator "
    "(`src`, not `src/`), and neither equal to the name of the project's own "
    "root directory nor starting with that name followed by a separator. Write "
    "paths stay inside the project, and `Slice.id` equals `directive.slice_id`.\n"
    "- No two slices create the same file; a later slice that changes a file an "
    "earlier slice creates lists it in `files_in_scope`.\n"
    "- Sibling slices of one tier share no write path.\n"
    "- `depends_on` names only tiers of the plan and forms no cycle.\n"
    "- `verify_mode` is one of `skip`, `build_only`, `tests` or `bench`.\n"
    "- When the root Spec limits where edits may happen, every write path lies "
    "inside that area.\n"
    "- When the root Spec limits where edits may happen, a slice intent never "
    "asks to delete a file outside that area.\n"
    "- Read-only references: at most 64 in the whole plan. Each names an existing "
    "regular UTF-8 text file of at most 2 MiB by its exact project-relative path, "
    "never a link of any kind (symbolic or hard), a file inside a version-control "
    "directory such as `.git` or a credential directory such as `.ssh`, an agent "
    "instruction file or an environment file. Its path contains no `*`, `?`, "
    "`[`, `]`, `\\` or control character. Its `sha256` is the file's "
    "current whole-file digest, and its line range lies inside the file with at "
    "most 16 KiB of excerpt. All references together, as Crucible records them "
    "for review (each excerpt JSON-escaped, with its path, digest, ids and line "
    "range), stay within 128 KiB, so keep the excerpts well below that. One "
    "`reference_id` always denotes the same evidence.\n"
    "- `build_settings` lists only build settings (Go build tags) that the root "
    "intent states as ones new code must be built under, each one tag word "
    "copied exactly as the root intent writes it, at most eight and each once, "
    "and never a word the Go toolchain itself sets (an operating system, an "
    "architecture, `cgo`, `ignore` or a Go release such as `go1.21`).\n"
    "- A plan records `build_settings` only for a project with a Go module or "
    "workspace (`go.mod` or `go.work`) at its root.\n"
    "Crucible also flags for review, without rejecting the plan:\n"
    "- A slice's `blast_radius.max_files` is at least the number of its "
    "distinct write paths."
)


def _rule_source(rule_id: str) -> str:
    return (Path(crucible_rules.__file__).parent / f"{rule_id}.py").read_text()


def _blocks(rule_id: str) -> bool:
    # Lexical over the rule module's source: a drift guard, not a run of the rule.
    return bool(re.search(r'severity="(Critical|High)"', _rule_source(rule_id)))


def test_each_stated_rule_maps_to_a_blocking_crucible_rule():
    stated = workflow._PLANNER_VALIDATION_RULES
    assert stated
    for rule_id, sentence in stated:
        assert rule_id in crucible_rules.available(), rule_id
        assert _blocks(rule_id), rule_id
        assert sentence.strip() and sentence in workflow.planner_rule_guidance()
    stated_ids = {rule_id for rule_id, _sentence in stated}
    assert stated_ids == set(crucible_rules.available()) - set(_UNSTATED)
    for rule_id, reason in _UNSTATED.items():
        assert rule_id in crucible_rules.available()
        if reason == "advisory only":
            assert not _blocks(rule_id), rule_id


def test_flagged_habits_map_to_non_blocking_findings_outside_the_rejected_list():
    guidance = workflow.planner_rule_guidance()
    rejected, _sep, flagged = guidance.partition("Crucible also flags")
    assert flagged
    assert workflow._PLANNER_REVIEW_HABITS
    for rule_id, finding_prefix, sentence in workflow._PLANNER_REVIEW_HABITS:
        assert rule_id in crucible_rules.available()
        source = _rule_source(rule_id)
        at = source.index(f'id=f"{finding_prefix}')
        severity = re.search(r'severity="(\w+)"', source[at:])
        assert severity is not None and severity.group(1) not in {"Critical", "High"}
        assert sentence in flagged and sentence not in rejected
    assert "max_files" not in rejected


def test_rules_are_stated_semantically_not_as_the_lexical_check():
    guidance = " ".join(workflow.planner_rule_guidance().split())
    lowered = guidance.lower()
    for shape in ("regular expression", "regex", "slash", "extension", "`/`"):
        assert shape not in lowered
    scope = dict(workflow._PLANNER_VALIDATION_RULES)["scope_covers_intent"]
    for form in ("path", "module name", "file name"):
        assert form in scope
    for use in ("context", "ownership", "negation"):
        assert use in scope
    assert "slice id" in scope and "`reference_id`" in scope
    references = dict(workflow._PLANNER_VALIDATION_RULES)["read_only_references"]
    assert str(read_only_sources.MAX_REFERENCES) in references
    assert "Medium" not in guidance and "Critical" not in guidance


def _bound_plan(tmp_path, padding):
    """Seven ordinary-code references and one padded line, in one slice."""
    from assay import ImplementationDirective, ReadOnlySourceReference, Slice, Tier, TierDAG

    line = b'    found = table.get("name", fallback="empty")  # keep\n'
    files = {f"src/part{index}.py": line * (15_000 // len(line)) for index in range(7)}
    files["src/padding.py"] = b"x" * padding + b"\n"
    references = []
    for path, blob in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(blob)
        references.append(ReadOnlySourceReference(
            reference_id=Path(path).stem, path=path,
            sha256="sha256:" + hashlib.sha256(blob).hexdigest(),
            start_line=1, end_line=blob.count(b"\n"),
        ))
    return TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(Slice(
        id="s0", directive=ImplementationDirective(
            slice_id="s0", intent="Use the evidence", files_in_scope=(),
            creates_paths=(), verify_mode="tests", blast_radius={},
            read_only_references=tuple(references),
        ),
    ),)),))


def _reference_findings(dag, root):
    from types import SimpleNamespace

    from assay import RuleContext
    from crucible.rules.read_only_references import read_only_references

    return read_only_references(
        SimpleNamespace(tier_dag=dag), RuleContext(workspace_root=root)
    )


def test_a_plan_that_keeps_the_stated_aggregate_bound_passes(tmp_path):
    stated = dict(workflow._PLANNER_VALIDATION_RULES)["read_only_references"]
    # The bound is stated as the record that is measured, not as excerpt bytes.
    assert "All excerpts together" not in stated
    assert "as Crucible records them for review" in stated
    assert f"within {read_only_sources.MAX_CONTEXT_BYTES // 1024} KiB" in stated
    limit = read_only_sources.MAX_CONTEXT_BYTES
    measured = len(read_only_sources.capture_read_only_sources(
        _bound_plan(tmp_path, 1), workspace_root=tmp_path,
    ))
    # Exactly at the stated bound: the plan keeps the rule and passes.
    at_bound = _bound_plan(tmp_path, 1 + limit - measured)
    assert len(read_only_sources.capture_read_only_sources(
        at_bound, workspace_root=tmp_path,
    )) == limit
    assert read_only_sources.collect_read_only_source_errors(
        at_bound, workspace_root=tmp_path,
    ) == ()
    assert _reference_findings(at_bound, tmp_path) == ()
    # One byte over the stated bound is the one candidate-wide finding.
    over = _bound_plan(tmp_path, 2 + limit - measured)
    assert [
        (finding.id, finding.evidence[0].location)
        for finding in _reference_findings(over, tmp_path)
    ] == [("read_only_source_invalid", "tier_dag.read_only_references")]


def test_the_reference_rule_never_seems_to_forbid_citing_an_ignore_file():
    stated = dict(workflow._PLANNER_VALIDATION_RULES)["read_only_references"]
    assert "version-control metadata" not in stated
    assert "a file inside a version-control directory such as `.git`" in stated
    # The path policy admits an ignore file and refuses the directory itself.
    assert read_only_sources._parts(".gitignore") == (".gitignore",)
    with pytest.raises(read_only_sources.SourceReferenceError):
        read_only_sources._parts(".git/config")


def test_the_reference_rule_names_every_kind_of_file_the_policy_refuses(tmp_path):
    stated = dict(workflow._PLANNER_VALIDATION_RULES)["read_only_references"]
    assert "a link of any kind (symbolic or hard)" in stated
    assert "a credential directory such as `.ssh`" in stated
    with pytest.raises(read_only_sources.SourceReferenceError):
        read_only_sources._parts(".ssh/known_hosts")
    # A hard-linked file is refused although it is a regular file.
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").hardlink_to(tmp_path / "a.py")
    with pytest.raises(read_only_sources.SourceReferenceError):
        read_only_sources._read_file(tmp_path, "a.py", None)


def test_a_file_inside_a_directory_scope_is_stated_as_outside(tmp_path):
    from assay import RuleContext

    from crucible.rules.scope_covers_intent import scope_covers_intent

    stated = dict(workflow._PLANNER_VALIDATION_RULES)["scope_covers_intent"]
    assert (
        "For this rule a file inside a directory of the write scope still counts "
        "as outside unless the file is listed itself; yet no file of the write "
        "scope, listed or inside a listed directory, may be a read-only reference "
        "of that slice." in stated
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "bar.py").write_text("")
    dag = _bound_plan(tmp_path, 1)
    directive = dag.tiers[0].slices[0].directive

    def planned(scope):
        slice_ = replace(dag.tiers[0].slices[0], directive=replace(
            directive, intent="Edit src/bar.py.", files_in_scope=scope,
            read_only_references=(),
        ))
        return replace(dag, tiers=(replace(dag.tiers[0], slices=(slice_,)),))

    def findings(scope):
        from types import SimpleNamespace

        return [
            finding.category
            for finding in scope_covers_intent(
                SimpleNamespace(tier_dag=planned(scope)),
                RuleContext(workspace_root=tmp_path),
            )
        ]

    assert findings(("src/",)) == ["scope_omits_referenced_path"]
    assert findings(("src/", "src/bar.py")) == []


def test_a_plan_that_keeps_the_directory_scope_sentences_passes_the_validator(
    tmp_path,
):
    from assay import ImplementationDirective, ReadOnlySourceReference, Slice, Tier, TierDAG

    from crucible.workflows._plan_validation import build_pre_review_candidate_validator

    for path in ("src/bar.py", "lib/baz.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("value = 1\n")

    def reference(path):
        blob = (tmp_path / path).read_bytes()
        return ReadOnlySourceReference(
            reference_id="ref-" + Path(path).stem, path=path,
            sha256="sha256:" + hashlib.sha256(blob).hexdigest(),
            start_line=1, end_line=1,
        )

    def plan(intent, scope, references):
        return TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(Slice(
            id="s", directive=ImplementationDirective(
                slice_id="s", intent=intent, files_in_scope=scope,
                creates_paths=(), verify_mode="tests",
                blast_radius={"max_files": len(scope)},
                read_only_references=references,
            ),
        ),)),))

    validator = build_pre_review_candidate_validator(spec=_spec(), project_root=tmp_path)
    assert "may be a read-only reference of that slice" in (
        workflow.planner_rule_guidance()
    )
    # Keeps every stated sentence: the edited file is listed, and the evidence
    # lies outside the write scope and is named by its reference_id.
    kept = plan(
        "Edit src/bar.py; see ref-baz.", ("src", "src/bar.py"),
        (reference("lib/baz.py"),),
    )
    assert validator(kept) == ()
    # Citing a file inside the scope directory breaks the stated sentence.
    cited = plan("Edit the module; see ref-bar.", ("src",), (reference("src/bar.py"),))
    assert [
        (finding.id, finding.evidence[0].location) for finding in validator(cited)
    ] == [("read_only_source_invalid__s__ref-bar", "t0.s.read_only_references")]


def test_a_directory_scope_written_as_stated_passes_with_outside_evidence(tmp_path):
    from assay import ImplementationDirective, ReadOnlySourceReference, Slice, Tier, TierDAG

    from crucible.workflows._plan_validation import build_pre_review_candidate_validator

    stated = dict(workflow._PLANNER_VALIDATION_RULES)["cited_path_exists"]
    # The sentence states the form the canonical-scope check accepts.
    assert (
        "A slice that has read-only references writes each `files_in_scope` and "
        "`creates_paths` entry in exact project-relative form" in stated
    )
    assert "(`src`, not `src/`)" in stated
    assert "written without a trailing separator" not in stated
    for path in ("src/bar.py", "lib/baz.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("value = 1\n")
    blob = (tmp_path / "lib/baz.py").read_bytes()
    evidence = ReadOnlySourceReference(
        reference_id="ref-baz", path="lib/baz.py",
        sha256="sha256:" + hashlib.sha256(blob).hexdigest(),
        start_line=1, end_line=1,
    )

    def plan(scope):
        return TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(Slice(
            id="s", directive=ImplementationDirective(
                slice_id="s", intent="Edit the package; see ref-baz.",
                files_in_scope=scope, creates_paths=(), verify_mode="tests",
                blast_radius={"max_files": 1}, read_only_references=(evidence,),
            ),
        ),)),))

    validator = build_pre_review_candidate_validator(spec=_spec(), project_root=tmp_path)
    # The directory written as the sentence states keeps its outside evidence.
    assert validator(plan(("src",))) == ()
    # The form the sentence rules out is what the canonical-scope check refuses.
    assert [
        (finding.id, finding.evidence[0].location)
        for finding in validator(plan(("src/",)))
    ] == [("read_only_source_invalid__s__ref-baz", "t0.s.read_only_references")]
    # Without read-only references nothing refuses that form.
    unreferenced = plan(("src/",))
    unreferenced = replace(unreferenced, tiers=(replace(
        unreferenced.tiers[0],
        slices=(replace(unreferenced.tiers[0].slices[0], directive=replace(
            unreferenced.tiers[0].slices[0].directive,
            intent="Edit the package.", read_only_references=(),
        )),),
    ),))
    assert validator(unreferenced) == ()


def _referencing_plan(root, scope, reference_path="docs/notes.py"):
    """One slice writing ``scope`` with one outside read-only reference."""
    from assay import ImplementationDirective, ReadOnlySourceReference, Slice, Tier, TierDAG

    blob = (root / reference_path).read_bytes()
    evidence = ReadOnlySourceReference(
        reference_id="ref-notes", path=reference_path,
        sha256="sha256:" + hashlib.sha256(blob).hexdigest(),
        start_line=1, end_line=1,
    )
    return TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(Slice(
        id="s", directive=ImplementationDirective(
            slice_id="s", intent="Edit the module; see ref-notes.",
            files_in_scope=scope, creates_paths=(), verify_mode="tests",
            blast_radius={"max_files": 1}, read_only_references=(evidence,),
        ),
    ),)),))


def _reference_excerpts(validator, dag):
    return [
        finding.evidence[0].excerpt
        for finding in validator(dag)
        if finding.id == "read_only_source_invalid__s__ref-notes"
    ]


def test_write_paths_in_the_stated_exact_form_pass_and_other_forms_are_refused(
    tmp_path,
):
    from crucible.workflows._plan_validation import build_pre_review_candidate_validator

    stated = dict(workflow._PLANNER_VALIDATION_RULES)["cited_path_exists"]
    for words in (
        "in exact project-relative form",
        "no `\\`",
        "no empty, `.` or `..` part",
        "no repeated or trailing separator (`src`, not `src/`)",
        "the name of the project's own root directory",
    ):
        assert words in stated, words
    # A checkout whose package directory has the checkout's own name.
    root = tmp_path / "toolkit"
    for path in ("toolkit/api.py", "lib/api.py", "docs/notes.py"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("value = 1\n")
    validator = build_pre_review_candidate_validator(spec=_spec(), project_root=root)
    # Written as the sentence states, the plan passes the real validator.
    assert validator(_referencing_plan(root, ("lib/api.py",))) == ()
    assert validator(_referencing_plan(root, ("lib",))) == ()
    refused = "docs/notes.py: source references require canonical project-relative write scopes"
    for scope in (
        "lib/",
        "lib//api.py",
        "lib/./api.py",
        "lib/../lib/api.py",
        "lib\\api.py",
        str(root / "lib/api.py"),
        "toolkit",
        "toolkit/api.py",
    ):
        assert refused in _reference_excerpts(
            validator, _referencing_plan(root, (scope,))
        ), scope


def test_reference_paths_with_pattern_or_control_characters_are_stated_and_refused(
    tmp_path,
):
    from assay import ReadOnlySourceReference

    from crucible.workflows._plan_validation import build_pre_review_candidate_validator

    stated = dict(workflow._PLANNER_VALIDATION_RULES)["read_only_references"]
    assert (
        "Its path contains no `*`, `?`, `[`, `]`, `\\` or control character."
        in stated
    )
    names = ("docs/notes.py", "docs/[id]/page.py", "docs/a*b.py", "docs/a?b.py",
             "docs/a\\b.py", "docs/a\tb.py")
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("value = 1\n")
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/api.py").write_text("value = 1\n")
    validator = build_pre_review_candidate_validator(spec=_spec(), project_root=tmp_path)
    # Kept: the plan passes the real validator.
    assert validator(_referencing_plan(tmp_path, ("lib/api.py",))) == ()
    for name in names[1:]:
        # Broken: Assay's reference type refuses the declaration before any
        # plan holds it, so a draft that cites it does not decode; the path
        # policy refuses the same path on its own.
        with pytest.raises(ValueError, match="normalized relative POSIX file path"):
            ReadOnlySourceReference(
                reference_id="ref-notes", path=name,
                sha256="sha256:" + "0" * 64, start_line=1, end_line=1,
            )
        with pytest.raises(
            read_only_sources.SourceReferenceError, match="not an allowed project file"
        ):
            read_only_sources._parts(name)


def test_planner_guidance_byte_snapshot():
    blob = workflow.planner_rule_guidance().encode("utf-8")
    assert blob == _GUIDANCE_SNAPSHOT.encode("utf-8")
    assert workflow.compose_planner_guidance(None) == _GUIDANCE_SNAPSHOT
    assert workflow.compose_planner_guidance("  Product rule.  ") == (
        _GUIDANCE_SNAPSHOT + "\n\nProduct rule."
    )


@pytest.mark.parametrize("product", [None, "Keep each contract in one slice."])
def test_single_track_planner_receives_the_rules_without_changing_the_spec(
    tmp_path, product
):
    spec = _spec()
    if product is not None:
        spec = replace(spec, plan_policy=PlanPolicy(planner_guidance=product))
    corpus = Corpus(tmp_path / "corpus")
    corpus.put_spec(spec)
    planner = _Backend(json.dumps(_candidate_payload()))
    outcome = workflow.run_plan(
        spec, planner_backend=planner, corpus=corpus, cwd=str(tmp_path),
        critic_backend=_Backend(_pass_response()), judge_backend=_Backend(_pass_response()),
        critic_rubric=load("spec_clarity"), judge_rubric=load("spec_clarity"),
    )
    (invocation,) = planner.invocations
    assert workflow.planner_rule_guidance() in invocation.user
    if product is not None:
        assert product in invocation.user
    assert outcome.spec.plan_policy == spec.plan_policy


def test_every_competition_draft_receives_the_rules(tmp_path):
    repo = harness._repo(tmp_path)
    pool = harness.Pool()
    _compete(repo, pool=pool)
    drafts = [backend for backend in pool.backends if backend.label in pool.finished]
    assert len(drafts) == 3
    for backend in drafts:
        assert workflow.planner_rule_guidance() in backend.invocations[0].user
