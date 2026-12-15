# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The review-only view of a tier's change against accepted predecessors."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay.primitives.implement import capture_workspace_delta
from assay.primitives.review import (
    _MAX_ARTIFACT_CHARS,
    _source_anchors,
    _untrusted_source_frame,
)

from crucible.workflows import _review_diff
from crucible.workflows._review import _assay_response_repair_policy
from crucible.workflows.reconcile import _GitPathState, _implementation_postimages


@pytest.fixture(autouse=True)
def _hermetic_git_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _repo(tmp_path: Path, files: dict[str, bytes]) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "review-diff@example.invalid")
    _git(repo, "config", "user.name", "Review Diff")
    for name, data in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _write(repo: Path, name: str, data: bytes | None) -> None:
    path = repo / name
    if data is None:
        path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _capture(repo: Path, scope: tuple[str, ...]) -> bytes:
    return capture_workspace_delta(cwd=str(repo), path_scope=scope)[0]


def _state(
    repo: Path,
    base: str,
    *,
    dependency_diff: bytes,
    scope: tuple[str, ...],
    errors: tuple[str, ...] = (),
) -> _review_diff.ReviewPredecessorState:
    touched = _implementation_postimages(repo, base, dependency_diff, set())
    assert touched is not None
    postimages, _paths, _renames = touched
    evidence = SimpleNamespace(
        predecessor_postimages=tuple(sorted(postimages.items())),
        predecessor_errors=errors,
        selected_implementation_hashes=(("t1", "s1", "h1"),),
    )
    state, problems = _review_diff.predecessor_state_from_evidence(
        evidence,
        tier=SimpleNamespace(tier_id="t2"),
        project_base=base,
        scope=scope,
        dependency_tier_ids=("t0", "t1"),
    )
    assert problems == ()
    assert state is not None
    return state


def _chain(
    tmp_path: Path,
    *,
    accepted: dict[str, bytes | None],
    candidate: dict[str, bytes | None],
    base_files: dict[str, bytes] | None = None,
    scope: tuple[str, ...] = ("pkg/plugin.py",),
):
    """Land ``accepted`` as the dependency state, then write ``candidate``."""

    repo, base = _repo(tmp_path, {"README.md": b"seed\n", **(base_files or {})})
    for name, data in accepted.items():
        _write(repo, name, data)
    dependency_diff = _capture(repo, scope)
    for name, data in candidate.items():
        _write(repo, name, data)
    candidate_diff = _capture(repo, scope)
    state = _state(repo, base, dependency_diff=dependency_diff, scope=scope)
    view = _review_diff.compute_review_diff(
        cwd=str(repo),
        state=state,
        candidate_diff=candidate_diff,
    )
    return repo, state, candidate_diff, view


def _sections(artifact: bytes) -> tuple[str, str]:
    text = artifact.decode("utf-8")
    head, background = text.split(
        "## BACKGROUND: CUMULATIVE CHANGE VERSUS THE PROJECT BASE",
        1,
    )
    return head, background


def test_accepted_lines_are_background_not_this_tiers_change(tmp_path):
    _repo_path, state, candidate_diff, view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"def a0():\n    pass\n\ndef a1():\n    pass\n"},
        candidate={
            "pkg/plugin.py": (
                b"def a0():\n    pass\n\ndef a1():\n    pass\n\n"
                b"def b2():\n    pass\n"
            ),
        },
    )
    artifact = _review_diff.render_diff_scope_artifact(view, candidate_diff)
    own, background = _sections(artifact)

    assert artifact.startswith(b"<!-- crucible.review-diff-base.v1 -->")
    assert "+def b2():" in own
    assert "+def a0():" not in own
    assert "+def a1():" not in own
    assert "+def a0():" in background
    assert "+def b2():" in background
    assert f"review_diff_sha256: sha256:{view.review_diff_sha256}" in own
    assert f"predecessor_state_sha256: {state.state_sha256}" in own
    assert (
        f"candidate_diff_sha256: sha256:{view.candidate_diff_sha256}"
        in background
    )
    assert state.overlap_paths == ("pkg/plugin.py",)


def test_deleting_accepted_lines_is_this_tiers_removal(tmp_path):
    _repo_path, _state_value, candidate_diff, view = _chain(
        tmp_path,
        accepted={
            "pkg/plugin.py": b"def test_one():\n    pass\n\ndef test_two():\n    pass\n",
        },
        candidate={"pkg/plugin.py": b"def test_one():\n    pass\n"},
    )
    own, background = _sections(
        _review_diff.render_diff_scope_artifact(view, candidate_diff)
    )

    assert "-def test_two():" in own
    # Against the base the deleted accepted test never appears at all.
    assert "test_two" not in background


def test_deleting_an_accepted_file_is_this_tiers_deletion(tmp_path):
    _repo_path, _state_value, candidate_diff, view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"created = True\n"},
        candidate={"pkg/plugin.py": None},
    )
    own, _background = _sections(
        _review_diff.render_diff_scope_artifact(view, candidate_diff)
    )

    assert candidate_diff == b""
    assert "deleted file mode" in own
    assert "-created = True" in own


def test_unchanged_shared_file_is_reported_as_no_change(tmp_path):
    _repo_path, _state_value, candidate_diff, view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"value = 1\n"},
        candidate={},
    )
    own, _background = _sections(
        _review_diff.render_diff_scope_artifact(view, candidate_diff)
    )

    assert view.review_diff == b""
    assert "(no change relative to the accepted predecessor state)" in own


def test_binary_and_mode_changes_reproduce_the_candidate(tmp_path):
    first = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
    second = b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(256)))
    repo, state, candidate_diff, view = _chain(
        tmp_path,
        accepted={"pkg/image.png": first, "pkg/run.sh": b"echo one\n"},
        candidate={"pkg/image.png": second},
        scope=("pkg",),
    )
    (repo / "pkg" / "run.sh").chmod(0o755)
    candidate_diff = _capture(repo, ("pkg",))
    view = _review_diff.compute_review_diff(
        cwd=str(repo),
        state=state,
        candidate_diff=candidate_diff,
    )

    assert b"GIT binary patch" in view.review_diff
    assert b"new mode 100755" in view.review_diff
    assert view.candidate_tree != view.predecessor_tree


def test_moved_head_fails_closed(tmp_path):
    repo, state, candidate_diff, _view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"value = 1\n"},
        candidate={"pkg/plugin.py": b"value = 2\n"},
    )
    (repo / "other.txt").write_text("moved\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-qm", "move head")

    with pytest.raises(_review_diff.ReviewDiffError, match="project base"):
        _review_diff.compute_review_diff(
            cwd=str(repo),
            state=state,
            candidate_diff=candidate_diff,
        )


def test_forged_postimage_content_fails_closed(tmp_path):
    repo, state, candidate_diff, _view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"value = 1\n"},
        candidate={"pkg/plugin.py": b"value = 2\n"},
    )
    path, mode, object_id, _content = state.postimages[0]
    forged = dataclasses.replace(
        state,
        postimages=((path, mode, object_id, b"value = 9\n"),),
    )

    with pytest.raises(_review_diff.ReviewDiffError, match="object id"):
        _review_diff.compute_review_diff(
            cwd=str(repo),
            state=forged,
            candidate_diff=candidate_diff,
        )


def test_view_that_does_not_reproduce_the_candidate_fails_closed(
    tmp_path,
    monkeypatch,
):
    repo, state, candidate_diff, _view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"value = 1\n"},
        candidate={"pkg/plugin.py": b"value = 2\n"},
    )
    real = _review_diff._git

    def drop_the_diff(repo_path, env, *args, stdin=None):
        output = real(repo_path, env, *args, stdin=stdin)
        return b"" if args[0] == "diff" else output

    monkeypatch.setattr(_review_diff, "_git", drop_the_diff)

    with pytest.raises(_review_diff.ReviewDiffError, match="reproduce"):
        _review_diff.compute_review_diff(
            cwd=str(repo),
            state=state,
            candidate_diff=candidate_diff,
        )


def test_unproven_predecessor_state_returns_errors_and_no_state():
    tier = SimpleNamespace(tier_id="t2")
    missing = SimpleNamespace(
        predecessor_postimages=None,
        predecessor_errors=(),
        selected_implementation_hashes=(),
    )
    broken = SimpleNamespace(
        predecessor_postimages=(),
        predecessor_errors=("shared.py: accepted predecessor postimage unavailable",),
        selected_implementation_hashes=(),
    )

    for evidence in (missing, broken):
        state, errors = _review_diff.predecessor_state_from_evidence(
            evidence,
            tier=tier,
            project_base="0" * 40,
            scope=("shared.py",),
            dependency_tier_ids=("t1",),
        )
        assert state is None
        assert errors


def test_overlap_comes_from_the_proof_and_keeps_scope_literal():
    evidence = SimpleNamespace(
        predecessor_postimages=(
            ("dir with space/mod.py", _GitPathState("100644", "a" * 40, b"x")),
            ("odd b/mod.py", _GitPathState("100644", "b" * 40, b"y")),
            ("outside.py", _GitPathState("100644", "c" * 40, b"z")),
            ("pkg/sub/deep.py", _GitPathState(None, None, None)),
        ),
        predecessor_errors=(),
        selected_implementation_hashes=(
            ("t1", "s1", "h1"),
            ("t2", "s2", "own"),
        ),
    )
    state, errors = _review_diff.predecessor_state_from_evidence(
        evidence,
        tier=SimpleNamespace(tier_id="t2"),
        project_base="0" * 40,
        scope=("dir with space/mod.py", "odd b/mod.py", "pkg/"),
        dependency_tier_ids=("t1",),
    )

    assert errors == ()
    assert state is not None
    assert state.overlap_paths == (
        "dir with space/mod.py",
        "odd b/mod.py",
        "pkg/sub/deep.py",
    )
    assert state.binding_hashes == (("t1", "s1", "h1"),)
    assert _review_diff.in_scope("pkg", ("pkg/",))
    assert not _review_diff.in_scope("pkgs/x.py", ("pkg",))


def test_single_call_bound_counts_framed_sources_and_reserve():
    small = b"diff --git a/x b/x\n+value\n"
    assert _review_diff.fits_single_review_call(small, {"intent": "short"})
    limit = _MAX_ARTIFACT_CHARS - _review_diff.REVIEW_VIEW_PROMPT_RESERVE_CHARS
    # Characters a JSON frame escapes count at their framed length.
    escaped = b'"' * (limit // 2)
    assert not _review_diff.fits_single_review_call(escaped, None)


def test_single_call_bound_uses_the_policys_anchor_width():
    policy = _assay_response_repair_policy(
        backend=None, rollout="anchors", chunk_protocol=False,
    )
    assert policy is not None
    assert policy.source_anchor_chars == _review_diff.REVIEW_SOURCE_ANCHOR_CHARS


def _anchored_frame_chars(source_id: str, text: str) -> int:
    anchors = _source_anchors(
        source_id, text, max_chars=_review_diff.REVIEW_SOURCE_ANCHOR_CHARS,
    )
    return len(_untrusted_source_frame(source_id, text, anchors=anchors))


def test_single_call_bound_counts_anchored_frames_near_the_limit():
    """A source that fits only without its anchors falls back.

    Assay's anchored frame carries one record per anchor, so its size grows
    with the source. Just under the bound a fixed reserve alone would admit
    an input whose anchors Assay then drops (or, with required anchors,
    refuses before the call).
    """

    limit = _MAX_ARTIFACT_CHARS - _review_diff.REVIEW_VIEW_PROMPT_RESERVE_CHARS
    low, high = 1, limit
    while low < high:
        middle = (low + high + 1) // 2
        if _review_diff.fits_single_review_call(b"x" * middle, None):
            low = middle
        else:
            high = middle - 1
    largest = low
    assert _anchored_frame_chars("artifact", "x" * largest) <= limit
    assert _anchored_frame_chars("artifact", "x" * (largest + 1)) > limit
    assert not _review_diff.fits_single_review_call(
        b"x" * (largest + 1), None,
    )
    # The window the anchor count closes: the plain frame alone still fits.
    window = b"x" * (largest + 1)
    plain = len(_untrusted_source_frame("artifact", window.decode()))
    assert plain <= limit
    assert largest < limit - 1000
    # Context sources are counted the same way, under their own ids: a
    # context slightly longer than what the artifact gave up does not fit
    # once its anchors are counted.
    shorter = b"x" * (largest - 19_000)
    assert _review_diff.fits_single_review_call(shorter, None)
    context = {"intent": "y" * 20_000}
    assert (
        _anchored_frame_chars("artifact", shorter.decode())
        + _anchored_frame_chars("context:intent", context["intent"])
        > limit
    )
    assert not _review_diff.fits_single_review_call(shorter, context)


def test_view_record_names_what_each_rubric_was_shown(tmp_path):
    _repo_path, state, _candidate_diff, view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"value = 1\n"},
        candidate={"pkg/plugin.py": b"value = 2\n"},
    )
    record = _review_diff.review_view_record(
        view,
        review_attempt=1,
        candidate="review",
        rubrics={"diff_scope": {"artifact_chars": 10, "view": "predecessor_relative"}},
    )

    assert record["predecessor_state_sha256"] == state.state_sha256
    assert record["review_diff_reproduces_candidate"] is True
    assert "round_trip_verified" not in record
    json.dumps(record)


# --- the tier's own change without background --------------------------------


def _own_change_fixture(tmp_path):
    return _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"base = 0\naccepted_a0 = 1\n"},
        candidate={"pkg/plugin.py": b"base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"},
        base_files={"pkg/plugin.py": b"base = 0\n"},
    )


def test_own_change_input_keeps_the_whole_change_and_drops_only_background(
    tmp_path,
):
    _repo_path, state, candidate_diff, view = _own_change_fixture(tmp_path)
    artifact = _review_diff.render_own_change_scope_artifact(view)
    own, background = _sections(artifact)

    assert artifact.startswith(b"<!-- crucible.review-diff-base.v1 -->")
    assert "+new_b1 = 2" in own
    assert " accepted_a0 = 1" in own
    assert f"review_diff_sha256: sha256:{view.review_diff_sha256}" in own
    assert f"predecessor_state_sha256: {state.state_sha256}" in own
    # The background keeps its heading and the candidate digest; only the
    # cumulative diff text is replaced by the notice.
    assert (
        f"candidate_diff_sha256: sha256:{view.candidate_diff_sha256}"
        in background
    )
    assert _review_diff.OWN_CHANGE_BACKGROUND_NOTICE in background
    assert "+accepted_a0 = 1" not in artifact.decode()
    assert "```diff" not in background
    assert candidate_diff.decode() not in artifact.decode()


def test_own_change_notice_says_the_change_is_whole_and_only_background_left_out():
    notice = _review_diff.OWN_CHANGE_BACKGROUND_NOTICE
    assert "only this cumulative background" in notice
    assert "The whole change of this tier is in the section above" in notice
    lowered = notice.lower()
    for word in ("incomplete", "partial", "truncat", "coverage", "elided"):
        assert word not in lowered
    assert "{" not in notice and "}" not in notice


def test_chunked_review_capacity_follows_the_library_mapper_limit(monkeypatch):
    context = {"files_in_scope": "a", "creates_paths": "b"}
    # Three sources of one chunk each at this size.
    assert _review_diff.fits_chunked_review(
        b"x" * 100, context, chunk_chars=100,
    )
    # 4 chunks for the artifact plus 2 for the context.
    monkeypatch.setattr(_review_diff, "_MAX_MAPPER_CHUNKS", 6)
    assert _review_diff.fits_chunked_review(b"x" * 400, context, chunk_chars=100)
    assert not _review_diff.fits_chunked_review(
        b"x" * 401, context, chunk_chars=100,
    )
    assert not _review_diff.fits_chunked_review(b"x", None, chunk_chars=0)


# --- where a scope finding's cited lines lie ---------------------------------


def _cite(*excerpts: str, source_id: str = "artifact"):
    return tuple(
        SimpleNamespace(source_id=source_id, excerpt=excerpt, kind="diff_line")
        for excerpt in excerpts
    )


def _classify(artifact: bytes, view, evidence):
    text = artifact.decode("utf-8")
    added, removed = _review_diff.tier_change_lines(view.review_diff)
    return _review_diff.scope_citation_class(
        evidence,
        artifact_text=text,
        body_lines=_review_diff._diff_body_lines(text),
        tier_added=added,
        tier_removed=removed,
    )


@pytest.mark.parametrize(
    "render", ["own_change", "two_sections", "base_relative"],
)
def test_citation_of_accepted_context_lies_outside_the_tiers_change(
    tmp_path, render,
):
    _repo_path, _state_value, candidate_diff, view = _own_change_fixture(
        tmp_path,
    )
    artifact = {
        "own_change": _review_diff.render_own_change_scope_artifact(view),
        "two_sections": _review_diff.render_diff_scope_artifact(
            view, candidate_diff,
        ),
        "base_relative": candidate_diff,
    }[render]

    word, count = _classify(artifact, view, _cite("accepted_a0 = 1"))

    assert word == _review_diff.CITATION_OUTSIDE_TIER_CHANGE
    assert count >= 1
    # One excerpt spanning that line and the tier's added line is mixed.
    if render == "own_change":
        assert _classify(
            artifact, view, _cite("accepted_a0 = 1\n+new_b1 = 2"),
        )[0] == _review_diff.CITATION_MIXED


def test_citation_classes_keep_every_other_finding_on_the_tiers_change(
    tmp_path,
):
    _repo_path, _state_value, candidate_diff, view = _chain(
        tmp_path,
        accepted={
            "pkg/plugin.py": (
                b"base = 0\naccepted_a0 = 1\ndef test_a0():\n    pass\n"
            ),
        },
        candidate={"pkg/plugin.py": b"base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"},
        base_files={"pkg/plugin.py": b"base = 0\n"},
    )
    artifact = _review_diff.render_own_change_scope_artifact(view)
    two = _review_diff.render_diff_scope_artifact(view, candidate_diff)

    def word(item, rendered=artifact):
        return _classify(rendered, view, item)[0]

    assert word(_cite("+new_b1 = 2")) == _review_diff.CITATION_TIER_CHANGE
    # The same added line, cited in the background, is still the tier's.
    assert word(_cite("+new_b1 = 2"), two) == _review_diff.CITATION_TIER_CHANGE
    # A deletion of accepted content is the tier's removal.
    assert word(_cite("-def test_a0():")) == _review_diff.CITATION_REMOVED_LINE
    assert word(
        _cite("accepted_a0 = 1", "+new_b1 = 2"),
    ) == _review_diff.CITATION_MIXED
    # One excerpt spanning a context line and a removed line is the tier's.
    assert word(
        _cite("accepted_a0 = 1\n-def test_a0():"),
    ) == _review_diff.CITATION_REMOVED_LINE
    # A header or a path names no diff line.
    assert word(_cite("diff --git a/pkg/plugin.py")) == _review_diff.CITATION_NONE
    assert word(_cite("pkg/plugin.py")) == _review_diff.CITATION_NONE
    assert word(()) == _review_diff.CITATION_NONE
    # Context evidence is a locator, not a cited line.
    assert word(
        _cite("accepted_a0 = 1", source_id="context:files_in_scope"),
    ) == _review_diff.CITATION_NONE
    # An excerpt the input does not hold cannot be placed.
    assert word(_cite("never_written = 9")) == _review_diff.CITATION_UNLOCATED
    assert word(
        _cite("accepted_a0 = 1", "never_written = 9"),
    ) == _review_diff.CITATION_UNLOCATED


def test_citation_whose_text_the_tier_also_adds_is_the_tiers_change(tmp_path):
    # The tier adds a second copy of an accepted line: a citation of either
    # copy cannot be told apart, so it stays on the tier's change.
    _repo_path, _state_value, _candidate_diff, view = _chain(
        tmp_path,
        accepted={"pkg/plugin.py": b"base = 0\nshared = 1\n"},
        candidate={"pkg/plugin.py": b"base = 0\nshared = 1\nshared = 1\n"},
        base_files={"pkg/plugin.py": b"base = 0\n"},
    )
    artifact = _review_diff.render_own_change_scope_artifact(view)

    assert _classify(artifact, view, _cite("shared = 1"))[0] in {
        _review_diff.CITATION_TIER_CHANGE,
        _review_diff.CITATION_MIXED,
    }


def test_body_lines_follow_hunk_counts_not_line_prefixes():
    text = (
        "diff --git a/f b/f\n"
        "--- a/f\n"
        "+++ b/f\n"
        "@@ -1,2 +1,3 @@\n"
        " keep\n"
        "--- dashes\n"
        "+++ pluses\n"
        "+added\n"
        "\\ No newline at end of file\n"
        "+++ b/not-in-a-hunk\n"
    )
    lines = _review_diff._diff_body_lines(text)
    markers = [(text[start:end], marker) for start, end, marker in lines]

    assert markers == [
        (" keep", " "),
        ("--- dashes", "-"),
        ("+++ pluses", "+"),
        ("+added", "+"),
    ]


def test_rereview_measures_need_every_finding_outside_the_tiers_change(
    tmp_path,
):
    _repo_path, _state_value, _candidate_diff, view = _own_change_fixture(
        tmp_path,
    )
    artifact = _review_diff.render_own_change_scope_artifact(view)
    outside = SimpleNamespace(evidence=_cite("accepted_a0 = 1"))
    inside = SimpleNamespace(evidence=_cite("+new_b1 = 2"))
    uncited = SimpleNamespace(evidence=_cite("pkg/plugin.py"))

    measures = _review_diff.scope_rereview_measures(
        (outside, outside), artifact=artifact, review_diff=view.review_diff,
    )
    assert measures == {
        "finding_count": 2,
        "cited_content_lines": 2,
        "cited_lines_outside_tier_change": 2,
        "tier_added_lines": 1,
        "tier_removed_lines": 0,
    }
    json.dumps(measures)
    for findings in ((), (outside, inside), (inside,), (outside, uncited)):
        assert _review_diff.scope_rereview_measures(
            findings, artifact=artifact, review_diff=view.review_diff,
        ) is None


def test_each_finding_outside_the_tiers_change_is_named_by_index(tmp_path):
    _repo_path, _state_value, _candidate_diff, view = _own_change_fixture(
        tmp_path,
    )
    artifact = _review_diff.render_own_change_scope_artifact(view)
    outside = SimpleNamespace(evidence=_cite("accepted_a0 = 1"))
    inside = SimpleNamespace(evidence=_cite("+new_b1 = 2"))
    uncited = SimpleNamespace(evidence=_cite("pkg/plugin.py"))
    spanning = SimpleNamespace(evidence=_cite("accepted_a0 = 1", "+new_b1 = 2"))

    measures = _review_diff.scope_findings_outside_tier_change(
        (inside, outside, uncited, spanning, outside),
        artifact=artifact,
        review_diff=view.review_diff,
    )
    assert measures == {
        "finding_indexes": (1, 4),
        "cited_content_lines": 2,
        "tier_added_lines": 1,
        "tier_removed_lines": 0,
    }
    json.dumps(measures)
    assert _review_diff.scope_findings_outside_tier_change(
        (inside, uncited, spanning),
        artifact=artifact,
        review_diff=view.review_diff,
    )["finding_indexes"] == ()
