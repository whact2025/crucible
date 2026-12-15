# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Review-only view of a tier's change against its accepted predecessors.

A tier's candidate is captured over its write surface against the project
base. When an earlier tier wrote the same paths, content that tier delivered
and had accepted appears in that capture as if the current tier had added it.
This module computes a second, review-only diff of the same candidate against
the accepted state the dependency tiers left behind, so the scope and
completeness reviews can tell the tier's own change apart from background.

Nothing here decides identity. The base-relative bytes stay the candidate's
identity everywhere; this view is computed from two exact inputs (the
dependency postimages proven by the workspace admission and the base-relative
candidate) in an isolated Git index and object store, and is accepted only
when applying it to the predecessor tree reproduces the candidate tree. Any
failure raises; no partial view is ever returned.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import bisect
import re
from collections.abc import Iterable

from assay.primitives.review import (
    _MAX_ARTIFACT_CHARS,
    _MAX_MAPPER_CHUNKS,
    _source_anchors,
    _untrusted_source_frame,
)

from .reconcile import _git_env, _resolve_checkout_commit


REVIEW_DIFF_BASE_SCHEMA = "crucible.review-diff-base.v1"

# Room left beside the framed review sources for the rubric's trusted prompt,
# its response contract and the harness obligations. The two-section artifact
# is used only when the whole review still fits one prompt (no chunked map
# calls), so the review costs the same calls as today's input.
REVIEW_VIEW_PROMPT_RESERVE_CHARS = 60_000

# The anchor width the review policy asks Assay to materialize. Anchored
# frames carry one record per anchor, so their size grows with the source.
REVIEW_SOURCE_ANCHOR_CHARS = 512

_GIT = ("git", "-c", "core.hooksPath=/dev/null")
_TIMEOUT_S = 60


class ReviewDiffError(RuntimeError):
    """The predecessor-relative view cannot be computed exactly."""


class ReviewInputError(RuntimeError):
    """The tier's own change cannot be reviewed even in chunks."""


@dataclass(frozen=True, slots=True)
class ReviewPredecessorState:
    """The proven accepted state a tier's dependencies left on its surface."""

    tier_id: str
    project_base: str
    scope: tuple[str, ...]
    dependency_tier_ids: tuple[str, ...]
    binding_hashes: tuple[tuple[str, str, str], ...]
    # ``(path, mode, object_id, content)``; ``mode`` is ``None`` for a path
    # an accepted dependency deleted.
    postimages: tuple[tuple[str, str | None, str | None, bytes | None], ...]
    overlap_paths: tuple[str, ...]
    state_sha256: str


@dataclass(frozen=True, slots=True)
class ReviewDiffView:
    """One exact predecessor-relative view of one base-relative candidate."""

    predecessor_state_sha256: str
    predecessor_tree: str
    candidate_tree: str
    candidate_diff_sha256: str
    review_diff: bytes
    review_diff_sha256: str


def resolve_commit(cwd: str, revision: str) -> str | None:
    """Resolve a checkout-local commit to its full id, or ``None``."""

    return _resolve_checkout_commit(Path(cwd), revision)


def in_scope(path: str, scope: tuple[str, ...]) -> bool:
    """Match a path against literal Git pathspecs, as the capture does."""

    for entry in scope:
        prefix = entry.rstrip("/")
        if path == entry or path == prefix or path.startswith(prefix + "/"):
            return True
    return False


def predecessor_state_from_evidence(
    evidence,
    *,
    tier,
    project_base: str,
    scope: tuple[str, ...],
    dependency_tier_ids: tuple[str, ...],
) -> tuple[ReviewPredecessorState | None, tuple[str, ...]]:
    """Bind the admission proof's dependency postimages to the tier's scope.

    The overlap is every in-scope path an accepted dependency record wrote,
    read from the proof itself, never from parsed diff headers.
    """

    errors: list[str] = []
    raw = getattr(evidence, "predecessor_postimages", None)
    if raw is None:
        errors.append("accepted predecessor postimages were not reconstructed")
    errors.extend(str(item) for item in getattr(
        evidence, "predecessor_errors", (),
    ))
    if not project_base:
        errors.append("project base does not resolve")
    if errors:
        return None, tuple(errors)
    assert raw is not None
    postimages = tuple(
        (path, state.mode, state.object_id, state.content)
        for path, state in raw
        if in_scope(path, scope)
    )
    binding_hashes = tuple(sorted(
        (str(tier_id), str(slice_id), str(implementation_hash))
        for tier_id, slice_id, implementation_hash
        in evidence.selected_implementation_hashes
        if tier_id != tier.tier_id
    ))
    canonical = json.dumps(
        [
            REVIEW_DIFF_BASE_SCHEMA,
            str(tier.tier_id),
            project_base,
            list(scope),
            [list(item) for item in binding_hashes],
            [[path, mode, object_id] for path, mode, object_id, _ in postimages],
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return ReviewPredecessorState(
        tier_id=str(tier.tier_id),
        project_base=project_base,
        scope=tuple(scope),
        dependency_tier_ids=tuple(dependency_tier_ids),
        binding_hashes=binding_hashes,
        postimages=postimages,
        overlap_paths=tuple(path for path, *_ in postimages),
        state_sha256="sha256:" + hashlib.sha256(canonical).hexdigest(),
    ), ()


def _git(
    repo: Path,
    env: dict[str, str],
    *args: str,
    stdin: bytes | None = None,
) -> bytes:
    try:
        result = subprocess.run(
            [*_GIT, *args],
            cwd=repo,
            env=env,
            input=stdin,
            capture_output=True,
            timeout=_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReviewDiffError(f"git {args[0]} failed: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()[:300]
        raise ReviewDiffError(f"git {args[0]} failed: {detail}")
    return result.stdout


def compute_review_diff(
    *,
    cwd: str,
    state: ReviewPredecessorState,
    candidate_diff: bytes,
) -> ReviewDiffView:
    """Diff the candidate against the accepted predecessor state, exactly."""

    repo = Path(cwd)
    if _resolve_checkout_commit(repo, "HEAD") != state.project_base:
        raise ReviewDiffError(
            "checkout HEAD is not the proven project base"
        )
    objects = _git(
        repo,
        _git_env(),
        "rev-parse", "--path-format=absolute", "--git-path", "objects",
    ).decode("utf-8", "replace").strip()
    if not objects:
        raise ReviewDiffError("repository object directory does not resolve")
    with tempfile.TemporaryDirectory(prefix="crucible-review-diff-") as raw:
        temp_root = Path(raw)
        temp_objects = temp_root / "objects"
        temp_objects.mkdir()
        env = _git_env(
            GIT_INDEX_FILE=str(temp_root / "index"),
            GIT_OBJECT_DIRECTORY=str(temp_objects),
            GIT_ALTERNATE_OBJECT_DIRECTORIES=objects,
            GIT_LITERAL_PATHSPECS="1",
        )

        # Predecessor tree: the base with each accepted dependency postimage.
        _git(repo, env, "read-tree", state.project_base)
        removals: list[bytes] = []
        additions: list[bytes] = []
        for path, mode, object_id, content in state.postimages:
            if mode is None:
                removals.append(path.encode("utf-8") + b"\0")
                continue
            if object_id is None or content is None:
                raise ReviewDiffError(f"{path}: predecessor postimage is empty")
            written = _git(
                repo, env, "hash-object", "-w", "--stdin", stdin=content,
            ).decode("ascii", "replace").strip()
            if written != object_id:
                raise ReviewDiffError(
                    f"{path}: predecessor content does not match its object id"
                )
            additions.append(
                f"{mode} {object_id}\t{path}".encode("utf-8") + b"\0"
            )
        if removals:
            _git(
                repo, env, "update-index", "--force-remove", "-z", "--stdin",
                stdin=b"".join(removals),
            )
        if additions:
            _git(
                repo, env, "update-index", "-z", "--index-info",
                stdin=b"".join(additions),
            )
        predecessor_tree = _git(repo, env, "write-tree").decode().strip()

        # Candidate tree: the base with the exact base-relative candidate.
        _git(repo, env, "read-tree", state.project_base)
        if candidate_diff:
            _git(
                repo, env, "apply", "--cached", "--whitespace=nowarn", "-",
                stdin=candidate_diff,
            )
        candidate_tree = _git(repo, env, "write-tree").decode().strip()

        pathspecs = ("--", *state.scope) if state.scope else ()
        review_diff = _git(
            repo, env,
            "diff", "--no-ext-diff", "--no-textconv", "--binary",
            "--no-renames", "--no-color",
            predecessor_tree, candidate_tree, *pathspecs,
        )

        # The view must reproduce the candidate from the predecessor tree.
        _git(repo, env, "read-tree", predecessor_tree)
        if review_diff:
            _git(
                repo, env, "apply", "--cached", "--whitespace=nowarn", "-",
                stdin=review_diff,
            )
        reproduced = _git(repo, env, "write-tree").decode().strip()
        if reproduced != candidate_tree:
            raise ReviewDiffError(
                "predecessor-relative diff does not reproduce the candidate"
            )
    return ReviewDiffView(
        predecessor_state_sha256=state.state_sha256,
        predecessor_tree=predecessor_tree,
        candidate_tree=candidate_tree,
        candidate_diff_sha256=hashlib.sha256(candidate_diff).hexdigest(),
        review_diff=review_diff,
        review_diff_sha256=hashlib.sha256(review_diff).hexdigest(),
    )


_THIS_TIER_HEADING = (
    "## THIS TIER'S CHANGE (relative to the accepted state left by its "
    "dependency tiers)"
)
_BACKGROUND_HEADING = "## BACKGROUND: CUMULATIVE CHANGE VERSUS THE PROJECT BASE"


def _text(diff: bytes) -> str:
    return diff.decode("utf-8", errors="replace").rstrip()


def tier_change_section_heading() -> str:
    """Return the own-change section's heading text without its marker."""

    return _THIS_TIER_HEADING.removeprefix("## ")


def tier_change_section(view: ReviewDiffView) -> list[str]:
    """Return the labelled section holding the tier's own change."""

    return [
        _THIS_TIER_HEADING,
        "",
        f"predecessor_state_sha256: {view.predecessor_state_sha256}",
        f"review_diff_sha256: sha256:{view.review_diff_sha256}",
        "Every line here was added, changed or removed by this tier. A removed "
        "line is this tier deleting content an earlier tier delivered and had "
        "accepted.",
        "",
        "```diff",
        _text(view.review_diff)
        or "(no change relative to the accepted predecessor state)",
        "```",
    ]


def render_diff_scope_artifact(
    view: ReviewDiffView,
    candidate_diff: bytes,
) -> bytes:
    """Render the tier's change first and the base-relative view after it."""

    lines = [
        f"<!-- {REVIEW_DIFF_BASE_SCHEMA} -->",
        "",
        *tier_change_section(view),
        "",
        _BACKGROUND_HEADING,
        "",
        f"candidate_diff_sha256: sha256:{view.candidate_diff_sha256}",
        "This view includes content earlier tiers delivered and had accepted; "
        "it is not this tier's change. Use it to see whole-file context and "
        "whether a path exists.",
        "",
        "```diff",
        _text(candidate_diff),
        "```",
    ]
    return "\n".join(lines).encode("utf-8")


# Program-written notice that replaces the background when the two-section
# input does not fit one review call. It states what was left out and why,
# and that the tier's change itself is present whole.
OWN_CHANGE_BACKGROUND_NOTICE = (
    "Left out for size: only this cumulative background. The whole change "
    "of this tier is in the section above, every added and removed line of "
    "it. Lines not shown here are content earlier tiers delivered and had "
    "accepted; they are not this tier's change."
)


def render_own_change_scope_artifact(view: ReviewDiffView) -> bytes:
    """Render the tier's whole change with the background left out.

    The background heading and the candidate digest stay, so the input keeps
    the two labels the scope rubric names; only the cumulative diff text is
    replaced by the program-written notice.
    """

    lines = [
        f"<!-- {REVIEW_DIFF_BASE_SCHEMA} -->",
        "",
        *tier_change_section(view),
        "",
        _BACKGROUND_HEADING,
        "",
        f"candidate_diff_sha256: sha256:{view.candidate_diff_sha256}",
        OWN_CHANGE_BACKGROUND_NOTICE,
    ]
    return "\n".join(lines).encode("utf-8")


def _rendered_frame_chars(source_id: str, text: str) -> int:
    """Return the larger of a source's plain and anchored frame lengths.

    Both frames are rendered by Assay's own functions with the anchor width
    the review policy requests, so the count follows the prompt Assay builds
    whether or not it materializes anchors.
    """

    anchors = _source_anchors(
        source_id,
        text,
        max_chars=REVIEW_SOURCE_ANCHOR_CHARS,
    )
    return max(
        len(_untrusted_source_frame(source_id, text)),
        len(_untrusted_source_frame(source_id, text, anchors=anchors)),
    )


def fits_single_review_call(
    artifact: bytes,
    context: Mapping[str, str] | None,
) -> bool:
    """Return whether a review of these sources needs no chunked map call.

    The bound is conservative: every source is counted at its rendered
    frame length, anchored when that is larger, and a fixed reserve covers
    the trusted prompt around them. A review that fits keeps its anchors.
    """

    sources = [
        ("artifact", artifact.decode("utf-8", errors="replace")),
        *(
            (f"context:{key}", value)
            for key, value in (context or {}).items()
        ),
    ]
    if sum(len(text) for _, text in sources) > _MAX_ARTIFACT_CHARS:
        return False
    framed = sum(
        _rendered_frame_chars(source_id, text)
        for source_id, text in sources
    )
    return framed + REVIEW_VIEW_PROMPT_RESERVE_CHARS <= _MAX_ARTIFACT_CHARS


def fits_chunked_review(
    artifact: bytes,
    context: Mapping[str, str] | None,
    *,
    chunk_chars: int,
) -> bool:
    """Return whether the review library's chunked path can take these sources.

    Every chunk holds at most ``chunk_chars`` characters of one source and an
    empty source still takes one chunk, so this many chunks is the least the
    library needs; more than its mapper limit can never be reviewed. The
    library keeps its own, stricter checks before any provider call.
    """

    if chunk_chars <= 0:
        return False
    texts = [
        artifact.decode("utf-8", errors="replace"),
        *(context or {}).values(),
    ]
    needed = sum(max(1, -(-len(text) // chunk_chars)) for text in texts)
    return needed <= _MAX_MAPPER_CHUNKS


# --- Where a scope finding's cited lines lie ---------------------------------

_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
# More occurrences than this of one excerpt cannot be told apart.
_MAX_EXCERPT_OCCURRENCES = 64

# Class words of one finding's citations, measured against the tier's change.
CITATION_OUTSIDE_TIER_CHANGE = "outside_tier_change"
CITATION_TIER_CHANGE = "tier_change"
CITATION_MIXED = "mixed"
CITATION_REMOVED_LINE = "removed_line"
CITATION_NONE = "no_content_citation"
CITATION_UNLOCATED = "unlocated"


def _diff_body_lines(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, marker)`` for every diff body line of ``text``.

    Only the lines a hunk header counts are body lines (context, added or
    removed); headers, fences, headings and notices are not.
    """

    out: list[tuple[int, int, str]] = []
    old_left = new_left = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        body = line.rstrip("\r\n")
        end = start + len(body)
        if old_left > 0 or new_left > 0:
            marker = body[:1]
            if marker == " " and old_left > 0 and new_left > 0:
                old_left -= 1
                new_left -= 1
            elif marker == "-" and old_left > 0:
                old_left -= 1
            elif marker == "+" and new_left > 0:
                new_left -= 1
            elif marker == "\\":
                continue
            else:
                old_left = new_left = 0
                marker = ""
            if marker:
                out.append((start, end, marker))
                continue
        match = _HUNK_HEADER.match(body)
        if match is not None:
            old_left = int(match.group(1) or 1)
            new_left = int(match.group(2) or 1)
    return out


def tier_change_lines(review_diff: bytes) -> tuple[frozenset[str], frozenset[str]]:
    """Return the contents of the added and of the removed lines of a view."""

    text = review_diff.decode("utf-8", errors="replace")
    added: set[str] = set()
    removed: set[str] = set()
    for start, end, marker in _diff_body_lines(text):
        content = text[start + 1:end]
        if marker == "+":
            added.add(content)
        elif marker == "-":
            removed.add(content)
    return frozenset(added), frozenset(removed)


def scope_citation_class(
    evidence: Iterable[object],
    *,
    artifact_text: str,
    body_lines: list[tuple[int, int, str]],
    tier_added: frozenset[str],
    tier_removed: frozenset[str],
) -> tuple[str, int]:
    """Classify one finding's cited diff lines against the tier's change.

    A citation is an evidence excerpt taken from the reviewed artifact; every
    diff body line any occurrence of it touches is a cited line. A cited line
    lies outside the tier's change only when it is a context or added line of
    the shown input whose content is neither added nor removed by the tier.
    Anything else keeps the finding on the tier's change: a removed line, a
    line the tier added or removed, an excerpt that cannot be found or is
    found too often. Returns the class word and the count of cited content
    lines.
    """

    starts = [start for start, _end, _marker in body_lines]
    outside = changed = 0
    for item in evidence:
        if getattr(item, "source_id", "artifact") != "artifact":
            continue
        excerpt = getattr(item, "excerpt", "")
        if not isinstance(excerpt, str) or not excerpt.strip():
            continue
        occurrences: list[int] = []
        found = artifact_text.find(excerpt)
        while found >= 0 and len(occurrences) <= _MAX_EXCERPT_OCCURRENCES:
            occurrences.append(found)
            found = artifact_text.find(excerpt, found + 1)
        if not occurrences or len(occurrences) > _MAX_EXCERPT_OCCURRENCES:
            return CITATION_UNLOCATED, 0
        for begin in occurrences:
            finish = begin + len(excerpt)
            index = max(0, bisect.bisect_right(starts, begin) - 1)
            while index < len(body_lines) and body_lines[index][0] < finish:
                start, end, marker = body_lines[index]
                index += 1
                if end < begin or (end == begin and start != end):
                    continue
                content = artifact_text[start + 1:end]
                if not content.strip():
                    continue
                if marker == "-":
                    return CITATION_REMOVED_LINE, 0
                if content in tier_added or content in tier_removed:
                    changed += 1
                else:
                    outside += 1
    if changed and outside:
        return CITATION_MIXED, changed + outside
    if changed:
        return CITATION_TIER_CHANGE, changed
    if outside:
        return CITATION_OUTSIDE_TIER_CHANGE, outside
    return CITATION_NONE, 0


def scope_rereview_measures(
    findings: Iterable[object],
    *,
    artifact: bytes,
    review_diff: bytes,
) -> dict[str, object] | None:
    """Return the measures for a scope re-review, or ``None`` for today's route.

    Only a verdict with at least one finding, every one of which has at least
    one cited content line and every cited line outside the tier's change,
    qualifies. Counts and class words only; no text.
    """

    items = tuple(findings)
    if not items:
        return None
    measures = scope_findings_outside_tier_change(
        items,
        artifact=artifact,
        review_diff=review_diff,
    )
    if measures["finding_indexes"] != tuple(range(len(items))):
        return None
    return {
        "finding_count": len(items),
        "cited_content_lines": measures["cited_content_lines"],
        "cited_lines_outside_tier_change": measures["cited_content_lines"],
        "tier_added_lines": measures["tier_added_lines"],
        "tier_removed_lines": measures["tier_removed_lines"],
    }


def scope_findings_outside_tier_change(
    findings: Iterable[object],
    *,
    artifact: bytes,
    review_diff: bytes,
) -> dict[str, object]:
    """Return which findings cite only lines outside the tier's change.

    ``finding_indexes`` holds, in order, the index of every finding with at
    least one cited content line and every cited line outside the tier's
    change; ``cited_content_lines`` counts their cited lines. Every other
    finding keeps today's route. Counts and indexes only; no text.
    """

    artifact_text = artifact.decode("utf-8", errors="replace")
    body_lines = _diff_body_lines(artifact_text)
    tier_added, tier_removed = tier_change_lines(review_diff)
    indexes: list[int] = []
    cited = 0
    for index, finding in enumerate(findings):
        word, count = scope_citation_class(
            getattr(finding, "evidence", ()),
            artifact_text=artifact_text,
            body_lines=body_lines,
            tier_added=tier_added,
            tier_removed=tier_removed,
        )
        if word == CITATION_OUTSIDE_TIER_CHANGE:
            indexes.append(index)
            cited += count
    return {
        "finding_indexes": tuple(indexes),
        "cited_content_lines": cited,
        "tier_added_lines": len(tier_added),
        "tier_removed_lines": len(tier_removed),
    }


def review_view_record(
    view: ReviewDiffView,
    *,
    review_attempt: int,
    candidate: str,
    rubrics: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """Describe one computed view and what each gating rubric was shown."""

    return {
        "review_attempt": review_attempt,
        "candidate": candidate,
        "candidate_diff_sha256": view.candidate_diff_sha256,
        "review_diff_sha256": view.review_diff_sha256,
        "review_diff_bytes": len(view.review_diff),
        "predecessor_state_sha256": view.predecessor_state_sha256,
        "predecessor_tree": view.predecessor_tree,
        "candidate_tree": view.candidate_tree,
        # Applying the view to the predecessor tree rebuilt the candidate
        # tree. This is not a check of the live workspace: the candidate is
        # the base-relative capture, itself taken from the workspace.
        "review_diff_reproduces_candidate": True,
        "rubrics": {name: dict(item) for name, item in rubrics.items()},
    }


__all__ = [
    "REVIEW_DIFF_BASE_SCHEMA",
    "REVIEW_SOURCE_ANCHOR_CHARS",
    "REVIEW_VIEW_PROMPT_RESERVE_CHARS",
    "ReviewDiffError",
    "ReviewDiffView",
    "ReviewPredecessorState",
    "compute_review_diff",
    "fits_single_review_call",
    "in_scope",
    "predecessor_state_from_evidence",
    "render_diff_scope_artifact",
    "resolve_commit",
    "review_view_record",
    "tier_change_section",
]
