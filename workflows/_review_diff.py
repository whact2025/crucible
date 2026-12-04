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

from assay.primitives.review import (
    _MAX_ARTIFACT_CHARS,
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
