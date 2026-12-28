# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Check the Git-visible changes in a trusted, locked Handoff checkout."""

import stat
from pathlib import Path

from assay.primitives.implement import GitCaptureError, capture_workspace_delta

from ._mutation_journal import (
    MutationJournalError,
    _git,
    _git_status_paths,
    _hidden_index_paths,
    normalize_workspace_path,
)
from ._reaper import _bound_entry_metadata
from ._rollback import _git_head_entry, _git_index_mode
from .reconcile import (
    _directive_scope,
    _implementation_postimages,
    _path_allowed_by_scope,
)


class StrictScopeError(Exception):
    def __init__(self, reason: str, outside: tuple[str, ...] = ()) -> None:
        super().__init__(reason)
        self.outside = outside


def require_strict_scope(
    root: Path,
    root_fd: int,
    scope: tuple[str, ...],
    candidate: tuple[bytes, tuple[str, ...], str],
) -> None:
    """Require the entire Git-visible change to equal the scoped candidate."""
    try:
        observed = capture_workspace_delta(cwd=str(root), path_scope=None)
        policy = _directive_scope(root, observed[2], frozenset(scope))
        if policy is None:
            raise StrictScopeError("cannot establish canonical directive scope")
        if _hidden_index_paths(_git(root, "ls-files", "-v", "-z")):
            raise StrictScopeError("Git index flags hide workspace changes")

        # Capture lists only rename destinations. The journal's porcelain
        # parser also includes sources and index changes masked by later edits.
        paths = _git_status_paths(root) | set(observed[1])
        outside = tuple(
            sorted(p for p in paths if not _path_allowed_by_scope(p, policy))
        )
        if outside:
            raise StrictScopeError("changes outside the selected slice scope", outside)
        if observed != candidate or not observed[0]:
            raise StrictScopeError(
                "a nonempty scoped patch must match the entire Git delta"
            )

        # A staged edit undone in the worktree still appears in status but
        # is absent from the cumulative patch that will be recorded.
        replay = _implementation_postimages(root, observed[2], observed[0], paths)
        if replay is None:
            raise StrictScopeError("cannot reconstruct the scoped patch")
        _, touched, renames = replay
        sources = {source for source, _ in renames}
        if paths != touched or touched - sources != set(observed[1]):
            raise StrictScopeError("Git status and patch paths disagree")

        # A staged link can have an ordinary file at its worktree path, and
        # a deleted link has no worktree entry. Check all three views.
        for path in sorted(paths):
            if normalize_workspace_path(root, path) != path:
                raise StrictScopeError(f"noncanonical changed path {path!r}")
            entry = _bound_entry_metadata(root, root_fd, path)
            head = _git_head_entry(root_fd, path)
            modes = (_git_index_mode(root_fd, path), head[0] if head else None)
            if any(mode not in {None, "100644", "100755"} for mode in modes) or (
                entry is not None
                and (not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1)
            ):
                raise StrictScopeError(f"symlink or unsupported changed file {path!r}")
    except (GitCaptureError, MutationJournalError, OSError, ValueError) as exc:
        raise StrictScopeError(f"cannot prove strict scope: {exc}") from exc
