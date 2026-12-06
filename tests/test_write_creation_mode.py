# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The mode of a file the write tools create.

A created file gets the mode a checkout gives a non-executable file:
``0o666`` masked by the process umask.  A replaced file keeps its mode.  So
deleting a tracked in-scope file and creating it again with new content is a
Git-visible content change the mutation journal accepts, while its
non-executable mode check stays exactly as fail-closed as before.
"""

from __future__ import annotations

import hashlib
import os
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from assay import Implementation
from assay.corpus.store import Corpus
from crucible.tools import ToolContext, composite
from crucible.tools import _isolated_mutation_host as host_module
from crucible.tools._isolated_mutation_host import (
    IsolatedMutationHost,
    build_isolated_toolset_spec,
)
from crucible.tools.source import build_source_tools
from crucible.tools.write import build_write_tools
from crucible.tools.write import handlers as write_handlers
from crucible.workflows import _mutation_journal as journals
from tests.test_workflows_tier_mutation_transaction import _git, _setup


_MODE_REFUSAL = "changed tracked path type, link count, or Git-invisible mode"


@contextmanager
def _umask(value: int) -> Iterator[None]:
    previous = os.umask(value)
    try:
        yield
    finally:
        os.umask(previous)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _tools(root: Path, scope: tuple[str, ...]):
    return build_write_tools(ToolContext(
        workspace_root=root,
        repo_root=root,
        write_scope=scope,
    ))


def _host(root: Path) -> IsolatedMutationHost:
    context = ToolContext(
        workspace_root=root,
        repo_root=root,
        write_scope=("target.txt",),
    )
    toolset = composite(
        build_source_tools(context),
        build_write_tools(context).filter_to({"write_source", "apply_patch"}),
    )
    spec = build_isolated_toolset_spec(
        toolset,
        expected_write_names=frozenset({"write_source", "apply_patch"}),
    )
    return IsolatedMutationHost(
        spec,
        invocation_deadline=time.monotonic() + 10.0,
    )


def _begin(repo: Path, corpus: Corpus, name: str):
    return journals.WorkspaceMutationJournal.begin(
        cwd=repo,
        journal_root=corpus.spec_dir / "runs" / name / "mutations",
        slice_id="s0",
        scope=("a.py",),
        sequence=1,
        spec=corpus.latest_spec(),
    )


def _implementation(repo: Path, corpus: Corpus) -> Implementation:
    from assay.primitives.implement import capture_workspace_delta
    from crucible.workflows._run import exec_ctx_now

    diff, files, base = capture_workspace_delta(
        cwd=str(repo), path_scope=("a.py",),
    )
    return Implementation(
        slice_id="s0",
        base_commit=base,
        result_commit=None,
        diff_ref=corpus.put_artifact(
            diff, kind="diffs", name_hint="recreated.diff",
        ),
        transcript_ref=corpus.put_artifact(
            b"[]", kind="transcripts", name_hint="recreated.json",
        ),
        files_modified=files,
        scope_escapes=(),
        classification="success",
        execution=exec_ctx_now("test"),
    )


def _delete_then_write(repo: Path, content: str) -> None:
    tools = _tools(repo, ("a.py",))
    deleted = tools.dispatch(
        "delete_source", {"file_path": "a.py", "recursive": False},
    )
    assert deleted.startswith("OK"), deleted
    assert not (repo / "a.py").exists()
    written = tools.dispatch(
        "write_source", {"file_path": "a.py", "content": content},
    )
    assert written == "OK: wrote 1 lines to a.py"


def test_journal_accepts_a_deleted_and_recreated_tracked_file(
    tmp_path: Path,
) -> None:
    with _umask(0o022):
        repo, corpus = _setup(tmp_path)
        baseline_mode = _mode(repo / "a.py")
        assert baseline_mode == 0o644
        journal = _begin(repo, corpus, "recreate")

        _delete_then_write(repo, "# rewritten a.py\n")

        validated = journal.validate_implementation(
            _implementation(repo, corpus)
        )
        assert validated.classification == "success"
        assert validated.files_modified == ("a.py",)
        assert _mode(repo / "a.py") == baseline_mode
        assert journal.restore()
    assert (repo / "a.py").read_text() == "# baseline a.py\n"


def test_journal_still_refuses_a_checkout_mode_unlike_the_default(
    tmp_path: Path,
) -> None:
    """The journal's non-executable mode check is unchanged (residual)."""

    with _umask(0o022):
        repo, corpus = _setup(tmp_path)
        (repo / "a.py").chmod(0o640)
        journal = _begin(repo, corpus, "unlike")

        _delete_then_write(repo, "# rewritten a.py\n")

        with pytest.raises(journals.MutationJournalError) as raised:
            journal.validate_implementation(_implementation(repo, corpus))
        message = str(raised.value)
        assert _MODE_REFUSAL in message
        assert "'a.py': " in message and "mode" in message
        assert _mode(repo / "a.py") == 0o644
        assert journal.restore()
    assert _mode(repo / "a.py") == 0o640
    assert (repo / "a.py").read_text() == "# baseline a.py\n"


def test_recreated_executable_tracked_file_loses_only_the_executable_bit(
    tmp_path: Path,
) -> None:
    """An executable file comes back non-executable.

    The journal treats the executable bit as Git-visible, so it accepts the
    re-created file once its other permission bits equal the checkout's.
    """

    with _umask(0o022):
        repo, corpus = _setup(tmp_path)
        (repo / "a.py").chmod(0o755)
        _git(repo, "add", "a.py")
        _git(repo, "commit", "-qm", "executable")
        journal = _begin(repo, corpus, "executable")

        _delete_then_write(repo, "# rewritten a.py\n")

        validated = journal.validate_implementation(
            _implementation(repo, corpus)
        )
        assert validated.classification == "success"
        assert _mode(repo / "a.py") == 0o644
        assert b"old mode 100755" in _git(repo, "diff", "--", "a.py")
        assert journal.restore()
    assert _mode(repo / "a.py") == 0o755


@pytest.mark.parametrize(
    ("umask", "expected"),
    [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)],
)
def test_write_source_creates_with_the_checkout_mode(
    tmp_path: Path, umask: int, expected: int,
) -> None:
    with _umask(umask):
        result = _tools(tmp_path, ("new.py",)).dispatch(
            "write_source", {"file_path": "new.py", "content": "created\n"},
        )
    assert result == "OK: wrote 1 lines to new.py"
    assert (tmp_path / "new.py").read_bytes() == b"created\n"
    assert _mode(tmp_path / "new.py") == expected
    assert not tuple(tmp_path.glob(".*.crucible-*.tmp"))


def test_created_mode_falls_back_to_the_private_stage_without_a_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(write_handlers, "_created_text_file_mode", lambda: None)
    with _umask(0o022):
        result = _tools(tmp_path, ("new.py",)).dispatch(
            "write_source", {"file_path": "new.py", "content": "created\n"},
        )
    assert result == "OK: wrote 1 lines to new.py"
    assert _mode(tmp_path / "new.py") == 0o600


@pytest.mark.parametrize("tool", ["write_source", "apply_patch"])
def test_replacing_an_existing_file_keeps_its_mode_and_writes_the_bytes(
    tmp_path: Path, tool: str,
) -> None:
    target = tmp_path / "x.py"
    target.write_bytes(b"value = 1\n")
    target.chmod(0o640)
    with _umask(0o022):
        tools = _tools(tmp_path, ("x.py",))
        if tool == "write_source":
            result = tools.dispatch("write_source", {
                "file_path": "x.py",
                "content": "value = 2\n",
                "expected_sha256": hashlib.sha256(b"value = 1\n").hexdigest(),
            })
        else:
            result = tools.dispatch("apply_patch", {
                "file_path": "x.py",
                "before": "value = 1",
                "after": "value = 2",
            })
    assert result.startswith("OK"), result
    assert target.read_bytes() == b"value = 2\n"
    assert _mode(target) == 0o640


@pytest.mark.parametrize(
    ("umask", "expected"),
    [(0o022, 0o644), (0o002, 0o664)],
)
def test_isolated_host_creates_with_the_checkout_mode(
    tmp_path: Path, umask: int, expected: int,
) -> None:
    with _umask(umask):
        host = _host(tmp_path)
        host.start()
        try:
            result = host.dispatch(
                "write_source",
                {"file_path": "target.txt", "content": "created\n"},
            )
        finally:
            host.stop()
    assert result == "OK: wrote 1 lines to target.txt"
    assert (tmp_path / "target.txt").read_bytes() == b"created\n"
    assert _mode(tmp_path / "target.txt") == expected
    assert not tuple(tmp_path.glob(".*.crucible-*.tmp"))


def test_isolated_host_replacement_keeps_the_existing_mode(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.txt"
    target.write_bytes(b"before\n")
    target.chmod(0o640)
    with _umask(0o022):
        host = _host(tmp_path)
        host.start()
        try:
            result = host.dispatch(
                "write_source",
                {
                    "file_path": "target.txt",
                    "content": "after\n",
                    "expected_sha256": hashlib.sha256(b"before\n").hexdigest(),
                },
            )
        finally:
            host.stop()
    assert result == "OK: wrote 1 lines to target.txt"
    assert target.read_bytes() == b"after\n"
    assert _mode(target) == 0o640


def test_created_mode_is_read_without_changing_the_umask() -> None:
    with _umask(0o027):
        for reader in (
            write_handlers._created_text_file_mode,
            host_module._created_text_file_mode,
        ):
            assert reader() == 0o640
            assert os.umask(0o027) == 0o027
