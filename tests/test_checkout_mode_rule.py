# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The journal's mode checks and the checkout modes the write tools create.

A file the write tools create where none existed gets the mode a checkout
gives a non-executable file: ``0o666`` masked by the process umask.  The
mutation journal treats ``0o644`` and ``0o664`` as the same reviewable
non-executable permissions, because group write is the one bit in which a
checkout's umask (``022`` or ``002``) varies a file.  No check reads a
umask, so the writer and the checker run under different umasks here and
the outcome follows the writer's alone.  Under umask ``077`` the write
tools create ``0o600``, which stays refused against a checkout mode.
Every other refusal stays: other-write, a missing read or owner-write bit,
a partial executable form, a new executable that is not exactly ``0o755``,
and a changed type.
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
from crucible.tools._isolated_mutation_host import (
    IsolatedMutationHost,
    ProcessHostedToolSet,
    build_isolated_toolset_spec,
)
from crucible.tools.profiles import build_breach_defender_profile
from crucible.tools.source import build_source_tools
from crucible.tools.write import build_write_tools
from crucible.workflows import _mutation_journal as journals
from tests import test_workflows_tier_rust_packages as rust_tier
from tests.test_workflows_tier_final_binding import (
    _UnusedBackend,
    _install_accepted_breach,
    _install_successful_final_gate,
    _run_tier,
)
from tests.test_workflows_tier_final_binding import _setup as _tier_setup
from tests.test_workflows_tier_mutation_transaction import _git, _setup


_TRACKED_REFUSAL = "changed tracked path type, link count, or Git-invisible mode"
_NEW_FILE_REFUSAL = "active parent new/type-transition file has an unreviewed mode"
_DRIFT_REFUSAL = "active parent postimage has unreviewed permission drift"


def _with_umask(request: pytest.FixtureRequest) -> Iterator[int]:
    previous = os.umask(request.param)
    try:
        yield request.param
    finally:
        os.umask(previous)


@pytest.fixture(
    params=[0o002, 0o022, 0o077],
    ids=["umask002", "umask022", "umask077"],
)
def umask(request: pytest.FixtureRequest) -> Iterator[int]:
    """Run the whole test, set-up included, under one process umask."""

    yield from _with_umask(request)


@pytest.fixture(params=[0o002, 0o022], ids=["umask002", "umask022"])
def checkout_umask(request: pytest.FixtureRequest) -> Iterator[int]:
    """The two umasks a checkout is made under on the supported hosts."""

    yield from _with_umask(request)


_UMASKS = (0o002, 0o022, 0o077)


@pytest.fixture(params=[1, 2], ids=["other_check1", "other_check2"])
def checker_umask(request: pytest.FixtureRequest, umask: int) -> int:
    """One of the two umasks, other than the writer's, the check runs under."""

    return _UMASKS[(_UMASKS.index(umask) + request.param) % len(_UMASKS)]


@contextmanager
def _umask_set(value: int) -> Iterator[None]:
    previous = os.umask(value)
    try:
        yield
    finally:
        os.umask(previous)


def _created_mode(umask: int) -> int:
    return 0o666 & ~umask & 0o777


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# --------------------------------------------------------------- the writer


def _in_process_tools(root: Path, scope: tuple[str, ...]):
    return build_write_tools(ToolContext(
        workspace_root=root,
        repo_root=root,
        write_scope=scope,
    ))


def _host(root: Path, scope: tuple[str, ...]) -> IsolatedMutationHost:
    context = ToolContext(
        workspace_root=root,
        repo_root=root,
        write_scope=scope,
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
        invocation_deadline=time.monotonic() + 30.0,
    )


def _create(route: str, root: Path, relative: str, content: str) -> str:
    arguments = {"file_path": relative, "content": content}
    if route == "in_process":
        return _in_process_tools(root, (relative,)).dispatch(
            "write_source", arguments,
        )
    host = _host(root, (relative,))
    host.start()
    try:
        return host.dispatch("write_source", arguments)
    finally:
        host.stop()


@pytest.mark.parametrize("route", ["in_process", "isolated_host"])
def test_a_created_file_gets_the_checkout_mode_of_its_umask(
    tmp_path: Path, umask: int, route: str,
) -> None:
    result = _create(route, tmp_path, "made_up.txt", "created\n")

    assert result == "OK: wrote 1 lines to made_up.txt"
    assert (tmp_path / "made_up.txt").read_bytes() == b"created\n"
    assert _mode(tmp_path / "made_up.txt") == _created_mode(umask)
    assert not tuple(tmp_path.glob(".*.crucible-*.tmp"))


@pytest.mark.parametrize("route", ["in_process", "isolated_host"])
def test_a_replaced_file_keeps_its_mode_under_every_umask(
    tmp_path: Path, umask: int, route: str,
) -> None:
    target = tmp_path / "made_up.txt"
    target.write_bytes(b"before\n")
    target.chmod(0o640)
    arguments = {
        "file_path": "made_up.txt",
        "content": "after\n",
        "expected_sha256": hashlib.sha256(b"before\n").hexdigest(),
    }
    if route == "in_process":
        result = _in_process_tools(tmp_path, ("made_up.txt",)).dispatch(
            "write_source", arguments,
        )
    else:
        host = _host(tmp_path, ("made_up.txt",))
        host.start()
        try:
            result = host.dispatch("write_source", arguments)
        finally:
            host.stop()

    assert result == "OK: wrote 1 lines to made_up.txt"
    assert target.read_bytes() == b"after\n"
    assert _mode(target) == 0o640


# ------------------------------------------------ the tracked-path check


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


def _tracked_baseline(tmp_path: Path, baseline: int) -> tuple[Path, Corpus]:
    repo, corpus = _setup(tmp_path)
    (repo / "a.py").chmod(baseline)
    if baseline & 0o111:
        _git(repo, "add", "a.py")
        _git(repo, "commit", "-qm", "executable")
    assert _mode(repo / "a.py") == baseline
    return repo, corpus


def _delete_then_create(repo: Path, route: str, content: str) -> None:
    deleted = _in_process_tools(repo, ("a.py",)).dispatch(
        "delete_source", {"file_path": "a.py", "recursive": False},
    )
    assert deleted.startswith("OK"), deleted
    assert not (repo / "a.py").exists()
    assert _create(route, repo, "a.py", content) == (
        "OK: wrote 1 lines to a.py"
    )


@pytest.mark.parametrize("baseline", [0o644, 0o664, 0o755])
@pytest.mark.parametrize("route", ["in_process", "isolated_host"])
def test_a_deleted_and_recreated_tracked_file_follows_the_writers_umask(
    tmp_path: Path,
    umask: int,
    checker_umask: int,
    route: str,
    baseline: int,
) -> None:
    """Accepted when written under ``002`` or ``022``, whatever the check's.

    Under ``077`` the write tools create ``0o600``, which is refused against
    every checkout mode, again whatever umask the check runs under.
    """

    repo, corpus = _tracked_baseline(tmp_path, baseline)
    journal = _begin(repo, corpus, "recreate")

    _delete_then_create(repo, route, "# rewritten a.py\n")
    assert _mode(repo / "a.py") == _created_mode(umask)

    implementation = _implementation(repo, corpus)
    if umask == 0o077:
        with _umask_set(checker_umask), pytest.raises(
            journals.MutationJournalError,
        ) as raised:
            journal.validate_implementation(implementation)
        assert _TRACKED_REFUSAL in str(raised.value)
    else:
        with _umask_set(checker_umask):
            validated = journal.validate_implementation(implementation)
        assert validated.classification == "success"
        assert validated.files_modified == ("a.py",)
    assert journal.restore()
    assert _mode(repo / "a.py") == baseline
    assert (repo / "a.py").read_text() == "# baseline a.py\n"


@pytest.mark.parametrize(
    ("checkout_mask", "baseline"),
    [(0o077, 0o600), (0o027, 0o640)],
    ids=["checkout077", "checkout027"],
)
@pytest.mark.parametrize(
    "checker_umask", [0o002, 0o022], ids=["check002", "check022"],
)
@pytest.mark.parametrize("route", ["in_process", "isolated_host"])
def test_a_private_checkout_recreated_under_its_own_umask_is_accepted(
    tmp_path: Path,
    checker_umask: int,
    route: str,
    checkout_mask: int,
    baseline: int,
) -> None:
    """A ``0o600`` or ``0o640`` checkout keeps its mode when re-created.

    The write tools run under the checkout's own umask, so the re-created
    file has the baseline's mode and the check accepts it under any umask.
    """

    with _umask_set(checkout_mask):
        repo, corpus = _tracked_baseline(tmp_path, baseline)
        journal = _begin(repo, corpus, "private")
        _delete_then_create(repo, route, "# rewritten a.py\n")
        assert _mode(repo / "a.py") == baseline
        implementation = _implementation(repo, corpus)

    with _umask_set(checker_umask):
        validated = journal.validate_implementation(implementation)
    assert validated.classification == "success"
    assert validated.files_modified == ("a.py",)
    assert journal.restore()
    assert _mode(repo / "a.py") == baseline


@pytest.mark.parametrize(
    ("baseline", "after"),
    [
        (0o640, None),  # re-created under a umask other than its checkout's
        (0o644, 0o666),  # world-writable
        (0o644, 0o600),  # group and other read removed
        (0o664, 0o660),  # other read removed
    ],
)
def test_a_tracked_file_outside_the_checkout_modes_is_still_refused(
    tmp_path: Path, umask: int, baseline: int, after: int | None,
) -> None:
    repo, corpus = _tracked_baseline(tmp_path, baseline)
    journal = _begin(repo, corpus, "refused")

    _delete_then_create(repo, "in_process", "# rewritten a.py\n")
    if after is not None:
        (repo / "a.py").chmod(after)

    with pytest.raises(journals.MutationJournalError) as raised:
        journal.validate_implementation(_implementation(repo, corpus))
    message = str(raised.value)
    assert _TRACKED_REFUSAL in message
    assert "'a.py': " in message and "mode" in message
    assert journal.restore()
    assert _mode(repo / "a.py") == baseline


@pytest.mark.parametrize("after", [0o775, 0o765, 0o675])
def test_stated_widening_a_tracked_0644_file_may_become_group_writable(
    tmp_path: Path, umask: int, after: int,
) -> None:
    """The rule's stated widening in the tracked-path check.

    The non-executable bits move from ``0o644`` to ``0o664``, both checkout
    modes, and this check leaves the executable bits to Git.
    """

    repo, corpus = _tracked_baseline(tmp_path, 0o644)
    journal = _begin(repo, corpus, "widening")

    (repo / "a.py").write_text("# rewritten a.py\n")
    (repo / "a.py").chmod(after)

    validated = journal.validate_implementation(_implementation(repo, corpus))
    assert validated.classification == "success"
    assert journal.restore()
    assert _mode(repo / "a.py") == 0o644


def test_a_tracked_file_made_executable_is_accepted_as_before(
    tmp_path: Path, umask: int,
) -> None:
    repo, corpus = _tracked_baseline(tmp_path, 0o644)
    journal = _begin(repo, corpus, "executable")

    (repo / "a.py").write_text("# rewritten a.py\n")
    (repo / "a.py").chmod(0o755)

    validated = journal.validate_implementation(_implementation(repo, corpus))
    assert validated.classification == "success"
    assert b"new mode 100755" in _git(repo, "diff", "--", "a.py")
    assert journal.restore()
    assert _mode(repo / "a.py") == 0o644


# ------------------------------------------- the active-parent handoff check


def _record(mode: int, *, kind: str = "file") -> journals._ActiveParentPostimageRecord:
    return journals._ActiveParentPostimageRecord(  # noqa: SLF001
        path="pkg/made_up.py",
        kind=kind,  # type: ignore[arg-type]
        parent_chain=((1, 2), (1, 3)),
        missing_parent_index=None,
        device=1,
        inode=4,
        mode=mode,
        sha256="0" * 64 if kind == "file" else None,
        size=1 if kind == "file" else None,
        target="elsewhere" if kind == "symlink" else None,
    )


def _check(baseline: dict | None, record) -> None:
    journals._assert_reviewable_active_parent_transition(  # noqa: SLF001
        "pkg/made_up.py", baseline, record,
    )


@pytest.mark.parametrize("baseline", [None, {"kind": "missing"}])
@pytest.mark.parametrize("mode", [0o644, 0o664, 0o755])
def test_handoff_admits_a_new_file_at_a_checkout_mode(
    umask: int, baseline: dict | None, mode: int,
) -> None:
    _check(baseline, _record(mode))


@pytest.mark.parametrize("baseline", [None, {"kind": "missing"}])
@pytest.mark.parametrize(
    "mode",
    [0o775, 0o666, 0o600, 0o640, 0o660, 0o744, 0o754, 0o700, 0o4755, 0o1644],
)
def test_handoff_refuses_a_new_file_at_any_other_mode(
    umask: int, baseline: dict | None, mode: int,
) -> None:
    with pytest.raises(journals.MutationJournalError) as raised:
        _check(baseline, _record(mode))
    assert _NEW_FILE_REFUSAL in str(raised.value)


def test_handoff_symlink_rules_are_unchanged(umask: int) -> None:
    _check(None, _record(0o777, kind="symlink"))
    with pytest.raises(journals.MutationJournalError):
        _check(None, _record(0o755, kind="symlink"))


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (0o644, 0o664),
        (0o664, 0o644),
        (0o644, 0o755),
        (0o755, 0o664),
        (0o664, 0o775),
        (0o640, 0o640),
        (0o640, 0o751),
    ],
)
def test_handoff_admits_a_baselined_file_within_the_rule(
    umask: int, before: int, after: int,
) -> None:
    _check({"kind": "file", "mode": before, "xattrs": {}}, _record(after))


def test_stated_widening_handoff_admits_a_baselined_0644_file_at_0775(
    umask: int,
) -> None:
    """The rule's stated widening at the handoff: ``0o644`` to ``0o775``.

    The non-executable bits are both checkout modes and the executable bits
    change as a whole, so the file passes; a new file at ``0o775`` does not.
    """

    _check({"kind": "file", "mode": 0o644, "xattrs": {}}, _record(0o775))


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (0o644, 0o666),
        (0o644, 0o600),
        (0o640, 0o644),
        (0o644, 0o640),
        (0o644, 0o654),
        (0o664, 0o674),
        (0o644, 0o4755),
    ],
)
def test_handoff_refuses_a_baselined_file_outside_the_rule(
    umask: int, before: int, after: int,
) -> None:
    with pytest.raises(journals.MutationJournalError) as raised:
        _check({"kind": "file", "mode": before, "xattrs": {}}, _record(after))
    assert _DRIFT_REFUSAL in str(raised.value)


# ------------------------------- a tier driven end to end to the handoff


def _hosted_defender_create(repo: Path, relative: str, content: str) -> None:
    """Create one new file through the repair role's hosted write tool."""

    context = ToolContext(
        workspace_root=repo, repo_root=repo, write_scope=(relative,),
    )
    profile = build_breach_defender_profile(context)
    spec = build_isolated_toolset_spec(
        profile,
        expected_write_names=frozenset(
            str(name) for name in getattr(profile, "write_names", ())
        ),
    )
    assert not (repo / relative).exists()
    with IsolatedMutationHost(
        spec, invocation_deadline=time.monotonic() + 60.0,
    ) as host:
        result = ProcessHostedToolSet(profile, host).dispatch(
            "write_source", {"file_path": relative, "content": content},
        )
    assert result.startswith("OK: wrote"), result


def _observe_handoff(monkeypatch: pytest.MonkeyPatch, relative: str) -> dict:
    seen: dict = {"checked": [], "handed_off": False}
    capture = (
        journals.WorkspaceMutationJournal.capture_active_parent_postimage_handoff
    )

    def _capture(self, paths):
        rendered = tuple(paths)
        seen["handed_off"] = seen["handed_off"] or relative in rendered
        return capture(self, rendered)

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "capture_active_parent_postimage_handoff",
        _capture,
    )
    check = journals._assert_reviewable_active_parent_transition  # noqa: SLF001

    def _observed_check(path, baseline, record):
        if path == relative:
            seen["checked"].append((
                None if baseline is None else baseline.get("kind"),
                record.mode,
            ))
        return check(path, baseline, record)

    monkeypatch.setattr(
        journals, "_assert_reviewable_active_parent_transition", _observed_check,
    )
    return seen


# The tier cases run under the two checkout umasks only.  Under umask
# ``077`` the write tools create ``0o600``, which the handoff refuses as a
# new file; that refusal is left to the unit and tracked cases above, and
# no tier run under ``077`` is asserted here.


@pytest.mark.parametrize("chmod", [None, 0o664], ids=["tool_mode", "group_write"])
def test_a_repair_role_new_file_passes_the_handoff_in_a_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout_umask: int,
    chmod: int | None,
) -> None:
    new_file = "made_up_helper.py"
    repo, corpus, tier, _slice = _tier_setup(
        tmp_path, extra_creates_paths=(new_file,),
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _defender() -> None:
        (repo / "a.py").write_text("value = 'defender final'\n")
        _hosted_defender_create(repo, new_file, "MADE_UP = 1\n")
        if chmod is not None:
            (repo / new_file).chmod(chmod)

    _install_accepted_breach(
        monkeypatch, repo, corpus,
        candidate_mutation=_defender,
        candidate_scope=("a.py", new_file),
    )
    _install_successful_final_gate(monkeypatch)
    seen = _observe_handoff(monkeypatch, new_file)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0

    expected = _created_mode(checkout_umask) if chmod is None else chmod
    assert seen["handed_off"] is True
    assert seen["checked"] == [("missing", expected)]
    assert _mode(repo / new_file) == expected


def test_a_repair_role_new_file_passes_the_handoff_in_a_package_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout_umask: int,
) -> None:
    from crucible.workflows import tier as tier_workflow

    names = ("made_a", "made_b")
    sources = tuple(f"crates/{name}/src/lib.rs" for name in names)
    new_file = "crates/made_a/src/made_up_extra.rs"
    repo, corpus, tier, _slice = _tier_setup(
        tmp_path,
        runners={"dev_verify": rust_tier._DEEPSWE_DEV_VERIFY_RUNNER},
        extra_creates_paths=(*sources, new_file),
        seed_files={
            source: "pub fn value() -> u8 { 1 }\n" for source in sources
        },
    )
    members = ", ".join(f'"crates/{name}"' for name in names)
    (repo / "Cargo.toml").write_text(
        f"[workspace]\nmembers = [{members}]\nresolver = \"2\"\n",
        encoding="utf-8",
    )
    for name in names:
        (repo / "crates" / name / "Cargo.toml").write_text(
            rust_tier._manifest(name), encoding="utf-8",
        )
    rust_tier._bind(monkeypatch, rust_tier._contained_members(names))
    rust_tier._install_rust_breach(
        monkeypatch, repo, corpus,
        writes=rust_tier._generated(names), argv_sink=[],
    )
    inner = tier_workflow.breach_workflow.main

    def _child(argv, **kwargs):
        _hosted_defender_create(repo, new_file, "pub fn extra() -> u8 { 2 }\n")
        return inner(argv, **kwargs)

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _child)
    _install_successful_final_gate(monkeypatch)
    seen = _observe_handoff(monkeypatch, new_file)

    assert rust_tier._run(repo, corpus, tier) == 0

    assert seen["handed_off"] is True
    expected = _created_mode(checkout_umask)
    assert seen["checked"] == [("missing", expected)]
    assert _mode(repo / new_file) == expected


def test_mixed_plan_ownership_ships_under_each_checkout_umask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout_umask: int,
) -> None:
    """The plan-owned generated file keeps the creator's umask mode."""

    rust_tier.test_deepswe_multi_package_mixed_plan_ownership(
        tmp_path, monkeypatch,
    )
    shipped = tmp_path / "repo" / rust_tier._generated(("alpha", "beta"))[1]
    assert _mode(shipped) == 0o666 & ~checkout_umask
