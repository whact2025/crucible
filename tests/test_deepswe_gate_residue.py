# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Paths a development gate run creates in the checkout it verifies.

The clean development-verifier preflight runs the gate once on the untouched
candidate and baseline checkouts and removes what that run created.  A later
slice gate that leaves the same paths charges them to the slice: a new file
Git reports is a scope escape, a new directory inside the mutation journal's
directory authority is a changed topology.

The preflight therefore records exactly the paths a slice gate objects to,
the task summary shows them, and the development verifier removes them again
after each gate run in which they were new.  A tracked file or symlink the
run rewrote with identical content is recorded too; it is not removed, and
every journal of a later tier accepts such a rewrite of a recorded path after
checking its content.  These tests pair every kind of path with the slice
gate's verdict, run the two generated shell scripts on a real tree, and
follow both records from the preflight to a cascade gate run.
"""

from __future__ import annotations

import copy
import io
import json
import os
import shutil
import stat
import subprocess
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from assay import Implementation
from assay.corpus.store import Corpus

from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.workflows import _deepswe_baseline_preflight as baseline_preflight
from crucible.workflows import _mutation_journal as journals
from crucible.workflows import deepswe as wf
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
from crucible.workflows._mutation_journal import MutationJournalError
from crucible.workflows._provider_settlement import (
    ProviderSettlementCleanupError,
)
from tests import test_workflows_tier_empty_diff_retry as tier_harness
from tests.test_mutation_journal_recorded_rewrites import (
    _rewrite,
    _xattrs_supported,
)
from tests.test_workflows_deepswe import (
    _build_corpus,
    _patch_container_lifecycle,
    _preflight_checkout_image,
    _prepare_parent_run,
)
from tests.test_workflows_tier_empty_diff_retry import (
    _WriteTargetBackend,
    _contract_aware_build_verify_stub,
    _run,
    _successful_gate_outcome,
)


# ---------- what a gate run can leave behind ----------


_IGNORE_RULES = "build/\n*.log\n"
_COMMITTED_FILES = {".gitignore": _IGNORE_RULES, "pkg/mod.py": "value = 1\n"}
_SELF_IGNORING = (("{}/.gitignore", "*\n"), ("{}/CACHEDIR.TAG", "cache\n"))


@dataclass(frozen=True)
class _GateResidue:
    """One kind of path a passing gate run leaves in the checkout.

    ``recorded`` is the root the preflight records for it, ``None`` when a
    slice gate accepts the path and the preflight therefore records nothing.
    """

    files: tuple[tuple[str, str], ...] = ()
    directories: tuple[str, ...] = ()
    recorded: str | None = None

    def create(self, root: Path) -> None:
        for relative in self.directories:
            (root / relative).mkdir(parents=True)
        for relative, content in self.files:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    def remove(self, root: Path) -> None:
        assert self.recorded is not None
        path = root / self.recorded
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    @property
    def records_a_file(self) -> bool:
        return any(relative == self.recorded for relative, _ in self.files)


def _self_ignoring(directory: str) -> tuple[tuple[str, str], ...]:
    return tuple(
        (name.format(directory), content) for name, content in _SELF_IGNORING
    )


_RESIDUE = {
    "file": _GateResidue(
        files=(("gate-created.lock", "locked\n"),),
        recorded="gate-created.lock",
    ),
    "directory": _GateResidue(
        files=(("gate-report/index.html", "report\n"),),
        recorded="gate-report",
    ),
    "empty_directory": _GateResidue(
        directories=("gate-empty",),
        recorded="gate-empty",
    ),
    "file_below_tracked_directory": _GateResidue(
        files=(("pkg/gate-created.txt", "created\n"),),
        recorded="pkg/gate-created.txt",
    ),
    "nested_self_ignoring_directory": _GateResidue(
        files=_self_ignoring("pkg/.pytest_cache"),
        recorded="pkg/.pytest_cache",
    ),
    "nested_pattern_ignored_directory": _GateResidue(
        files=(("pkg/build/out.txt", "built\n"),),
        recorded="pkg/build",
    ),
    "nested_directory_holding_an_ignored_file": _GateResidue(
        files=(("pkg/logs/run.log", "log\n"),),
        recorded="pkg/logs",
    ),
    "top_level_self_ignoring_directory": _GateResidue(
        files=_self_ignoring(".pytest_cache"),
    ),
    "top_level_pattern_ignored_directory": _GateResidue(
        files=(("build/out.txt", "built\n"),),
    ),
    "top_level_directory_holding_an_ignored_directory": _GateResidue(
        files=(("gate-out/build/out.txt", "built\n"),),
    ),
    "top_level_directory_holding_an_ignored_file": _GateResidue(
        files=(("gate-logs/run.log", "log\n"),),
    ),
    "nested_ignored_file": _GateResidue(
        files=(("pkg/run.log", "log\n"),),
    ),
}
_RECORDED = tuple(
    sorted(
        residue.recorded
        for residue in _RESIDUE.values()
        if residue.recorded is not None
    )
)


# Untracked directories the image brought along, one of them empty.  Git
# lists each as one collapsed root, before and after a gate run adds to it.
_INHERITED_DIRECTORY = "inherited-dir"
_INHERITED_EMPTY_DIRECTORY = "inherited-empty"


def _inherit_untracked_directories(checkout: Path) -> None:
    (checkout / _INHERITED_DIRECTORY).mkdir()
    (checkout / _INHERITED_DIRECTORY / "old.txt").write_text(
        "old\n",
        encoding="utf-8",
    )
    (checkout / _INHERITED_EMPTY_DIRECTORY).mkdir()


# Ignored dependency directories the image brought along.  The guarded one
# holds an untracked attribute-policy file, which every mutation journal
# snapshots, so the journal keeps that ignored root inside its directory
# authority and guards every directory below it.  The opaque one holds none
# and stays outside that authority.
_GUARDED_IGNORED_ROOT = "vendor-deps"
_OPAQUE_IGNORED_ROOT = "opaque-deps"


def _inherit_ignored_dependency_roots(checkout: Path) -> None:
    info = checkout / ".git" / "info"
    info.mkdir(exist_ok=True)
    with open(info / "exclude", "a", encoding="utf-8") as exclude:
        exclude.write(f"{_GUARDED_IGNORED_ROOT}/\n{_OPAQUE_IGNORED_ROOT}/\n")
    for root, attributes in (
        (_GUARDED_IGNORED_ROOT, True),
        (_OPAQUE_IGNORED_ROOT, False),
    ):
        package = checkout / root / "store" / "pkg-a"
        package.mkdir(parents=True)
        (package / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
        if attributes:
            (package / ".gitattributes").write_text(
                "* text=auto\n",
                encoding="utf-8",
            )
        # A linked dependency entry, as package managers lay them out.
        (checkout / root / "pkg-a").symlink_to("store/pkg-a")


# What a gate run can add below those inherited roots.
_BELOW_IGNORED_ROOTS = {
    "directory_below_a_guarded_ignored_root": _GateResidue(
        files=((f"{_GUARDED_IGNORED_ROOT}/.cache/tool/k.json", "{}\n"),),
        recorded=f"{_GUARDED_IGNORED_ROOT}/.cache",
    ),
    "directory_below_an_opaque_ignored_root": _GateResidue(
        files=((f"{_OPAQUE_IGNORED_ROOT}/.cache/tool/k.json", "{}\n"),),
    ),
}


def _exception_chain(error: BaseException) -> str:
    """Render an error with its causes and contexts, as a CI log shows it."""

    return "".join(traceback.format_exception(error))


# ---------- the preflight records what its gate run created ----------


def _init_checkout(path: Path, *, label: str) -> None:
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    (path / "tracked.txt").write_text(f"{label}\n", encoding="utf-8")
    for relative, content in _COMMITTED_FILES.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Crucible Test",
            "-c",
            "user.email=crucible@example.invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=path,
        check=True,
    )
    # Dirt the image brought along is not created by the gate.
    (path / "inherited-untracked.txt").write_text(
        f"{label}-untracked\n",
        encoding="utf-8",
    )


class _Preflight:
    """One preflight over two fresh checkouts with a stubbed gate run."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch,
        *,
        inherit: Callable[[Path], None] | None = None,
    ) -> None:
        self.candidate = tmp_path / "candidate"
        self.baseline = tmp_path / "baseline"
        _init_checkout(self.candidate, label="candidate")
        _init_checkout(self.baseline, label="baseline")
        self.workspaces = (self.candidate, self.baseline)
        if inherit is not None:
            for workspace in self.workspaces:
                inherit(workspace)
        self.image = {
            workspace: _preflight_checkout_image(workspace)
            for workspace in self.workspaces
        }
        self.receipts: list[
            baseline_preflight.DevelopmentPreflightRestorationReceipt
        ] = []
        self.gate_ran = False
        self._tmp_path = tmp_path
        self._monkeypatch = monkeypatch

    def run(self, gate) -> BuildVerifyOutcome:
        from crucible.workflows import _build_verify

        def _gate(*_args, **_kwargs):
            for workspace in self.workspaces:
                gate(workspace)
            self.gate_ran = True
            return BuildVerifyOutcome(
                "success",
                build=None,
                verify=None,
                dev_verify=None,
            )

        self._monkeypatch.setattr(_build_verify, "build_and_verify", _gate)
        return baseline_preflight.run_development_verifier_preflight(
            spec=None,
            candidate_workspace=self.candidate,
            baseline_workspace=self.baseline,
            log_dir=self._tmp_path / "logs",
            journal_root=(
                self._tmp_path
                / "task-corpus"
                / "runs"
                / "attempt"
                / "final_gate_mutations"
            ),
            extra_parameters={
                "deepswe_metadata": {
                    "language": "python",
                    "container_id": "candidate-container",
                    "baseline_container_id": "baseline-container",
                },
            },
            restoration_callback=self.receipts.append,
        )

    def assert_restored(self) -> None:
        for workspace in self.workspaces:
            assert _preflight_checkout_image(workspace) == self.image[workspace]

    def fail_listing_after(self, calls: int, error: BaseException) -> None:
        """Let the listing of gate residue succeed ``calls`` times, then raise.

        The preflight lists each checkout once before its gate run (the
        candidate first) and once after it.
        """

        listing = baseline_preflight._preflight_gate_residue
        listed: list[Path] = []

        def _listing(worktree: Path):
            listed.append(worktree)
            if len(listed) > calls:
                raise error
            return listing(worktree)

        self._monkeypatch.setattr(
            baseline_preflight,
            "_preflight_gate_residue",
            _listing,
        )


def test_preflight_records_the_paths_a_slice_gate_would_charge(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(tmp_path, monkeypatch)

    def _gate(workspace: Path) -> None:
        for residue in _RESIDUE.values():
            residue.create(workspace)
        (workspace / "inherited-untracked.txt").write_text(
            "overwritten\n",
            encoding="utf-8",
        )
        # The file stays where the image put it; the gate run only stops
        # Git from tracking it, so it joins the untracked listing.
        subprocess.run(
            ["git", "rm", "--cached", "-q", "tracked.txt"],
            cwd=workspace,
            check=True,
        )

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    assert len(preflight.receipts) == 1
    receipt = preflight.receipts[0]
    # Every kind a slice gate fails on, and none it accepts: no top-level
    # ignored directory, no ignored file, and no path the checkout had
    # before the gate ran, overwritten or newly untracked.
    assert [item.gate_created_paths for item in receipt.workspaces] == [
        _RECORDED,
        _RECORDED,
    ]
    payload = receipt.to_payload()
    assert [item["gate_created_paths"] for item in payload["workspaces"]] == [
        list(_RECORDED),
        list(_RECORDED),
    ]
    restored = baseline_preflight.DevelopmentPreflightRestorationReceipt
    assert restored.from_payload(json.loads(json.dumps(payload))) == receipt
    preflight.assert_restored()


def test_preflight_listing_failure_is_its_own_error_after_the_restore(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(tmp_path, monkeypatch)
    preflight.fail_listing_after(
        2,
        MutationJournalError("git ls-files is unavailable"),
    )

    with pytest.raises(MutationJournalError) as caught:
        preflight.run(_RESIDUE["file"].create)

    message = str(caught.value)
    assert preflight.gate_ran
    assert "could not list the paths its gate run created" in message
    assert "did not exactly restore" not in message
    assert "git ls-files is unavailable" in str(caught.value.__cause__)
    # Both checkouts were restored; only the evidence is missing.
    assert preflight.receipts == []
    preflight.assert_restored()


def test_preflight_listing_interrupt_is_raised_after_the_restore(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(tmp_path, monkeypatch)
    interrupt = KeyboardInterrupt("operator interrupt during the listing")
    preflight.fail_listing_after(2, interrupt)

    with pytest.raises(KeyboardInterrupt) as caught:
        preflight.run(_RESIDUE["file"].create)

    # A control-flow exception is never replaced by a preflight error, and
    # it does not stop the rollback of either checkout.
    assert caught.value is interrupt
    assert preflight.gate_ran
    assert preflight.receipts == []
    preflight.assert_restored()


def test_preflight_listing_failure_after_a_failed_gate_run_keeps_both_errors(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(tmp_path, monkeypatch)
    preflight.fail_listing_after(
        2,
        MutationJournalError("git ls-files is unavailable"),
    )

    def _gate(workspace: Path) -> None:
        _RESIDUE["file"].create(workspace)
        if workspace == preflight.baseline:
            raise RuntimeError("gate runner crashed")

    with pytest.raises(MutationJournalError) as caught:
        preflight.run(_gate)

    # The missing evidence is the error that ends the preflight, as for a
    # receipt that cannot be built; the gate's own error stays in its chain.
    assert "could not list the paths its gate run created" in str(caught.value)
    assert "git ls-files is unavailable" in str(caught.value.__cause__)
    assert "RuntimeError: gate runner crashed" in _exception_chain(caught.value)
    assert not preflight.gate_ran
    assert preflight.receipts == []
    preflight.assert_restored()


def test_preflight_listing_failure_before_the_gate_run_stops_the_preflight(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(tmp_path, monkeypatch)
    # The candidate is listed; the baseline listing fails with both
    # journals already open.
    preflight.fail_listing_after(
        1,
        MutationJournalError("git ls-files is unavailable"),
    )

    with pytest.raises(MutationJournalError) as caught:
        preflight.run(_RESIDUE["file"].create)

    # The listing error itself: no gate ran, so nothing is said about one.
    assert str(caught.value) == "git ls-files is unavailable"
    assert not preflight.gate_ran
    assert preflight.receipts == []
    preflight.assert_restored()


def test_preflight_does_not_record_what_changes_inside_an_inherited_path(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_inherit_untracked_directories,
    )

    def _gate(workspace: Path) -> None:
        _RESIDUE["file"].create(workspace)
        for directory in (_INHERITED_DIRECTORY, _INHERITED_EMPTY_DIRECTORY):
            (workspace / directory / "gate-new.txt").write_text(
                "new\n",
                encoding="utf-8",
            )
        (workspace / _INHERITED_DIRECTORY / "old.txt").write_text(
            "overwritten\n",
            encoding="utf-8",
        )
        (workspace / "pkg" / "mod.py").write_text("value = 3\n", encoding="utf-8")

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    # Git lists an untracked directory as one root however full it is, so
    # nothing added below one is new to the listing; a changed file names no
    # path to remove.  Only the new top-level file is recorded.
    assert [
        item.gate_created_paths for item in preflight.receipts[0].workspaces
    ] == [("gate-created.lock",), ("gate-created.lock",)]
    # All of it is restored all the same.
    preflight.assert_restored()


def test_preflight_records_a_directory_added_below_a_guarded_ignored_root(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_inherit_ignored_dependency_roots,
    )
    # Only the root holding an attribute-policy file is guarded and walked;
    # a linked entry is listed as nothing and never followed.
    residue = baseline_preflight._preflight_gate_residue(preflight.candidate)
    assert residue[1] == {_GUARDED_IGNORED_ROOT, _OPAQUE_IGNORED_ROOT}
    assert residue[2] == {_GUARDED_IGNORED_ROOT}
    assert residue[3] == {
        f"{_GUARDED_IGNORED_ROOT}/store",
        f"{_GUARDED_IGNORED_ROOT}/store/pkg-a",
    }

    def _gate(workspace: Path) -> None:
        for kind in _BELOW_IGNORED_ROOTS.values():
            kind.create(workspace)

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    # The topmost new directory below the guarded root, and nothing below
    # the opaque root, which a slice gate accepts.
    recorded = _BELOW_IGNORED_ROOTS[
        "directory_below_a_guarded_ignored_root"
    ].recorded
    assert [
        item.gate_created_paths for item in preflight.receipts[0].workspaces
    ] == [(recorded,), (recorded,)]
    assert dv.gate_created_paths_evidence((recorded,)) is not None
    preflight.assert_restored()


def test_preflight_records_a_name_that_is_not_valid_utf8_as_decoded(
    tmp_path: Path,
    monkeypatch,
):
    raw_name = b"gate-\xff.lock"
    decoded = os.fsdecode(raw_name)
    # A file system that requires UTF-8 file names cannot hold this fixture.
    name_probe = os.path.join(os.fsencode(tmp_path), raw_name)
    try:
        with open(name_probe, "wb"):
            pass
    except OSError as exc:
        pytest.skip(
            "the file system refuses a file name that is not valid UTF-8: "
            f"{exc}"
        )
    os.unlink(name_probe)
    preflight = _Preflight(tmp_path, monkeypatch)

    def _gate(workspace: Path) -> None:
        with open(os.path.join(os.fsencode(workspace), raw_name), "wb") as file:
            file.write(b"locked\n")

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    receipt = preflight.receipts[0]
    assert [item.gate_created_paths for item in receipt.workspaces] == [
        (decoded,),
        (decoded,),
    ]
    # The receipt keeps the exact name; JSON carries its escaped surrogate.
    restored = baseline_preflight.DevelopmentPreflightRestorationReceipt
    assert restored.from_payload(
        json.loads(json.dumps(receipt.to_payload()))
    ) == receipt
    # A later gate run is never bound to a name it cannot quote exactly.
    assert dv.gate_created_paths_evidence((decoded,)) is None
    preflight.assert_restored()


# ---------- each kind of path, paired with the slice gate's verdict ----------


def _slice_classification(
    tmp_path: Path,
    monkeypatch,
    gate,
    *,
    inherit: Callable[[Path], None] | None = None,
) -> str:
    """Run one slice whose passing gate calls ``gate(repo)``.

    Returns the slice classification.  A journal or settlement error that
    ends the tier without one propagates with its whole chain.  ``inherit``
    leaves untracked paths in a repository that tracks only its target file.
    """

    from crucible.workflows import tier as tier_workflow

    def _gate(*_args, **_kwargs):
        gate(tmp_path / "repo")
        return _successful_gate_outcome()

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )
    committed_files: dict[str, str] | None = dict(_COMMITTED_FILES)
    if inherit is not None:
        # The fixtures are committed with ``git add -A``, which would track
        # whatever the repository inherited before them.
        committed_files = None
        init_repo = tier_harness._init_repo

        def _init_repo(repo: Path) -> str:
            base = init_repo(repo)
            inherit(repo)
            return base

        monkeypatch.setattr(tier_harness, "_init_repo", _init_repo)
    rc, summary, _repo = _run(
        tmp_path,
        monkeypatch,
        _WriteTargetBackend(),
        skip_build_verify=False,
        committed_files=committed_files,
    )
    phase = summary["phase_1_slices"][0]
    # The implementer wrote only its declared file and the gate passed.
    assert phase["build_verify"] == "success"
    assert (rc == 0) == (phase["classification"] == "success")
    return phase["classification"]


def _held_by_the_journal() -> tuple[frozenset[object], ...]:
    """The lock descriptors the journal holds and its live transactions."""

    return (
        frozenset(journals._HELD_AUTHORITY_DESCRIPTORS),
        frozenset(journals._HELD_LOCK_DESCRIPTORS),
        frozenset(journals._LIVE_TRANSACTIONS),
    )


def _newly_held_by_the_journal(
    before: tuple[frozenset[object], ...],
) -> tuple[frozenset[object], ...]:
    """What the journal holds now and did not hold ``before``."""

    return tuple(
        now - then for now, then in zip(_held_by_the_journal(), before)
    )


def _uncommitted(repo: Path) -> list[str]:
    """What Git reports besides the commit, ignored paths included."""

    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--ignored"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def _retained_scope_escapes(tmp_path: Path) -> tuple[str, ...]:
    """The paths the tier charged to the slice it rolled back."""

    corpus = Corpus(tmp_path / "corpus")
    retained = corpus.get_record(
        corpus.latest_spec().implementation_refs[-1],
        as_type=Implementation,
    )
    return retained.scope_escapes


@pytest.mark.parametrize(
    "kind",
    [
        kind
        for kind, residue in _RESIDUE.items()
        if residue.recorded is not None and kind != "file"
    ],
)
def test_slice_gate_charges_every_recorded_kind_to_the_slice(
    tmp_path: Path,
    monkeypatch,
    kind: str,
):
    # ``file`` is paired below, through the real verifier.
    residue = _RESIDUE[kind]
    recorded = residue.recorded

    if residue.records_a_file:
        assert _slice_classification(
            tmp_path,
            monkeypatch,
            residue.create,
        ) == "hard_fail_scope_escape"
        assert _retained_scope_escapes(tmp_path) == (recorded,)
        return

    # For a new directory the tier does not classify the slice: its journal
    # refuses the changed topology, directly or while settling the slice.
    held_before = _held_by_the_journal()
    with pytest.raises(
        (MutationJournalError, ProviderSettlementCleanupError)
    ) as caught:
        _slice_classification(tmp_path, monkeypatch, residue.create)
    # Rendered before the owner is settled: a retry rebinds the cause.
    refusal = _exception_chain(caught.value)
    repo = tmp_path / "repo"
    nothing = (frozenset(), frozenset(), frozenset())

    if isinstance(caught.value, ProviderSettlementCleanupError):
        # Refused while settling: the rollback does not remove a directory
        # that is not empty, so the tier ended with its cleanup owner still
        # holding the journal and the workspace lock.  Whoever catches that
        # owner settles it; a dropped owner keeps its lock chain until some
        # later garbage collection.
        owner = caught.value.owner
        assert not owner.cleanup_complete
        assert _newly_held_by_the_journal(held_before) != nothing
        residue.remove(repo)
        caught.value.retry_cleanup()
        assert owner.cleanup_complete

    # Either way the slice is rolled back and the journal holds nothing new.
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 1\n"
    assert _uncommitted(repo) == []
    assert _newly_held_by_the_journal(held_before) == nothing

    # The recorded root, and nothing else, is what the journal objects to.
    assert (
        "changed guarded worktree directory topology or modes: "
        f"[{recorded!r}]"
    ) in refusal


@pytest.mark.parametrize(
    "directory",
    [_INHERITED_DIRECTORY, _INHERITED_EMPTY_DIRECTORY],
)
def test_slice_gate_charges_a_path_added_below_an_inherited_untracked_directory(
    tmp_path: Path,
    monkeypatch,
    directory: str,
):
    created = f"{directory}/gate-new.txt"

    def _gate(repo: Path) -> None:
        (repo / created).write_text("new\n", encoding="utf-8")

    # The preflight does not record this path (see the record test above),
    # so the verifier never removes it and the slice is still charged.
    assert _slice_classification(
        tmp_path,
        monkeypatch,
        _gate,
        inherit=_inherit_untracked_directories,
    ) == "hard_fail_scope_escape"
    assert _retained_scope_escapes(tmp_path) == (created,)


def test_slice_gate_accepts_every_kind_the_preflight_does_not_record(
    tmp_path: Path,
    monkeypatch,
):
    accepted = [
        residue for residue in _RESIDUE.values() if residue.recorded is None
    ]

    def _gate(repo: Path) -> None:
        for residue in accepted:
            residue.create(repo)

    assert len(accepted) == 5
    assert _slice_classification(tmp_path, monkeypatch, _gate) == "success"
    repo = tmp_path / "repo"
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 2\n"
    for residue in accepted:
        assert all((repo / relative).is_file() for relative, _ in residue.files)


def test_slice_gate_accepts_recorded_kinds_removed_within_the_gate_run(
    tmp_path: Path,
    monkeypatch,
):
    recorded = [
        residue for residue in _RESIDUE.values() if residue.recorded is not None
    ]

    def _gate(repo: Path) -> None:
        for residue in recorded:
            residue.create(repo)
        for residue in recorded:
            residue.remove(repo)

    # Created and removed inside the gate window, the same paths are
    # invisible to both checks: this is what the verifier's removal relies on.
    assert _slice_classification(tmp_path, monkeypatch, _gate) == "success"
    repo = tmp_path / "repo"
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 2\n"


# ---------- the two generated scripts, run by bash on a real tree ----------


def _bash(command: str, *, cwd: Path | None = None) -> tuple[int, str, str]:
    result = subprocess.run(
        ["bash", "-c", command],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=cwd,
    )
    return result.returncode, result.stdout, result.stderr


def _tree(root: Path) -> dict[str, str]:
    """Every entry below ``root``: file bytes, link target or directory."""

    entries: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries[relative] = f"link:{os.readlink(path)}"
        elif path.is_dir():
            entries[relative] = "directory"
        else:
            entries[relative] = path.read_text(encoding="utf-8")
    return entries


_ODD_NAMES = (
    "-leading-dash",
    "glob[*]?.txt",
    "it's \"quoted\".txt",
    "pkg/$(touch injected)`touch injected`",
    "with space.txt",
)


def _workspace(tmp_path: Path) -> Path:
    root = (tmp_path / "app").resolve()
    root.mkdir()
    (root / "keep.txt").write_text("keep\n", encoding="utf-8")
    (root / "globbed.txt").write_text("not a recorded path\n", encoding="utf-8")
    (root / "pkg").mkdir()
    (root / "pkg" / "mod.py").write_text("value = 1\n", encoding="utf-8")
    return root


def test_generated_scripts_handle_every_kind_of_recorded_path(
    tmp_path: Path,
    monkeypatch,
):
    root = _workspace(tmp_path)
    bystanders = _tree(root)
    (root / "gate-created.lock").write_text("locked\n", encoding="utf-8")
    (root / "gate-empty").mkdir()
    (root / "gate-report" / "assets").mkdir(parents=True)
    (root / "gate-report" / "assets" / "app.js").write_text("js\n", encoding="utf-8")
    (root / "gate-report" / "index.html").write_text("report\n", encoding="utf-8")
    for name in _ODD_NAMES:
        (root / name).write_text("odd\n", encoding="utf-8")
    paths = tuple(
        sorted(
            (
                "gate-created.lock",
                "gate-empty",
                "gate-report",
                "never-created",
                "pkg/never-created",
                *_ODD_NAMES,
            )
        )
    )
    evidence = dv.gate_created_paths_evidence(paths)
    assert evidence is not None and tuple(evidence["paths"]) == paths
    expected = [
        "absent" if path.endswith("never-created") else "present"
        for path in paths
    ]
    before = _tree(root)
    # Neither script changes directory: a name the shell evaluated would
    # create ``injected`` in the directory bash was started in.
    shell_cwd = tmp_path / "shell-cwd"
    shell_cwd.mkdir()

    probe = _bash(
        dv._gate_created_probe_script(paths, workspace_root=str(root)),
        cwd=shell_cwd,
    )

    # The probe prints one line per path and changes nothing.
    assert probe == (0, "".join(f"{state}\n" for state in expected), "")
    assert _tree(root) == before

    removal = _bash(
        dv._gate_created_removal_script(paths, workspace_root=str(root)),
        cwd=shell_cwd,
    )

    assert removal == (
        0,
        "".join(
            "removed\n" if state == "present" else "absent\n"
            for state in expected
        ),
        "",
    )
    # Exactly the recorded paths are gone: no glob matched ``globbed.txt``
    # and no name was evaluated by the shell.
    assert _tree(root) == bystanders
    assert not list(shell_cwd.iterdir())
    assert not list(tmp_path.rglob("injected"))

    # The callers read the same protocol.
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda _container, command, **_kwargs: _bash(command),
    )
    assert dv._absent_gate_created_paths(
        "candidate",
        paths,
        workspace_root=str(root),
    ) == paths
    assert dv._remove_gate_created_paths(
        "candidate",
        paths,
        workspace_root=str(root),
    ) == 0


def test_removal_unlinks_a_recorded_symlink_and_keeps_its_target(
    tmp_path: Path,
):
    root = _workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside\n", encoding="utf-8")
    (root / "to-directory").symlink_to(root / "pkg")
    (root / "to-outside").symlink_to(outside)
    (root / "to-outside-file").symlink_to(outside / "secret.txt")
    (root / "dangling").symlink_to(root / "missing")
    paths = ("dangling", "to-directory", "to-outside", "to-outside-file")

    probe = _bash(dv._gate_created_probe_script(paths, workspace_root=str(root)))
    removal = _bash(
        dv._gate_created_removal_script(paths, workspace_root=str(root))
    )

    assert probe == (0, "present\n" * 4, "")
    assert removal == (0, "removed\n" * 4, "")
    assert _tree(root) == {
        "globbed.txt": "not a recorded path\n",
        "keep.txt": "keep\n",
        "pkg": "directory",
        "pkg/mod.py": "value = 1\n",
    }
    assert _tree(outside) == {"secret.txt": "outside\n"}


@pytest.mark.parametrize("target", ["outside", "inside"])
def test_removal_refuses_a_path_reached_through_a_symlinked_parent(
    tmp_path: Path,
    monkeypatch,
    target: str,
):
    root = _workspace(tmp_path)
    real = (tmp_path / "outside") if target == "outside" else (root / "real")
    real.mkdir()
    (real / "victim.txt").write_text("victim\n", encoding="utf-8")
    (real / "deep").mkdir()
    (real / "deep" / "victim.txt").write_text("victim\n", encoding="utf-8")
    (root / "linked").symlink_to(real)
    (root / "a-recorded-file").write_text("created\n", encoding="utf-8")
    # The first path alone would be removed; the second and third are
    # reached through the link, one directly and one a level further down.
    paths = ("a-recorded-file", "linked/deep/victim.txt", "linked/victim.txt")
    before = _tree(tmp_path)

    removal = _bash(
        dv._gate_created_removal_script(paths, workspace_root=str(root))
    )

    # Refused as a whole, before anything is removed.
    assert removal == (44, "", "")
    assert _tree(tmp_path) == before

    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda _container, command, **_kwargs: _bash(command),
    )
    with pytest.raises(ValueError, match=r"removal failed: rc=44, lines=0/3"):
        dv._remove_gate_created_paths(
            "candidate",
            paths,
            workspace_root=str(root),
        )
    assert _tree(tmp_path) == before
    # The probe only reads: it reports what the link shows.
    assert _bash(
        dv._gate_created_probe_script(paths, workspace_root=str(root))
    ) == (0, "present\n" * 3, "")


def test_removal_does_not_resolve_the_parent_of_an_absent_path(
    tmp_path: Path,
):
    root = _workspace(tmp_path)
    paths = ("gone/build", "pkg/build")

    removal = _bash(
        dv._gate_created_removal_script(paths, workspace_root=str(root))
    )

    # ``gone`` does not exist at all: nothing to remove is not a failure.
    assert removal == (0, "absent\nabsent\n", "")


def test_largest_bindable_record_fits_one_shell_argument():
    # 64 names of 255 single quotes: each byte needs the longest quoting.
    paths = tuple(
        sorted(f"{index:02d}" + "'" * 253 for index in range(64))
    )
    assert sum(len(path) for path in paths) <= dv.MAX_GATE_CREATED_PATH_BYTES
    assert dv.gate_created_paths_evidence(paths) is not None
    many = tuple(f"p{index:03d}" for index in range(dv.MAX_GATE_CREATED_PATHS))
    assert dv.gate_created_paths_evidence(many) is not None

    for record in (paths, many):
        for script in (
            dv._gate_created_probe_script(record),
            dv._gate_created_removal_script(record),
        ):
            # MAX_ARG_STRLEN: one argument of an exec is at most 128 KiB.
            assert len(script.encode("utf-8")) < 131_072


# ---------- a slice gate through the real verifier ----------


def _bash_on(repo: Path):
    """The exec seam of an authoring container whose ``/app`` is ``repo``."""

    def _exec(_container_id, command, *, timeout, cleanup_timeout):
        del timeout, cleanup_timeout
        return _bash(command.replace("/app", str(repo)))

    return _exec


@pytest.mark.parametrize("recorded", [True, False])
def test_slice_gate_through_the_verifier_charges_only_unrecorded_gate_paths(
    tmp_path: Path,
    monkeypatch,
    recorded: bool,
):
    from crucible.workflows import tier as tier_workflow

    created = _RESIDUE["file"].recorded
    monkeypatch.setattr(
        dv,
        "run_contained_docker_exec",
        _bash_on(tmp_path / "repo"),
    )
    metadata: dict[str, object] = {
        "container_id": "candidate-container",
        "language": "python",
        "dev_verify_command": (
            f"cd /app && printf 'locked\\n' > {created} "
            "&& printf '1 passed in 0.01s\\n'"
        ),
    }
    if recorded:
        metadata[dv.GATE_CREATED_PATHS_KEY] = dv.gate_created_paths_evidence(
            (created,)
        )
    gate_runs: list[tuple[int, dict]] = []

    def _gate(*_args, **_kwargs):
        stdout = io.StringIO()
        rc = dv.main(
            stdin=io.StringIO(
                json.dumps(
                    {
                        "parameters": {
                            "role": "dev_verify",
                            "deepswe_metadata": metadata,
                        },
                    }
                )
            ),
            stdout=stdout,
        )
        gate_runs.append((rc, json.loads(stdout.getvalue())))
        return _successful_gate_outcome()

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )

    rc, summary, repo = _run(
        tmp_path,
        monkeypatch,
        _WriteTargetBackend(),
        skip_build_verify=False,
    )

    # The verifier ran the gate command once and it passed.
    assert [gate_rc for gate_rc, _payload in gate_runs] == [0]
    values = gate_runs[0][1]["values"]
    assert values["tests_passed"] == 1.0
    phase = summary["phase_1_slices"][0]
    assert phase["build_verify"] == "success"
    if recorded:
        # The verifier removed the path its own command created ...
        assert values["dev_verify_gate_created_paths_removed"] == 1.0
        assert not repo.joinpath(created).exists()
        # ... and the slice keeps its accepted write.
        assert rc == 0
        assert phase["classification"] == "success"
        assert repo.joinpath("target.py").read_text(encoding="utf-8") == (
            "value = 2\n"
        )
        return
    # Without the record the same path is still charged to the slice.
    assert "dev_verify_gate_created_paths_removed" not in values
    assert rc == 1
    assert phase["classification"] == "hard_fail_scope_escape"
    assert _retained_scope_escapes(tmp_path) == (created,)
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 1\n"
    assert not repo.joinpath(created).exists()


@pytest.mark.parametrize(
    ("created", "recorded"),
    [
        # The directory the clean checkout's gate run created, recorded.
        (".cache", True),
        # The same directory without the record.
        (".cache", False),
        # A recorded checkout, and a directory its clean gate run did not
        # create.
        ("gate-out", True),
    ],
)
def test_slice_gate_through_the_verifier_below_a_guarded_ignored_root(
    tmp_path: Path,
    monkeypatch,
    created: str,
    recorded: bool,
):
    record = _BELOW_IGNORED_ROOTS["directory_below_a_guarded_ignored_root"]
    directory = f"{_GUARDED_IGNORED_ROOT}/{created}"
    repo = tmp_path / "repo"
    monkeypatch.setattr(dv, "run_contained_docker_exec", _bash_on(repo))
    metadata: dict[str, object] = {
        "container_id": "candidate-container",
        "language": "python",
        "dev_verify_command": (
            f"cd /app && mkdir -p {directory}/tool "
            f"&& printf '{{}}\\n' > {directory}/tool/k.json "
            "&& printf '1 passed in 0.01s\\n'"
        ),
    }
    if recorded:
        metadata[dv.GATE_CREATED_PATHS_KEY] = dv.gate_created_paths_evidence(
            (record.recorded,)
        )
    gate_runs: list[tuple[int, dict]] = []

    def _gate(_repo: Path) -> None:
        stdout = io.StringIO()
        rc = dv.main(
            stdin=io.StringIO(
                json.dumps(
                    {
                        "parameters": {
                            "role": "dev_verify",
                            "deepswe_metadata": metadata,
                        },
                    }
                )
            ),
            stdout=stdout,
        )
        gate_runs.append((rc, json.loads(stdout.getvalue())))

    if recorded and directory == record.recorded:
        # The verifier removes the recorded root after the gate run, so the
        # slice journal sees the topology it captured and the slice passes.
        assert _slice_classification(
            tmp_path,
            monkeypatch,
            _gate,
            inherit=_inherit_ignored_dependency_roots,
        ) == "success"
        assert [gate_rc for gate_rc, _payload in gate_runs] == [0]
        values = gate_runs[0][1]["values"]
        assert values["dev_verify_gate_created_paths_removed"] == 1.0
        assert not repo.joinpath(directory).exists()
        assert repo.joinpath(
            _GUARDED_IGNORED_ROOT, "store", "pkg-a", "index.js"
        ).is_file()
        assert repo.joinpath("target.py").read_text(encoding="utf-8") == (
            "value = 2\n"
        )
        return

    # Anything else the gate run adds there is charged as it is without a
    # record: the journal refuses the changed topology.
    held_before = _held_by_the_journal()
    with pytest.raises(
        (MutationJournalError, ProviderSettlementCleanupError)
    ) as caught:
        _slice_classification(
            tmp_path,
            monkeypatch,
            _gate,
            inherit=_inherit_ignored_dependency_roots,
        )
    refusal = _exception_chain(caught.value)
    assert [gate_rc for gate_rc, _payload in gate_runs] == [0]
    # The verifier removed nothing: the record names no such directory.
    assert gate_runs[0][1]["values"].get(
        "dev_verify_gate_created_paths_removed", 0.0
    ) == 0.0
    if isinstance(caught.value, ProviderSettlementCleanupError):
        owner = caught.value.owner
        assert not owner.cleanup_complete
        shutil.rmtree(repo / directory)
        caught.value.retry_cleanup()
        assert owner.cleanup_complete
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 1\n"
    assert _newly_held_by_the_journal(held_before) == (
        frozenset(),
        frozenset(),
        frozenset(),
    )
    assert (
        "changed guarded worktree directory topology or modes: "
        f"[{directory!r}, {directory + '/tool'!r}]"
    ) in refusal


# ---------- the record reaches the task summary and the cascade gate ----------


def _receipt(
    tmp_path: Path,
    candidate_paths: tuple[str, ...],
    *,
    candidate_rewritten: tuple[str, ...] = (),
    candidate_rewritten_bytes: int = 0,
) -> baseline_preflight.DevelopmentPreflightRestorationReceipt:
    def _restoration(
        label: str,
        transaction: str,
        paths: tuple[str, ...],
        rewritten: tuple[str, ...] = (),
        rewritten_bytes: int = 0,
    ):
        root = tmp_path / "receipt" / label
        root.mkdir(parents=True)
        metadata = root.stat()
        return baseline_preflight.DevelopmentPreflightWorkspaceRestoration(
            label=label,
            workspace=str(root.resolve()),
            workspace_device=metadata.st_dev,
            workspace_inode=metadata.st_ino,
            namespace=(),
            split_namespaces=(),
            initialized_gitlinks=(),
            journal_transaction_id=transaction,
            journal_family=((transaction, None),),
            gate_created_paths=paths,
            gate_rewritten_paths=rewritten,
            gate_rewritten_file_bytes=rewritten_bytes,
        )

    return baseline_preflight.DevelopmentPreflightRestorationReceipt(
        workspaces=(
            _restoration(
                "candidate",
                "a" * 32,
                candidate_paths,
                candidate_rewritten,
                candidate_rewritten_bytes,
            ),
            _restoration("baseline", "b" * 32, ()),
        )
    )


def _run_cascade(tmp_path: Path, monkeypatch, receipt):
    """Run one task cascade whose preflight emits ``receipt`` (if any)."""

    summary, seen = _run_cascade_summary(tmp_path, monkeypatch, receipt)
    return summary["dev_verify_preflight"], seen


def _run_cascade_summary(tmp_path: Path, monkeypatch, receipt):
    """Run that cascade; return its whole task summary and what was called."""

    from crucible.common.cost import CostAccumulator

    manifest = _build_corpus(tmp_path)
    ns = wf._parse_args(
        [
            "--spec",
            str(tmp_path / "s"),
            "--dataset",
            str(manifest),
            "--implement", "--planner-count", "1",
        ]
    )
    inst = wf._load_and_filter(ns)[0]
    _patch_container_lifecycle(monkeypatch, tmp_path, {})
    seen: dict[str, dict] = {}

    def _preflight(**kwargs):
        seen["preflight"] = copy.deepcopy(kwargs["extra_parameters"])
        if receipt is not None:
            kwargs["restoration_callback"](receipt)
        return BuildVerifyOutcome(
            "success",
            build=None,
            verify=None,
            dev_verify=RunnerResult(
                role="dev_verify",
                runner="crucible.products.deepswe.runners.deepswe_dev_verify",
                returncode=0,
                values={"returncode": 0.0},
                raw_output=b"{}",
                stderr=b"",
                duration_s=0.0,
            ),
        )

    def _architect(**kwargs):
        seen["architect"] = copy.deepcopy(kwargs["extra_parameters"])
        return 0

    monkeypatch.setattr(wf, "_run_dev_verify_preflight", _preflight)
    monkeypatch.setattr("crucible.workflows.architect.run_architect", _architect)
    summary = wf._run_task_cascade(
        inst,
        args=ns,
        run_dir=_prepare_parent_run(tmp_path / "s" / "runs" / "gate-created"),
        cost=CostAccumulator(),
    )
    return summary, seen


def test_gate_created_paths_reach_the_task_summary_and_the_cascade_gate(
    tmp_path: Path,
    monkeypatch,
):
    paths = ("Cargo.lock", "coverage")

    preflight, seen = _run_cascade(
        tmp_path,
        monkeypatch,
        _receipt(tmp_path, paths),
    )

    # The preflight itself runs unbound; every later gate run is bound.
    assert dv.GATE_CREATED_PATHS_KEY not in seen["preflight"]["deepswe_metadata"]
    bound = seen["architect"]["deepswe_metadata"][dv.GATE_CREATED_PATHS_KEY]
    assert bound == {
        "schema_version": dv.GATE_CREATED_PATHS_SCHEMA,
        "paths": ["Cargo.lock", "coverage"],
    }
    assert dv._validated_gate_created_paths({dv.GATE_CREATED_PATHS_KEY: bound}) == (
        paths
    )
    assert preflight["gate_created_paths"] == ["Cargo.lock", "coverage"]
    assert preflight["gate_created_path_count"] == 2
    assert preflight["gate_created_paths_bound"] is True


@pytest.mark.parametrize("receipt_emitted", [True, False])
def test_no_gate_created_paths_leave_the_cascade_parameters_unchanged(
    tmp_path: Path,
    monkeypatch,
    receipt_emitted: bool,
):
    preflight, seen = _run_cascade(
        tmp_path,
        monkeypatch,
        _receipt(tmp_path, ()) if receipt_emitted else None,
    )

    assert seen["architect"] == seen["preflight"]
    assert preflight["gate_created_paths"] == []
    assert preflight["gate_created_path_count"] == 0
    assert preflight["gate_created_paths_bound"] is False


@pytest.mark.parametrize("case", ["not_utf8", "too_many"])
def test_unbindable_gate_created_paths_stop_the_task_at_the_preflight(
    tmp_path: Path,
    monkeypatch,
    case: str,
):
    if case == "not_utf8":
        paths: tuple[str, ...] = ("Cargo.lock", os.fsdecode(b"gate-\xff.lock"))
        listed = ["Cargo.lock", "gate-\\udcff.lock"]
    else:
        paths = tuple(
            f"p{index:03d}" for index in range(dv.MAX_GATE_CREATED_PATHS + 1)
        )
        listed = list(paths[: dv.MAX_GATE_CREATED_PATHS])

    summary, seen = _run_cascade_summary(
        tmp_path,
        monkeypatch,
        _receipt(tmp_path, paths),
    )

    # The task stops as a preflight failure: Architect is never called and
    # no Architect operation id is recorded.
    assert "architect" not in seen
    assert "architect_operation_id" not in summary
    assert summary["status"] == "setup_failed"
    assert summary["failure_phase"] == "dev_verify_preflight"
    assert summary["failure_kind"] == "gate_created_paths_unbindable"
    assert summary["rc"] == 2
    assert summary["cascade_status"] == "failed"
    assert summary["authoring_status"] == "failed"
    assert summary["cost_usd"] == 0.0
    # The error names the limits of a record, never a recorded name.
    assert f"{len(paths)} gate-created path(s)" in summary["error"]
    assert f"{dv.MAX_GATE_CREATED_PATHS} paths" in summary["error"]
    assert f"{dv.MAX_GATE_CREATED_PATH_BYTES} bytes" in summary["error"]
    # What a later run may do with this stop, and how a run of such stops
    # is filed.
    assert wf._task_status_policy(summary) == "retryable"
    assert wf._all_task_failures_are_unjudged([summary]) is True
    # The summary still lists the record, unbound, with names that every
    # JSON writer can encode.
    preflight = summary["dev_verify_preflight"]
    assert preflight["classification"] == "success"
    assert preflight["gate_created_paths"] == listed
    assert preflight["gate_created_path_count"] == len(paths)
    assert preflight["gate_created_paths_bound"] is False
    json.dumps(summary, ensure_ascii=False).encode("utf-8")


# ---------- tracked paths a gate run rewrites with identical content ----------


_REWRITE_FILES = (
    "data/a.txt",
    "data/b.txt",
    "data/c.txt",
    "data/d.txt",
    "data/e.txt",
)
_REWRITE_LINKS = ("data/link-a", "data/link-b")


def _commit_rewrite_fixtures(checkout: Path) -> None:
    """Commit tracked files and symlinks a gate run may rewrite."""

    data = checkout / "data"
    data.mkdir()
    for relative in _REWRITE_FILES:
        (checkout / relative).write_bytes(
            f"fixture {relative}\n".encode("utf-8")
        )
    os.symlink("a.txt", data / "link-a")
    os.symlink("b.txt", data / "link-b")
    subprocess.run(["git", "add", "data"], cwd=checkout, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Crucible Test",
            "-c",
            "user.email=t",
            "commit",
            "-qm",
            "fixtures",
        ],
        cwd=checkout,
        check=True,
    )


def _commit_text_auto_fixtures(checkout: Path) -> None:
    (checkout / ".gitattributes").write_text("* text=auto\n", encoding="utf-8")
    _commit_rewrite_fixtures(checkout)


def test_preflight_records_tracked_files_and_symlinks_rewritten_with_identical_content(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_commit_rewrite_fixtures,
    )

    def _gate(workspace: Path) -> None:
        for relative, how in (
            ("data/a.txt", "in_place"),
            ("data/b.txt", "recreate"),
            ("data/c.txt", "rename_over"),
            ("data/d.txt", "touch"),
            ("data/link-a", "recreate"),
            ("data/link-b", "rename_over"),
        ):
            _rewrite(workspace / relative, how)

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    receipt = preflight.receipts[0]
    recorded = (
        "data/a.txt",
        "data/b.txt",
        "data/c.txt",
        "data/d.txt",
        "data/link-a",
        "data/link-b",
    )
    file_bytes = sum(
        len(f"fixture {relative}\n".encode("utf-8"))
        for relative in recorded
        if relative.endswith(".txt")
    )
    # Both checkouts, every way of rewriting; the untouched file is not
    # listed, and nothing was created.
    assert [item.gate_rewritten_paths for item in receipt.workspaces] == [
        recorded,
        recorded,
    ]
    assert [item.gate_rewritten_file_bytes for item in receipt.workspaces] == [
        file_bytes,
        file_bytes,
    ]
    assert [item.gate_created_paths for item in receipt.workspaces] == [(), ()]
    payload = receipt.to_payload()
    assert payload["workspaces"][0]["gate_rewritten_paths"] == list(recorded)
    assert payload["workspaces"][0]["gate_rewritten_file_bytes"] == file_bytes
    restored = baseline_preflight.DevelopmentPreflightRestorationReceipt
    assert restored.from_payload(json.loads(json.dumps(payload))) == receipt
    preflight.assert_restored()


def test_preflight_does_not_record_content_mode_xattr_link_or_kind_changes(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_commit_rewrite_fixtures,
    )
    xattrs = _xattrs_supported(tmp_path)

    def _gate(workspace: Path) -> None:
        data = workspace / "data"
        # Other bytes of the same size.
        (data / "a.txt").write_bytes(
            b"X" * len("fixture data/a.txt\n".encode("utf-8"))
        )
        # The same bytes with another mode.
        (data / "b.txt").chmod(0o755)
        # The same bytes behind a second link.
        os.link(data / "c.txt", data / "c-alias.txt")
        # Another kind under the same name.
        (data / "d.txt").unlink()
        os.symlink("a.txt", data / "d.txt")
        if xattrs:
            os.setxattr(data / "e.txt", "user.crucible_gate", b"1")
        # Another symlink target of the same length.
        (data / "link-a").unlink()
        os.symlink("b.txt", data / "link-a")
        # The one same-content rewrite in this run.
        _rewrite(data / "link-b", "rename_over")

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    receipt = preflight.receipts[0]
    assert [item.gate_rewritten_paths for item in receipt.workspaces] == [
        ("data/link-b",),
        ("data/link-b",),
    ]
    assert [item.gate_rewritten_file_bytes for item in receipt.workspaces] == [
        0,
        0,
    ]
    preflight.assert_restored()


def test_preflight_rewrite_listing_failure_is_its_own_error_after_the_restore(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_commit_rewrite_fixtures,
    )

    def _unavailable(_journal):
        raise MutationJournalError("rewrite listing is unavailable")

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "same_content_tracked_rewrites",
        _unavailable,
    )

    def _gate(workspace: Path) -> None:
        _rewrite(workspace / "data/a.txt", "rename_over")

    with pytest.raises(MutationJournalError) as caught:
        preflight.run(_gate)

    message = str(caught.value)
    assert preflight.gate_ran
    assert message.endswith("could not list the paths its gate run rewrote")
    assert "did not exactly restore" not in message
    assert "rewrite listing is unavailable" in str(caught.value.__cause__)
    assert preflight.receipts == []
    preflight.assert_restored()


def test_preflight_listing_failure_of_both_records_names_both(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_commit_rewrite_fixtures,
    )
    preflight.fail_listing_after(
        2,
        MutationJournalError("git ls-files is unavailable"),
    )

    def _unavailable(_journal):
        raise MutationJournalError("rewrite listing is unavailable")

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "same_content_tracked_rewrites",
        _unavailable,
    )

    with pytest.raises(MutationJournalError) as caught:
        preflight.run(_RESIDUE["file"].create)

    message = str(caught.value)
    assert message.endswith(
        "could not list the paths its gate run created or rewrote"
    )
    # The earlier wording is still a part of it.
    assert "could not list the paths its gate run created" in message
    assert preflight.receipts == []
    preflight.assert_restored()


def test_preflight_records_a_same_bytes_rewrite_under_text_auto(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(
        tmp_path,
        monkeypatch,
        inherit=_commit_text_auto_fixtures,
    )

    def _gate(workspace: Path) -> None:
        _rewrite(workspace / "data/a.txt", "rename_over")
        # The attribute file itself is never recorded.
        _rewrite(workspace / ".gitattributes", "rename_over")

    outcome = preflight.run(_gate)

    assert outcome.classification == "success"
    assert [
        item.gate_rewritten_paths for item in preflight.receipts[0].workspaces
    ] == [("data/a.txt",), ("data/a.txt",)]
    preflight.assert_restored()


def test_gate_rewritten_paths_reach_the_task_summary_and_the_cascade_gate(
    tmp_path: Path,
    monkeypatch,
):
    rewritten = ("data/a.txt", "data/link-a")

    preflight, seen = _run_cascade(
        tmp_path,
        monkeypatch,
        _receipt(
            tmp_path,
            (),
            candidate_rewritten=rewritten,
            candidate_rewritten_bytes=19,
        ),
    )

    # The preflight runs unbound; every later journal is handed the record.
    assert journals.GATE_REWRITTEN_PATHS_KEY not in (
        seen["preflight"]["deepswe_metadata"]
    )
    metadata = seen["architect"]["deepswe_metadata"]
    assert metadata[journals.GATE_REWRITTEN_PATHS_KEY] == {
        "schema_version": journals.GATE_REWRITTEN_PATHS_SCHEMA,
        "paths": list(rewritten),
    }
    assert journals.recorded_tracked_rewrites_from_metadata(metadata) == (
        rewritten
    )
    assert preflight["gate_rewritten_paths"] == list(rewritten)
    assert preflight["gate_rewritten_path_count"] == 2
    assert preflight["gate_rewritten_paths_bound"] is True
    # The created-path record is independent of it.
    assert preflight["gate_created_paths_bound"] is False


@pytest.mark.parametrize("receipt_emitted", [True, False])
def test_no_gate_rewritten_paths_leave_parameters_and_summary_unchanged(
    tmp_path: Path,
    monkeypatch,
    receipt_emitted: bool,
):
    preflight, seen = _run_cascade(
        tmp_path,
        monkeypatch,
        _receipt(tmp_path, ()) if receipt_emitted else None,
    )

    assert seen["architect"] == seen["preflight"]
    assert journals.GATE_REWRITTEN_PATHS_KEY not in (
        seen["architect"]["deepswe_metadata"]
    )
    assert not {
        "gate_rewritten_paths",
        "gate_rewritten_path_count",
        "gate_rewritten_paths_bound",
    } & set(preflight)


@pytest.mark.parametrize(
    "case",
    ["too_many", "too_many_name_bytes", "too_many_file_bytes", "not_utf8"],
)
def test_unbindable_gate_rewritten_paths_stop_the_task_at_the_preflight(
    tmp_path: Path,
    monkeypatch,
    case: str,
):
    file_bytes = 10
    if case == "too_many":
        paths: tuple[str, ...] = tuple(
            f"r{index:03d}"
            for index in range(journals.MAX_RECORDED_TRACKED_REWRITES + 1)
        )
    elif case == "too_many_name_bytes":
        paths = tuple(
            sorted(f"{index:02d}" + "n" * 248 for index in range(70))
        )
        assert sum(len(path) for path in paths) > (
            journals.MAX_RECORDED_TRACKED_REWRITE_NAME_BYTES
        )
    elif case == "too_many_file_bytes":
        paths = ("data/a.txt",)
        file_bytes = journals.MAX_RECORDED_TRACKED_REWRITE_BYTES + 1
    else:
        paths = ("data/a.txt", os.fsdecode(b"data/\xff.txt"))

    summary, seen = _run_cascade_summary(
        tmp_path,
        monkeypatch,
        _receipt(
            tmp_path,
            (),
            candidate_rewritten=tuple(sorted(paths)),
            candidate_rewritten_bytes=file_bytes,
        ),
    )

    assert "architect" not in seen
    assert "architect_operation_id" not in summary
    assert summary["status"] == "setup_failed"
    assert summary["failure_phase"] == "dev_verify_preflight"
    assert summary["failure_kind"] == "gate_rewritten_paths_unbindable"
    assert summary["rc"] == 2
    assert summary["cascade_status"] == "failed"
    assert summary["authoring_status"] == "failed"
    assert summary["cost_usd"] == 0.0
    # The error names the limits, never a recorded name.
    assert f"{len(paths)} tracked path(s)" in summary["error"]
    assert f"{journals.MAX_RECORDED_TRACKED_REWRITES} paths" in summary["error"]
    assert "data/" not in summary["error"]
    # A typed refusal, out of the headline denominator.
    assert wf._is_typed_setup_refusal(summary) is True
    preflight = summary["dev_verify_preflight"]
    assert preflight["gate_rewritten_path_count"] == len(paths)
    assert preflight["gate_rewritten_paths_bound"] is False
    assert len(preflight["gate_rewritten_paths"]) == min(
        len(paths),
        journals.MAX_RECORDED_TRACKED_REWRITES,
    )
    json.dumps(summary, ensure_ascii=False).encode("utf-8")


# ---------- the record through a tier's journals ----------


_TIER_FIXTURE = "data/fixture.txt"
_TIER_LINK = "data/link"
_TIER_RECORD = (_TIER_FIXTURE, _TIER_LINK)


def _with_tier_fixtures(monkeypatch, *, sibling: bool = False) -> None:
    """Commit a tracked fixture file and symlink outside every slice scope."""

    init_repo = tier_harness._init_repo

    def _init_repo(repo: Path) -> str:
        init_repo(repo)
        data = repo / "data"
        data.mkdir()
        (data / "fixture.txt").write_bytes(b"fixture baseline\n")
        os.symlink("fixture.txt", data / "link")
        if sibling:
            (repo / "sibling.py").write_text("sibling = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "fixtures"], cwd=repo, check=True)
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    monkeypatch.setattr(tier_harness, "_init_repo", _init_repo)


def _record_parameters(record: tuple[str, ...] | None) -> dict[str, object]:
    metadata: dict[str, object] = {}
    if record:
        metadata[journals.GATE_REWRITTEN_PATHS_KEY] = (
            journals.gate_rewritten_paths_evidence(record, file_bytes=17)
        )
    return {"deepswe_metadata": metadata}


def _rewrite_tier_fixtures(repo: Path) -> None:
    _rewrite(repo / _TIER_FIXTURE, "rename_over")
    _rewrite(repo / _TIER_LINK, "recreate")


def _spy_journal_records(monkeypatch) -> list[tuple[str, frozenset[str]]]:
    """Record each begun journal's slice id and the record it holds."""

    begin = journals.WorkspaceMutationJournal.begin
    begun: list[tuple[str, frozenset[str]]] = []

    def _begin(*args, **kwargs):
        journal = begin(*args, **kwargs)
        begun.append((journal.slice_id, journal._recorded_tracked_rewrite_set()))
        return journal

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "begin",
        staticmethod(_begin),
    )
    return begun


def _recorded_slice(
    tmp_path: Path,
    monkeypatch,
    gate,
    *,
    record: tuple[str, ...] | None = _TIER_RECORD,
    backend=None,
    **kwargs,
):
    """Run one slice over the committed fixtures with ``gate(repo)``."""

    from crucible.workflows import tier as tier_workflow

    gate_slices: list[str] = []

    def _gate(*_args, **gate_kwargs):
        gate_slices.append(gate_kwargs.get("slice_id"))
        outcome = gate(tmp_path / "repo")
        return outcome if outcome is not None else _successful_gate_outcome()

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )
    _with_tier_fixtures(monkeypatch)
    rc, summary, repo = _run(
        tmp_path,
        monkeypatch,
        backend if backend is not None else _WriteTargetBackend(),
        skip_build_verify=False,
        extra_parameters=_record_parameters(record),
        **kwargs,
    )
    return rc, summary, repo, gate_slices


def test_slice_gate_accepts_recorded_tracked_rewrites(
    tmp_path: Path,
    monkeypatch,
):
    begun = _spy_journal_records(monkeypatch)

    rc, summary, repo, gate_slices = _recorded_slice(
        tmp_path,
        monkeypatch,
        _rewrite_tier_fixtures,
    )

    assert gate_slices == ["s0"]
    assert rc == 0
    assert summary["phase_1_slices"][0]["classification"] == "success"
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 2\n"
    assert repo.joinpath(_TIER_FIXTURE).read_bytes() == b"fixture baseline\n"
    assert os.readlink(repo / _TIER_LINK) == "fixture.txt"
    # Every journal this tier began holds exactly the record.
    assert begun
    assert {record for _slice_id, record in begun} == {frozenset(_TIER_RECORD)}


@pytest.mark.parametrize("case", ["unrecorded", "other_bytes", "mode"])
def test_slice_gate_still_charges_unrecorded_or_changed_tracked_rewrites(
    tmp_path: Path,
    monkeypatch,
    case: str,
):
    def _gate(repo: Path) -> None:
        fixture = repo / _TIER_FIXTURE
        if case == "unrecorded":
            _rewrite(fixture, "rename_over")
        elif case == "other_bytes":
            _rewrite(fixture, "rename_over", b"fixture changed!\n")
        else:
            # The same bytes with a permission change Git cannot see: only
            # the journal's mode check can refuse it.
            mode = stat.S_IMODE(fixture.stat().st_mode)
            _rewrite(fixture, "rename_over")
            fixture.chmod(mode ^ 0o004)

    record = None if case == "unrecorded" else _TIER_RECORD
    if case == "other_bytes":
        # Git sees other bytes, so they are a scope escape.  A benchmark tier
        # defers the halt to its adversarial phase, which is off here; the
        # slice is charged and rolled back all the same.
        _rc, summary, repo, _gates = _recorded_slice(
            tmp_path,
            monkeypatch,
            _gate,
            record=record,
        )
        assert summary["phase_1_slices"][0]["classification"] == (
            "hard_fail_scope_escape"
        )
        assert _retained_scope_escapes(tmp_path) == (_TIER_FIXTURE,)
    else:
        with pytest.raises(MutationJournalError) as caught:
            _recorded_slice(tmp_path, monkeypatch, _gate, record=record)
        chain = _exception_chain(caught.value)
        prefix = (
            "changed tracked path type, link count, or Git-invisible mode: "
            f"[{_TIER_FIXTURE!r}]; changed fields: {_TIER_FIXTURE!r}: "
        )
        assert prefix in chain
        fields = chain.split(prefix, 1)[1].split(";", 1)[0].split()[0]
        assert ("mode" in fields.split(",")) is (case == "mode")
        repo = tmp_path / "repo"
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 1\n"
    assert repo.joinpath(_TIER_FIXTURE).read_bytes() == b"fixture baseline\n"


def test_build_feedback_retry_accepts_recorded_tracked_rewrites(
    tmp_path: Path,
    monkeypatch,
):
    from tests.test_workflows_tier_empty_diff_retry import _failed_gate_outcome

    runs: list[int] = []
    begun = _spy_journal_records(monkeypatch)

    def _gate(repo: Path):
        _rewrite_tier_fixtures(repo)
        runs.append(1)
        if len(runs) == 1:
            return _failed_gate_outcome("verify_failed")
        return None

    rc, summary, repo, gate_slices = _recorded_slice(
        tmp_path,
        monkeypatch,
        _gate,
        backend=_CountingWriteBackend(),
        build_retries=1,
    )

    # The first gate run failed and fed a retry; both rewrote the fixtures.
    assert len(gate_slices) == 2
    assert rc == 0
    assert summary["phase_1_slices"][0]["classification"] == "success"
    assert repo.joinpath(_TIER_FIXTURE).read_bytes() == b"fixture baseline\n"
    assert len(begun) > 2
    assert {record for _slice_id, record in begun} == {frozenset(_TIER_RECORD)}


class _CountingWriteBackend(_WriteTargetBackend):
    """Write a new target value on every call, so each retry has a diff."""

    def invoke(self, invocation):
        self.invocations.append(invocation)
        self.repo.joinpath("target.py").write_text(
            f"value = {len(self.invocations) + 1}\n",
            encoding="utf-8",
        )
        return tier_harness.InvocationResult(
            final_message="DONE",
            transcript=(),
            usage=tier_harness.Usage(
                input_tokens=5,
                output_tokens=1,
                cost_usd=0.0,
            ),
            stop_reason="end_turn",
            completeness=tier_harness._COMPLETE_EXECUTION,
            execution_trace=tier_harness._COMPLETE_TRACE,
        )


class _EscapeThenWriteBackend(_CountingWriteBackend):
    """Write the target and change a fixture first, then only the target."""

    def invoke(self, invocation):
        if not self.invocations:
            self.repo.joinpath(_TIER_FIXTURE).write_bytes(b"escaped bytes\n")
        return super().invoke(invocation)


def test_scope_escape_recovery_then_recorded_rewrite_passes_the_slice_gate(
    tmp_path: Path,
    monkeypatch,
):
    backend = _EscapeThenWriteBackend()

    rc, summary, repo, gate_slices = _recorded_slice(
        tmp_path,
        monkeypatch,
        _rewrite_tier_fixtures,
        backend=backend,
        build_retries=1,
    )

    # The escape was restored from the slice's snapshot, the implementer
    # ran again, and the gate's same-content rewrite then passed.
    assert len(backend.invocations) == 2
    assert gate_slices == ["s0"]
    assert rc == 0
    assert summary["phase_1_slices"][0]["classification"] == "success"
    assert repo.joinpath(_TIER_FIXTURE).read_bytes() == b"fixture baseline\n"


class _TwoSliceWriteBackend(_WriteTargetBackend):
    """Write the target for the first slice and the sibling for the second."""

    def invoke(self, invocation):
        if not self.invocations:
            return super().invoke(invocation)
        self.invocations.append(invocation)
        self.repo.joinpath("sibling.py").write_text(
            "sibling = 2\n",
            encoding="utf-8",
        )
        return tier_harness.InvocationResult(
            final_message="DONE",
            transcript=(),
            usage=tier_harness.Usage(
                input_tokens=5,
                output_tokens=1,
                cost_usd=0.0,
            ),
            stop_reason="end_turn",
            completeness=tier_harness._COMPLETE_EXECUTION,
            execution_trace=tier_harness._COMPLETE_TRACE,
        )


def test_multi_slice_tier_accepts_recorded_rewrites_at_every_gate(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows.tier import run_tier

    begun = _spy_journal_records(monkeypatch)
    gate_slices: list[str] = []

    def _gate(*_args, **kwargs):
        gate_slices.append(kwargs.get("slice_id"))
        _rewrite_tier_fixtures(tmp_path / "repo")
        return _successful_gate_outcome()

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )
    _with_tier_fixtures(monkeypatch, sibling=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    base = tier_harness._init_repo(repo)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    Corpus(corpus_dir).put_spec(tier_harness._two_slice_spec(base))
    backend = _TwoSliceWriteBackend()
    backend.repo = repo
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )

    rc = run_tier(
        spec=corpus_dir,
        tier_id="t0",
        cwd=str(repo),
        max_turns=24,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        extra_parameters=_record_parameters(_TIER_RECORD),
    )

    run_dir = next(
        path for path in (corpus_dir / "runs").iterdir() if "tier" in path.name
    )
    summary = json.loads(run_dir.joinpath("summary.json").read_text())
    assert rc == 0, summary
    assert [row["classification"] for row in summary["phase_1_slices"]] == [
        "success",
        "success",
    ]
    # Each slice gate rewrote the fixtures; the second slice's journals
    # began after the first rewrite and accept the next one the same way.
    assert gate_slices == ["s0", "s1"]
    assert {record for _slice_id, record in begun} == {frozenset(_TIER_RECORD)}
    assert repo.joinpath("sibling.py").read_text(encoding="utf-8") == (
        "sibling = 2\n"
    )
    assert repo.joinpath(_TIER_FIXTURE).read_bytes() == b"fixture baseline\n"


def _bind_record_into_every_tier_run(monkeypatch) -> None:
    """Hand the record to each tier run an existing scenario starts."""

    from crucible.workflows import tier as tier_workflow

    run_tier = tier_workflow.run_tier

    def _run_tier(*args, **kwargs):
        parameters = dict(kwargs.get("extra_parameters") or {})
        metadata = dict(parameters.get("deepswe_metadata") or {})
        metadata.update(_record_parameters(_TIER_RECORD)["deepswe_metadata"])
        parameters["deepswe_metadata"] = metadata
        kwargs["extra_parameters"] = parameters
        return run_tier(*args, **kwargs)

    monkeypatch.setattr(tier_workflow, "run_tier", _run_tier)


def _review_retry_without_breach(tmp_path: Path, monkeypatch) -> None:
    from tests.test_workflows_tier_review_retry import (
        test_review_retry_recovers_to_rc0,
    )

    test_review_retry_recovers_to_rc0(tmp_path, monkeypatch)


def _review_conflict_reconciliation(tmp_path: Path, monkeypatch) -> None:
    from tests.test_workflows_tier_review_retry import (
        test_public_export_conflict_reconciles_and_lands_with_verdict_provenance,
    )

    test_public_export_conflict_reconciles_and_lands_with_verdict_provenance(
        tmp_path,
        monkeypatch,
    )


def _pre_breach_fallback(tmp_path: Path, monkeypatch) -> None:
    from tests.test_workflows_tier_final_binding import (
        test_rejected_post_breach_retry_can_land_exact_reviewed_preimage,
    )

    test_rejected_post_breach_retry_can_land_exact_reviewed_preimage(
        tmp_path,
        monkeypatch,
    )


def _authoring_finalization(tmp_path: Path, monkeypatch) -> None:
    from tests.test_workflows_tier_mutation_transaction import (
        test_authoring_finalizer_runs_after_durable_result_checkpoint,
    )

    test_authoring_finalizer_runs_after_durable_result_checkpoint(
        tmp_path,
        monkeypatch,
    )


def _generated_tests_over_several_packages(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # The nested journal for the generated attack files no plan slice owns
    # is begun over several paths here, one per touched package.
    from tests.test_workflows_tier_rust_packages import (
        test_deepswe_multi_package_tier_reaches_the_breach_phase_and_cleans_up,
    )

    test_deepswe_multi_package_tier_reaches_the_breach_phase_and_cleans_up(
        tmp_path,
        monkeypatch,
        ("alpha", "beta"),
    )


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        (
            _review_retry_without_breach,
            ("t0__post_review", "__review_retry_1"),
        ),
        (
            _review_conflict_reconciliation,
            ("t0__post_review", "__review_conflict_reconciliation"),
        ),
        (
            _pre_breach_fallback,
            ("t0__post_breach", "t0__pre_breach_fallback"),
        ),
        (_authoring_finalization, ("__authoring_finalization_",)),
        (
            _generated_tests_over_several_packages,
            ("__post_breach", "__breach_test"),
        ),
    ],
    ids=[
        "review_retry",
        "reconciliation",
        "pre_breach_fallback",
        "authoring_finalization",
        "generated_tests_over_several_packages",
    ],
)
def test_every_tier_journal_holds_the_record(
    tmp_path: Path,
    monkeypatch,
    scenario,
    expected: tuple[str, ...],
):
    """Each begin site reached by an existing tier scenario holds the record.

    The scenario runs unchanged, with its own assertions, while the record is
    bound into its tier parameters.
    """

    begun = _spy_journal_records(monkeypatch)
    _bind_record_into_every_tier_run(monkeypatch)

    scenario(tmp_path, monkeypatch)

    slice_ids = [slice_id for slice_id, _record in begun]
    for fragment in expected:
        assert any(fragment in slice_id for slice_id in slice_ids), slice_ids
    assert {record for _slice_id, record in begun} == {frozenset(_TIER_RECORD)}


@pytest.mark.parametrize("recorded", [True, False])
def test_slice_gate_through_the_verifier_accepts_recorded_tracked_rewrites(
    tmp_path: Path,
    monkeypatch,
    recorded: bool,
):
    repo = tmp_path / "repo"
    monkeypatch.setattr(dv, "run_contained_docker_exec", _bash_on(repo))
    metadata = {
        "container_id": "candidate-container",
        "language": "python",
        "dev_verify_command": (
            f"cd /app && cp {_TIER_FIXTURE} {_TIER_FIXTURE}.tmp "
            f"&& mv {_TIER_FIXTURE}.tmp {_TIER_FIXTURE} "
            "&& printf '1 passed in 0.01s\\n'"
        ),
    }
    gate_runs: list[int] = []

    def _gate(_repo: Path) -> None:
        stdout = io.StringIO()
        gate_runs.append(
            dv.main(
                stdin=io.StringIO(
                    json.dumps(
                        {
                            "parameters": {
                                "role": "dev_verify",
                                "deepswe_metadata": metadata,
                            },
                        }
                    )
                ),
                stdout=stdout,
            )
        )

    if recorded:
        rc, summary, repo, _gates = _recorded_slice(
            tmp_path,
            monkeypatch,
            _gate,
            record=(_TIER_FIXTURE,),
        )
        assert gate_runs == [0]
        assert rc == 0
        assert summary["phase_1_slices"][0]["classification"] == "success"
        assert repo.joinpath("target.py").read_text(encoding="utf-8") == (
            "value = 2\n"
        )
        return
    with pytest.raises(MutationJournalError) as caught:
        _recorded_slice(tmp_path, monkeypatch, _gate, record=None)
    assert gate_runs == [0]
    assert (
        "changed tracked path type, link count, or Git-invisible mode: "
        f"[{_TIER_FIXTURE!r}]"
    ) in _exception_chain(caught.value)
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 1\n"


@pytest.mark.parametrize(
    "evidence",
    [
        {"schema_version": "another.v1", "paths": [_TIER_FIXTURE]},
        {"schema_version": journals.GATE_REWRITTEN_PATHS_SCHEMA, "paths": []},
        {
            "schema_version": journals.GATE_REWRITTEN_PATHS_SCHEMA,
            "paths": ["data/../escape.txt"],
        },
        ["not", "an", "object"],
    ],
)
def test_malformed_record_stops_the_tier_before_any_journal(
    tmp_path: Path,
    monkeypatch,
    evidence: object,
):
    begun = _spy_journal_records(monkeypatch)
    _with_tier_fixtures(monkeypatch)
    backend = _WriteTargetBackend()

    rc, summary, repo = _run(
        tmp_path,
        monkeypatch,
        backend,
        skip_build_verify=False,
        extra_parameters={
            "deepswe_metadata": {journals.GATE_REWRITTEN_PATHS_KEY: evidence},
        },
    )

    assert rc == 2
    assert summary["status"] == "setup_error"
    assert summary["setup_stage"] == "gate_rewrite_record"
    assert begun == []
    assert backend.invocations == []
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = 1\n"


@pytest.mark.parametrize("recorded", [True, False])
def test_runner_never_sees_the_rewrite_record(
    tmp_path: Path,
    monkeypatch,
    recorded: bool,
):
    import dataclasses

    from crucible.workflows import _build_verify

    base = tier_harness._spec("0" * 40)
    spec = dataclasses.replace(
        base,
        project_context=dataclasses.replace(
            base.project_context,
            runners={"dev_verify": "crucible.products.deepswe.runners.deepswe_dev_verify"},
        ),
    )
    payloads: list[dict] = []

    def _capture(role, runner, payload, **_kwargs):
        payloads.append(copy.deepcopy(payload))
        return RunnerResult(
            role=role,
            runner=runner,
            returncode=0,
            values={},
            raw_output=b"{}",
            stderr=b"",
            duration_s=0.0,
        )

    monkeypatch.setattr(_build_verify, "_run_runner", _capture)
    metadata: dict[str, object] = {
        "container_id": "candidate-container",
        "language": "python",
    }
    if recorded:
        metadata[journals.GATE_REWRITTEN_PATHS_KEY] = (
            journals.gate_rewritten_paths_evidence(_TIER_RECORD, file_bytes=17)
        )
    extra_parameters = {"deepswe_metadata": metadata}
    before = copy.deepcopy(extra_parameters)

    _build_verify.dev_verify(
        spec,
        slice_id="s0",
        cwd=str(tmp_path),
        extra_parameters=extra_parameters,
    )

    assert len(payloads) == 1
    seen = payloads[0]["parameters"]["deepswe_metadata"]
    # The runner receives every other key and never the record; the
    # caller's own parameters are not changed.
    assert seen == {
        "container_id": "candidate-container",
        "language": "python",
    }
    assert extra_parameters == before


# ---------- a caller that writes into the candidate before the gate run ----------


_PLACEHOLDERS = ("pkg/new_test.py", "tests/unit/new_test.py")


def _run_preflight_with(
    preflight: _Preflight,
    gate: Callable[[Path], None],
    monkeypatch,
    **keywords,
) -> tuple[BuildVerifyOutcome, dict[str, object], list[str]]:
    """Run the real preflight with ``keywords``; record the gate's arguments."""

    from crucible.workflows import _build_verify

    seen: dict[str, object] = {}
    journal_ids: list[str] = []
    begin = journals.WorkspaceMutationJournal.begin

    def _begin(*args, **kwargs):
        journal_ids.append(kwargs["slice_id"])
        return begin(*args, **kwargs)

    def _gate(*_args, **kwargs):
        seen.update(kwargs)
        seen["placeholders_seen"] = {
            workspace.name: tuple(
                relative
                for relative in _PLACEHOLDERS
                if (workspace / relative).exists()
            )
            for workspace in preflight.workspaces
        }
        for workspace in preflight.workspaces:
            gate(workspace)
        return BuildVerifyOutcome(
            "success",
            build=None,
            verify=None,
            dev_verify=None,
        )

    monkeypatch.setattr(journals.WorkspaceMutationJournal, "begin", _begin)
    monkeypatch.setattr(_build_verify, "build_and_verify", _gate)
    outcome = baseline_preflight.run_development_verifier_preflight(
        spec=None,
        candidate_workspace=preflight.candidate,
        baseline_workspace=preflight.baseline,
        log_dir=preflight._tmp_path / "logs",
        journal_root=preflight._tmp_path / "task-corpus" / "runs" / "probe",
        extra_parameters={
            "deepswe_metadata": {
                "language": "python",
                "container_id": "candidate-container",
                "baseline_container_id": "baseline-container",
            },
        },
        restoration_callback=preflight.receipts.append,
        **keywords,
    )
    return outcome, seen, journal_ids


def _write_placeholders(written_to: list[Path]) -> Callable[[Path], None]:
    def write(root: Path) -> None:
        written_to.append(root)
        for relative in _PLACEHOLDERS:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    return write


@pytest.mark.parametrize("custom", [False, True], ids=["defaults", "custom"])
def test_preflight_keywords_name_the_gate_run_and_its_journals(
    tmp_path: Path,
    monkeypatch,
    custom: bool,
):
    preflight = _Preflight(tmp_path, monkeypatch)
    keywords = (
        {
            "clean_probe": False,
            "journal_label": "probe_label",
            "gate_slice_id": "__probe_gate__",
        }
        if custom
        else {}
    )

    outcome, seen, journal_ids = _run_preflight_with(
        preflight, lambda _workspace: None, monkeypatch, **keywords,
    )

    assert outcome.classification == "success"
    metadata = seen["extra_parameters"]["deepswe_metadata"]
    if custom:
        assert seen["slice_id"] == "__probe_gate__"
        assert "dev_verify_clean_probe" not in metadata
        assert journal_ids == ["probe_label__candidate", "probe_label__baseline"]
    else:
        # The clean preflight's arguments and journal ids, unchanged.
        assert seen["slice_id"] == "__preflight__"
        assert metadata["dev_verify_clean_probe"] is True
        assert journal_ids == [
            "dev_verify_preflight__candidate",
            "dev_verify_preflight__baseline",
        ]
    assert seen["gate"] == "dev_verify"
    assert seen["cwd"] == str(preflight.candidate)
    preflight.assert_restored()


def test_preflight_restores_exactly_what_a_caller_wrote_before_the_gate(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows._outcome import workspace_state_digest

    preflight = _Preflight(tmp_path, monkeypatch)
    digests = {
        workspace: workspace_state_digest(workspace)
        for workspace in preflight.workspaces
    }
    written_to: list[Path] = []

    outcome, seen, _journal_ids = _run_preflight_with(
        preflight,
        _RESIDUE["file"].create,
        monkeypatch,
        before_gate=_write_placeholders(written_to),
        clean_probe=False,
    )

    assert outcome.classification == "success"
    # Only the candidate received the files, and the gate run saw them there.
    assert written_to == [preflight.candidate.resolve()]
    assert seen["placeholders_seen"] == {
        "candidate": _PLACEHOLDERS,
        "baseline": (),
    }
    for workspace in preflight.workspaces:
        assert workspace_state_digest(workspace) == digests[workspace]
        assert not any((workspace / path).exists() for path in _PLACEHOLDERS)
        assert not (workspace / "tests").exists()
    preflight.assert_restored()
    # The receipt names what the gate run created, not what the caller wrote.
    assert len(preflight.receipts) == 1
    assert [
        item.gate_created_paths for item in preflight.receipts[0].workspaces
    ] == [("gate-created.lock",), ("gate-created.lock",)]


def test_preflight_restores_when_the_caller_fails_before_the_gate(
    tmp_path: Path,
    monkeypatch,
):
    preflight = _Preflight(tmp_path, monkeypatch)
    written_to: list[Path] = []
    write = _write_placeholders(written_to)

    def _write_then_fail(root: Path) -> None:
        write(root)
        raise OSError("placeholder write failed")

    gate_runs: list[Path] = []
    with pytest.raises(OSError, match="placeholder write failed"):
        _run_preflight_with(
            preflight,
            gate_runs.append,
            monkeypatch,
            before_gate=_write_then_fail,
            clean_probe=False,
        )

    assert gate_runs == []
    assert written_to == [preflight.candidate.resolve()]
    preflight.assert_restored()
    # Both checkouts were restored exactly, so the receipt still comes.
    assert len(preflight.receipts) == 1
    assert [
        item.gate_created_paths for item in preflight.receipts[0].workspaces
    ] == [(), ()]
