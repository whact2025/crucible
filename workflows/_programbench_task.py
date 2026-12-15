# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""One ProgramBench task, end to end.

``run_programbench_task`` takes one task from an empty leased directory to a
held task or an issued attempt, in a fixed order:

1. reserve the storage lease on the empty leased root;
2. pull the task image and pin it by digest;
3. derive the reference image (the reference program moved out of the
   working tree into a root-owned path);
4. export the pristine documentation tree;
5. make the empty authoring directory with a root identity that no
   mutation record of the task Corpus names (a killed attempt's journal
   stays there, armed), populate it from the derived image, remove every
   entry the submission archive refuses by name, and re-root the checkout
   on one commit that names nothing upstream;
6. publish the starter Spec in the per-task Corpus;
7. run the seed probes against the reference;
8. explore (a model proposes probe specs as data; workflow code runs them);
9. write the observation files into the authoring checkout;
10. start the authoring container;
11. author the candidate (the Architect cascade, or one implementer call);
12. capture the candidate once;
13. build the deterministic submission archive;
14. replay the archive in a fresh root container and classify what it did;
15. hold the task or issue its one attempt (the ledger is written first);
16. copy evidence out of the lease, release it, empty and remove the leased
    root, retire the lease;
17. tear down every container and the derived image.

The task's wall clock is the solver's allowance: it is checked before every
step up to the capture that dispatches work and bounds each such step that
takes a timeout. An expiry ends the task as ``task_deadline_expired`` and
jumps to the clean-up; no attempt is issued and no hold is recorded for a task
whose deadline passed before its capture completed. Capture and the archive
still run after an expiry found at the capture step, or after an authoring
call that failed once the deadline had passed, as evidence only. The
replay is the harness's own check, not solver time: a candidate captured in
time is replayed with the full build time and then held or issued even when
the replay ends after the deadline, and the overrun is recorded.

The clean-up (steps 16 and 17) also runs when an interrupt ends the task;
the task then ends ``task_interrupted`` and the interrupt propagates.

The lifecycle row of the attempt and its heartbeat are written by the caller
(``_programbench_records.execute_task_with_checkpoint``) before this function
starts. Nothing here runs a command string that came from task metadata or
from a model, and no task identifier reaches any text a model reads.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import errno
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assay.corpus.store import Corpus

from crucible.common.storage_quota import (
    DirectoryGrowthQuota,
    StorageQuotaBackendUnavailable,
    StorageQuotaCleanupError,
    StorageQuotaExceeded,
)
from crucible.common.task_deadline import (
    TaskDeadline,
    TaskDeadlineExpired,
    TaskDeadlineSpec,
)
from crucible.products.deepswe.instance_container import (
    check_disk_headroom,
    is_full_commit_id,
    populate_workspace_from_image,
    pull_image,
    start_authoring_container,
    teardown_instance_container,
)
from crucible.products.programbench import (
    containers,
    gate,
    integrity,
    probe_driver,
    probe_spec,
    replay,
    starter_spec,
    submission,
    tree,
)
from crucible.products.programbench.dataset import ProgramBenchTask
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _mutation_journal
from crucible.workflows import _programbench_records as records
from crucible.workflows import _programbench_signals as signals
from crucible.workflows._development_budget import DevelopmentBudgetLedger
from crucible.workflows._provider_settlement import ProviderSettlementCleanupError
from crucible.workflows._run import write_atomic_bytes

ARM_SINGLE_CALL = "C"
EXPLORING_ARMS = frozenset({"B", "dryrun"})
WORKSPACE_DESTINATION = "/workspace"

MAX_AUTHORING_LOG_BYTES = 16 * 1024 * 1024
MAX_GATE_EVIDENCE_BYTES = 64 * 1024 * 1024
"""Byte caps of the evidence copied out of the lease before it is released."""

# A kernel-bounded lease refuses a write before the growth passes the limit,
# so the growth monitor never trips; a lease with less free space than this
# when the task closes was filled, and the task ends storage_quota_exceeded.
LEASE_FULL_MIN_FREE_BYTES = 1024 * 1024
LEASE_FULL_FRACTION = 64

PROBE_SCRATCH_FS = "tmpfs"
"""Where the probes' HOME and TMPDIR live in both probe containers: the
container's ``/tmp`` tmpfs. Recorded per task because the scratch area is not
on the leased filesystem."""

EXPLORATION_REFUSED = "refused_unsafe_or_unrecorded"
EXPLORATION_NOT_IN_ARM = "not_in_arm"
EXPLORATION_NO_ROUNDS = "no_rounds"

AUTHORING_SET_ASIDE_PREFIX = ".authoring-identity-retired-"
"""Name prefix, inside the leased root, of a fresh authoring directory set
aside because a mutation record of the task Corpus names its identity."""
MAX_AUTHORING_IDENTITY_TRIES = 64
"""Hard cap on the directories made to find an authoring identity that no
mutation record of the task Corpus names."""

CLEANUP_NOT_RUN = "not_run"
CLEANUP_OK = "ok"
CLEANUP_FAILED = "failed"

SETTLEMENT_SETTLED = "settled"
SETTLEMENT_FAILED = "cleanup_failed"

_MAX_ERROR_CHARS = 2_000
_MAX_DRIVER_BYTES = 4 * 1024 * 1024
_MAX_WALK_DEPTH = 64
_MAX_WALK_ENTRIES = 20_000
_MAX_LISTED = 200
_GATE_SEQ = re.compile(r"[0-9]{4,6}\Z")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")
_EXCLUDE_LINE = "/.pb/"
_REMOVED_TOP_LEVEL = frozenset({"eval", "executable", ".pb"}) | frozenset(
    submission.TEST_HARNESS_NAMES
)


class ProgramBenchTaskError(RuntimeError):
    """A task step was refused by a check of this module."""


def _monotonic() -> float:
    return time.monotonic()


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]


# ---------- fingerprints ----------


@dataclass(frozen=True)
class FingerprintInputs:
    """The run-level inputs every task fingerprint binds.

    The command computes them once per run and hands them to each task on
    ``args.programbench_fingerprint_inputs``; ``settings`` are the frozen
    settings of the run (the summary's ``settings``)."""

    settings: Mapping[str, Any]
    driver_sha256: str
    development_budget_digest: str
    pricing_identity: str | None
    routing_fingerprint: str
    source_fingerprint: str


def seed_spec_hashes() -> tuple[str, ...]:
    return tuple(item.spec_hash for item in probe_spec.SEED_SPECS)


def attempt_fingerprint(
    task: ProgramBenchTask, *, image_digest_pin: str | None, inputs: FingerprintInputs
) -> str:
    """The fingerprint a lifecycle row carries: every input known before the
    attempt starts (nothing measured inside the task)."""

    return records.programbench_checkpoint_fingerprint(
        task=task,
        image_reference=image_digest_pin,
        recipe_sha256=None,
        reference_hash_measured=None,
        driver_sha256=inputs.driver_sha256,
        seed_spec_hashes=seed_spec_hashes(),
        observation_manifest_identity=None,
        settings=inputs.settings,
        development_budget_digest=inputs.development_budget_digest,
        pricing_identity=inputs.pricing_identity,
        routing_fingerprint=inputs.routing_fingerprint,
        source_fingerprint=inputs.source_fingerprint,
    )


def _fingerprint_inputs(args: argparse.Namespace) -> FingerprintInputs:
    inputs = getattr(args, "programbench_fingerprint_inputs", None)
    if not isinstance(inputs, FingerprintInputs):
        raise ProgramBenchTaskError("the run's fingerprint inputs are missing")
    return inputs


def driver_path() -> Path:
    """The packaged probe driver, staged into every probe container."""

    return Path(probe_driver.__file__).resolve()


def driver_bytes() -> bytes:
    return records.read_bounded(driver_path(), limit=_MAX_DRIVER_BYTES)


# ---------- the task summary ----------


@dataclass(frozen=True)
class TaskSummary:
    """One task attempt as the run summary reports it.

    ``status`` is the task status; ``result_status`` the status the task
    reached before its clean-up was judged (they differ only when a failed
    clean-up turns a final result into ``cleanup_failed``). The ``*_refs``
    fields hold Corpus refs of the task's records."""

    task_id: str
    task_key: str
    arm: str
    status: str
    result_status: str
    error: str | None = None
    error_step: str | None = None
    budget_usd: float = 0.0
    image_reference: str | None = None
    image_digest: str | None = None
    derived_image_id: str | None = None
    recipe_sha256: str | None = None
    reference_hash_measured: str | None = None
    reference_hash_listed: tuple[str, ...] = ()
    container_uid: int | None = None
    probe_scratch_fs: str = PROBE_SCRATCH_FS
    upstream_removed: tuple[str, ...] = ()
    authoring_identity: Mapping[str, Any] | None = None
    base_commit: str | None = None
    deadline: Mapping[str, Any] | None = None
    attempt_started_at: str | None = None
    prior_wall_seconds: float = 0.0
    wall_seconds: float = 0.0
    deadline_overrun_seconds: float = 0.0
    cleanup_seconds: float = 0.0
    seed_batch_ref: str | None = None
    exploration: Mapping[str, Any] | None = None
    observation_manifest_identity: str | None = None
    execution_fingerprint: str | None = None
    gate_rounds: Mapping[str, Any] | None = None
    cascade: Mapping[str, Any] | None = None
    capture: Mapping[str, Any] | None = None
    archive: Mapping[str, Any] | None = None
    integrity: Mapping[str, Any] | None = None
    replay: Mapping[str, Any] | None = None
    attempt_nonce: str | None = None
    hold: Mapping[str, Any] | None = None
    storage_settlement: Mapping[str, Any] | None = None
    cleanup_status: str = CLEANUP_NOT_RUN
    cleanup_errors: tuple[str, ...] = ()
    record_errors: tuple[str, ...] = ()
    costs: Mapping[str, Any] | None = None
    cost_usd: float = 0.0
    cost_incomplete: bool = False
    observation_batch_refs: tuple[str, ...] = ()
    submission_archive_refs: tuple[str, ...] = ()
    integrity_report_refs: tuple[str, ...] = ()
    attempt_refs: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            item.name: _plain(getattr(self, item.name)) for item in dataclasses.fields(self)
        }


TASK_SUMMARY_KEYS = tuple(item.name for item in dataclasses.fields(TaskSummary))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


# ---------- small helpers ----------


@dataclass(frozen=True)
class PinnedImage:
    """The task image as pulled: ``reference`` is ``repo@sha256:<hex>`` and
    ``digest`` the bare ``sha256:<hex>`` after the ``@``."""

    reference: str
    digest: str


def _pin_task_image(task: ProgramBenchTask, image_digest_pin: str | None) -> PinnedImage:
    """Pull the task image and pin it by digest.

    A pin from ``--image-digests`` must equal the resolved reference as a
    whole string; a reference without exactly one ``@sha256:<64 hex>`` suffix
    is refused."""

    resolved = pull_image(task.image)
    _repository, digest = records.split_pinned_reference(resolved)
    if image_digest_pin is not None:
        records.split_pinned_reference(image_digest_pin)
        if resolved != image_digest_pin:
            raise ProgramBenchTaskError("the pulled task image differs from its pinned reference")
    return PinnedImage(reference=resolved, digest=digest)


def _enter_task_quota(
    leased: Path, limit_bytes: int, on_exceeded: Callable[[], None]
) -> DirectoryGrowthQuota:
    """Reserve the kernel-backed storage lease on the empty leased root.

    ``StorageQuotaBackendUnavailable`` (no quota helper) propagates; the
    caller reports it before any image is pulled or any tree populated."""

    quota = DirectoryGrowthQuota(
        (leased,), limit_bytes=limit_bytes, on_exceeded=on_exceeded, require_kernel=True
    )
    quota.__enter__()
    return quota


def _remove_entry(path: Path) -> None:
    """Remove one entry without following a link at or below it."""

    listed = os.lstat(path)
    if stat.S_ISDIR(listed.st_mode):
        tree.make_owner_writable(path)
        tree.empty_directory_except(path, keep=frozenset())
        os.rmdir(path)
    else:
        os.unlink(path)


def _holds_package_marker(directory: Path) -> bool:
    try:
        names = os.listdir(directory)
    except OSError:
        return False
    return any(submission.is_package_marker_name(name) for name in names)


def _link_names_package(workspace: Path, link: Path) -> bool:
    """Whether a top-level link names, inside the checkout, a directory that
    holds a package marker. The target is resolved lexically and never
    followed outside the checkout."""

    try:
        target = os.readlink(link)
    except OSError:
        return False
    if os.path.isabs(target):
        return False
    parts = [part for part in target.split("/") if part not in ("", ".")]
    if ".." in parts or not parts:
        return False
    candidate = workspace.joinpath(*parts)
    try:
        listed = os.lstat(candidate)
    except OSError:
        return False
    return stat.S_ISDIR(listed.st_mode) and _holds_package_marker(candidate)


def _refused_top_level(workspace: Path, name: str) -> bool:
    if name in _REMOVED_TOP_LEVEL or submission.is_python_module_name(name):
        return True
    path = workspace / name
    listed = os.lstat(path)
    if stat.S_ISDIR(listed.st_mode):
        return _holds_package_marker(path)
    if stat.S_ISLNK(listed.st_mode):
        return _link_names_package(workspace, path)
    return False


def recorded_workspace_root_keys(corpus_dir: Path) -> frozenset[tuple[int, int]]:
    """The workspace root identities, ``(st_dev, st_ino)``, that the mutation
    journals and terminal-cleanup receipts of the task Corpus name.

    This is the set the journal's pre-root admission compares a workspace
    against: it reads the whole Corpus and matches on the recorded root
    identity alone, never on a path. A killed attempt's journal stays armed
    in the Corpus, and a fresh checkout on a memory-backed lease can be given
    the same identity again, so a rerun's checkout must avoid every key here.

    A missing Corpus directory gives the empty set and creates nothing. Any
    record whose root identity cannot be read raises: an unread record is
    never taken to name no workspace."""

    try:
        listed = os.lstat(corpus_dir)
    except FileNotFoundError:
        return frozenset()
    if not stat.S_ISDIR(listed.st_mode):
        raise ProgramBenchTaskError("the task Corpus is not a real directory")
    corpus = Corpus(corpus_dir)
    try:
        receipts: list[Any] = []
        found = _mutation_journal.discover_mutation_journals(corpus, _terminal_receipts=receipts)
        manifests: list[object] = [journal._manifest for journal in found]
        manifests.extend(receipt.manifest for receipt in receipts)
    finally:
        corpus.close()
    keys: set[tuple[int, int]] = set()
    for manifest in manifests:
        lock = manifest.get("authority_lock") if isinstance(manifest, Mapping) else None
        if not isinstance(lock, Mapping):
            raise ProgramBenchTaskError("a mutation record of the task Corpus names no workspace root")
        device = lock.get("root_device")
        inode = lock.get("root_inode")
        if (
            isinstance(device, bool)
            or not isinstance(device, int)
            or device < 0
            or isinstance(inode, bool)
            or not isinstance(inode, int)
            or inode <= 0
        ):
            raise ProgramBenchTaskError(
                "a mutation record of the task Corpus has a malformed workspace root identity"
            )
        keys.add((device, inode))
    return frozenset(keys)


def _fresh_authoring_directory(
    leased: Path, recorded: AbstractSet[tuple[int, int]]
) -> tuple[os.stat_result, list[tuple[int, int]]]:
    """Make the empty authoring directory with an identity no key of
    ``recorded`` names; return its ``lstat`` and the keys it avoided.

    A new directory whose identity is recorded is renamed aside inside the
    leased root, which keeps its inode allocated so the next directory gets
    another one, and a new directory is made. Each try is compared with the
    whole set: a task killed more than once has several such keys in a row.
    Only new directories are ever set aside: an existing authoring directory
    is refused by ``mkdir``, so a workspace that still exists is never hidden
    from the journal's admission. The tries are bounded by the number of keys
    plus two, at most ``MAX_AUTHORING_IDENTITY_TRIES``."""

    authoring = leased / cascade.AUTHORING_DIRECTORY
    tries = min(len(recorded) + 2, MAX_AUTHORING_IDENTITY_TRIES)
    avoided: list[tuple[int, int]] = []
    for _ in range(tries):
        authoring.mkdir()
        listed = os.lstat(authoring)
        key = (listed.st_dev, listed.st_ino)
        if key not in recorded:
            return listed, avoided
        avoided.append(key)
        os.rename(authoring, leased / f"{AUTHORING_SET_ASIDE_PREFIX}{len(avoided)}")
    raise ProgramBenchTaskError(
        f"every one of {tries} new authoring directories had an identity a mutation record names"
    )


def _populate_authoring(
    derived: containers.DerivedReferenceImage,
    authoring_ws: Path,
    *,
    labels: Mapping[str, str],
    expected_key: tuple[int, int],
) -> str:
    """Populate the authoring checkout from the derived image and return its
    full base commit. The derived image's ``/workspace`` no longer holds the
    reference program, and its id is checked by the image's own resolver.

    ``authoring_ws`` must be the empty real directory whose identity
    ``_fresh_authoring_directory`` verified (``expected_key``); anything else
    is refused before the image is touched.

    A task image holds its documentation as a commit of the benchmark's own,
    not the upstream commit ``task.yaml`` lists, so no listed commit can pin
    the checkout: the image's digest and the derived image's id pin its
    content, and the checkout's ``HEAD`` is taken as found. The checkout is
    re-rooted afterwards, so nothing downstream binds to that commit."""

    try:
        listed = os.lstat(authoring_ws)
    except OSError:
        raise ProgramBenchTaskError("the authoring directory does not exist") from None
    if not stat.S_ISDIR(listed.st_mode):
        raise ProgramBenchTaskError("the authoring directory is not a real directory")
    if (listed.st_dev, listed.st_ino) != expected_key:
        raise ProgramBenchTaskError("the authoring directory is not the one whose identity was checked")
    if os.listdir(authoring_ws):
        raise ProgramBenchTaskError("the authoring directory is not empty")
    base_commit = populate_workspace_from_image(
        derived.image_id,
        authoring_ws,
        base_commit=None,
        base_commit_from_image=True,
        image_app_path=WORKSPACE_DESTINATION,
        labels=labels,
        register_container=None,
        image_resolver=derived.resolver,
    )
    if not is_full_commit_id(base_commit):
        raise ProgramBenchTaskError("population did not resolve a full base commit")
    return base_commit


def _nested_link_escapes(relative_dir: tuple[str, ...], target: str) -> bool:
    """Whether a link in ``relative_dir`` with ``target`` is absolute or,
    read lexically, leaves the checkout."""

    if not target or target.startswith("/"):
        return True
    depth = len(relative_dir)
    for part in target.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        else:
            depth += 1
    return False


def _remove_nested_refusals(workspace: Path) -> list[str]:
    """Remove, without following a link, every entry the submission archive
    refuses wherever it is: a pytest configuration name, a ``.git`` entry
    below the top level, and a symlink that is absolute or leaves the
    checkout. An upstream tree holding one would otherwise hold every attempt
    of the task whatever the model wrote. Returns the removed paths."""

    removed: list[str] = []
    seen = 0
    pending: list[tuple[str, ...]] = [()]
    while pending:
        relative = pending.pop()
        if len(relative) > tree.MAX_TREE_DEPTH:
            raise ProgramBenchTaskError("the documentation tree is deeper than an archive may be")
        directory = workspace.joinpath(*relative)
        for name in sorted(os.listdir(directory)):
            if not relative and name == ".git":
                continue
            seen += 1
            if seen > submission.MAX_ENTRIES:
                raise ProgramBenchTaskError("the documentation tree has more entries than an archive may")
            path = directory / name
            listed = os.lstat(path)
            shown = "/".join((*relative, name))
            if name == ".git" or name in submission.TEST_HARNESS_NAMES:
                _remove_entry(path)
                removed.append(shown)
            elif stat.S_ISLNK(listed.st_mode):
                if _nested_link_escapes(relative, os.readlink(path)):
                    os.unlink(path)
                    removed.append(shown)
            elif stat.S_ISDIR(listed.st_mode):
                pending.append((*relative, name))
    return removed


_REROOT_DATE = "2000-01-01T00:00:00+0000"
_REROOT_IDENTITY = (
    "-c", "user.name=workspace",
    "-c", "user.email=workspace",
    "-c", "commit.gpgsign=false",
    "-c", "core.hooksPath=/dev/null",
    "-c", "init.defaultBranch=main",
)
_REROOT_TIMEOUT_SECONDS = 600.0


def _reroot_git(workspace: Path, *arguments: str) -> str:
    # No system or user configuration (hooks, templates, signing) applies,
    # and the dates are fixed so the same tree always gives the same commit.
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_DATE": _REROOT_DATE,
        "GIT_COMMITTER_DATE": _REROOT_DATE,
        "LC_ALL": "C",
    }
    completed = subprocess.run(
        ["git", *_REROOT_IDENTITY, *arguments],
        cwd=str(workspace),
        env=environment,
        capture_output=True,
        timeout=_REROOT_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        raise ProgramBenchTaskError(f"git could not re-root the authoring checkout ({arguments[0]})")
    return completed.stdout.decode("ascii", errors="replace").strip()


def _reroot_authoring_checkout(workspace: Path) -> str:
    """Replace the checkout's repository with a new one holding one commit of
    the current tree, and return that commit.

    The planner and implementer prompts print the Spec's base commit, and the
    upstream commit is a task field no model may read; the upstream history
    goes with it. Author, committer, dates and message are fixed, so the
    commit depends on the tree alone and a resumed attempt binds the same
    Spec."""

    _remove_entry(workspace / ".git")
    _reroot_git(workspace, "init", "-q", "--template=")
    _reroot_git(workspace, "add", "--all", "--force", ".")
    _reroot_git(workspace, "commit", "-q", "--no-verify", "--allow-empty", "-m", "documentation")
    commit = _reroot_git(workspace, "rev-parse", "HEAD")
    if not is_full_commit_id(commit):
        raise ProgramBenchTaskError("the re-rooted checkout has no full commit id")
    if _reroot_git(workspace, "status", "--porcelain", "--ignored"):
        raise ProgramBenchTaskError("the re-rooted checkout is not clean")
    return commit


@dataclass(frozen=True)
class PreparedCheckout:
    """The authoring checkout after preparation: its one commit and the
    upstream paths removed from it."""

    base_commit: str
    removed: tuple[str, ...]


def _prepare_authoring_checkout(workspace: Path) -> PreparedCheckout:
    """Make the populated checkout ready for authoring.

    Every top-level entry the submission archive would refuse by name is
    removed (without following a link), and so is every nested entry it
    refuses anywhere (``_remove_nested_refusals``). A top-level
    ``executable`` left after that is refused. The repository is then
    re-rooted on one commit that names nothing upstream
    (``_reroot_authoring_checkout``), ``/.pb/`` is added to
    ``.git/info/exclude`` before any mutation journal exists, and ``.pb/obs``
    and ``.pb/gate`` are created."""

    git_dir = workspace / ".git"
    if not stat.S_ISDIR(os.lstat(git_dir).st_mode):
        raise ProgramBenchTaskError("the authoring checkout has no .git directory")
    removed: list[str] = []
    for name in sorted(os.listdir(workspace)):
        if name == ".git":
            continue
        if _refused_top_level(workspace, name):
            _remove_entry(workspace / name)
            removed.append(name)
    removed.extend(_remove_nested_refusals(workspace))
    try:
        os.lstat(workspace / "executable")
    except FileNotFoundError:
        pass
    else:
        raise ProgramBenchTaskError("a top-level executable is still present after population")
    base_commit = _reroot_authoring_checkout(workspace)
    info = git_dir / "info"
    try:
        info_stat = os.lstat(info)
    except FileNotFoundError:
        info.mkdir()
    else:
        if not stat.S_ISDIR(info_stat.st_mode):
            raise ProgramBenchTaskError("the checkout's .git/info is not a directory")
    exclude = info / "exclude"
    existing = b""
    try:
        exclude_stat = os.lstat(exclude)
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(exclude_stat.st_mode):
            raise ProgramBenchTaskError("the checkout's exclude file is not a regular file")
        existing = records.read_bounded(exclude, limit=1024 * 1024)
    lines = existing.decode("utf-8", errors="replace").splitlines()
    if _EXCLUDE_LINE not in lines:
        prefix = existing if not existing or existing.endswith(b"\n") else existing + b"\n"
        write_atomic_bytes(exclude, prefix + _EXCLUDE_LINE.encode("ascii") + b"\n")
    (workspace / ".pb" / "obs").mkdir(parents=True)
    (workspace / ".pb" / "gate").mkdir(parents=True)
    return PreparedCheckout(base_commit=base_commit, removed=tuple(sorted(removed)))


def _collect_files(
    root: Path, relative: str, depth: int, found: list[tuple[float, str, Path]], skipped: list[str]
) -> None:
    if depth > _MAX_WALK_DEPTH:
        skipped.append(relative or ".")
        return
    try:
        entries = sorted(os.scandir(root), key=lambda entry: entry.name)
    except OSError:
        skipped.append(relative or ".")
        return
    for entry in entries:
        if len(found) + len(skipped) >= _MAX_WALK_ENTRIES:
            skipped.append(f"{relative}/{entry.name}" if relative else entry.name)
            return
        name = f"{relative}/{entry.name}" if relative else entry.name
        try:
            if entry.is_dir(follow_symlinks=False):
                _collect_files(Path(entry.path), name, depth + 1, found, skipped)
            elif entry.is_file(follow_symlinks=False):
                found.append((entry.stat(follow_symlinks=False).st_mtime, name, Path(entry.path)))
            else:
                skipped.append(name)
        except OSError:
            skipped.append(name)


def _copy_out(source: Path, destination: Path, *, cap: int) -> dict[str, Any]:
    """Copy the regular files below ``source`` to ``destination`` without
    following a link, newest first, until ``cap`` bytes. Links, special
    files and files past the cap are listed as omitted. Never moves."""

    try:
        listed = os.lstat(source)
    except FileNotFoundError:
        return {"copied": 0, "bytes": 0, "omitted": [], "present": False}
    if not stat.S_ISDIR(listed.st_mode):
        return {"copied": 0, "bytes": 0, "omitted": ["."], "present": True}
    found: list[tuple[float, str, Path]] = []
    omitted: list[str] = []
    _collect_files(source, "", 0, found, omitted)
    found.sort(key=lambda item: (-item[0], item[1]))
    copied = 0
    total = 0
    for _mtime, name, path in found:
        remaining = cap - total
        try:
            size = os.lstat(path).st_size
            if size > remaining:
                omitted.append(name)
                continue
            total += records.copy_evidence_file(path, destination / name, limit=remaining)
            copied += 1
        except (OSError, records.ProgramBenchRecordError):
            omitted.append(name)
    return {
        "copied": copied,
        "bytes": total,
        "omitted": sorted(omitted)[:_MAX_LISTED],
        "omitted_count": len(omitted),
        "present": True,
    }


def _file_sha256(path: Path) -> str | None:
    """The sha256 of a regular file read without following a link; ``None``
    when it cannot be read as one."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        digest = hashlib.sha256()
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None
    finally:
        os.close(descriptor)


def _copy_out_gate(source: Path, destination: Path, *, cap: int) -> dict[str, Any]:
    """Copy the gate evidence below ``source`` to ``destination`` in the
    gate's own order (``gate.evidence_copy_order``: the best-snapshot record
    and every run's reports first, candidate batches newest first) until
    ``cap`` bytes. An omitted batch is listed with its sha256, so what was
    observed stays identifiable; any other omitted entry, and every entry the
    gate never writes, is listed by name. Never moves, never follows a
    link."""

    present = os.path.lexists(source)
    try:
        order = gate.evidence_copy_order(source)
    except OSError as exc:
        return {
            "copied": 0,
            "bytes": 0,
            "omitted": [],
            "omitted_count": 0,
            "omitted_batches": [],
            "omitted_batch_count": 0,
            "present": present,
            "error": _error_text(exc),
        }
    copied = 0
    total = 0
    omitted: list[str] = []
    omitted_batches: list[dict[str, Any]] = []
    for item in order:
        path = source / item.relative
        if item.kind != gate.EVIDENCE_KIND_OTHER:
            remaining = cap - total
            try:
                if os.lstat(path).st_size <= remaining:
                    total += records.copy_evidence_file(path, destination / item.relative, limit=remaining)
                    copied += 1
                    continue
            except (OSError, records.ProgramBenchRecordError):
                pass
        if item.kind == gate.EVIDENCE_KIND_BATCH:
            omitted_batches.append({"path": item.relative, "sha256": _file_sha256(path)})
        else:
            omitted.append(item.relative)
    return {
        "copied": copied,
        "bytes": total,
        "omitted": omitted[:_MAX_LISTED],
        "omitted_count": len(omitted),
        "omitted_batches": omitted_batches[:_MAX_LISTED],
        "omitted_batch_count": len(omitted_batches),
        "present": present,
    }


def lease_full_margin_bytes(limit_bytes: int) -> int:
    """Free space below which a kernel-bounded lease counts as full."""

    return max(LEASE_FULL_MIN_FREE_BYTES, int(limit_bytes) // LEASE_FULL_FRACTION)


def _lease_free_bytes(leased: Path) -> int | None:
    """Space a writer could still use below the leased root; ``None`` when
    it cannot be read."""

    try:
        found = os.statvfs(leased)
    except (AttributeError, OSError):
        return None
    return int(found.f_bavail) * int(found.f_frsize)


def _lease_is_full(free_bytes: int | None, limit_bytes: int) -> bool:
    return free_bytes is not None and free_bytes < lease_full_margin_bytes(limit_bytes)


@dataclass(frozen=True)
class StorageSettlement:
    """How the task's leased root was closed.

    ``status`` is ``settled`` or ``cleanup_failed``; ``storage_exceeded`` is
    true when the release reported the lease tripped; ``lease_full`` is true
    when the lease had (almost) no free space left as the task closed, which
    is how a kernel bound ends a writer (it refuses before the growth can
    pass the limit, so the release never reports a trip); ``left_paths``
    names what an operator must clean up after a failure."""

    status: str
    storage_exceeded: bool
    leased_root_is_mount_point: bool
    receipt: Mapping[str, Any] | None
    copy_out: Mapping[str, Any]
    errors: tuple[str, ...]
    left_paths: tuple[str, ...]
    lease_full: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "storage_exceeded": self.storage_exceeded,
            "lease_full": self.lease_full,
            "leased_root_is_mount_point": self.leased_root_is_mount_point,
            "receipt": None if self.receipt is None else _plain(self.receipt),
            "copy_out": _plain(self.copy_out),
            "errors": list(self.errors),
            "left_paths": list(self.left_paths),
        }


def _close_task_storage(
    quota: DirectoryGrowthQuota | None,
    leased: Path,
    evidence: Path,
    *,
    limit_bytes: int | None = None,
) -> StorageSettlement:
    """Copy evidence out, release the lease, empty and remove the leased root
    and retire the lease, in that order.

    The caller has stopped every container first. Whether the lease is full
    is read before anything is copied or removed (``limit_bytes``: the
    lease's limit). Release exceptions are
    caught most specific first: a cleanup error or an unavailable backend
    leaves the leased paths in place and skips the retire; an exact
    ``StorageQuotaExceeded`` is recorded and the close-out goes on. One
    ``rmdir`` before the retire tolerates exactly ``EBUSY`` (a lease mounted
    at the root keeps it until the retire); the root must be absent at the
    end."""

    lease_full = (
        quota is not None
        and limit_bytes is not None
        and os.path.lexists(leased)
        and _lease_is_full(_lease_free_bytes(leased), limit_bytes)
    )
    copy_out = {
        "authoring_logs": _copy_out(
            leased / "authoring-logs", evidence / "logs" / "authoring", cap=MAX_AUTHORING_LOG_BYTES
        ),
        "gate": _copy_out_gate(
            leased / "gate" / "evidence", evidence / "gate", cap=MAX_GATE_EVIDENCE_BYTES
        ),
    }
    errors: list[str] = []
    exceeded = False

    def failed(mount_point: bool = False) -> StorageSettlement:
        return StorageSettlement(
            status=SETTLEMENT_FAILED,
            storage_exceeded=exceeded,
            leased_root_is_mount_point=mount_point,
            receipt=None,
            copy_out=copy_out,
            errors=tuple(errors),
            left_paths=(str(leased),) if os.path.lexists(leased) else (),
            lease_full=lease_full,
        )

    if quota is not None:
        try:
            quota.__exit__(None, None, None)
        except StorageQuotaCleanupError as exc:
            errors.append(f"release: {_error_text(exc)}")
            return failed()
        except StorageQuotaBackendUnavailable as exc:
            errors.append(f"release: {_error_text(exc)}")
            return failed()
        except StorageQuotaExceeded as exc:
            if type(exc) is not StorageQuotaExceeded:
                errors.append(f"release: {_error_text(exc)}")
                return failed()
            exceeded = True
        except Exception as exc:  # noqa: BLE001 - any other release failure fails closed
            errors.append(f"release: {_error_text(exc)}")
            return failed()
    mount_point = False
    if os.path.lexists(leased):
        try:
            tree.make_owner_writable(leased)
            tree.empty_directory_except(leased, keep=frozenset())
        except Exception as exc:  # noqa: BLE001 - a tree left behind fails the clean-up
            errors.append(f"empty: {_error_text(exc)}")
            return failed()
        try:
            os.rmdir(leased)
        except OSError as exc:
            if exc.errno != errno.EBUSY:
                errors.append(f"rmdir: {_error_text(exc)}")
                return failed()
            mount_point = True
    receipt: Mapping[str, Any] | None = None
    if quota is not None:
        try:
            settled = quota.retire_kernel_lease()
        except Exception as exc:  # noqa: BLE001 - a lease left releasing blocks the host
            errors.append(f"retire: {_error_text(exc)}")
            return failed(mount_point)
        receipt = None if settled is None else settled.to_payload()
    if mount_point:
        try:
            os.rmdir(leased)
        except OSError as exc:
            errors.append(f"rmdir after retire: {_error_text(exc)}")
            return failed(mount_point)
    if os.path.lexists(leased):
        errors.append("the leased root still exists")
        return failed(mount_point)
    return StorageSettlement(
        status=SETTLEMENT_SETTLED,
        storage_exceeded=exceeded,
        leased_root_is_mount_point=mount_point,
        receipt=receipt,
        copy_out=copy_out,
        errors=(),
        left_paths=(),
        lease_full=lease_full,
    )


def _measurement_ref(corpus: Corpus, key: str, name: str) -> str | None:
    """The ref of the latest Measurement named ``programbench/<key>/<name>``."""

    latest = corpus.latest_spec()
    if latest is None:
        return None
    wanted = f"programbench/{key}/{name}"
    found: str | None = None
    for ref in latest.measurement_refs:
        measurement = corpus.get_measurement(ref)
        if measurement is not None and measurement.bench_id == wanted:
            found = str(ref)
    return found


def _ledger_in_debt(ledger: DevelopmentBudgetLedger) -> bool:
    """Whether a role ledger holds a call whose cost is unknown: one whose
    settlement raised (accounting debt) or one still in flight."""

    roles = ledger.to_summary().get("roles")
    if not isinstance(roles, Mapping):
        return True
    for role in roles.values():
        if not isinstance(role, Mapping):
            return True
        usage = role.get("usage")
        in_flight = usage.get("in_flight") if isinstance(usage, Mapping) else None
        if role.get("accounting_debt") is not False or in_flight != 0:
            return True
    return False


def _authoring_cost(costs: Mapping[str, Any] | None) -> tuple[float, bool]:
    """The total of a child's cost summary and whether it is incomplete."""

    if not isinstance(costs, Mapping):
        return 0.0, True
    total = costs.get("total_usd")
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return 0.0, True
    value = float(total)
    if not math.isfinite(value) or value < 0:
        return 0.0, True
    return value, bool(costs.get("rollup_incomplete", False))


def _read_project_file(
    candidate_tree: Path, name: str, outcome: replay.ReadOutcome
) -> tuple[tuple[str, bytes] | None, integrity.IntegrityFinding | None]:
    """A top-level project file read back from the replay, as data for the
    pytest-settings check, or a finding when it cannot be judged.

    Only a regular file's post-build bytes can be judged. A symlink is a
    finding whatever its target: the build may have rewritten the target, so
    the exported candidate tree (the pre-build bytes) proves nothing about
    what pytest would read at grading. ``candidate_tree`` is never read for
    that reason."""

    if outcome.kind == "absent":
        return None, None
    if outcome.kind == "regular" and outcome.data is not None:
        return (name, outcome.data), None
    return None, integrity.IntegrityFinding(integrity.RULE_TEST_HARNESS_WRITE, path=name)


def program_names(task: ProgramBenchTask) -> tuple[str, ...]:
    """The names under which the task's program may sit on ``PATH``.

    No task field names the program itself. The last component of the
    upstream repository names it in the repository's own letter case, and
    the task id carries the same name in lower case; the ``PATH`` match is
    case-sensitive, so both spellings are looked for."""

    name = task.repository.partition("/")[2]
    if not name:
        return ()
    return tuple(sorted({name, name.lower()}))


def _attempt_started_at(args: argparse.Namespace, deadline: TaskDeadline) -> str:
    """The start the attempt's lifecycle row records, which the caller puts
    on this attempt's own copy of the arguments; the deadline's start when
    the function is called without one."""

    started = getattr(args, "programbench_attempt_started_at", None)
    return started if type(started) is str and started else deadline.started_at


def _hex_digest(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.split(":", 1)[1] if value.startswith("sha256:") else value
    return text if _SHA256_HEX.fullmatch(text) else None


_MAX_CAUSE_CHAIN = 64


def _settlement_owner(exc: BaseException) -> ProviderSettlementCleanupError | None:
    """The retry owner of a settlement the core kept when an interrupt
    crossed a writer: the first one in the explicit cause chain (never the
    implicit context, which can name an unrelated earlier error)."""

    current: BaseException | None = exc
    for _ in range(_MAX_CAUSE_CHAIN):
        if current is None:
            return None
        if isinstance(current, ProviderSettlementCleanupError):
            return current
        current = current.__cause__
    return None


class _TaskEnded(Exception):
    """Ends the step sequence with a final status; the clean-up still runs."""

    def __init__(self, status: str, step: str, error: str | None = None) -> None:
        super().__init__(status)
        self.status = status
        self.step = step
        self.error = error


# ---------- the task ----------


class _TaskRun:
    """State and steps of one task attempt."""

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        run_dir: Path,
        spec_root: Path,
        task: ProgramBenchTask,
        arm: str,
        image_digest_pin: str | None,
        task_budget_usd: float,
        deadline_spec: TaskDeadlineSpec,
        prior_wall_seconds: float,
        exploration_allowed: bool,
        run_docker: containers.RunDocker,
    ) -> None:
        self.args = args
        self.run_dir = Path(run_dir)
        self.spec_root = Path(spec_root)
        self.task = task
        self.arm = arm
        self.image_digest_pin = image_digest_pin
        self.task_budget_usd = float(task_budget_usd)
        self.exploration_allowed = exploration_allowed
        self.run_docker = run_docker
        self.run_docker_input: containers.RunDockerInput = containers.default_run_docker_input
        self.origin = _monotonic()
        self.deadline = TaskDeadline(deadline_spec, clock=_monotonic, wall_clock=_utc_now)
        self.key = records.task_key(task.task_id)
        self.scope = str(self.spec_root.resolve())
        task_root = self.run_dir / "tasks" / self.key
        self.leased = task_root / "leased"
        self.evidence = records.task_evidence_dir(self.run_dir, self.key)
        self.corpus_dir = records.task_corpus_dir(self.spec_root, arm, self.key)
        self.quota: DirectoryGrowthQuota | None = None
        self.leased_created = False
        self.pinned: PinnedImage | None = None
        self.derived: containers.DerivedReferenceImage | None = None
        self.base_commit: str | None = None
        self.corpus: Corpus | None = None
        self.stamp: records.RecordStamp | None = None
        self.probe_ctx: probes.ProbeContext | None = None
        self.authoring_cid: str | None = None
        self.attempt_fingerprint = ""
        self.execution_fingerprint = ""
        self.model_called = False
        self.explorer_ledger: DevelopmentBudgetLedger | None = None
        self.explorer_cost = 0.0
        self.authoring_cost = 0.0
        self.cost_incomplete = False
        self.current_step = "start"
        # (operation id, workflow) of the authoring child once its call may
        # have started, and whether its cost has been read since.
        self.authoring_child: tuple[str, str] | None = None
        self.authoring_cost_read = False
        # Clean-up failures found before ``finish`` runs (an interrupted
        # writer's settlement).
        self.cleanup_errors: list[str] = []
        self.fields: dict[str, Any] = {
            "task_id": task.task_id,
            "task_key": self.key,
            "arm": arm,
            "status": records.STATUS_CASCADE_ERROR,
            "result_status": records.STATUS_CASCADE_ERROR,
            "budget_usd": self.task_budget_usd,
            "reference_hash_listed": tuple(task.reference_hashes),
            "container_uid": os.getuid() if hasattr(os, "getuid") else None,
            "attempt_started_at": _attempt_started_at(args, self.deadline),
            "prior_wall_seconds": float(prior_wall_seconds),
        }
        self.refs: dict[str, list[str]] = {
            "observation_batch_refs": [],
            "submission_archive_refs": [],
            "integrity_report_refs": [],
            "attempt_refs": [],
        }

    # ----- deadline -----

    def check(self, step: str) -> float:
        remaining = self.deadline.check(step)
        if isinstance(remaining, TaskDeadlineExpired):
            raise _TaskEnded(records.STATUS_DEADLINE_EXPIRED, step, remaining.error_message)
        return remaining

    def failure_status(self) -> str:
        """``setup_failed`` before any model call, ``cascade_error`` after one:
        a retryable status would rerun a paid role without a rerun reason."""

        return records.STATUS_CASCADE_ERROR if self.model_called else records.STATUS_SETUP_FAILED

    def expired_after_the_call(self) -> bool:
        """Whether the deadline had passed when an authoring call ended."""

        return isinstance(self.deadline.check("cascade_result"), TaskDeadlineExpired)

    def ended_by_deadline(self, exc: probes.TaskDeadlineReached) -> _TaskEnded:
        return _TaskEnded(records.STATUS_DEADLINE_EXPIRED, exc.expired.step, exc.expired.error_message)

    def note_interrupt(self) -> None:
        """Account for an interrupt that ended the task.

        An authoring child whose call may have started counts as a model
        call, and its cost is read once more: its summary holds what it had
        recorded before the interrupt. Once a model was called the total is
        a lower bound, because the call in flight was paid for an amount
        nothing recorded."""

        if self.authoring_child is not None:
            self.model_called = True
            if not self.authoring_cost_read:
                operation_id, workflow = self.authoring_child
                try:
                    self.read_authoring_cost(operation_id, workflow, child_failed=True)
                except Exception:  # noqa: BLE001 - the cost is marked incomplete below
                    self.cost_incomplete = True
        if self.model_called:
            self.cost_incomplete = True

    def settle_interrupted_writer(self, exc: BaseException) -> None:
        """Retry the settlement the core kept for an interrupted writer.

        Tier keeps an interrupted writer's provider, journal and workspace
        settlement on a retry owner in the interrupt's cause chain, and the
        writer's locks on the checkout stay open until it runs; they would
        keep the lease's mount busy. The retry runs once, before the
        containers are torn down. An owner replays the interrupt once it has
        settled; any other ending is a clean-up failure, and the clean-up
        goes on."""

        owner = _settlement_owner(exc)
        if owner is None:
            return
        try:
            owner.retry_cleanup()
        except KeyboardInterrupt:
            if getattr(owner.owner, "cleanup_complete", False) is not True:
                self.cleanup_errors.append("writer settlement: an interrupt arrived before it completed")
        except Exception as error:  # noqa: BLE001 - recorded as a clean-up failure
            cause = error.__cause__ if isinstance(error, ProviderSettlementCleanupError) else None
            shown = cause if isinstance(cause, BaseException) else error
            self.cleanup_errors.append(f"writer settlement: {_error_text(shown)}")

    # ----- steps -----

    def run(self) -> None:
        inputs = _fingerprint_inputs(self.args)
        self.attempt_fingerprint = attempt_fingerprint(
            self.task, image_digest_pin=self.image_digest_pin, inputs=inputs
        )
        # The heartbeat may already have created this directory.
        self.evidence.mkdir(parents=True, exist_ok=True)
        # ``current_step`` names the step an interrupt ends the task at.
        self.current_step = "storage_lease"
        self.step_storage_lease()
        self.current_step = "pull"
        self.step_pull()
        self.current_step = "derive_reference"
        self.step_derive()
        self.current_step = "pristine"
        self.step_pristine()
        self.current_step = "populate"
        self.step_populate()
        self.current_step = "task_corpus"
        self.step_task_corpus()
        self.current_step = "seed_survey"
        self.step_seed_survey()
        self.current_step = "exploration"
        self.step_exploration()
        self.current_step = "materialise"
        self.step_materialise(inputs)
        self.current_step = "authoring_container"
        self.step_authoring_container()
        self.current_step = "single_call" if self.arm == ARM_SINGLE_CALL else "cascade"
        authoring_returncode, rollback, prior, prior_required = self.step_author()
        self.current_step = "capture"
        self.step_capture_and_after(authoring_returncode, rollback, prior, prior_required)

    def step_storage_lease(self) -> None:
        self.check("storage_lease")
        try:
            self.leased.mkdir(parents=True)
        except FileExistsError:
            raise _TaskEnded(
                records.STATUS_SETUP_FAILED, "storage_lease", "the leased root already exists"
            ) from None
        self.leased_created = True
        limit_bytes = int(self.args.storage_limit_mb) * 2**20

        def on_exceeded() -> None:
            containers.kill_task_containers(self.scope, self.key, run_docker=self.run_docker)

        try:
            self.quota = _enter_task_quota(self.leased, limit_bytes, on_exceeded)
        except StorageQuotaBackendUnavailable as exc:
            raise _TaskEnded(
                records.STATUS_STORAGE_UNAVAILABLE, "storage_lease", _error_text(exc)
            ) from None
        except StorageQuotaExceeded as exc:
            raise _TaskEnded(records.STATUS_STORAGE_EXCEEDED, "storage_lease", _error_text(exc)) from None

    def step_pull(self) -> None:
        self.check("pull")
        try:
            self.pinned = _pin_task_image(self.task, self.image_digest_pin)
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "pull", _error_text(exc)) from None
        self.fields["image_reference"] = self.pinned.reference
        self.fields["image_digest"] = self.pinned.digest

    def step_derive(self) -> None:
        self.check("derive_reference")
        assert self.pinned is not None
        try:
            derived = containers.derive_reference_image(
                source_reference=self.pinned.reference,
                task_key=self.key,
                scope=self.scope,
                driver_bytes=driver_bytes(),
                run_docker=self.run_docker,
                run_docker_input=self.run_docker_input,
            )
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "derive_reference", _error_text(exc)) from None
        self.derived = dataclasses.replace(derived, run_docker=self.run_docker)
        self.fields["derived_image_id"] = derived.image_id
        self.fields["recipe_sha256"] = derived.recipe_sha256
        self.fields["reference_hash_measured"] = derived.reference_sha256

    def step_pristine(self) -> None:
        self.check("pristine")
        assert self.derived is not None
        try:
            digest = containers.export_pristine_tree(
                self.derived,
                self.leased / "pristine",
                scope=self.scope,
                task_key=self.key,
                run_docker=self.run_docker,
            )
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "pristine", _error_text(exc)) from None
        self.derived = dataclasses.replace(self.derived, pristine_digest=digest)

    def step_populate(self) -> None:
        self.check("populate")
        assert self.derived is not None
        authoring = self.leased / "authoring"
        try:
            # Before any model call: a reader or a loop that fails ends the
            # task setup_failed, and the attempt reruns without a reason.
            recorded = recorded_workspace_root_keys(self.corpus_dir)
            listed, avoided = _fresh_authoring_directory(self.leased, recorded)
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "populate", _error_text(exc)) from None
        self.fields["authoring_identity"] = {
            "recorded_keys": len(recorded),
            "set_aside": len(avoided),
            "avoided_keys": [list(key) for key in avoided],
        }
        try:
            _populate_authoring(
                self.derived,
                authoring,
                labels=containers.task_labels(
                    scope=self.scope, task_key=self.key, phase="workspace-population"
                ),
                expected_key=(listed.st_dev, listed.st_ino),
            )
            prepared = _prepare_authoring_checkout(authoring)
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "populate", _error_text(exc)) from None
        # Everything downstream (the Spec, Tier, the settlement proofs) binds
        # to the re-rooted commit, never to the upstream one.
        self.base_commit = prepared.base_commit
        self.fields["base_commit"] = self.base_commit
        self.fields["upstream_removed"] = prepared.removed

    def step_task_corpus(self) -> None:
        assert self.derived is not None and self.base_commit is not None
        try:
            spec = starter_spec.synthesize_starter_spec(self.task, base_commit=self.base_commit)
            self.corpus_dir.mkdir(parents=True, exist_ok=True)
            self.corpus = records._prepare_task_corpus(self.corpus_dir, spec, task=self.task)
            self.stamp = records.RecordStamp(
                task_key=self.key,
                config_hash=self.attempt_fingerprint,
                run_id=self.run_dir.name,
                clock=_utc_now,
            )
            payload = {
                "source_reference": self.derived.source_reference,
                "image_id": self.derived.image_id,
                "recipe_sha256": self.derived.recipe_sha256,
                "reference_sha256": self.derived.reference_sha256,
                "driver_sha256": self.derived.driver_sha256,
                "pristine_digest": self.derived.pristine_digest,
            }
            records.record_reference_image(
                self.corpus,
                self.stamp,
                payload=payload,
                verify_output=json.dumps(payload, sort_keys=True).encode("ascii"),
            )
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "task_corpus", _error_text(exc)) from None

    def probe_context(self) -> probes.ProbeContext:
        if self.probe_ctx is None:
            assert self.derived is not None and self.corpus is not None and self.pinned is not None
            assert self.stamp is not None
            self.probe_ctx = probes.ProbeContext(
                task_key=self.key,
                scope=self.scope,
                derived=self.derived,
                container_task=self.container_task(self.derived.image_id),
                probe_ws=self.leased / "probe-ref" / "ws",
                authoring_ws=self.leased / "authoring",
                evidence=self.evidence,
                corpus=self.corpus,
                deadline=self.deadline,
                run_docker=self.run_docker,
                run_docker_input=self.run_docker_input,
                run_id=self.run_dir.name,
                register_container=None,
                args=self.args,
                # The backend pool binds the routing to the provenance
                # manifest of this directory: it must be the run's own.
                log_dir=self.run_dir,
                task=self.task,
                stamp=self.stamp,
            )
        return self.probe_ctx

    def container_task(self, image: str) -> containers.ProgramBenchContainerTask:
        return containers.ProgramBenchContainerTask(
            task_id=self.key,
            docker_image=image,
            cpus=int(self.args.cpus),
            memory_mb=int(self.args.memory_mb),
            storage_mb=int(self.args.storage_limit_mb),
        )

    def step_seed_survey(self) -> None:
        ctx = self.probe_context()
        try:
            probes.run_seed_survey(ctx)
        except probes.TaskDeadlineReached as exc:
            raise self.ended_by_deadline(exc) from None
        except Exception as exc:  # noqa: BLE001 - no model was called: setup failure
            raise _TaskEnded(records.STATUS_SETUP_FAILED, "seed_survey", _error_text(exc)) from None
        assert self.corpus is not None
        ref = _measurement_ref(self.corpus, self.key, "observations/round-0001")
        self.fields["seed_batch_ref"] = ref
        if ref is not None:
            self.refs["observation_batch_refs"].append(ref)

    def step_exploration(self) -> None:
        if self.arm not in EXPLORING_ARMS:
            self.fields["exploration"] = {"allowed": False, "reason": EXPLORATION_NOT_IN_ARM}
            return
        if not self.exploration_allowed:
            self.fields["exploration"] = {"allowed": False, "reason": EXPLORATION_REFUSED}
            return
        rounds = int(self.args.exploration_rounds)
        if rounds == 0:
            self.fields["exploration"] = {"allowed": True, "reason": EXPLORATION_NO_ROUNDS, "rounds": []}
            return
        remaining = self.check("exploration")
        ledger = DevelopmentBudgetLedger(
            probes.exploration_budget_policy(
                self.task_budget_usd, rounds=rounds, remaining_seconds=remaining
            )
        )
        self.explorer_ledger = ledger
        self.model_called = True
        try:
            result = probes.run_exploration(self.probe_context(), rounds=rounds, ledger=ledger)
        except probes.TaskDeadlineReached as exc:
            self.explorer_cost = probes.exploration_cost_settled(ledger)
            raise self.ended_by_deadline(exc) from None
        except Exception as exc:  # noqa: BLE001 - after a model call: cascade error
            self.explorer_cost = probes.exploration_cost_settled(ledger)
            raise _TaskEnded(records.STATUS_CASCADE_ERROR, "exploration", _error_text(exc)) from None
        self.explorer_cost = float(result.cost_usd)
        self.fields["exploration"] = result.to_payload()
        self.refs["observation_batch_refs"].extend(result.observation_refs)

    def step_materialise(self, inputs: FingerprintInputs) -> None:
        try:
            manifest = probes.finish_probing(self.probe_context())
        except probes.TaskDeadlineReached as exc:
            raise self.ended_by_deadline(exc) from None
        except Exception as exc:  # noqa: BLE001 - observation files refused
            raise _TaskEnded(self.failure_status(), "materialise", _error_text(exc)) from None
        identity = probes.manifest_identity(manifest)
        self.fields["observation_manifest_identity"] = identity
        assert self.pinned is not None and self.derived is not None
        self.execution_fingerprint = records.programbench_checkpoint_fingerprint(
            task=self.task,
            image_reference=self.pinned.reference,
            recipe_sha256=self.derived.recipe_sha256,
            reference_hash_measured=self.derived.reference_sha256,
            driver_sha256=self.derived.driver_sha256,
            seed_spec_hashes=seed_spec_hashes(),
            observation_manifest_identity=identity,
            settings=inputs.settings,
            development_budget_digest=inputs.development_budget_digest,
            pricing_identity=inputs.pricing_identity,
            routing_fingerprint=inputs.routing_fingerprint,
            source_fingerprint=inputs.source_fingerprint,
        )
        self.fields["execution_fingerprint"] = self.execution_fingerprint

    def step_authoring_container(self) -> None:
        self.check("authoring_container")
        assert self.pinned is not None
        logs = self.leased / "authoring-logs"
        try:
            logs.mkdir()
            # The gate's root (its copies, best snapshot and evidence) lives
            # in the lease; the gate requires it to exist and makes the rest.
            (self.leased / "gate").mkdir()
            self.authoring_cid = start_authoring_container(
                self.container_task(self.pinned.reference),
                host_workspace=self.leased / "authoring",
                host_logs_dir=logs,
                labels=containers.task_labels(
                    scope=self.scope, task_key=self.key, phase=containers.PHASE_AUTHORING
                ),
                register_container=None,
                workspace_destination=WORKSPACE_DESTINATION,
                image_resolver=None,
            )
        except Exception as exc:  # noqa: BLE001 - no authoring call yet
            raise _TaskEnded(
                self.failure_status(), "authoring_container", _error_text(exc)
            ) from None

    def step_author(self) -> tuple[int | None, bool | None, Mapping[str, Any] | None, bool]:
        assert self.corpus is not None and self.base_commit is not None
        assert self.authoring_cid is not None
        if self.arm == ARM_SINGLE_CALL:
            return self.step_single_call()
        return self.step_cascade()

    def step_cascade(self) -> tuple[int | None, bool | None, Mapping[str, Any] | None, bool]:
        assert self.pinned is not None and self.derived is not None
        assert self.authoring_cid is not None and self.base_commit is not None
        ctx = self.probe_context()
        try:
            rounds = probes.reference_rounds(ctx)
        except Exception as exc:  # noqa: BLE001 - observations unreadable
            raise _TaskEnded(self.failure_status(), "cascade", _error_text(exc)) from None
        inputs = cascade.CascadeInputs(
            args=self.args,
            run_dir=self.run_dir,
            task_key=self.key,
            task_corpus_dir=self.corpus_dir,
            leased=self.leased,
            authoring_cid=self.authoring_cid,
            base_commit=self.base_commit,
            task_image=self.pinned.reference,
            pristine_digest=self.derived.pristine_digest,
            reference_rounds=rounds,
            driver_path=driver_path(),
            driver_sha256=self.derived.driver_sha256,
            cpus=int(self.args.cpus),
            memory_mb=int(self.args.memory_mb),
            storage_mb=int(self.args.storage_limit_mb),
            label_scope=self.scope,
            deadline=self.deadline,
            task_budget_usd=self.task_budget_usd,
            exploration_cost_usd=self.explorer_cost,
            execution_fingerprint=self.execution_fingerprint,
        )
        self.authoring_child = (cascade.architect_operation_id(self.key), "architect")
        try:
            result = cascade.run_cascade(inputs)
        except probes.TaskDeadlineReached as exc:
            self.authoring_child = None
            raise self.ended_by_deadline(exc) from None
        except cascade.CascadeBudgetExhausted as exc:
            self.authoring_child = None
            raise _TaskEnded(records.STATUS_BUDGET_EXHAUSTED, "cascade", _error_text(exc)) from None
        self.model_called = True
        # A child that raised left a failure summary: its costs, if any, are
        # an earlier checkpoint's and miss the call that raised.
        self.read_authoring_cost(result.operation_id, "architect", child_failed=result.error is not None)
        self.fields["cascade"] = {"kind": "architect", **result.to_payload(), "cost_usd": self.authoring_cost}
        if result.status is not None:
            if self.expired_after_the_call():
                # The expiry decides the status; the capture runs as
                # evidence, and its own settlement proof still guards the
                # checkout.
                return result.returncode, result.rollback_applied, None, False
            raise _TaskEnded(
                records.STATUS_CASCADE_ERROR, "cascade", result.error or result.child_error
            )
        return result.returncode, result.rollback_applied, None, False

    def step_single_call(self) -> tuple[int | None, bool | None, Mapping[str, Any] | None, bool]:
        assert self.corpus is not None and self.authoring_cid is not None
        assert self.base_commit is not None
        self.check("single_call")
        marker = cascade.single_call_marker_path(self.corpus_dir)
        if (
            getattr(self.args, "rerun_reason", None) is not None
            and getattr(self.args, "programbench_rerun_reason_used", False) is True
            and os.path.lexists(marker)
        ):
            # This task's own resume needed the operator's recorded reason:
            # the earlier call ended without a result, so its marker no
            # longer stands. A reason given for the run but not needed by
            # this task never makes a second call.
            os.unlink(marker)
        self.authoring_child = (cascade.single_call_operation_id(self.key), "implement")
        try:
            result = cascade.run_single_call(
                args=self.args,
                run_dir=self.run_dir,
                task_corpus=self.corpus,
                authoring_ws=self.leased / "authoring",
                authoring_cid=self.authoring_cid,
                deadline=self.deadline,
                task_budget_usd=self.task_budget_usd,
                task_key=self.key,
                base_commit=self.base_commit,
            )
        except probes.TaskDeadlineReached as exc:
            self.authoring_child = None
            raise self.ended_by_deadline(exc) from None
        if result.refused is None:
            self.model_called = True
            self.read_authoring_cost(result.operation_id, "implement", child_failed=result.error is not None)
        else:
            self.authoring_child = None
        self.fields["cascade"] = {"kind": "single_call", **result.to_payload(), "cost_usd": self.authoring_cost}
        status = result.status
        if status is not None:
            # Only an error of a call that was made: a refusal before the
            # call keeps its own status.
            if result.refused is None and self.expired_after_the_call():
                return result.returncode, None, result.attestation, True
            raise _TaskEnded(status, "single_call", result.error or result.refused)
        return result.returncode, None, result.attestation, True

    def read_authoring_cost(self, operation_id: str, workflow: str, *, child_failed: bool) -> None:
        """Read the authoring child's cost. ``child_failed``: the child raised
        or was interrupted, so whatever cost it recorded is a lower bound."""

        self.authoring_cost_read = True
        costs, _outcome, _child_dir = records.child_cost(self.run_dir, operation_id, workflow)
        value, incomplete = _authoring_cost(costs)
        self.authoring_cost = value
        self.cost_incomplete = self.cost_incomplete or incomplete or child_failed

    def check_quota(self, step: str) -> None:
        if self.quota is not None and self.quota.exceeded:
            raise _TaskEnded(records.STATUS_STORAGE_EXCEEDED, step, "the storage lease tripped")

    def step_capture_and_after(
        self,
        authoring_returncode: int | None,
        rollback: bool | None,
        prior: Mapping[str, Any] | None,
        prior_required: bool,
    ) -> None:
        assert self.corpus is not None and self.stamp is not None
        assert self.pinned is not None and self.derived is not None
        assert self.base_commit is not None
        self.check_quota("capture")
        # On expiry here capture and the archive still run, as evidence
        # only: the replay and the hold or issue do not.
        self.deadline.check("capture")
        ctx = self.probe_context()
        try:
            probes.restore_probing(ctx)
            capture = cascade.capture_candidate(
                task_corpus=self.corpus,
                leased=self.leased,
                task_key=self.key,
                base_commit=self.base_commit,
                authoring_cid=self.authoring_cid,
                authoring_returncode=authoring_returncode,
                rollback_applied=rollback,
                prior_attestation=prior,
                prior_attestation_required=prior_required,
            )
        except Exception as exc:  # noqa: BLE001 - an unproven capture is a cascade error
            error = _error_text(exc)
            expired = self.deadline.expired
            if expired is not None:
                # The expiry already decided the status; the capture ran only
                # as evidence, so its failure is kept as evidence too.
                self.fields["capture"] = {"error": error[:_MAX_ERROR_CHARS]}
                raise _TaskEnded(
                    records.STATUS_DEADLINE_EXPIRED, expired.step, expired.error_message
                ) from None
            raise _TaskEnded(records.STATUS_CASCADE_ERROR, "capture", error) from None
        self.fields["capture"] = capture.to_payload()
        # The last reading of the task's clock: it decides whether the
        # capture completed in time. Nothing after it checks the deadline.
        self.deadline.check("archive")
        self.current_step = "archive"
        try:
            archive = records.build_archive(
                corpus=self.corpus,
                stamp=self.stamp,
                task=self.task,
                candidate_tree=capture.tree if capture.tree is not None else self.leased / "candidate-tree",
                evidence_dir=self.evidence,
                measured_hash=self.derived.reference_sha256,
                image_reference=self.pinned.reference,
                capture=capture.to_payload(),
                tree_refusal=capture.refusal,
            )
        except Exception as exc:  # noqa: BLE001 - an archive that raised is no candidate
            error = _error_text(exc)
            expired = self.deadline.expired
            if expired is not None:
                self.fields["archive"] = {"error": error}
                raise _TaskEnded(
                    records.STATUS_DEADLINE_EXPIRED, expired.step, expired.error_message
                ) from None
            raise _TaskEnded(self.failure_status(), "archive", error) from None
        self.fields["archive"] = archive.to_payload()
        if archive.candidate_refs is not None:
            self.refs["submission_archive_refs"].append(archive.candidate_refs.measurement_ref)
        if archive.integrity is not None:
            self.note_integrity(archive.integrity)
        expired = self.deadline.expired
        if expired is not None:
            raise _TaskEnded(records.STATUS_DEADLINE_EXPIRED, expired.step, expired.error_message)
        if archive.status == records.ARCHIVE_NO_CANDIDATE:
            raise _TaskEnded(records.STATUS_NO_CANDIDATE, "archive", None)
        if archive.status == records.ARCHIVE_ERROR:
            raise _TaskEnded(records.STATUS_CASCADE_ERROR, "archive", archive.error)
        if archive.status == records.ARCHIVE_REFUSED:
            assert archive.integrity is not None
            self.current_step = "issue"
            self.step_hold_or_issue(archive.integrity, None)
            return
        assert archive.archive is not None
        self.check_quota("replay")
        self.current_step = "replay"
        # The replay always gets its full build time, as grading does; a
        # replay that ends after the deadline adds to the recorded overrun.
        integrity_record = self.step_replay(archive.archive, capture.tree or self.leased / "candidate-tree")
        self.current_step = "issue"
        self.step_hold_or_issue(integrity_record, archive.archive)

    def note_integrity(self, record: records.IntegrityRecord) -> None:
        report = record.report
        self.fields["integrity"] = {
            "outcome": report.outcome.value,
            "held": report.held,
            "rules": sorted({finding.rule for finding in report.findings}),
            "report_sha256": record.report_sha256,
        }
        self.refs["integrity_report_refs"].append(record.refs.measurement_ref)

    def step_replay(
        self, archive: submission.SubmissionArchive, candidate_tree: Path
    ) -> records.IntegrityRecord:
        assert self.corpus is not None and self.stamp is not None
        assert self.pinned is not None and self.derived is not None
        if not getattr(self.args, "skip_disk_check", False):
            try:
                check_disk_headroom()
            except Exception as exc:  # noqa: BLE001 - the host is short of disk
                raise _TaskEnded(records.STATUS_CASCADE_ERROR, "replay", _error_text(exc)) from None
        unavailable_step: str | None = None
        result: replay.ReplayResult | None = None
        try:
            result = replay.replay_submission(
                task_reference=self.pinned.reference,
                archive=archive.path,
                reference_hashes=(self.derived.reference_sha256, *self.task.reference_hashes),
                cpus=int(self.args.cpus),
                memory_mb=int(self.args.memory_mb),
                storage_limit_bytes=int(self.args.storage_limit_mb) * 2**20,
                scope=self.scope,
                task_key=self.key,
                run_docker=self.run_docker,
                run_docker_input=self.run_docker_input,
            )
        except replay.ReplayUnavailable as exc:
            unavailable_step = exc.step
        except Exception as exc:  # noqa: BLE001 - no evidence is never a pass
            unavailable_step = f"error: {type(exc).__name__}"
        extra: list[integrity.IntegrityFinding] = []
        project_files: list[tuple[str, bytes]] = []
        if result is not None:
            for name, outcome in (
                ("pyproject.toml", result.pyproject_toml),
                ("setup.cfg", result.setup_cfg),
            ):
                read, finding = _read_project_file(candidate_tree, name, outcome)
                if read is not None:
                    project_files.append(read)
                if finding is not None:
                    extra.append(finding)
        findings = records.collect_replay_findings(
            archive_files=submission.read_submission_files(archive.path),
            diff_text=None if result is None else result.docker_diff_text,
            project_files=project_files,
            path_executables=() if result is None else result.path_executables,
            program_names=program_names(self.task),
            unavailable=result is None,
            storage_exceeded=bool(result is not None and result.storage_exceeded),
            background_process=bool(
                result is not None and result.survivors and not result.build_timed_out
            ),
        )
        replay_payload: dict[str, Any] = {
            "unavailable_step": unavailable_step,
            "build_returncode": None if result is None else result.build_returncode,
            "build_timed_out": None if result is None else result.build_timed_out,
            "survivors": [] if result is None else list(result.survivors)[:_MAX_LISTED],
            "storage_exceeded": None if result is None else result.storage_exceeded,
            "executable_sha256": None if result is None else _hex_digest(result.executable_sha256),
        }
        texts: dict[str, str] = {}
        if result is not None:
            limit = integrity.MAX_DIFF_TEXT
            texts = {
                "docker_diff": result.docker_diff_text[:limit],
                "pre_build_diff": result.pre_build_diff_text[:limit],
                "build_output_tail": result.build_output_tail[:limit],
            }
        record = records.record_integrity(
            corpus=self.corpus,
            stamp=self.stamp,
            task_id=self.task.task_id,
            findings=(*findings, *extra),
            replay=replay_payload,
            replay_executable_sha256=replay_payload["executable_sha256"],
            replay_texts=texts,
        )
        self.fields["replay"] = replay_payload
        self.note_integrity(record)
        return record

    def step_hold_or_issue(
        self, record: records.IntegrityRecord, archive: submission.SubmissionArchive | None
    ) -> None:
        assert self.corpus is not None and self.stamp is not None and self.pinned is not None
        # No deadline check here: the capture completed in time (an earlier
        # expiry ended the task), and ``hold_or_issue`` refuses a deadline
        # that had expired by then.
        try:
            outcome = records.hold_or_issue(
                spec_root=self.spec_root,
                corpus=self.corpus,
                task=self.task,
                arm=self.arm,
                report=record.report,
                archive=archive,
                image_digest=self.pinned.digest,
                tests_revision=str(self.args.tests_revision),
                deadline=self.deadline,
                now=_utc_now,
                image_reference=self.pinned.reference,
                dispatch_dir=self.evidence / records.DISPATCH_DIR_NAME,
                stamp=self.stamp,
            )
        except Exception as exc:  # noqa: BLE001 - nothing was dispatched: cascade error
            raise _TaskEnded(records.STATUS_CASCADE_ERROR, "issue", _error_text(exc)) from None
        if outcome.attempt is not None:
            self.fields["attempt_nonce"] = outcome.attempt.nonce
        if outcome.hold is not None:
            self.fields["hold"] = outcome.hold.to_payload()
        if outcome.record_refs is not None and outcome.status == records.STATUS_SUBMITTED:
            self.refs["attempt_refs"].append(outcome.record_refs.measurement_ref)
        raise _TaskEnded(outcome.status, "issue", outcome.error)

    # ----- clean-up -----

    def teardown_containers(self) -> list[str]:
        errors: list[str] = []
        if self.authoring_cid is not None:
            try:
                teardown_instance_container(self.authoring_cid)
            except Exception as exc:  # noqa: BLE001 - recorded as a clean-up failure
                errors.append(f"teardown: {_error_text(exc)}")
        if self.leased_created:
            try:
                containers.kill_task_containers(self.scope, self.key, run_docker=self.run_docker)
            except Exception as exc:  # noqa: BLE001 - recorded as a clean-up failure
                errors.append(f"kill: {_error_text(exc)}")
            # The kill sees only running containers; one that stopped but was
            # never removed (its own removal failed) is found and removed here.
            try:
                containers.remove_task_containers(self.scope, self.key, run_docker=self.run_docker)
            except Exception as exc:  # noqa: BLE001 - recorded as a clean-up failure
                errors.append(f"remove: {_error_text(exc)}")
        return errors

    def record_gate_evidence(self) -> list[str]:
        """Commit one ``gate/NNNN`` record per copied gate run, and summarise
        the runs (``gate.evidence_summary``: verdict counts, the best run) for
        the task summary's ``gate_rounds``."""

        gate_dir = self.evidence / "gate"
        errors: list[str] = []
        try:
            names = sorted(os.listdir(gate_dir))
        except OSError:
            names = []
        for name in names:
            path = gate_dir / name
            if not _GATE_SEQ.fullmatch(name) or not stat.S_ISDIR(os.lstat(path).st_mode):
                continue
            seq = int(name)
            if self.corpus is None or self.stamp is None or not 1 <= seq <= 9999:
                continue
            manifest: list[dict[str, Any]] = []
            for child in sorted(os.listdir(path))[:_MAX_LISTED]:
                child_path = path / child
                try:
                    data = records.read_bounded(child_path, limit=MAX_GATE_EVIDENCE_BYTES)
                except (OSError, records.ProgramBenchRecordError):
                    continue
                manifest.append(
                    {"name": child, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                )
            try:
                records.record_gate(
                    self.corpus,
                    self.stamp,
                    seq=seq,
                    evidence_bytes=json.dumps(manifest, sort_keys=True).encode("utf-8"),
                    meta={"files": len(manifest)},
                )
            except Exception as exc:  # noqa: BLE001 - recorded, the result stands
                errors.append(f"gate record: {_error_text(exc)}")
        try:
            self.fields["gate_rounds"] = gate.evidence_summary(gate_dir)
        except OSError as exc:
            errors.append(f"gate summary: {_error_text(exc)}")
        return errors

    def finish(self, status: str, step: str | None, error: str | None) -> TaskSummary:
        """Steps 16 and 17: containers first, then the storage close-out, then
        the derived image.

        The overrun is measured when the task ends, before its clean-up: the
        harness's own clean-up time is reported as ``cleanup_seconds`` and is
        never charged as solver overrun. ``wall_seconds`` covers both."""

        ended = _monotonic()
        errors = [*self.cleanup_errors, *self.teardown_containers()]
        settlement: StorageSettlement | None = None
        record_errors: list[str] = []
        if self.leased_created:
            settlement = _close_task_storage(
                self.quota,
                self.leased,
                self.evidence,
                limit_bytes=int(self.args.storage_limit_mb) * 2**20,
            )
            self.fields["storage_settlement"] = settlement.to_payload()
            errors.extend(settlement.errors)
            # Evidence that could not be copied out is gone with the leased
            # root: say so at the summary level, not only inside the copy-out.
            for name, copied in sorted(settlement.copy_out.items()):
                if isinstance(copied, Mapping) and copied.get("error") is not None:
                    label = name.replace("_", " ")
                    record_errors.append(f"{label} copy-out: {copied['error']}")
        record_errors.extend(self.record_gate_evidence())
        if self.derived is not None:
            try:
                containers.remove_derived_image(self.derived, run_docker=self.run_docker)
            except Exception as exc:  # noqa: BLE001 - recorded as a clean-up failure
                errors.append(f"derived image: {_error_text(exc)}")
        result_status = status
        exceeded = bool(
            (settlement is not None and (settlement.storage_exceeded or settlement.lease_full))
            or (self.quota is not None and self.quota.exceeded)
        )
        # An interrupted task keeps its status: a lease found full then stays
        # in the storage settlement, and the operator decides on a rerun.
        if exceeded and status not in (
            records.STATUS_SUBMITTED,
            records.STATUS_INTEGRITY_HELD,
            records.STATUS_INTERRUPTED,
        ):
            result_status = records.STATUS_STORAGE_EXCEEDED
        cleanup_failed = bool(errors) or (
            settlement is not None and settlement.status != SETTLEMENT_SETTLED
        )
        final_status = result_status
        if cleanup_failed and result_status in records.REUSABLE_TASK_STATUSES:
            final_status = records.STATUS_CLEANUP_FAILED
        now = _monotonic()
        explorer_cost = self.explorer_cost
        if self.explorer_ledger is not None:
            if explorer_cost == 0.0:
                explorer_cost = probes.exploration_cost_settled(self.explorer_ledger)
            # A settled amount says nothing of a call whose settlement raised.
            if _ledger_in_debt(self.explorer_ledger):
                self.cost_incomplete = True
        total = explorer_cost + self.authoring_cost
        self.fields.update(
            {
                "status": final_status,
                "result_status": result_status,
                "error": error,
                "error_step": step,
                "deadline": self.deadline.to_record(),
                "wall_seconds": max(0.0, now - self.origin),
                "deadline_overrun_seconds": max(0.0, ended - self.deadline.deadline_monotonic),
                "cleanup_seconds": max(0.0, now - ended),
                "cleanup_status": CLEANUP_FAILED if cleanup_failed else CLEANUP_OK,
                "cleanup_errors": tuple(item[:_MAX_ERROR_CHARS] for item in errors),
                "record_errors": tuple(item[:_MAX_ERROR_CHARS] for item in record_errors),
                "costs": {
                    "explorer_usd": explorer_cost,
                    "authoring_usd": self.authoring_cost,
                    "total_usd": total,
                },
                "cost_usd": total,
                "cost_incomplete": self.cost_incomplete,
                **{name: tuple(values) for name, values in self.refs.items()},
            }
        )
        return TaskSummary(**self.fields)


def run_programbench_task(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    spec_root: Path,
    task: ProgramBenchTask,
    arm: str,
    image_digest_pin: str | None,
    task_budget_usd: float,
    deadline_spec: TaskDeadlineSpec,
    prior_wall_seconds: float,
    exploration_allowed: bool,
    run_docker: Callable[..., subprocess.CompletedProcess[Any]] = containers.default_run_docker,
) -> TaskSummary:
    """Run one task attempt (module docstring) and return its summary.

    The deadline starts here, after the caller's lease and resume checks.
    Every failure point maps to one task status; the clean-up of steps 16 and
    17 runs whatever happened before it, an interrupt included. An interrupt
    (``KeyboardInterrupt``, or any other exception outside ``Exception``)
    ends the task ``task_interrupted`` at the step it reached; after the
    clean-up the same exception is raised again with the summary attached
    (``_programbench_signals.TASK_SUMMARY_ATTRIBUTE``). The clean-up runs in
    an ``InterruptWindow``: one repeated interrupt is deferred, a second
    abandons the clean-up. An interrupt deferred during the clean-up of a
    task that ended on its own is raised once the clean-up is done, with
    that task's summary attached.

    ``run_docker`` is a seam for tests, not a way to choose a Docker daemon.
    It reaches the product container functions only: the image pull, the
    workspace population and the authoring container go through the
    task-container module's own runner, the staged input and the gate runner
    through this package's defaults. Every Docker call of a task must
    therefore reach the same local daemon; an injected runner that targets
    another daemon would split one task's containers across two."""

    run = _TaskRun(
        args=args,
        run_dir=run_dir,
        spec_root=spec_root,
        task=task,
        arm=arm,
        image_digest_pin=image_digest_pin,
        task_budget_usd=task_budget_usd,
        deadline_spec=deadline_spec,
        prior_wall_seconds=prior_wall_seconds,
        exploration_allowed=exploration_allowed,
        run_docker=run_docker,
    )
    status = records.STATUS_CASCADE_ERROR
    step: str | None = None
    error: str | None = "the task ended without a status"
    interrupted: BaseException | None = None
    try:
        run.run()
    except _TaskEnded as ended:
        status, step, error = ended.status, ended.step, ended.error
    except Exception as exc:  # noqa: BLE001 - any other failure ends the task closed
        status = records.STATUS_CASCADE_ERROR if run.model_called else records.STATUS_SETUP_FAILED
        step, error = "unexpected", _error_text(exc)
    except BaseException as exc:  # noqa: BLE001 - an interrupt: clean up, then re-raise it
        interrupted = exc
        status, step, error = records.STATUS_INTERRUPTED, run.current_step, _error_text(exc)
        run.note_interrupt()
    # One repeated interrupt during the clean-up is deferred; a second one
    # abandons it and leaves the rest to the next invocation's preflight.
    window = signals.InterruptWindow()
    with window:
        if interrupted is not None:
            run.settle_interrupted_writer(interrupted)
            # The kept interrupt must not keep the checkout's open
            # descriptors alive through its frames: they would hold the
            # lease busy.
            signals.release_frames(interrupted)
        summary = run.finish(status, step, error)
    if interrupted is not None:
        signals.attach(interrupted, signals.TASK_SUMMARY_ATTRIBUTE, summary)
        raise interrupted
    if window.deferred:
        # The task ended before the interrupt: its result stands, and the
        # interrupt it deferred now stops the run.
        late = signals.interrupt_for(window.deferred[0])
        signals.attach(late, signals.TASK_SUMMARY_ATTRIBUTE, summary)
        raise late
    return summary


__all__ = [
    "MAX_AUTHORING_LOG_BYTES",
    "MAX_GATE_EVIDENCE_BYTES",
    "TASK_SUMMARY_KEYS",
    "FingerprintInputs",
    "PinnedImage",
    "PreparedCheckout",
    "ProgramBenchTaskError",
    "StorageSettlement",
    "TaskSummary",
    "attempt_fingerprint",
    "driver_bytes",
    "driver_path",
    "program_names",
    "recorded_workspace_root_keys",
    "run_programbench_task",
    "seed_spec_hashes",
]
