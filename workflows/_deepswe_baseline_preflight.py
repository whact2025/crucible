# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Provider-free development-verifier preflight for DeepSWE workspaces.

This module owns the closed parameter projection and the mutation-journal
transaction used to qualify the candidate and clean-baseline checkouts before
any model backend is constructed.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
import stat
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from assay import Spec

from crucible.common.benchmark_runtime import canonical_fingerprint, file_digest
from crucible.products.deepswe.dataset import DeepSWEInstance
from crucible.products.deepswe.dev_verify_overrides import (
    resolve_dev_verify_command,
    resolve_go_test_form,
    resolve_javascript_probe_profile,
)

if TYPE_CHECKING:
    from crucible.workflows._build_verify import BuildVerifyOutcome


DEVELOPMENT_PREFLIGHT_RESTORATION_SCHEMA = (
    "crucible.deepswe-development-preflight-restoration.v2"
)
_JOURNAL_TRANSACTION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_RESTORATION_LABELS = ("candidate", "baseline")
_WORKSPACE_RESTORATION_KEYS = frozenset({
    "label",
    "workspace",
    "workspace_device",
    "workspace_inode",
    "namespace",
    "split_namespaces",
    "initialized_gitlinks",
    "journal_transaction_id",
    "journal_family",
    "journal_state",
    "journal_cleanup_pending",
    "gate_created_paths",
})
_GATE_REWRITTEN_RESTORATION_KEYS = (
    "gate_rewritten_paths",
    "gate_rewritten_file_bytes",
)
_SPLIT_NAMESPACE_KEYS = frozenset({
    "relative",
    "namespace",
    "device",
    "inode",
})
_INITIALIZED_GITLINK_KEYS = frozenset({
    "relative",
    "device",
    "inode",
    "guard_transaction_id",
    "guard_slice_id",
})
_JOURNAL_FAMILY_MEMBER_KEYS = frozenset({
    "transaction_id",
    "parent_transaction_id",
})

# The entry check's re-play of unchanged code.  Its two plays run the same
# commit before any model write, so a one-sided disagreement on a few existing
# tests is instability, not a regression.  When both plays are valid and
# complete with equal test counts and at most ``ENTRY_REPLAY_MAX_IDS`` ids
# differ, the candidate side is played again, at most
# ``ENTRY_REPLAY_MAX_PLAYS`` times within the call's window, until every
# differing id has been seen passing there.  On a clean base red on failures
# of its own the bound counts units instead (see
# ``_replay_unchanged_candidate``).  The ids are recorded for the task's
# summary only: no later comparison or gate reads them.
ENTRY_REPLAY_MAX_IDS = 3
ENTRY_REPLAY_MAX_PLAYS = 10
# On a red clean base, a failing parent and its failing sub-tests (as the
# runner records them) count as one unit against ENTRY_REPLAY_MAX_IDS; this
# caps the raw differing ids however they group.
ENTRY_REPLAY_MAX_RAW_IDS = 10
# The one parser kind whose plays are read on their results on a red clean
# base when the supervisor ended them with its leftover-descendants verdict.
_ENTRY_LEFTOVER_PARSER_KIND = "go-json"
ENTRY_REPLAY_SCHEMA = "crucible.deepswe-entry-replay.v1"
ENTRY_REPLAY_SUMMARY_KEY = "entry_replay"
ENTRY_REPLAY_PLAYS_VALUE = "dev_verify_entry_replays"
ENTRY_REPLAY_TOLERATED_VALUE = "dev_verify_entry_replay_tolerated"
# A further re-play starts only while twice the longest play so far plus this
# margin remains of the window of the entry check's own call.
_ENTRY_REPLAY_TIME_MARGIN_S = 30.0
# The clean-base identity a re-play leaves out: without it the runner plays
# only the candidate side and never reads or writes the clean-base cache.
_CLEAN_BASE_IDENTITY_KEYS = (
    "baseline_container_id",
    "image_digest",
    "base_commit",
)

# After the entry check has finished, a jest task's clean first check lists
# the test files jest's own configuration collects on the unchanged code,
# once, from the host and outside every play (``_clean_listing_after_entry_
# check``).  The record's shape is the one the attack placement reads
# (``workflows.breach.clean_listed_test_paths``).
CLEAN_LISTING_SCHEMA = "crucible.deepswe-clean-listed-test-files.v1"
CLEAN_LISTING_SUMMARY_KEY = "clean_listed_test_files"
# The fields of a record that the attack placement reads.
CLEAN_LISTING_PLACEMENT_FIELDS = (
    "schema_version",
    "source",
    "workdir",
    "probe_profile",
    "paths",
    "path_count",
    "paths_truncated",
)
# Every reason of an absent listing whose exec left the authoring container
# or the checkout not proven usable: the task stops before planning.  Only
# the listing command's own return codes (1 to 119, and 123), a profile or
# launcher the listing does not support, an empty listing and an error before
# the exec continue without a listing.
CLEAN_LISTING_STOP_REASONS = frozenset({
    "not_started",
    "container_unusable",
    "timeout",
    "signal",
    "descendants",
    "no_docker",
    "supervisor_verdict",
    "host_error",
    "checkout_changed",
})
_CLEAN_LISTING_TIMEOUT_S = 60.0
_CLEAN_LISTING_CLEANUP_S = 5.0
_CLEAN_LISTING_MAX_PATHS = 256
_CLEAN_LISTING_MAX_BYTES = 65_536
_CLEAN_LISTING_CHECKOUT = "/app"


def _exact_nonnegative_int(value: object, *, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"development preflight {field} must be an exact integer")
    return value


def _exact_dict(value: object, *, field: str) -> dict[str, object]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"development preflight {field} must be an exact object")
    return cast(dict[str, object], value)


def _exact_list(value: object, *, field: str) -> list[object]:
    if type(value) is not list:
        raise ValueError(f"development preflight {field} must be an exact list")
    return cast(list[object], value)


def _exact_namespace_name(value: object, *, field: str) -> str:
    if (
        type(value) is not str
        or not value
        or value in {".", ".."}
        or "/" in value
        or "\x00" in value
    ):
        raise ValueError(f"development preflight {field} is invalid")
    return value


def _exact_relative_path(value: object, *, field: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise ValueError(f"development preflight {field} is invalid")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or value != path.as_posix()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"development preflight {field} is not canonical")
    return value


def _exact_canonical_workspace(value: object) -> str:
    """Validate a retained path lexically, without consulting its filesystem."""

    if type(value) is not str or not value or "\x00" in value:
        raise ValueError("development preflight workspace path is invalid")
    path = Path(value)
    components = value[1:].split("/") if value.startswith("/") else []
    if (
        not path.is_absolute()
        or not components
        or any(component in {"", ".", ".."} for component in components)
        or str(path) != value
    ):
        raise ValueError("development preflight workspace path is not canonical")
    return value


@dataclass(frozen=True)
class DevelopmentPreflightWorkspaceRestoration:
    """Exact post-rollback authority for one preflight checkout.

    ``gate_created_paths`` names what the gate run created in this checkout
    and the restoration removed again, limited to what a later slice gate
    would charge to its slice: untracked files Git does not ignore, and new
    directories inside the mutation journal's directory authority (not
    ignored, ignored below a directory that existed before the gate run, or
    added below an existing ignored directory root that holds a path the
    journal always snapshots, such as an untracked attribute-policy file).
    The entries are checkout-relative roots, sorted, none below another.  A
    new top-level directory whose whole content Git ignores, and an ignored
    file, are not recorded: a slice gate accepts them.

    ``gate_rewritten_paths`` names the tracked files and symlinks the gate
    run rewrote in this checkout with identical bytes (or symlink target),
    kind, permission bits, xattrs and a single link: sorted, unique, none in
    an initialized Git link or among the created paths.  A slice gate accepts
    such a rewrite of a recorded path after a content check, so the record
    is kept rather than removed.  Over the record's limits the listing is not
    hashed: it names every path whose metadata alone qualified, which may
    include a changed file, so that binding refuses it.
    ``gate_rewritten_file_bytes`` is the total size of the listed files
    (symlinks count nothing), and is zero when nothing is listed.

    Two effects of a gate run are restored here without being recorded,
    although a slice gate charges them: a path added below a directory that
    was already untracked before the gate run (Git lists such a directory as
    one root, however empty), and a changed, deleted, re-moded or hard-linked
    file the checkout already had, tracked or untracked.
    """

    label: str
    workspace: str
    workspace_device: int
    workspace_inode: int
    namespace: tuple[str, ...]
    split_namespaces: tuple[tuple[str, tuple[str, ...], int, int], ...]
    initialized_gitlinks: tuple[tuple[str, int, int, str, str], ...]
    journal_transaction_id: str
    journal_family: tuple[tuple[str, str | None], ...]
    gate_created_paths: tuple[str, ...]
    gate_rewritten_paths: tuple[str, ...] = ()
    gate_rewritten_file_bytes: int = 0

    def __post_init__(self) -> None:
        if type(self) is not DevelopmentPreflightWorkspaceRestoration:
            raise ValueError("development preflight workspace subclasses are invalid")
        if type(self.label) is not str or self.label not in _RESTORATION_LABELS:
            raise ValueError("development preflight workspace label is invalid")
        _exact_canonical_workspace(self.workspace)
        _exact_nonnegative_int(self.workspace_device, field="workspace device")
        _exact_nonnegative_int(self.workspace_inode, field="workspace inode")
        if type(self.namespace) is not tuple:
            raise ValueError("development preflight workspace namespace is invalid")
        for name in self.namespace:
            _exact_namespace_name(name, field="workspace namespace entry")
        if tuple(sorted(set(self.namespace))) != self.namespace:
            raise ValueError("development preflight workspace namespace is not canonical")
        if type(self.split_namespaces) is not tuple:
            raise ValueError("development preflight split namespaces are invalid")
        split_paths: list[str] = []
        for split_item in self.split_namespaces:
            if type(split_item) is not tuple or len(split_item) != 4:
                raise ValueError("development preflight split namespace is invalid")
            relative, namespace, device, inode = split_item
            relative = _exact_relative_path(
                relative,
                field="split namespace path",
            )
            if type(namespace) is not tuple:
                raise ValueError("development preflight split namespace is invalid")
            for name in namespace:
                _exact_namespace_name(name, field="split namespace entry")
            if tuple(sorted(set(namespace))) != namespace:
                raise ValueError("development preflight split namespace is not canonical")
            _exact_nonnegative_int(device, field="split namespace device")
            _exact_nonnegative_int(inode, field="split namespace inode")
            split_paths.append(relative)
        if (
            tuple(split_paths) != tuple(sorted(split_paths))
            or len(split_paths) != len(set(split_paths))
        ):
            raise ValueError("development preflight split paths are not canonical")
        if type(self.initialized_gitlinks) is not tuple:
            raise ValueError("development preflight Git-link authority is invalid")
        gitlink_paths: list[str] = []
        gitlink_guard_ids: dict[str, str] = {}
        gitlink_guard_slices: dict[str, str] = {}
        for gitlink_item in self.initialized_gitlinks:
            if type(gitlink_item) is not tuple or len(gitlink_item) != 5:
                raise ValueError("development preflight Git-link path is invalid")
            relative, device, inode, guard_transaction_id, guard_slice_id = (
                gitlink_item
            )
            relative = _exact_relative_path(relative, field="Git-link path")
            _exact_nonnegative_int(device, field="Git-link device")
            _exact_nonnegative_int(inode, field="Git-link inode")
            if (
                type(guard_transaction_id) is not str
                or _JOURNAL_TRANSACTION_ID_RE.fullmatch(guard_transaction_id)
                is None
                or type(guard_slice_id) is not str
                or not guard_slice_id
                or "\x00" in guard_slice_id
            ):
                raise ValueError(
                    "development preflight Git-link journal binding is invalid"
                )
            gitlink_paths.append(relative)
            gitlink_guard_ids[relative] = guard_transaction_id
            gitlink_guard_slices[relative] = guard_slice_id
        if (
            tuple(gitlink_paths) != tuple(sorted(gitlink_paths))
            or len(gitlink_paths) != len(set(gitlink_paths))
            or any(
                split_path == gitlink_path
                or split_path.startswith(gitlink_path + "/")
                for split_path in split_paths
                for gitlink_path in gitlink_paths
            )
        ):
            raise ValueError("development preflight Git-link paths are not canonical")
        nested_namespaces = {
            relative: namespace
            for relative, namespace, _device, _inode in self.split_namespaces
        }
        for relative in (*split_paths, *gitlink_paths):
            parts = PurePosixPath(relative).parts
            for offset, name in enumerate(parts):
                parent = "/".join(parts[:offset])
                if any(
                    parent == gitlink_path
                    or parent.startswith(gitlink_path + "/")
                    for gitlink_path in gitlink_paths
                ):
                    continue
                parent_namespace = (
                    self.namespace
                    if not parent
                    else nested_namespaces.get(parent)
                )
                if parent_namespace is None or name not in parent_namespace:
                    raise ValueError(
                        "development preflight nested path is outside its "
                        "recorded parent namespace"
                    )
        if type(self.gate_created_paths) is not tuple:
            raise ValueError("development preflight gate-created paths are invalid")
        for created in self.gate_created_paths:
            _exact_relative_path(created, field="gate-created path")
        gate_created = frozenset(self.gate_created_paths)
        if tuple(sorted(gate_created)) != self.gate_created_paths or any(
            parent.as_posix() in gate_created
            for created in self.gate_created_paths
            for parent in PurePosixPath(created).parents
        ):
            raise ValueError(
                "development preflight gate-created paths are not canonical"
            )
        for created in self.gate_created_paths:
            if any(
                created == gitlink_path
                or created.startswith(gitlink_path + "/")
                for gitlink_path in gitlink_paths
            ):
                raise ValueError(
                    "development preflight gate-created path lies in an "
                    "initialized Git link"
                )
            # The recorded namespaces are the names that existed before the
            # gate ran, so none of them can be one the gate run created.
            parent, _separator, name = created.rpartition("/")
            parent_namespace = (
                self.namespace if not parent else nested_namespaces.get(parent)
            )
            if parent_namespace is not None and name in parent_namespace:
                raise ValueError(
                    "development preflight gate-created path existed before "
                    "the gate run"
                )
        if type(self.gate_rewritten_paths) is not tuple:
            raise ValueError("development preflight gate-rewritten paths are invalid")
        for rewritten in self.gate_rewritten_paths:
            _exact_relative_path(rewritten, field="gate-rewritten path")
        if tuple(sorted(set(self.gate_rewritten_paths))) != (
            self.gate_rewritten_paths
        ):
            raise ValueError(
                "development preflight gate-rewritten paths are not canonical"
            )
        for rewritten in self.gate_rewritten_paths:
            if any(
                rewritten == gitlink_path
                or rewritten.startswith(gitlink_path + "/")
                for gitlink_path in gitlink_paths
            ):
                raise ValueError(
                    "development preflight gate-rewritten path lies in an "
                    "initialized Git link"
                )
        if gate_created.intersection(self.gate_rewritten_paths):
            # A path the run created did not exist before it, so it cannot
            # also be one it rewrote.
            raise ValueError(
                "development preflight gate-rewritten path was also created"
            )
        if (
            type(self.gate_rewritten_file_bytes) is not int
            or self.gate_rewritten_file_bytes < 0
            or (
                not self.gate_rewritten_paths
                and self.gate_rewritten_file_bytes != 0
            )
        ):
            raise ValueError(
                "development preflight gate-rewritten file bytes are invalid"
            )
        identities = [
            (self.workspace_device, self.workspace_inode),
            *(
                (device, inode)
                for _relative, _namespace, device, inode in self.split_namespaces
            ),
            *(
                (device, inode)
                for _relative, device, inode, _transaction, _slice in (
                    self.initialized_gitlinks
                )
            ),
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("development preflight workspace identities overlap")
        if (
            type(self.journal_transaction_id) is not str
            or _JOURNAL_TRANSACTION_ID_RE.fullmatch(
                self.journal_transaction_id
            ) is None
        ):
            raise ValueError("development preflight journal transaction is invalid")
        if type(self.journal_family) is not tuple or not self.journal_family:
            raise ValueError("development preflight journal family is invalid")
        family_ids: list[str] = []
        family_parents: dict[str, str | None] = {}
        for family_item in self.journal_family:
            if type(family_item) is not tuple or len(family_item) != 2:
                raise ValueError("development preflight journal family is invalid")
            transaction_id, parent_transaction_id = family_item
            if (
                type(transaction_id) is not str
                or _JOURNAL_TRANSACTION_ID_RE.fullmatch(transaction_id) is None
                or (
                    parent_transaction_id is not None
                    and (
                        type(parent_transaction_id) is not str
                        or _JOURNAL_TRANSACTION_ID_RE.fullmatch(
                            parent_transaction_id
                        ) is None
                    )
                )
            ):
                raise ValueError("development preflight journal family is invalid")
            family_ids.append(transaction_id)
            family_parents[transaction_id] = parent_transaction_id
        if (
            len(family_ids) != len(set(family_ids))
            or set(family_parents) != set(family_ids)
            or len(family_ids) < 1 + len(self.initialized_gitlinks)
            or self.journal_transaction_id not in family_parents
            or family_parents[self.journal_transaction_id] is not None
        ):
            raise ValueError("development preflight journal family is incomplete")
        depths = {self.journal_transaction_id: 0}
        unresolved = set(family_ids).difference(depths)
        while unresolved:
            progressed = False
            for transaction_id in sorted(unresolved):
                parent_transaction_id = family_parents[transaction_id]
                if parent_transaction_id in depths:
                    depths[transaction_id] = depths[cast(str, parent_transaction_id)] + 1
                    unresolved.remove(transaction_id)
                    progressed = True
                    break
            if not progressed:
                raise ValueError(
                    "development preflight journal family is disconnected or cyclic"
                )
        expected_family_order = tuple(
            sorted(family_ids, key=lambda item: (depths[item], item))
        )
        if tuple(family_ids) != expected_family_order:
            raise ValueError("development preflight journal family is not canonical")
        if (
            len(set(gitlink_guard_ids.values())) != len(gitlink_guard_ids)
            or not set(gitlink_guard_ids.values()).issubset(family_parents)
            or self.journal_transaction_id in gitlink_guard_ids.values()
        ):
            raise ValueError(
                "development preflight Git-link journal binding is incomplete"
            )
        for relative in gitlink_paths:
            ancestors = [
                candidate
                for candidate in gitlink_paths
                if relative.startswith(candidate + "/")
            ]
            nearest = max(ancestors, key=len, default=None)
            if nearest is None:
                expected_parent = self.journal_transaction_id
                expected_slice = (
                    f"dev_verify_preflight__{self.label}::gitlink::{relative}"
                )
            else:
                expected_parent = gitlink_guard_ids[nearest]
                nested_relative = relative[len(nearest) + 1 :]
                expected_slice = (
                    f"{gitlink_guard_slices[nearest]}::gitlink::{nested_relative}"
                )
            guard_transaction_id = gitlink_guard_ids[relative]
            if (
                family_parents[guard_transaction_id] != expected_parent
                or gitlink_guard_slices[relative] != expected_slice
            ):
                raise ValueError(
                    "development preflight Git-link journal topology is invalid"
                )

    @classmethod
    def from_payload(
        cls,
        payload: object,
    ) -> "DevelopmentPreflightWorkspaceRestoration":
        """Decode one exact canonical workspace-restoration preimage."""

        if cls is not DevelopmentPreflightWorkspaceRestoration:
            raise ValueError("development preflight workspace subclasses are invalid")
        record = _exact_dict(payload, field="workspace restoration")
        # The rewrite record is carried only when non-empty, so a checkout
        # without one keeps the earlier payload byte for byte.
        optional_keys = set(record) - _WORKSPACE_RESTORATION_KEYS
        if not _WORKSPACE_RESTORATION_KEYS.issubset(record) or optional_keys not in (
            set(),
            set(_GATE_REWRITTEN_RESTORATION_KEYS),
        ):
            raise ValueError("development preflight workspace fields are invalid")
        if type(record["journal_state"]) is not str or record["journal_state"] != (
            "rolled_back"
        ):
            raise ValueError("development preflight journal state is invalid")
        if record["journal_cleanup_pending"] is not False:
            raise ValueError("development preflight journal cleanup state is invalid")

        namespace = tuple(
            _exact_namespace_name(item, field="workspace namespace entry")
            for item in _exact_list(
                record["namespace"],
                field="workspace namespace",
            )
        )
        split_namespaces: list[tuple[str, tuple[str, ...], int, int]] = []
        for raw_split in _exact_list(
            record["split_namespaces"],
            field="split namespaces",
        ):
            split = _exact_dict(raw_split, field="split namespace")
            if set(split) != _SPLIT_NAMESPACE_KEYS:
                raise ValueError("development preflight split fields are invalid")
            split_namespaces.append(
                (
                    _exact_relative_path(
                        split["relative"],
                        field="split namespace path",
                    ),
                    tuple(
                        _exact_namespace_name(
                            item,
                            field="split namespace entry",
                        )
                        for item in _exact_list(
                            split["namespace"],
                            field="split namespace entries",
                        )
                    ),
                    _exact_nonnegative_int(
                        split["device"],
                        field="split namespace device",
                    ),
                    _exact_nonnegative_int(
                        split["inode"],
                        field="split namespace inode",
                    ),
                )
            )

        initialized_gitlinks: list[tuple[str, int, int, str, str]] = []
        for raw_gitlink in _exact_list(
            record["initialized_gitlinks"],
            field="initialized Git links",
        ):
            gitlink = _exact_dict(raw_gitlink, field="initialized Git link")
            if set(gitlink) != _INITIALIZED_GITLINK_KEYS:
                raise ValueError("development preflight Git-link fields are invalid")
            initialized_gitlinks.append(
                (
                    _exact_relative_path(
                        gitlink["relative"],
                        field="Git-link path",
                    ),
                    _exact_nonnegative_int(
                        gitlink["device"],
                        field="Git-link device",
                    ),
                    _exact_nonnegative_int(
                        gitlink["inode"],
                        field="Git-link inode",
                    ),
                    cast(str, gitlink["guard_transaction_id"]),
                    cast(str, gitlink["guard_slice_id"]),
                )
            )

        journal_family: list[tuple[str, str | None]] = []
        for raw_member in _exact_list(
            record["journal_family"],
            field="journal family",
        ):
            member = _exact_dict(raw_member, field="journal family member")
            if set(member) != _JOURNAL_FAMILY_MEMBER_KEYS:
                raise ValueError("development preflight journal family fields are invalid")
            transaction_id = member["transaction_id"]
            parent_transaction_id = member["parent_transaction_id"]
            if type(transaction_id) is not str or (
                parent_transaction_id is not None
                and type(parent_transaction_id) is not str
            ):
                raise ValueError("development preflight journal family is invalid")
            journal_family.append((transaction_id, parent_transaction_id))

        gate_created_paths = tuple(
            _exact_relative_path(item, field="gate-created path")
            for item in _exact_list(
                record["gate_created_paths"],
                field="gate-created paths",
            )
        )
        gate_rewritten_paths: tuple[str, ...] = ()
        gate_rewritten_file_bytes = 0
        if "gate_rewritten_paths" in record:
            gate_rewritten_paths = tuple(
                _exact_relative_path(item, field="gate-rewritten path")
                for item in _exact_list(
                    record["gate_rewritten_paths"],
                    field="gate-rewritten paths",
                )
            )
            if not gate_rewritten_paths:
                # An empty record is carried by omitting both keys.
                raise ValueError(
                    "development preflight gate-rewritten paths are not canonical"
                )
            gate_rewritten_file_bytes = _exact_nonnegative_int(
                record["gate_rewritten_file_bytes"],
                field="gate-rewritten file bytes",
            )

        result = DevelopmentPreflightWorkspaceRestoration(
            label=cast(str, record["label"]),
            workspace=cast(str, record["workspace"]),
            workspace_device=_exact_nonnegative_int(
                record["workspace_device"],
                field="workspace device",
            ),
            workspace_inode=_exact_nonnegative_int(
                record["workspace_inode"],
                field="workspace inode",
            ),
            namespace=namespace,
            split_namespaces=tuple(split_namespaces),
            initialized_gitlinks=tuple(initialized_gitlinks),
            journal_transaction_id=cast(str, record["journal_transaction_id"]),
            journal_family=tuple(journal_family),
            gate_created_paths=gate_created_paths,
            gate_rewritten_paths=gate_rewritten_paths,
            gate_rewritten_file_bytes=gate_rewritten_file_bytes,
        )
        if result.to_payload() != record:
            raise ValueError("development preflight workspace payload is not canonical")
        return result

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "label": self.label,
            "workspace": self.workspace,
            "workspace_device": self.workspace_device,
            "workspace_inode": self.workspace_inode,
            "namespace": list(self.namespace),
            "split_namespaces": [
                {
                    "relative": relative,
                    "namespace": list(namespace),
                    "device": device,
                    "inode": inode,
                }
                for relative, namespace, device, inode in self.split_namespaces
            ],
            "initialized_gitlinks": [
                {
                    "relative": relative,
                    "device": device,
                    "inode": inode,
                    "guard_transaction_id": guard_transaction_id,
                    "guard_slice_id": guard_slice_id,
                }
                for (
                    relative,
                    device,
                    inode,
                    guard_transaction_id,
                    guard_slice_id,
                ) in self.initialized_gitlinks
            ],
            "journal_transaction_id": self.journal_transaction_id,
            "journal_family": [
                {
                    "transaction_id": transaction_id,
                    "parent_transaction_id": parent_transaction_id,
                }
                for transaction_id, parent_transaction_id in self.journal_family
            ],
            "journal_state": "rolled_back",
            "journal_cleanup_pending": False,
            "gate_created_paths": list(self.gate_created_paths),
        }
        if self.gate_rewritten_paths:
            payload["gate_rewritten_paths"] = list(self.gate_rewritten_paths)
            payload["gate_rewritten_file_bytes"] = self.gate_rewritten_file_bytes
        return payload


@dataclass(frozen=True)
class DevelopmentPreflightRestorationReceipt:
    """Typed restoration-only evidence emitted after both checkouts restore.

    This receipt does not bind the verifier result or process settlement.  A
    future executor must compose those independent authorities explicitly.
    It is emitted whatever the gate run returned or raised, and names the
    paths that run created in each checkout.
    """

    workspaces: tuple[DevelopmentPreflightWorkspaceRestoration, ...]

    def __post_init__(self) -> None:
        if type(self) is not DevelopmentPreflightRestorationReceipt:
            raise ValueError("development preflight receipt subclasses are invalid")
        if (
            type(self.workspaces) is not tuple
            or len(self.workspaces) != 2
            or any(
                type(item) is not DevelopmentPreflightWorkspaceRestoration
                for item in self.workspaces
            )
            or tuple(item.label for item in self.workspaces)
            != _RESTORATION_LABELS
            or self.workspaces[0].workspace == self.workspaces[1].workspace
            or (
                self.workspaces[0].workspace_device,
                self.workspaces[0].workspace_inode,
            )
            == (
                self.workspaces[1].workspace_device,
                self.workspaces[1].workspace_inode,
            )
            or self.workspaces[0].journal_transaction_id
            == self.workspaces[1].journal_transaction_id
        ):
            raise ValueError("development preflight receipt workspace set is invalid")
        workspace_identities = [
            identity
            for workspace in self.workspaces
            for identity in (
                (workspace.workspace_device, workspace.workspace_inode),
                *(
                    (device, inode)
                    for _relative, _namespace, device, inode in (
                        workspace.split_namespaces
                    )
                ),
                *(
                    (device, inode)
                    for _relative, device, inode, _transaction, _slice in (
                        workspace.initialized_gitlinks
                    )
                ),
            )
        ]
        family_ids = [
            transaction_id
            for workspace in self.workspaces
            for transaction_id, _parent in workspace.journal_family
        ]
        if (
            len(workspace_identities) != len(set(workspace_identities))
            or len(family_ids) != len(set(family_ids))
        ):
            raise ValueError("development preflight receipt authorities overlap")

    @classmethod
    def from_payload(cls, payload: object) -> "DevelopmentPreflightRestorationReceipt":
        """Decode an exact canonical restoration receipt preimage."""

        if cls is not DevelopmentPreflightRestorationReceipt:
            raise ValueError("development preflight receipt subclasses are invalid")
        record = _exact_dict(payload, field="restoration receipt")
        if set(record) != {"schema_version", "workspaces"}:
            raise ValueError("development preflight receipt fields are invalid")
        if (
            type(record["schema_version"]) is not str
            or record["schema_version"] != DEVELOPMENT_PREFLIGHT_RESTORATION_SCHEMA
        ):
            raise ValueError("development preflight receipt schema is invalid")
        raw_workspaces = _exact_list(
            record["workspaces"],
            field="receipt workspaces",
        )
        result = DevelopmentPreflightRestorationReceipt(
            workspaces=tuple(
                DevelopmentPreflightWorkspaceRestoration.from_payload(item)
                for item in raw_workspaces
            )
        )
        if result.to_payload() != record:
            raise ValueError("development preflight receipt payload is not canonical")
        return result

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": DEVELOPMENT_PREFLIGHT_RESTORATION_SCHEMA,
            "workspaces": [item.to_payload() for item in self.workspaces],
        }

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self.to_payload())


def build_development_preflight_parameters(
    *,
    instance: DeepSWEInstance,
    candidate_container_id: str,
    baseline_container_id: str,
    logs_dir: Path,
    max_patch_bytes: int,
) -> dict[str, Any]:
    """Project one task into the closed development-preflight parameters."""

    metadata: dict[str, Any] = {
        "container_id": candidate_container_id,
        "logs_dir": str(logs_dir),
        "language": instance.language,
        "task_id": instance.task_id,
        "ext_id": instance.ext_id,
        "max_patch_bytes": max_patch_bytes,
        "baseline_container_id": baseline_container_id,
        "image_digest": instance.docker_image,
        "base_commit": instance.base_commit_hash,
    }
    dev_verify_command = resolve_dev_verify_command(
        task_id=instance.task_id,
        repo=instance.repo,
    )
    if dev_verify_command:
        metadata["dev_verify_command"] = dev_verify_command
    return {"deepswe_metadata": metadata}


# ---- gate settings that name a path absent from the unchanged checkout ----
#
# Before the first check's first play, the paths the task's gate settings
# name (the configured command or the language default, the task's probe
# profile, the repository's Go form) are judged against the populated
# candidate checkout on the host.  Only counts leave this code: no path and
# no digest of a path is returned, recorded or logged.  The guard fails
# toward running: only a path judged absent refuses.

GATE_SETTING_PATHS_SCHEMA = "crucible.deepswe-gate-setting-paths.v1"
GATE_SETTING_PATHS_SUMMARY_KEY = "gate_setting_paths"
GATE_NAMES_ABSENT_PATH = "gate_names_absent_path"
_GATE_CHECKOUT = "/app"
# The settings module, digested as the checkpoint recipe digests it.
_GATE_SETTINGS_MODULE = (
    Path(__file__).resolve().parents[1]
    / "products" / "deepswe" / "dev_verify_overrides.py"
)
_GATE_OPERATOR_CHARS = frozenset("();<>|&")
# A word holding one of these (or whitespace) is not read: variables, globs,
# regular expressions, brace forms, assignments, lists, backquoted command
# substitutions and escaped quotes.
_GATE_UNREAD_CHARS = frozenset("$*?[]{}()|^=~<>\\,`\"'")
_GATE_PATH_SUFFIXES = (
    ".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts",
    ".rs", ".go",
)


@dataclass(frozen=True)
class CommandPaths:
    """Checkout-relative paths one command names, by the pinned rule.

    ``paths`` pairs each path with whether it is read as a folder (a ``cd``
    target or a word ending in ``/``); ``unfollowable`` counts path-like
    words the rule could not read (an unknown working directory, or a
    variable, glob, quote or other unread character in the word).
    """

    paths: tuple[tuple[str, bool], ...]
    unfollowable: int


@dataclass(frozen=True)
class GateSettingPaths:
    """What a task's gate settings name, before any model call."""

    sources: tuple[str, ...]
    command_sha256: str | None
    paths: tuple[tuple[str, bool], ...]
    undecided_reason: str | None


@dataclass(frozen=True)
class GatePathsPresence:
    """Counts of one judgement against the unchanged checkout."""

    paths_read: int
    paths_absent: int
    paths_unjudged: int


def _gate_checkout_relative(word: str) -> str | None:
    """``/app`` or ``/app/<rel>`` as a normalised relative path, else None."""

    normal = posixpath.normpath(word)
    if normal == _GATE_CHECKOUT:
        return "."
    if normal.startswith(_GATE_CHECKOUT + "/"):
        return normal[len(_GATE_CHECKOUT) + 1:]
    return None


def command_path_tokens(command: str) -> CommandPaths | None:
    """The paths a gate command names, or None for an unbalanced quote.

    The working directory is unknown until a ``cd /app`` or ``cd /app/<rel>``
    (whose folder is read); any other ``cd``, ``pushd``, ``popd``, ``-C``,
    ``--cwd`` or ``--chdir`` makes it unknown, and so does the closing
    parenthesis of a group in which it changed.  A word is read when it is
    not an operator, does not start with ``-`` or ``@``, holds no unread
    character, has no ``:`` once a ``::`` test-id suffix is cut, and holds
    a ``/`` or ends with a code suffix.  A trailing ``/...`` is removed; a path outside
    ``/app`` or one escaping the checkout through ``..`` is not read.
    """

    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        return None
    read: dict[str, bool] = {}
    unfollowable = 0
    cwd: str | None = None
    groups: list[bool] = []
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if word and set(word) <= _GATE_OPERATOR_CHARS:
            for char in word:
                if char == "(":
                    groups.append(False)
                elif char == ")" and groups and groups.pop():
                    cwd = None
            continue
        changes_cwd = word in {"cd", "pushd", "popd", "-C"} or word.startswith(
            ("--cwd", "--chdir")
        )
        if changes_cwd:
            cwd = None
            if groups:
                groups[-1] = True
            if word == "cd" and index < len(words):
                target = words[index]
                if not (target and set(target) <= _GATE_OPERATOR_CHARS):
                    index += 1
                    cwd = _gate_checkout_relative(target)
                    if cwd is not None:
                        read[cwd] = True
            continue
        # An option, or a scoped package name such as ``@scope/name``.
        if word.startswith(("-", "@")):
            continue
        name = word.split("::", 1)[0]
        if "/" not in name and not name.endswith(_GATE_PATH_SUFFIXES):
            continue
        if any(char in _GATE_UNREAD_CHARS or char.isspace() for char in name):
            unfollowable += 1
            continue
        if ":" in name:
            continue
        folder = name.endswith("/")
        if name.endswith("/..."):
            name = name[: -len("/...")] or "/"
        if name.startswith("/"):
            relative = _gate_checkout_relative(name)
        elif cwd is None:
            unfollowable += 1
            continue
        else:
            relative = posixpath.normpath(posixpath.join(cwd, name))
            if relative == ".." or relative.startswith("../"):
                relative = None
        if relative is not None:
            read[relative] = read.get(relative, False) or folder
    return CommandPaths(paths=tuple(read.items()), unfollowable=unfollowable)


def gate_setting_paths(
    metadata: Mapping[str, Any],
    *,
    task_id: str,
    repo: str,
    language: str,
) -> GateSettingPaths:
    """Gather the paths of the three sources fixed before any model call.

    1. The configured ``dev_verify_command`` (the task's own entry, else a
       repository's) or, without one, the runner's language default.  A Go
       form is read from its fields only: the checkout root and its
       excluded package folders, never its rendered text.
    2. The task's probe profile: its working directory, and its setup
       command and executable words run there.
    ``repo`` is accepted for the caller's symmetry: the Go form is found
    from the command itself.
    """

    from crucible.products.deepswe.runners import (  # noqa: PLC0415
        deepswe_dev_verify,
    )

    del repo
    raw = metadata.get("dev_verify_command")
    configured = raw.strip() if isinstance(raw, str) else ""
    normal_language = language.strip().lower()
    sources: list[str] = []
    read: dict[str, bool] = {}
    reasons: list[str] = []

    def _read(command: str) -> None:
        found = command_path_tokens(command)
        if found is None:
            reasons.append("unparsable")
            return
        if found.unfollowable:
            reasons.append("unfollowable")
        for relative, folder in found.paths:
            read[relative] = read.get(relative, False) or folder

    command: str | None
    form = resolve_go_test_form(configured) if configured else None
    if form is not None:
        sources.append("go_form")
        command = configured
        read["."] = True
        for prefix in form.exclude_packages:
            read[prefix] = True
    elif configured:
        own = (resolve_dev_verify_command(task_id=task_id) or "").strip()
        sources.append("task_entry" if configured == own else "repository_entry")
        command = configured
        _read(command)
    else:
        sources.append("language_default")
        command = (
            deepswe_dev_verify._rust_breach_command({})
            if normal_language == "rust"
            else deepswe_dev_verify._LANG_TO_COMMAND.get(normal_language)
        )
        if command is not None:
            _read(command)
    profile = resolve_javascript_probe_profile(task_id=task_id)
    if profile is not None:
        sources.append("probe_profile")
        head = f"cd {shlex.quote(profile.workdir)}"
        _read(head)
        for text in (profile.setup_command, shlex.join(profile.executable)):
            if text.strip():
                _read(f"{head} && {text}")
    return GateSettingPaths(
        sources=tuple(sources),
        command_sha256=(
            hashlib.sha256(command.encode("utf-8")).hexdigest()
            if command is not None else None
        ),
        paths=tuple(read.items()),
        undecided_reason=reasons[0] if reasons else None,
    )


def _gate_path_verdict(workspace: Path, relative: str, *, folder: bool) -> str:
    """``present``, ``absent`` or ``unjudged`` by a component-wise lstat."""

    if relative == ".":
        return "present"
    parts = relative.split("/")
    current = workspace
    mode = 0
    for position, part in enumerate(parts):
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except (FileNotFoundError, NotADirectoryError):
            return "absent"
        except OSError:
            return "unjudged"
        last = position == len(parts) - 1
        if stat.S_ISLNK(mode):
            # An intermediate link would resolve on the host, not in the
            # container; a last-component link counts as present.
            return "present" if last else "unjudged"
        if not last and not stat.S_ISDIR(mode):
            return "absent"
    return "absent" if folder and not stat.S_ISDIR(mode) else "present"


def gate_paths_presence(
    workspace: Path,
    paths: Iterable[tuple[str, bool]],
    *,
    exempt: frozenset[str] = frozenset(),
) -> GatePathsPresence:
    """Judge each read path against the unchanged checkout; counts only.

    An exempt path is never counted.  A path read as a folder that is
    present as something else counts as absent.
    """

    verdicts = [
        _gate_path_verdict(workspace, relative, folder=folder)
        for relative, folder in paths
        if relative not in exempt
    ]
    return GatePathsPresence(
        paths_read=len(verdicts),
        paths_absent=verdicts.count("absent"),
        paths_unjudged=verdicts.count("unjudged"),
    )


def gate_paths_state(
    settings: GateSettingPaths,
    presence: GatePathsPresence,
) -> tuple[str, str | None]:
    """(``refused`` | ``undecided`` | ``decided``, closed reason or None)."""

    if presence.paths_absent:
        return "refused", "absent"
    if settings.undecided_reason is not None:
        return "undecided", settings.undecided_reason
    if presence.paths_unjudged:
        return "undecided", "unjudged"
    return "decided", None


def judge_gate_setting_paths(
    parameters: Mapping[str, Any],
    *,
    task_id: str,
    repo: str,
    language: str,
    workspace: Path,
) -> dict[str, Any] | None:
    """The guard's summary record, or None when decided with nothing absent.

    The record names the settings module's file digest
    (``settings_module_sha256``), never the command's digest.  Never
    raises: any exception is recorded as ``undecided`` with the reason
    ``internal_error`` and no exception text.
    """

    record: dict[str, Any] = {
        "schema_version": GATE_SETTING_PATHS_SCHEMA,
        "state": "undecided",
        "reason": "internal_error",
        "source": [],
        "paths_read": 0,
        "paths_absent": 0,
        "paths_unjudged": 0,
        "settings_module_sha256": None,
    }
    try:
        module = file_digest(_GATE_SETTINGS_MODULE)
        record["settings_module_sha256"] = module["sha256"] if module else None
        settings = gate_setting_paths(
            parameters["deepswe_metadata"],
            task_id=task_id,
            repo=repo,
            language=language,
        )
        presence = gate_paths_presence(workspace, settings.paths)
        state, reason = gate_paths_state(settings, presence)
    except Exception:  # noqa: BLE001 - the guard fails toward running
        return record
    if state == "decided":
        return None
    record.update({
        "state": state,
        "reason": reason,
        "source": list(settings.sources),
        "paths_read": presence.paths_read,
        "paths_absent": presence.paths_absent,
        "paths_unjudged": presence.paths_unjudged,
    })
    return record


def _preflight_journal_scope(
    workspace: Path,
    *,
    gitlinks: tuple[str, ...],
) -> tuple[
    tuple[str, ...],
    tuple[tuple[str, frozenset[str], int, int], ...],
]:
    """Cover a checkout without claiming an initialized nested repository.

    ``WorkspaceMutationJournal`` automatically creates guard journals for
    initialized Git links, but its owning transaction must not declare a
    parent directory that contains one.  Image checkouts can place a gitlink
    below an otherwise ordinary top-level tree (for example,
    ``benchmarks/release_data``).  Recursively split only those ancestors and
    keep every sibling subtree in the owning transaction.
    """

    scope: list[str] = []
    split_namespaces: list[tuple[str, frozenset[str], int, int]] = []

    def _visit(relative: str = "") -> None:
        directory = workspace / relative if relative else workspace
        for child in sorted(directory.iterdir(), key=lambda item: item.name):
            rendered = child.relative_to(workspace).as_posix()
            if not relative and child.name == ".git":
                continue
            related = tuple(
                gitlink
                for gitlink in gitlinks
                if gitlink == rendered or gitlink.startswith(rendered + "/")
            )
            if not related:
                scope.append(rendered)
                continue
            if rendered in gitlinks:
                # The mutation journal creates a child guard for an
                # initialized gitlink.  It must remain outside this scope.
                continue
            if child.is_symlink() or not child.is_dir():
                raise RuntimeError(
                    "Git-link ancestor is not a real directory during "
                    f"development-verifier preflight: {rendered}"
                )
            metadata = child.lstat()
            split_namespaces.append(
                (
                    rendered,
                    frozenset(descendant.name for descendant in child.iterdir()),
                    metadata.st_dev,
                    metadata.st_ino,
                )
            )
            _visit(rendered)

    _visit()
    return tuple(scope), tuple(split_namespaces)


def _preflight_untracked_roots(worktree: Path) -> tuple[str, ...]:
    """Return every untracked leaf or collapsed untracked directory.

    Development-verifier workspaces are freshly populated from the immutable
    task image. Requiring initialized submodules to start without any untracked
    residue lets preflight safely remove every untracked artifact it creates,
    including ignored build caches, without taking an unbounded snapshot.
    """

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    raw = _mutation_journal._git(
        worktree,
        "ls-files",
        "-z",
        "--others",
        "--directory",
    )
    return _mutation_journal._dedupe_roots(
        _mutation_journal._normalize_relative(
            worktree,
            os.fsdecode(encoded).rstrip("/"),
        )
        for encoded in raw.split(b"\0")
        if encoded
    )


_PreflightGateResidue = tuple[
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
]


def _preflight_gate_residue(worktree: Path) -> _PreflightGateResidue:
    """List what the two slice-gate checks treat as untracked in a checkout.

    Returns the collapsed roots Git reports as untracked and not ignored
    (files, and directories however empty), and the collapsed ignored
    directory roots from which the mutation journal derives its directory
    authority.  Neither listing descends into a collapsed directory.

    The journal keeps an ignored directory root inside its directory
    authority when the root holds, equals or lies below a path it snapshots
    in every transaction (an attribute-policy file, or a path with an
    external filter attribute).  For those guarded ignored roots the result
    also names the roots themselves and every real directory below them,
    without following symbolic links, as the journal's directory inventory
    sees them.
    """

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    raw = _mutation_journal._git(
        worktree,
        "ls-files",
        "-z",
        "--others",
        "--exclude-standard",
        "--directory",
    )
    ignored = _mutation_journal._ignored_directory_roots(worktree)
    _transforming, external_filter_paths = (
        _mutation_journal._reject_transforming_checkout(worktree)
    )
    opaque = frozenset(
        _mutation_journal._ignored_directory_roots_outside_authority(
            worktree,
            protected_paths=(
                *_mutation_journal._attribute_policy_paths(worktree),
                *external_filter_paths,
            ),
        )
    )
    guarded_roots = frozenset(root for root in ignored if root not in opaque)
    guarded_directories: set[str] = set()
    for root in sorted(guarded_roots):
        path = worktree / root
        if path.is_symlink() or not path.is_dir():
            continue
        for current, dirs, _files in _mutation_journal._walk_complete_real_tree(
            path,
            tree_label="guarded ignored directory",
        ):
            relative = current.relative_to(worktree).as_posix()
            retained: list[str] = []
            for name in dirs:
                if (current / name).is_symlink():
                    continue
                guarded_directories.add(f"{relative}/{name}")
                retained.append(name)
            dirs[:] = retained
    return (
        frozenset(
            os.fsdecode(encoded).rstrip("/")
            for encoded in raw.split(b"\0")
            if encoded
        ),
        frozenset(ignored),
        guarded_roots,
        frozenset(guarded_directories),
    )


def _preflight_gate_created_roots(
    before: _PreflightGateResidue,
    after: _PreflightGateResidue,
    *,
    namespace: frozenset[str],
    split_namespaces: tuple[tuple[str, frozenset[str], int, int], ...],
    initialized_gitlinks: tuple[tuple[str, int, int], ...],
) -> tuple[str, ...]:
    """Name the roots a gate run created that a slice gate would charge.

    A later slice gate fails its slice for an untracked file Git reports and
    for a new directory inside the mutation journal's directory authority.
    The journal keeps an ignored directory root opaque only when it is
    disjoint from every directory that existed before: a new ignored root at
    the top level is, one below an existing directory is not.  It also keeps
    an ignored root inside its authority when the root holds a path every
    transaction snapshots, such as an untracked attribute-policy file, so a
    new directory below such a root is a changed topology too.  So the
    record is every new untracked root Git does not ignore, without the new
    top-level directories the journal treats as ignored roots, plus every
    new ignored directory root below the top level, plus the topmost new
    directory below an ignored root the journal guarded before the gate ran.

    Names that existed before the gate ran are left out where the preflight
    knows them (the top level and each split ancestor): a tracked path the
    gate run merely stopped tracking was not created by it.

    The first two listings are collapsed, so their part of the record is a
    difference of roots.  A directory that was untracked before the gate
    ran is the same one root afterwards: what the gate run added below it
    is not in the record, and a slice gate, which lists every untracked
    file, still charges it.  Below a guarded ignored root every directory
    is listed, and the topmost one the gate run added there is recorded.
    """

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    visible_before, ignored_before, guarded_before, below_guarded_before = (
        before
    )
    visible_after, ignored_after, _guarded_after, below_guarded_after = after
    created = {
        root
        for root in visible_after - visible_before
        if "/" in root or root not in ignored_after
    }
    created.update(
        root for root in ignored_after - ignored_before if "/" in root
    )
    # Only below roots the journal guarded before the gate ran: a root that
    # the gate run itself brought into the journal's authority was not one
    # a slice journal captured as guarded when its slice began.
    created.update(
        directory
        for directory in below_guarded_after - below_guarded_before
        if any(directory.startswith(root + "/") for root in guarded_before)
    )
    existing_names = {
        "": namespace,
        **{
            relative: ancestor_namespace
            for relative, ancestor_namespace, _device, _inode in split_namespaces
        },
    }

    def _created_by_gate(root: str) -> bool:
        if any(
            root == gitlink or root.startswith(gitlink + "/")
            for gitlink, _device, _inode in initialized_gitlinks
        ):
            # Residue in an initialized submodule is a restoration error.
            # While its Git link is in the index, Git does not list an
            # initialized submodule or its content in the superproject's
            # untracked listing, so this filter then guards against a
            # listing Git does not produce today.
            return False
        parent, _separator, name = root.rpartition("/")
        return name not in existing_names.get(parent, frozenset())

    return tuple(
        sorted(
            _mutation_journal._dedupe_roots(
                root for root in created if _created_by_gate(root)
            )
        )
    )


def _preflight_initialized_gitlinks(
    workspace: Path,
    *,
    gitlinks: tuple[str, ...],
) -> tuple[tuple[str, int, int], ...]:
    """Recursively bind every initialized gitlink worktree by identity."""

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    initialized: list[tuple[str, int, int]] = []

    def _visit(repository: Path, repository_gitlinks: tuple[str, ...]) -> None:
        for gitlink in repository_gitlinks:
            nested = repository / gitlink
            if not (nested / ".git").exists():
                continue
            metadata = nested.lstat()
            if nested.is_symlink() or not stat.S_ISDIR(metadata.st_mode):
                raise _mutation_journal.MutationJournalError(
                    "initialized Git submodule is missing or aliased during "
                    f"development-verifier preflight: {nested}"
                )
            relative = nested.relative_to(workspace).as_posix()
            initialized.append(
                (
                    relative,
                    metadata.st_dev,
                    metadata.st_ino,
                )
            )
            _visit(
                nested,
                tuple(_mutation_journal._gitlink_paths(nested)),
            )

    _visit(workspace, gitlinks)
    return tuple(initialized)


def _preflight_gitlink_journal_bindings(
    workspace: Path,
    *,
    initialized_gitlinks: tuple[tuple[str, int, int], ...],
    journal: Any,
) -> tuple[tuple[str, str, str], ...]:
    """Bind every initialized Git link to its exact guard transaction."""

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    expected = {relative for relative, _device, _inode in initialized_gitlinks}
    observed: dict[str, tuple[str, str]] = {}
    seen_transactions = {journal.transaction_id}

    def _visit(owner: Any) -> None:
        for child in owner._nested_journals():
            if child.transaction_id in seen_transactions:
                raise _mutation_journal.MutationJournalError(
                    "development-verifier preflight journal family repeats a "
                    "transaction"
                )
            seen_transactions.add(child.transaction_id)
            raw_cwd = child._manifest.get("cwd")
            raw_slice = child._manifest.get("slice_id")
            if type(raw_cwd) is not str or type(raw_slice) is not str:
                raise _mutation_journal.MutationJournalError(
                    "development-verifier preflight Git-link journal binding "
                    "is malformed"
                )
            child_workspace = Path(raw_cwd)
            try:
                relative = child_workspace.relative_to(workspace).as_posix()
            except ValueError:
                relative = None
            if relative in expected:
                if (
                    relative in observed
                    or child.parent_transaction_id != owner.transaction_id
                    or child._manifest.get("nested_gitlink_guard") is not True
                    or child._manifest.get("external_worktree_guard") is not False
                ):
                    raise _mutation_journal.MutationJournalError(
                        "development-verifier preflight Git-link journal binding "
                        "is ambiguous"
                    )
                observed[relative] = (child.transaction_id, raw_slice)
            _visit(child)

    _visit(journal)
    if set(observed) != expected:
        raise _mutation_journal.MutationJournalError(
            "development-verifier preflight Git-link journal binding is incomplete"
        )
    return tuple(
        (relative, *observed[relative])
        for relative in sorted(observed)
    )


def _preflight_workspace_lock_order(
    workspace: Path,
    *,
    mutation_journal: Any,
) -> tuple[int, int, str]:
    """Return the journal's canonical lock component plus an exact root tie.

    A top-level checkout and each of its initialized submodules share the
    topmost superproject lock component, but the journal still re-enters that
    component through every exact submodule worktree while creating and
    restoring guard journals.  Ordering first by the shared component and
    then by exact worktree path lets preflight hold all of those authorities
    before moving to the next independent checkout.
    """

    common = mutation_journal._workspace_authority_common_dir(workspace)
    metadata = common.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise mutation_journal.MutationJournalError(
            "development-verifier preflight lock root is not a real "
            f"directory: {common}"
        )
    component = mutation_journal._workspace_lock_order_key(
        (
            common,
            metadata.st_dev,
            metadata.st_ino,
        )
    )
    return (*component, str(workspace))


@dataclass(frozen=True)
class _EntryPlaySide:
    """What one side of an entry-check play parsed, from the runner's record."""

    returncode: int
    parser_kind: str
    tests_run: int
    non_passing: tuple[tuple[str, int], ...]
    failing: frozenset[str]
    # (failing id, its top-level parent) for each failing id the runner
    # recorded a parent for, sorted; empty when it recorded none.
    parents: tuple[tuple[str, str], ...] = ()


def _entry_parent_of(failing_id: str, parent: object) -> bool:
    """Whether ``parent`` is a go-json top-level test ``failing_id`` is under."""

    if not isinstance(parent, str) or not parent:
        return False
    package, separator, top = parent.partition("::")
    return bool(
        separator
        and package
        and package == failing_id.partition("::")[0]
        and top
        and "/" not in top
        and failing_id.startswith(parent + "/")
        and len(failing_id) > len(parent) + 1
    )


def _entry_play_side(raw: object) -> _EntryPlaySide | None:
    """Read one side; ``None`` unless it is valid, complete and exact."""

    from crucible.products.deepswe.runners.dev_verify_outcome import (  # noqa: PLC0415
        NON_PASSING_SUMMARY_KEYS,
    )

    if not isinstance(raw, dict):
        return None
    returncode = raw.get("returncode")
    parser_kind = raw.get("parser_kind")
    tests_run = raw.get("tests_run")
    summary = raw.get("summary")
    total = raw.get("failures_total")
    ids = raw.get("failing_ids")
    if (
        raw.get("structurally_valid") is not True
        or raw.get("failure_set_complete") is not True
        or type(returncode) is not int
        or returncode not in {0, 1}
        or not isinstance(parser_kind, str)
        or not parser_kind
        or type(tests_run) is not int
        or tests_run <= 0
        or not isinstance(summary, dict)
        or any(
            not isinstance(key, str) or type(value) is not int or value < 0
            for key, value in summary.items()
        )
        or type(total) is not int
        or not isinstance(ids, list)
        or any(not isinstance(item, str) or not item for item in ids)
        or len(set(ids)) != len(ids)
        or len(ids) != total
        or (returncode == 0) != (not ids)
    ):
        return None
    # The runner's optional parent of each failing id; the reader checks the
    # relation and derives none.  A malformed field refuses the side.
    raw_parents = raw.get("failing_parents")
    parents: list[tuple[str, str]] = []
    if raw_parents is not None:
        if (
            parser_kind != _ENTRY_LEFTOVER_PARSER_KIND
            or not isinstance(raw_parents, list)
            or len(raw_parents) != len(ids)
            or all(parent is None for parent in raw_parents)
        ):
            return None
        for failing_id, parent in zip(ids, raw_parents, strict=True):
            if parent is None:
                continue
            if not _entry_parent_of(failing_id, parent):
                return None
            parents.append((failing_id, parent))
    return _EntryPlaySide(
        returncode=returncode,
        parser_kind=parser_kind,
        tests_run=tests_run,
        non_passing=tuple(
            (key, summary.get(key, 0)) for key in NON_PASSING_SUMMARY_KEYS
        ),
        failing=frozenset(ids),
        parents=tuple(sorted(parents)),
    )


def _entry_play(
    result: Any,
    *,
    leftover_red: bool = False,
) -> tuple[_EntryPlaySide, _EntryPlaySide | None, object] | None:
    """Read one entry-check play: candidate side, clean-base side, mode.

    Only the bundled runner's record counts, and only for a play with no
    unavailable or incomparable flag whose process status, gate status and
    candidate parse agree.  With ``leftover_red`` a valid red parse (code 1,
    equal to the gate status) is also read when the process status is the
    supervisor's leftover-descendants verdict, which hides the foreground
    command's own exit status; only the red-base rule asks for that.
    """

    from crucible.common.runners.capabilities import (  # noqa: PLC0415
        CLEAN_PROBE_PLAY_V1,
        trusted_runner_has_capability,
    )
    from crucible.products.deepswe.runners import (  # noqa: PLC0415
        deepswe_dev_verify,
    )

    if result is None or not trusted_runner_has_capability(
        result.runner,
        CLEAN_PROBE_PLAY_V1,
    ):
        return None
    if any(
        not isinstance(key, str)
        or (
            (key.endswith("_unavailable") or key.endswith("_incomparable"))
            and value != 0.0
        )
        for key, value in result.values.items()
    ):
        return None
    try:
        payload = json.loads(result.raw_output.decode("utf-8"))
    except (AttributeError, RecursionError, UnicodeDecodeError, ValueError):
        return None
    raw = (
        payload.get(deepswe_dev_verify.CLEAN_PROBE_PLAY_KEY)
        if isinstance(payload, dict)
        else None
    )
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != deepswe_dev_verify.CLEAN_PROBE_PLAY_SCHEMA
    ):
        return None
    candidate = _entry_play_side(raw.get("candidate"))
    if candidate is None or result.returncode != candidate.returncode:
        return None
    process_returncode = raw.get("process_returncode")
    if process_returncode != candidate.returncode and not (
        leftover_red
        and candidate.returncode == 1
        and type(process_returncode) is int
        and process_returncode == deepswe_dev_verify._SUPERVISOR_LEFTOVER_RC
    ):
        return None
    baseline = None
    if raw.get("baseline") is not None:
        baseline = _entry_play_side(raw.get("baseline"))
        if baseline is None:
            return None
    return candidate, baseline, raw.get("comparison_mode")


def _entry_side_record(side: _EntryPlaySide) -> dict[str, object]:
    return {
        "result": "red" if side.failing else "green",
        "tests_run": side.tests_run,
        "failing_ids": sorted(side.failing),
    }


def _replay_unchanged_candidate(
    first: BuildVerifyOutcome,
    *,
    spec: Any,
    first_seconds: float,
    play: Callable[[float], BuildVerifyOutcome],
    reprove: Callable[[], bool],
    clock: Callable[[], float],
    started: float,
    window: float,
    record_sink: Callable[[dict[str, Any]], None] | None,
) -> BuildVerifyOutcome:
    """Re-play the unchanged candidate side after a one-sided red, or not.

    Acts only when the entry check's one call compared two valid, complete
    plays of the unchanged commit as a regression with no worsened failure:
    the candidate red on ids the clean base passed, the clean base green or
    red only on failures of its own (a green candidate against a red base
    already passes as a baseline match).  Every other outcome is returned
    unchanged.  The differing ids are the candidate's failures the clean base
    did not fail.  With equal test counts, the same parser and non-passing
    counts and at most ``ENTRY_REPLAY_MAX_IDS`` differing ids, ``play``
    re-plays the candidate side, after ``reprove`` cleaned and proved the
    checkout, until each differing id has been seen passing there and one
    re-play matched (valid, complete, the same tests run and every failing id
    a clean-base failure: on a green clean base, entirely green), so a suite
    red beyond the clean base on every play never passes; an id the clean
    base passed that turns red only in a re-play joins the differing ids.

    On a red clean base the bound counts units: a failing parent and its
    failing sub-tests, as the runner records them, are one unit, every other
    id is one, and at most ``ENTRY_REPLAY_MAX_RAW_IDS`` ids differ in all.
    Units are formed from the differing ids only.  On that path alone, and
    for go-json plays alone, a play the supervisor ended with its
    leftover-descendants verdict is read on its valid red parse (the first
    play and the re-plays), and such plays are counted in the record.

    When ``spec`` records an accepted plan's build settings, which the gate
    runs as extra builds that can make a play red without a failing test id,
    the rule does not act.  Anything else refuses with the first call's
    outcome.
    """

    runner = first.dev_verify
    if first.classification != "dev_verify_failed" or runner is None:
        return first
    read = _entry_play(runner)
    leftover_plays = 0
    if read is None:
        # Only a red clean base's go-json play is read on its results under
        # the supervisor's leftover verdict; a green base stays as it was.
        read = _entry_play(runner, leftover_red=True)
        if (
            read is None
            or read[1] is None
            or not read[1].failing
            or read[0].parser_kind != _ENTRY_LEFTOVER_PARSER_KIND
        ):
            return first
        leftover_plays = 1
    # The gate adds the accepted plan's build settings from the spec, and they
    # can make a play red beyond its failing test ids; the rule reads only
    # those ids.  The entry check passes no declared-test checks.
    if getattr(getattr(spec, "tier_dag", None), "build_settings", None):
        return first
    candidate, baseline, mode = read
    if (
        baseline is None
        or mode != "regressed"
        or candidate.returncode != 1
        or runner.values.get("dev_verify_worsened_failures") != 0.0
        or not candidate.failing - baseline.failing
    ):
        return first
    # The differing ids are the candidate's failures the clean base did not
    # fail (on a green clean base, all of them).
    base_red = bool(baseline.failing)
    leftover_red = (
        base_red and candidate.parser_kind == _ENTRY_LEFTOVER_PARSER_KIND
    )
    differing = set(candidate.failing - baseline.failing)
    seen_passing: set[str] = set()
    pending = set(differing)
    # Units are formed from the differing ids only: a clean-base failure
    # never pulls a parent in or out.
    parents = {
        failing_id: parent
        for failing_id, parent in candidate.parents
        if failing_id in differing
    }
    replays: list[dict[str, object]] = []
    green_replays = 0

    def _units() -> int:
        return len({parents.get(failing_id, failing_id) for failing_id in differing})

    def _over_bound() -> str | None:
        if not base_red:
            return (
                "too_many_ids" if len(differing) > ENTRY_REPLAY_MAX_IDS else None
            )
        if len(differing) > ENTRY_REPLAY_MAX_RAW_IDS:
            return "too_many_ids"
        if _units() > ENTRY_REPLAY_MAX_IDS:
            return "too_many_units"
        return None

    def _finish(reason: str) -> BuildVerifyOutcome:
        tolerated = reason == "seen_passing"
        if record_sink is not None:
            record_sink({
                "schema": ENTRY_REPLAY_SCHEMA,
                "status": "tolerated" if tolerated else "refused",
                "reason": reason,
                "max_ids": ENTRY_REPLAY_MAX_IDS,
                "max_replays": ENTRY_REPLAY_MAX_PLAYS,
                **(
                    {
                        "max_raw_ids": ENTRY_REPLAY_MAX_RAW_IDS,
                        "units": _units(),
                        "leftover_plays": leftover_plays,
                    }
                    if base_red
                    else {}
                ),
                "ids": sorted(differing),
                "seen_passing": sorted(seen_passing & differing),
                "green_replays": green_replays,
                "first_play": {
                    "seconds": first_seconds,
                    "candidate": _entry_side_record(candidate),
                    "baseline": _entry_side_record(baseline),
                },
                "replays": list(replays),
            })
        values = {
            **runner.values,
            ENTRY_REPLAY_PLAYS_VALUE: float(len(replays)),
            ENTRY_REPLAY_TOLERATED_VALUE: float(tolerated),
        }
        return replace(
            first,
            classification="success" if tolerated else first.classification,
            dev_verify=replace(runner, values=values),
        )

    if candidate.tests_run != baseline.tests_run:
        return _finish("tests_run_differs")
    if (
        candidate.parser_kind != baseline.parser_kind
        or candidate.non_passing != baseline.non_passing
    ):
        return _finish("other_difference")
    reason = _over_bound()
    if reason is not None:
        return _finish(reason)
    longest = first_seconds
    # Every id seen passing is not enough: one re-play must match, failing
    # nothing but clean-base failures (on a green clean base, entirely green).
    while pending or not green_replays:
        if len(replays) >= ENTRY_REPLAY_MAX_PLAYS:
            return _finish("not_seen_passing" if pending else "no_green_replay")
        if window - (clock() - started) < (
            2.0 * longest + _ENTRY_REPLAY_TIME_MARGIN_S
        ):
            return _finish("deadline" if pending else "no_green_replay")
        if not reprove():
            return _finish("workspace_unproven")
        remaining = window - (clock() - started)
        if remaining <= 0.0:
            return _finish("deadline" if pending else "no_green_replay")
        entry: dict[str, object] = {"index": len(replays) + 1}
        play_started = clock()
        try:
            outcome = play(remaining)
        except Exception:  # noqa: BLE001 - no re-play, refuse as today
            entry.update({
                "result": "invalid",
                "seconds": clock() - play_started,
            })
            replays.append(entry)
            return _finish("replay_raised")
        seconds = clock() - play_started
        longest = max(longest, seconds)
        entry["seconds"] = seconds
        replays.append(entry)
        replay_runner = outcome.dev_verify
        replay = (
            _entry_play(replay_runner)
            if outcome.classification in {"success", "dev_verify_failed"}
            else None
        )
        if (
            replay is None
            and leftover_red
            and outcome.classification == "dev_verify_failed"
        ):
            replay = _entry_play(replay_runner, leftover_red=True)
            if replay is not None:
                leftover_plays += 1
        side = replay[0] if replay is not None else None
        if (
            replay is None
            or side is None
            or replay[1] is not None
            or replay[2] is not None
            or side.tests_run != baseline.tests_run
            or side.parser_kind != baseline.parser_kind
            or side.non_passing != baseline.non_passing
        ):
            entry["result"] = "invalid"
            timed_out = replay_runner is not None and (
                replay_runner.returncode == 124
                or replay_runner.values.get("returncode") == 124.0
            )
            return _finish("deadline" if timed_out else "invalid_play")
        entry.update(_entry_side_record(side))
        if side.failing <= baseline.failing:
            green_replays += 1
        new = side.failing - baseline.failing - differing
        differing |= new
        pending |= new
        parents.update(
            (failing_id, parent)
            for failing_id, parent in side.parents
            if failing_id in new
        )
        reason = _over_bound()
        if reason is not None:
            return _finish(reason)
        passed = differing - side.failing
        seen_passing |= passed
        pending -= passed
    return _finish("seen_passing")


def _entry_replay_reprove(
    workspace: Path,
    *,
    journal: Any,
    residue_before: _PreflightGateResidue | None,
    namespace: frozenset[str],
    split_namespaces: tuple[tuple[str, frozenset[str], int, int], ...],
    initialized_gitlinks: tuple[tuple[str, int, int], ...],
) -> bool:
    """Clean what the last play created and prove the checkout as before it.

    Removes the paths a slice gate would charge and every new name at the
    top level and in each split ancestor, as the rollback does, then proves
    the residue listing equal to the one taken before the first play, no
    initialized submodule holding untracked residue, Git's status equal to
    the journal's baseline status and every path dirty at that baseline
    equal to its snapshot.  Anything unproven is ``False``; the full restore
    of the journal still follows the entry check either way.
    """

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    if residue_before is None:
        return False
    try:
        for root in _preflight_gate_created_roots(
            residue_before,
            _preflight_gate_residue(workspace),
            namespace=namespace,
            split_namespaces=split_namespaces,
            initialized_gitlinks=initialized_gitlinks,
        ):
            path = workspace / root
            if os.path.lexists(path):
                _mutation_journal._remove_path(path)
        for directory, names in (
            (workspace, namespace),
            *(
                (workspace / relative, ancestor_namespace)
                for relative, ancestor_namespace, _device, _inode in (
                    split_namespaces
                )
            ),
        ):
            for path in directory.iterdir():
                if path.name not in names:
                    _mutation_journal._remove_path(path)
        if any(
            _preflight_untracked_roots(workspace / gitlink)
            for gitlink, _device, _inode in initialized_gitlinks
        ):
            return False
        if _preflight_gate_residue(workspace) != residue_before:
            return False
        metadata = journal._metadata_relative_roots(workspace)
        status = {
            path
            for path in _mutation_journal._git_status_paths(workspace)
            if not any(
                path == root or path.startswith(root + "/") for root in metadata
            )
        }
        baseline_dirty = set(journal._manifest["baseline_dirty"])
        if status != baseline_dirty:
            return False
        entries = journal._manifest["entries"]
        for relative in sorted(baseline_dirty):
            expected = entries.get(relative)
            if expected is None or not _mutation_journal._matches_snapshot(
                journal,
                relative,
                expected,
            ):
                return False
    except Exception:  # noqa: BLE001 - unproven is changed
        return False
    return True


def _run_listing_exec(container_id: str, command: str) -> tuple[int, str, str]:
    """Run the listing command once in the authoring container, contained."""

    from crucible.common.runners import container_exec  # noqa: PLC0415

    return container_exec.run_contained_docker_exec(
        container_id,
        command,
        timeout=_CLEAN_LISTING_TIMEOUT_S,
        cleanup_timeout=_CLEAN_LISTING_CLEANUP_S,
    )


def _clean_listing_absent_reason(returncode: int) -> str | None:
    """The reason a non-zero listing exec gives no listing; ``None`` for 0."""

    from crucible.common.runners import container_exec  # noqa: PLC0415

    if returncode == 0:
        return None
    if 1 <= returncode <= 119 or returncode == 123:
        # The listing command's own status (the supervisor folds a status
        # above 119 into 123).
        return "returncode"
    return {
        container_exec.CONTAINMENT_NOT_STARTED_RC: "not_started",
        container_exec.CONTAINMENT_UNUSABLE_RC: "container_unusable",
        container_exec._SUPERVISOR_TIMEOUT_RC: "timeout",
        container_exec._SUPERVISOR_SIGNAL_RC: "signal",
        container_exec._SUPERVISOR_DESCENDANT_RC: "descendants",
        127: "no_docker",
    }.get(returncode, "supervisor_verdict")


def _clean_listing_after_entry_check(
    outcome: BuildVerifyOutcome,
    *,
    workspace: Path,
    metadata: object,
    journal: Any,
    residue_before: _PreflightGateResidue | None,
    namespace: frozenset[str],
    split_namespaces: tuple[tuple[str, frozenset[str], int, int], ...],
    initialized_gitlinks: tuple[tuple[str, int, int], ...],
) -> dict[str, object] | None:
    """List the test files jest collects on the unchanged code, at most once.

    Runs after the entry check's last play and its rule, so no play and no
    input of the rule contains it, and never changes ``outcome``.  Only for
    a ``success`` outcome whose first play the entry check reads as a valid
    jest play of the candidate side, with an authoring container; otherwise
    ``None`` (no exec, no record).  The command runs jest's ``--listTests``
    in the probe's folder with its cache in a temporary folder under
    ``/tmp``, bounded by its own time limit.

    Returns the record with ``state`` ``listed`` or ``absent`` and a typed
    reason; never raises.  An error before the exec gives ``internal_error``;
    from the exec call onward an error is ``host_error``.  The candidate
    checkout's residue and the journal's same-content tracked rewrites are
    read before and after the exec, and any difference is
    ``checkout_changed``.  A listed path that lies under a root the last play
    created is left out (the restore removes it).  Truncation keeps the
    shallowest paths first: a file of the shallowest listed depth survives
    unless that depth alone exceeds the cap.
    """

    record: dict[str, object] = {
        "schema_version": CLEAN_LISTING_SCHEMA,
        "source": "list_tests",
        "state": "absent",
        "absent_reason": None,
        "returncode": None,
        "workdir": "",
        "probe_profile": False,
        "paths": [],
        "path_count": 0,
        "paths_truncated": False,
        "listing_seconds": 0.0,
        "container_id": None,
    }

    def _absent(reason: str) -> dict[str, object]:
        record.update({
            "state": "absent",
            "absent_reason": reason,
            "paths": [],
            "path_count": 0,
            "paths_truncated": False,
        })
        return record

    stage = "eligibility"
    try:
        task_metadata = metadata if isinstance(metadata, dict) else {}
        container_id = task_metadata.get("container_id")
        if (
            not str(outcome.classification).startswith("success")
            or outcome.dev_verify is None
            or not isinstance(container_id, str)
            or not container_id
        ):
            return None
        read = _entry_play(outcome.dev_verify)
        if read is None or read[0].parser_kind != "jest":
            return None
        stage = "prepare"
        record["container_id"] = container_id

        from crucible.common.runners.declared_verification import (  # noqa: PLC0415
            normalize_declared_path,
        )
        from crucible.products.deepswe.dev_verify_overrides import (  # noqa: PLC0415
            resolve_javascript_probe_profile,
        )
        from crucible.products.deepswe.runners import (  # noqa: PLC0415
            deepswe_dev_verify,
        )
        from crucible.products.deepswe.runners.dev_verify_outcome import (  # noqa: PLC0415
            _ANSI_RE,
        )

        profile = resolve_javascript_probe_profile(
            task_id=str(task_metadata.get("task_id") or "")
        )
        if profile is not None:
            record["probe_profile"] = True
            if profile.parser_kind != "jest":
                return _absent("profile_parser")
            if profile.setup_command:
                return _absent("profile_setup")
            absolute_workdir = profile.workdir.rstrip("/")
            executable = tuple(profile.executable)
        else:
            absolute_workdir = _CLEAN_LISTING_CHECKOUT
            executable = (
                *deepswe_dev_verify._javascript_package_prefix(
                    str(task_metadata.get("dev_verify_command") or "")
                ),
                "jest",
            )
            if executable[0] == "bunx":
                return _absent("unsupported_launcher")
        if absolute_workdir == _CLEAN_LISTING_CHECKOUT:
            workdir = ""
        elif absolute_workdir.startswith(_CLEAN_LISTING_CHECKOUT + "/"):
            workdir = absolute_workdir[len(_CLEAN_LISTING_CHECKOUT) + 1:]
            if normalize_declared_path(workdir) != workdir:
                raise ValueError("listing folder is not repository-relative")
        else:
            raise ValueError("listing folder lies outside the checkout")
        record["workdir"] = workdir
        command = (
            f"cd {shlex.quote(absolute_workdir)} && "
            "d=$(mktemp -d /tmp/crucible-jest-list.XXXXXX) && "
            f"{{ {' '.join(shlex.quote(part) for part in executable)} "
            '--listTests --no-watchman --cacheDirectory "$d"; rc=$?; '
            'rm -rf -- "$d"; exit $rc; }'
        )
        before = _preflight_gate_residue(workspace)
        rewrites_before = journal.same_content_tracked_rewrites()[0]
        created = (
            _preflight_gate_created_roots(
                residue_before,
                before,
                namespace=namespace,
                split_namespaces=split_namespaces,
                initialized_gitlinks=initialized_gitlinks,
            )
            if residue_before is not None
            else ()
        )

        stage = "exec"
        started = time.monotonic()
        try:
            returncode, stdout, _stderr = _run_listing_exec(container_id, command)
        finally:
            record["listing_seconds"] = time.monotonic() - started
        record["returncode"] = returncode
        if (
            _preflight_gate_residue(workspace) != before
            or journal.same_content_tracked_rewrites()[0] != rewrites_before
        ):
            return _absent("checkout_changed")
        reason = _clean_listing_absent_reason(returncode)
        if reason is not None:
            return _absent(reason)
        prefix = absolute_workdir + "/"
        kept: set[str] = set()
        for line in _ANSI_RE.sub("", stdout).splitlines():
            listed = line.strip()
            if not listed.startswith(prefix):
                continue
            relative = listed[len(_CLEAN_LISTING_CHECKOUT) + 1:]
            try:
                if normalize_declared_path(relative) != relative:
                    continue
            except ValueError:
                continue
            if any(part.startswith("-") for part in relative.split("/")):
                continue
            if any(
                relative == root or relative.startswith(root + "/")
                for root in created
            ):
                continue
            kept.add(relative)
        if not kept:
            return _absent("no_paths")
        ordered = sorted(kept, key=lambda path: (path.count("/"), path))
        paths: list[str] = []
        size = 0
        for path in ordered[:_CLEAN_LISTING_MAX_PATHS]:
            size += len(path.encode("utf-8"))
            if size > _CLEAN_LISTING_MAX_BYTES:
                break
            paths.append(path)
        if not paths:
            return _absent("no_paths")
        record.update({
            "state": "listed",
            "absent_reason": None,
            "paths": paths,
            "path_count": len(ordered),
            "paths_truncated": len(ordered) > len(paths),
        })
        return record
    except Exception:  # noqa: BLE001 - typed below; never changes the outcome
        if stage == "eligibility":
            return None
        return _absent("internal_error" if stage == "prepare" else "host_error")


def run_development_verifier_preflight(
    *,
    spec: Spec,
    candidate_workspace: Path,
    baseline_workspace: Path,
    log_dir: Path,
    journal_root: Path,
    extra_parameters: Mapping[str, Any],
    restoration_callback: (
        Callable[[DevelopmentPreflightRestorationReceipt], None] | None
    ) = None,
    entry_replay_callback: Callable[[dict[str, Any]], None] | None = None,
    clean_listing_callback: Callable[[dict[str, Any]], None] | None = None,
) -> BuildVerifyOutcome:
    """Qualify and exactly restore both writable public-test checkouts.

    When the two plays of the unchanged commit disagree on a few existing
    tests, the candidate side is re-played inside its journal before the
    restore (``_replay_unchanged_candidate``); ``entry_replay_callback``
    receives that rule's record whenever it considered the plays.  With
    ``clean_listing_callback``, once that rule has returned, the record of
    ``_clean_listing_after_entry_check`` is passed to it when one was taken.
    """

    from crucible.workflows import (  # noqa: PLC0415
        _build_verify,
        _mutation_journal,
    )

    resolved = (
        candidate_workspace.resolve(),
        baseline_workspace.resolve(),
    )
    if resolved[0] == resolved[1]:
        raise ValueError(
            "development-verifier candidate and baseline checkouts must differ"
        )
    preflight_parameters = dict(extra_parameters)
    raw_metadata = preflight_parameters.get("deepswe_metadata")
    if isinstance(raw_metadata, dict):
        preflight_parameters["deepswe_metadata"] = {
            **raw_metadata,
            "dev_verify_clean_probe": True,
        }

    discovered_gitlinks: dict[Path, tuple[str, ...]] = {}
    discovered_initialized: dict[
        Path,
        tuple[tuple[str, int, int], ...],
    ] = {}
    lock_workspaces = set(resolved)
    for workspace in resolved:
        if not workspace.is_dir() or workspace.is_symlink():
            raise _mutation_journal.MutationJournalError(
                f"preflight checkout is missing or aliased: {workspace}"
            )
        gitlinks = tuple(_mutation_journal._gitlink_paths(workspace))
        initialized = _preflight_initialized_gitlinks(
            workspace,
            gitlinks=gitlinks,
        )
        discovered_gitlinks[workspace] = gitlinks
        discovered_initialized[workspace] = initialized
        lock_workspaces.update(
            workspace / relative for relative, _device, _inode in initialized
        )

    sealed: list[
        tuple[
            str,
            Path,
            frozenset[str],
            int,
            int,
            tuple[tuple[str, frozenset[str], int, int], ...],
            tuple[tuple[str, int, int], ...],
            tuple[tuple[str, str, str], ...],
            _mutation_journal.WorkspaceMutationJournal,
        ]
    ] = []
    # The record of gate-created paths travels in the restoration receipt, so
    # the checkouts are listed only when a caller consumes that receipt.
    residue_before: dict[str, _PreflightGateResidue] = {}
    gate_created: dict[str, tuple[str, ...]] = {}
    # Tracked files and symlinks the gate run rewrote with identical content,
    # listed against the journal's clean baseline before the rollback.
    gate_rewritten: dict[str, tuple[str, ...]] = {}
    gate_rewritten_bytes: dict[str, int] = {}
    created_listing_failed = rewrite_listing_failed = False
    record_errors: list[BaseException] = []
    preflight_ready = False
    with ExitStack() as locks:
        for workspace in sorted(
            lock_workspaces,
            key=lambda item: _preflight_workspace_lock_order(
                item,
                mutation_journal=_mutation_journal,
            ),
        ):
            locks.enter_context(_mutation_journal.workspace_mutation_lock(workspace))
        try:
            for sequence, (label, workspace) in enumerate(
                (("candidate", resolved[0]), ("baseline", resolved[1])),
                start=1,
            ):
                if not workspace.is_dir() or workspace.is_symlink():
                    raise _mutation_journal.MutationJournalError(
                        f"preflight checkout is missing or aliased: {workspace}"
                    )
                workspace_metadata = workspace.lstat()
                namespace = frozenset(path.name for path in workspace.iterdir())
                gitlinks = tuple(_mutation_journal._gitlink_paths(workspace))
                if gitlinks != discovered_gitlinks[workspace]:
                    raise _mutation_journal.MutationJournalError(
                        "development-verifier preflight Git-link topology "
                        f"changed during lock acquisition: {workspace}"
                    )
                scope, split_namespaces = _preflight_journal_scope(
                    workspace,
                    gitlinks=gitlinks,
                )
                initialized_gitlinks = _preflight_initialized_gitlinks(
                    workspace,
                    gitlinks=gitlinks,
                )
                if initialized_gitlinks != discovered_initialized[workspace]:
                    raise _mutation_journal.MutationJournalError(
                        "development-verifier preflight initialized Git-link "
                        "authority changed during lock acquisition: "
                        f"{workspace}"
                    )
                untracked_by_gitlink = {
                    relative: _preflight_untracked_roots(workspace / relative)
                    for relative, _device, _inode in initialized_gitlinks
                }
                dirty_untracked = {
                    gitlink: untracked
                    for gitlink, untracked in untracked_by_gitlink.items()
                    if untracked
                }
                if dirty_untracked:
                    raise _mutation_journal.MutationJournalError(
                        "development-verifier preflight requires fresh "
                        "initialized submodules without untracked residue: "
                        f"{dirty_untracked!r}"
                    )
                journal = _mutation_journal.WorkspaceMutationJournal.begin(
                    cwd=workspace,
                    journal_root=journal_root,
                    slice_id=f"dev_verify_preflight__{label}",
                    scope=scope,
                    sequence=sequence,
                    spec=spec,
                )
                sealed.append(
                    (
                        label,
                        workspace,
                        namespace,
                        workspace_metadata.st_dev,
                        workspace_metadata.st_ino,
                        split_namespaces,
                        initialized_gitlinks,
                        (),
                        journal,
                    )
                )
                gitlink_journal_bindings = _preflight_gitlink_journal_bindings(
                    workspace,
                    initialized_gitlinks=initialized_gitlinks,
                    journal=journal,
                )
                sealed[-1] = (
                    label,
                    workspace,
                    namespace,
                    workspace_metadata.st_dev,
                    workspace_metadata.st_ino,
                    split_namespaces,
                    initialized_gitlinks,
                    gitlink_journal_bindings,
                    journal,
                )
                if restoration_callback is not None:
                    residue_before[label] = _preflight_gate_residue(workspace)

            preflight_ready = True
            started = time.monotonic()
            first = _build_verify.build_and_verify(
                spec,
                slice_id="__preflight__",
                cwd=str(candidate_workspace),
                log_dir=log_dir,
                extra_parameters=preflight_parameters,
                gate="dev_verify",
            )
            first_seconds = time.monotonic() - started
            (
                _label,
                _workspace,
                candidate_namespace,
                _device,
                _inode,
                candidate_split_namespaces,
                candidate_gitlinks,
                _bindings,
                candidate_journal,
            ) = sealed[0]
            replay_metadata = preflight_parameters.get("deepswe_metadata")
            replay_parameters = {
                **preflight_parameters,
                "deepswe_metadata": (
                    {
                        key: value
                        for key, value in replay_metadata.items()
                        if key not in _CLEAN_BASE_IDENTITY_KEYS
                    }
                    if isinstance(replay_metadata, dict)
                    else replay_metadata
                ),
            }

            def _replay(timeout: float) -> BuildVerifyOutcome:
                return _build_verify.build_and_verify(
                    spec,
                    slice_id="__preflight__",
                    cwd=str(candidate_workspace),
                    log_dir=log_dir,
                    verify_timeout=timeout,
                    extra_parameters=replay_parameters,
                    gate="dev_verify",
                )

            outcome = _replay_unchanged_candidate(
                first,
                spec=spec,
                first_seconds=first_seconds,
                play=_replay,
                reprove=lambda: _entry_replay_reprove(
                    resolved[0],
                    journal=candidate_journal,
                    residue_before=residue_before.get("candidate"),
                    namespace=candidate_namespace,
                    split_namespaces=candidate_split_namespaces,
                    initialized_gitlinks=candidate_gitlinks,
                ),
                clock=time.monotonic,
                started=started,
                window=_build_verify.DEFAULT_VERIFY_TIMEOUT_S,
                record_sink=entry_replay_callback,
            )
            if clean_listing_callback is not None:
                # After the entry check's last play and its rule: one listing
                # at most, never in a play, its time in no play's measure;
                # the journals below still restore whatever it might leave.
                listing = _clean_listing_after_entry_check(
                    outcome,
                    workspace=resolved[0],
                    metadata=preflight_parameters.get("deepswe_metadata"),
                    journal=candidate_journal,
                    residue_before=residue_before.get("candidate"),
                    namespace=candidate_namespace,
                    split_namespaces=candidate_split_namespaces,
                    initialized_gitlinks=candidate_gitlinks,
                )
                if listing is not None:
                    clean_listing_callback(listing)
            return outcome
        finally:
            primary_error = sys.exception()
            restore_errors: list[BaseException] = []
            restored_material = []
            failed_workspaces = 0
            for (
                label,
                workspace,
                namespace,
                workspace_device,
                workspace_inode,
                split_namespaces,
                initialized_gitlinks,
                gitlink_journal_bindings,
                journal,
            ) in reversed(sealed):
                workspace_errors: list[BaseException] = []
                observed_nested_untracked: dict[str, tuple[str, ...]] = {}
                if preflight_ready and label in residue_before:
                    # Name what the gate run created before the rollback
                    # below removes it.  A listing failure never stops that
                    # rollback and is not a restoration failure.
                    try:
                        gate_created[label] = _preflight_gate_created_roots(
                            residue_before[label],
                            _preflight_gate_residue(workspace),
                            namespace=namespace,
                            split_namespaces=split_namespaces,
                            initialized_gitlinks=initialized_gitlinks,
                        )
                    except BaseException as exc:
                        record_errors.append(exc)
                        created_listing_failed = True
                    try:
                        (
                            gate_rewritten[label],
                            gate_rewritten_bytes[label],
                            _unrecorded,
                        ) = journal.same_content_tracked_rewrites()
                    except BaseException as exc:
                        record_errors.append(exc)
                        rewrite_listing_failed = True
                try:
                    workspace_metadata = workspace.lstat()
                    if (
                        workspace.is_symlink()
                        or not stat.S_ISDIR(workspace_metadata.st_mode)
                        or workspace_metadata.st_dev != workspace_device
                        or workspace_metadata.st_ino != workspace_inode
                    ):
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight checkout changed "
                            f"identity before rollback: {workspace}"
                        )
                    for path in workspace.iterdir():
                        if path.name not in namespace:
                            _mutation_journal._remove_path(path)
                    for (
                        relative,
                        ancestor_namespace,
                        ancestor_device,
                        ancestor_inode,
                    ) in split_namespaces:
                        ancestor = workspace / relative
                        metadata = ancestor.lstat()
                        if (
                            ancestor.is_symlink()
                            or not stat.S_ISDIR(metadata.st_mode)
                            or metadata.st_dev != ancestor_device
                            or metadata.st_ino != ancestor_inode
                        ):
                            raise _mutation_journal.MutationJournalError(
                                "development-verifier preflight split "
                                "ancestor changed identity before rollback: "
                                f"{ancestor}"
                            )
                        for path in ancestor.iterdir():
                            if path.name not in ancestor_namespace:
                                _mutation_journal._remove_path(path)
                    for (
                        gitlink,
                        gitlink_device,
                        gitlink_inode,
                    ) in sorted(
                        initialized_gitlinks,
                        key=lambda item: item[0].count("/"),
                        reverse=True,
                    ):
                        nested_root = workspace / gitlink
                        metadata = nested_root.lstat()
                        if (
                            nested_root.is_symlink()
                            or not stat.S_ISDIR(metadata.st_mode)
                            or metadata.st_dev != gitlink_device
                            or metadata.st_ino != gitlink_inode
                        ):
                            raise _mutation_journal.MutationJournalError(
                                "development-verifier preflight initialized "
                                "submodule changed identity before rollback: "
                                f"{nested_root}"
                            )
                        current_untracked = _preflight_untracked_roots(nested_root)
                        if current_untracked:
                            observed_nested_untracked[gitlink] = current_untracked
                        for relative in current_untracked:
                            _mutation_journal._remove_path(nested_root / relative)
                except BaseException as exc:
                    workspace_errors.append(exc)
                if observed_nested_untracked:
                    workspace_errors.append(
                        _mutation_journal.MutationJournalError(
                            "development-verifier preflight observed "
                            "baseline-absent artifacts in initialized "
                            f"submodules: {observed_nested_untracked!r}"
                        )
                    )
                try:
                    if not journal.restore(full=True):
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight rollback failed "
                            f"for {workspace}; durable journal retained"
                        )
                except BaseException as exc:
                    workspace_errors.append(exc)
                try:
                    workspace_metadata = workspace.lstat()
                    restored_namespace = frozenset(
                        path.name for path in workspace.iterdir()
                    )
                    if (
                        workspace.is_symlink()
                        or not stat.S_ISDIR(workspace_metadata.st_mode)
                        or workspace_metadata.st_dev != workspace_device
                        or workspace_metadata.st_ino != workspace_inode
                        or restored_namespace != namespace
                    ):
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight changed checkout "
                            f"namespace after rollback: {workspace}"
                        )
                    for (
                        relative,
                        ancestor_namespace,
                        ancestor_device,
                        ancestor_inode,
                    ) in split_namespaces:
                        ancestor = workspace / relative
                        metadata = ancestor.lstat()
                        restored_ancestor_namespace = frozenset(
                            path.name for path in ancestor.iterdir()
                        )
                        if (
                            ancestor.is_symlink()
                            or not stat.S_ISDIR(metadata.st_mode)
                            or metadata.st_dev != ancestor_device
                            or metadata.st_ino != ancestor_inode
                            or restored_ancestor_namespace != ancestor_namespace
                        ):
                            raise _mutation_journal.MutationJournalError(
                                "development-verifier preflight changed split "
                                "ancestor namespace after rollback: "
                                f"{ancestor}"
                            )
                    untracked_after: dict[str, tuple[str, ...]] = {}
                    for (
                        gitlink,
                        gitlink_device,
                        gitlink_inode,
                    ) in initialized_gitlinks:
                        nested_root = workspace / gitlink
                        metadata = nested_root.lstat()
                        if (
                            nested_root.is_symlink()
                            or not stat.S_ISDIR(metadata.st_mode)
                            or metadata.st_dev != gitlink_device
                            or metadata.st_ino != gitlink_inode
                        ):
                            raise _mutation_journal.MutationJournalError(
                                "development-verifier preflight initialized "
                                "submodule changed identity after rollback: "
                                f"{nested_root}"
                            )
                        untracked_after[gitlink] = _preflight_untracked_roots(
                            nested_root
                        )
                    if any(untracked_after.values()):
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight left untracked "
                            "submodule artifacts after rollback: "
                            f"{untracked_after!r}"
                        )
                except BaseException as exc:
                    workspace_errors.append(exc)
                try:
                    if journal.state != "rolled_back" or journal.cleanup_pending:
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight journal did not "
                            f"reach clean rollback terminality: {workspace}"
                        )
                except BaseException as exc:
                    workspace_errors.append(exc)
                if workspace_errors:
                    failed_workspaces += 1
                else:
                    restored_material.append(
                        (
                            label,
                            workspace,
                            namespace,
                            workspace_device,
                            workspace_inode,
                            split_namespaces,
                            initialized_gitlinks,
                            gitlink_journal_bindings,
                            journal,
                        )
                    )
                restore_errors.extend(workspace_errors)
            if restore_errors:
                restoration_error = _mutation_journal.MutationJournalError(
                    "development-verifier preflight did not exactly restore "
                    f"{failed_workspaces} writable checkout(s)"
                )
                control_error = next(
                    (
                        error
                        for error in (*restore_errors, *record_errors)
                        if not isinstance(error, Exception)
                    ),
                    None,
                )
                if control_error is None and primary_error is not None and not (
                    isinstance(primary_error, Exception)
                ):
                    control_error = primary_error
                if control_error is not None:
                    retained_cause = next(
                        (
                            error
                            for error in restore_errors
                            if error is not control_error
                        ),
                        primary_error
                        if primary_error is not control_error
                        else None,
                    )
                    restoration_error.__cause__ = retained_cause
                    restoration_error.__suppress_context__ = True
                    raise control_error.with_traceback(
                        control_error.__traceback__
                    ) from restoration_error
                raise restoration_error from restore_errors[0]
            record_control_error = next(
                (
                    error
                    for error in record_errors
                    if not isinstance(error, Exception)
                ),
                None,
            )
            if record_control_error is not None:
                raise record_control_error.with_traceback(
                    record_control_error.__traceback__
                )
            if restoration_callback is not None and preflight_ready:
                try:
                    if record_errors:
                        # Name the record that could not be listed; a
                        # created-path failure alone keeps its earlier text.
                        listed = (
                            "created or rewrote"
                            if created_listing_failed and rewrite_listing_failed
                            else "rewrote"
                            if rewrite_listing_failed
                            else "created"
                        )
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight restored both "
                            "writable checkouts but could not list the paths "
                            f"its gate run {listed}"
                        ) from record_errors[0]
                    restored = []
                    for (
                        label,
                        workspace,
                        namespace,
                        workspace_device,
                        workspace_inode,
                        split_namespaces,
                        initialized_gitlinks,
                        gitlink_journal_bindings,
                        journal,
                    ) in restored_material:
                        bindings_by_gitlink = {
                            relative: (transaction_id, slice_id)
                            for relative, transaction_id, slice_id in (
                                gitlink_journal_bindings
                            )
                        }
                        restored.append(
                            DevelopmentPreflightWorkspaceRestoration(
                                label=label,
                                workspace=str(workspace),
                                workspace_device=workspace_device,
                                workspace_inode=workspace_inode,
                                namespace=tuple(sorted(namespace)),
                                split_namespaces=tuple(
                                    (
                                        relative,
                                        tuple(sorted(ancestor_namespace)),
                                        ancestor_device,
                                        ancestor_inode,
                                    )
                                    for (
                                        relative,
                                        ancestor_namespace,
                                        ancestor_device,
                                        ancestor_inode,
                                    ) in sorted(
                                        split_namespaces,
                                        key=lambda item: item[0],
                                    )
                                ),
                                initialized_gitlinks=tuple(
                                    (
                                        relative,
                                        device,
                                        inode,
                                        *bindings_by_gitlink[relative],
                                    )
                                    for relative, device, inode in sorted(
                                        initialized_gitlinks
                                    )
                                ),
                                journal_transaction_id=journal.transaction_id,
                                journal_family=(
                                    _mutation_journal._generation_zero_writer_epoch_family(
                                        journal._manifest
                                    )
                                ),
                                gate_created_paths=gate_created[label],
                                gate_rewritten_paths=gate_rewritten[label],
                                gate_rewritten_file_bytes=(
                                    gate_rewritten_bytes[label]
                                ),
                            )
                        )
                    by_label = {item.label: item for item in restored}
                    if set(by_label) != {"candidate", "baseline"}:
                        raise _mutation_journal.MutationJournalError(
                            "development-verifier preflight restoration evidence "
                            "is incomplete"
                        )
                    receipt = DevelopmentPreflightRestorationReceipt(
                        workspaces=(
                            by_label["candidate"],
                            by_label["baseline"],
                        )
                    )
                except BaseException as evidence_error:
                    if primary_error is not None and not isinstance(
                        primary_error,
                        Exception,
                    ):
                        raise primary_error.with_traceback(
                            primary_error.__traceback__
                        ) from evidence_error
                    raise
                try:
                    restoration_callback(receipt)
                except BaseException as callback_error:
                    if primary_error is None:
                        raise
                    if isinstance(primary_error, Exception) and not isinstance(
                        callback_error,
                        Exception,
                    ):
                        raise callback_error.with_traceback(
                            callback_error.__traceback__
                        ) from primary_error
                    raise primary_error.with_traceback(
                        primary_error.__traceback__
                    ) from callback_error
