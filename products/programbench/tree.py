# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Host-side tree walks that never follow a symbolic link.

A candidate tree is written by model-controlled code. Any walk over it on the
host must therefore treat every symlink as data: a link to ``/etc`` or to a
directory outside the tree must never be read, copied through, changed or
removed through. Every function here walks through directory descriptors
opened with ``O_NOFOLLOW | O_DIRECTORY``, inspects each entry with
``lstat``-style calls relative to its directory, and re-checks the type and
identity of whatever it opens against what it listed, so an entry swapped
for a link between the two calls is noticed instead of followed.

- ``copy_tree_nofollow`` copies a tree into a new directory. Directories are
  recreated with mode 0755, regular files with 0755 when the owner-execute
  bit is set and 0644 otherwise, and symlinks are recreated with their
  target text, never resolved. It refuses (``TreeCopyRefused``, carrying the
  ``submission.ArchiveRule`` and the relative path) an absolute link target
  (``symlink_absolute``), a relative target that climbs above the top of the
  tree (``symlink_escape``), a ``..`` component after a plain one
  (``symlink_target``: through another link such a target could leave the
  tree although it looks inside), a regular file with more than one link
  (``hard_link``), a device, FIFO or socket (``special_file``), and more
  than ``max_bytes`` of file content (``oversize_content``, raised as soon
  as the running total would pass the bound), and an entry with more than
  ``MAX_TREE_DEPTH`` path components (``path_too_long``, which the digest
  raises as well, since both walks hold a descriptor and a stack frame per
  level). A file or directory that
  changes while it is read raises ``submission.SubmissionTreeChangedError``;
  ``TREE_WALK_REFUSALS`` names both refusals for a caller to catch together.
  On any failure the partial destination is removed.
- ``tree_digest_nofollow`` fingerprints a tree: every entry below the root
  with its relative path, type, permission bits, link target (links) or size
  and sha256 (regular files). Empty directories count. Links are never read
  through, and devices, FIFOs and sockets are recorded by type and mode
  without being opened.
- ``empty_directory_except`` removes every entry of a directory except the
  named top-level ones, unlinking links instead of descending into them.
- ``make_owner_writable`` adds the owner's write permission to every entry
  (and read and search permission to directories) so that a tree made
  read-only, such as a 0555/0444 pristine copy, can be removed without root.
  It never follows a link and refuses an entry another user owns.

The last two walk without recursion and keep one descriptor open below the
root, climbing back through ``..`` checked against the identity recorded on
the way down, so a tree of any depth can be made writable and removed.

Paths in refusals are relative to the walked root and use ``/``. The
functions need a POSIX system with ``O_NOFOLLOW``, ``O_DIRECTORY`` and
descriptor-relative file calls.

Pure: stdlib only. No network, no subprocess.
"""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from crucible.products.programbench.submission import (
    MAX_PATH_COMPONENTS,
    ArchiveRule,
    SubmissionTreeChangedError,
)

DIGEST_PREFIX = "sha256:"
MAX_TREE_DEPTH = MAX_PATH_COMPONENTS
"""The most path components an entry may have in a copy or a digest. Both
walks hold descriptors and stack frames per level, so a deeper tree is
refused (``path_too_long``) instead of exhausting either; the archive refuses
a path with more components in any case."""
_DIGEST_DOMAIN = b"crucible.programbench.tree-digest.v1\0"
_DIRECTORY_MODE = 0o755
_FILE_MODE = 0o644
_EXECUTABLE_MODE = 0o755
_CHUNK = 1024 * 1024


class TreeCopyRefused(Exception):
    """A tree holds an entry that may not be copied. ``rule`` names the
    reason and ``path`` the entry, relative to the source root."""

    def __init__(self, rule: ArchiveRule, path: str) -> None:
        self.rule = rule
        self.path = path
        super().__init__(f"tree copy refused: rule {rule.value} at {path!r}")


TREE_WALK_REFUSALS: tuple[type[Exception], ...] = (
    TreeCopyRefused,
    SubmissionTreeChangedError,
)
"""Both ways a copy or a digest refuses a candidate tree: an entry that may
not be copied (``TreeCopyRefused``) and a tree that changed while it was read
(``SubmissionTreeChangedError``, which no archive rule describes). A caller
that treats a refused tree as a verdict catches this tuple."""


@dataclass(frozen=True)
class TreeCopyReport:
    """What a copy wrote: regular files, their total bytes, and symlinks."""

    files: int
    bytes: int
    links: int


# ---------- descriptors ----------


def _platform_supports_walks() -> bool:
    return (
        bool(getattr(os, "O_NOFOLLOW", 0))
        and bool(getattr(os, "O_DIRECTORY", 0))
        and os.listdir in os.supports_fd
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.readlink in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.rmdir in os.supports_dir_fd
        and os.mkdir in os.supports_dir_fd
        and os.symlink in os.supports_dir_fd
    )


# Decided once at import, from the interpreter's own functions: the
# ``supports_*`` sets hold those function objects, so a later wrapper around
# one of them (a tracer, a profiler) must not make the platform look
# unsupported.
_WALKS_SUPPORTED = _platform_supports_walks()


def _flags() -> tuple[int, int]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if not _WALKS_SUPPORTED:
        raise OSError(
            "tree walks require O_NOFOLLOW, O_DIRECTORY and descriptor-relative "
            "file calls"
        )
    cloexec = getattr(os, "O_CLOEXEC", 0)
    directory_flags = os.O_RDONLY | nofollow | directory | cloexec
    # O_NONBLOCK: opening a FIFO would otherwise wait for a writer before the
    # type check after the open could refuse it.
    file_flags = os.O_RDONLY | nofollow | cloexec | getattr(os, "O_NONBLOCK", 0)
    return directory_flags, file_flags


def _same_object(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino, stat.S_IFMT(left.st_mode)) == (
        right.st_dev,
        right.st_ino,
        stat.S_IFMT(right.st_mode),
    )


def _same_content_state(left: os.stat_result, right: os.stat_result) -> bool:
    return _same_object(left, right) and (
        left.st_size,
        left.st_mtime_ns,
        left.st_ctime_ns,
        left.st_mode,
    ) == (right.st_size, right.st_mtime_ns, right.st_ctime_ns, right.st_mode)


def _join(prefix: tuple[str, ...], name: str) -> str:
    return "/".join((*prefix, name))


def _lstat_at(directory_fd: int, name: str, path: str) -> os.stat_result:
    try:
        return os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        raise SubmissionTreeChangedError(
            f"an entry disappeared while the tree was read: {path!r}"
        ) from None


def _open_directory_at(
    directory_fd: int, name: str, listed: os.stat_result, path: str, flags: int
) -> int:
    """Open a listed directory without following a link and check that the
    opened object is the one listed."""

    try:
        child = os.open(name, flags, dir_fd=directory_fd)
    except OSError as exc:
        # O_NOFOLLOW | O_DIRECTORY on what is now a link or a file fails with
        # ELOOP or ENOTDIR.
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            raise SubmissionTreeChangedError(
                f"a directory was replaced while the tree was read: {path!r}"
            ) from exc
        raise
    if not _same_object(listed, os.fstat(child)):
        os.close(child)
        raise SubmissionTreeChangedError(
            f"a directory was replaced while the tree was read: {path!r}"
        )
    return child


def _open_root(root: Path, flags: int) -> int:
    try:
        return os.open(os.fspath(root), flags)
    except OSError as exc:
        raise NotADirectoryError(
            f"the tree root must be a real directory, not a link: {os.fspath(root)!r}"
        ) from exc


def _sorted_names(directory_fd: int) -> list[str]:
    return sorted(os.listdir(directory_fd), key=os.fsencode)


def _check_directory_unchanged(
    directory_fd: int, before: os.stat_result, names: list[str], path: str
) -> None:
    after = os.fstat(directory_fd)
    if not _same_content_state(before, after) or _sorted_names(directory_fd) != names:
        raise SubmissionTreeChangedError(
            f"a directory changed while the tree was read: {path or '.'!r}"
        )


def _read_regular(
    directory_fd: int,
    name: str,
    listed: os.stat_result,
    path: str,
    flags: int,
    consume: Callable[[bytes], None],
) -> int:
    """Read a listed regular file once, without following a link, checking
    it against its listing before and after. Returns the byte count."""

    try:
        descriptor = os.open(name, flags, dir_fd=directory_fd)
    except OSError as exc:
        if isinstance(exc, PermissionError):
            raise
        raise SubmissionTreeChangedError(
            f"a file could not be opened as listed: {path!r}"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or not _same_content_state(listed, opened):
            raise SubmissionTreeChangedError(f"a file changed before it was read: {path!r}")
        total = 0
        remaining = opened.st_size + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, _CHUNK))
            if not chunk:
                break
            total += len(chunk)
            remaining -= len(chunk)
            if total > opened.st_size:
                break
            consume(chunk)
        closed = os.fstat(descriptor)
        if total != opened.st_size or not _same_content_state(opened, closed):
            raise SubmissionTreeChangedError(f"a file changed while it was read: {path!r}")
        return total
    finally:
        os.close(descriptor)


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        view = view[written:]


# ---------- symlink targets ----------


def _link_rule(prefix: tuple[str, ...], target: str) -> ArchiveRule | None:
    """Judge a link target lexically from the link's directory (``prefix``,
    reached without following any link)."""

    if not target or target.startswith("/"):
        return ArchiveRule.SYMLINK_ABSOLUTE if target else ArchiveRule.SYMLINK_TARGET
    depth = len(prefix)
    seen_plain = False
    for part in target.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if seen_plain:
                return ArchiveRule.SYMLINK_TARGET
            depth -= 1
            if depth < 0:
                return ArchiveRule.SYMLINK_ESCAPE
        else:
            seen_plain = True
    return None


# ---------- copy ----------


class _Copy:
    def __init__(self, directory_flags: int, file_flags: int, max_bytes: int) -> None:
        self.directory_flags = directory_flags
        self.file_flags = file_flags
        self.max_bytes = max_bytes
        self.files = 0
        self.bytes = 0
        self.links = 0

    def directory(
        self,
        source_fd: int,
        destination_fd: int,
        prefix: tuple[str, ...],
        exclude: frozenset[str],
    ) -> None:
        before = os.fstat(source_fd)
        names = _sorted_names(source_fd)
        for name in names:
            if not prefix and name in exclude:
                continue
            self.entry(source_fd, destination_fd, prefix, name)
        _check_directory_unchanged(source_fd, before, names, "/".join(prefix))

    def entry(
        self, source_fd: int, destination_fd: int, prefix: tuple[str, ...], name: str
    ) -> None:
        path = _join(prefix, name)
        if len(prefix) >= MAX_TREE_DEPTH:
            raise TreeCopyRefused(ArchiveRule.PATH_TOO_LONG, path)
        listed = _lstat_at(source_fd, name, path)
        mode = listed.st_mode
        if stat.S_ISDIR(mode):
            child = _open_directory_at(source_fd, name, listed, path, self.directory_flags)
            try:
                os.mkdir(name, 0o700, dir_fd=destination_fd)
                made = os.open(name, self.directory_flags, dir_fd=destination_fd)
                try:
                    os.fchmod(made, _DIRECTORY_MODE)
                    self.directory(child, made, (*prefix, name), frozenset())
                finally:
                    os.close(made)
            finally:
                os.close(child)
        elif stat.S_ISREG(mode):
            if listed.st_nlink != 1:
                raise TreeCopyRefused(ArchiveRule.HARD_LINK, path)
            if self.bytes + listed.st_size > self.max_bytes:
                raise TreeCopyRefused(ArchiveRule.OVERSIZE_CONTENT, path)
            write_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            out = os.open(name, write_flags, 0o600, dir_fd=destination_fd)
            try:
                count = _read_regular(
                    source_fd,
                    name,
                    listed,
                    path,
                    self.file_flags,
                    lambda chunk: _write_all(out, chunk),
                )
                os.fchmod(out, _EXECUTABLE_MODE if mode & stat.S_IXUSR else _FILE_MODE)
            finally:
                os.close(out)
            self.files += 1
            self.bytes += count
        elif stat.S_ISLNK(mode):
            target = os.readlink(name, dir_fd=source_fd)
            again = _lstat_at(source_fd, name, path)
            if not _same_content_state(listed, again):
                raise SubmissionTreeChangedError(
                    f"a symlink changed while the tree was read: {path!r}"
                )
            rule = _link_rule(prefix, target)
            if rule is not None:
                raise TreeCopyRefused(rule, path)
            os.symlink(target, name, dir_fd=destination_fd)
            self.links += 1
        else:
            raise TreeCopyRefused(ArchiveRule.SPECIAL_FILE, path)


def _inside(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def copy_tree_nofollow(
    source: Path, destination: Path, *, exclude_top: frozenset[str], max_bytes: int
) -> TreeCopyReport:
    """Copy ``source`` to the new directory ``destination`` without following
    any link (see the module docstring). ``exclude_top`` names top-level
    entries of ``source`` that are left out, whatever their type.
    ``destination`` must not exist; its parent must, outside ``source``."""

    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    if not isinstance(exclude_top, frozenset) or not all(
        type(name) is str for name in exclude_top
    ):
        raise ValueError("exclude_top must be a frozenset of names")
    directory_flags, file_flags = _flags()
    source_path = os.path.abspath(os.fspath(source))
    destination_path = os.path.abspath(os.fspath(destination))
    parent = os.path.dirname(destination_path)
    if _inside(os.path.realpath(parent), os.path.realpath(source_path)):
        raise ValueError("the destination must lie outside the source tree")
    copier = _Copy(directory_flags, file_flags, max_bytes)
    source_fd = _open_root(Path(source_path), directory_flags)
    try:
        os.mkdir(destination_path, 0o700)
        try:
            destination_fd = os.open(destination_path, directory_flags)
            try:
                os.fchmod(destination_fd, _DIRECTORY_MODE)
                copier.directory(source_fd, destination_fd, (), exclude_top)
            finally:
                os.close(destination_fd)
        except BaseException:
            _remove_created(destination_path, directory_flags)
            raise
    finally:
        os.close(source_fd)
    return TreeCopyReport(files=copier.files, bytes=copier.bytes, links=copier.links)


def _remove_created(path: str, directory_flags: int) -> None:
    """Remove a partial copy; it holds only what the copy created."""

    try:
        root = os.open(path, directory_flags)
    except OSError:
        return
    try:
        _remove_entries(root, frozenset(), directory_flags)
    except (OSError, SubmissionTreeChangedError):
        return
    finally:
        os.close(root)
    try:
        os.rmdir(path)
    except OSError:
        return


# ---------- digest ----------


def _frame(*fields: bytes) -> bytes:
    return b"".join(len(field).to_bytes(8, "big") + field for field in fields)


class _Digest:
    def __init__(self, directory_flags: int, file_flags: int) -> None:
        self.directory_flags = directory_flags
        self.file_flags = file_flags
        self.records: list[tuple[bytes, bytes]] = []

    def directory(self, directory_fd: int, prefix: tuple[str, ...]) -> None:
        before = os.fstat(directory_fd)
        names = _sorted_names(directory_fd)
        for name in names:
            self.entry(directory_fd, prefix, name)
        _check_directory_unchanged(directory_fd, before, names, "/".join(prefix))

    def entry(self, directory_fd: int, prefix: tuple[str, ...], name: str) -> None:
        path = _join(prefix, name)
        if len(prefix) >= MAX_TREE_DEPTH:
            raise TreeCopyRefused(ArchiveRule.PATH_TOO_LONG, path)
        key = os.fsencode(path)
        listed = _lstat_at(directory_fd, name, path)
        mode = listed.st_mode
        bits = f"{stat.S_IMODE(mode):04o}".encode("ascii")
        if stat.S_ISDIR(mode):
            self.records.append((key, _frame(key, b"directory", bits)))
            child = _open_directory_at(
                directory_fd, name, listed, path, self.directory_flags
            )
            try:
                self.directory(child, (*prefix, name))
            finally:
                os.close(child)
        elif stat.S_ISREG(mode):
            hasher = hashlib.sha256()
            size = _read_regular(
                directory_fd, name, listed, path, self.file_flags, hasher.update
            )
            self.records.append(
                (
                    key,
                    _frame(
                        key,
                        b"file",
                        bits,
                        str(size).encode("ascii"),
                        hasher.hexdigest().encode("ascii"),
                    ),
                )
            )
        elif stat.S_ISLNK(mode):
            target = os.readlink(os.fsencode(name), dir_fd=directory_fd)
            again = _lstat_at(directory_fd, name, path)
            if not _same_content_state(listed, again):
                raise SubmissionTreeChangedError(
                    f"a symlink changed while the tree was read: {path!r}"
                )
            # A link's own permission bits depend on the file system, so
            # only its target is bound.
            self.records.append((key, _frame(key, b"symlink", target)))
        else:
            self.records.append((key, _frame(key, b"other", bits)))


def tree_digest_nofollow(root: Path) -> str:
    """Return ``"sha256:<hex>"`` over every entry below ``root``: relative
    path, type, permission bits, and the link target (links) or size and
    content sha256 (regular files), in byte order of the paths. Empty
    directories are included; nothing is read through a link."""

    directory_flags, file_flags = _flags()
    root_fd = _open_root(Path(root), directory_flags)
    try:
        digest = _Digest(directory_flags, file_flags)
        digest.directory(root_fd, ())
    finally:
        os.close(root_fd)
    hasher = hashlib.sha256(_DIGEST_DOMAIN)
    for _key, record in sorted(digest.records):
        hasher.update(_frame(record))
    return DIGEST_PREFIX + hasher.hexdigest()


# ---------- removal and permissions ----------


def _chmod_nofollow(directory_fd: int, name: str, mode: int, listed: os.stat_result) -> None:
    """Change the permission bits of a listed entry that is not a link,
    without following a link if the entry was swapped for one."""

    try:
        os.chmod(name, mode, dir_fd=directory_fd, follow_symlinks=False)
        return
    except NotImplementedError:
        pass
    path_flag = getattr(os, "O_PATH", 0)
    if not path_flag:
        raise OSError("changing a mode without following links is not supported here")
    descriptor = os.open(
        name,
        path_flag | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        dir_fd=directory_fd,
    )
    try:
        if not _same_object(listed, os.fstat(descriptor)):
            raise SubmissionTreeChangedError(
                f"an entry was replaced while its mode was changed: {name!r}"
            )
        # The descriptor names the opened inode itself, not a path that a
        # link could redirect.
        os.chmod(f"/proc/self/fd/{descriptor}", mode)
    finally:
        os.close(descriptor)


_DIRECTORY_OWNER_BITS = stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR


def _ensure_directory_open(directory_fd: int, name: str, listed: os.stat_result) -> None:
    """Give an owned directory owner read, write and search permission so it
    can be listed and emptied."""

    if listed.st_uid == os.geteuid() and (
        stat.S_IMODE(listed.st_mode) & _DIRECTORY_OWNER_BITS != _DIRECTORY_OWNER_BITS
    ):
        _chmod_nofollow(
            directory_fd, name, stat.S_IMODE(listed.st_mode) | _DIRECTORY_OWNER_BITS, listed
        )


def _identity(listed: os.stat_result) -> tuple[int, int]:
    return (listed.st_dev, listed.st_ino)


@dataclass
class _Level:
    """One directory of an iterative walk: its name in its parent (empty for
    the root), its identity, and the names still to visit."""

    name: str
    identity: tuple[int, int]
    pending: list[str]


def _climb(
    directory_fd: int, parent: _Level, directory_flags: int, root_fd: int, at_root: bool
) -> int:
    """Return a descriptor for the parent of the open directory, checked
    against the identity recorded on the way down. The walk keeps one
    descriptor below the root, so neither the depth of a tree nor the
    descriptor limit bounds it."""

    if at_root:
        return root_fd
    upper = os.open("..", directory_flags, dir_fd=directory_fd)
    if _identity(os.fstat(upper)) != parent.identity:
        os.close(upper)
        raise SubmissionTreeChangedError(
            "a directory was moved while the tree was walked"
        )
    return upper


def _walk_directories(
    root_fd: int,
    keep: frozenset[str],
    directory_flags: int,
    *,
    visit: Callable[[int, str, os.stat_result, tuple[str, ...]], bool],
    leave: Callable[[int, str], None],
) -> None:
    """Walk the tree below ``root_fd`` without recursion and without a
    descriptor per level. ``visit(directory_fd, name, listed, prefix)`` sees
    every entry (top-level names in ``keep`` are skipped) and returns whether
    to descend into it, which is done only for a real directory opened
    without following a link; ``leave(parent_fd, name)`` runs after a
    directory's entries have all been visited."""

    levels = [_Level("", _identity(os.fstat(root_fd)), _sorted_names(root_fd)[::-1])]
    current = root_fd
    try:
        while levels:
            level = levels[-1]
            prefix = tuple(item.name for item in levels[1:])
            if level.pending:
                name = level.pending.pop()
                if len(levels) == 1 and name in keep:
                    continue
                listed = _lstat_at(current, name, _join(prefix, name))
                if not visit(current, name, listed, prefix):
                    continue
                listed = _lstat_at(current, name, _join(prefix, name))
                if not stat.S_ISDIR(listed.st_mode):
                    raise SubmissionTreeChangedError(
                        f"a directory was replaced while the tree was walked: "
                        f"{_join(prefix, name)!r}"
                    )
                child = _open_directory_at(
                    current, name, listed, _join(prefix, name), directory_flags
                )
                if current != root_fd:
                    os.close(current)
                current = child
                levels.append(_Level(name, _identity(listed), _sorted_names(child)[::-1]))
                continue
            levels.pop()
            if not levels:
                break
            upper = _climb(current, levels[-1], directory_flags, root_fd, len(levels) == 1)
            os.close(current)
            current = upper
            leave(current, level.name)
    finally:
        if current != root_fd:
            os.close(current)


def _remove_entries(directory_fd: int, keep: frozenset[str], directory_flags: int) -> None:
    """Remove every entry of an open directory except ``keep``; descend only
    into real directories and unlink everything else, links included."""

    def visit(
        parent_fd: int, name: str, listed: os.stat_result, _prefix: tuple[str, ...]
    ) -> bool:
        if stat.S_ISDIR(listed.st_mode):
            _ensure_directory_open(parent_fd, name, listed)
            return True
        os.unlink(name, dir_fd=parent_fd)
        return False

    def leave(parent_fd: int, name: str) -> None:
        os.rmdir(name, dir_fd=parent_fd)

    _walk_directories(directory_fd, keep, directory_flags, visit=visit, leave=leave)


def empty_directory_except(root: Path, *, keep: frozenset[str]) -> None:
    """Remove every entry of ``root`` whose name is not in ``keep``. Links
    are unlinked, never followed; ``root`` itself must be a real directory
    and is kept."""

    if not isinstance(keep, frozenset) or not all(type(name) is str for name in keep):
        raise ValueError("keep must be a frozenset of names")
    directory_flags, _file_flags = _flags()
    root_fd = _open_root(Path(root), directory_flags)
    try:
        _remove_entries(root_fd, keep, directory_flags)
    finally:
        os.close(root_fd)


def _check_owner(listed: os.stat_result, path: str) -> None:
    if listed.st_uid != os.geteuid():
        raise PermissionError(f"an entry is owned by another user: {path or '.'!r}")


def _make_writable(directory_fd: int, directory_flags: int) -> None:
    def visit(
        parent_fd: int, name: str, listed: os.stat_result, prefix: tuple[str, ...]
    ) -> bool:
        path = _join(prefix, name)
        _check_owner(listed, path)
        mode = listed.st_mode
        if stat.S_ISLNK(mode):
            return False
        if stat.S_ISDIR(mode):
            wanted = stat.S_IMODE(mode) | _DIRECTORY_OWNER_BITS
            if wanted != stat.S_IMODE(mode):
                _chmod_nofollow(parent_fd, name, wanted, listed)
            return True
        wanted = stat.S_IMODE(mode) | stat.S_IWUSR
        if wanted != stat.S_IMODE(mode):
            _chmod_nofollow(parent_fd, name, wanted, listed)
        return False

    def leave(_parent_fd: int, _name: str) -> None:
        return None

    _walk_directories(directory_fd, frozenset(), directory_flags, visit=visit, leave=leave)


def make_owner_writable(root: Path) -> None:
    """Add owner write permission to every entry of the tree at ``root``
    (owner read, write and search to directories, ``root`` included), so the
    process can remove it. Links are skipped and never followed. Raises
    ``PermissionError`` for an entry the process's user does not own."""

    directory_flags, _file_flags = _flags()
    root_path = os.path.abspath(os.fspath(root))
    listed = os.stat(root_path, follow_symlinks=False)
    if not stat.S_ISDIR(listed.st_mode):
        raise NotADirectoryError(
            f"the tree root must be a real directory, not a link: {root_path!r}"
        )
    _check_owner(listed, "")
    parent_fd = os.open(os.path.dirname(root_path) or "/", directory_flags)
    try:
        name = os.path.basename(root_path)
        wanted = stat.S_IMODE(listed.st_mode) | _DIRECTORY_OWNER_BITS
        if wanted != stat.S_IMODE(listed.st_mode):
            _chmod_nofollow(parent_fd, name, wanted, listed)
            listed = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        root_fd = _open_directory_at(parent_fd, name, listed, ".", directory_flags)
    finally:
        os.close(parent_fd)
    try:
        _make_writable(root_fd, directory_flags)
    finally:
        os.close(root_fd)


__all__ = [
    "DIGEST_PREFIX",
    "MAX_TREE_DEPTH",
    "TREE_WALK_REFUSALS",
    "TreeCopyRefused",
    "TreeCopyReport",
    "copy_tree_nofollow",
    "empty_directory_except",
    "make_owner_writable",
    "tree_digest_nofollow",
]
