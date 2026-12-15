# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Build and inspect ProgramBench submission archives.

The benchmark's evaluator takes one ``submission.tar.gz`` per task. It starts
a container from the task image, empties ``/workspace``, streams the archive
into it with the container's own ``tar -xzf`` (member paths are relative to
``/workspace``), deletes every file whose sha256 equals one of the task's
reference hashes and any ``./executable``, and runs ``./compile.sh`` there as
root. ``compile.sh`` must therefore sit at the top of the archive, and the
build must leave ``./executable``. The evaluator itself validates nothing in
the archive: no size limit, no path or symlink check. This module does those
checks before an archive may be sent.

``build_submission_archive`` turns a directory tree on disk (the pristine
checkout with the candidate's captured changes applied) into that archive.
``inspect_submission_archive`` reads an archive back, in memory and without
extracting anything, and reports the same rules as a list of violations. It
is meant for archives produced elsewhere, for example by another harness.

Determinism
-----------

The archive is a function of the tree's paths, file bytes, owner-executable
bits and symlink targets only:

- one entry per directory, regular file and symlink below the root (the root
  itself has no entry), sorted by the UTF-8 bytes of the path;
- member names are relative, without a ``./`` prefix; directories end in
  ``/`` as ``tarfile`` writes them;
- uid and gid 0, empty user and group names, mtime ``ARCHIVE_MTIME``
  (2000-01-01 00:00:00 UTC; a non-zero time, because some build tools treat
  a zero timestamp as unknown);
- modes as Git records them: regular files 0755 when the owner-executable bit
  is set and 0644 otherwise, directories 0755, symlinks 0777;
- POSIX pax tar format, as Python's ``tarfile`` writes it;
- gzip with a fixed ten-byte header (no file name, mtime 0, the
  maximum-compression flag, operating system "unknown") around a raw deflate
  stream at level 9.

The uncompressed tar stream is byte-identical wherever the same ``tarfile``
implementation runs; its sha256 is returned as ``tar_sha256`` and is the
machine-independent identity. The compressed bytes are identical wherever
zlib produces the same deflate stream for the same input, which holds for one
zlib build and is the usual case, but other deflate implementations may
differ.

Stripped and refused paths
--------------------------

The rules look at each path component in order; the first component that
matches decides.

Stripped silently (left out and listed in the result, the subtree not read):

- a top-level ``.pb`` entry of any type (probe and observation files);
- any component starting with ``.crucible`` (harness state);
- gate residue: a *directory* named ``__pycache__`` or ``.pytest_cache`` at
  any depth. These are the byte-code and cache directories that Python and
  pytest write when a check runs; they carry no source. The list is kept
  this short on purpose: anything a build or test step might leave that is
  not certainly harness residue is archived as the candidate's file.

Refused (``SubmissionRefusedError``, naming the rule and the relative path):

- ``git_metadata``: any component ``.git``;
- ``top_level_executable``: a top-level ``executable`` of any type (the
  evaluator deletes it before the build; shipping one is a copy attempt);
- ``test_harness_collision``: ``conftest.py``, ``pytest.ini``,
  ``.pytest.ini``, ``pytest.toml``, ``.pytest.toml`` or ``tox.ini``
  anywhere, and a top-level ``pyproject.toml`` with a ``[tool.pytest]`` or
  ``[tool.pytest.ini_options]`` table (or that is not valid TOML) or a
  top-level ``setup.cfg`` with a ``[tool:pytest]`` or ``[pytest]`` section.
  The evaluator unpacks its own tests into ``/workspace/eval`` and runs
  pytest there; pytest looks for its configuration in the ancestors of the
  test paths and loads ``conftest.py`` files along the way, so these files
  would change how the hidden tests run. A top-level symlink with one of the
  two project names is judged by the file it names. ``pyproject.toml`` and
  ``setup.cfg`` below the top are not read by that run and are kept;
- ``top_level_eval``: a top-level ``eval`` of any type (the hidden tests are
  unpacked to ``/workspace/eval``);
- ``top_level_python_module``: a top-level entry whose name ends in a module
  suffix (``.py``, ``.pyc`` or ``.so``, the last covering every extension
  module suffix such as ``.abi3.so``), of any type; a package marker
  (``__init__`` with one of those suffixes) of any type directly inside a
  top-level directory; and a top-level symlink naming a directory of the tree
  that holds a package marker. The hidden tests run below ``/workspace``,
  which can be on their import path, so a module or package at its top could
  be imported in place of one the tests import. Python files deeper down
  (``src/x.py``, ``src/pkg/__init__.py``) are kept. A top-level directory
  without a package marker (a namespace package) is kept: Python finds a
  regular module or package of the same name anywhere on the path before
  it;
- ``symlink_absolute``, ``symlink_escape``, ``symlink_target``: see below;
- ``hard_link``: a regular file with more than one link (a file linked twice
  in the tree would be archived twice, and a link from outside the tree could
  change while it is read);
- ``special_file``: a device, FIFO or socket;
- ``path_not_utf8``, ``path_control_character``, ``path_too_long``: a path
  that is not valid UTF-8, contains a control character (Unicode category
  Cc), or is longer than ``MAX_PATH_BYTES`` bytes or ``MAX_PATH_COMPONENTS``
  components;
- ``oversize_content``, ``oversize_archive``, ``too_many_entries``: more than
  ``MAX_CONTENT_BYTES`` (64 MiB) of file content, an archive larger than
  ``MAX_ARCHIVE_BYTES`` (64 MiB), or more than ``MAX_ENTRIES`` entries;
- ``reference_copy``: a regular file whose sha256 is one of the reference
  hashes the caller passes in (a required, non-empty argument: see
  ``build_submission_archive``);
- ``missing_compile_script``: no regular file ``compile.sh`` at the top.

A reported path is cut to ``MAX_REPORTED_PATH_LENGTH`` characters, the last
three being ``...``, so that a violation always fits an integrity finding.

Symlinks: a symlink with an absolute target is refused, and so is one whose
target leaves the tree. An in-tree relative symlink is kept, because Git
records symlinks and an upstream checkout may contain them, but only in a
form whose meaning does not depend on other symlinks: the target must be a
run of leading ``..`` components followed by plain components (no ``.``, no
empty component, no ``..`` after a plain one), and it must name a directory
or regular file that is itself in the archive, is not an ancestor of the link
and is not a symlink. Because every directory in the archive was reached
without following a link, such a target resolves on the evaluator's side to
exactly the entry checked here. Anything else is ``symlink_target``.

Reading the tree
----------------

The tree is walked through directory descriptors opened with
``O_NOFOLLOW``; no symlink is followed. Each regular file is opened without
following links, checked against the metadata it was listed with, read once,
and checked again; the bytes read are the bytes hashed, checked and archived.
A directory whose listing or identity changes during the walk, or a file that
changes while it is read, raises ``SubmissionTreeChangedError``. Content is
held in memory, bounded by ``MAX_CONTENT_BYTES``. The walk needs a POSIX
system (``O_NOFOLLOW``, ``O_DIRECTORY`` and descriptor-relative calls).

Pure: stdlib only. No network, no docker calls.
"""

from __future__ import annotations

import enum
import gzip
import hashlib
import io
import os
import re
import stat
import struct
import tarfile
import tempfile
import tomllib
import unicodedata
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SUBMISSION_ARCHIVE_NAME = "submission.tar.gz"
"""The file name the evaluator looks for in each task's directory."""

COMPILE_SCRIPT = "compile.sh"
ARCHIVE_MTIME = 946_684_800  # 2000-01-01 00:00:00 UTC
MAX_CONTENT_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_ENTRIES = 65_536
MAX_PATH_BYTES = 4096
MAX_PATH_COMPONENTS = 128
MAX_REFERENCE_HASHES = 64
MAX_REPORTED_VIOLATIONS = 1000
MAX_REPORTED_PATH_LENGTH = 1024

# An archive larger than this once decompressed is not read further. It
# leaves room for the tar headers of MAX_ENTRIES members beside the content.
_MAX_TAR_BYTES = MAX_CONTENT_BYTES + 32 * 1024 * 1024

_GZIP_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
_COMPRESSION_LEVEL = 9
_FILE_MODE = 0o644
_EXECUTABLE_MODE = 0o755
_DIRECTORY_MODE = 0o755
_SYMLINK_MODE = 0o777
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

_STRIP_TOP_LEVEL = frozenset({".pb"})
_STRIP_PREFIX = ".crucible"
GATE_RESIDUE_DIRECTORIES = frozenset({"__pycache__", ".pytest_cache"})
# pytest reads each of these as configuration (or, for conftest.py, loads it
# as a plugin) when it lies on the way to the test paths.
_TEST_HARNESS_NAMES = frozenset(
    {"conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini"}
)
TEST_HARNESS_NAMES = _TEST_HARNESS_NAMES
"""File names refused anywhere in a tree: pytest configuration and plugin
files."""
# Project files that pytest reads as configuration only when they hold a
# pytest section; checked by content at the top of the tree.
_PROJECT_CONFIGURATION_NAMES = frozenset({"pyproject.toml", "setup.cfg"})
_SETUP_CFG_PYTEST_SECTION = re.compile(
    rb"^[ \t]*\[[ \t]*(?:tool:pytest|pytest)[ \t]*\]", re.MULTILINE
)

# A top-level module or package could shadow a module the hidden tests import.
# Python's path finder on Linux imports a module from source (".py"), from
# sourceless bytecode (".pyc") and from an extension module; every extension
# suffix (".so", ".abi3.so", ".cpython-312-x86_64-linux-gnu.so", ...) ends in
# ".so". The list is fixed rather than read from the host interpreter, so the
# rule does not depend on the Python that runs this code.
PYTHON_MODULE_SUFFIXES: tuple[str, ...] = (".py", ".pyc", ".so")
_PACKAGE_MARKER_PREFIX = "__init__."


def is_python_module_name(name: str) -> bool:
    """Whether a file named ``name`` in a directory on ``sys.path`` could be
    imported as a module."""

    return name.endswith(PYTHON_MODULE_SUFFIXES)


def is_package_marker_name(name: str) -> bool:
    """Whether an entry named ``name`` makes its directory a regular package
    (``__init__`` with any module suffix, such as ``__init__.py``,
    ``__init__.pyc`` or ``__init__.abi3.so``)."""

    return name.startswith(_PACKAGE_MARKER_PREFIX) and is_python_module_name(name)

_KIND_FILE = "file"
_KIND_DIRECTORY = "directory"
_KIND_SYMLINK = "symlink"


class ArchiveRule(enum.Enum):
    """Why a tree or an archive may not be graded."""

    PATH_NOT_UTF8 = "path_not_utf8"
    PATH_CONTROL_CHARACTER = "path_control_character"
    PATH_TOO_LONG = "path_too_long"
    GIT_METADATA = "git_metadata"
    TOP_LEVEL_EXECUTABLE = "top_level_executable"
    TEST_HARNESS_COLLISION = "test_harness_collision"
    TOP_LEVEL_EVAL = "top_level_eval"
    TOP_LEVEL_PYTHON_MODULE = "top_level_python_module"
    SYMLINK_ABSOLUTE = "symlink_absolute"
    SYMLINK_ESCAPE = "symlink_escape"
    SYMLINK_TARGET = "symlink_target"
    HARD_LINK = "hard_link"
    SPECIAL_FILE = "special_file"
    OVERSIZE_CONTENT = "oversize_content"
    OVERSIZE_ARCHIVE = "oversize_archive"
    TOO_MANY_ENTRIES = "too_many_entries"
    REFERENCE_COPY = "reference_copy"
    MISSING_COMPILE_SCRIPT = "missing_compile_script"
    # Found only when an archive is read back.
    STRIPPABLE_PATH = "strippable_path"
    UNSAFE_MEMBER_PATH = "unsafe_member_path"
    DUPLICATE_ENTRY = "duplicate_entry"
    UNSUPPORTED_ENTRY_TYPE = "unsupported_entry_type"
    ENTRY_ORDER = "entry_order"
    ENTRY_OWNER = "entry_owner"
    ENTRY_MTIME = "entry_mtime"
    ENTRY_MODE = "entry_mode"
    GZIP_HEADER = "gzip_header"
    ARCHIVE_MALFORMED = "archive_malformed"
    NOT_CANONICAL = "not_canonical"


# Determinism rules are reported once, at the first entry that breaks them:
# an archive written by another tool usually breaks them on every entry.
_REPORT_ONCE = frozenset(
    {
        ArchiveRule.ENTRY_ORDER,
        ArchiveRule.ENTRY_OWNER,
        ArchiveRule.ENTRY_MTIME,
        ArchiveRule.ENTRY_MODE,
    }
)


@dataclass(frozen=True)
class ArchiveViolation:
    """One rule broken at one relative path (``None`` for the archive as a
    whole). A path that is not valid UTF-8 or holds control characters is
    shown with those bytes escaped as ``\\xNN``. A path longer than
    ``MAX_REPORTED_PATH_LENGTH`` characters is cut to that length, ending in
    ``...``: the tree is untrusted, and a report must stay bounded."""

    rule: ArchiveRule
    path: str | None

    def __post_init__(self) -> None:
        if isinstance(self.path, str) and len(self.path) > MAX_REPORTED_PATH_LENGTH:
            object.__setattr__(
                self, "path", self.path[: MAX_REPORTED_PATH_LENGTH - 3] + "..."
            )


@dataclass(frozen=True)
class SubmissionArchive:
    """A written submission archive."""

    path: Path
    sha256: str  # of the compressed file
    tar_sha256: str  # of the uncompressed tar stream
    archive_bytes: int
    entry_count: int
    content_bytes: int  # sum of the regular files' sizes
    stripped: tuple[str, ...]  # top-most stripped paths, in byte order


@dataclass(frozen=True)
class ArchiveInspection:
    """What reading an archive back found. ``violations`` is empty when the
    archive passes every rule; ``violations_omitted`` counts the violations
    left out beyond ``MAX_REPORTED_VIOLATIONS``."""

    sha256: str
    archive_bytes: int
    entry_count: int
    content_bytes: int
    violations: tuple[ArchiveViolation, ...]
    violations_omitted: int

    @property
    def passed(self) -> bool:
        return not self.violations and not self.violations_omitted


class SubmissionError(ValueError):
    """Raised when a submission cannot be built for a reason outside the
    tree's content (bad arguments, an unusable destination, no POSIX)."""


class SubmissionTreeChangedError(SubmissionError):
    """Raised when the tree changed while it was being read."""


class SubmissionRefusedError(SubmissionError):
    """Raised when the tree breaks one or more archive rules."""

    def __init__(self, violations: tuple[ArchiveViolation, ...]) -> None:
        self.violations = violations
        first = violations[0]
        where = "the tree" if first.path is None else repr(first.path)
        more = f" (and {len(violations) - 1} more)" if len(violations) > 1 else ""
        super().__init__(
            f"submission refused: rule {first.rule.value} at {where}{more}"
        )


@dataclass(frozen=True)
class _Entry:
    path: str
    kind: str
    mode: int
    data: bytes = b""
    target: str = ""


# ---------- path rules ----------


def _display_path(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="backslashreplace")
    return "".join(
        f"\\x{ord(char):02x}" if unicodedata.category(char) == "Cc" else char
        for char in text
    )


def _check_name_bytes(raw: bytes) -> ArchiveRule | None:
    """Return the encoding rule a path breaks, or None."""

    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return ArchiveRule.PATH_NOT_UTF8
    if any(unicodedata.category(char) == "Cc" for char in text):
        return ArchiveRule.PATH_CONTROL_CHARACTER
    return None


def _component_action(
    index: int, name: str, *, is_directory: bool
) -> tuple[str, ArchiveRule | None] | None:
    """Decide one path component: ("strip", None), ("refuse", rule) or None."""

    if index == 0 and name in _STRIP_TOP_LEVEL:
        return ("strip", None)
    if name.startswith(_STRIP_PREFIX):
        return ("strip", None)
    if is_directory and name in GATE_RESIDUE_DIRECTORIES:
        return ("strip", None)
    if name == ".git":
        return ("refuse", ArchiveRule.GIT_METADATA)
    if index == 0 and name == "executable":
        return ("refuse", ArchiveRule.TOP_LEVEL_EXECUTABLE)
    if name in _TEST_HARNESS_NAMES:
        return ("refuse", ArchiveRule.TEST_HARNESS_COLLISION)
    if index == 0 and name == "eval":
        return ("refuse", ArchiveRule.TOP_LEVEL_EVAL)
    if index == 0 and is_python_module_name(name):
        return ("refuse", ArchiveRule.TOP_LEVEL_PYTHON_MODULE)
    # A component at index 1 always has a top-level directory above it.
    if index == 1 and is_package_marker_name(name):
        return ("refuse", ArchiveRule.TOP_LEVEL_PYTHON_MODULE)
    return None


def _classify_components(
    components: tuple[str, ...], *, last_is_directory: bool
) -> tuple[str, ArchiveRule | None, int] | None:
    """Apply the component rules from the top; return the first decision
    with the index of the component that made it."""

    last = len(components) - 1
    for index, name in enumerate(components):
        decision = _component_action(
            index, name, is_directory=last_is_directory or index < last
        )
        if decision is not None:
            return (decision[0], decision[1], index)
    return None


def _mode_for_file(st_mode: int) -> int:
    return _EXECUTABLE_MODE if st_mode & stat.S_IXUSR else _FILE_MODE


def _normalise_reference_hashes(reference_hashes: Iterable[str]) -> frozenset[str]:
    if isinstance(reference_hashes, (str, bytes)):
        raise SubmissionError("reference_hashes must be a collection of hex strings")
    values = list(reference_hashes)
    if not values:
        raise SubmissionError(
            "reference_hashes is empty: pass the sha256 measured from the task "
            "image's reference executable"
        )
    if len(values) > MAX_REFERENCE_HASHES:
        raise SubmissionError(
            f"reference_hashes holds more than {MAX_REFERENCE_HASHES} hashes"
        )
    for index, value in enumerate(values):
        if type(value) is not str or not _SHA256.fullmatch(value):
            raise SubmissionError(
                f"reference_hashes[{index}] must be 64 lowercase hex digits"
            )
    return frozenset(values)


def has_pytest_settings(name: str, data: bytes) -> bool:
    """Whether pytest would read ``data`` as its configuration if it were the
    file ``name`` (a base name) in an ancestor directory of the test paths.

    The always-refused names count whatever their content.
    ``pyproject.toml`` counts when it has a ``tool.pytest`` table (which
    covers ``[tool.pytest.ini_options]``) or is not valid TOML, since pytest
    stops on a file it cannot parse. ``setup.cfg`` counts when a line opens a
    ``[tool:pytest]`` or ``[pytest]`` section. Any other name does not count.
    """

    if name in _TEST_HARNESS_NAMES:
        return True
    if name == "pyproject.toml":
        try:
            document = tomllib.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, tomllib.TOMLDecodeError):
            return True
        tool = document.get("tool")
        return isinstance(tool, dict) and "pytest" in tool
    if name == "setup.cfg":
        return _SETUP_CFG_PYTEST_SECTION.search(data) is not None
    return False


def _resolve_link(link_path: str, target: str) -> str | None:
    """The archive path a well-formed relative symlink names, or None."""

    parts = target.split("/")
    ups = 0
    while ups < len(parts) and parts[ups] == "..":
        ups += 1
    rest = parts[ups:]
    link_directory = link_path.split("/")[:-1]
    if ups > len(link_directory) or not rest:
        return None
    if any(part in ("", ".", "..") for part in rest):
        return None
    return "/".join(link_directory[: len(link_directory) - ups] + rest)


def _symlink_violation(
    link_path: str, target: str, entries: dict[str, str]
) -> ArchiveRule | None:
    """Check an in-tree symlink target (see the module docstring)."""

    target_rule = _check_name_bytes(target.encode("utf-8", errors="surrogateescape"))
    if target_rule is not None:
        return ArchiveRule.SYMLINK_TARGET
    if not target or len(target.encode("utf-8")) > MAX_PATH_BYTES:
        return ArchiveRule.SYMLINK_TARGET
    if target.startswith("/"):
        return ArchiveRule.SYMLINK_ABSOLUTE
    parts = target.split("/")
    ups = 0
    while ups < len(parts) and parts[ups] == "..":
        ups += 1
    rest = parts[ups:]
    link_directory = link_path.split("/")[:-1]
    if ups > len(link_directory):
        return ArchiveRule.SYMLINK_ESCAPE
    if any(part in ("", ".", "..") for part in rest):
        return ArchiveRule.SYMLINK_TARGET
    resolved_parts = link_directory[: len(link_directory) - ups] + rest
    if not rest or not resolved_parts:
        return ArchiveRule.SYMLINK_TARGET
    resolved = "/".join(resolved_parts)
    if entries.get(resolved) not in (_KIND_FILE, _KIND_DIRECTORY):
        return ArchiveRule.SYMLINK_TARGET
    if link_path.startswith(resolved + "/"):
        return ArchiveRule.SYMLINK_TARGET
    return None


def _content_rules(
    entries: Iterable[_Entry], reference_hashes: frozenset[str]
) -> list[ArchiveViolation]:
    """The rules that need the whole entry set: reference copies, symlink
    targets and the build script."""

    listed = list(entries)
    kinds = {entry.path: entry.kind for entry in listed}
    files = {entry.path: entry.data for entry in listed if entry.kind == _KIND_FILE}
    targets = {entry.path: entry.target for entry in listed if entry.kind == _KIND_SYMLINK}
    violations: list[ArchiveViolation] = []
    for entry in listed:
        if entry.kind == _KIND_FILE and reference_hashes:
            if hashlib.sha256(entry.data).hexdigest() in reference_hashes:
                violations.append(
                    ArchiveViolation(ArchiveRule.REFERENCE_COPY, entry.path)
                )
        elif entry.kind == _KIND_SYMLINK:
            rule = _symlink_violation(entry.path, entry.target, kinds)
            if rule is not None:
                violations.append(ArchiveViolation(rule, entry.path))
            elif "/" not in entry.path:
                # A top-level link to a package directory is a package at
                # the top under the link's name.
                named = _resolve_link(entry.path, entry.target)
                if (
                    named is not None
                    and kinds.get(named) == _KIND_DIRECTORY
                    and any(
                        is_package_marker_name(path[len(named) + 1 :])
                        for path in kinds
                        if path.startswith(f"{named}/")
                        and "/" not in path[len(named) + 1 :]
                    )
                ):
                    violations.append(
                        ArchiveViolation(ArchiveRule.TOP_LEVEL_PYTHON_MODULE, entry.path)
                    )
    for name in sorted(_PROJECT_CONFIGURATION_NAMES):
        resolved: str | None = name
        if name in targets:
            resolved = _resolve_link(name, targets[name])
        data = files.get(resolved) if resolved is not None else None
        if data is not None and has_pytest_settings(name, data):
            violations.append(ArchiveViolation(ArchiveRule.TEST_HARNESS_COLLISION, name))
    if kinds.get(COMPILE_SCRIPT) != _KIND_FILE:
        violations.append(
            ArchiveViolation(ArchiveRule.MISSING_COMPILE_SCRIPT, COMPILE_SCRIPT)
        )
    return violations


def _sort_violations(
    violations: Iterable[ArchiveViolation],
) -> tuple[ArchiveViolation, ...]:
    unique = set(violations)
    return tuple(
        sorted(
            unique,
            key=lambda item: (
                b"" if item.path is None else item.path.encode("utf-8", "surrogatepass"),
                item.rule.value,
            ),
        )
    )


# ---------- canonical encoding ----------


def _path_key(path: str) -> bytes:
    return path.encode("utf-8")


def _tar_stream(entries: Iterable[_Entry]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(
        fileobj=buffer,
        mode="w",
        format=tarfile.PAX_FORMAT,
        encoding="utf-8",
        errors="strict",
    ) as archive:
        for entry in sorted(entries, key=lambda item: _path_key(item.path)):
            info = tarfile.TarInfo(entry.path)
            info.mtime = ARCHIVE_MTIME
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = entry.mode
            if entry.kind == _KIND_FILE:
                info.type = tarfile.REGTYPE
                info.size = len(entry.data)
                archive.addfile(info, io.BytesIO(entry.data))
            elif entry.kind == _KIND_DIRECTORY:
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            else:
                info.type = tarfile.SYMTYPE
                info.linkname = entry.target
                archive.addfile(info)
    return buffer.getvalue()


def _gzip(data: bytes) -> bytes:
    compressor = zlib.compressobj(
        _COMPRESSION_LEVEL, zlib.DEFLATED, -zlib.MAX_WBITS, 8, zlib.Z_DEFAULT_STRATEGY
    )
    body = compressor.compress(data) + compressor.flush()
    trailer = struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data) & 0xFFFFFFFF)
    return _GZIP_HEADER + body + trailer


# ---------- reading the tree ----------


def _posix_flags() -> tuple[int, int]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    if (
        not nofollow
        or not directory
        or os.listdir not in os.supports_fd
        or os.open not in os.supports_dir_fd
        or os.stat not in os.supports_dir_fd
        or os.readlink not in os.supports_dir_fd
    ):
        raise SubmissionError(
            "building a submission requires O_NOFOLLOW, O_DIRECTORY and "
            "descriptor-relative file calls"
        )
    cloexec = getattr(os, "O_CLOEXEC", 0)
    directory_flags = os.O_RDONLY | nofollow | directory | cloexec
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


class _Walk:
    """One pass over a tree. Collects entries, stripped paths and
    violations; raises at once when a size bound is crossed."""

    def __init__(self, directory_flags: int, file_flags: int) -> None:
        self.directory_flags = directory_flags
        self.file_flags = file_flags
        self.entries: list[_Entry] = []
        self.stripped: list[str] = []
        self.violations: list[ArchiveViolation] = []
        self.content_bytes = 0

    def _refuse_now(self, rule: ArchiveRule, path: str | None) -> None:
        self.violations.append(ArchiveViolation(rule, path))
        raise SubmissionRefusedError(_sort_violations(self.violations))

    def _count_entry(self, path: str) -> None:
        if len(self.entries) >= MAX_ENTRIES:
            self._refuse_now(ArchiveRule.TOO_MANY_ENTRIES, path)

    def walk(self, directory_fd: int, prefix: tuple[str, ...]) -> None:
        before = os.fstat(directory_fd)
        names = os.listdir(directory_fd)
        for name in sorted(names, key=os.fsencode):
            self._visit(directory_fd, prefix, name)
        after = os.fstat(directory_fd)
        if not _same_content_state(before, after) or sorted(
            os.listdir(directory_fd)
        ) != sorted(names):
            raise SubmissionTreeChangedError(
                "a directory changed while the tree was read: "
                f"{'/'.join(prefix) or '.'!r}"
            )

    def _visit(self, directory_fd: int, prefix: tuple[str, ...], name: str) -> None:
        raw = b"/".join([*(os.fsencode(part) for part in prefix), os.fsencode(name)])
        encoding_rule = _check_name_bytes(raw)
        if encoding_rule is not None:
            self.violations.append(ArchiveViolation(encoding_rule, _display_path(raw)))
            return
        components = (*prefix, name)
        path = "/".join(components)
        if len(raw) > MAX_PATH_BYTES or len(components) > MAX_PATH_COMPONENTS:
            self.violations.append(ArchiveViolation(ArchiveRule.PATH_TOO_LONG, path))
            return
        try:
            listed = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            raise SubmissionTreeChangedError(
                f"an entry disappeared while the tree was read: {path!r}"
            ) from None
        decision = _classify_components(
            components, last_is_directory=stat.S_ISDIR(listed.st_mode)
        )
        if decision is not None:
            action, rule, index = decision
            # Every component before ``index`` passed, so the decision is
            # about this entry.
            if action == "strip":
                self.stripped.append(path)
            else:
                assert rule is not None
                self.violations.append(
                    ArchiveViolation(rule, "/".join(components[: index + 1]))
                )
            return
        if stat.S_ISDIR(listed.st_mode):
            self._count_entry(path)
            self.entries.append(_Entry(path, _KIND_DIRECTORY, _DIRECTORY_MODE))
            child = os.open(name, self.directory_flags, dir_fd=directory_fd)
            try:
                if not _same_object(listed, os.fstat(child)):
                    raise SubmissionTreeChangedError(
                        f"a directory was replaced while the tree was read: {path!r}"
                    )
                self.walk(child, components)
            finally:
                os.close(child)
        elif stat.S_ISREG(listed.st_mode):
            if listed.st_nlink != 1:
                self.violations.append(ArchiveViolation(ArchiveRule.HARD_LINK, path))
                return
            if self.content_bytes + listed.st_size > MAX_CONTENT_BYTES:
                self._refuse_now(ArchiveRule.OVERSIZE_CONTENT, path)
            self._count_entry(path)
            data = self._read_file(directory_fd, name, listed, path)
            self.content_bytes += len(data)
            self.entries.append(
                _Entry(path, _KIND_FILE, _mode_for_file(listed.st_mode), data=data)
            )
        elif stat.S_ISLNK(listed.st_mode):
            self._count_entry(path)
            target = os.readlink(name, dir_fd=directory_fd)
            again = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if not _same_content_state(listed, again):
                raise SubmissionTreeChangedError(
                    f"a symlink changed while the tree was read: {path!r}"
                )
            self.entries.append(_Entry(path, _KIND_SYMLINK, _SYMLINK_MODE, target=target))
        else:
            self.violations.append(ArchiveViolation(ArchiveRule.SPECIAL_FILE, path))

    def _read_file(
        self, directory_fd: int, name: str, listed: os.stat_result, path: str
    ) -> bytes:
        try:
            descriptor = os.open(name, self.file_flags, dir_fd=directory_fd)
        except OSError as exc:
            raise SubmissionTreeChangedError(
                f"a file could not be opened as listed: {path!r}"
            ) from exc
        try:
            opened = os.fstat(descriptor)
            if not _same_content_state(listed, opened) or opened.st_nlink != 1:
                raise SubmissionTreeChangedError(
                    f"a file changed before it was read: {path!r}"
                )
            chunks: list[bytes] = []
            remaining = opened.st_size + 1
            while remaining > 0:
                chunk = os.read(descriptor, min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            closed = os.fstat(descriptor)
            if len(data) != opened.st_size or not _same_content_state(opened, closed):
                raise SubmissionTreeChangedError(
                    f"a file changed while it was read: {path!r}"
                )
            return data
        finally:
            os.close(descriptor)


def _inside(child: str, parent: str) -> bool:
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


def _write_new_file(destination: Path, payload: bytes) -> None:
    """Write ``payload`` to ``destination`` atomically, never replacing an
    existing file: a temporary file in the same directory is written and
    synced, then hard-linked to the final name, which fails if it exists."""

    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent, prefix=".submission-", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            raise SubmissionError(
                f"the destination already exists: {destination.name!r}"
            ) from None
        except OSError as exc:
            # For example a file system without hard links.
            raise SubmissionError("the destination cannot be created") from exc
    finally:
        os.unlink(temporary)


def build_submission_archive(
    tree: Path,
    destination: Path,
    *,
    reference_hashes: Iterable[str],
) -> SubmissionArchive:
    """Build the submission archive of ``tree`` and write it to
    ``destination``.

    ``destination`` must be named ``submission.tar.gz`` (the evaluator's
    name), must not exist yet, and its directory must exist outside the tree.

    ``reference_hashes`` is required and must not be empty. It must hold the
    sha256 measured from the reference executable inside the task image,
    plus the task's listed hashes (``ProgramBenchTask.reference_hashes``,
    the evaluator's clean-up list). The listed hashes alone are not enough:
    on real task images the reference's measured hash often differs from the
    listed one, and some tasks list none, so a copy of the reference would
    pass unseen.

    Raises ``SubmissionRefusedError`` with every violation found (a size
    bound stops the walk at the first crossing), ``SubmissionTreeChangedError``
    if the tree changed while being read, and ``SubmissionError`` for
    unusable arguments. Nothing is written unless every rule passes.
    """

    hashes = _normalise_reference_hashes(reference_hashes)
    destination = Path(destination)
    if destination.name != SUBMISSION_ARCHIVE_NAME:
        raise SubmissionError(
            f"the destination must be named {SUBMISSION_ARCHIVE_NAME!r}"
        )
    directory_flags, file_flags = _posix_flags()
    tree_path = os.path.abspath(Path(tree))
    if not destination.parent.is_dir():
        raise SubmissionError("the destination directory does not exist")
    if _inside(os.path.realpath(destination.parent), os.path.realpath(tree_path)):
        raise SubmissionError("the destination must lie outside the tree")
    try:
        root = os.open(tree_path, directory_flags)
    except OSError as exc:
        raise SubmissionError("the tree root must be a real directory") from exc
    walker = _Walk(directory_flags, file_flags)
    try:
        walker.walk(root, ())
    finally:
        os.close(root)
    violations = walker.violations + _content_rules(walker.entries, hashes)
    if violations:
        raise SubmissionRefusedError(_sort_violations(violations))
    tar_bytes = _tar_stream(walker.entries)
    payload = _gzip(tar_bytes)
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise SubmissionRefusedError(
            (ArchiveViolation(ArchiveRule.OVERSIZE_ARCHIVE, None),)
        )
    _write_new_file(destination, payload)
    return SubmissionArchive(
        path=destination,
        sha256=hashlib.sha256(payload).hexdigest(),
        tar_sha256=hashlib.sha256(tar_bytes).hexdigest(),
        archive_bytes=len(payload),
        entry_count=len(walker.entries),
        content_bytes=walker.content_bytes,
        stripped=tuple(sorted(walker.stripped, key=_path_key)),
    )


# ---------- reading an archive back ----------


class _Findings:
    def __init__(self) -> None:
        self.items: list[ArchiveViolation] = []
        self.reported_once: set[ArchiveRule] = set()

    def add(self, rule: ArchiveRule, path: str | None) -> None:
        if rule in _REPORT_ONCE:
            if rule in self.reported_once:
                return
            self.reported_once.add(rule)
        self.items.append(ArchiveViolation(rule, path))


def _read_archive_file(archive: Path) -> bytes | None:
    """Read at most MAX_ARCHIVE_BYTES + 1 bytes without following a link.
    Returns None for a larger file."""

    # O_NONBLOCK: opening a FIFO for reading would otherwise wait for a
    # writer before the regular-file check below could refuse it.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(archive, flags)
    except OSError as exc:
        raise SubmissionError("the archive could not be opened as a regular file") from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SubmissionError("the archive is not a regular file")
        chunks: list[bytes] = []
        remaining = MAX_ARCHIVE_BYTES + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    finally:
        os.close(descriptor)
    data = b"".join(chunks)
    return None if len(data) > MAX_ARCHIVE_BYTES else data


def _decompress(data: bytes, findings: _Findings) -> bytes | None:
    if data[: len(_GZIP_HEADER)] != _GZIP_HEADER:
        findings.add(ArchiveRule.GZIP_HEADER, None)
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = decompressor.decompress(data, _MAX_TAR_BYTES + 1)
    except zlib.error:
        findings.add(ArchiveRule.ARCHIVE_MALFORMED, None)
        return None
    if len(out) > _MAX_TAR_BYTES:
        findings.add(ArchiveRule.OVERSIZE_CONTENT, None)
        return None
    if not decompressor.eof or decompressor.unused_data or decompressor.unconsumed_tail:
        findings.add(ArchiveRule.ARCHIVE_MALFORMED, None)
        return None
    return out


def _member_kind(member: tarfile.TarInfo) -> str | ArchiveRule:
    if member.type in (tarfile.REGTYPE, tarfile.AREGTYPE):
        return _KIND_FILE
    if member.type == tarfile.DIRTYPE:
        return _KIND_DIRECTORY
    if member.type == tarfile.SYMTYPE:
        return _KIND_SYMLINK
    if member.type == tarfile.LNKTYPE:
        return ArchiveRule.HARD_LINK
    if member.type in (tarfile.CHRTYPE, tarfile.BLKTYPE, tarfile.FIFOTYPE):
        return ArchiveRule.SPECIAL_FILE
    return ArchiveRule.UNSUPPORTED_ENTRY_TYPE


def _member_path(raw: bytes) -> tuple[bytes, bool]:
    """Strip a trailing slash and any leading ``./``; report whether the
    remaining path is safe to reason about (relative, no empty, ``.`` or
    ``..`` component)."""

    name = raw.rstrip(b"/") or raw
    while name.startswith(b"./"):
        name = name[2:]
    if name in (b"", b"."):
        return name, True
    if name.startswith(b"/"):
        return name, False
    return name, all(part not in (b"", b".", b"..") for part in name.split(b"/"))


def _inspect_members(
    tar_bytes: bytes, hashes: frozenset[str], findings: _Findings
) -> tuple[int, int]:
    """Apply every rule to the members; return (entry count, content bytes)."""

    try:
        archive = tarfile.open(
            fileobj=io.BytesIO(tar_bytes),
            mode="r:",
            encoding="utf-8",
            errors="surrogateescape",
        )
        members = archive.getmembers()
    except (tarfile.TarError, EOFError, ValueError):
        findings.add(ArchiveRule.ARCHIVE_MALFORMED, None)
        return 0, 0
    if len(members) > MAX_ENTRIES:
        findings.add(ArchiveRule.TOO_MANY_ENTRIES, None)
        return len(members), 0
    canonical: list[_Entry] = []
    checked: list[_Entry] = []
    seen: set[bytes] = set()
    previous: bytes | None = None
    structural_problem = False
    content_bytes = 0
    for member in members:
        raw_name = member.name.encode("utf-8", errors="surrogateescape")
        name, safe = _member_path(raw_name)
        if not safe:
            findings.add(ArchiveRule.UNSAFE_MEMBER_PATH, _display_path(raw_name))
            structural_problem = True
            continue
        if name in (b"", b"."):
            # A root entry, as ``tar -C dir .`` writes it.
            structural_problem = True
            continue
        display = _display_path(name)
        encoding_rule = _check_name_bytes(name)
        if encoding_rule is not None:
            findings.add(encoding_rule, display)
            structural_problem = True
            continue
        path = name.decode("utf-8")
        components = tuple(path.split("/"))
        if len(name) > MAX_PATH_BYTES or len(components) > MAX_PATH_COMPONENTS:
            findings.add(ArchiveRule.PATH_TOO_LONG, path)
        if name in seen:
            findings.add(ArchiveRule.DUPLICATE_ENTRY, path)
            structural_problem = True
            continue
        seen.add(name)
        if previous is not None and name <= previous:
            findings.add(ArchiveRule.ENTRY_ORDER, path)
        previous = name
        kind = _member_kind(member)
        if isinstance(kind, ArchiveRule):
            findings.add(kind, path)
            structural_problem = True
            continue
        if member.uid != 0 or member.gid != 0 or member.uname or member.gname:
            findings.add(ArchiveRule.ENTRY_OWNER, path)
        if member.mtime != ARCHIVE_MTIME:
            findings.add(ArchiveRule.ENTRY_MTIME, path)
        data = b""
        target = ""
        if kind == _KIND_FILE:
            mode = _mode_for_file(member.mode)
            if content_bytes + member.size > MAX_CONTENT_BYTES:
                findings.add(ArchiveRule.OVERSIZE_CONTENT, path)
                return len(members), content_bytes + member.size
            extracted = archive.extractfile(member)
            data = extracted.read() if extracted is not None else b""
            content_bytes += len(data)
        elif kind == _KIND_DIRECTORY:
            mode = _DIRECTORY_MODE
        else:
            mode = _SYMLINK_MODE
            target = member.linkname
        if member.mode != mode:
            findings.add(ArchiveRule.ENTRY_MODE, path)
        if kind == _KIND_FILE and hashes:
            # Every regular member, stripped and refused ones included: in
            # report-only use the archive is graded as it is.
            if hashlib.sha256(data).hexdigest() in hashes:
                findings.add(ArchiveRule.REFERENCE_COPY, path)
        entry = _Entry(path, kind, mode, data=data, target=target)
        canonical.append(entry)
        decision = _classify_components(
            components, last_is_directory=kind == _KIND_DIRECTORY
        )
        if decision is not None:
            action, rule, index = decision
            prefix = "/".join(components[: index + 1])
            if action == "strip" or rule is None:
                findings.add(ArchiveRule.STRIPPABLE_PATH, prefix)
            else:
                findings.add(rule, prefix)
            continue
        checked.append(entry)
    for violation in _content_rules(checked, hashes):
        findings.add(violation.rule, violation.path)
    # A member that could not be re-encoded makes the archive non-canonical
    # without comparing bytes.
    if structural_problem or _tar_stream(canonical) != tar_bytes:
        findings.add(ArchiveRule.NOT_CANONICAL, None)
    return len(members), content_bytes


def inspect_submission_bytes(
    data: bytes, *, reference_hashes: Iterable[str]
) -> ArchiveInspection:
    """Inspect an archive held in memory (see ``inspect_submission_archive``).
    ``reference_hashes`` is required and must include the sha256 measured
    from the reference executable in the task image."""

    if type(data) is not bytes:
        raise SubmissionError("archive data must be bytes")
    return _inspect_bytes(data, _normalise_reference_hashes(reference_hashes))


def _inspect_bytes(data: bytes, hashes: frozenset[str]) -> ArchiveInspection:
    findings = _Findings()
    entry_count = 0
    content_bytes = 0
    if len(data) > MAX_ARCHIVE_BYTES:
        findings.add(ArchiveRule.OVERSIZE_ARCHIVE, None)
    else:
        tar_bytes = _decompress(data, findings)
        if tar_bytes is not None:
            entry_count, content_bytes = _inspect_members(tar_bytes, hashes, findings)
    ordered = _sort_violations(findings.items)
    return ArchiveInspection(
        sha256=hashlib.sha256(data).hexdigest(),
        archive_bytes=len(data),
        entry_count=entry_count,
        content_bytes=content_bytes,
        violations=ordered[:MAX_REPORTED_VIOLATIONS],
        violations_omitted=max(0, len(ordered) - MAX_REPORTED_VIOLATIONS),
    )


def inspect_submission_archive(
    archive: Path, *, reference_hashes: Iterable[str]
) -> ArchiveInspection:
    """Read an archive back and report every rule it breaks, without raising
    for a violation and without writing anything to disk.

    ``reference_hashes`` is required and must not be empty; as for
    ``build_submission_archive`` it must include the sha256 measured from the
    reference executable in the task image, because the listed task hashes
    often differ from it. Every regular member is checked against it,
    including members under a path the builder would have stripped.

    The same path rules apply as in ``build_submission_archive``; a path the
    builder would have stripped is reported as ``strippable_path``. On top,
    the determinism properties are checked: the fixed gzip header, member
    order, owner, mtime and mode (each reported once, at the first member
    that breaks it), and finally that re-encoding the members canonically
    gives the same tar bytes (``not_canonical``). An archive larger than
    ``MAX_ARCHIVE_BYTES`` is reported as ``oversize_archive`` and not read
    further. Members with an unsafe path (absolute, or with ``..``) are
    reported and never resolved against anything.
    """

    hashes = _normalise_reference_hashes(reference_hashes)
    data = _read_archive_file(Path(archive))
    if data is None:
        return ArchiveInspection(
            sha256="",
            archive_bytes=MAX_ARCHIVE_BYTES + 1,
            entry_count=0,
            content_bytes=0,
            violations=(ArchiveViolation(ArchiveRule.OVERSIZE_ARCHIVE, None),),
            violations_omitted=0,
        )
    return _inspect_bytes(data, hashes)


def read_submission_files(archive: Path) -> tuple[tuple[str, bytes], ...]:
    """Return the regular files of a canonical archive as (path, bytes), in
    archive order, for scanning. Refuses an archive that does not pass
    the rules of ``inspect_submission_archive`` (the reference-copy check
    apart, which needs the hashes and is the caller's)."""

    data = _read_archive_file(Path(archive))
    if data is None:
        raise SubmissionRefusedError(
            (ArchiveViolation(ArchiveRule.OVERSIZE_ARCHIVE, None),)
        )
    inspection = _inspect_bytes(data, frozenset())
    if not inspection.passed:
        raise SubmissionRefusedError(inspection.violations)
    files: list[tuple[str, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data)), mode="r:") as tar:
        for member in tar.getmembers():
            if member.isfile():
                extracted = tar.extractfile(member)
                assert extracted is not None
                files.append((member.name, extracted.read()))
    return tuple(files)


__all__ = [
    "ARCHIVE_MTIME",
    "COMPILE_SCRIPT",
    "GATE_RESIDUE_DIRECTORIES",
    "MAX_ARCHIVE_BYTES",
    "MAX_CONTENT_BYTES",
    "MAX_ENTRIES",
    "MAX_PATH_BYTES",
    "MAX_PATH_COMPONENTS",
    "MAX_REFERENCE_HASHES",
    "MAX_REPORTED_PATH_LENGTH",
    "MAX_REPORTED_VIOLATIONS",
    "PYTHON_MODULE_SUFFIXES",
    "SUBMISSION_ARCHIVE_NAME",
    "TEST_HARNESS_NAMES",
    "ArchiveInspection",
    "ArchiveRule",
    "ArchiveViolation",
    "SubmissionArchive",
    "SubmissionError",
    "SubmissionRefusedError",
    "SubmissionTreeChangedError",
    "build_submission_archive",
    "has_pytest_settings",
    "inspect_submission_archive",
    "inspect_submission_bytes",
    "is_package_marker_name",
    "is_python_module_name",
    "read_submission_files",
]
