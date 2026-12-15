# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Run a batch of canonical probe specs against one fixed target executable.

This file is self-contained and uses only the Python standard library. It is
copied into a container and run there as::

    python3 -I -B probe_driver.py run --target <absolute path> \\
        --pristine <directory> --scratch-root <directory> \\
        --specs <batch file> --out <result file | -> --repeats <1|2> \\
        [--workdir <directory>] [--link-target] [--detail-bytes <n>]

It is also importable for tests. It does not import the spec module of the
package it ships with, so it re-validates the wire form it receives: the
specs file must be exactly the canonical batch (a JSON list of canonical spec
objects, as ``probe_spec.serialise_batch`` writes it), every limit and path,
argument, environment and content rule is checked again with the same
constants, and each spec hash is recomputed here.

Exit status: 0 when the batch ran (a probe that fails, times out or cannot be
staged is data in the result), 2 with one line on stderr for a refusal (bad
arguments, a malformed specs file, an unsafe scratch root, an unusable
pristine directory), 3 with one line for a failure while running.

Per spec and repeat:

- The scratch root must be an existing, empty, real directory owned by the
  running user and not writable by group or others. The caller bounds it with
  a storage quota; the driver adds its own ceilings on what it copies in
  (``MAX_PRISTINE_ENTRIES``, ``MAX_PRISTINE_BYTES``, depth
  ``MAX_PRISTINE_DEPTH``) and reads back (``STREAM_CAP_BYTES`` per stream,
  ``MAX_CAPTURE_BYTES`` per captured file).
- Fresh directories ``<scratch>/workspace`` (the working directory),
  ``<scratch>/home`` (``HOME``) and ``<scratch>/tmp`` (``TMPDIR``) are created
  and removed again afterwards, also on error. With ``--workdir`` the working
  directory is that directory instead and the scratch root holds only
  ``home`` and ``tmp`` (see below). The working directory carries
  the name of the directory the benchmark runs programs in, because some
  programs print the name of the directory they are started in. The same
  paths are used for every run, so a program that prints its working
  directory is not flagged as nondeterministic for that reason; callers that
  compare a reference run with a candidate run use the same scratch-root path
  for both. The program can reach the scratch root as its parent directory;
  its mode is set back to the one it had at the start (with owner read, write
  and search) before every clean-up.
- The working directory is populated by copying the pristine directory
  without following
  any link. A symlink inside it is copied as a symlink only when its target is
  relative and, resolved through the tree's other links as the kernel would
  (at most ``MAX_LINK_HOPS`` links), stays inside the pristine tree and does
  not name ``executable`` at its top; otherwise the batch is refused before
  any probe runs. Devices, FIFOs and sockets are refused.
  Permission bits are kept, set-id and sticky bits are dropped, and the owner
  always keeps read and write (and search on directories) so the tree can be
  removed. A top-level entry named ``executable`` is never copied: the target
  is supplied only through ``--target``.
- The spec's setup files are written below the working directory (mode
  0644), creating directories as needed, never through a symlink. When a
  setup path collides with a directory or crosses a non-directory, the probe
  is recorded with status ``setup_conflict`` and not run.
- With ``--link-target`` a link ``executable`` to the target is created in
  the working directory and the link is executed; otherwise the target is
  executed by its absolute
  path. ``argv[0]`` is ``./executable`` in both cases. Nothing else is ever
  executed: ``shell=False``, a closed environment, a new session (and so a
  new process group), all other descriptors closed.
- Environment: ``PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:
  /sbin:/bin`` (the usual container default), ``HOME`` and ``TMPDIR`` as
  above, ``LANG=C.UTF-8``, then the spec's variables. ``TERM`` is not set,
  matching a non-interactive container exec; a spec may set it.
- stdin: absent means the null device (EOF at once); otherwise a pipe that
  carries the content and is then closed. stdin, stdout and stderr are
  serviced by one ``selectors`` loop, so a program that fills one pipe while
  the driver writes another cannot deadlock it.
- Timeout: when the spec's deadline passes before the program exits, the
  whole process group is killed with SIGKILL and ``timed_out`` is true. After
  the program exits, other members of its group get until the earlier of the
  deadline and ``LINGER_SECONDS`` to close the pipes; then the group is killed
  in any case, and ``streams_open_after_exit`` records whether pipes were
  still held open. A process that leaves its process group (``setsid``)
  escapes that kill, so the driver makes itself the child subreaper (Linux
  ``prctl``; without it the batch fails): such a process is reparented to
  the driver, which after every run kills and reaps each remaining
  descendant before reading captures. No process started by the program
  outlives its run. Where ``os.pidfd_open`` exists, the group is killed
  before the main process is reaped, so its process-group id cannot have been
  reused.
- Streams: each of stdout and stderr is hashed while it streams. At most
  ``STREAM_CAP_BYTES`` (16 MiB) are taken; more output cuts the stream, kills
  the process group and sets ``truncated``. ``length`` and ``sha256`` are
  exact over the bytes taken. The record keeps the first 4 KiB inline
  (``head``) and the first ``--detail-bytes`` (default 64 KiB, 4 KiB to
  1 MiB) as ``detail``, both base64.
- Captures: only the spec's declared paths, opened component by component
  with ``O_NOFOLLOW`` below the working directory. A directory or file the
  program made
  unreadable is given back owner permission (the driver's user owns it) and
  opened again. Each is recorded as ``absent``,
  ``symlink`` (a link at any component), ``not_regular``, ``too_large``
  (with its length) or ``file`` (length, sha256 and a 4 KiB base64 head).
- Exit status is either ``exit_code`` or ``signal`` (the terminating signal
  number), never both; both are null when the program did not run.

With ``--workdir DIR`` the probes run in ``DIR`` itself, so that a program
sees the path the benchmark runs programs in. ``DIR`` must be an existing,
real directory owned by the running user whose only entry, if any, is a real
directory named ``.git`` (the caller's version-control mount, which it
mounts read-only). Any other entry is a refusal before anything runs, never a
deletion. For every run ``DIR`` is filled from the pristine tree without that
tree's top-level ``.git`` (and without ``executable``), and afterwards
emptied again, also on error; both steps never follow a link and never touch
``.git``. A pristine symlink that resolves into the top-level ``.git`` is
refused, because in ``DIR`` it would name the caller's mount. The mode of
``DIR`` is restored like the scratch root's before every clean-up. When the
``.git`` entry is missing, replaced or no longer a directory at a clean-up,
the batch fails (exit 3) and ``DIR`` is left as it is; the same holds when
the path ``DIR`` no longer names the directory opened at the start, checked
before every clean-up and before every run (a program that can write the
parent of ``DIR`` could otherwise swap it for a directory of its own). The
caller keeps that parent and the ``.git`` mount unwritable to the probed
program: the driver checks the identity of ``.git``, not its content.
``DIR``, the scratch
root and the pristine directory must not contain each other, and the target
and ``--out`` must lie outside ``DIR``.

With ``--repeats 2`` each spec runs twice in fresh directories: the whole
batch once, then the whole batch again, and the second run of a spec never
starts in the wall-clock second in which its first run ended (the driver
waits for the next second where needed, at most once per spec). Output that
carries a time stamp at one-second resolution therefore differs between the
two runs; a date at coarser resolution does not. The result is
``nondeterministic`` when the status, exit status, ``timed_out``, a stream's
length, sha256 or truncation, or a capture record differs.
``streams_open_after_exit`` is not compared: it depends on scheduling.
``differing_streams`` maps each stream whose length or hash differs to the
first differing byte offset within the retained ``detail`` prefixes, or null
when those prefixes are equal.

Output: one JSON document, ASCII, sorted keys, no insignificant whitespace,
written to a temporary file beside ``--out`` and then linked into place, so a
reader sees either nothing or the whole document; ``--out`` must not exist.
With ``--out -`` the document is written to standard output instead, once,
after the batch has finished and every process the probes started is gone;
nothing else is ever written to standard output (probed programs write into
pipes of their own, and the driver makes itself non-dumpable before the
first probe, so a program of the same user cannot open the driver's
descriptors through ``/proc`` or trace it), and a refusal or failure writes
nothing there. A caller parses standard output as exactly one document and
treats anything else as no evidence. The exit
status is the same in both forms. The document holds the format marker, the
driver file's own sha256, the run options and one record per spec in input
order with its ``spec_hash``. The driver writes nothing outside the scratch
root, the ``--workdir`` directory and the ``--out`` file (plus that temporary
file beside it).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import errno
import hashlib
import json
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

RESULT_FORMAT = "crucible.programbench.probe_observations.v1"
SPEC_FORMAT = "crucible.programbench.probe_spec.v1"

# Spec limits; these must equal the ones in probe_spec.py (a test checks).
MAX_ARGS = 64
MAX_ARG_BYTES = 4096
MAX_INPUT_BYTES = 256 * 1024
MAX_SETUP_FILES = 64
MAX_CAPTURES = 8
MAX_ENV_VARS = 32
MAX_ENV_NAME_LENGTH = 128
MAX_ENV_VALUE_BYTES = 4096
MAX_PATH_BYTES = 1024
MAX_PATH_COMPONENTS = 32
MAX_PATH_COMPONENT_BYTES = 255
MAX_TIMEOUT_SECONDS = 180
MAX_BATCH_SPECS = 64
MAX_BATCH_DOCUMENT_BYTES = 32 * 1024 * 1024
TARGET_NAME = "executable"
WORKING_DIRECTORY = "/workspace"
# Names of the three per-run directories below the scratch root. The working
# directory is named like the last component of ``WORKING_DIRECTORY``.
WORK_NAME = "workspace"
HOME_NAME = "home"
TMP_NAME = "tmp"
# The one entry a ``--workdir`` directory may hold before a batch.
GIT_NAME = ".git"
# ``--out`` value that sends the result document to standard output.
STDOUT_OUT = "-"
# Longest wait for the wall clock to reach the next second before a spec's
# second run.
SECOND_BOUNDARY_WAIT_SECONDS = 1.5
DENIED_ARGUMENT_ROOTS = ("proc", "sys", "dev", "opt")
RESERVED_COMPONENTS = frozenset({".git", ".pb"})
OBJECT_MAGICS = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
    b"MZ",
    b"!<arch>\n",
    b"!<thin>\n",
)
DENIED_ENV_PREFIXES = (
    "LD_",
    "DYLD_",
    "GLIBC_",
    "MALLOC_",
    "GCONV_",
    "ASAN_",
    "UBSAN_",
    "MSAN_",
    "TSAN_",
    "LSAN_",
    "HWASAN_",
    "PYTHON",
    "PERL",
    "RUBY",
    "GEM_",
    "BUNDLE_",
    "NODE_",
    "NPM_",
    "JAVA_",
    "_JAVA_",
    "JDK_",
    "LUA_",
    "TCL",
    "PHP",
    "BASH_FUNC_",
    "LESS",
    "GIT_",
    "XDG_",
    "TERMINFO",
    "ERL_",
    "ELIXIR_",
    "DOTNET_",
    "CORECLR_",
    "COREHOST_",
    "JULIA_",
    "R_",
    "GUILE_",
    "OCAML",
    "CAML_",
    "OPENSSL_",
    "SSL_",
    "GIO_",
    "GST_",
    "GTK_",
    "GDK_",
    "QT_",
    "SASL_",
    "KRB5",
    "GNUTLS_",
)
DENIED_ENV_NAMES = frozenset(
    {
        "GOFLAGS",
        "GOENV",
        "ZDOTDIR",
        "INPUTRC",
        "VIMINIT",
        "EXINIT",
        "MYVIMRC",
        "GMON_OUT_PREFIX",
        "TEXTDOMAINDIR",
        "TERMCAP",
        "PATH",
        "HOME",
        "TMPDIR",
        "PWD",
        "OLDPWD",
        "LOCPATH",
        "NLSPATH",
        "CLASSPATH",
        "GHCRTS",
        "BASH_ENV",
        "ENV",
        "SHELLOPTS",
        "BASHOPTS",
        "PS4",
        "PROMPT_COMMAND",
        "IFS",
        "CDPATH",
        "GLOBIGNORE",
        "SHELL",
        "EDITOR",
        "VISUAL",
        "PAGER",
        "MANPAGER",
        "BROWSER",
        "SSH_ASKPASS",
        "SUDO_ASKPASS",
        "TZDIR",
        "HOSTALIASES",
        "RES_OPTIONS",
        "LOCALDOMAIN",
    }
)

# Driver ceilings.
STREAM_CAP_BYTES = 16 * 1024 * 1024
INLINE_HEAD_BYTES = 4096
DEFAULT_DETAIL_BYTES = 64 * 1024
MIN_DETAIL_BYTES = INLINE_HEAD_BYTES
MAX_DETAIL_BYTES = 1024 * 1024
MAX_CAPTURE_BYTES = 16 * 1024 * 1024
MAX_PRISTINE_ENTRIES = 20000
MAX_PRISTINE_BYTES = 256 * 1024 * 1024
MAX_PRISTINE_DEPTH = 64
MAX_LINK_HOPS = 40
MAX_REAP_ROUNDS = 10000
PR_SET_CHILD_SUBREAPER = 36
PR_GET_DUMPABLE = 3
PR_SET_DUMPABLE = 4
LINGER_SECONDS = 2.0
DRAIN_GRACE_SECONDS = 5.0
BASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
BASE_LANG = "C.UTF-8"

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TOP_KEYS = frozenset(
    {"args", "capture", "env", "format", "setup", "stdin", "timeout_seconds"}
)
_CONTENT_KEYS = frozenset({"content", "encoding"})
_SETUP_KEYS = frozenset({"content", "encoding", "path"})
_CHUNK = 64 * 1024


class DriverRefusal(Exception):
    """The request is refused before or instead of running (exit status 2)."""


class DriverFailure(Exception):
    """Running the batch failed for a reason outside the probes (exit 3)."""


# ---------- wire validation ----------


@dataclass(frozen=True)
class WireSpec:
    """One validated canonical spec as the driver uses it."""

    spec_hash: str
    args: tuple[str, ...]
    stdin: bytes | None
    setup: tuple[tuple[str, bytes], ...]
    env: tuple[tuple[str, str], ...]
    capture: tuple[str, ...]
    timeout_seconds: int


def _dumps(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _utf8(value: str, label: str) -> bytes:
    try:
        return value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise DriverRefusal(label + " is not valid UTF-8 text") from None


def _check_path(value: Any, label: str) -> str:
    if type(value) is not str:
        raise DriverRefusal(label + " must be a string")
    if not value:
        raise DriverRefusal(label + " is empty")
    if len(_utf8(value, label)) > MAX_PATH_BYTES:
        raise DriverRefusal(label + " is too long")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise DriverRefusal(label + " holds NUL or another control character")
    if "\\" in value:
        raise DriverRefusal(label + " holds a backslash")
    if value.startswith("/"):
        raise DriverRefusal(label + " is absolute")
    parts = value.split("/")
    if len(parts) > MAX_PATH_COMPONENTS:
        raise DriverRefusal(label + " has too many components")
    for index, part in enumerate(parts):
        where = "%s component %d" % (label, index)
        if part in ("", ".", ".."):
            raise DriverRefusal(where + " is empty, '.' or '..'")
        if len(part.encode("utf-8")) > MAX_PATH_COMPONENT_BYTES:
            raise DriverRefusal(where + " is too long")
        if part in RESERVED_COMPONENTS:
            raise DriverRefusal(where + " is a reserved name")
    if parts[0] == TARGET_NAME:
        raise DriverRefusal(label + " names the target executable")
    return value


def _lexical_components(path: str) -> list[str]:
    resolved = [] if path.startswith("/") else WORKING_DIRECTORY.strip("/").split("/")
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if resolved:
                resolved.pop()
            continue
        resolved.append(part)
    return resolved


def _path_problem(candidate: str) -> str | None:
    parts = candidate.split("/")
    if ".git" in parts:
        return " names a .git path"
    named = False
    for part in parts:
        if part in ("", "."):
            continue
        if part != "..":
            named = True
        elif named:
            return " climbs back out of a directory with '..'"
    resolved = _lexical_components(candidate)
    if resolved and resolved[-1] == TARGET_NAME:
        return " names the target executable"
    if resolved and resolved[0] in DENIED_ARGUMENT_ROOTS:
        return " names a path below a denied root"
    return None


def _path_candidates(value: str, lists: bool) -> list[str]:
    candidates = [value]
    if "=" in value:
        candidates.append(value.split("=", 1)[1])
    if lists and ":" in value:
        candidates.extend(value.split(":"))
    return candidates


def _check_argument(value: Any, label: str) -> str:
    if type(value) is not str:
        raise DriverRefusal(label + " must be a string")
    if len(_utf8(value, label)) > MAX_ARG_BYTES:
        raise DriverRefusal(label + " is too long")
    if "\0" in value:
        raise DriverRefusal(label + " holds NUL")
    for candidate in _path_candidates(value, False):
        problem = _path_problem(candidate)
        if problem is not None:
            raise DriverRefusal(label + problem)
    return value


def _check_env(name: Any, value: Any, label: str) -> tuple[str, str]:
    if type(name) is not str or len(name) > MAX_ENV_NAME_LENGTH or not _ENV_NAME.match(name):
        raise DriverRefusal(label + " has an invalid name")
    if name in DENIED_ENV_NAMES or name.startswith(DENIED_ENV_PREFIXES):
        raise DriverRefusal(label + " has a denied name")
    if type(value) is not str:
        raise DriverRefusal(label + " value must be a string")
    if "\0" in value or len(_utf8(value, label)) > MAX_ENV_VALUE_BYTES:
        raise DriverRefusal(label + " value holds NUL or is too long")
    if (name in ("LANG", "LANGUAGE") or name.startswith("LC_")) and "/" in value:
        raise DriverRefusal(label + " value holds a slash in a locale name")
    if name == "TZ" and ".." in value.split("/"):
        raise DriverRefusal(label + " value holds a '..' component")
    for candidate in _path_candidates(value, True):
        problem = _path_problem(candidate)
        if problem is not None:
            raise DriverRefusal(label + " value" + problem)
    return name, value


def _check_content(value: Any, keys: frozenset[str], label: str) -> bytes:
    if type(value) is not dict or set(value) != keys:
        raise DriverRefusal(label + " must be an object with exactly the content keys")
    encoding = value["encoding"]
    content = value["content"]
    if type(content) is not str:
        raise DriverRefusal(label + " content must be a string")
    if encoding == "text":
        decoded = _utf8(content, label)
    elif encoding == "base64":
        try:
            decoded = base64.b64decode(content.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError):
            raise DriverRefusal(label + " content is not valid base64") from None
        if base64.b64encode(decoded).decode("ascii") != content:
            raise DriverRefusal(label + " content is not canonical base64")
        try:
            decoded.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            pass
        else:
            raise DriverRefusal(label + " is UTF-8 and must use the text encoding")
    else:
        raise DriverRefusal(label + " encoding must be 'text' or 'base64'")
    if decoded.startswith(OBJECT_MAGICS):
        raise DriverRefusal(label + " begins with an object-file magic")
    return decoded


def _require_sorted_unique(values: list[str], label: str) -> None:
    for index in range(1, len(values)):
        if not values[index - 1] < values[index]:
            raise DriverRefusal(
                "%s are not strictly sorted at position %d" % (label, index)
            )


def validate_wire_spec(payload: Any, label: str = "spec") -> WireSpec:
    """Validate one canonical spec object; return it with its hash."""

    if type(payload) is not dict or set(payload) != _TOP_KEYS:
        raise DriverRefusal(label + " must be an object with exactly the spec keys")
    if payload["format"] != SPEC_FORMAT:
        raise DriverRefusal(label + " has an unsupported format")
    args = payload["args"]
    if type(args) is not list or len(args) > MAX_ARGS:
        raise DriverRefusal(label + " args must be a list of at most %d" % MAX_ARGS)
    for index, arg in enumerate(args):
        _check_argument(arg, "%s args[%d]" % (label, index))
    total = 0
    stdin: bytes | None = None
    if payload["stdin"] is not None:
        stdin = _check_content(payload["stdin"], _CONTENT_KEYS, label + " stdin")
        total += len(stdin)
    setup_value = payload["setup"]
    if type(setup_value) is not list or len(setup_value) > MAX_SETUP_FILES:
        raise DriverRefusal(
            label + " setup must be a list of at most %d" % MAX_SETUP_FILES
        )
    setup: list[tuple[str, bytes]] = []
    for index, item in enumerate(setup_value):
        where = "%s setup[%d]" % (label, index)
        content = _check_content(item, _SETUP_KEYS, where)
        setup.append((_check_path(item["path"], where + " path"), content))
        total += len(content)
    if total > MAX_INPUT_BYTES:
        raise DriverRefusal(label + " stdin and setup content are too large")
    paths = [path for path, _content in setup]
    _require_sorted_unique(paths, label + " setup paths")
    known = set(paths)
    for index, path in enumerate(paths):
        parts = path.split("/")
        for cut in range(1, len(parts)):
            if "/".join(parts[:cut]) in known:
                raise DriverRefusal(
                    "%s setup[%d] lies below another setup file" % (label, index)
                )
    env_value = payload["env"]
    if type(env_value) is not dict or len(env_value) > MAX_ENV_VARS:
        raise DriverRefusal(label + " env must be an object of at most %d" % MAX_ENV_VARS)
    env = tuple(
        _check_env(name, env_value[name], "%s env[%d]" % (label, index))
        for index, name in enumerate(sorted(env_value))
    )
    capture = payload["capture"]
    if type(capture) is not list or len(capture) > MAX_CAPTURES:
        raise DriverRefusal(label + " capture must be a list of at most %d" % MAX_CAPTURES)
    for index, path in enumerate(capture):
        _check_path(path, "%s capture[%d]" % (label, index))
    _require_sorted_unique(list(capture), label + " capture paths")
    timeout = payload["timeout_seconds"]
    if type(timeout) is not int or not 1 <= timeout <= MAX_TIMEOUT_SECONDS:
        raise DriverRefusal(
            label + " timeout_seconds must be an integer from 1 to %d" % MAX_TIMEOUT_SECONDS
        )
    return WireSpec(
        spec_hash=hashlib.sha256(_dumps(payload)).hexdigest(),
        args=tuple(args),
        stdin=stdin,
        setup=tuple(setup),
        env=env,
        capture=tuple(capture),
        timeout_seconds=timeout,
    )


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DriverRefusal("a JSON object repeats a key")
        out[key] = value
    return out


def _refuse_number(_text: str) -> Any:
    raise DriverRefusal("a non-integer number is not allowed")


def load_wire_batch(raw: bytes) -> tuple[WireSpec, ...]:
    """Validate the exact canonical batch bytes; return the specs in order."""

    if type(raw) is not bytes:
        raise DriverRefusal("specs document must be bytes")
    if len(raw) > MAX_BATCH_DOCUMENT_BYTES:
        raise DriverRefusal("specs document is too large")
    try:
        text = raw.decode("utf-8", errors="strict")
        payload = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_refuse_number,
            parse_float=_refuse_number,
        )
    except DriverRefusal:
        raise
    except (UnicodeDecodeError, RecursionError, ValueError):
        raise DriverRefusal("specs document is not valid UTF-8 JSON") from None
    if type(payload) is not list or not payload or len(payload) > MAX_BATCH_SPECS:
        raise DriverRefusal(
            "specs document must be a list of 1 to %d specs" % MAX_BATCH_SPECS
        )
    specs = tuple(
        validate_wire_spec(item, "spec %d" % index) for index, item in enumerate(payload)
    )
    if _dumps(payload) != raw:
        raise DriverRefusal("specs document is not in canonical form")
    seen: dict[str, int] = {}
    for index, spec in enumerate(specs):
        if spec.spec_hash in seen:
            raise DriverRefusal(
                "spec %d repeats the hash of spec %d" % (index, seen[spec.spec_hash])
            )
        seen[spec.spec_hash] = index
    return specs


# ---------- filesystem ----------


def _flag(name: str) -> int:
    value = getattr(os, name, None)
    if not value:
        raise DriverFailure("this system lacks " + name)
    return int(value)


def _dir_flags() -> int:
    return os.O_RDONLY | _flag("O_DIRECTORY") | _flag("O_NOFOLLOW") | getattr(os, "O_CLOEXEC", 0)


def _file_read_flags() -> int:
    return (
        os.O_RDONLY
        | _flag("O_NOFOLLOW")
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


@dataclass
class _Budget:
    entries: int = 0
    size: int = 0

    def take(self, size: int) -> None:
        self.entries += 1
        self.size += size
        if self.entries > MAX_PRISTINE_ENTRIES:
            raise DriverRefusal("pristine directory holds too many entries")
        if self.size > MAX_PRISTINE_BYTES:
            raise DriverRefusal("pristine directory holds too many bytes")


def _link_stays_inside(
    root_fd: int, link: str, depth_parts: list[str], exclude_git: bool = False
) -> bool:
    """True when ``link``, found in the directory ``depth_parts`` below the
    pristine root, resolves inside the tree and not to the target's name.

    The link is resolved as the kernel would: every component that is itself
    a symlink in the tree is replaced by its target, so a link to ``.`` or a
    chain of links cannot climb further than it reads. A component that does
    not exist is taken lexically, and resolution stops at a non-directory
    (the kernel could not go further). ``executable`` at the top of the tree
    is refused because the working directory's link to the target has that
    name; with ``exclude_git`` so is ``.git`` at the top, which in a
    ``--workdir`` directory names the caller's mount, not a pristine
    entry."""

    if not link or link.startswith("/") or "\0" in link:
        return False
    current = list(depth_parts)
    pending = link.split("/")
    pending.reverse()
    hops = 0
    while pending:
        part = pending.pop()
        if part in ("", "."):
            continue
        if part == "..":
            if not current:
                return False
            current.pop()
            continue
        if not current and part == TARGET_NAME:
            return False
        if exclude_git and not current and part == GIT_NAME:
            return False
        path = "/".join(current + [part])
        try:
            info = os.stat(path, dir_fd=root_fd, follow_symlinks=False)
        except OSError:
            current.append(part)
            continue
        if stat.S_ISLNK(info.st_mode):
            hops += 1
            if hops > MAX_LINK_HOPS:
                return False
            target = os.readlink(path, dir_fd=root_fd)
            if not target or target.startswith("/") or "\0" in target:
                return False
            pending.extend(reversed(target.split("/")))
            continue
        if not stat.S_ISDIR(info.st_mode):
            return True
        current.append(part)
    return True


def _copy_tree(
    src_fd: int,
    dst_fd: int | None,
    rel: list[str],
    budget: _Budget,
    root_fd: int | None = None,
    exclude_git: bool = False,
) -> None:
    """Copy (or with ``dst_fd`` None only check) one pristine directory.

    ``root_fd`` is the pristine root, against which symlinks are resolved;
    it defaults to ``src_fd`` at the top. With ``exclude_git`` the top-level
    ``.git`` is neither copied nor checked, and a link into it is refused."""

    if root_fd is None:
        root_fd = src_fd

    if len(rel) > MAX_PRISTINE_DEPTH:
        raise DriverRefusal("pristine directory is nested too deeply")
    names = sorted(os.listdir(src_fd))
    for name in names:
        if not rel and name == TARGET_NAME:
            continue
        if exclude_git and not rel and name == GIT_NAME:
            continue
        info = os.stat(name, dir_fd=src_fd, follow_symlinks=False)
        mode = stat.S_IMODE(info.st_mode) & 0o777
        if stat.S_ISLNK(info.st_mode):
            budget.take(0)
            link = os.readlink(name, dir_fd=src_fd)
            if not _link_stays_inside(root_fd, link, rel, exclude_git):
                raise DriverRefusal("pristine directory holds a symlink that leaves it")
            if dst_fd is not None:
                os.symlink(link, name, dir_fd=dst_fd)
        elif stat.S_ISDIR(info.st_mode):
            budget.take(0)
            child_src = os.open(name, _dir_flags(), dir_fd=src_fd)
            try:
                child_dst: int | None = None
                if dst_fd is not None:
                    os.mkdir(name, 0o700, dir_fd=dst_fd)
                    child_dst = os.open(name, _dir_flags(), dir_fd=dst_fd)
                try:
                    _copy_tree(
                        child_src, child_dst, rel + [name], budget, root_fd, exclude_git
                    )
                    if child_dst is not None:
                        os.chmod(child_dst, mode | 0o700)
                finally:
                    if child_dst is not None:
                        os.close(child_dst)
            finally:
                os.close(child_src)
        elif stat.S_ISREG(info.st_mode):
            budget.take(info.st_size)
            if dst_fd is not None:
                _copy_file(src_fd, dst_fd, name, info.st_size, mode | 0o600)
        else:
            raise DriverRefusal("pristine directory holds a device, FIFO or socket")


def _copy_file(src_fd: int, dst_fd: int, name: str, size: int, mode: int) -> None:
    source = os.open(name, _file_read_flags(), dir_fd=src_fd)
    try:
        if not stat.S_ISREG(os.fstat(source).st_mode):
            raise DriverFailure("a pristine file changed type while being copied")
        target = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _flag("O_NOFOLLOW") | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=dst_fd,
        )
        try:
            copied = 0
            while True:
                chunk = os.read(source, min(_CHUNK * 16, size + 1 - copied))
                if not chunk:
                    break
                copied += len(chunk)
                if copied > size:
                    raise DriverFailure("a pristine file grew while being copied")
                _write_all(target, chunk)
            if copied != size:
                raise DriverFailure("a pristine file shrank while being copied")
            os.fchmod(target, mode)
        finally:
            os.close(target)
    finally:
        os.close(source)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _stage_setup(work_fd: int, path: str, content: bytes) -> bool:
    """Write one setup file below ``work_fd``; False on a collision."""

    parts = path.split("/")
    descriptors: list[int] = []
    try:
        current = work_fd
        for part in parts[:-1]:
            try:
                os.mkdir(part, 0o755, dir_fd=current)
            except FileExistsError:
                pass
            try:
                child = os.open(part, _dir_flags(), dir_fd=current)
            except OSError:
                return False
            descriptors.append(child)
            current = child
        leaf = parts[-1]
        try:
            info = os.stat(leaf, dir_fd=current, follow_symlinks=False)
        except FileNotFoundError:
            info = None
        if info is not None:
            if stat.S_ISDIR(info.st_mode):
                return False
            os.unlink(leaf, dir_fd=current)
        fd = os.open(
            leaf,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _flag("O_NOFOLLOW") | getattr(os, "O_CLOEXEC", 0),
            0o644,
            dir_fd=current,
        )
        try:
            _write_all(fd, content)
            os.fchmod(fd, 0o644)
        finally:
            os.close(fd)
        return True
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _open_owned(
    parent_fd: int, name: str, info: os.stat_result, flags: int, mode: int
) -> int | None:
    """Open ``name`` below ``parent_fd``. When the program removed its own
    read permission from an entry the driver's user owns, the owner restores
    ``mode`` and opens it again (``O_NOFOLLOW`` still refuses a link that
    replaced it). None when it still cannot be opened for lack of
    permission; any other failure is raised."""

    try:
        return os.open(name, flags, dir_fd=parent_fd)
    except PermissionError:
        if info.st_uid != os.geteuid():
            return None
    try:
        _chmod_entry(parent_fd, name, mode)
        return os.open(name, flags, dir_fd=parent_fd)
    except PermissionError:
        return None


def _read_capture(work_fd: int, path: str) -> dict[str, Any]:
    parts = path.split("/")
    descriptors: list[int] = []
    record: dict[str, Any] = {"path": path}
    try:
        current = work_fd
        for part in parts[:-1]:
            try:
                info = os.stat(part, dir_fd=current, follow_symlinks=False)
            except FileNotFoundError:
                record["kind"] = "absent"
                return record
            if stat.S_ISLNK(info.st_mode):
                record["kind"] = "symlink"
                return record
            if not stat.S_ISDIR(info.st_mode):
                record["kind"] = "not_regular"
                return record
            try:
                child = _open_owned(current, part, info, _dir_flags(), 0o700)
            except OSError:
                child = None
            if child is None:
                record["kind"] = "not_regular"
                return record
            descriptors.append(child)
            current = child
        leaf = parts[-1]
        try:
            info = os.stat(leaf, dir_fd=current, follow_symlinks=False)
        except FileNotFoundError:
            record["kind"] = "absent"
            return record
        if stat.S_ISLNK(info.st_mode):
            record["kind"] = "symlink"
            return record
        if not stat.S_ISREG(info.st_mode):
            record["kind"] = "not_regular"
            return record
        try:
            opened_fd = _open_owned(current, leaf, info, _file_read_flags(), 0o600)
        except OSError as exc:
            record["kind"] = "symlink" if exc.errno == errno.ELOOP else "not_regular"
            return record
        if opened_fd is None:
            record["kind"] = "not_regular"
            return record
        fd = opened_fd
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                record["kind"] = "not_regular"
                return record
            if opened.st_size > MAX_CAPTURE_BYTES:
                record["kind"] = "too_large"
                record["length"] = opened.st_size
                return record
            digest = hashlib.sha256()
            head = b""
            length = 0
            while True:
                chunk = os.read(fd, _CHUNK)
                if not chunk:
                    break
                length += len(chunk)
                if length > MAX_CAPTURE_BYTES:
                    record["kind"] = "too_large"
                    record["length"] = length
                    return record
                digest.update(chunk)
                if len(head) < INLINE_HEAD_BYTES:
                    head += chunk[: INLINE_HEAD_BYTES - len(head)]
            record.update(
                {
                    "head": base64.b64encode(head).decode("ascii"),
                    "kind": "file",
                    "length": length,
                    "sha256": digest.hexdigest(),
                }
            )
            return record
        finally:
            os.close(fd)
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _remove_entry(parent_fd: int, name: str) -> None:
    """Remove ``name`` below ``parent_fd`` without following links."""

    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        os.unlink(name, dir_fd=parent_fd)
        return
    try:
        child = os.open(name, _dir_flags(), dir_fd=parent_fd)
    except PermissionError:
        # The program may have removed its own permissions from a directory.
        # The owner can always restore them; the entry was a directory, not a
        # link, when it was inspected above.
        os.chmod(name, 0o700, dir_fd=parent_fd)
        child = os.open(name, _dir_flags(), dir_fd=parent_fd)
    try:
        os.fchmod(child, 0o700)
        for entry in os.listdir(child):
            _remove_entry(child, entry)
    finally:
        os.close(child)
    os.rmdir(name, dir_fd=parent_fd)


def _clear_scratch(scratch_fd: int, mode: int = 0o700) -> None:
    """Empty the scratch root. A probed program can reach the scratch root
    as its parent directory and change its mode, so the mode is set back
    (``mode``, the one it had when the batch started) first."""

    os.fchmod(scratch_fd, mode)
    for name in os.listdir(scratch_fd):
        _remove_entry(scratch_fd, name)


def _chmod_entry(parent_fd: int, name: str, mode: int) -> None:
    """Set the mode of ``name`` below ``parent_fd`` without following a link
    where the system allows it; callers have just seen a non-link there."""

    try:
        os.chmod(name, mode, dir_fd=parent_fd, follow_symlinks=False)
    except NotImplementedError:
        os.chmod(name, mode, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        os.chmod(name, mode, dir_fd=parent_fd)


def _workdir_git(work_fd: int) -> tuple[int, int] | None:
    """Check that the open ``--workdir`` directory holds nothing but a real
    ``.git`` directory; return that directory's (device, inode), or None
    when the directory is empty. Anything else is refused, not removed."""

    names = os.listdir(work_fd)
    if any(name != GIT_NAME for name in names):
        raise DriverRefusal("--workdir must hold nothing but a .git directory")
    if not names:
        return None
    info = os.stat(GIT_NAME, dir_fd=work_fd, follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        raise DriverRefusal("--workdir .git must be a real directory, not a link")
    return (info.st_dev, info.st_ino)


@dataclass(frozen=True)
class _WorkDir:
    """An open ``--workdir`` directory and what a clean-up must keep."""

    path: str
    fd: int
    mode: int
    git: tuple[int, int] | None

    def check_path(self) -> None:
        """Fail unless ``path`` still names the directory opened as ``fd``.

        Files are staged and removed through the descriptor, but the program
        is started with ``path`` as its working directory. A program that
        can write the parent of ``path`` could move the directory away and
        put another in its place; the batch then fails before anything is
        removed from, or run in, either directory."""

        try:
            named: os.stat_result | None = os.stat(self.path, follow_symlinks=False)
        except OSError:
            named = None
        opened = os.fstat(self.fd)
        if (
            named is None
            or not stat.S_ISDIR(named.st_mode)
            or (named.st_dev, named.st_ino) != (opened.st_dev, opened.st_ino)
        ):
            raise DriverFailure("--workdir no longer names the directory the batch opened")

    def clear(self) -> None:
        """Empty the directory except its ``.git`` entry, without following
        a link. A probed program runs in this directory and can change its
        mode, so the mode is set back first. The ``.git`` entry must still be
        the directory it was at the start; otherwise the batch fails and
        nothing is removed, so the caller's mount is never touched."""

        self.check_path()
        os.fchmod(self.fd, self.mode)
        names = os.listdir(self.fd)
        if self.git is not None:
            try:
                info: os.stat_result | None = os.stat(
                    GIT_NAME, dir_fd=self.fd, follow_symlinks=False
                )
            except FileNotFoundError:
                info = None
            if (
                info is None
                or not stat.S_ISDIR(info.st_mode)
                or (info.st_dev, info.st_ino) != self.git
            ):
                raise DriverFailure("the --workdir .git directory was removed or replaced")
        for name in names:
            if self.git is not None and name == GIT_NAME:
                continue
            _remove_entry(self.fd, name)


def _open_workdir(path: str) -> _WorkDir:
    """Open and check ``--workdir`` (module docstring); the caller closes
    ``fd``."""

    fd = os.open(path, _dir_flags())
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid():
            raise DriverRefusal("--workdir must be owned by this user")
        git = _workdir_git(fd)
    except BaseException:
        os.close(fd)
        raise
    return _WorkDir(path=path, fd=fd, mode=stat.S_IMODE(info.st_mode) | 0o700, git=git)


# ---------- execution ----------


class _Stream:
    """One output stream: exact length and sha256, a retained prefix."""

    def __init__(self, keep: int, cap: int) -> None:
        self.digest = hashlib.sha256()
        self.length = 0
        self.retained = bytearray()
        self.truncated = False
        self.keep = keep
        self.cap = cap

    def feed(self, chunk: bytes) -> bool:
        """Take ``chunk``; return False once the cap has cut the stream."""

        room = self.cap - self.length
        if len(chunk) > room:
            chunk = chunk[:room]
            self.truncated = True
        self.digest.update(chunk)
        self.length += len(chunk)
        if len(self.retained) < self.keep:
            self.retained += chunk[: self.keep - len(self.retained)]
        return not self.truncated

    def record(self, detail_bytes: int) -> dict[str, Any]:
        retained = bytes(self.retained)
        return {
            "detail": base64.b64encode(retained[:detail_bytes]).decode("ascii"),
            "head": base64.b64encode(retained[:INLINE_HEAD_BYTES]).decode("ascii"),
            "length": self.length,
            "sha256": self.digest.hexdigest(),
            "truncated": self.truncated,
        }


def _become_subreaper() -> None:
    """Make this process the child subreaper for its descendants.

    A probed program can leave its process group (``setsid``) and so escape
    the group kill. As a subreaper this process inherits every such orphan,
    so it can find and kill them after each run (``_reap_descendants``)."""

    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    except (OSError, AttributeError):
        raise DriverFailure("this system cannot make the driver a child subreaper") from None
    if result != 0:
        raise DriverFailure("this system cannot make the driver a child subreaper")


def _become_undumpable() -> None:
    """Clear this process's dumpable flag before any probe starts.

    A probed program runs as the driver's user. While the driver is
    dumpable, such a program may open the driver's descriptors through
    ``/proc/<pid>/fd`` (its standard output, which carries the result
    document under ``--out -``, and its open directories) and may trace it.
    A non-dumpable process allows neither to a process of the same user
    without ``CAP_SYS_PTRACE``. Children reset the flag when they execute a
    program, so the probes themselves are unaffected."""

    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
        state = libc.prctl(PR_GET_DUMPABLE, 0, 0, 0, 0)
    except (OSError, AttributeError):
        raise DriverFailure("this system cannot make the driver non-dumpable") from None
    if result != 0 or state != 0:
        raise DriverFailure("this system cannot make the driver non-dumpable")


def _children() -> set[int]:
    """Process ids whose parent is this process, read from ``/proc``."""

    own = os.getpid()
    found: set[int] = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % entry, "rb") as handle:
                text = handle.read()
        except OSError:
            continue
        fields = text.rsplit(b")", 1)[-1].split()
        if len(fields) > 1 and fields[1] == str(own).encode():
            found.add(int(entry))
    return found


def _reap_descendants(existing: set[int]) -> None:
    """Kill and reap every child of this process not in ``existing``, round
    after round, until none is left. Orphans of a killed child are
    reparented here (this process is their subreaper) and caught in the next
    round. An unreaped child keeps its process id, so a kill cannot reach an
    unrelated process."""

    for _round in range(MAX_REAP_ROUNDS):
        found = _children() - existing
        if not found:
            return
        for pid in found:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in found:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
    raise DriverFailure("processes started by the program kept appearing")


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _close_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _empty_run(status: str) -> dict[str, Any]:
    return {
        "captures": [],
        "exec_error": None,
        "exit_code": None,
        "signal": None,
        "status": status,
        "stderr": None,
        "stdout": None,
        "streams_open_after_exit": False,
        "timed_out": False,
    }


class _Pump:
    """Services the program's pipes and its exit notification in one loop."""

    def __init__(
        self,
        *,
        reads: dict[int, _Stream],
        stdin_fd: int | None,
        stdin: bytes,
        pidfd: int | None,
        pgid: int,
    ) -> None:
        self.selector = selectors.DefaultSelector()
        self.reads = reads
        self.pending = memoryview(stdin)
        self.stdin_fd = stdin_fd
        self.pgid = pgid
        self.exited = False
        for fd in reads:
            os.set_blocking(fd, False)
            self.selector.register(fd, selectors.EVENT_READ, "read")
        if stdin_fd is not None:
            if self.pending:
                os.set_blocking(stdin_fd, False)
                self.selector.register(stdin_fd, selectors.EVENT_WRITE, "stdin")
            else:
                self._close(stdin_fd)
        if pidfd is not None:
            self.selector.register(pidfd, selectors.EVENT_READ, "exit")

    def streams_open(self) -> bool:
        return any(key.data == "read" for key in self.selector.get_map().values())

    def _close(self, fd: int) -> None:
        if fd in self.selector.get_map():
            self.selector.unregister(fd)
        if fd == self.stdin_fd:
            self.stdin_fd = None
        self.reads.pop(fd, None)
        _close_quietly(fd)

    def service(self, timeout: float) -> None:
        for key, _events in self.selector.select(max(timeout, 0.0)):
            fd = int(key.fd)
            if key.data == "exit":
                self.exited = True
                self.selector.unregister(fd)
            elif key.data == "stdin":
                try:
                    written = os.write(fd, self.pending[:_CHUNK])
                except BlockingIOError:
                    continue
                except OSError:
                    self._close(fd)
                    continue
                self.pending = self.pending[written:]
                if not self.pending:
                    self._close(fd)
            elif fd in self.reads:
                stream = self.reads[fd]
                try:
                    chunk = os.read(fd, _CHUNK)
                except BlockingIOError:
                    continue
                if not chunk:
                    self._close(fd)
                elif not stream.feed(chunk):
                    self._close(fd)
                    _kill_group(self.pgid)

    def close(self) -> None:
        for key in list(self.selector.get_map().values()):
            self.selector.unregister(key.fd)
        for fd in list(self.reads):
            _close_quietly(fd)
        self.reads.clear()
        if self.stdin_fd is not None:
            _close_quietly(self.stdin_fd)
            self.stdin_fd = None
        self.selector.close()


def _execute(
    *,
    executable: str,
    spec: WireSpec,
    work: str,
    home: str,
    tmp: str,
    detail_bytes: int,
    stream_cap: int,
) -> dict[str, Any]:
    """Run the target once for ``spec`` in ``work``; return the run record."""

    env = {"HOME": home, "LANG": BASE_LANG, "PATH": BASE_PATH, "TMPDIR": tmp}
    env.update(dict(spec.env))
    argv = ["./" + TARGET_NAME] + list(spec.args)
    keep = max(detail_bytes, INLINE_HEAD_BYTES)
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    in_r: int | None = None
    in_w: int | None = None
    if spec.stdin is not None:
        in_r, in_w = os.pipe()
    existing = _children()
    try:
        process = subprocess.Popen(
            argv,
            executable=executable,
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL if in_r is None else in_r,
            stdout=out_w,
            stderr=err_w,
            shell=False,
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        for fd in (out_r, out_w, err_r, err_w, in_r, in_w):
            if fd is not None:
                _close_quietly(fd)
        record = _empty_run("exec_failed")
        record["exec_error"] = errno.errorcode.get(exc.errno or 0, "unknown")
        return record
    for fd in (out_w, err_w, in_r):
        if fd is not None:
            _close_quietly(fd)
    pgid = process.pid
    streams = {"stdout": _Stream(keep, stream_cap), "stderr": _Stream(keep, stream_cap)}
    pidfd: int | None = None
    try:
        pidfd_open = getattr(os, "pidfd_open", None)
        if pidfd_open is not None:
            try:
                pidfd = int(pidfd_open(process.pid))
            except OSError:
                pidfd = None
        pump = _Pump(
            reads={out_r: streams["stdout"], err_r: streams["stderr"]},
            stdin_fd=in_w,
            stdin=spec.stdin or b"",
            pidfd=pidfd,
            pgid=pgid,
        )
    except BaseException:
        _kill_group(pgid)
        for fd in (out_r, err_r, in_w, pidfd):
            if fd is not None:
                _close_quietly(fd)
        process.wait()
        _reap_descendants(existing)
        raise
    timed_out = False
    lingering = False
    try:
        deadline = time.monotonic() + spec.timeout_seconds
        linger_until: float | None = None
        while True:
            if pidfd is None and not pump.exited and process.poll() is not None:
                pump.exited = True
            now = time.monotonic()
            if pump.exited and not pump.streams_open():
                break
            if not pump.exited:
                if now >= deadline:
                    timed_out = True
                    break
                wait_until = deadline
            else:
                if linger_until is None:
                    linger_until = min(deadline, now + LINGER_SECONDS)
                if now >= linger_until:
                    lingering = True
                    break
                wait_until = linger_until
            timeout = wait_until - now
            if pidfd is None and not pump.exited:
                # Without a process descriptor, exit is found by polling.
                timeout = min(timeout, 0.05)
            pump.service(timeout)
        # Every member of the group still alive is killed. With a process
        # descriptor the leader is not reaped yet, so the group id is still
        # this program's.
        _kill_group(pgid)
        drain_until = time.monotonic() + DRAIN_GRACE_SECONDS
        while pump.streams_open():
            now = time.monotonic()
            if now >= drain_until:
                break
            pump.service(drain_until - now)
    finally:
        _kill_group(pgid)
        pump.close()
        process.wait()
        if pidfd is not None:
            _close_quietly(pidfd)
        # Processes that left the group survive the group kill; as their
        # subreaper this process inherited them and kills them here, so none
        # outlives the run or changes a later run's directories.
        _reap_descendants(existing)
    returncode = int(process.returncode)
    record = _empty_run("ran")
    record.update(
        {
            "exit_code": returncode if returncode >= 0 else None,
            "signal": -returncode if returncode < 0 else None,
            "stderr": streams["stderr"].record(detail_bytes),
            "stdout": streams["stdout"].record(detail_bytes),
            "streams_open_after_exit": lingering,
            "timed_out": timed_out,
        }
    )
    return record


# ---------- batch ----------


def _comparable(run: dict[str, Any]) -> dict[str, Any]:
    out = {key: value for key, value in run.items() if key != "streams_open_after_exit"}
    for name in ("stdout", "stderr"):
        stream = run[name]
        if stream is not None:
            out[name] = {
                "length": stream["length"],
                "sha256": stream["sha256"],
                "truncated": stream["truncated"],
            }
    return out


def first_difference(left: bytes, right: bytes) -> int | None:
    """First differing byte offset of two retained prefixes; None if equal."""

    if left == right:
        return None
    shorter = min(len(left), len(right))
    for index in range(shorter):
        if left[index] != right[index]:
            return index
    return shorter


def _compare_runs(runs: list[dict[str, Any]]) -> tuple[bool, dict[str, int | None]]:
    if len(runs) < 2:
        return False, {}
    first, second = runs[0], runs[1]
    differing: dict[str, int | None] = {}
    for name in ("stdout", "stderr"):
        left, right = first[name], second[name]
        if left is None or right is None:
            if left is not right:
                differing[name] = None
            continue
        if left["sha256"] != right["sha256"] or left["length"] != right["length"]:
            differing[name] = first_difference(
                base64.b64decode(left["detail"]), base64.b64decode(right["detail"])
            )
    return _comparable(first) != _comparable(second), differing


def _run_once(
    *,
    scratch_fd: int,
    scratch_mode: int,
    scratch_root: str,
    pristine_fd: int,
    target: str,
    link_target: bool,
    spec: WireSpec,
    detail_bytes: int,
    stream_cap: int,
    workdir: _WorkDir | None = None,
) -> dict[str, Any]:
    _clear_scratch(scratch_fd, scratch_mode)
    if workdir is not None:
        workdir.clear()
    try:
        if workdir is None:
            for name in (WORK_NAME, HOME_NAME, TMP_NAME):
                os.mkdir(name, 0o700, dir_fd=scratch_fd)
            work_fd = os.open(WORK_NAME, _dir_flags(), dir_fd=scratch_fd)
            work = os.path.join(scratch_root, WORK_NAME)
        else:
            for name in (HOME_NAME, TMP_NAME):
                os.mkdir(name, 0o700, dir_fd=scratch_fd)
            work_fd = workdir.fd
            work = workdir.path
        try:
            try:
                _copy_tree(
                    pristine_fd, work_fd, [], _Budget(), exclude_git=workdir is not None
                )
            except DriverRefusal as exc:
                raise DriverFailure("pristine directory changed: %s" % exc) from None
            for path, content in spec.setup:
                if not _stage_setup(work_fd, path, content):
                    return _empty_run("setup_conflict")
            if link_target:
                os.symlink(target, TARGET_NAME, dir_fd=work_fd)
            if workdir is not None:
                workdir.check_path()
            record = _execute(
                executable=os.path.join(work, TARGET_NAME) if link_target else target,
                spec=spec,
                work=work,
                home=os.path.join(scratch_root, HOME_NAME),
                tmp=os.path.join(scratch_root, TMP_NAME),
                detail_bytes=detail_bytes,
                stream_cap=stream_cap,
            )
            if record["status"] == "ran":
                record["captures"] = [_read_capture(work_fd, path) for path in spec.capture]
            return record
        finally:
            if workdir is None:
                os.close(work_fd)
    finally:
        try:
            _clear_scratch(scratch_fd, scratch_mode)
        finally:
            if workdir is not None:
                workdir.clear()


def _wait_for_later_second(second: int) -> None:
    """Return once the wall clock shows a later second than ``second``.

    Bounded, so a wall clock that is stepped backwards cannot hold a batch.
    """

    give_up = time.monotonic() + SECOND_BOUNDARY_WAIT_SECONDS
    while int(time.time()) <= second and time.monotonic() < give_up:
        time.sleep(0.01)


def _require_absolute(path: Any, label: str) -> str:
    if type(path) is not str or not path.startswith("/") or "\0" in path:
        raise DriverRefusal(label + " must be an absolute path")
    if os.path.normpath(path) != path or path.startswith("//"):
        raise DriverRefusal(label + " must be a normalised path")
    return path


def _check_options(
    *,
    target: Any,
    pristine: Any,
    scratch_root: Any,
    out: Any,
    repeats: Any,
    detail_bytes: Any,
    workdir: Any = None,
) -> None:
    for value, label in (
        (target, "--target"),
        (pristine, "--pristine"),
        (scratch_root, "--scratch-root"),
    ):
        _require_absolute(value, label)
    if type(repeats) is not int or repeats not in (1, 2):
        raise DriverRefusal("--repeats must be 1 or 2")
    if (
        type(detail_bytes) is not int
        or not MIN_DETAIL_BYTES <= detail_bytes <= MAX_DETAIL_BYTES
    ):
        raise DriverRefusal(
            "--detail-bytes must be from %d to %d" % (MIN_DETAIL_BYTES, MAX_DETAIL_BYTES)
        )
    try:
        target_info = os.lstat(target)
        pristine_info = os.lstat(pristine)
        scratch_info = os.lstat(scratch_root)
    except OSError:
        raise DriverRefusal("--target, --pristine and --scratch-root must exist") from None
    if not stat.S_ISREG(target_info.st_mode) or not os.access(target, os.X_OK):
        raise DriverRefusal("--target must be an executable regular file, not a link")
    if not stat.S_ISDIR(pristine_info.st_mode):
        raise DriverRefusal("--pristine must be a real directory, not a link")
    if not stat.S_ISDIR(scratch_info.st_mode):
        raise DriverRefusal("--scratch-root must be a real directory, not a link")
    if scratch_info.st_uid != os.geteuid() or scratch_info.st_mode & 0o022:
        raise DriverRefusal(
            "--scratch-root must be owned by this user and not writable by others"
        )
    if os.listdir(scratch_root):
        raise DriverRefusal("--scratch-root must be empty")
    real_scratch = os.path.realpath(scratch_root)
    real_pristine = os.path.realpath(pristine)
    if _is_within(real_scratch, real_pristine) or _is_within(real_pristine, real_scratch):
        raise DriverRefusal("--scratch-root and --pristine must not contain each other")
    if _is_within(os.path.realpath(target), real_scratch):
        raise DriverRefusal("--target must not lie in --scratch-root")
    real_work: str | None = None
    if workdir is not None:
        _require_absolute(workdir, "--workdir")
        try:
            work_info = os.lstat(workdir)
        except OSError:
            raise DriverRefusal("--workdir must exist") from None
        if not stat.S_ISDIR(work_info.st_mode):
            raise DriverRefusal("--workdir must be a real directory, not a link")
        os.close(_open_workdir(workdir).fd)
        real_work = os.path.realpath(workdir)
        for other, label in ((real_scratch, "--scratch-root"), (real_pristine, "--pristine")):
            if _is_within(real_work, other) or _is_within(other, real_work):
                raise DriverRefusal("--workdir and %s must not contain each other" % label)
        if _is_within(os.path.realpath(target), real_work):
            raise DriverRefusal("--target must not lie in --workdir")
    if out is not None:
        _require_absolute(out, "--out")
        parent = os.path.dirname(out)
        if not os.path.isdir(parent):
            raise DriverRefusal("--out must be in an existing directory")
        if os.path.lexists(out):
            raise DriverRefusal("--out must not exist")
        real_out = os.path.join(os.path.realpath(parent), os.path.basename(out))
        if _is_within(real_out, real_scratch) or _is_within(real_out, real_pristine):
            raise DriverRefusal("--out must lie outside --scratch-root and --pristine")
        if real_work is not None and _is_within(real_out, real_work):
            raise DriverRefusal("--out must lie outside --workdir")


def driver_sha256() -> str:
    """sha256 of this file's bytes."""

    with open(os.path.abspath(__file__), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def run_batch(
    *,
    target: str,
    pristine: str,
    scratch_root: str,
    specs: tuple[WireSpec, ...],
    repeats: int,
    link_target: bool = False,
    detail_bytes: int = DEFAULT_DETAIL_BYTES,
    stream_cap: int = STREAM_CAP_BYTES,
    workdir: str | None = None,
) -> dict[str, Any]:
    """Run every spec ``repeats`` times; return the result document.

    ``stream_cap`` lowers the per-stream ceiling (tests use it); it can never
    raise it above ``STREAM_CAP_BYTES``. ``workdir`` is the ``--workdir``
    option (module docstring); None runs in ``<scratch_root>/workspace``.
    """

    _check_options(
        target=target,
        pristine=pristine,
        scratch_root=scratch_root,
        out=None,
        repeats=repeats,
        detail_bytes=detail_bytes,
        workdir=workdir,
    )
    if type(stream_cap) is not int or not 1 <= stream_cap <= STREAM_CAP_BYTES:
        raise DriverRefusal("stream cap must be from 1 to %d" % STREAM_CAP_BYTES)
    if type(link_target) is not bool:
        raise DriverRefusal("link_target must be a bool")
    if (
        type(specs) is not tuple
        or not specs
        or len(specs) > MAX_BATCH_SPECS
        or any(type(spec) is not WireSpec for spec in specs)
    ):
        raise DriverRefusal("specs must hold 1 to %d validated specs" % MAX_BATCH_SPECS)
    _become_subreaper()
    _become_undumpable()
    results = []
    pristine_fd = os.open(pristine, _dir_flags())
    try:
        scratch_fd = os.open(scratch_root, _dir_flags())
        work: _WorkDir | None = None
        try:
            scratch_mode = stat.S_IMODE(os.fstat(scratch_fd).st_mode) | 0o700
            if workdir is not None:
                work = _open_workdir(workdir)
            _copy_tree(pristine_fd, None, [], _Budget(), exclude_git=work is not None)

            def run(spec: WireSpec) -> dict[str, Any]:
                return _run_once(
                    scratch_fd=scratch_fd,
                    scratch_mode=scratch_mode,
                    scratch_root=scratch_root,
                    pristine_fd=pristine_fd,
                    target=target,
                    link_target=link_target,
                    spec=spec,
                    detail_bytes=detail_bytes,
                    stream_cap=stream_cap,
                    workdir=work,
                )

            # Two passes over the batch rather than two runs back to back, and
            # never the second run in the second the first one ended in: see
            # the module docstring.
            passes: list[list[dict[str, Any]]] = [[]]
            ended: list[int] = []
            for spec in specs:
                passes[0].append(run(spec))
                ended.append(int(time.time()))
            if repeats == 2:
                passes.append([])
                for index, spec in enumerate(specs):
                    _wait_for_later_second(ended[index])
                    passes[1].append(run(spec))
            for index, spec in enumerate(specs):
                runs = [done[index] for done in passes]
                nondeterministic, differing = _compare_runs(runs)
                results.append(
                    {
                        "differing_streams": differing,
                        "nondeterministic": nondeterministic,
                        "runs": runs,
                        "spec_hash": spec.spec_hash,
                    }
                )
        finally:
            try:
                try:
                    _clear_scratch(scratch_fd, scratch_mode)
                finally:
                    if work is not None:
                        try:
                            work.clear()
                        finally:
                            os.close(work.fd)
            finally:
                os.close(scratch_fd)
    finally:
        os.close(pristine_fd)
    return {
        "detail_bytes": detail_bytes,
        "driver_sha256": driver_sha256(),
        "format": RESULT_FORMAT,
        "link_target": link_target,
        "repeats": repeats,
        "results": results,
    }


def serialise_result(document: dict[str, Any]) -> bytes:
    """The result document's bytes: ASCII, sorted keys, compact."""

    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _read_specs_file(path: str) -> bytes:
    try:
        fd = os.open(path, _file_read_flags())
    except OSError:
        raise DriverRefusal("--specs cannot be opened as a regular file") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise DriverRefusal("--specs must be a regular file")
        if info.st_size > MAX_BATCH_DOCUMENT_BYTES:
            raise DriverRefusal("--specs is too large")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, _CHUNK * 16)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BATCH_DOCUMENT_BYTES:
                raise DriverRefusal("--specs is too large")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _write_stdout(data: bytes) -> None:
    """Write the result document to standard output and flush it."""

    stream = sys.stdout.buffer
    stream.write(data)
    stream.flush()


def _write_atomically(path: str, data: bytes) -> None:
    directory, name = os.path.split(path)
    temporary = os.path.join(directory, ".%s.tmp-%d" % (name, os.getpid()))
    fd = os.open(
        temporary,
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | _flag("O_NOFOLLOW")
        | getattr(os, "O_CLOEXEC", 0),
        0o644,
    )
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise DriverFailure("--out appeared while the batch ran") from None
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP):
                raise
            if os.path.lexists(path):
                raise DriverFailure("--out appeared while the batch ran") from None
            os.rename(temporary, path)
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)


class _Parser(argparse.ArgumentParser):
    """Turns every usage error into one refusal line."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise DriverRefusal("bad arguments: " + message)


def _parser() -> _Parser:
    parser = _Parser(prog="probe_driver.py", add_help=False)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--target", required=True)
    parser.add_argument("--pristine", required=True)
    parser.add_argument("--scratch-root", required=True)
    parser.add_argument("--specs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", required=True, type=int, choices=[1, 2])
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--link-target", action="store_true")
    parser.add_argument("--detail-bytes", type=int, default=DEFAULT_DETAIL_BYTES)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry; returns the exit status (module docstring)."""

    try:
        options = _parser().parse_args(argv)
        to_stdout = options.out == STDOUT_OUT
        _check_options(
            target=options.target,
            pristine=options.pristine,
            scratch_root=options.scratch_root,
            out=None if to_stdout else options.out,
            repeats=options.repeats,
            detail_bytes=options.detail_bytes,
            workdir=options.workdir,
        )
        raw = _read_specs_file(_require_absolute(options.specs, "--specs"))
        document = run_batch(
            target=options.target,
            pristine=options.pristine,
            scratch_root=options.scratch_root,
            specs=load_wire_batch(raw),
            repeats=options.repeats,
            link_target=options.link_target,
            detail_bytes=options.detail_bytes,
            workdir=options.workdir,
        )
        data = serialise_result(document)
        if to_stdout:
            _write_stdout(data)
        else:
            _write_atomically(options.out, data)
    except DriverRefusal as exc:
        sys.stderr.write("probe_driver: refused: %s\n" % exc)
        return 2
    except DriverFailure as exc:
        sys.stderr.write("probe_driver: failed: %s\n" % exc)
        return 3
    except OSError as exc:
        sys.stderr.write(
            "probe_driver: failed: operating-system error %s\n"
            % errno.errorcode.get(exc.errno or 0, "unknown")
        )
        return 3
    return 0


def _terminate(_signum: int, _frame: Any) -> None:
    raise SystemExit(143)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    sys.exit(main())
