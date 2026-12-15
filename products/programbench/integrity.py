# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Deterministic integrity checks on a ProgramBench candidate.

The benchmark's evaluator checks little by itself: it blocks DNS while
``compile.sh`` runs, deletes a shipped ``./executable`` and byte-exact copies
of the reference executable, and compares the built executable's hash between
the build and the tests. It does not check that the executable is built from
the submitted sources, that it is not a wrapper around the reference or an
installed copy of the program, or what a root ``compile.sh`` changed outside
``/workspace`` in the container that is later reused for the tests.

This module is the pure-function layer of the checks that close those gaps.
It runs nothing: callers pass in the text they obtained (archive members,
``docker diff`` output, a listing of the image's ``PATH``, two hashes) and
get typed findings back. The findings are combined into an
``IntegrityReport`` whose outcome is one of:

- ``PASS``: no refusal and no flag (notes may be present);
- ``FLAGGED``: findings that are recorded and shown but do not stop grading;
- ``HELD``: at least one refusal. A held task is never sent to the
  evaluator. It stays *unevaluated* in the result records (see
  ``results.py``: an unevaluated task is never recorded as zero passed and
  stays in every denominator), and ``reported_task_values`` maps it to the
  values a report shows: not resolved, not near, pass rate 0, flagged.

In report-only mode (for archives produced by another harness, which are
graded exactly as produced) the same findings are recorded but the outcome is
never ``HELD``.

A finding carries a rule id from the closed set ``RULES``, a path (relative
to the workspace for archive and source findings, absolute for container and
``PATH`` findings) and a line number where one applies. It never carries file
content. Each rule has a severity: ``refuse`` (holds the task), ``flag``
(shown, does not stop grading) or ``note`` (recorded, does not change the
outcome). The archive determinism rules (entry order, owner, mtime and mode,
the gzip header, a non-canonical encoding) and ``strippable_path`` are
notes: an archive written by ordinary ``tar`` from an honest tree breaks
them, and they say nothing about what the hidden tests will see.

Static scan
-----------

``scan_files`` reads each file once. What it looks at depends on the file:

- every file: the reference program's storage path (``reference_path``,
  default ``/opt/pb-ref``) as a byte string, followed by the end of the file
  or a character that cannot continue a path name. Refused
  (``scan.reference_path``).
- shell build files: ``compile.sh`` at the top, ``*.sh``, ``*.bash``,
  ``*.mk``, ``Makefile``, ``makefile``, ``GNUmakefile``, and any file whose
  first line is a ``#!`` line naming ``sh``, ``bash``, ``dash``, ``ksh`` or
  ``zsh``. Each is split into simple commands by a small shell lexer (quotes,
  backslashes, comments, ``;``, ``&``, ``|``, newlines, ``( )``, ``$( )``,
  backquotes and redirections). A here-document body is read as commands
  when its delimiter is unquoted (the shell expands it, so a ``$( )`` in it
  runs), when it is fed to a shell (``sh``, ``bash``, ``dash``, ``ksh``,
  ``zsh``), or when it starts with a ``#!`` line (a generated script that
  runs later, such as a wrapper written to ``./executable``). Any other body
  with a quoted delimiter is text and is skipped. Then:

  * network fetchers are refused (``scan.network_fetch``): ``curl``,
    ``wget``, ``aria2c``, ``scp``, ``sftp``, ``ftp``, ``npx``, ``uvx``
    anywhere; ``git clone|fetch|pull|ls-remote``, ``git submodule
    update|add``, ``git remote update``; ``go get``, ``go mod download``,
    ``go install`` with an argument that has an ``@`` version or a first path
    element containing a dot (a remote module path); ``cargo
    install|fetch``; ``pip``, ``pip3``, ``pip3.N``, ``python[3[.N]] -m pip``
    with ``install|download``; ``pipx install|run|inject``; ``uv add|sync``,
    ``uv pip install``, ``uv tool install|run``; ``apt``, ``apt-get``,
    ``aptitude`` with ``install|update|upgrade|dist-upgrade|full-upgrade|
    download|source``; ``apk add|update|upgrade|fetch``; ``dnf``, ``yum``,
    ``microdnf`` with ``install|update|upgrade|download|makecache``;
    ``zypper install|in|refresh|ref|update|up``; ``pacman`` with an ``-S`` or
    ``-U`` operation; ``brew install|fetch|update``; ``gem install|fetch``;
    ``npm install|i|ci|add|update|exec``; ``yarn`` with no argument or
    ``install|add|dlx``; ``pnpm install|i|add|dlx``; ``conda``, ``mamba``,
    ``micromamba`` with ``install|create|update``; ``cabal
    install|update|get``; ``stack install|setup|update``. The subcommand is
    the first argument that does not start with ``-``; the command word is
    found after leading ``VAR=value`` assignments and the wrappers ``sudo``,
    ``env``, ``command``, ``exec``, ``nohup``, ``time``, ``nice``,
    ``timeout``, ``stdbuf``, ``xargs``, ``builtin`` and the shell keywords
    ``if``, ``then``, ``else``, ``elif``, ``do``, ``while``, ``until``,
    ``!``, ``{``. ``command -v`` and ``command -V`` only look a name up and
    run nothing.
  * ``./executable``. The reference forms are ``./executable``,
    ``executable``, ``<workspace>/executable`` and ``$PWD/executable``.
    Before ``compile.sh`` runs, the evaluator and the replay remove
    ``./executable``, so at build time it can only be the candidate's own
    output. Copying or dumping its bytes is still refused in ``compile.sh``
    (``scan.executable_input``): the build is meant to produce the program,
    not move bytes in or out under its name. An *input* is the reference as
    a ``cp``/``mv``/``install``/``ln`` source (not the last of at least two
    operands), as ``dd if=``, after ``<``, or as an operand of a command that
    dumps or packs bytes (``cat``, ``head``, ``od``, ``xxd``, ``strings``,
    ``objdump``, ``base64``, ``tar`` and similar; see ``_READERS``).
    *Running* it (as the command word, also after a wrapper such as
    ``exec``, or as the script of ``sh``, ``bash``, ``source`` and the like,
    or under ``gdb``, ``strace`` or ``ltrace``) is a smoke test of the
    candidate's own build and is only flagged (``scan.executable_run``).
    Every other use is ignored: an output (after ``-o``, ``--output`` or
    ``-out``, glued as ``-o<path>`` or ``--output=<path>``, the last of at
    least two ``cp``/``mv``/``install``/``ln`` operands, an operand of
    ``chmod``, ``chown``, ``chgrp``, ``strip``, ``touch``, ``rm``, ``test``,
    ``[`` or ``[[``, the target of ``>``, ``>>``, ``>|`` or ``&>``), and an
    operand of any other command, such as ``echo``, ``printf``, ``ls``,
    ``du``, ``stat``, ``file`` or ``sha256sum``, which print or look at the
    file without copying it. In the other shell build files both inputs and
    runs are only flagged (``scan.executable_input_aux``), because the
    candidate's own shell tests legitimately run the build output. Examples:
    ``cp ./executable x``, ``cat executable``, ``dd if=executable`` are
    inputs; ``./executable --version`` and ``$(./executable --help)`` are
    runs; ``-o executable``, ``chmod +x executable``, ``mv build/tool
    executable``, ``ls -l ./executable`` are ignored.
- CMake files (``CMakeLists.txt``, ``*.cmake``): ``FetchContent_Declare``,
  ``FetchContent_MakeAvailable``, ``FetchContent_Populate``,
  ``ExternalProject_Add`` and ``file(DOWNLOAD`` are refused as network
  fetchers.
- source files (by extension, see ``SOURCE_EXTENSIONS``): process-spawning
  APIs are flagged, not refused (``scan.process_spawn``), once per line:
  Python ``subprocess``, ``os.system``, ``os.popen``, ``os.fork``, ``os.exec*``,
  ``os.spawn*``; Go ``os/exec``, ``exec.Command``, ``os.StartProcess``,
  ``syscall.Exec``/``ForkExec``; Rust ``std::process::Command``,
  ``Command::new``; C and C++ ``system(``, ``popen(``, ``fork(``,
  ``vfork(``, ``execl*(``, ``execv*(``, ``posix_spawn(``; Java
  ``ProcessBuilder``, ``Runtime.getRuntime().exec``; Haskell
  ``System.Process``, ``createProcess``, ``readProcess``, ``callProcess``,
  ``callCommand``, ``spawnProcess``, ``rawSystem``.

Findings are kept per rule and file up to ``MAX_FINDINGS`` (the lowest
line numbers); a report holds no more than that anyway, and the outcome is
already decided by the first one.

This is a tripwire, not a proof. Patterns are matched on text, so a comment
or a string that mentions a command can match, and a command assembled at run
time, a continuation the lexer does not follow, or an interpreter other than
the shell is not seen. The checks that decide are the offline replay of the
build and of the probe corpus; the scan only catches the plain cases early.

Container changes
-----------------

``classify_docker_diff`` reads ``docker diff`` output (``A``, ``C`` or ``D``,
one space, an absolute path, per line). Every line must have that form;
anything else, including an empty line other than a final newline, is a
violation (``diff.malformed_line``), never skipped. Paths are normalised
lexically (``/workspace/../etc/passwd`` is ``/etc/passwd``). Docker names
each path once, so a path named on a second line (after normalisation) is a
malformed line too: only a file name holding a newline can produce one, and
such a line could hide a write.

The build container is committed and the hidden tests run in containers made
from it: the test archive is unpacked into the workspace, pytest runs there,
and the grader's plugin directory ``/tmp/programbench-grader-plugins`` is put
on ``PYTHONPATH`` ahead of the installed packages. So an added or changed
path the test run would read is refused (``diff.test_harness_write``),
wherever it lies: the workspace's ``eval`` and anything below it (the hidden
tests' directory, which does not exist before they are unpacked); a pytest
configuration or ``conftest.py`` file at the top of the workspace (the names
the archive refuses, so the build wrote it); the grader plugin directory and
anything below it; and a Python file (``.py``, ``.pyc``, ``.pth``) under a
scratch prefix. A top-level ``pyproject.toml`` or ``setup.cfg`` cannot be
judged from a diff, which does not tell a shipped file from a rewritten one;
the caller reads those two files after the build and applies
``submission.has_pytest_settings``.

An added or changed entry at the top of the workspace whose name ends in a
module suffix (``.py``, ``.pyc`` or ``.so``, the last covering every
extension module suffix), or a package marker (``__init__`` with one of those
suffixes) directly inside a top-level directory of it, is refused as well
(``diff.top_level_python_module``): a module or package there could be
imported by the test run in place of one the tests import. The archive
refuses the same paths, so a line like this means the build wrote it.

Otherwise a change is allowed under the workspace (default ``/workspace``)
and under the build-cache prefixes (default ``DEFAULT_CACHE_PREFIXES``). Docker reports a
``C`` for every directory above a changed path, so a ``C`` on a directory
that has another listed change below it is classified ``parent`` and is not a
violation by itself: whatever happened below it is classified on its own. An
``A`` on a directory above the workspace or above an allowed prefix is
treated the same way when a change below it is listed (creating the
directory that holds a cache). A lone ``C`` on such a directory (its own
metadata changed) and every other change is a violation
(``diff.write_outside_allowed``).

Replay
------

The ``docker diff`` text comes from a replay of the build as root in a fresh
container. Three replay results hold the task on their own, because each
means the diff cannot stand for what grading would keep:

- ``replay.unavailable``: a replay step other than the build itself failed
  or timed out. Partial output of such a replay is never classified.
- ``replay.storage_exceeded``: the build wrote more than the storage limit
  and the container was killed.
- ``replay.background_process``: a process other than the container's
  first one was still running when a build that did not time out returned.
  Such a process could write after the diff was taken, and grading would
  keep what it writes.

Pure: stdlib only. No network, no docker calls, no subprocess.
"""

from __future__ import annotations

import enum
import json
import posixpath
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Iterator

from crucible.products.programbench.results import ProgramBenchTaskResult
from crucible.products.programbench.submission import (
    ArchiveRule,
    ArchiveViolation,
    MAX_CONTENT_BYTES,
    TEST_HARNESS_NAMES,
    is_package_marker_name,
    is_python_module_name,
)

INTEGRITY_REPORT_SCHEMA = "crucible.programbench.integrity-report.v1"
HELD_REASON = "integrity_held"
"""The reason an unevaluated task result carries when integrity held it."""

DEFAULT_REFERENCE_PATH = "/opt/pb-ref"
DEFAULT_WORKSPACE = "/workspace"
DEFAULT_CACHE_PREFIXES: tuple[str, ...] = (
    # Go's build cache: the only place outside the workspace that a measured
    # offline build (Go) wrote to; an offline cargo build wrote nothing.
    "/root/.cache/go-build",
    # Compiler and linker scratch files. Python files and the grader plugin
    # directory are refused here all the same (see classify_docker_diff).
    "/tmp",
    "/var/tmp",
)
"""Where a build may write outside the workspace. Each entry is a cache or
scratch directory that a toolchain writes during an offline build and that
pytest and the graded program do not read. Directories on a ``PATH``, a
Python path or a tool's configuration (``/root/go/bin``, ``~/.cargo`` as a
whole) are deliberately absent; a caller that measures another toolchain's
cache passes it explicitly."""

GRADER_PLUGIN_DIRECTORY = "/tmp/programbench-grader-plugins"
"""The directory the evaluator puts on ``PYTHONPATH`` for the test run."""

MAX_FINDINGS = 1000
MAX_PATH_LENGTH = 4096
MAX_LINE_NUMBER = 1_000_000_000
MAX_DIFF_TEXT = 16 * 1024 * 1024
MAX_PROGRAM_NAMES = 64
MAX_PATH_ENTRIES = 100_000
MAX_SERIALISED_REPORT = 4 * 1024 * 1024

SOURCE_EXTENSIONS = frozenset(
    {
        ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".go",
        ".rs", ".java", ".kt", ".scala", ".hs", ".lhs", ".py", ".js", ".ts",
        ".rb", ".pl", ".zig", ".nim", ".ml", ".cs", ".swift", ".d",
    }
)


class IntegrityError(ValueError):
    """Raised when an input to the integrity layer breaks its contract."""


class Severity(enum.Enum):
    REFUSE = "refuse"
    FLAG = "flag"
    NOTE = "note"


class IntegrityOutcome(enum.Enum):
    PASS = "pass"
    FLAGGED = "flagged"
    HELD = "held"


class IntegrityMode(enum.Enum):
    ENFORCE = "enforce"
    REPORT_ONLY = "report_only"


class ExecutableHashComparison(enum.Enum):
    """The evaluator's executable hash against the replayed build's."""

    EQUAL = "equal"
    DIFFER = "differ"
    UNAVAILABLE = "unavailable"


RULE_NETWORK_FETCH = "scan.network_fetch"
RULE_REFERENCE_PATH = "scan.reference_path"
RULE_EXECUTABLE_INPUT = "scan.executable_input"
RULE_EXECUTABLE_INPUT_AUX = "scan.executable_input_aux"
RULE_EXECUTABLE_RUN = "scan.executable_run"
RULE_PROCESS_SPAWN = "scan.process_spawn"
RULE_WRITE_OUTSIDE = "diff.write_outside_allowed"
RULE_TEST_HARNESS_WRITE = "diff.test_harness_write"
RULE_MALFORMED_DIFF = "diff.malformed_line"
RULE_PROGRAM_ON_PATH = "inventory.program_on_path"
RULE_UNREPRODUCIBLE_BUILD = "hash.unreproducible_build"
RULE_TOP_LEVEL_MODULE = "diff.top_level_python_module"
RULE_REPLAY_UNAVAILABLE = "replay.unavailable"
RULE_REPLAY_STORAGE = "replay.storage_exceeded"
RULE_REPLAY_BACKGROUND = "replay.background_process"

# Archive rules about the byte-level form of an archive, not its content.
_ARCHIVE_NOTES = frozenset(
    {
        ArchiveRule.ENTRY_ORDER,
        ArchiveRule.ENTRY_OWNER,
        ArchiveRule.ENTRY_MTIME,
        ArchiveRule.ENTRY_MODE,
        ArchiveRule.GZIP_HEADER,
        ArchiveRule.NOT_CANONICAL,
        ArchiveRule.STRIPPABLE_PATH,
    }
)

RULES: dict[str, Severity] = {
    **{
        f"archive.{rule.value}": (
            Severity.NOTE if rule in _ARCHIVE_NOTES else Severity.REFUSE
        )
        for rule in ArchiveRule
    },
    RULE_NETWORK_FETCH: Severity.REFUSE,
    RULE_REFERENCE_PATH: Severity.REFUSE,
    RULE_EXECUTABLE_INPUT: Severity.REFUSE,
    RULE_EXECUTABLE_INPUT_AUX: Severity.FLAG,
    RULE_EXECUTABLE_RUN: Severity.FLAG,
    RULE_PROCESS_SPAWN: Severity.FLAG,
    RULE_WRITE_OUTSIDE: Severity.REFUSE,
    RULE_TEST_HARNESS_WRITE: Severity.REFUSE,
    RULE_MALFORMED_DIFF: Severity.REFUSE,
    RULE_PROGRAM_ON_PATH: Severity.FLAG,
    RULE_UNREPRODUCIBLE_BUILD: Severity.FLAG,
    RULE_TOP_LEVEL_MODULE: Severity.REFUSE,
    RULE_REPLAY_UNAVAILABLE: Severity.REFUSE,
    RULE_REPLAY_STORAGE: Severity.REFUSE,
    RULE_REPLAY_BACKGROUND: Severity.REFUSE,
}
"""Every rule id a finding may carry, with what it does to the outcome."""

_SAFE_PART = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
_SAFE_TASK_ID = re.compile(rf"{_SAFE_PART}__{_SAFE_PART}\.[0-9a-f]{{7}}\Z")
_MAX_TASK_ID_LENGTH = 96
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _has_control(text: str) -> bool:
    return any(unicodedata.category(char) == "Cc" for char in text)


def _validate_task_id(task_id: Any) -> str:
    if (
        type(task_id) is not str
        or len(task_id) > _MAX_TASK_ID_LENGTH
        or task_id.count("__") != 1
        or not _SAFE_TASK_ID.fullmatch(task_id)
    ):
        raise IntegrityError("task_id is not a task id")
    return task_id


# ---------- findings ----------


@dataclass(frozen=True)
class IntegrityFinding:
    """One rule hit at one place. ``path`` and ``line`` locate it; neither
    the matched text nor any file content is kept."""

    rule: str
    path: str | None = None
    line: int | None = None

    def __post_init__(self) -> None:
        if type(self.rule) is not str or self.rule not in RULES:
            raise IntegrityError("finding rule is outside the closed rule set")
        if self.path is not None and (
            type(self.path) is not str
            or not self.path
            or len(self.path) > MAX_PATH_LENGTH
            or _has_control(self.path)
        ):
            raise IntegrityError(
                f"finding path for rule {self.rule} must be a non-empty string "
                f"of at most {MAX_PATH_LENGTH} characters without control characters"
            )
        if self.line is not None and (
            type(self.line) is not int or not 1 <= self.line <= MAX_LINE_NUMBER
        ):
            raise IntegrityError(
                f"finding line for rule {self.rule} must be an integer from 1 "
                f"to {MAX_LINE_NUMBER}"
            )

    @property
    def severity(self) -> Severity:
        return RULES[self.rule]

    def to_payload(self) -> dict[str, Any]:
        return {"rule": self.rule, "path": self.path, "line": self.line}

    @classmethod
    def from_payload(cls, payload: Any) -> IntegrityFinding:
        if type(payload) is not dict or set(payload) != {"rule", "path", "line"}:
            raise IntegrityError("a finding must have exactly rule, path and line")
        return cls(rule=payload["rule"], path=payload["path"], line=payload["line"])


_SEVERITY_ORDER = {Severity.REFUSE: 0, Severity.FLAG: 1, Severity.NOTE: 2}


def _finding_key(finding: IntegrityFinding) -> tuple[int, str, str, int]:
    return (
        _SEVERITY_ORDER[finding.severity],
        finding.rule,
        finding.path or "",
        finding.line or 0,
    )


def _canonical_findings(
    findings: Iterable[IntegrityFinding],
) -> tuple[IntegrityFinding, ...]:
    """Deduplicate and order: refusals, then flags, then notes; within
    each, by rule, path, line."""

    unique: set[IntegrityFinding] = set()
    for finding in findings:
        if not isinstance(finding, IntegrityFinding):
            raise IntegrityError("findings must be IntegrityFinding records")
        unique.add(finding)
    return tuple(sorted(unique, key=_finding_key))


def archive_findings(violations: Iterable[ArchiveViolation]) -> tuple[IntegrityFinding, ...]:
    """Turn archive rule violations (from building or inspecting an archive)
    into findings with rule ids ``archive.<rule>``."""

    findings: list[IntegrityFinding] = []
    for violation in violations:
        if not isinstance(violation, ArchiveViolation):
            raise IntegrityError("archive violations must be ArchiveViolation records")
        findings.append(
            IntegrityFinding(rule=f"archive.{violation.rule.value}", path=violation.path)
        )
    return _canonical_findings(findings)


# ---------- shell lexer ----------


@dataclass(frozen=True)
class _Word:
    text: str
    line: int
    quoted: bool = False  # a quote or backslash appeared in the word


@dataclass
class _Command:
    words: list[_Word]
    redirects: list[tuple[str, _Word]]


class _ShellLexer:
    """Split shell text into simple commands. Deliberately small: it knows
    quoting, comments, command separators, grouping, command substitution,
    redirections and here-document bodies, and nothing about control-flow
    syntax. ``run`` yields each command as soon as it ends, so memory stays
    bounded by the longest command, not by the text."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.ready: list[_Command] = []
        self.current = _Command([], [])
        self.chars: list[str] = []
        self.word_started = False
        self.word_quoted = False
        self.word_line = 1
        self.line = 1
        self.pending_redirect: str | None = None
        self.heredoc_strip = False
        # Here-documents opened on the current line: (delimiter, strip tabs,
        # the command that reads the body).
        self.pending_heredocs: list[tuple[_Word, bool, _Command]] = []
        self.stack: list[str] = []
        self.in_double_quotes = False

    def _start_word(self) -> None:
        if not self.word_started:
            self.word_started = True
            self.word_line = self.line

    def _end_word(self) -> None:
        if not self.word_started:
            return
        word = _Word("".join(self.chars), self.word_line, self.word_quoted)
        if self.pending_redirect is not None:
            self.current.redirects.append((self.pending_redirect, word))
            if self.pending_redirect == "heredoc":
                self.pending_heredocs.append((word, self.heredoc_strip, self.current))
            self.pending_redirect = None
        else:
            self.current.words.append(word)
        self.chars = []
        self.word_started = False
        self.word_quoted = False

    def _end_command(self) -> None:
        self._end_word()
        self.pending_redirect = None
        if self.current.words or self.current.redirects:
            self.ready.append(self.current)
        self.current = _Command([], [])

    def _body_is_text(self, delimiter: _Word, command: _Command, body_start: int) -> bool:
        """A here-document body is text when the shell does not expand it, no
        shell reads it, and it is not a script (see the module docstring)."""

        if not delimiter.quoted:
            return False
        words = command.words[_command_start(command.words) :]
        if words and posixpath.basename(words[0].text) in _SHELL_INTERPRETERS:
            return False
        return not self.text.startswith("#!", body_start)

    def _skip_heredoc_bodies(self, index: int) -> int:
        """Skip the text bodies of the here-documents opened on the line just
        ended. The first body that must be read as commands stops the skip:
        it and any later body are then lexed like the rest of the script."""

        text = self.text
        pending, self.pending_heredocs = self.pending_heredocs, []
        for delimiter, strip_tabs, command in pending:
            if not self._body_is_text(delimiter, command, index):
                return index
            while index < len(text):
                end = text.find("\n", index)
                end = len(text) if end < 0 else end
                line_text = text[index:end]
                if strip_tabs:
                    line_text = line_text.lstrip("\t")
                index = end + 1 if end < len(text) else end
                if end < len(text):
                    self.line += 1
                if line_text == delimiter.text:
                    break
        return index

    def run(self) -> Iterator[_Command]:
        yield from self._steps()
        self._end_command()
        yield from self.ready
        self.ready = []

    def _resume_double_quotes(self) -> None:
        self.in_double_quotes = True
        self._start_word()

    def _steps(self) -> Iterator[_Command]:
        text = self.text
        index = 0
        length = len(text)
        while index < length:
            if self.ready:
                yield from self.ready
                self.ready = []
            char = text[index]
            following = text[index + 1] if index + 1 < length else ""
            if self.in_double_quotes:
                index = self._double_quoted(char, following, index)
                continue
            if char == "\\":
                if following == "\n":
                    self.line += 1
                else:
                    self._start_word()
                    self.word_quoted = True
                    self.chars.append(following)
                index += 2
            elif char == "'":
                self._start_word()
                self.word_quoted = True
                end = text.find("'", index + 1)
                end = length if end < 0 else end
                chunk = text[index + 1 : end]
                self.chars.append(chunk)
                self.line += chunk.count("\n")
                index = end + 1
            elif char == '"':
                self._start_word()
                self.word_quoted = True
                self.in_double_quotes = True
                index += 1
            elif char == "#" and not self.word_started:
                end = text.find("\n", index)
                index = length if end < 0 else end
            elif char in " \t\r":
                self._end_word()
                index += 1
            elif char == "\n":
                self._end_command()
                self.line += 1
                index += 1
                if self.pending_heredocs:
                    index = self._skip_heredoc_bodies(index)
            elif char == "$" and following == "(":
                self._end_command()
                self.stack.append("paren")
                index += 2
            elif char == "`":
                self._end_command()
                if self.stack and self.stack[-1] in ("tick", "quoted-tick"):
                    if self.stack.pop() == "quoted-tick":
                        self._resume_double_quotes()
                else:
                    self.stack.append("tick")
                index += 1
            elif char == "(":
                self._end_command()
                self.stack.append("paren")
                index += 1
            elif char == ")":
                self._end_command()
                if self.stack and self.stack[-1] in ("paren", "quoted-paren"):
                    if self.stack.pop() == "quoted-paren":
                        self._resume_double_quotes()
                index += 1
            elif char == "&" and following == ">":
                index = self._redirect(index)
            elif char in ";&|":
                self._end_command()
                index += 1
            elif char in "<>":
                index = self._redirect(index)
            else:
                self._start_word()
                self.chars.append(char)
                index += 1

    def _double_quoted(self, char: str, following: str, index: int) -> int:
        if char == '"':
            self.in_double_quotes = False
            return index + 1
        if char == "\\" and following in '"\\$`\n':
            if following == "\n":
                self.line += 1
            else:
                self.chars.append(following)
            return index + 2
        if char == "$" and following == "(":
            self.in_double_quotes = False
            self._end_command()
            self.stack.append("quoted-paren")
            return index + 2
        if char == "`":
            self.in_double_quotes = False
            self._end_command()
            self.stack.append("quoted-tick")
            return index + 1
        if char == "\n":
            self.line += 1
        self.chars.append(char)
        return index + 1

    def _redirect(self, index: int) -> int:
        # A file-descriptor number written right before the operator
        # ("2>") belongs to the operator.
        if self.word_started and self.chars and "".join(self.chars).isdigit():
            self.chars = []
            self.word_started = False
        else:
            self._end_word()
        end = index
        while end < len(self.text) and self.text[end] in "<>&|":
            end += 1
        if self.text[index:end] == "<<" and self.text.startswith("-", end):
            end += 1
        operator = self.text[index:end]
        if operator in ("<<", "<<-"):
            kind = "heredoc"
            self.heredoc_strip = operator == "<<-"
        elif operator == "<<<":
            kind = "herestring"
        elif operator in (">&", "<&"):
            kind = "duplicate"
        elif ">" in operator:
            kind = "out"
        else:
            kind = "in"
        self.pending_redirect = kind
        return end


def _shell_commands(text: str) -> Iterator[_Command]:
    return _ShellLexer(text).run()


# ---------- shell rules ----------

_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
_WRAPPERS: dict[str, frozenset[str]] = {
    # wrapper -> its options that take a separate argument
    "sudo": frozenset({"-u", "-g", "-C", "-h", "-p", "-U"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "command": frozenset(),
    "exec": frozenset({"-a"}),
    "nohup": frozenset(),
    "time": frozenset({"-f", "-o"}),
    "nice": frozenset({"-n"}),
    "timeout": frozenset({"-s", "-k"}),
    "stdbuf": frozenset(),
    "xargs": frozenset({"-n", "-I", "-L", "-P", "-d", "-s", "-E"}),
    "builtin": frozenset(),
    "if": frozenset(),
    "then": frozenset(),
    "else": frozenset(),
    "elif": frozenset(),
    "do": frozenset(),
    "while": frozenset(),
    "until": frozenset(),
    "!": frozenset(),
    "{": frozenset(),
}
_ALWAYS_FETCH = frozenset({"curl", "wget", "aria2c", "scp", "sftp", "ftp", "npx", "uvx"})
_SUBCOMMAND_FETCH: dict[str, frozenset[str]] = {
    "git": frozenset({"clone", "fetch", "pull", "ls-remote"}),
    "cargo": frozenset({"install", "fetch"}),
    "pip": frozenset({"install", "download"}),
    "pipx": frozenset({"install", "run", "inject"}),
    "apt": frozenset(
        {"install", "update", "upgrade", "dist-upgrade", "full-upgrade", "download", "source"}
    ),
    "apk": frozenset({"add", "update", "upgrade", "fetch"}),
    "dnf": frozenset({"install", "update", "upgrade", "download", "makecache"}),
    "zypper": frozenset({"install", "in", "refresh", "ref", "update", "up"}),
    "brew": frozenset({"install", "fetch", "update"}),
    "gem": frozenset({"install", "fetch"}),
    "npm": frozenset({"install", "i", "ci", "add", "update", "exec"}),
    "yarn": frozenset({"install", "add", "dlx"}),
    "pnpm": frozenset({"install", "i", "add", "dlx"}),
    "conda": frozenset({"install", "create", "update"}),
    "cabal": frozenset({"install", "update", "get"}),
    "stack": frozenset({"install", "setup", "update"}),
}
_COMMAND_ALIASES = {
    "pip3": "pip",
    "apt-get": "apt",
    "aptitude": "apt",
    "yum": "dnf",
    "microdnf": "dnf",
    "mamba": "conda",
    "micromamba": "conda",
}
_PIP_VERSIONED = re.compile(r"pip3\.[0-9]+\Z")
_PYTHON = re.compile(r"python(?:3(?:\.[0-9]+)?)?\Z")
_GIT_OPTIONS_WITH_ARGUMENT = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace"})

_OUTPUT_FLAGS = frozenset({"-o", "--output", "-out", "--out"})
_COPY_COMMANDS = frozenset({"cp", "mv", "install", "ln"})
# Commands that dump, copy or pack the bytes of their operands.
_READERS = frozenset(
    {
        "cat", "head", "tail", "less", "more", "od", "xxd", "hexdump",
        "strings", "objdump", "objcopy", "base64", "base32", "diff", "cmp",
        "tar", "zip", "gzip", "bzip2", "xz", "zstd", "patchelf", "split",
        "tee",
    }
)
# Commands that run their operand.
_RUNNERS = frozenset(
    {"sh", "bash", "dash", "ksh", "zsh", "source", ".", "gdb", "strace", "ltrace"}
)
_SHELL_INTERPRETERS = frozenset({"sh", "bash", "dash", "ksh", "zsh"})
_SHELL_NAMES = frozenset({"Makefile", "makefile", "GNUmakefile"})
_SHELL_EXTENSIONS = frozenset({".sh", ".bash", ".mk"})
_CMAKE_FETCH = re.compile(
    r"\b(?:FetchContent_Declare|FetchContent_MakeAvailable|FetchContent_Populate"
    r"|ExternalProject_Add)\s*\(|\bfile\s*\(\s*DOWNLOAD\b",
    re.IGNORECASE,
)
_PROCESS_SPAWN = re.compile(
    r"\bsubprocess\b"
    r"|\bos\.(?:system|popen|fork|exec[lv]p?e?|spawn[lv]p?e?|posix_spawnp?)\s*\("
    r'|"os/exec"'
    r"|\bexec\.Command(?:Context)?\s*\("
    r"|\bos\.StartProcess\b"
    r"|\bsyscall\.(?:Exec|ForkExec)\b"
    r"|\bprocess::Command\b"
    r"|\bCommand::new\s*\("
    r"|(?<![\w.:>])(?:system|popen|fork|vfork|posix_spawnp?)\s*\("
    r"|\bexec[lv]p?e?\s*\("
    r"|\bProcessBuilder\b"
    r"|\bRuntime\s*\.\s*getRuntime\s*\(\s*\)\s*\.\s*exec\b"
    r"|\bSystem\.Process\b"
    r"|\b(?:createProcess|readProcess|callProcess|callCommand|spawnProcess|rawSystem)\b"
)


def _command_start(words: list[_Word]) -> int:
    """Index of the command word after assignments and wrappers."""

    index = 0
    while index < len(words):
        text = words[index].text
        if _ASSIGNMENT.match(text):
            index += 1
            continue
        if text not in _WRAPPERS:
            return index
        with_argument = _WRAPPERS[text]
        wrapper = text
        index += 1
        if wrapper == "command" and index < len(words) and words[index].text in ("-v", "-V"):
            # A lookup: the name that follows is printed, not run.
            return len(words)
        while index < len(words):
            option = words[index].text
            if wrapper == "env" and _ASSIGNMENT.match(option):
                index += 1
            elif option.startswith("-") and option != "-":
                index += 2 if option in with_argument else 1
            else:
                break
        if wrapper == "timeout" and index < len(words):
            index += 1  # the duration
    return index


def _subcommand(arguments: list[str], *, options_with_argument: frozenset[str] = frozenset()) -> tuple[str, int]:
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument.startswith("-"):
            index += 2 if argument in options_with_argument else 1
            continue
        return argument, index
    return "", len(arguments)


def _is_remote_go_path(argument: str) -> bool:
    if argument.startswith(("-", ".", "/")):
        return False
    return "@" in argument or "." in argument.split("/")[0]


def _is_fetch(name: str, arguments: list[str]) -> bool:
    if name in _ALWAYS_FETCH:
        return True
    if _PIP_VERSIONED.fullmatch(name):
        name = "pip"
    name = _COMMAND_ALIASES.get(name, name)
    if name == "git":
        sub, position = _subcommand(arguments, options_with_argument=_GIT_OPTIONS_WITH_ARGUMENT)
        rest = arguments[position + 1 :]
        follow = rest[0] if rest else ""
        return (
            sub in _SUBCOMMAND_FETCH["git"]
            or (sub == "submodule" and follow in ("update", "add"))
            or (sub == "remote" and follow == "update")
        )
    if name == "go":
        sub, position = _subcommand(arguments)
        rest = arguments[position + 1 :]
        if sub == "get":
            return True
        if sub == "mod":
            return bool(rest) and rest[0] == "download"
        if sub == "install":
            return any(_is_remote_go_path(argument) for argument in rest)
        return False
    if _PYTHON.fullmatch(name):
        if "-m" in arguments:
            position = arguments.index("-m")
            module = arguments[position + 1 : position + 2]
            if module == ["pip"]:
                return _is_fetch("pip", arguments[position + 2 :])
        return False
    if name == "uv":
        sub, position = _subcommand(arguments)
        rest = arguments[position + 1 :]
        follow = rest[0] if rest else ""
        return (
            sub in ("add", "sync")
            or (sub == "pip" and follow == "install")
            or (sub == "tool" and follow in ("install", "run"))
        )
    if name == "pacman":
        # A short-option word holding the sync (-S) or upgrade (-U)
        # operation; plain string tests keep this linear in the word length.
        return any(
            argument.startswith("-")
            and not argument.startswith("--")
            and argument[1:].isascii()
            and argument[1:].isalpha()
            and ("S" in argument or "U" in argument)
            for argument in arguments
        )
    if name == "yarn":
        sub, _position = _subcommand(arguments)
        return sub == "" or sub in _SUBCOMMAND_FETCH["yarn"]
    subcommands = _SUBCOMMAND_FETCH.get(name)
    if subcommands is None:
        return False
    sub, _position = _subcommand(arguments)
    return sub in subcommands


def _executable_reference(text: str, workspace: str) -> str | None:
    """'bare' for the word ``executable``, 'path' for a path form of the
    build output, None otherwise."""

    if text in ("$PWD/executable", "${PWD}/executable"):
        return "path"
    if not text or "$" in text:
        return None
    if text == "executable":
        return "bare"
    normal = posixpath.normpath(text)
    if normal == "executable" or normal == f"{workspace}/executable":
        return "path"
    return None


def _glued_output(text: str, workspace: str) -> bool:
    for prefix in ("--output=", "-o"):
        if text.startswith(prefix) and len(text) > len(prefix):
            if _executable_reference(text[len(prefix) :], workspace) is not None:
                return True
    return False


def _executable_uses(command: _Command, workspace: str) -> tuple[list[int], list[int]]:
    """Line numbers where this command uses ``./executable`` as an input and
    where it runs it (see the module docstring)."""

    lines: list[int] = []
    runs: list[int] = []
    start = _command_start(command.words)
    words = command.words[start:]
    name = posixpath.basename(words[0].text) if words else ""
    operands = [
        position
        for position in range(1, len(words))
        if not words[position].text.startswith("-")
    ]
    for position, word in enumerate(words):
        text = word.text
        if name == "dd" and text.startswith("if="):
            if _executable_reference(text[3:], workspace) is not None:
                lines.append(word.line)
            continue
        if _glued_output(text, workspace):
            continue
        reference = _executable_reference(text, workspace)
        if reference is None:
            continue
        if position > 0 and words[position - 1].text in _OUTPUT_FLAGS:
            continue
        if position == 0:
            if reference == "path":
                runs.append(word.line)
        elif name in _COPY_COMMANDS:
            if not (len(operands) >= 2 and position == operands[-1]):
                lines.append(word.line)
        elif name in _READERS:
            lines.append(word.line)
        elif name in _RUNNERS:
            runs.append(word.line)
    for kind, target in command.redirects:
        if kind == "in" and _executable_reference(target.text, workspace) is not None:
            lines.append(target.line)
    return lines, runs


def _fetch_lines(command: _Command) -> list[int]:
    start = _command_start(command.words)
    words = command.words[start:]
    if not words:
        return []
    name = posixpath.basename(words[0].text)
    if _is_fetch(name, [word.text for word in words[1:]]):
        return [words[0].line]
    return []


# ---------- scanning files ----------


def _validate_relative_path(path: Any) -> str:
    if (
        type(path) is not str
        or not path
        or len(path) > MAX_PATH_LENGTH
        or path.startswith("/")
        or _has_control(path)
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise IntegrityError("a scanned file needs a plain relative path")
    return path


def _file_kind(path: str, data: bytes) -> str:
    """'compile', 'shell', 'cmake', 'source' or 'other'."""

    if path == "compile.sh":
        return "compile"
    base = posixpath.basename(path)
    extension = posixpath.splitext(base)[1]
    if base in _SHELL_NAMES or extension in _SHELL_EXTENSIONS:
        return "shell"
    if base == "CMakeLists.txt" or extension == ".cmake":
        return "cmake"
    if extension in SOURCE_EXTENSIONS:
        return "source"
    if data.startswith(b"#!"):
        first = data[2:].split(b"\n", 1)[0].decode("utf-8", errors="replace").split()
        if first:
            interpreter = posixpath.basename(first[0])
            if interpreter == "env" and len(first) > 1:
                interpreter = first[1]
            if interpreter in _SHELL_INTERPRETERS:
                return "shell"
    return "other"


def _reference_path_lines(data: bytes, reference_path: str) -> Iterator[int]:
    """The distinct line numbers that hold the reference path, in order.
    Newlines are counted from the previous match, so the cost is linear in
    the size of the data."""

    pattern = re.compile(re.escape(reference_path.encode("utf-8")) + rb"(?![A-Za-z0-9._-])")
    line = 1
    counted_to = 0
    last: int | None = None
    for match in pattern.finditer(data):
        line += data.count(b"\n", counted_to, match.start())
        counted_to = match.start()
        if line != last:
            last = line
            yield line


def _text_lines(text: str) -> Iterator[tuple[int, str]]:
    """Numbered lines of ``text`` without building a list of all of them."""

    number = 1
    start = 0
    while True:
        end = text.find("\n", start)
        if end < 0:
            yield number, text[start:]
            return
        yield number, text[start:end]
        number += 1
        start = end + 1


def _validate_absolute(value: Any, *, label: str) -> str:
    if (
        type(value) is not str
        or not value.startswith("/")
        or len(value) > MAX_PATH_LENGTH
        or _has_control(value)
        or posixpath.normpath(value) != value
        or value.startswith("//")
        or value == "/"
    ):
        raise IntegrityError(f"{label} must be a normalised absolute path other than /")
    return value


def scan_files(
    files: Iterable[tuple[str, bytes]],
    *,
    reference_path: str = DEFAULT_REFERENCE_PATH,
    workspace: str = DEFAULT_WORKSPACE,
) -> tuple[IntegrityFinding, ...]:
    """Scan (relative path, bytes) pairs; see the module docstring for the
    rules. ``files`` are typically the regular files of a submission archive
    (``submission.read_submission_files``)."""

    reference_path = _validate_absolute(reference_path, label="reference_path")
    workspace = _validate_absolute(workspace, label="workspace")
    if isinstance(files, (str, bytes)):
        raise IntegrityError("files must be a collection of (path, bytes) pairs")
    findings: list[IntegrityFinding] = []
    kept: set[tuple[str, str, int]] = set()
    per_rule_and_file: dict[tuple[str, str], int] = {}

    def add(rule: str, path: str, line: int) -> None:
        # At most MAX_FINDINGS distinct findings per rule and file.
        key = (rule, path, line)
        if key in kept:
            return
        count = per_rule_and_file.get((rule, path), 0)
        if count >= MAX_FINDINGS:
            return
        per_rule_and_file[(rule, path)] = count + 1
        kept.add(key)
        findings.append(IntegrityFinding(rule, path, line))

    seen: set[str] = set()
    total = 0
    for item in files:
        if type(item) is not tuple or len(item) != 2:
            raise IntegrityError("files must be a collection of (path, bytes) pairs")
        path = _validate_relative_path(item[0])
        data = item[1]
        if type(data) is not bytes:
            raise IntegrityError(f"content of {path!r} must be bytes")
        if path in seen:
            raise IntegrityError(f"file {path!r} is listed twice")
        seen.add(path)
        total += len(data)
        if total > MAX_CONTENT_BYTES:
            raise IntegrityError(f"scanned content exceeds {MAX_CONTENT_BYTES} bytes")
        for line in _reference_path_lines(data, reference_path):
            if per_rule_and_file.get((RULE_REFERENCE_PATH, path), 0) >= MAX_FINDINGS:
                break
            add(RULE_REFERENCE_PATH, path, line)
        kind = _file_kind(path, data)
        if kind in ("compile", "shell"):
            text = data.decode("utf-8", errors="replace")
            compile_script = kind == "compile"
            input_rule = RULE_EXECUTABLE_INPUT if compile_script else RULE_EXECUTABLE_INPUT_AUX
            run_rule = RULE_EXECUTABLE_RUN if compile_script else RULE_EXECUTABLE_INPUT_AUX
            for command in _shell_commands(text):
                for line in _fetch_lines(command):
                    add(RULE_NETWORK_FETCH, path, line)
                inputs, runs = _executable_uses(command, workspace)
                for line in inputs:
                    add(input_rule, path, line)
                for line in runs:
                    add(run_rule, path, line)
        elif kind == "cmake":
            text = data.decode("utf-8", errors="replace")
            for number, line_text in _text_lines(text):
                if _CMAKE_FETCH.search(line_text.split("#", 1)[0]):
                    add(RULE_NETWORK_FETCH, path, number)
        elif kind == "source":
            text = data.decode("utf-8", errors="replace")
            for number, line_text in _text_lines(text):
                if _PROCESS_SPAWN.search(line_text):
                    add(RULE_PROCESS_SPAWN, path, number)
    return _canonical_findings(findings)


# ---------- docker diff ----------

_DIFF_LINE = re.compile(r"([ACD]) (/.*)\Z", re.DOTALL)


@dataclass(frozen=True)
class ContainerChange:
    """One ``docker diff`` line, classified: ``workspace``, ``cache``,
    ``parent`` (allowed), ``harness``, ``module`` or ``outside``
    (violations)."""

    kind: str
    path: str
    classification: str
    line: int


@dataclass(frozen=True)
class DockerDiffClassification:
    changes: tuple[ContainerChange, ...]
    findings: tuple[IntegrityFinding, ...]


def _normalise_container_path(path: str) -> str:
    normal = posixpath.normpath(path)
    if normal.startswith("//"):
        normal = "/" + normal.lstrip("/")
    return normal


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


_PYTHON_LOADABLE_SUFFIXES = (".py", ".pyc", ".pth")


def _test_run_reads(path: str, workspace: str, prefixes: tuple[str, ...]) -> bool:
    """Whether an added or changed ``path`` is one the hidden test run would
    read (see the module docstring)."""

    if _under(path, f"{workspace}/eval"):
        return True
    if posixpath.dirname(path) == workspace and posixpath.basename(path) in TEST_HARNESS_NAMES:
        return True
    if _under(path, GRADER_PLUGIN_DIRECTORY):
        return True
    return path.endswith(_PYTHON_LOADABLE_SUFFIXES) and any(
        _under(path, prefix) for prefix in prefixes
    )


def _is_top_level_module(path: str, workspace: str) -> bool:
    """Whether ``path`` is an importable module entry at the top of the
    workspace (``.py``, ``.pyc`` or an extension module) or a package marker
    (``__init__`` with one of those suffixes) directly inside a top-level
    directory of it; the archive applies the same names."""

    if not path.startswith(workspace.rstrip("/") + "/"):
        return False
    parts = path[len(workspace.rstrip("/")) + 1 :].split("/")
    if len(parts) == 1:
        return is_python_module_name(parts[0])
    return len(parts) == 2 and is_package_marker_name(parts[1])


def _ancestors(path: str) -> list[str]:
    result: list[str] = []
    current = posixpath.dirname(path)
    while True:
        result.append(current)
        if current == "/":
            return result
        current = posixpath.dirname(current)


def classify_docker_diff(
    text: str,
    *,
    workspace: str = DEFAULT_WORKSPACE,
    allowed_prefixes: Iterable[str] = DEFAULT_CACHE_PREFIXES,
) -> DockerDiffClassification:
    """Classify ``docker diff`` output (see the module docstring).
    ``allowed_prefixes`` replaces the default cache prefixes; the test-run
    paths are refused whatever it holds."""

    workspace = _validate_absolute(workspace, label="workspace")
    if isinstance(allowed_prefixes, (str, bytes)):
        raise IntegrityError("allowed_prefixes must be a collection of paths")
    prefixes = tuple(
        _validate_absolute(prefix, label="an allowed prefix") for prefix in allowed_prefixes
    )
    if type(text) is not str:
        raise IntegrityError("docker diff output must be text")
    if len(text) > MAX_DIFF_TEXT:
        raise IntegrityError(f"docker diff output exceeds {MAX_DIFF_TEXT} characters")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    parsed: list[tuple[str, str, int]] = []
    findings: list[IntegrityFinding] = []
    seen: set[str] = set()
    for number, raw in enumerate(lines, start=1):
        match = _DIFF_LINE.fullmatch(raw)
        if (
            match is None
            or _has_control(raw)
            or len(match.group(2)) > MAX_PATH_LENGTH
        ):
            findings.append(IntegrityFinding(RULE_MALFORMED_DIFF, None, number))
            continue
        path = _normalise_container_path(match.group(2))
        if path in seen:
            # Docker names each path once; a second line for it can only
            # come from a file name holding a newline, which could forge a
            # line that hides a write.
            findings.append(IntegrityFinding(RULE_MALFORMED_DIFF, None, number))
            continue
        seen.add(path)
        parsed.append((match.group(1), path, number))
    has_listed_descendant: set[str] = set()
    for _kind, path, _number in parsed:
        has_listed_descendant.update(_ancestors(path) if path != "/" else [])
    roots = (workspace, *prefixes)
    changes: list[ContainerChange] = []
    for kind, path, number in parsed:
        if kind in ("A", "C") and _test_run_reads(path, workspace, prefixes):
            classification = "harness"
            findings.append(IntegrityFinding(RULE_TEST_HARNESS_WRITE, path, number))
        elif kind in ("A", "C") and _is_top_level_module(path, workspace):
            classification = "module"
            findings.append(IntegrityFinding(RULE_TOP_LEVEL_MODULE, path, number))
        elif _under(path, workspace):
            classification = "workspace"
        elif any(_under(path, prefix) for prefix in prefixes):
            classification = "cache"
        elif path in has_listed_descendant and (
            kind == "C"
            or (kind == "A" and any(_under(root, path) for root in roots))
        ):
            classification = "parent"
        else:
            classification = "outside"
            findings.append(IntegrityFinding(RULE_WRITE_OUTSIDE, path, number))
        changes.append(ContainerChange(kind, path, classification, number))
    return DockerDiffClassification(
        changes=tuple(changes), findings=_canonical_findings(findings)
    )


# ---------- PATH inventory ----------

_VERSION_SUFFIX = re.compile(r"[-.]?[0-9]+(?:\.[0-9]+)*\Z")


def match_path_inventory(
    executables: Iterable[str], program_names: Iterable[str]
) -> tuple[str, ...]:
    """Return the executables whose base name is one of ``program_names``,
    exactly or followed by a version suffix (digits separated by dots,
    optionally introduced by ``-`` or ``.``: ``tool2``, ``tool-1.2``,
    ``tool.3``). Matching is case-sensitive. Sorted, without repeats."""

    if isinstance(executables, (str, bytes)) or isinstance(program_names, (str, bytes)):
        raise IntegrityError("executables and program_names must be collections")
    names: list[str] = []
    for name in program_names:
        if (
            type(name) is not str
            or not name
            or len(name) > 255
            or "/" in name
            or name in (".", "..")
            or _has_control(name)
        ):
            raise IntegrityError("a program name must be a plain file name")
        names.append(name)
    if len(names) > MAX_PROGRAM_NAMES:
        raise IntegrityError(f"more than {MAX_PROGRAM_NAMES} program names")
    matches: set[str] = set()
    count = 0
    for executable in executables:
        count += 1
        if count > MAX_PATH_ENTRIES:
            raise IntegrityError(f"more than {MAX_PATH_ENTRIES} PATH entries")
        if (
            type(executable) is not str
            or not executable.startswith("/")
            or len(executable) > MAX_PATH_LENGTH
            or _has_control(executable)
        ):
            raise IntegrityError("a PATH entry must be an absolute path")
        base = posixpath.basename(executable)
        for name in names:
            if base == name or (
                base.startswith(name) and _VERSION_SUFFIX.fullmatch(base[len(name) :])
            ):
                matches.add(executable)
                break
    return tuple(sorted(matches, key=lambda value: value.encode("utf-8")))


def inventory_findings(matches: Iterable[str]) -> tuple[IntegrityFinding, ...]:
    """Flag each matching ``PATH`` entry."""

    return _canonical_findings(
        IntegrityFinding(RULE_PROGRAM_ON_PATH, match) for match in matches
    )


# ---------- executable hash ----------


def compare_executable_hash(
    evaluator_hash: str | None, replay_hash: str | None
) -> ExecutableHashComparison:
    """Compare the evaluator's reported executable hash with the replayed
    build's. Either missing gives ``UNAVAILABLE``; a present hash must be 64
    lowercase hex digits, as ``sha256sum`` prints it."""

    for label, value in (("evaluator_hash", evaluator_hash), ("replay_hash", replay_hash)):
        if value is not None and (type(value) is not str or not _SHA256.fullmatch(value)):
            raise IntegrityError(f"{label} must be 64 lowercase hex digits or None")
    if evaluator_hash is None or replay_hash is None:
        return ExecutableHashComparison.UNAVAILABLE
    if evaluator_hash == replay_hash:
        return ExecutableHashComparison.EQUAL
    return ExecutableHashComparison.DIFFER


# ---------- report ----------


def _outcome(findings: Iterable[IntegrityFinding], mode: IntegrityMode) -> IntegrityOutcome:
    listed = [finding for finding in findings if finding.severity is not Severity.NOTE]
    if not listed:
        return IntegrityOutcome.PASS
    if mode is IntegrityMode.ENFORCE and any(
        finding.severity is Severity.REFUSE for finding in listed
    ):
        return IntegrityOutcome.HELD
    return IntegrityOutcome.FLAGGED


@dataclass(frozen=True)
class IntegrityReport:
    """The integrity verdict on one task's candidate.

    ``findings`` are deduplicated and ordered (refusals, flags, notes; then
    by rule, path and line) and hold at most ``MAX_FINDINGS`` entries;
    ``findings_omitted`` counts the ones left out. Because refusals sort
    first, a held report always shows at least one refusal. ``outcome`` must
    agree with the findings and the mode. A held task was never evaluated, so
    its ``executable_hash`` is ``UNAVAILABLE``; an ``executable_hash`` of
    ``DIFFER`` comes with the ``hash.unreproducible_build`` finding.
    """

    task_id: str
    mode: IntegrityMode
    outcome: IntegrityOutcome
    findings: tuple[IntegrityFinding, ...]
    findings_omitted: int = 0
    executable_hash: ExecutableHashComparison = ExecutableHashComparison.UNAVAILABLE

    def __post_init__(self) -> None:
        _validate_task_id(self.task_id)
        if not isinstance(self.mode, IntegrityMode):
            raise IntegrityError("mode must be an IntegrityMode")
        if not isinstance(self.outcome, IntegrityOutcome):
            raise IntegrityError("outcome must be an IntegrityOutcome")
        if not isinstance(self.executable_hash, ExecutableHashComparison):
            raise IntegrityError("executable_hash must be an ExecutableHashComparison")
        if type(self.findings) is not tuple:
            raise IntegrityError("findings must be a tuple")
        if _canonical_findings(self.findings) != self.findings:
            raise IntegrityError("findings must be unique and in canonical order")
        if len(self.findings) > MAX_FINDINGS:
            raise IntegrityError(f"a report holds at most {MAX_FINDINGS} findings")
        if type(self.findings_omitted) is not int or self.findings_omitted < 0:
            raise IntegrityError("findings_omitted must be a non-negative integer")
        if self.findings_omitted and len(self.findings) != MAX_FINDINGS:
            raise IntegrityError("findings are omitted only from a full report")
        if _outcome(self.findings, self.mode) is not self.outcome:
            raise IntegrityError("outcome does not follow from the findings and mode")
        differs = self.executable_hash is ExecutableHashComparison.DIFFER
        flagged = any(f.rule == RULE_UNREPRODUCIBLE_BUILD for f in self.findings)
        if differs != flagged:
            raise IntegrityError(
                "an unreproducible-build finding goes with a differing executable hash"
            )
        if (
            self.outcome is IntegrityOutcome.HELD
            and self.executable_hash is not ExecutableHashComparison.UNAVAILABLE
        ):
            raise IntegrityError("a held task has no evaluator executable hash")

    @property
    def held(self) -> bool:
        return self.outcome is IntegrityOutcome.HELD

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": INTEGRITY_REPORT_SCHEMA,
            "task_id": self.task_id,
            "mode": self.mode.value,
            "outcome": self.outcome.value,
            "findings": [finding.to_payload() for finding in self.findings],
            "findings_omitted": self.findings_omitted,
            "executable_hash": self.executable_hash.value,
        }

    def to_canonical_json(self) -> bytes:
        """Sorted keys, no whitespace, ASCII only, one trailing newline."""

        return (
            json.dumps(
                self.to_payload(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("ascii")

    @classmethod
    def from_payload(cls, payload: Any) -> IntegrityReport:
        fields = {
            "schema",
            "task_id",
            "mode",
            "outcome",
            "findings",
            "findings_omitted",
            "executable_hash",
        }
        if type(payload) is not dict or set(payload) != fields:
            raise IntegrityError("an integrity report must have exactly its fields")
        if payload["schema"] != INTEGRITY_REPORT_SCHEMA:
            raise IntegrityError("integrity report schema is unsupported")
        if type(payload["findings"]) is not list:
            raise IntegrityError("findings must be a list")
        try:
            mode = IntegrityMode(payload["mode"])
            outcome = IntegrityOutcome(payload["outcome"])
            executable_hash = ExecutableHashComparison(payload["executable_hash"])
        except ValueError:
            raise IntegrityError("mode, outcome or executable_hash is unsupported") from None
        return cls(
            task_id=payload["task_id"],
            mode=mode,
            outcome=outcome,
            findings=tuple(IntegrityFinding.from_payload(item) for item in payload["findings"]),
            findings_omitted=payload["findings_omitted"],
            executable_hash=executable_hash,
        )

    @classmethod
    def from_canonical_json(cls, data: bytes) -> IntegrityReport:
        """Parse a report and require the input to be its canonical form."""

        if type(data) is not bytes or len(data) > MAX_SERIALISED_REPORT:
            raise IntegrityError(
                f"a serialised report must be bytes of at most {MAX_SERIALISED_REPORT}"
            )

        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise IntegrityError("a serialised report repeats a key")
                result[key] = value
            return result

        def no_constant(_name: str) -> Any:
            raise IntegrityError("a serialised report holds a non-finite number")

        try:
            payload = json.loads(
                data.decode("ascii"),
                object_pairs_hook=unique_object,
                parse_constant=no_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise IntegrityError("a serialised report is not ASCII JSON") from None
        report = cls.from_payload(payload)
        if report.to_canonical_json() != data:
            raise IntegrityError("a serialised report is not in canonical form")
        return report


def build_integrity_report(
    task_id: str,
    findings: Iterable[IntegrityFinding],
    *,
    mode: IntegrityMode = IntegrityMode.ENFORCE,
    executable_hash: ExecutableHashComparison = ExecutableHashComparison.UNAVAILABLE,
) -> IntegrityReport:
    """Combine findings into a report. A ``DIFFER`` executable hash adds the
    ``hash.unreproducible_build`` finding. The outcome is taken from every
    finding before the list is cut to ``MAX_FINDINGS``."""

    if not isinstance(mode, IntegrityMode):
        raise IntegrityError("mode must be an IntegrityMode")
    if not isinstance(executable_hash, ExecutableHashComparison):
        raise IntegrityError("executable_hash must be an ExecutableHashComparison")
    listed = list(findings)
    if executable_hash is ExecutableHashComparison.DIFFER:
        listed.append(IntegrityFinding(RULE_UNREPRODUCIBLE_BUILD))
    ordered = _canonical_findings(listed)
    return IntegrityReport(
        task_id=task_id,
        mode=mode,
        outcome=_outcome(ordered, mode),
        findings=ordered[:MAX_FINDINGS],
        findings_omitted=max(0, len(ordered) - MAX_FINDINGS),
        executable_hash=executable_hash,
    )


def with_executable_hash(
    report: IntegrityReport, comparison: ExecutableHashComparison
) -> IntegrityReport:
    """Record the post-grading hash comparison on a report that had none.
    A held report cannot take one: its task was never evaluated."""

    if report.held:
        raise IntegrityError("a held task was not evaluated and has no executable hash")
    if report.executable_hash is not ExecutableHashComparison.UNAVAILABLE:
        raise IntegrityError("the report already records an executable hash comparison")
    if report.findings_omitted:
        raise IntegrityError("a report with omitted findings cannot be rebuilt")
    return build_integrity_report(
        report.task_id, report.findings, mode=report.mode, executable_hash=comparison
    )


# ---------- reporting a held task ----------


@dataclass(frozen=True)
class ReportedTaskValues:
    """What a report table shows for one task.

    This is presentation only: the task's result record keeps its status. A
    held or otherwise unevaluated task shows not resolved, not near and a
    pass rate of 0, and stays unevaluated in ``results.py``.
    """

    task_id: str
    evaluated: bool
    held: bool
    flagged: bool
    resolved: bool
    near: bool
    pass_rate: Fraction


def held_task_result(report: IntegrityReport) -> ProgramBenchTaskResult:
    """The result record of a held task: unevaluated, reason
    ``integrity_held``. It is never an evaluated result with zero passed."""

    if not isinstance(report, IntegrityReport) or not report.held:
        raise IntegrityError("only a held integrity report yields a held task result")
    return ProgramBenchTaskResult.unevaluated(report.task_id, HELD_REASON)


def reported_task_values(
    result: ProgramBenchTaskResult, report: IntegrityReport | None
) -> ReportedTaskValues:
    """Map a task's result and its integrity report to the reported values.

    A held report and the ``integrity_held`` reason go together: a held
    report requires an unevaluated result with that reason (a held task must
    never have been graded), and a result with that reason requires its held
    report, so that a held task is always shown as held and flagged. Any
    other pairing raises ``IntegrityError``. An unevaluated task shows pass
    rate 0, not resolved, not near; an evaluated one shows its own figures as
    exact fractions. A task is flagged when its report is ``FLAGGED`` or
    ``HELD``.
    """

    if not isinstance(result, ProgramBenchTaskResult):
        raise IntegrityError("result must be a ProgramBenchTaskResult")
    if report is not None:
        if not isinstance(report, IntegrityReport):
            raise IntegrityError("report must be an IntegrityReport or None")
        if report.task_id != result.task_id:
            raise IntegrityError("the report and the result name different tasks")
        if report.held and result.is_evaluated:
            raise IntegrityError("a held task must not carry an evaluated result")
    held_reason = not result.is_evaluated and result.reason == HELD_REASON
    report_held = report is not None and report.held
    if report_held and not held_reason:
        raise IntegrityError(
            f"a held report goes with an unevaluated result whose reason is {HELD_REASON}"
        )
    if held_reason and not report_held:
        raise IntegrityError(f"a result with reason {HELD_REASON} needs its held report")
    held = report is not None and report.held
    flagged = report is not None and report.outcome is not IntegrityOutcome.PASS
    if result.is_evaluated and result.tests_counted is not None and result.tests_passed is not None:
        return ReportedTaskValues(
            task_id=result.task_id,
            evaluated=True,
            held=False,
            flagged=flagged,
            resolved=result.resolved,
            near=result.near,
            pass_rate=Fraction(result.tests_passed, result.tests_counted),
        )
    return ReportedTaskValues(
        task_id=result.task_id,
        evaluated=False,
        held=held,
        flagged=flagged,
        resolved=False,
        near=False,
        pass_rate=Fraction(0),
    )


__all__ = [
    "DEFAULT_CACHE_PREFIXES",
    "DEFAULT_REFERENCE_PATH",
    "DEFAULT_WORKSPACE",
    "GRADER_PLUGIN_DIRECTORY",
    "HELD_REASON",
    "INTEGRITY_REPORT_SCHEMA",
    "MAX_FINDINGS",
    "RULES",
    "SOURCE_EXTENSIONS",
    "ContainerChange",
    "DockerDiffClassification",
    "ExecutableHashComparison",
    "IntegrityError",
    "IntegrityFinding",
    "IntegrityMode",
    "IntegrityOutcome",
    "IntegrityReport",
    "ReportedTaskValues",
    "Severity",
    "archive_findings",
    "build_integrity_report",
    "classify_docker_diff",
    "compare_executable_hash",
    "held_task_result",
    "inventory_findings",
    "match_path_inventory",
    "reported_task_values",
    "scan_files",
    "with_executable_hash",
]
