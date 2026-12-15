# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Typed observation records for probe runs, and their files for model readers.

The probe driver (``probe_driver.py``) runs a batch of probe specs against one
target and writes one result document. This module turns that document,
together with the specs it was run from, into frozen records:

- ``ObservationBatch``: one round of observations, in batch order, with the
  driver file's sha256, the run options and the side it describes
  (``"reference"``: the task's reference program; ``"candidate"``: the
  solver's build replaying the same specs).
- ``Observation``: one spec (keyed by its ``spec_hash``) with its runs, the
  nondeterminism flag and the first differing offsets between two runs.
- ``RunObservation``, ``StreamObservation``, ``CaptureObservation``: one run,
  one output stream, one captured file.

Parsing is strict. The driver document must be exactly the driver's own
serialisation (ASCII, sorted keys, compact), every object has a closed key
set, every number is an integer within its range (a bool is never an
integer), and the records must agree with each other:

- the results name the given specs, in order, by their recomputed hash;
- each spec has exactly ``repeats`` runs; a reference batch must have been
  run twice, so nondeterminism can be seen;
- a run that did not start (``setup_conflict``, ``exec_failed``) has no exit
  status, no streams and no captures; a run that started has exactly one of
  exit code and signal, both streams, and one capture record per declared
  capture path, in order;
- a stream's inline head is the first 4 KiB of its retained detail prefix,
  the detail prefix holds exactly ``min(length, detail_bytes)`` bytes, and a
  prefix that holds the whole stream has the stream's sha256;
- the nondeterminism flag and the differing offsets equal what the two runs
  imply, computed again here with the driver's own rule.

``detail_bytes`` is accepted from 4 KiB to 64 KiB (the driver's default),
which bounds a stored batch; a driver run with a larger ``--detail-bytes`` is
refused here. A result document is refused above ``MAX_DOCUMENT_BYTES``
before it is parsed.

Canonical form: the batch serialises to ASCII JSON with sorted keys and no
insignificant whitespace; each observation carries its spec's canonical
payload, so a stored batch is self-contained. ``ObservationBatch.identity``
is the sha256 of those bytes, and ``batch_from_bytes`` accepts only bytes
that serialise back identically.

Files for model readers
-----------------------

Models cannot run programs; they read observation rounds as files the runner
owns. ``render_observation_files`` turns the reference rounds, in order, into
this layout below ``<workspace>/.pb/obs/``::

    index.md                          one line per round
    round-0001/summary.md             at most 15,000 characters
    round-0001/detail/03-<hash12>.stdout.txt
    round-0001/detail/03-<hash12>.stderr.txt
    round-0001/detail/03-<hash12>.capture-1.txt

``03`` is the spec's 1-based position in its round and ``<hash12>`` the
first 12 hex digits of its spec hash. A detail file holds the escaped first
run's retained output prefix (stdout and stderr) or a captured file's 4 KiB
head, cut to at most 32 KiB of escaped text. The detail files of one round
total at most 256 KiB. Files are chosen in a fixed priority order: every
spec's stdout in round order, then every stderr, then every capture head;
each file that still fits the remaining budget is written and every other is
dropped. The summary states, per stream, which bytes its file covers or that
it was dropped, and in its header how many files and bytes were dropped.

The summary lists every spec with its arguments, stdin, setup file names,
environment, timeout, run status, exit status, flags, stream lengths and
shortened hashes, and escaped heads of stdout and stderr. When that does not
fit in 15,000 characters, the same layout is rendered again with smaller
bounds, then as one line per spec; only if even that does not fit are the
last specs left out, and the header says how many.

Untrusted text
--------------

Everything that came from the program or from a spec (arguments, stdin,
paths, environment values, output) is untrusted. It is never written as
markup. It appears only

- inside double quotes on a line that starts with a fixed label, with ``"``
  escaped, or
- after a fixed line prefix (``    out| ``, ``    err| `` and the like).

In both places every character that could end the line or change how it
reads is escaped: ``\\\\`` backslash, ``\\"`` quote (in quotes), ``\\n``,
``\\t``, ``\\r``, ``\\xNN`` for other control characters and for bytes that
are not valid UTF-8, and ``\\u{XXXX}`` for Unicode format, separator,
private-use, surrogate and unassigned code points (line and paragraph
separators, bidirectional overrides, zero-width characters). ``\\>`` marks
the point where a line was cut. Since untrusted text can never contain a line
break, no heading, table row or statement line can be forged: every line
either is fixed text written here or starts with a fixed prefix. Detail files
hold only escaped text, broken into physical lines of at most 1,000
characters; a physical line break carries no meaning, ``\\n`` marks the
program's own newline, so the bytes can be recovered exactly.

The escaping of non-ASCII characters follows the running Python's Unicode
tables, so the rendered files are deterministic for one Python version.

Keeping the files honest
------------------------

``materialise`` writes the files and returns their manifest (path, sha256 and
size of every file). ``restore_observations`` is called before every role
call. It derives the expected files from the records again, compares every
file below ``.pb/obs`` with them, rewrites a file that was edited, forged or
removed, removes every file or directory that does not belong there, and
replaces a symlink found anywhere below ``.pb/obs`` (``.pb/obs`` itself
included) without following it. It returns what it repaired. Files are
written to a new temporary name and renamed into place, so an existing entry,
whether a symlink or a hard link, is replaced and never written through.

It reads and writes only below ``<workspace>/.pb/obs``. The exceptions are
creating ``<workspace>/.pb`` when it does not exist, and giving ``.pb`` back
its owner's read, write and search permission when they were removed; when
``.pb`` exists but is a symlink or not a directory the call is refused,
because replacing it would touch the solver's own files beside ``obs``. Code
that runs as the same user can remove a directory's permissions; every
directory below ``.pb`` that the restore opens gets owner read, write and
search back first (reported as rewritten). Removal of unexpected content is
bounded (``MAX_REMOVED_ENTRIES`` entries, depth ``MAX_REMOVED_DEPTH``);
beyond that the call is refused, and any other operating-system failure is
raised as ``ObservationError``. The filesystem part needs POSIX
descriptor-relative calls and ``O_NOFOLLOW``.
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import json
import os
import re
import stat
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from crucible.products.programbench import probe_driver as _driver
from crucible.products.programbench.probe_spec import (
    MAX_BATCH_SPECS,
    MAX_CAPTURES,
    ProbeSpec,
    ProbeSpecError,
    check_relative_path,
    spec_from_payload,
)

BATCH_FORMAT = "crucible.programbench.observation_batch.v1"
RESULT_FORMAT = _driver.RESULT_FORMAT
SIDES = ("reference", "candidate")
RUN_STATUSES = frozenset({"ran", "setup_conflict", "exec_failed"})
CAPTURE_KINDS = frozenset({"absent", "symlink", "not_regular", "too_large", "file"})
STREAM_NAMES = ("stdout", "stderr")

INLINE_HEAD_BYTES = _driver.INLINE_HEAD_BYTES
MIN_DETAIL_BYTES = _driver.MIN_DETAIL_BYTES
MAX_DETAIL_BYTES = _driver.DEFAULT_DETAIL_BYTES
STREAM_CAP_BYTES = _driver.STREAM_CAP_BYTES
MAX_CAPTURE_BYTES = _driver.MAX_CAPTURE_BYTES
MAX_DOCUMENT_BYTES = 48 * 1024 * 1024
MAX_EXIT_CODE = 255
MAX_SIGNAL = 127
MAX_REPORTED_LENGTH = 2**63 - 1

OBS_DIRECTORY = ".pb/obs"
SUMMARY_MAX_CHARS = 15_000
DETAIL_BUDGET_BYTES = 256 * 1024
DETAIL_FILE_MAX_BYTES = 32 * 1024
DETAIL_LINE_CHARS = 1_000
MAX_ROUNDS = 9_999
SHORT_HASH = 12
MAX_REMOVED_ENTRIES = 100_000
MAX_REMOVED_DEPTH = 64

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_EXEC_ERROR = re.compile(r"(?:[A-Z][A-Z0-9]{0,31}|unknown)\Z")
_UNSAFE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_CUT = "\\>"


class ObservationError(ValueError):
    """Raised when an observation record, document or file tree is refused."""


# ---------- field rules ----------


def _require_int(value: Any, low: int, high: int, label: str) -> int:
    if type(value) is not int:
        raise ObservationError(f"{label} must be an integer")
    if not low <= value <= high:
        raise ObservationError(f"{label} must be from {low} to {high}")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ObservationError(f"{label} must be a boolean")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or not _SHA256.match(value):
        raise ObservationError(f"{label} must be a lowercase sha256 hex digest")
    return value


def _require_bytes(value: Any, limit: int, label: str) -> bytes:
    if type(value) is not bytes:
        raise ObservationError(f"{label} must be bytes")
    if len(value) > limit:
        raise ObservationError(f"{label} exceeds {limit} bytes")
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------- records ----------


@dataclass(frozen=True)
class StreamObservation:
    """One output stream of one run.

    ``length`` and ``sha256`` are exact over the bytes the driver took;
    ``truncated`` says the driver cut the stream at its ceiling. ``detail``
    is the retained prefix and ``head`` its first 4 KiB."""

    length: int
    sha256: str
    truncated: bool
    head: bytes
    detail: bytes

    def __post_init__(self) -> None:
        _require_int(self.length, 0, STREAM_CAP_BYTES, "length")
        _require_sha256(self.sha256, "sha256")
        _require_bool(self.truncated, "truncated")
        _require_bytes(self.detail, MAX_DETAIL_BYTES, "detail")
        _require_bytes(self.head, INLINE_HEAD_BYTES, "head")
        if len(self.detail) > self.length:
            raise ObservationError("detail is longer than the stream")
        if len(self.head) != min(self.length, INLINE_HEAD_BYTES):
            raise ObservationError("head length is not min(length, 4096)")
        if self.detail[: len(self.head)] != self.head:
            raise ObservationError("head is not a prefix of detail")
        if self.complete and _sha256(self.detail) != self.sha256:
            raise ObservationError("detail holds the whole stream but its sha256 differs")
        if self.truncated and self.length == 0:
            raise ObservationError("an empty stream cannot be truncated")

    @property
    def complete(self) -> bool:
        """True when ``detail`` holds every byte of the stream."""

        return len(self.detail) == self.length

    def facts(self) -> tuple[int, str, bool]:
        """What the driver's nondeterminism rule compares."""

        return (self.length, self.sha256, self.truncated)

    def to_payload(self) -> dict[str, Any]:
        return {
            "detail": base64.b64encode(self.detail).decode("ascii"),
            "head": base64.b64encode(self.head).decode("ascii"),
            "length": self.length,
            "sha256": self.sha256,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class CaptureObservation:
    """One declared capture path after a run.

    ``kind`` is one of ``CAPTURE_KINDS``. ``file`` carries ``length``,
    ``sha256`` and a 4 KiB ``head``; ``too_large`` carries the ``length``
    seen; the other kinds carry nothing more."""

    path: str
    kind: str
    length: int | None = None
    sha256: str | None = None
    head: bytes | None = None

    def __post_init__(self) -> None:
        try:
            check_relative_path(self.path, label="path")
        except ProbeSpecError as exc:
            raise ObservationError(str(exc)) from None
        if type(self.kind) is not str or self.kind not in CAPTURE_KINDS:
            raise ObservationError(f"kind is outside {sorted(CAPTURE_KINDS)!r}")
        if self.kind == "file":
            length = _require_int(self.length, 0, MAX_CAPTURE_BYTES, "length")
            _require_sha256(self.sha256, "sha256")
            head = _require_bytes(self.head, INLINE_HEAD_BYTES, "head")
            if len(head) != min(length, INLINE_HEAD_BYTES):
                raise ObservationError("head length is not min(length, 4096)")
            if len(head) == length and _sha256(head) != self.sha256:
                raise ObservationError("head holds the whole file but its sha256 differs")
        elif self.kind == "too_large":
            _require_int(self.length, MAX_CAPTURE_BYTES + 1, MAX_REPORTED_LENGTH, "length")
            if self.sha256 is not None or self.head is not None:
                raise ObservationError("a too_large capture carries only its length")
        elif self.length is not None or self.sha256 is not None or self.head is not None:
            raise ObservationError(f"a capture of kind {self.kind!r} carries no content facts")

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "path": self.path}
        if self.length is not None:
            out["length"] = self.length
        if self.sha256 is not None:
            out["sha256"] = self.sha256
        if self.head is not None:
            out["head"] = base64.b64encode(self.head).decode("ascii")
        return out


@dataclass(frozen=True)
class RunObservation:
    """One run of one spec (see the module docstring for the rules)."""

    status: str
    exec_error: str | None
    exit_code: int | None
    signal: int | None
    timed_out: bool
    streams_open_after_exit: bool
    stdout: StreamObservation | None
    stderr: StreamObservation | None
    captures: tuple[CaptureObservation, ...] = ()

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in RUN_STATUSES:
            raise ObservationError(f"status is outside {sorted(RUN_STATUSES)!r}")
        _require_bool(self.timed_out, "timed_out")
        _require_bool(self.streams_open_after_exit, "streams_open_after_exit")
        if type(self.captures) is not tuple:
            raise ObservationError("captures must be a tuple")
        for index, item in enumerate(self.captures):
            if type(item) is not CaptureObservation:
                raise ObservationError(f"captures[{index}] must be a CaptureObservation")
        if self.status == "exec_failed":
            if type(self.exec_error) is not str or not _EXEC_ERROR.match(self.exec_error):
                raise ObservationError("exec_error must be an errno name or 'unknown'")
        elif self.exec_error is not None:
            raise ObservationError("exec_error is set on a run that was not exec_failed")
        if self.status != "ran":
            if (
                self.exit_code is not None
                or self.signal is not None
                or self.stdout is not None
                or self.stderr is not None
                or self.captures
                or self.timed_out
                or self.streams_open_after_exit
            ):
                raise ObservationError(f"a run with status {self.status!r} carries run facts")
            return
        if (self.exit_code is None) == (self.signal is None):
            raise ObservationError("a run that started has exactly one of exit_code and signal")
        if self.exit_code is not None:
            _require_int(self.exit_code, 0, MAX_EXIT_CODE, "exit_code")
        if self.signal is not None:
            _require_int(self.signal, 1, MAX_SIGNAL, "signal")
        for name in STREAM_NAMES:
            if type(getattr(self, name)) is not StreamObservation:
                raise ObservationError(f"{name} must be a StreamObservation")

    def stream(self, name: str) -> StreamObservation | None:
        """``stdout`` or ``stderr``."""

        if name not in STREAM_NAMES:
            raise ObservationError(f"stream name must be one of {list(STREAM_NAMES)!r}")
        value: StreamObservation | None = getattr(self, name)
        return value

    def comparable(self) -> tuple[Any, ...]:
        """What the driver's nondeterminism rule compares between two runs."""

        return (
            self.status,
            self.exec_error,
            self.exit_code,
            self.signal,
            self.timed_out,
            None if self.stdout is None else self.stdout.facts(),
            None if self.stderr is None else self.stderr.facts(),
            self.captures,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "captures": [item.to_payload() for item in self.captures],
            "exec_error": self.exec_error,
            "exit_code": self.exit_code,
            "signal": self.signal,
            "status": self.status,
            "stderr": None if self.stderr is None else self.stderr.to_payload(),
            "stdout": None if self.stdout is None else self.stdout.to_payload(),
            "streams_open_after_exit": self.streams_open_after_exit,
            "timed_out": self.timed_out,
        }


def _differences(runs: tuple[RunObservation, ...]) -> tuple[bool, tuple[tuple[str, int | None], ...]]:
    """The driver's nondeterminism rule over typed runs."""

    if len(runs) < 2:
        return False, ()
    first, second = runs[0], runs[1]
    differing: list[tuple[str, int | None]] = []
    for name in sorted(STREAM_NAMES):
        left, right = first.stream(name), second.stream(name)
        if left is None or right is None:
            if left is not right:
                differing.append((name, None))
            continue
        if left.sha256 != right.sha256 or left.length != right.length:
            differing.append((name, _driver.first_difference(left.detail, right.detail)))
    return first.comparable() != second.comparable(), tuple(differing)


@dataclass(frozen=True)
class Observation:
    """One spec's observation: its runs, in order, and whether they differ.

    ``differing_streams`` lists, sorted by stream name, each stream whose
    length or hash differs between the two runs, with the first differing
    offset within the retained prefixes (``None`` when those are equal)."""

    spec: ProbeSpec
    runs: tuple[RunObservation, ...]
    nondeterministic: bool = False
    differing_streams: tuple[tuple[str, int | None], ...] = ()

    def __post_init__(self) -> None:
        if type(self.spec) is not ProbeSpec:
            raise ObservationError("spec must be a ProbeSpec")
        if type(self.runs) is not tuple or not 1 <= len(self.runs) <= 2:
            raise ObservationError("runs must be a tuple of 1 or 2 runs")
        for index, run in enumerate(self.runs):
            if type(run) is not RunObservation:
                raise ObservationError(f"runs[{index}] must be a RunObservation")
            if run.status == "ran":
                paths = tuple(item.path for item in run.captures)
                if paths != self.spec.capture:
                    raise ObservationError(
                        f"runs[{index}] captures do not follow the spec's capture paths"
                    )
        _require_bool(self.nondeterministic, "nondeterministic")
        if type(self.differing_streams) is not tuple:
            raise ObservationError("differing_streams must be a tuple")
        for index, pair in enumerate(self.differing_streams):
            if type(pair) is not tuple or len(pair) != 2 or pair[0] not in STREAM_NAMES:
                raise ObservationError(f"differing_streams[{index}] must be (stream, offset)")
            if pair[1] is not None:
                _require_int(pair[1], 0, MAX_DETAIL_BYTES, f"differing_streams[{index}] offset")
        expected = _differences(self.runs)
        if (self.nondeterministic, self.differing_streams) != expected:
            raise ObservationError(
                "nondeterministic and differing_streams disagree with the runs"
            )

    @property
    def spec_hash(self) -> str:
        return self.spec.spec_hash

    @property
    def first_run(self) -> RunObservation:
        return self.runs[0]

    def to_payload(self) -> dict[str, Any]:
        return {
            "differing_streams": dict(self.differing_streams),
            "nondeterministic": self.nondeterministic,
            "runs": [run.to_payload() for run in self.runs],
            "spec": self.spec.to_payload(),
            "spec_hash": self.spec_hash,
        }


@dataclass(frozen=True)
class ObservationBatch:
    """One round of observations on one side, in batch order."""

    side: str
    driver_sha256: str
    detail_bytes: int
    repeats: int
    link_target: bool
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        if type(self.side) is not str or self.side not in SIDES:
            raise ObservationError(f"side must be one of {list(SIDES)!r}")
        _require_sha256(self.driver_sha256, "driver_sha256")
        _require_int(self.detail_bytes, MIN_DETAIL_BYTES, MAX_DETAIL_BYTES, "detail_bytes")
        _require_int(self.repeats, 1, 2, "repeats")
        if self.side == "reference" and self.repeats != 2:
            raise ObservationError("a reference batch must run every spec twice")
        _require_bool(self.link_target, "link_target")
        if type(self.observations) is not tuple:
            raise ObservationError("observations must be a tuple")
        if not 1 <= len(self.observations) <= MAX_BATCH_SPECS:
            raise ObservationError(f"a batch holds 1 to {MAX_BATCH_SPECS} observations")
        seen: set[str] = set()
        for index, item in enumerate(self.observations):
            where = f"observations[{index}]"
            if type(item) is not Observation:
                raise ObservationError(f"{where} must be an Observation")
            if len(item.runs) != self.repeats:
                raise ObservationError(f"{where} does not have {self.repeats} run(s)")
            if item.spec_hash in seen:
                raise ObservationError(f"{where} repeats an earlier spec")
            seen.add(item.spec_hash)
            for run_index, run in enumerate(item.runs):
                for name in STREAM_NAMES:
                    stream = run.stream(name)
                    if stream is not None and len(stream.detail) != min(
                        stream.length, self.detail_bytes
                    ):
                        raise ObservationError(
                            f"{where}.runs[{run_index}].{name}.detail does not hold "
                            "min(length, detail_bytes) bytes"
                        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "detail_bytes": self.detail_bytes,
            "driver_sha256": self.driver_sha256,
            "format": BATCH_FORMAT,
            "link_target": self.link_target,
            "observations": [item.to_payload() for item in self.observations],
            "repeats": self.repeats,
            "side": self.side,
        }

    def canonical_bytes(self) -> bytes:
        """ASCII JSON, sorted keys, no insignificant whitespace."""

        return _dumps(self.to_payload())

    @property
    def identity(self) -> str:
        """sha256 hex digest of ``canonical_bytes()``."""

        return _sha256(self.canonical_bytes())

    def by_hash(self) -> dict[str, Observation]:
        return {item.spec_hash: item for item in self.observations}


# ---------- parsing ----------


def _dumps(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ObservationError("a JSON object repeats a key")
        out[key] = value
    return out


def _refuse_number(_text: str) -> Any:
    raise ObservationError("a number with a fraction or exponent, NaN or Infinity is not allowed")


def _load(raw: Any, label: str) -> Any:
    if type(raw) is not bytes:
        raise ObservationError(f"{label} must be bytes")
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ObservationError(f"{label} exceeds {MAX_DOCUMENT_BYTES} bytes")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ObservationError(f"{label} is not ASCII") from None
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_float=_refuse_number,
            parse_constant=_refuse_number,
        )
    except ObservationError:
        raise
    except json.JSONDecodeError as exc:
        raise ObservationError(
            f"{label} is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from None
    except (RecursionError, ValueError):
        raise ObservationError(f"{label} is not valid JSON") from None


def _object(value: Any, keys: frozenset[str], label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ObservationError(f"{label} must be an object")
    observed = set(value)
    if observed != keys:
        raise ObservationError(
            f"{label} keys differ: missing={sorted(keys - observed)!r}, "
            f"unknown={len(observed - keys)}"
        )
    return value


def _list(value: Any, limit: int, label: str) -> list[Any]:
    if type(value) is not list:
        raise ObservationError(f"{label} must be a list")
    if len(value) > limit:
        raise ObservationError(f"{label} holds more than {limit} items")
    return value


def _b64(value: Any, limit: int, label: str) -> bytes:
    if type(value) is not str:
        raise ObservationError(f"{label} must be a base64 string")
    if len(value) > (limit // 3 + 1) * 4:
        raise ObservationError(f"{label} exceeds {limit} bytes")
    try:
        decoded = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        raise ObservationError(f"{label} is not valid base64") from None
    if base64.b64encode(decoded).decode("ascii") != value:
        raise ObservationError(f"{label} is not canonical base64")
    return decoded


_STREAM_KEYS = frozenset({"detail", "head", "length", "sha256", "truncated"})
_RUN_KEYS = frozenset(
    {
        "captures",
        "exec_error",
        "exit_code",
        "signal",
        "status",
        "stderr",
        "stdout",
        "streams_open_after_exit",
        "timed_out",
    }
)
_CAPTURE_KEYS = {
    "absent": frozenset({"kind", "path"}),
    "symlink": frozenset({"kind", "path"}),
    "not_regular": frozenset({"kind", "path"}),
    "too_large": frozenset({"kind", "path", "length"}),
    "file": frozenset({"head", "kind", "length", "path", "sha256"}),
}
_RESULT_KEYS = frozenset({"differing_streams", "nondeterministic", "runs", "spec_hash"})
_DOCUMENT_KEYS = frozenset(
    {"detail_bytes", "driver_sha256", "format", "link_target", "repeats", "results"}
)
_STORED_OBSERVATION_KEYS = _RESULT_KEYS | {"spec"}
_STORED_KEYS = frozenset(
    {"detail_bytes", "driver_sha256", "format", "link_target", "observations", "repeats", "side"}
)


def _stream_from(value: Any, label: str) -> StreamObservation | None:
    if value is None:
        return None
    data = _object(value, _STREAM_KEYS, label)
    try:
        return StreamObservation(
            length=data["length"],
            sha256=data["sha256"],
            truncated=data["truncated"],
            head=_b64(data["head"], INLINE_HEAD_BYTES, f"{label}.head"),
            detail=_b64(data["detail"], MAX_DETAIL_BYTES, f"{label}.detail"),
        )
    except ObservationError as exc:
        raise _located(label, exc) from None


def _capture_from(value: Any, label: str) -> CaptureObservation:
    if type(value) is not dict:
        raise ObservationError(f"{label} must be an object")
    kind = value.get("kind")
    if type(kind) is not str or kind not in _CAPTURE_KEYS:
        raise ObservationError(f"{label}.kind is outside {sorted(CAPTURE_KINDS)!r}")
    data = _object(value, _CAPTURE_KEYS[kind], label)
    try:
        return CaptureObservation(
            path=data["path"],
            kind=kind,
            length=data.get("length"),
            sha256=data.get("sha256"),
            head=(
                _b64(data["head"], INLINE_HEAD_BYTES, f"{label}.head")
                if "head" in data
                else None
            ),
        )
    except ObservationError as exc:
        raise _located(label, exc) from None


def _run_from(value: Any, label: str) -> RunObservation:
    data = _object(value, _RUN_KEYS, label)
    captures = _list(data["captures"], MAX_CAPTURES, f"{label}.captures")
    try:
        return RunObservation(
            status=data["status"],
            exec_error=data["exec_error"],
            exit_code=data["exit_code"],
            signal=data["signal"],
            timed_out=data["timed_out"],
            streams_open_after_exit=data["streams_open_after_exit"],
            stdout=_stream_from(data["stdout"], f"{label}.stdout"),
            stderr=_stream_from(data["stderr"], f"{label}.stderr"),
            captures=tuple(
                _capture_from(item, f"{label}.captures[{index}]")
                for index, item in enumerate(captures)
            ),
        )
    except ObservationError as exc:
        raise _located(label, exc) from None


def _located(label: str, exc: ObservationError) -> ObservationError:
    message = str(exc)
    if message.startswith(label):
        return exc
    return ObservationError(f"{label}: {message}")


def _observation_from(value: dict[str, Any], spec: ProbeSpec, label: str) -> Observation:
    if value["spec_hash"] != spec.spec_hash:
        raise ObservationError(f"{label}.spec_hash does not match its spec")
    runs = _list(value["runs"], 2, f"{label}.runs")
    differing = value["differing_streams"]
    if type(differing) is not dict:
        raise ObservationError(f"{label}.differing_streams must be an object")
    for name, offset in differing.items():
        if name not in STREAM_NAMES:
            raise ObservationError(f"{label}.differing_streams names an unknown stream")
        if offset is not None:
            _require_int(offset, 0, MAX_DETAIL_BYTES, f"{label}.differing_streams offset")
    try:
        return Observation(
            spec=spec,
            runs=tuple(_run_from(item, f"{label}.runs[{index}]") for index, item in enumerate(runs)),
            nondeterministic=value["nondeterministic"],
            differing_streams=tuple(sorted(differing.items())),
        )
    except ObservationError as exc:
        raise _located(label, exc) from None


def _batch(
    payload: dict[str, Any],
    observations: tuple[Observation, ...],
    side: Any,
) -> ObservationBatch:
    try:
        return ObservationBatch(
            side=side,
            driver_sha256=payload["driver_sha256"],
            detail_bytes=payload["detail_bytes"],
            repeats=payload["repeats"],
            link_target=payload["link_target"],
            observations=observations,
        )
    except ObservationError as exc:
        raise _located("batch", exc) from None


def batch_from_driver_result(
    document: bytes,
    specs: Sequence[ProbeSpec],
    *,
    side: str,
) -> ObservationBatch:
    """Parse the driver's result document for ``specs`` (the batch it ran).

    The document must be exactly the driver's serialisation of itself; every
    rule in the module docstring is checked."""

    if type(side) is not str or side not in SIDES:
        raise ObservationError(f"side must be one of {list(SIDES)!r}")
    if not isinstance(specs, (tuple, list)):
        raise ObservationError("specs must be a tuple or list of ProbeSpec")
    for index, spec in enumerate(specs):
        if type(spec) is not ProbeSpec:
            raise ObservationError(f"specs[{index}] must be a ProbeSpec")
    payload = _object(_load(document, "result document"), _DOCUMENT_KEYS, "result document")
    if _driver.serialise_result(payload) != document:
        raise ObservationError("result document is not in the driver's canonical form")
    if payload["format"] != RESULT_FORMAT:
        raise ObservationError(f"result document format must be {RESULT_FORMAT!r}")
    results = _list(payload["results"], MAX_BATCH_SPECS, "results")
    if len(results) != len(specs):
        raise ObservationError("results and specs differ in number")
    observations = tuple(
        _observation_from(
            _object(item, _RESULT_KEYS, f"results[{index}]"),
            specs[index],
            f"results[{index}]",
        )
        for index, item in enumerate(results)
    )
    return _batch(payload, observations, side)


def batch_from_bytes(raw: bytes) -> ObservationBatch:
    """Parse a stored batch; only its exact canonical bytes are accepted."""

    payload = _object(_load(raw, "observation batch"), _STORED_KEYS, "observation batch")
    if payload["format"] != BATCH_FORMAT:
        raise ObservationError(f"observation batch format must be {BATCH_FORMAT!r}")
    items = _list(payload["observations"], MAX_BATCH_SPECS, "observations")
    observations: list[Observation] = []
    for index, item in enumerate(items):
        label = f"observations[{index}]"
        data = _object(item, _STORED_OBSERVATION_KEYS, label)
        try:
            spec = spec_from_payload(data["spec"], label=f"{label}.spec")
        except ProbeSpecError as exc:
            raise ObservationError(str(exc)) from None
        observations.append(_observation_from(data, spec, label))
    batch = _batch(payload, tuple(observations), payload["side"])
    if batch.canonical_bytes() != raw:
        raise ObservationError("observation batch is not in canonical form")
    return batch


# ---------- escaping untrusted text ----------


def _units(raw: bytes) -> Iterator[tuple[int, str, bool]]:
    """Split ``raw`` into (byte count, escaped text, is newline) units.

    Valid UTF-8 characters stay as they are unless they are control, format,
    separator, private-use, surrogate or unassigned; every other byte becomes
    ``\\xNN``."""

    index = 0
    size = len(raw)
    while index < size:
        lead = raw[index]
        if lead < 0x80:
            width = 1
        elif 0xC2 <= lead <= 0xDF:
            width = 2
        elif 0xE0 <= lead <= 0xEF:
            width = 3
        elif 0xF0 <= lead <= 0xF4:
            width = 4
        else:
            width = 0
        char: str | None = None
        if width and index + width <= size:
            try:
                char = raw[index : index + width].decode("utf-8")
            except UnicodeDecodeError:
                char = None
        if char is None:
            yield 1, f"\\x{lead:02x}", False
            index += 1
            continue
        yield width, _escape_char(char, quote=False), char == "\n"
        index += width


def _escape_char(char: str, *, quote: bool) -> str:
    if char == "\\":
        return "\\\\"
    if char == '"' and quote:
        return '\\"'
    if char == "\n":
        return "\\n"
    if char == "\t":
        return "\\t"
    if char == "\r":
        return "\\r"
    code = ord(char)
    if code < 0x20 or code == 0x7F:
        return f"\\x{code:02x}"
    if code >= 0x80 and unicodedata.category(char) in _UNSAFE_CATEGORIES:
        return f"\\u{{{code:04x}}}"
    return char


def quote_untrusted(value: str | bytes, max_chars: int) -> str:
    """``value`` escaped, in double quotes, at most ``max_chars`` characters
    between the quotes (``\\>`` marks a cut)."""

    if type(value) is str:
        raw = value.encode("utf-8", errors="surrogatepass")
    elif type(value) is bytes:
        raw = value
    else:
        raise ObservationError("untrusted text must be str or bytes")
    pieces = ['\\"' if text == '"' else text for _width, text, _newline in _units(raw)]
    return '"' + _bounded(pieces, max_chars)[0] + '"'


def _bounded(pieces: list[str], max_chars: int) -> tuple[str, bool]:
    """Join ``pieces`` within ``max_chars`` characters, never splitting a
    piece; when they do not all fit, end with the cut marker. The flag says
    a cut happened."""

    if sum(len(piece) for piece in pieces) <= max_chars:
        return "".join(pieces), False
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) + len(_CUT) > max_chars:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + _CUT, True


def untrusted_lines(raw: bytes, max_lines: int, max_chars: int) -> tuple[list[str], bool]:
    """Escaped lines of ``raw`` (each ends with ``\\n`` where the program
    wrote a newline), at most ``max_lines`` of at most ``max_chars``
    characters; a cut line ends with ``\\>``. The flag says more was left
    out."""

    source: list[list[str]] = [[]]
    for _width, text, newline in _units(raw):
        source[-1].append(text)
        if newline:
            source.append([])
    if not source[-1]:
        source.pop()
    lines: list[str] = []
    more = len(source) > max_lines
    for pieces in source[:max_lines]:
        text, cut = _bounded(pieces, max_chars)
        lines.append(text)
        more = more or cut
    return lines, more


def detail_text(raw: bytes, limit: int) -> tuple[bytes, int]:
    """The escaped detail-file form of ``raw``, at most ``limit`` bytes of
    UTF-8; returns the text and how many bytes of ``raw`` it covers.

    Physical lines hold at most ``DETAIL_LINE_CHARS`` characters; a physical
    break follows every escaped ``\\n`` and is inserted in longer lines, and
    carries no meaning of its own. The text ends with one physical break."""

    parts: list[str] = []
    size = 1
    covered = 0
    line_chars = 0
    for width, text, newline in _units(raw):
        piece = text
        if line_chars + len(text) > DETAIL_LINE_CHARS:
            piece = "\n" + text
            line_chars = 0
        if newline:
            piece += "\n"
        cost = len(piece.encode("utf-8"))
        if size + cost > limit:
            break
        parts.append(piece)
        size += cost
        covered += width
        line_chars = 0 if newline else line_chars + len(text)
    body = "".join(parts)
    if not body.endswith("\n"):
        body += "\n"
    return body.encode("utf-8"), covered


def decode_detail_text(text: bytes) -> bytes:
    """Invert ``detail_text`` for the bytes it covers (tests and readers)."""

    source = text.decode("utf-8").replace("\n", "")
    out = bytearray()
    index = 0
    while index < len(source):
        char = source[index]
        if char != "\\":
            out += char.encode("utf-8")
            index += 1
            continue
        code = source[index + 1]
        if code == "x":
            out.append(int(source[index + 2 : index + 4], 16))
            index += 4
        elif code == "u":
            end = source.index("}", index)
            out += chr(int(source[index + 3 : end], 16)).encode("utf-8")
            index = end + 1
        else:
            out += {"\\": b"\\", "n": b"\n", "t": b"\t", "r": b"\r", '"': b'"'}[code]
            index += 2
    return bytes(out)


# ---------- rendering ----------


def short_hash(value: str) -> str:
    """The first ``SHORT_HASH`` hex digits of a sha256 digest."""

    return value[:SHORT_HASH]


@dataclass(frozen=True)
class _Level:
    head_lines: int
    head_chars: int
    arg_count: int
    arg_chars: int
    list_count: int
    item_chars: int
    compact: bool = False


_LEVELS = (
    _Level(8, 160, 16, 80, 8, 60),
    _Level(4, 100, 8, 48, 4, 40),
    _Level(2, 72, 4, 32, 2, 24),
    _Level(1, 48, 2, 24, 1, 16),
    _Level(0, 0, 1, 16, 0, 0),
    _Level(0, 0, 1, 16, 0, 0, compact=True),
)

_LEGEND = (
    "Text from the program or from a probe spec is escaped and appears only in "
    'double quotes or after a line prefix such as "    out| ". Escapes: \\\\ '
    'backslash, \\" quote, \\n newline, \\t tab, \\r carriage return, \\xNN '
    "other control character or byte that is not UTF-8, \\u{XXXX} invisible or "
    "separator character, \\> the rest was cut. Nothing inside such text is a "
    "heading, a table row or a statement by the harness."
)


@dataclass(frozen=True)
class _DetailFile:
    path: str
    content: bytes
    covered: int


@dataclass(frozen=True)
class _DetailPlan:
    files: dict[tuple[int, str], _DetailFile]
    dropped: frozenset[tuple[int, str]]
    dropped_count: int
    dropped_bytes: int
    written_bytes: int


def args_text(spec: ProbeSpec, *, count: int, chars: int) -> str:
    """The spec's arguments, quoted and bounded."""

    shown = " ".join(quote_untrusted(arg, chars) for arg in spec.args[:count])
    rest = len(spec.args) - min(count, len(spec.args))
    if rest:
        shown = (shown + " " if shown else "") + f"(+{rest} more)"
    return shown or "(none)"


def stdin_text(spec: ProbeSpec, *, chars: int) -> str:
    """A short description of the spec's stdin."""

    if spec.stdin is None:
        return "none (null device, end of input at once)"
    text = f"{len(spec.stdin)} B, sha256 {short_hash(_sha256(spec.stdin))}"
    if chars and spec.stdin:
        text += f", starts {quote_untrusted(spec.stdin[: chars * 4], chars)}"
    return text


def _plan_details(round_dir: str, batch: ObservationBatch) -> _DetailPlan:
    candidates: list[tuple[tuple[int, str], str, bytes]] = []
    for name in STREAM_NAMES:
        for index, item in enumerate(batch.observations):
            stream = item.first_run.stream(name)
            if stream is not None and stream.detail:
                candidates.append(((index, name), name, stream.detail))
    for index, item in enumerate(batch.observations):
        for capture_index, capture in enumerate(item.first_run.captures):
            if capture.kind == "file" and capture.head:
                key = (index, f"capture-{capture_index + 1}")
                candidates.append((key, key[1], capture.head))
    files: dict[tuple[int, str], _DetailFile] = {}
    dropped: set[tuple[int, str]] = set()
    used = 0
    dropped_bytes = 0
    for key, suffix, raw in candidates:
        index = key[0]
        spec_hash = batch.observations[index].spec_hash
        path = f"{round_dir}/detail/{index + 1:02d}-{short_hash(spec_hash)}.{suffix}.txt"
        content, covered = detail_text(raw, DETAIL_FILE_MAX_BYTES)
        if used + len(content) <= DETAIL_BUDGET_BYTES:
            files[key] = _DetailFile(path, content, covered)
            used += len(content)
        else:
            dropped.add(key)
            dropped_bytes += len(raw)
    return _DetailPlan(files, frozenset(dropped), len(dropped), dropped_bytes, used)


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def _exit_text(run: RunObservation) -> str:
    if run.status == "exec_failed":
        return f"not started (exec failed: {run.exec_error})"
    if run.status == "setup_conflict":
        return "not started (a setup file could not be staged)"
    if run.signal is not None:
        return f"killed by signal {run.signal}"
    return f"exit {run.exit_code}"


def _stream_line(
    label: str,
    stream: StreamObservation | None,
    detail: _DetailFile | None,
    dropped: bool,
    obs_prefix: str,
) -> str:
    if stream is None:
        return f"- {label}: none"
    text = (
        f"- {label}: {stream.length} B, sha256 {short_hash(stream.sha256)}"
        f"{', truncated by the driver' if stream.truncated else ''}"
    )
    if detail is not None:
        text += (
            f"; detail {obs_prefix}{detail.path} covers bytes 0 to {detail.covered}"
            f" of {stream.length}"
        )
    elif dropped:
        text += "; detail dropped (round budget)"
    return text


def _capture_line(capture: CaptureObservation, chars: int) -> str:
    text = f"- capture {quote_untrusted(capture.path, chars)}: {capture.kind}"
    if capture.length is not None:
        text += f", {capture.length} B"
    if capture.sha256 is not None:
        text += f", sha256 {short_hash(capture.sha256)}"
    return text


def _env_text(spec: ProbeSpec, level: _Level) -> str:
    if not spec.env:
        return "(none)"
    shown = [
        f"{quote_untrusted(name, level.item_chars)}={quote_untrusted(value, level.item_chars)}"
        for name, value in spec.env[: level.list_count]
    ]
    rest = len(spec.env) - len(shown)
    if rest:
        shown.append(f"(+{rest} more)")
    return " ".join(shown)


def _setup_text(spec: ProbeSpec, level: _Level) -> str:
    if not spec.setup:
        return "(none)"
    shown = [
        f"{quote_untrusted(item.path, level.item_chars)} {len(item.content)} B"
        for item in spec.setup[: level.list_count]
    ]
    rest = len(spec.setup) - len(shown)
    if rest:
        shown.append(f"(+{rest} more)")
    return ", ".join(shown)


def _spec_section(
    index: int,
    item: Observation,
    plan: _DetailPlan,
    level: _Level,
    obs_prefix: str,
) -> list[str]:
    spec = item.spec
    run = item.first_run
    flags = []
    if run.timed_out:
        flags.append("timed out")
    if item.nondeterministic:
        flags.append("nondeterministic")
    if any(stream is not None and stream.truncated for stream in (run.stdout, run.stderr)):
        flags.append("truncated")
    if level.compact:
        parts = [
            f"- {index + 1:02d} {short_hash(item.spec_hash)}:",
            f"args {args_text(spec, count=level.arg_count, chars=level.arg_chars)};",
            f"{_exit_text(run)};",
        ]
        for name in STREAM_NAMES:
            stream = run.stream(name)
            if stream is not None:
                parts.append(f"{name} {stream.length} B {stream.sha256[:8]};")
        if flags:
            parts.append("flags: " + ", ".join(flags))
        return [" ".join(parts).rstrip(";")]
    lines = [
        "",
        f"## {index + 1:02d} spec {short_hash(item.spec_hash)}",
        f"- args ({len(spec.args)}): "
        + args_text(spec, count=level.arg_count, chars=level.arg_chars),
        "- stdin: " + stdin_text(spec, chars=level.item_chars),
        f"- setup ({len(spec.setup)}): " + _setup_text(spec, level),
        f"- env ({len(spec.env)}): " + _env_text(spec, level),
        f"- timeout: {spec.timeout_seconds} s",
        f"- result: {_exit_text(run)}; timed out {_yes(run.timed_out)}; "
        f"nondeterministic {_yes(item.nondeterministic)}; streams open after exit "
        f"{_yes(run.streams_open_after_exit)}",
    ]
    if item.differing_streams:
        lines.append(
            "- runs differ in: "
            + ", ".join(
                f"{name} at byte {offset}" if offset is not None else f"{name} (offset unknown)"
                for name, offset in item.differing_streams
            )
        )
    for name in STREAM_NAMES:
        lines.append(
            _stream_line(
                name,
                run.stream(name),
                plan.files.get((index, name)),
                (index, name) in plan.dropped,
                obs_prefix,
            )
        )
    for capture_index, capture in enumerate(run.captures):
        line = _capture_line(capture, max(level.item_chars, 16))
        key = (index, f"capture-{capture_index + 1}")
        if key in plan.files:
            line += f"; head in {obs_prefix}{plan.files[key].path}"
        elif key in plan.dropped:
            line += "; head dropped (round budget)"
        lines.append(line)
    for name, prefix in (("stdout", "out"), ("stderr", "err")):
        stream = run.stream(name)
        if level.head_lines and stream is not None and stream.head:
            shown, more = untrusted_lines(stream.head, level.head_lines, level.head_chars)
            lines.extend(f"    {prefix}| {text}" for text in shown)
            if more or len(stream.head) < stream.length:
                lines.append(f"    {prefix}: more not shown")
    return lines


def render_summary(batch: ObservationBatch, round_number: int) -> str:
    """The round's ``summary.md`` (module docstring); at most
    ``SUMMARY_MAX_CHARS`` characters."""

    round_dir = _round_dir(round_number)
    plan = _plan_details(round_dir, batch)
    return _render_summary(batch, round_number, plan)


def _render_summary(batch: ObservationBatch, round_number: int, plan: _DetailPlan) -> str:
    obs_prefix = OBS_DIRECTORY + "/"
    total = len(batch.observations)
    for level in _LEVELS:
        sections = [
            _spec_section(index, item, plan, level, obs_prefix)
            for index, item in enumerate(batch.observations)
        ]
        for shown in range(total, -1, -1):
            if shown < total and level is not _LEVELS[-1]:
                break
            text = _summary_text(batch, round_number, plan, sections[:shown], total)
            if len(text) <= SUMMARY_MAX_CHARS:
                return text
    raise ObservationError("summary cannot fit its bound")  # pragma: no cover


def _summary_text(
    batch: ObservationBatch,
    round_number: int,
    plan: _DetailPlan,
    sections: list[list[str]],
    total: int,
) -> str:
    lines = [
        f"# Probe observations, round {round_number:04d}",
        "",
        _LEGEND,
        "",
        f"- side: {batch.side}; specs: {total}; runs per spec: {batch.repeats}",
        f"- batch identity: {batch.identity}",
        f"- driver sha256: {short_hash(batch.driver_sha256)}",
        f"- detail files: {len(plan.files)} written, {plan.written_bytes} bytes of "
        f"{DETAIL_BUDGET_BYTES}; {plan.dropped_count} dropped "
        f"({plan.dropped_bytes} bytes of output not written)",
    ]
    if len(sections) < total:
        lines.append(
            f"- specs listed here: {len(sections)} of {total}; the other "
            f"{total - len(sections)} did not fit this summary"
        )
    else:
        lines.append(f"- specs listed here: {total} of {total}")
    for section in sections:
        lines.extend(section)
    return "\n".join(lines) + "\n"


def _round_dir(round_number: int) -> str:
    return f"round-{round_number:04d}"


def _check_rounds(batches: Sequence[ObservationBatch]) -> tuple[ObservationBatch, ...]:
    if not isinstance(batches, (tuple, list)):
        raise ObservationError("rounds must be a tuple or list of ObservationBatch")
    if len(batches) > MAX_ROUNDS:
        raise ObservationError(f"more than {MAX_ROUNDS} rounds")
    for index, batch in enumerate(batches):
        if type(batch) is not ObservationBatch:
            raise ObservationError(f"rounds[{index}] must be an ObservationBatch")
        if batch.side != "reference":
            raise ObservationError(f"rounds[{index}] is not a reference batch")
    return tuple(batches)


def render_observation_files(batches: Sequence[ObservationBatch]) -> dict[str, bytes]:
    """Every file below ``.pb/obs`` for these reference rounds, by path
    relative to ``.pb/obs``. Deterministic for equal input."""

    rounds = _check_rounds(batches)
    files: dict[str, bytes] = {}
    index_lines = ["# Probe observation rounds", ""]
    for number, batch in enumerate(rounds, start=1):
        round_dir = _round_dir(number)
        plan = _plan_details(round_dir, batch)
        files[f"{round_dir}/summary.md"] = _render_summary(batch, number, plan).encode("utf-8")
        for detail in plan.files.values():
            files[detail.path] = detail.content
        index_lines.append(
            f"- {round_dir}: {len(batch.observations)} specs, summary "
            f"{OBS_DIRECTORY}/{round_dir}/summary.md, batch {batch.identity}"
        )
    if not rounds:
        index_lines.append("No rounds yet.")
    files["index.md"] = ("\n".join(index_lines) + "\n").encode("utf-8")
    return dict(sorted(files.items()))


@dataclass(frozen=True)
class ManifestEntry:
    """One materialised file: path relative to the workspace, sha256, size."""

    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ObservationManifest:
    """Every file below ``.pb/obs``, sorted by path."""

    entries: tuple[ManifestEntry, ...]

    @property
    def total_bytes(self) -> int:
        return sum(entry.size for entry in self.entries)

    def to_payload(self) -> dict[str, dict[str, Any]]:
        return {entry.path: {"sha256": entry.sha256, "size": entry.size} for entry in self.entries}


def build_manifest(batches: Sequence[ObservationBatch]) -> ObservationManifest:
    """The manifest derived from the records alone."""

    return ObservationManifest(
        tuple(
            ManifestEntry(f"{OBS_DIRECTORY}/{path}", _sha256(content), len(content))
            for path, content in render_observation_files(batches).items()
        )
    )


# ---------- filesystem ----------


@dataclass(frozen=True)
class RestoreReport:
    """What ``restore_observations`` changed, as workspace-relative paths.

    ``created``: expected files or directories that were missing.
    ``rewritten``: files whose bytes differed, entries of the wrong type
    (a symlink, a directory in place of a file) that were replaced, and
    directories whose owner permissions had been removed and were restored.
    ``removed``: entries that do not belong below ``.pb/obs``."""

    created: tuple[str, ...]
    rewritten: tuple[str, ...]
    removed: tuple[str, ...]

    @property
    def changed(self) -> bool:
        """True when anything was written or removed. Before a role call
        after a clean restore, any change means the tree had been altered."""

        return bool(self.created or self.rewritten or self.removed)


def _flag(name: str) -> int:
    value = getattr(os, name, None)
    if not value:
        raise ObservationError(f"observation files need os.{name}")
    return int(value)


def _dir_flags() -> int:
    return os.O_RDONLY | _flag("O_DIRECTORY") | _flag("O_NOFOLLOW") | getattr(os, "O_CLOEXEC", 0)


def _chmod_entry(parent_fd: int, name: str, mode: int) -> None:
    try:
        os.chmod(name, mode, dir_fd=parent_fd, follow_symlinks=False)
    except NotImplementedError:
        os.chmod(name, mode, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        os.chmod(name, mode, dir_fd=parent_fd)


def _open_directory(parent_fd: int, name: str) -> tuple[int, bool]:
    """Open the real directory ``name`` below ``parent_fd`` with owner read,
    write and search permission, restoring them when code running as the
    same user removed them. Returns the descriptor and whether the mode was
    changed. ``O_NOFOLLOW`` refuses a link put in its place meanwhile."""

    repaired = False
    try:
        fd = os.open(name, _dir_flags(), dir_fd=parent_fd)
    except PermissionError:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode):
            raise
        _chmod_entry(parent_fd, name, stat.S_IMODE(info.st_mode) | 0o700)
        repaired = True
        fd = os.open(name, _dir_flags(), dir_fd=parent_fd)
    try:
        mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if mode & 0o700 != 0o700:
            os.fchmod(fd, mode | 0o700)
            repaired = True
    except BaseException:
        os.close(fd)
        raise
    return fd, repaired


class _Restorer:
    def __init__(self) -> None:
        self.created: list[str] = []
        self.rewritten: list[str] = []
        self.removed: list[str] = []
        self.budget = MAX_REMOVED_ENTRIES
        self.counter = 0

    def remove(self, parent_fd: int, name: str, depth: int = 0) -> None:
        """Remove ``name`` below ``parent_fd`` without following any link."""

        self.budget -= 1
        if self.budget < 0 or depth > MAX_REMOVED_DEPTH:
            raise ObservationError("unexpected content below .pb/obs exceeds the removal bound")
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode):
            os.unlink(name, dir_fd=parent_fd)
            return
        child, _repaired = _open_directory(parent_fd, name)
        try:
            for entry in sorted(os.listdir(child)):
                self.remove(child, entry, depth + 1)
        finally:
            os.close(child)
        os.rmdir(name, dir_fd=parent_fd)

    def write(self, dir_fd: int, name: str, content: bytes) -> None:
        self.counter += 1
        temp = f".tmp-obs-{os.getpid()}-{self.counter}"
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | _flag("O_NOFOLLOW")
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = os.open(temp, flags, 0o644, dir_fd=dir_fd)
        try:
            view = memoryview(content)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fchmod(fd, 0o644)
        except BaseException:
            os.close(fd)
            os.unlink(temp, dir_fd=dir_fd)
            raise
        os.close(fd)
        os.replace(temp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

    def matches(self, dir_fd: int, name: str, content: bytes) -> bool:
        flags = os.O_RDONLY | _flag("O_NOFOLLOW") | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(name, flags | getattr(os, "O_CLOEXEC", 0), dir_fd=dir_fd)
        except OSError:
            return False
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return False
            chunks: list[bytes] = []
            remaining = len(content) + 1
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 1 << 20))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks) == content
        finally:
            os.close(fd)

    def sync(self, dir_fd: int, prefix: str, tree: dict[str, Any]) -> None:
        """Make the directory ``dir_fd`` hold exactly ``tree``."""

        for name in sorted(os.listdir(dir_fd)):
            if name not in tree:
                self.remove(dir_fd, name)
                self.removed.append(f"{prefix}/{name}")
        for name in sorted(tree):
            value = tree[name]
            path = f"{prefix}/{name}"
            try:
                info: os.stat_result | None = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                info = None
            if isinstance(value, dict):
                if info is not None and not stat.S_ISDIR(info.st_mode):
                    self.remove(dir_fd, name)
                    self.rewritten.append(path)
                    info = None
                if info is None:
                    os.mkdir(name, 0o755, dir_fd=dir_fd)
                    self.created.append(path)
                child, repaired = _open_directory(dir_fd, name)
                if repaired and info is not None:
                    self.rewritten.append(path)
                try:
                    self.sync(child, path, value)
                finally:
                    os.close(child)
                continue
            if info is None:
                self.write(dir_fd, name, value)
                self.created.append(path)
                continue
            # A hard link shares its bytes with a file elsewhere; it is
            # replaced so later edits there cannot change this file.
            if (
                stat.S_ISREG(info.st_mode)
                and info.st_nlink == 1
                and self.matches(dir_fd, name, value)
            ):
                continue
            if stat.S_ISDIR(info.st_mode):
                self.remove(dir_fd, name)
            self.write(dir_fd, name, value)
            self.rewritten.append(path)


def _tree(files: dict[str, bytes]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for path, content in files.items():
        parts = path.split("/")
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = content
    return root


def restore_observations(workspace: Path, batches: Sequence[ObservationBatch]) -> RestoreReport:
    """Make ``<workspace>/.pb/obs`` hold exactly the files the records imply.

    See the module docstring for what is repaired and what is refused. A
    directory below the workspace whose owner permissions were removed is
    given them back; any other operating-system failure is raised as
    ``ObservationError``."""

    files = render_observation_files(batches)
    restorer = _Restorer()
    try:
        _restore(workspace, files, restorer)
    except OSError as exc:
        name = errno.errorcode.get(exc.errno or 0, "unknown")
        raise ObservationError(
            f"cannot restore {OBS_DIRECTORY}: operating-system error {name}"
        ) from None
    return RestoreReport(
        created=tuple(restorer.created),
        rewritten=tuple(restorer.rewritten),
        removed=tuple(restorer.removed),
    )


def _restore(workspace: Path, files: dict[str, bytes], restorer: _Restorer) -> None:
    flags = _dir_flags()
    workspace_fd = os.open(os.fspath(workspace), flags & ~_flag("O_NOFOLLOW"))
    try:
        try:
            pb_info: os.stat_result | None = os.stat(
                ".pb", dir_fd=workspace_fd, follow_symlinks=False
            )
        except FileNotFoundError:
            pb_info = None
        if pb_info is None:
            os.mkdir(".pb", 0o755, dir_fd=workspace_fd)
            restorer.created.append(".pb")
        elif not stat.S_ISDIR(pb_info.st_mode):
            raise ObservationError(".pb exists but is not a real directory; refusing")
        pb_fd, repaired = _open_directory(workspace_fd, ".pb")
        if repaired and pb_info is not None:
            restorer.rewritten.append(".pb")
        try:
            try:
                obs_info: os.stat_result | None = os.stat(
                    "obs", dir_fd=pb_fd, follow_symlinks=False
                )
            except FileNotFoundError:
                obs_info = None
            if obs_info is not None and not stat.S_ISDIR(obs_info.st_mode):
                os.unlink("obs", dir_fd=pb_fd)
                restorer.rewritten.append(OBS_DIRECTORY)
                obs_info = None
            if obs_info is None:
                os.mkdir("obs", 0o755, dir_fd=pb_fd)
                restorer.created.append(OBS_DIRECTORY)
            obs_fd, repaired = _open_directory(pb_fd, "obs")
            if repaired and obs_info is not None:
                restorer.rewritten.append(OBS_DIRECTORY)
            try:
                restorer.sync(obs_fd, OBS_DIRECTORY, _tree(files))
            finally:
                os.close(obs_fd)
        finally:
            os.close(pb_fd)
    finally:
        os.close(workspace_fd)


def materialise(workspace: Path, batches: Sequence[ObservationBatch]) -> ObservationManifest:
    """Write the rounds below ``<workspace>/.pb/obs`` and return the manifest."""

    restore_observations(workspace, batches)
    return build_manifest(batches)


__all__ = [
    "BATCH_FORMAT",
    "CAPTURE_KINDS",
    "DETAIL_BUDGET_BYTES",
    "DETAIL_FILE_MAX_BYTES",
    "DETAIL_LINE_CHARS",
    "MAX_DETAIL_BYTES",
    "MAX_DOCUMENT_BYTES",
    "MAX_REMOVED_DEPTH",
    "MAX_REMOVED_ENTRIES",
    "MAX_ROUNDS",
    "OBS_DIRECTORY",
    "RESULT_FORMAT",
    "RUN_STATUSES",
    "SHORT_HASH",
    "SIDES",
    "STREAM_NAMES",
    "SUMMARY_MAX_CHARS",
    "CaptureObservation",
    "ManifestEntry",
    "Observation",
    "ObservationBatch",
    "ObservationError",
    "ObservationManifest",
    "RestoreReport",
    "RunObservation",
    "StreamObservation",
    "args_text",
    "batch_from_bytes",
    "batch_from_driver_result",
    "build_manifest",
    "decode_detail_text",
    "detail_text",
    "materialise",
    "quote_untrusted",
    "render_observation_files",
    "render_summary",
    "restore_observations",
    "short_hash",
    "stdin_text",
    "untrusted_lines",
]
