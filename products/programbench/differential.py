# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Compare a candidate build's probe observations with the reference's.

The development gate replays the probe corpus against the solver's build and
compares each spec's observation with the cached reference observation. This
module holds that comparison and its two texts; it is pure (no filesystem, no
process) and deterministic for equal input.

``compare(reference_batches, candidate_batches, corpus_order)``:

- ``corpus_order`` is the corpus: distinct spec hashes, at most
  ``MAX_CORPUS_SPECS``, in the order mismatches are reported. Every one must
  have a reference observation; a reference batch may hold specs outside the
  corpus (they are ignored), a candidate batch may not.
- A spec observed in more than one reference batch uses the first; when any
  copy is flagged nondeterministic, or two copies differ in what is compared,
  the spec counts as nondeterministic.
- A spec flagged nondeterministic on the reference side is excluded from the
  verdict and counted. A spec whose first reference run did not run the
  program (``setup_conflict`` or ``exec_failed``) is excluded and counted
  too: nothing the program does was observed, so a candidate that fails the
  same way would otherwise count as a match. A spec observed in more than
  one candidate batch is refused.
- Each remaining spec compares the first reference run with the first
  candidate run, facet by facet: ``status`` (run status and exec error),
  ``exit`` (exit code or signal), ``timed_out``, ``stdout`` and ``stderr``
  (presence, length, sha256, truncation) and ``capture`` (per declared path:
  kind, length, sha256). A spec with no candidate observation is a mismatch
  with the facet ``missing``.
- For a differing stream or captured file the first differing byte offset is
  given when the retained prefixes decide it: the first position where they
  differ, or the end of the shorter prefix when that prefix holds its whole
  stream; otherwise it is ``None``.
- A reference stream the driver truncated is compared on what is exact (its
  length, its sha256 over the bytes taken, the truncation flag), and the
  spec is flagged and counted.

Counts (integers): ``specs_in_corpus``; ``excluded_nondeterministic``;
``excluded_not_run``; ``comparable`` = in corpus minus both exclusions;
``missing_on_candidate``;
``compared`` = comparable minus missing; ``matched``; ``mismatched`` (which
includes the missing ones); ``truncated_reference``. ``matched +
mismatched == comparable`` always holds.

Verdicts (``Verdict``, a closed set): ``match`` when at least one spec is
comparable and none mismatched; ``mismatch`` when one or more mismatched;
``no_probes`` when no spec is comparable (an empty corpus, or every spec
nondeterministic or not run on the reference). ``no_probes`` is retriable and is never a pass.

Texts. ``render_diff_report`` writes ``diff-latest.md``: a header with the
verdict and the counts, then the first ``REPORT_MISMATCHES`` mismatches in
corpus order, each with its shortened spec hash, position, arguments, stdin,
differing facets with expected and actual facts and offsets, and escaped
windows of expected and actual output (``WINDOW_LINES`` lines of at most
``WINDOW_CHARS`` characters) starting at the line that holds the first
difference, at most ``WINDOW_BEFORE`` bytes before it, moved back to the
start of a UTF-8 character; a window that is cut ends before a character
that does not fit whole, so no character is split. A section
is added only while the whole text stays within ``REPORT_MAX_BYTES`` UTF-8
bytes; the file always ends with a plain statement of how many mismatches
were left out. ``render_gate_tail`` writes the gate's returned text of at
most ``TAIL_MAX_CHARS`` characters: the counts first, then one line per
mismatch in corpus order while they fit, a statement of how many were not
listed, and always last one fixed line naming the verdict
(``VERDICT_LINES``). Both are assembled from whole lines, so no character or
escape is ever split.

Program output and spec text are untrusted and rendered with the escaping of
``observations.py``: inside quotes on a labelled line, or after a fixed line
prefix (``    exp| ``, ``    act| ``), never containing a line break. No
mismatch text can produce a heading, a counts line or a verdict line.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Any, Sequence

from crucible.products.programbench import probe_driver as _driver
from crucible.products.programbench.observations import (
    STREAM_NAMES,
    CaptureObservation,
    Observation,
    ObservationBatch,
    RunObservation,
    StreamObservation,
    args_text,
    quote_untrusted,
    short_hash,
    stdin_text,
    untrusted_lines,
)
from crucible.products.programbench.probe_spec import ProbeSpec

MAX_CORPUS_SPECS = 1024
REPORT_MISMATCHES = 50
REPORT_MAX_BYTES = 64 * 1024
TAIL_MAX_CHARS = 8000
WINDOW_BYTES = 512
WINDOW_BEFORE = 64
WINDOW_LINES = 4
WINDOW_CHARS = 120
FACETS = ("missing", "status", "exit", "timed_out", "stdout", "stderr", "capture")

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class DifferentialError(ValueError):
    """Raised when the inputs to a comparison are refused."""


class Verdict(enum.Enum):
    """The gate verdict. Only ``MATCH`` passes; ``NO_PROBES`` is retriable."""

    MATCH = "match"
    MISMATCH = "mismatch"
    NO_PROBES = "no_probes"

    @property
    def passed(self) -> bool:
        return self is Verdict.MATCH

    @property
    def retriable(self) -> bool:
        """True for the outcome that asks for probes rather than a fix."""

        return self is Verdict.NO_PROBES


VERDICT_LINES = {
    Verdict.MATCH: "VERDICT: match - every compared probe matched the reference.",
    Verdict.MISMATCH: "VERDICT: mismatch - at least one probe differs from the reference.",
    Verdict.NO_PROBES: (
        "VERDICT: no_probes - no probe could be compared; this is not a pass. "
        "Add probes and run the gate again."
    ),
}


@dataclass(frozen=True)
class FacetDifference:
    """One differing facet. ``capture_path`` is set for ``capture`` only;
    ``offset`` is the first differing byte where it is known."""

    facet: str
    capture_path: str | None = None
    offset: int | None = None

    def __post_init__(self) -> None:
        if self.facet not in FACETS:
            raise DifferentialError(f"facet is outside {list(FACETS)!r}")
        if (self.capture_path is None) == (self.facet == "capture"):
            raise DifferentialError("capture_path is set exactly for the capture facet")
        if self.offset is not None and (type(self.offset) is not int or self.offset < 0):
            raise DifferentialError("offset must be a non-negative integer")


@dataclass(frozen=True)
class Mismatch:
    """One spec whose candidate observation differs from the reference.

    ``position`` is the spec's 0-based place in the corpus; ``actual`` is
    ``None`` when the candidate has no observation of the spec."""

    position: int
    spec: ProbeSpec
    facets: tuple[FacetDifference, ...]
    expected: RunObservation
    actual: RunObservation | None
    truncated_reference: bool

    @property
    def spec_hash(self) -> str:
        return self.spec.spec_hash


@dataclass(frozen=True)
class DifferentialResult:
    """Counts, verdict and the mismatches in corpus order."""

    verdict: Verdict
    specs_in_corpus: int
    excluded_nondeterministic: int
    comparable: int
    missing_on_candidate: int
    compared: int
    matched: int
    mismatched: int
    truncated_reference: int
    mismatches: tuple[Mismatch, ...]
    excluded_not_run: int = 0

    def __post_init__(self) -> None:
        if self.matched + self.mismatched != self.comparable:
            raise DifferentialError("matched and mismatched do not add up to comparable")
        if (
            self.comparable + self.excluded_nondeterministic + self.excluded_not_run
            != self.specs_in_corpus
        ):
            raise DifferentialError("comparable and excluded do not add up to the corpus")
        if self.compared + self.missing_on_candidate != self.comparable:
            raise DifferentialError("compared and missing do not add up to comparable")
        if len(self.mismatches) != self.mismatched:
            raise DifferentialError("mismatch records and mismatched differ")

    def counts(self) -> dict[str, Any]:
        """The counts as a plain mapping, for records."""

        return {
            "verdict": self.verdict.value,
            "specs_in_corpus": self.specs_in_corpus,
            "excluded_nondeterministic": self.excluded_nondeterministic,
            "excluded_not_run": self.excluded_not_run,
            "comparable": self.comparable,
            "missing_on_candidate": self.missing_on_candidate,
            "compared": self.compared,
            "matched": self.matched,
            "mismatched": self.mismatched,
            "truncated_reference": self.truncated_reference,
        }


# ---------- comparison ----------


def _prefix_offset(
    left: bytes, left_complete: bool, right: bytes, right_complete: bool
) -> int | None:
    """First differing offset as far as the retained prefixes decide it."""

    found = _driver.first_difference(left, right)
    if found is None:
        return None
    shorter = min(len(left), len(right))
    if found < shorter:
        return found
    # One prefix is a prefix of the other: the offset is real only when the
    # shorter one holds its whole stream.
    if len(left) == shorter and left_complete:
        return found
    if len(right) == shorter and right_complete:
        return found
    return None


def _stream_difference(
    name: str, expected: StreamObservation | None, actual: StreamObservation | None
) -> FacetDifference | None:
    if expected is None or actual is None:
        if expected is actual:
            return None
        return FacetDifference(name)
    if expected.facts() == actual.facts():
        return None
    return FacetDifference(
        name,
        offset=_prefix_offset(
            expected.detail, expected.complete, actual.detail, actual.complete
        ),
    )


def _capture_facts(capture: CaptureObservation) -> tuple[Any, ...]:
    return (capture.kind, capture.length, capture.sha256)


def _capture_difference(
    expected: CaptureObservation, actual: CaptureObservation | None
) -> FacetDifference | None:
    if actual is not None and _capture_facts(expected) == _capture_facts(actual):
        return None
    offset = None
    if (
        actual is not None
        and expected.head is not None
        and actual.head is not None
        and expected.length is not None
        and actual.length is not None
    ):
        offset = _prefix_offset(
            expected.head,
            len(expected.head) == expected.length,
            actual.head,
            len(actual.head) == actual.length,
        )
    return FacetDifference("capture", capture_path=expected.path, offset=offset)


def compare_runs(expected: RunObservation, actual: RunObservation) -> tuple[FacetDifference, ...]:
    """Every facet in which ``actual`` differs from ``expected``, in facet
    order (captures in declared order)."""

    out: list[FacetDifference] = []
    if (expected.status, expected.exec_error) != (actual.status, actual.exec_error):
        out.append(FacetDifference("status"))
    if (expected.exit_code, expected.signal) != (actual.exit_code, actual.signal):
        out.append(FacetDifference("exit"))
    if expected.timed_out != actual.timed_out:
        out.append(FacetDifference("timed_out"))
    for name in STREAM_NAMES:
        difference = _stream_difference(name, expected.stream(name), actual.stream(name))
        if difference is not None:
            out.append(difference)
    actual_captures = {item.path: item for item in actual.captures}
    for capture in expected.captures:
        difference = _capture_difference(capture, actual_captures.get(capture.path))
        if difference is not None:
            out.append(difference)
    expected_paths = {item.path for item in expected.captures}
    for capture in actual.captures:
        if capture.path not in expected_paths:
            out.append(FacetDifference("capture", capture_path=capture.path))
    return tuple(out)


def _check_batches(value: Any, side: str, label: str) -> tuple[ObservationBatch, ...]:
    if not isinstance(value, (tuple, list)):
        raise DifferentialError(f"{label} must be a tuple or list of ObservationBatch")
    for index, batch in enumerate(value):
        if type(batch) is not ObservationBatch:
            raise DifferentialError(f"{label}[{index}] must be an ObservationBatch")
        if batch.side != side:
            raise DifferentialError(f"{label}[{index}] is not a {side} batch")
    return tuple(value)


def _check_corpus(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise DifferentialError("corpus_order must be a tuple or list of spec hashes")
    if len(value) > MAX_CORPUS_SPECS:
        raise DifferentialError(f"corpus_order holds more than {MAX_CORPUS_SPECS} specs")
    seen: set[str] = set()
    for index, item in enumerate(value):
        if type(item) is not str or not _SHA256.match(item):
            raise DifferentialError(f"corpus_order[{index}] is not a spec hash")
        if item in seen:
            raise DifferentialError(f"corpus_order[{index}] repeats an earlier spec")
        seen.add(item)
    return tuple(value)


def _reference_index(
    batches: tuple[ObservationBatch, ...]
) -> tuple[dict[str, Observation], set[str]]:
    first: dict[str, Observation] = {}
    unstable: set[str] = set()
    for batch in batches:
        for item in batch.observations:
            key = item.spec_hash
            if item.nondeterministic:
                unstable.add(key)
            if key not in first:
                first[key] = item
            elif compare_runs(first[key].first_run, item.first_run):
                unstable.add(key)
    return first, unstable


def compare(
    reference_batches: Sequence[ObservationBatch],
    candidate_batches: Sequence[ObservationBatch],
    corpus_order: Sequence[str],
) -> DifferentialResult:
    """Compare the candidate's observations with the reference's (module
    docstring)."""

    references = _check_batches(reference_batches, "reference", "reference_batches")
    candidates = _check_batches(candidate_batches, "candidate", "candidate_batches")
    corpus = _check_corpus(corpus_order)
    reference, unstable = _reference_index(references)
    in_corpus = set(corpus)
    candidate: dict[str, Observation] = {}
    for batch_index, batch in enumerate(candidates):
        for item_index, item in enumerate(batch.observations):
            where = f"candidate_batches[{batch_index}] observation {item_index}"
            if item.spec_hash not in in_corpus:
                raise DifferentialError(f"{where} is a spec outside the corpus")
            if item.spec_hash in candidate:
                raise DifferentialError(f"{where} repeats a spec seen in an earlier batch")
            candidate[item.spec_hash] = item
    excluded = 0
    not_run = 0
    missing = 0
    truncated = 0
    mismatches: list[Mismatch] = []
    for position, spec_hash in enumerate(corpus):
        if spec_hash not in reference:
            raise DifferentialError(
                f"corpus_order[{position}] has no reference observation"
            )
        if spec_hash in unstable:
            excluded += 1
            continue
        expected_item = reference[spec_hash]
        expected = expected_item.first_run
        if expected.status != "ran":
            not_run += 1
            continue
        is_truncated = any(
            stream is not None and stream.truncated
            for stream in (expected.stdout, expected.stderr)
        )
        actual_item = candidate.get(spec_hash)
        if actual_item is None:
            missing += 1
            facets: tuple[FacetDifference, ...] = (FacetDifference("missing"),)
            actual = None
        else:
            if is_truncated:
                truncated += 1
            actual = actual_item.first_run
            facets = compare_runs(expected, actual)
        if facets:
            mismatches.append(
                Mismatch(
                    position=position,
                    spec=expected_item.spec,
                    facets=facets,
                    expected=expected,
                    actual=actual,
                    truncated_reference=is_truncated,
                )
            )
    comparable = len(corpus) - excluded - not_run
    if comparable == 0:
        verdict = Verdict.NO_PROBES
    elif mismatches:
        verdict = Verdict.MISMATCH
    else:
        verdict = Verdict.MATCH
    return DifferentialResult(
        verdict=verdict,
        specs_in_corpus=len(corpus),
        excluded_nondeterministic=excluded,
        excluded_not_run=not_run,
        comparable=comparable,
        missing_on_candidate=missing,
        compared=comparable - missing,
        matched=comparable - len(mismatches),
        mismatched=len(mismatches),
        truncated_reference=truncated,
        mismatches=tuple(mismatches),
    )


# ---------- texts ----------


def counts_line(result: DifferentialResult) -> str:
    """One line with every count."""

    return (
        f"probe differential: {result.specs_in_corpus} specs in corpus, "
        f"{result.excluded_nondeterministic} excluded as nondeterministic, "
        f"{result.excluded_not_run} excluded as not run on the reference, "
        f"{result.comparable} comparable, {result.compared} compared, "
        f"{result.matched} matched, {result.mismatched} mismatched "
        f"({result.missing_on_candidate} missing on candidate), "
        f"{result.truncated_reference} compared against a truncated reference stream"
    )


def _facet_label(facet: FacetDifference) -> str:
    if facet.facet == "capture":
        name = "capture " + quote_untrusted(facet.capture_path or "", 40)
    else:
        name = facet.facet
    if facet.offset is not None:
        name += f"@{facet.offset}"
    return name


def _tail_line(mismatch: Mismatch) -> str:
    facets = " ".join(_facet_label(facet) for facet in mismatch.facets[:6])
    if len(mismatch.facets) > 6:
        facets += f" (+{len(mismatch.facets) - 6} more)"
    return (
        f"- #{mismatch.position + 1} spec {short_hash(mismatch.spec_hash)}: {facets}; "
        f"args {args_text(mismatch.spec, count=4, chars=24)}"
    )


def render_gate_tail(result: DifferentialResult) -> str:
    """The gate's return text, at most ``TAIL_MAX_CHARS`` characters,
    ending with the fixed verdict line."""

    final = VERDICT_LINES[result.verdict]
    lines = [counts_line(result)]
    if result.mismatches:
        lines.append("mismatches in corpus order (full list in diff-latest.md):")
    listed = 0
    for mismatch in result.mismatches:
        candidate = _tail_line(mismatch)
        left = len(result.mismatches) - listed - 1
        reserve = len(_omitted_line(left)) + 1 if left else 0
        size = sum(len(line) + 1 for line in lines) + len(candidate) + 1 + reserve
        if size + len(final) > TAIL_MAX_CHARS:
            break
        lines.append(candidate)
        listed += 1
    omitted = len(result.mismatches) - listed
    if omitted:
        lines.append(_omitted_line(omitted))
    lines.append(final)
    return "\n".join(lines)


def _omitted_line(count: int) -> str:
    return f"{count} more mismatches not listed here."


def _stream_facts(stream: StreamObservation | None) -> str:
    if stream is None:
        return "none (the program did not run)"
    text = f"{stream.length} B, sha256 {short_hash(stream.sha256)}"
    if stream.truncated:
        text += ", truncated by the driver"
    return text


def _run_facts(run: RunObservation) -> str:
    if run.status == "exec_failed":
        return f"not started (exec failed: {run.exec_error})"
    if run.status == "setup_conflict":
        return "not started (setup conflict)"
    if run.signal is not None:
        return f"killed by signal {run.signal}"
    return f"exit {run.exit_code}"


def _capture_text(capture: CaptureObservation | None) -> str:
    if capture is None:
        return "not recorded"
    text = capture.kind
    if capture.length is not None:
        text += f", {capture.length} B"
    if capture.sha256 is not None:
        text += f", sha256 {short_hash(capture.sha256)}"
    return text


def _is_continuation(raw: bytes, index: int) -> bool:
    return 0 <= index < len(raw) and raw[index] & 0xC0 == 0x80


def _character_start(raw: bytes, index: int) -> int:
    """``index`` moved back over at most three UTF-8 continuation bytes."""

    for _step in range(3):
        if index <= 0 or not _is_continuation(raw, index):
            break
        index -= 1
    return index


def _window(raw: bytes | None, start: int, prefix: str, label: str) -> list[str]:
    if raw is None:
        return [f"  {label}: none"]
    end = start + WINDOW_BYTES
    if end < len(raw):
        # Cut before a character the window cannot hold whole.
        end = max(_character_start(raw, end), start + 1)
    piece = raw[start:end]
    if not piece:
        return [f"  {label}: no retained bytes at this offset"]
    lines = [f"  {label} from byte {start}:"]
    shown, more = untrusted_lines(piece, WINDOW_LINES, WINDOW_CHARS)
    lines.extend(f"    {prefix}| {text}" for text in shown)
    if more or start + len(piece) < len(raw):
        lines.append(f"    {prefix}: more not shown")
    return lines


def _mismatch_section(number: int, mismatch: Mismatch) -> list[str]:
    spec = mismatch.spec
    expected = mismatch.expected
    actual = mismatch.actual
    lines = [
        "",
        f"## Mismatch {number}: corpus #{mismatch.position + 1}, spec "
        f"{short_hash(mismatch.spec_hash)}",
        f"- args ({len(spec.args)}): " + args_text(spec, count=8, chars=48),
        "- stdin: " + stdin_text(spec, chars=32),
        "- differing facets: " + ", ".join(_facet_label(facet) for facet in mismatch.facets),
    ]
    if mismatch.truncated_reference:
        lines.append(
            "- the reference output was truncated by the driver; lengths and hashes "
            "cover the bytes taken"
        )
    if actual is None:
        lines.append("- candidate: no observation of this spec")
        lines.append(f"- expected result: {_run_facts(expected)}")
        return lines
    for facet in mismatch.facets:
        if facet.facet in ("status", "exit", "timed_out"):
            lines.append(
                f"- {facet.facet}: expected {_run_facts(expected)}, timed out "
                f"{'yes' if expected.timed_out else 'no'}; actual {_run_facts(actual)}, "
                f"timed out {'yes' if actual.timed_out else 'no'}"
            )
        elif facet.facet in STREAM_NAMES:
            want = expected.stream(facet.facet)
            got = actual.stream(facet.facet)
            where = (
                f"first difference at byte {facet.offset}"
                if facet.offset is not None
                else "first difference not within the retained bytes"
            )
            lines.append(
                f"- {facet.facet}: expected {_stream_facts(want)}; actual "
                f"{_stream_facts(got)}; {where}"
            )
            # The window starts at the line holding the first difference, at
            # most WINDOW_BEFORE bytes before it; the bytes before the offset
            # are equal on both sides.
            offset = facet.offset or 0
            base = want.detail if want is not None else (got.detail if got is not None else b"")
            line_start = base.rfind(b"\n", 0, offset) + 1
            start = _character_start(base, max(line_start, offset - WINDOW_BEFORE, 0))
            lines.extend(
                _window(None if want is None else want.detail, start, "exp", "expected")
            )
            lines.extend(_window(None if got is None else got.detail, start, "act", "actual"))
        elif facet.facet == "capture":
            want_capture = next(
                (item for item in expected.captures if item.path == facet.capture_path),
                None,
            )
            got_capture = next(
                (item for item in actual.captures if item.path == facet.capture_path),
                None,
            )
            where = "" if facet.offset is None else f"; first difference at byte {facet.offset}"
            lines.append(
                f"- {_facet_label(facet)}: expected {_capture_text(want_capture)}; "
                f"actual {_capture_text(got_capture)}{where}"
            )
    return lines


def _left_out_line(left_out: int, total: int, shown: int) -> str:
    return (
        f"{left_out} mismatches are left out of this file "
        f"({total} mismatches in total, {shown} shown)."
    )


def render_diff_report(result: DifferentialResult) -> str:
    """The text of ``diff-latest.md``, at most ``REPORT_MAX_BYTES`` UTF-8
    bytes (module docstring)."""

    header = [
        "# Probe differential",
        "",
        VERDICT_LINES[result.verdict],
        "",
        f"- specs in corpus: {result.specs_in_corpus}",
        f"- excluded as nondeterministic on the reference: "
        f"{result.excluded_nondeterministic}",
        f"- excluded as not run on the reference: {result.excluded_not_run}",
        f"- comparable: {result.comparable}",
        f"- compared: {result.compared}",
        f"- matched: {result.matched}",
        f"- mismatched: {result.mismatched}",
        f"- missing on candidate: {result.missing_on_candidate}",
        f"- compared against a truncated reference stream: {result.truncated_reference}",
        "",
        "Text from the program or from a probe spec is escaped and appears only in "
        'double quotes or after "    exp| " and "    act| ". Escapes: \\\\ backslash, '
        '\\" quote, \\n newline, \\t tab, \\r carriage return, \\xNN other control '
        "character or byte that is not UTF-8, \\u{XXXX} invisible or separator "
        "character, \\> the rest was cut. Byte offsets count from 0.",
    ]
    total = len(result.mismatches)
    body = "\n".join(header) + "\n"
    size = len(body.encode("utf-8"))
    reserve = len(("\n" + _left_out_line(total, total, total) + "\n").encode("utf-8"))
    shown = 0
    for number, mismatch in enumerate(result.mismatches[:REPORT_MISMATCHES], start=1):
        section = "\n".join(_mismatch_section(number, mismatch)) + "\n"
        cost = len(section.encode("utf-8"))
        if size + cost + reserve > REPORT_MAX_BYTES:
            break
        body += section
        size += cost
        shown += 1
    return body + "\n" + _left_out_line(total - shown, total, shown) + "\n"


__all__ = [
    "FACETS",
    "MAX_CORPUS_SPECS",
    "REPORT_MAX_BYTES",
    "REPORT_MISMATCHES",
    "TAIL_MAX_CHARS",
    "VERDICT_LINES",
    "DifferentialError",
    "DifferentialResult",
    "FacetDifference",
    "Mismatch",
    "Verdict",
    "compare",
    "compare_runs",
    "counts_line",
    "render_diff_report",
    "render_gate_tail",
]
