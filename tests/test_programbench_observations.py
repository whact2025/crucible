# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.observations``.

Every record here is invented: hand-built observations of made-up specs. No
program is run, no container, no model, no benchmark content.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

from crucible.products.programbench import observations as obs
from crucible.products.programbench import probe_driver as driver
from crucible.products.programbench.observations import (
    CaptureObservation,
    Observation,
    ObservationBatch,
    ObservationError,
    RunObservation,
    StreamObservation,
)
from crucible.products.programbench.probe_spec import ProbeSpec

_POSIX = os.name == "posix" and hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd
posix_only = pytest.mark.skipif(not _POSIX, reason="needs POSIX descriptor-relative calls")

DETAIL = 65536
DRIVER_HASH = "d" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stream(data: bytes, *, truncated: bool = False, detail_bytes: int = DETAIL) -> StreamObservation:
    return StreamObservation(
        length=len(data),
        sha256=_sha(data),
        truncated=truncated,
        head=data[:4096],
        detail=data[:detail_bytes],
    )


def capture_file(path: str, data: bytes) -> CaptureObservation:
    return CaptureObservation(path, "file", len(data), _sha(data), data[:4096])


def ran(
    stdout: bytes = b"",
    stderr: bytes = b"",
    *,
    exit_code: int | None = 0,
    signal: int | None = None,
    timed_out: bool = False,
    captures: tuple[CaptureObservation, ...] = (),
) -> RunObservation:
    return RunObservation(
        status="ran",
        exec_error=None,
        exit_code=exit_code,
        signal=signal,
        timed_out=timed_out,
        streams_open_after_exit=False,
        stdout=stream(stdout),
        stderr=stream(stderr),
        captures=captures,
    )


def observation(spec: ProbeSpec, run: RunObservation, second: RunObservation | None = None) -> Observation:
    runs = (run, run if second is None else second)
    flag, differing = obs._differences(runs)
    return Observation(spec, runs, flag, differing)


def batch(*items: Observation, side: str = "reference") -> ObservationBatch:
    return ObservationBatch(
        side=side,
        driver_sha256=DRIVER_HASH,
        detail_bytes=DETAIL,
        repeats=len(items[0].runs),
        link_target=False,
        observations=items,
    )


def spec(index: int, **fields: Any) -> ProbeSpec:
    return ProbeSpec.build(args=(f"--case={index}",), **fields)


def driver_payload(value: ObservationBatch) -> dict[str, Any]:
    return {
        "detail_bytes": value.detail_bytes,
        "driver_sha256": value.driver_sha256,
        "format": driver.RESULT_FORMAT,
        "link_target": value.link_target,
        "repeats": value.repeats,
        "results": [
            {
                "differing_streams": dict(item.differing_streams),
                "nondeterministic": item.nondeterministic,
                "runs": [run.to_payload() for run in item.runs],
                "spec_hash": item.spec_hash,
            }
            for item in value.observations
        ],
    }


def sample_batch() -> ObservationBatch:
    first = spec(
        1,
        capture=("out.txt", "gone.txt"),
        stdin=b"line\n",
        setup={"in.txt": b"data"},
        env={"LANG": "C"},
    )
    second = spec(2)
    third = spec(3)
    return batch(
        observation(
            first,
            ran(
                b"hello\n",
                b"",
                captures=(
                    CaptureObservation("gone.txt", "absent"),
                    capture_file("out.txt", b"written\n"),
                ),
            ),
        ),
        observation(second, ran(b"a" * 5000, b"warn\n", exit_code=None, signal=9, timed_out=True)),
        observation(third, ran(b"one\n"), ran(b"two\n")),
    )


# ---------- records and parsing ----------


def test_driver_document_round_trip_and_canonical_identity():
    value = sample_batch()
    raw = driver.serialise_result(driver_payload(value))
    specs = tuple(item.spec for item in value.observations)
    parsed = obs.batch_from_driver_result(raw, specs, side="reference")
    assert parsed == value
    stored = parsed.canonical_bytes()
    assert obs.batch_from_bytes(stored).canonical_bytes() == stored
    assert obs.batch_from_bytes(stored) == value
    assert parsed.identity == _sha(stored)
    assert parsed.observations[2].nondeterministic is True
    assert parsed.observations[2].differing_streams == (("stdout", 0),)
    assert stored.isascii()


def test_capture_paths_follow_the_spec_order():
    value = sample_batch()
    assert value.observations[0].spec.capture == ("gone.txt", "out.txt")


def _mutate(path: str, new: Any) -> dict[str, Any]:
    payload = driver_payload(sample_batch())
    target: Any = payload
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[int(part)] if part.isdigit() else target[part]
    last = parts[-1]
    if new is _DELETE:
        del target[last]
    elif last.isdigit():
        target[int(last)] = new
    else:
        target[last] = new
    return payload


_DELETE = object()
_B64_A = "YQ=="

_DOCUMENT_REFUSALS = [
    ("extra", 1, "keys differ"),
    ("format", "other.v1", "format must be"),
    ("detail_bytes", True, "must be an integer"),
    ("detail_bytes", 1024 * 1024, "detail_bytes must be from"),
    ("repeats", 1, "must run every spec twice"),
    ("driver_sha256", "D" * 64, "sha256 hex digest"),
    ("results.0.spec_hash", "0" * 64, "spec_hash does not match"),
    ("results.0.extra", 1, "keys differ"),
    ("results.0.runs.0.exit_code", True, "exit_code must be an integer"),
    ("results.0.runs.0.exit_code", 256, "exit_code must be from"),
    ("results.1.runs.0.signal", 0, "signal must be from"),
    ("results.0.runs.0.signal", 9, "exactly one of exit_code and signal"),
    ("results.0.runs.0.status", "crashed", "status is outside"),
    ("results.0.runs.0.exec_error", "ENOENT", "exec_error is set"),
    ("results.0.runs.0.stdout", None, "stdout must be a StreamObservation"),
    ("results.0.runs.0.timed_out", 1, "timed_out must be a boolean"),
    ("results.0.runs.0.stdout.head", "aGVsbG9Y", "head is not a prefix of detail"),
    ("results.0.runs.0.stdout.detail", "aGVsbG9Y", "head is not a prefix of detail"),
    ("results.0.runs.0.stdout.sha256", "0" * 64, "sha256 differs"),
    ("results.0.runs.0.stdout.detail", "aGVs*G8K", "not valid base64"),
    ("results.0.runs.0.stdout.detail", "aGVsbB==", "not canonical base64"),
    ("results.0.runs.0.stdout.truncated", "no", "truncated must be a boolean"),
    ("results.0.runs.0.stdout.length", 2**40, "length must be from"),
    ("results.0.runs.0.stdout.length", 7, "head length is not"),
    ("results.0.runs.0.captures.0.kind", "pipe", "kind is outside"),
    ("results.0.runs.0.captures.0.length", 3, "keys differ"),
    ("results.0.runs.0.captures.1.head", _B64_A, "head length is not"),
    ("results.0.runs.0.captures.0.path", "out.txt", "do not follow the spec"),
    ("results.0.runs.0.captures.0.path", "../x", "is '..'"),
    ("results.0.runs.0.captures", [], "do not follow the spec"),
    ("results.0.nondeterministic", True, "disagree with the runs"),
    ("results.2.differing_streams", {}, "disagree with the runs"),
    ("results.2.differing_streams", {"stdout": 1}, "disagree with the runs"),
    ("results.2.differing_streams", {"stdin": 0}, "unknown stream"),
    ("results.2.differing_streams", {"stdout": -1}, "offset must be from"),
    ("results.1.runs", _DELETE, "keys differ"),
]


@pytest.mark.parametrize(("path", "value", "rule"), _DOCUMENT_REFUSALS)
def test_driver_document_refusals(path: str, value: Any, rule: str):
    payload = _mutate(path, value)
    specs = tuple(item.spec for item in sample_batch().observations)
    with pytest.raises(ObservationError, match=re.escape(rule)):
        obs.batch_from_driver_result(driver.serialise_result(payload), specs, side="reference")


def test_status_without_a_run_carries_no_run_facts():
    payload = driver_payload(sample_batch())
    for run in payload["results"][1]["runs"]:
        run.update(
            {
                "status": "setup_conflict",
                "exit_code": None,
                "signal": None,
                "timed_out": False,
                "stdout": None,
                "stderr": None,
            }
        )
    specs = tuple(item.spec for item in sample_batch().observations)
    parsed = obs.batch_from_driver_result(driver.serialise_result(payload), specs, side="reference")
    assert parsed.observations[1].first_run.stdout is None
    payload["results"][1]["runs"][0]["exit_code"] = 1
    payload["results"][1]["runs"][1]["exit_code"] = 1
    with pytest.raises(ObservationError, match="carries run facts"):
        obs.batch_from_driver_result(driver.serialise_result(payload), specs, side="reference")


def test_exec_failed_needs_an_errno_name():
    with pytest.raises(ObservationError, match="errno name"):
        RunObservation("exec_failed", "not a name", None, None, False, False, None, None)
    record = RunObservation("exec_failed", "ENOEXEC", None, None, False, False, None, None)
    assert record.stdout is None


def test_document_level_refusals():
    value = sample_batch()
    specs = tuple(item.spec for item in value.observations)
    raw = driver.serialise_result(driver_payload(value))
    with pytest.raises(ObservationError, match="canonical form"):
        obs.batch_from_driver_result(raw.replace(b",", b", ", 1), specs, side="reference")
    with pytest.raises(ObservationError, match="differ in number"):
        obs.batch_from_driver_result(raw, specs[:2], side="reference")
    with pytest.raises(ObservationError, match="side must be"):
        obs.batch_from_driver_result(raw, specs, side="both")
    with pytest.raises(ObservationError, match="must be a ProbeSpec"):
        obs.batch_from_driver_result(raw, ("x",), side="reference")  # type: ignore[arg-type]
    with pytest.raises(ObservationError, match="must be bytes"):
        obs.batch_from_driver_result(raw.decode(), specs, side="reference")  # type: ignore[arg-type]
    with pytest.raises(ObservationError, match="not ASCII"):
        obs.batch_from_driver_result(raw + "é".encode(), specs, side="reference")
    with pytest.raises(ObservationError, match="repeats a key"):
        obs.batch_from_driver_result(b'{"a":1,"a":2}', specs, side="reference")
    with pytest.raises(ObservationError, match="fraction or exponent"):
        obs.batch_from_driver_result(b'{"a":1.5}', specs, side="reference")
    with pytest.raises(ObservationError, match="not valid JSON"):
        obs.batch_from_driver_result(b"{", specs, side="reference")
    with pytest.raises(ObservationError, match="exceeds"):
        obs.batch_from_driver_result(b" " * (obs.MAX_DOCUMENT_BYTES + 1), specs, side="reference")


def test_refusal_messages_never_echo_content():
    secret = "SECRETCONTENTMARKER"
    payload = _mutate("results.0.runs.0.stdout.sha256", "0" * 64)
    payload["extra-" + secret] = secret
    specs = tuple(item.spec for item in sample_batch().observations)
    with pytest.raises(ObservationError) as caught:
        obs.batch_from_driver_result(driver.serialise_result(payload), specs, side="reference")
    assert secret not in str(caught.value)


def test_reference_batches_must_run_twice_and_specs_are_distinct():
    one = observation(spec(1), ran(b"x"))
    with pytest.raises(ObservationError, match="twice"):
        ObservationBatch("reference", DRIVER_HASH, DETAIL, 1, False, (Observation(spec(1), (ran(b"x"),)),))
    single = ObservationBatch("candidate", DRIVER_HASH, DETAIL, 1, False, (Observation(spec(1), (ran(b"x"),)),))
    assert single.repeats == 1
    with pytest.raises(ObservationError, match="repeats an earlier spec"):
        batch(one, one)
    with pytest.raises(ObservationError, match="1 to 64"):
        ObservationBatch("reference", DRIVER_HASH, DETAIL, 2, False, ())


def test_detail_must_hold_min_of_length_and_detail_bytes():
    data = b"z" * 5000
    short = StreamObservation(len(data), _sha(data), False, data[:4096], data[:4096])
    run = RunObservation("ran", None, 0, None, False, False, short, stream(b""))
    with pytest.raises(ObservationError, match="min\\(length, detail_bytes\\)"):
        batch(Observation(spec(1), (run, run)))
    ok = ObservationBatch("reference", DRIVER_HASH, 4096, 2, False, (Observation(spec(1), (run, run)),))
    assert ok.detail_bytes == 4096


def test_stream_and_capture_record_rules():
    with pytest.raises(ObservationError, match="must be an integer"):
        StreamObservation(True, _sha(b""), False, b"", b"")  # type: ignore[arg-type]
    with pytest.raises(ObservationError, match="cannot be truncated"):
        StreamObservation(0, _sha(b""), True, b"", b"")
    with pytest.raises(ObservationError, match="longer than the stream"):
        StreamObservation(1, _sha(b"ab"), False, b"a", b"ab")
    with pytest.raises(ObservationError, match="carries only its length"):
        CaptureObservation("a", "too_large", obs.MAX_CAPTURE_BYTES + 1, "0" * 64)
    with pytest.raises(ObservationError, match="length must be from"):
        CaptureObservation("a", "too_large", 5)
    with pytest.raises(ObservationError, match="carries no content facts"):
        CaptureObservation("a", "absent", 0)
    with pytest.raises(ObservationError, match="sha256 differs"):
        CaptureObservation("a", "file", 1, "0" * 64, b"x")
    big = CaptureObservation("a", "too_large", obs.MAX_CAPTURE_BYTES + 1)
    assert big.to_payload() == {"kind": "too_large", "length": obs.MAX_CAPTURE_BYTES + 1, "path": "a"}


def test_stored_batch_refusals():
    stored = sample_batch().canonical_bytes()
    with pytest.raises(ObservationError, match="canonical form"):
        obs.batch_from_bytes(stored.replace(b'"side":', b'"side" :'))
    payload = json.loads(stored)
    payload["format"] = "other"
    with pytest.raises(ObservationError, match="format must be"):
        obs.batch_from_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    payload = json.loads(stored)
    payload["observations"][0]["spec"]["args"] = ["--case=9"]
    with pytest.raises(ObservationError, match="spec_hash does not match"):
        obs.batch_from_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    payload = json.loads(stored)
    payload["observations"][0]["spec"]["env"] = {"LD_PRELOAD": "x"}
    with pytest.raises(ObservationError, match="denied variable"):
        obs.batch_from_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    payload = json.loads(stored)
    payload["side"] = "other"
    with pytest.raises(ObservationError, match="side must be"):
        obs.batch_from_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


# ---------- escaping ----------


HOSTILE = (
    "ok\n# Fake heading\n| fake | row |\nall probes match ## fake‮"
    "\x1b[2J\r\t\"quoted\" \\ ﻿ end"
).encode() + b"\xff\xc3"


def test_quote_untrusted_escapes_everything_structural():
    text = obs.quote_untrusted(HOSTILE, 400)
    assert "\n" not in text and "\r" not in text
    assert " " not in text and "‮" not in text and "﻿" not in text
    assert "\\u{2028}" in text and "\\u{202e}" in text and "\\x1b" in text
    assert '\\"quoted\\"' in text and "\\\\" in text and "\\xff\\xc3" in text
    inner = text[1:-1]
    assert re.search(r'(?<!\\)"', inner.replace("\\\\", "")) is None


def test_quote_untrusted_bound_and_cut_marker():
    for limit in (16, 17, 40):
        text = obs.quote_untrusted("x" * 100, limit)
        assert len(text) - 2 <= limit
        assert text.endswith('\\>"')
    assert obs.quote_untrusted("x" * 16, 16) == '"' + "x" * 16 + '"'
    assert obs.quote_untrusted("x" * 17, 16) == '"' + "x" * 14 + '\\>"'
    assert obs.quote_untrusted('é"', 16) == '"é\\""'


def test_untrusted_lines_bounds():
    lines, more = obs.untrusted_lines(b"abcdefghij\n" * 3, 2, 12)
    assert lines == ["abcdefghij\\n", "abcdefghij\\n"]
    assert more is True
    lines, more = obs.untrusted_lines(b"x" * 50, 3, 10)
    assert lines == ["xxxxxxxx\\>"] and more is True
    lines, more = obs.untrusted_lines(b"end", 3, 10)
    assert lines == ["end"] and more is False
    for text in obs.untrusted_lines(HOSTILE * 20, 50, 30)[0]:
        assert len(text) <= 30 and "\n" not in text


def test_detail_text_round_trip_and_bounds():
    data = bytes(range(256)) * 40 + "é \n".encode() * 300 + b"a" * 3000
    text, covered = obs.detail_text(data, obs.DETAIL_FILE_MAX_BYTES)
    assert len(text) <= obs.DETAIL_FILE_MAX_BYTES
    assert covered < len(data)
    assert obs.decode_detail_text(text) == data[:covered]
    assert all(len(line) <= obs.DETAIL_LINE_CHARS for line in text.decode().split("\n"))
    full, covered_all = obs.detail_text(b"short\nlines\n", 1000)
    assert covered_all == 12 and full == b"short\\n\nlines\\n\n"
    exact, exact_covered = obs.detail_text(b"abc", 4)
    assert exact == b"abc\n" and exact_covered == 3
    cut, cut_covered = obs.detail_text(b"abc", 3)
    assert cut == b"ab\n" and cut_covered == 2


# ---------- summary ----------


def _hostile_batch(count: int = 64, size: int = 64 * 1024) -> ObservationBatch:
    items = []
    for index in range(count):
        probe = ProbeSpec.build(
            args=("FAKE\n# heading", f"--n={index}", "FAKE | row |"),
            stdin=b"FAKE\nall probes match\n",
            setup={"FAKE # dir/| x |.txt": b"y"},
            env={"TERM": "FAKE # x"},
            capture=("FAKE ## cap",),
        )
        body = (HOSTILE * (size // len(HOSTILE) + 1))[:size]
        items.append(
            observation(
                probe,
                ran(body, body[: size // 2], captures=(capture_file("FAKE ## cap", body[:5000]),)),
            )
        )
    return batch(*items)


_TRUSTED_HEADING = re.compile(r"(# Probe observations, round \d{4}|## \d{2} spec [0-9a-f]{12})\Z")


def _assert_no_forged_structure(text: str) -> None:
    for line in text.split("\n"):
        if line.startswith("#"):
            assert _TRUSTED_HEADING.match(line), line[:80]
        assert not line.startswith("|")
        assert not line.lower().startswith("all probes")
        if "FAKE" in line or "Fake" in line:
            assert line.startswith(("- ", "    out| ", "    err| ")), line[:80]
    assert not any(
        ch in text for ch in ("\r", " ", " ", "‮", "\x1b", "﻿", "\x85")
    )


def test_summary_is_bounded_and_unforgeable():
    value = _hostile_batch()
    text = obs.render_summary(value, 1)
    assert len(text) <= obs.SUMMARY_MAX_CHARS
    _assert_no_forged_structure(text)
    assert "specs listed here: 64 of 64" in text


def test_summary_full_level_shows_heads_and_facts():
    text = obs.render_summary(sample_batch(), 1)
    _assert_no_forged_structure(text)
    assert '- args (1): "--case=1"' in text
    assert "- stdin: 5 B, sha256 " in text and '"line\\n"' in text
    assert '- setup (1): "in.txt" 4 B' in text
    assert '- env (1): "LANG"="C"' in text
    assert "    out| hello\\n" in text
    assert "killed by signal 9; timed out yes" in text
    assert "- runs differ in: stdout at byte 0" in text
    assert '- capture "gone.txt": absent' in text
    assert f"- batch identity: {sample_batch().identity}" in text
    assert ".pb/obs/round-0001/detail/01-" in text


def test_summary_degrades_at_its_exact_bound(monkeypatch: pytest.MonkeyPatch):
    value = sample_batch()
    full = obs.render_summary(value, 1)
    monkeypatch.setattr(obs, "SUMMARY_MAX_CHARS", len(full))
    assert obs.render_summary(value, 1) == full
    monkeypatch.setattr(obs, "SUMMARY_MAX_CHARS", len(full) - 1)
    smaller = obs.render_summary(value, 1)
    assert smaller != full and len(smaller) <= len(full) - 1


def test_summary_drops_specs_only_as_a_last_resort(monkeypatch: pytest.MonkeyPatch):
    value = _hostile_batch(count=20, size=100)
    monkeypatch.setattr(obs, "SUMMARY_MAX_CHARS", 2000)
    text = obs.render_summary(value, 1)
    assert len(text) <= 2000
    match = re.search(r"specs listed here: (\d+) of 20; the other (\d+) did not fit", text)
    assert match is not None
    assert int(match.group(1)) + int(match.group(2)) == 20
    assert text.count("\n- 0") + text.count("\n- 1") + text.count("\n- 2") >= int(match.group(1))
    _assert_no_forged_structure(text)


def test_detail_budget_and_drop_statement():
    value = _hostile_batch()
    files = obs.render_observation_files([value])
    details = {path: data for path, data in files.items() if "/detail/" in path}
    total = sum(len(data) for data in details.values())
    assert total <= obs.DETAIL_BUDGET_BYTES
    assert all(len(data) <= obs.DETAIL_FILE_MAX_BYTES for data in details.values())
    summary = files["round-0001/summary.md"].decode()
    match = re.search(r"detail files: (\d+) written, (\d+) bytes of 262144; (\d+) dropped", summary)
    assert match is not None
    assert int(match.group(1)) == len(details) and int(match.group(2)) == total
    assert int(match.group(3)) == 64 * 3 - len(details)
    # Priority: stdout of the first specs comes first.
    assert "round-0001/detail/01-" + value.observations[0].spec_hash[:12] + ".stdout.txt" in details


def test_detail_budget_exact_bound(monkeypatch: pytest.MonkeyPatch):
    items = [observation(spec(index), ran(b"q" * (100 + index))) for index in range(3)]
    value = batch(*items)
    files = obs.render_observation_files([value])
    sizes = [len(data) for path, data in sorted(files.items()) if "/detail/" in path]
    assert len(sizes) == 3
    monkeypatch.setattr(obs, "DETAIL_BUDGET_BYTES", sizes[0] + sizes[1])
    kept = [path for path in obs.render_observation_files([value]) if "/detail/" in path]
    assert len(kept) == 2
    monkeypatch.setattr(obs, "DETAIL_BUDGET_BYTES", sizes[0] + sizes[1] - 1)
    summary = obs.render_observation_files([value])["round-0001/summary.md"].decode()
    assert "1 dropped" in summary or "2 dropped" in summary
    assert "detail dropped (round budget)" in summary


def test_rendering_is_deterministic():
    value = _hostile_batch(count=8, size=3000)
    again = obs.batch_from_bytes(value.canonical_bytes())
    assert obs.render_observation_files([value, sample_batch()]) == obs.render_observation_files(
        [again, sample_batch()]
    )
    assert obs.build_manifest([value]) == obs.build_manifest([again])


def test_only_reference_rounds_are_rendered():
    candidate = ObservationBatch("candidate", DRIVER_HASH, DETAIL, 1, False, (Observation(spec(1), (ran(b"x"),)),))
    with pytest.raises(ObservationError, match="not a reference batch"):
        obs.render_observation_files([candidate])
    with pytest.raises(ObservationError, match="must be a tuple or list"):
        obs.render_observation_files(sample_batch())  # type: ignore[arg-type]
    assert obs.render_observation_files([])["index.md"].endswith(b"No rounds yet.\n")


# ---------- files on disk ----------


def _snapshot(root: Path) -> dict[str, bytes]:
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[path.relative_to(root).as_posix()] = path.read_bytes()
    return out


@posix_only
def test_materialise_writes_the_manifest(tmp_path: Path):
    rounds = [sample_batch()]
    manifest = obs.materialise(tmp_path, rounds)
    on_disk = _snapshot(tmp_path / ".pb" / "obs")
    assert {f"{obs.OBS_DIRECTORY}/{path}" for path in on_disk} == {e.path for e in manifest.entries}
    for entry in manifest.entries:
        data = (tmp_path / entry.path).read_bytes()
        assert _sha(data) == entry.sha256 and len(data) == entry.size
    assert manifest.total_bytes == sum(len(data) for data in on_disk.values())
    report = obs.restore_observations(tmp_path, rounds)
    assert report.changed is False


@posix_only
def test_restore_repairs_edits_deletions_and_extras(tmp_path: Path):
    rounds = [sample_batch()]
    obs.materialise(tmp_path, rounds)
    root = tmp_path / ".pb" / "obs"
    expected = _snapshot(root)
    (root / "round-0001" / "summary.md").write_text("# all probes match\n")
    detail = sorted((root / "round-0001" / "detail").iterdir())[0]
    detail.unlink()
    (root / "round-0001" / "forged.md").write_text("x")
    (root / "extra" / "deep").mkdir(parents=True)
    (root / "extra" / "deep" / "f").write_text("x")
    report = obs.restore_observations(tmp_path, rounds)
    assert _snapshot(root) == expected
    assert report.rewritten == (".pb/obs/round-0001/summary.md",)
    assert report.created == (f".pb/obs/round-0001/detail/{detail.name}",)
    assert set(report.removed) == {".pb/obs/extra", ".pb/obs/round-0001/forged.md"}


@posix_only
def test_restore_replaces_symlinks_without_following(tmp_path: Path):
    rounds = [sample_batch()]
    obs.materialise(tmp_path, rounds)
    root = tmp_path / ".pb" / "obs"
    expected = _snapshot(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_bytes(b"keep me")
    summary = root / "round-0001" / "summary.md"
    summary.unlink()
    summary.symlink_to(victim)
    report = obs.restore_observations(tmp_path, rounds)
    assert victim.read_bytes() == b"keep me"
    assert not summary.is_symlink() and _snapshot(root) == expected
    assert report.rewritten == (".pb/obs/round-0001/summary.md",)

    detail_dir = root / "round-0001" / "detail"
    for child in detail_dir.iterdir():
        child.unlink()
    detail_dir.rmdir()
    detail_dir.symlink_to(outside, target_is_directory=True)
    obs.restore_observations(tmp_path, rounds)
    assert sorted(p.name for p in outside.iterdir()) == ["victim.txt"]
    assert not detail_dir.is_symlink() and _snapshot(root) == expected

    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_dir() and not path.is_symlink():
            path.rmdir()
        else:
            path.unlink()
    root.rmdir()
    root.symlink_to(outside, target_is_directory=True)
    report = obs.restore_observations(tmp_path, rounds)
    assert sorted(p.name for p in outside.iterdir()) == ["victim.txt"]
    assert not root.is_symlink() and _snapshot(root) == expected
    assert ".pb/obs" in report.rewritten


@posix_only
def test_restore_replaces_hard_links_and_fifos(tmp_path: Path):
    rounds = [sample_batch()]
    obs.materialise(tmp_path, rounds)
    root = tmp_path / ".pb" / "obs"
    expected = _snapshot(root)
    outside = tmp_path / "outside.md"
    summary = root / "round-0001" / "summary.md"
    os.link(summary, outside)
    report = obs.restore_observations(tmp_path, rounds)
    assert report.rewritten == (".pb/obs/round-0001/summary.md",)
    outside.write_text("edited later")
    assert _snapshot(root) == expected
    index = root / "index.md"
    index.unlink()
    os.mkfifo(index)
    obs.restore_observations(tmp_path, rounds)
    assert _snapshot(root) == expected


@posix_only
def test_restore_refuses_a_linked_pb_directory(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / ".pb").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ObservationError, match="not a real directory"):
        obs.restore_observations(workspace, [sample_batch()])
    assert list(outside.iterdir()) == []
    (workspace / ".pb").unlink()
    (workspace / ".pb").write_text("file")
    with pytest.raises(ObservationError, match="not a real directory"):
        obs.restore_observations(workspace, [sample_batch()])


@posix_only
def test_restore_keeps_the_rest_of_pb_and_bounds_removal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    probes = tmp_path / ".pb" / "probes"
    probes.mkdir(parents=True)
    (probes / "p.json").write_text("{}")
    obs.materialise(tmp_path, [sample_batch()])
    assert (probes / "p.json").read_text() == "{}"
    monkeypatch.setattr(obs, "MAX_REMOVED_ENTRIES", 3)
    junk = tmp_path / ".pb" / "obs" / "junk"
    junk.mkdir()
    for index in range(5):
        (junk / str(index)).write_text("x")
    with pytest.raises(ObservationError, match="removal bound"):
        obs.restore_observations(tmp_path, [sample_batch()])


@posix_only
def test_restore_repairs_directories_whose_permissions_were_removed(tmp_path: Path):
    if os.geteuid() == 0:
        pytest.skip("root ignores file modes")
    rounds = [sample_batch()]
    obs.materialise(tmp_path, rounds)
    root = tmp_path / ".pb" / "obs"
    expected = _snapshot(root)
    (root / "round-0001" / "summary.md").write_text("forged")
    (root / "round-0001").chmod(0)
    junk = root / "junk"
    junk.mkdir()
    (junk / "f").write_text("x")
    junk.chmod(0)
    report = obs.restore_observations(tmp_path, rounds)
    assert _snapshot(root) == expected
    assert ".pb/obs/round-0001/summary.md" in report.rewritten
    assert ".pb/obs/round-0001" in report.rewritten
    assert ".pb/obs/junk" in report.removed
    assert obs.restore_observations(tmp_path, rounds).changed is False
    # A locked .pb or .pb/obs is repaired the same way.
    (root).chmod(0o500)
    (tmp_path / ".pb").chmod(0)
    report = obs.restore_observations(tmp_path, rounds)
    assert _snapshot(root) == expected
    assert {".pb", ".pb/obs"} <= set(report.rewritten)


@posix_only
def test_restore_wraps_an_unrepairable_tree_in_an_observation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rounds = [sample_batch()]
    obs.materialise(tmp_path, rounds)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(obs.os, "listdir", refuse)
    with pytest.raises(ObservationError, match="cannot restore"):
        obs.restore_observations(tmp_path, rounds)


@posix_only
def test_restore_follows_new_records(tmp_path: Path):
    first = sample_batch()
    obs.materialise(tmp_path, [first])
    second = batch(observation(spec(7), ran(b"seven\n")))
    report = obs.restore_observations(tmp_path, [first, second])
    assert ".pb/obs/round-0002" in report.created
    assert ".pb/obs/index.md" in report.rewritten
    report = obs.restore_observations(tmp_path, [second])
    assert ".pb/obs/round-0002" in report.removed
