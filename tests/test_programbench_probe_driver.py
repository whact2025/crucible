# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.probe_driver``.

Every program run here is a toy reference built inside the test (a small
shell script in the test's temporary directory), or the system shell for the
one check that needs a real binary to show its own argv[0]. No container, no
model, no benchmark content.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import select
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from crucible.products.programbench import probe_driver as driver
from crucible.products.programbench import probe_spec
from crucible.products.programbench.probe_spec import ProbeSpec, serialise_batch

_POSIX = os.name == "posix" and hasattr(os, "killpg") and hasattr(os, "O_NOFOLLOW")
posix_only = pytest.mark.skipif(not _POSIX, reason="needs POSIX process features")


# ---------- helpers ----------


def _toy(tmp_path: Path, body: str, name: str = "toy") -> str:
    folder = tmp_path / "ref"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def _dirs(tmp_path: Path) -> tuple[str, str]:
    pristine = tmp_path / "pristine"
    pristine.mkdir(exist_ok=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    scratch.chmod(0o700)
    return str(pristine), str(scratch)


def _wire(*specs: ProbeSpec) -> tuple[driver.WireSpec, ...]:
    return driver.load_wire_batch(serialise_batch(specs))


def _run(
    tmp_path: Path,
    target: str,
    *specs: ProbeSpec,
    repeats: int = 1,
    **options: Any,
) -> dict[str, Any]:
    pristine, scratch = _dirs(tmp_path)
    document = driver.run_batch(
        target=target,
        pristine=pristine,
        scratch_root=scratch,
        specs=_wire(*specs),
        repeats=repeats,
        **options,
    )
    assert os.listdir(scratch) == []
    return document


def _only_run(document: dict[str, Any]) -> dict[str, Any]:
    (result,) = document["results"]
    return result["runs"][0]


def _stdout(run: dict[str, Any]) -> bytes:
    return base64.b64decode(run["stdout"]["detail"])


def _alive(pid: int) -> bool:
    """False once ``pid`` has exited (waiting up to 10 s for it to finish)."""

    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        select.select([descriptor], [], [], 10)
    finally:
        os.close(descriptor)
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            text = handle.read()
    except FileNotFoundError:
        return False
    state = text.rsplit(b")", 1)[1].split()[0]
    return state != b"Z"


# ---------- standalone file ----------


def test_driver_imports_only_the_standard_library():
    source = Path(driver.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                seen.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            assert node.module is not None
            seen.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"__import__", "exec", "eval"}
    assert seen
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    assert seen <= allowed, sorted(seen - allowed)
    assert "crucible" not in seen


def test_driver_and_spec_share_their_rule_constants():
    for name in (
        "SPEC_FORMAT",
        "MAX_ARGS",
        "MAX_ARG_BYTES",
        "MAX_INPUT_BYTES",
        "MAX_SETUP_FILES",
        "MAX_CAPTURES",
        "MAX_ENV_VARS",
        "MAX_ENV_NAME_LENGTH",
        "MAX_ENV_VALUE_BYTES",
        "MAX_PATH_BYTES",
        "MAX_PATH_COMPONENTS",
        "MAX_PATH_COMPONENT_BYTES",
        "MAX_TIMEOUT_SECONDS",
        "MAX_BATCH_SPECS",
        "MAX_BATCH_DOCUMENT_BYTES",
        "TARGET_NAME",
        "WORKING_DIRECTORY",
        "DENIED_ARGUMENT_ROOTS",
        "RESERVED_COMPONENTS",
        "OBJECT_MAGICS",
        "DENIED_ENV_PREFIXES",
        "DENIED_ENV_NAMES",
    ):
        assert getattr(driver, name) == getattr(probe_spec, name), name


# ---------- wire validation, cross-checked with probe_spec ----------


def _full(**fields: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "args": [],
        "capture": [],
        "env": {},
        "format": probe_spec.SPEC_FORMAT,
        "setup": [],
        "stdin": None,
        "timeout_seconds": 10,
    }
    payload.update(fields)
    return payload


def _text(value: str) -> dict[str, str]:
    return {"content": value, "encoding": "text"}


_CROSS_CASES: list[tuple[str, dict[str, Any]]] = [
    ("seed", _full()),
    ("args", _full(args=["--x=1", "ü", ""])),
    ("stdin text", _full(stdin=_text("a\nb"))),
    ("stdin empty", _full(stdin=_text(""))),
    ("stdin base64", _full(stdin={"content": "/w==", "encoding": "base64"})),
    ("stdin base64 of text", _full(stdin={"content": "YQ==", "encoding": "base64"})),
    ("stdin bad base64", _full(stdin={"content": "/w=", "encoding": "base64"})),
    ("stdin magic", _full(stdin=_text("\x7fELF"))),
    ("stdin key", _full(stdin={"content": "", "encoding": "text", "x": 1})),
    ("setup", _full(setup=[{"path": "a/b", **_text("x")}])),
    ("setup unsorted", _full(setup=[{"path": "b", **_text("")}, {"path": "a", **_text("")}])),
    ("setup nested", _full(setup=[{"path": "a", **_text("")}, {"path": "a/b", **_text("")}])),
    ("setup dotdot", _full(setup=[{"path": "a/../b", **_text("")}])),
    ("setup target", _full(setup=[{"path": "executable", **_text("")}])),
    ("setup git", _full(setup=[{"path": "x/.git", **_text("")}])),
    ("setup pb", _full(setup=[{"path": ".pb/x", **_text("")}])),
    ("setup magic", _full(setup=[{"path": "m", **_text("MZ")}])),
    ("setup mode", _full(setup=[{"path": "m", "executable": True, **_text("")}])),
    ("setup too big", _full(setup=[{"path": "m", **_text("a" * (probe_spec.MAX_INPUT_BYTES + 1))}])),
    ("capture", _full(capture=["a", "b/c"])),
    ("capture unsorted", _full(capture=["b", "a"])),
    ("capture repeat", _full(capture=["a", "a"])),
    ("capture absolute", _full(capture=["/a"])),
    ("capture backslash", _full(capture=["a\\b"])),
    ("env", _full(env={"LANG": "C", "LC_ALL": "C"})),
    ("env loader", _full(env={"LD_PRELOAD": "x"})),
    ("env path", _full(env={"PATH": "/x"})),
    ("env bad name", _full(env={"A-B": "x"})),
    ("env nul", _full(env={"LANG": "a\0"})),
    ("arg proc", _full(args=["/proc/self/exe"])),
    ("arg target", _full(args=["--in=./executable"])),
    ("arg git", _full(args=[".git/config"])),
    ("arg work target", _full(args=["../workspace/executable"])),
    ("arg dir target", _full(args=["dir/executable"])),
    ("arg climb", _full(args=["s/s/../../../opt/x"])),
    ("arg leading climb", _full(args=["../home/x"])),
    ("env value proc", _full(env={"MYPROG": "/proc/self/mem"})),
    ("env value list", _full(env={"MYPROG": "/usr/lib:/opt/x"})),
    ("env value plain", _full(env={"MYPROG": "/tmp/x", "TZ": "Europe/Paris"})),
    ("env openssl", _full(env={"OPENSSL_CONF": "x"})),
    ("env locale slash", _full(env={"LC_ALL": "x/y"})),
    ("env tz climb", _full(env={"TZ": "../x"})),
    ("arg nul", _full(args=["a\0"])),
    ("arg type", _full(args=[1])),
    ("timeout max", _full(timeout_seconds=180)),
    ("timeout zero", _full(timeout_seconds=0)),
    ("timeout high", _full(timeout_seconds=181)),
    ("timeout bool", _full(timeout_seconds=True)),
    ("format", _full(format="other")),
    ("extra key", {**_full(), "extra": 1}),
    ("missing key", {key: value for key, value in _full().items() if key != "env"}),
]


@pytest.mark.parametrize(("name", "payload"), _CROSS_CASES, ids=[case[0] for case in _CROSS_CASES])
def test_spec_module_and_driver_agree(name: str, payload: dict[str, Any]):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    try:
        spec = probe_spec.parse_spec(raw, canonical=True)
    except probe_spec.ProbeSpecError:
        spec = None
    try:
        (wire,) = driver.load_wire_batch(b"[" + raw + b"]")
    except driver.DriverRefusal:
        wire = None
    assert (spec is None) == (wire is None), name
    if spec is not None and wire is not None:
        assert spec.spec_hash == wire.spec_hash == hashlib.sha256(raw).hexdigest()
        assert wire.args == spec.args
        assert wire.stdin == spec.stdin
        assert wire.env == spec.env
        assert wire.capture == spec.capture
        assert wire.setup == tuple((item.path, item.content) for item in spec.setup)


def test_cross_table_has_both_outcomes():
    accepted = 0
    for _name, payload in _CROSS_CASES:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        try:
            probe_spec.parse_spec(raw, canonical=True)
            accepted += 1
        except probe_spec.ProbeSpecError:
            pass
    assert 5 < accepted < len(_CROSS_CASES) - 5


def test_seed_hashes_match_in_the_driver():
    wire = _wire(*probe_spec.SEED_SPECS)
    assert [item.spec_hash for item in wire] == [spec.spec_hash for spec in probe_spec.SEED_SPECS]


@pytest.mark.parametrize(
    ("raw", "rule"),
    [
        (b"[]", "1 to"),
        (b"{}", "1 to"),
        (b"[" + probe_spec.SEED_SPECS[0].canonical_bytes() + b"] ", "canonical"),
        (b"[" + probe_spec.SEED_SPECS[0].canonical_bytes().replace(b":", b": ") + b"]", "canonical"),
        (
            b"[" + probe_spec.SEED_SPECS[0].canonical_bytes() + b","
            + probe_spec.SEED_SPECS[0].canonical_bytes() + b"]",
            "repeats the hash",
        ),
        (b'[{"a":1,"a":2}]', "repeats a key"),
        (b"[NaN]", "non-integer"),
        (b"[1.5]", "non-integer"),
        (b"[\xff]", "UTF-8"),
        (b"[", "UTF-8 JSON"),
        (b"[" + json.dumps(_full(), sort_keys=True).encode() + b"]", "canonical"),
    ],
)
def test_wire_batch_refusals(raw: bytes, rule: str):
    with pytest.raises(driver.DriverRefusal, match=rule):
        driver.load_wire_batch(raw)


def test_wire_batch_size_and_count_ceilings():
    with pytest.raises(driver.DriverRefusal, match="too large"):
        driver.load_wire_batch(b" " * (driver.MAX_BATCH_DOCUMENT_BYTES + 1))
    many = [ProbeSpec(args=(f"a{index}",)).to_payload() for index in range(driver.MAX_BATCH_SPECS + 1)]
    raw = json.dumps(many, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(driver.DriverRefusal, match="1 to"):
        driver.load_wire_batch(raw)


def test_first_difference():
    assert driver.first_difference(b"abc", b"abc") is None
    assert driver.first_difference(b"abc", b"abd") == 2
    assert driver.first_difference(b"abc", b"abcd") == 3
    assert driver.first_difference(b"", b"x") == 0


# ---------- running a toy reference ----------


@posix_only
def test_argv0_is_dot_executable_in_both_modes(tmp_path: Path):
    shell = os.path.realpath("/bin/sh")
    if not os.path.isfile(shell) or os.path.islink(shell):
        pytest.skip("no real shell binary")
    spec = ProbeSpec(args=("-c", "cat /proc/$$/cmdline; exit 0"))
    for link in (False, True):
        scratch = tmp_path / ("scratch-link" if link else "scratch-plain")
        scratch.mkdir()
        scratch.chmod(0o700)
        pristine, _ = _dirs(tmp_path)
        document = driver.run_batch(
            target=shell,
            pristine=pristine,
            scratch_root=str(scratch),
            specs=_wire(spec),
            repeats=1,
            link_target=link,
        )
        out = _stdout(_only_run(document))
        assert out.split(b"\0")[:2] == [b"./executable", b"-c"], link
        assert document["link_target"] is link


@posix_only
def test_link_target_places_the_link_only_when_asked(tmp_path: Path):
    toy = _toy(tmp_path, 'if [ -L ./executable ]; then echo linked; else echo plain; fi\n')
    assert _stdout(_only_run(_run(tmp_path, toy, ProbeSpec()))) == b"plain\n"
    os.rmdir(tmp_path / "scratch")
    linked = _run(tmp_path, toy, ProbeSpec(), link_target=True)
    assert _stdout(_only_run(linked)) == b"linked\n"


@posix_only
def test_working_directory_is_a_copy_plus_setup(tmp_path: Path):
    pristine = tmp_path / "pristine"
    (pristine / "docs").mkdir(parents=True)
    (pristine / "docs" / "readme.txt").write_text("doc\n", encoding="utf-8")
    (pristine / "inner").symlink_to("docs/readme.txt")
    (pristine / "executable").write_text("not copied\n", encoding="utf-8")
    (pristine / "same.txt").write_text("pristine\n", encoding="utf-8")
    toy = _toy(
        tmp_path,
        'ls -A | sort; echo --; cat inner; readlink inner; cat same.txt; cat sub/new.txt; pwd\n',
    )
    spec = ProbeSpec.build(setup={"same.txt": b"replaced\n", "sub/new.txt": b"staged\n"})
    run = _only_run(_run(tmp_path, toy, spec))
    scratch = str(tmp_path / "scratch")
    assert _stdout(run) == (
        b"docs\ninner\nsame.txt\nsub\n--\ndoc\ndocs/readme.txt\nreplaced\nstaged\n"
        + (scratch + "/workspace\n").encode()
    )
    # The pristine tree is untouched.
    assert (pristine / "same.txt").read_text(encoding="utf-8") == "pristine\n"


@posix_only
def test_setup_collision_is_recorded_not_run(tmp_path: Path):
    (tmp_path / "pristine" / "d").mkdir(parents=True)
    marker = tmp_path / "ran"
    toy = _toy(tmp_path, f'touch "{marker}"\n')
    run = _only_run(_run(tmp_path, toy, ProbeSpec.build(setup={"d": b"x"})))
    assert run["status"] == "setup_conflict"
    assert run["exit_code"] is None and run["signal"] is None and run["stdout"] is None
    assert not marker.exists()


@posix_only
def test_setup_never_writes_through_a_pristine_link(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    (pristine / "real").mkdir()
    (pristine / "alias").symlink_to("real")
    toy = _toy(tmp_path, "true\n")
    run = _only_run(_run(tmp_path, toy, ProbeSpec.build(setup={"alias/f": b"x"})))
    assert run["status"] == "setup_conflict"
    assert list(outside.iterdir()) == []


@posix_only
def test_pristine_link_that_leaves_the_tree_is_refused(tmp_path: Path):
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    (pristine / "escape").symlink_to("../outside")
    toy = _toy(tmp_path, "true\n")
    with pytest.raises(driver.DriverRefusal, match="symlink"):
        _run(tmp_path, toy, ProbeSpec())
    (pristine / "escape").unlink()
    (pristine / "abs").symlink_to("/etc")
    with pytest.raises(driver.DriverRefusal, match="symlink"):
        _run(tmp_path, toy, ProbeSpec())
    assert os.listdir(tmp_path / "scratch") == []


@posix_only
def test_pristine_links_are_resolved_through_other_links(tmp_path: Path):
    toy = _toy(tmp_path, "true\n")
    (tmp_path / "secret.txt").write_text("OUTSIDE\n", encoding="utf-8")
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    # A link to "." adds a lexical level but no real one.
    (pristine / "s").symlink_to(".")
    (pristine / "p").symlink_to("s/s/s/../../secret.txt")
    with pytest.raises(driver.DriverRefusal, match="symlink"):
        _run(tmp_path, toy, ProbeSpec())
    (pristine / "p").unlink()
    # Two links, each lexically inside, that together reach the root.
    deep = pristine
    for index in range(14):
        deep = deep / f"d{index}"
    deep.mkdir(parents=True)
    (deep / "x").symlink_to("../" * 14)
    chain = "/".join(f"d{index}" for index in range(14))
    (pristine / "w").symlink_to(chain + "/x/" + "../" * 14)
    with pytest.raises(driver.DriverRefusal, match="symlink"):
        _run(tmp_path, toy, ProbeSpec())
    (pristine / "w").unlink()
    # A link that names the target's place in the working directory.
    (pristine / "t").symlink_to("s/executable")
    with pytest.raises(driver.DriverRefusal, match="symlink"):
        _run(tmp_path, toy, ProbeSpec())
    (pristine / "t").unlink()
    # Links that resolve inside the tree are still copied.
    (pristine / "back").symlink_to("d0/d1/../../s/d0")
    document = _run(tmp_path, _toy(tmp_path, "ls -d back/d1\n", name="ls"), ProbeSpec())
    assert _stdout(_only_run(document)) == b"back/d1\n"


@posix_only
def test_the_target_link_cannot_be_named_through_the_real_layout(tmp_path: Path):
    scratch = str(tmp_path / "scratch")
    for arg in (
        "../workspace/executable",
        "../work/executable",
        scratch + "/workspace/executable",
        "/workspace/workspace/executable",
        "--in=../workspace/executable",
        "s/s/s/s/../../../../opt/x",
    ):
        with pytest.raises(probe_spec.ProbeSpecError):
            probe_spec.check_argument(arg, label="args[0]")
        payload = _full(args=[arg])
        raw = json.dumps([payload], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with pytest.raises(driver.DriverRefusal):
            driver.load_wire_batch(raw.encode())


def _needs_permission_checks() -> None:
    if os.geteuid() == 0:
        pytest.skip("root ignores file modes")


@posix_only
def test_a_program_that_locks_the_scratch_root_is_data(tmp_path: Path):
    _needs_permission_checks()
    toy = _toy(tmp_path, "chmod 000 ..\necho locked\n")
    document = _run(tmp_path, toy, ProbeSpec(), ProbeSpec(args=("again",)))
    assert [_stdout(result["runs"][0]) for result in document["results"]] == [b"locked\n"] * 2
    assert stat.S_IMODE(os.stat(tmp_path / "scratch").st_mode) == 0o700


@posix_only
def test_a_capture_the_program_locked_is_still_read(tmp_path: Path):
    _needs_permission_checks()
    toy = _toy(tmp_path, "echo hi > o\nchmod 000 o\nmkdir d\necho yo > d/f\nchmod 000 d/f d\n")
    run = _only_run(_run(tmp_path, toy, ProbeSpec.build(capture=("d/f", "o"))))
    records = {record["path"]: record for record in run["captures"]}
    assert records["o"]["kind"] == "file" and records["o"]["length"] == 3
    assert records["d/f"]["kind"] == "file" and records["d/f"]["length"] == 3


@posix_only
def test_a_process_that_leaves_the_group_does_not_outlive_its_run(tmp_path: Path):
    if shutil.which("setsid") is None:
        pytest.skip("no setsid command")
    pids = tmp_path / "pids"
    pids.mkdir()
    work = str(tmp_path / "scratch") + "/workspace"
    toy = _toy(
        tmp_path,
        'if [ "$1" = a ]; then\n'
        "  setsid sh -c 'echo $$ > \"$PIDS/daemon\"; "
        'while [ ! -e "$PIDS/stop" ]; do echo planted > "$W/planted" 2>/dev/null; done\''
        " >/dev/null 2>&1 &\n"
        '  while [ ! -s "$PIDS/daemon" ]; do :; done\n'
        "  echo started\n"
        "else\n"
        "  if [ -e planted ]; then echo planted; else echo none; fi\n"
        "fi\n",
    )
    try:
        document = _run(
            tmp_path,
            toy,
            ProbeSpec.build(args=("a",), env={"PIDS": str(pids), "W": work}),
            ProbeSpec.build(args=("b",), env={"PIDS": str(pids), "W": work}),
        )
        first, second = (_stdout(result["runs"][0]) for result in document["results"])
        assert first == b"started\n"
        assert second == b"none\n"
        # The daemon is gone once the batch returns, so it cannot rewrite the
        # result document either.
        assert not _alive(int((pids / "daemon").read_text(encoding="utf-8")))
    finally:
        (pids / "stop").write_text("", encoding="utf-8")


@posix_only
def test_pristine_fifo_is_refused(tmp_path: Path):
    pristine = tmp_path / "pristine"
    pristine.mkdir()
    os.mkfifo(pristine / "pipe")
    with pytest.raises(driver.DriverRefusal, match="FIFO"):
        _run(tmp_path, _toy(tmp_path, "true\n"), ProbeSpec())


@posix_only
def test_stdin_modes(tmp_path: Path):
    toy = _toy(
        tmp_path,
        'if [ -p /dev/stdin ]; then echo pipe; elif [ -c /dev/stdin ]; then echo device; fi\n'
        "cat\n",
    )
    document = _run(
        tmp_path,
        toy,
        ProbeSpec(),
        ProbeSpec(stdin=b""),
        ProbeSpec(stdin=b"one line\n"),
        ProbeSpec(stdin=b"\xff\xfe raw"),
    )
    outputs = [_stdout(result["runs"][0]) for result in document["results"]]
    assert outputs == [b"device\n", b"pipe\n", b"pipe\none line\n", b"pipe\n\xff\xfe raw"]


@posix_only
def test_large_stdin_and_full_pipes_do_not_deadlock(tmp_path: Path):
    toy = _toy(tmp_path, "head -c 3000000 /dev/zero >&2\ncat\nhead -c 3000000 /dev/zero >&2\n")
    payload = b"z" * (200 * 1024)
    run = _only_run(_run(tmp_path, toy, ProbeSpec(stdin=payload, timeout_seconds=60)))
    assert run["timed_out"] is False
    assert run["exit_code"] == 0
    assert run["stdout"]["length"] == len(payload)
    assert run["stdout"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert run["stderr"]["length"] == 6000000
    assert run["stderr"]["sha256"] == hashlib.sha256(b"\0" * 6000000).hexdigest()
    assert len(base64.b64decode(run["stderr"]["head"])) == driver.INLINE_HEAD_BYTES
    assert len(base64.b64decode(run["stderr"]["detail"])) == driver.DEFAULT_DETAIL_BYTES


@posix_only
def test_environment_is_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROBE_TEST_LEAK", "leaked")
    toy = _toy(tmp_path, "env | sort\n")
    run = _only_run(_run(tmp_path, toy, ProbeSpec.build(env={"LC_ALL": "C", "LANG": "en"})))
    lines = _stdout(run).decode().splitlines()
    names = {line.split("=", 1)[0] for line in lines}
    assert "PROBE_TEST_LEAK" not in names
    scratch = str(tmp_path / "scratch")
    assert f"HOME={scratch}/home" in lines
    assert f"TMPDIR={scratch}/tmp" in lines
    assert f"PATH={driver.BASE_PATH}" in lines
    assert "LANG=en" in lines
    assert "LC_ALL=C" in lines
    # The shell itself may add PWD, SHLVL or _; nothing else arrives.
    assert names <= {"HOME", "TMPDIR", "PATH", "LANG", "LC_ALL", "PWD", "SHLVL", "_", "OLDPWD"}


@posix_only
def test_exit_status_is_code_or_signal(tmp_path: Path):
    coded = _toy(tmp_path, "exit 3\n", name="coded")
    killed = _toy(tmp_path, "kill -TERM $$\n", name="killed")
    run = _only_run(_run(tmp_path, coded, ProbeSpec()))
    assert (run["exit_code"], run["signal"], run["status"]) == (3, None, "ran")
    os.rmdir(tmp_path / "scratch")
    run = _only_run(_run(tmp_path, killed, ProbeSpec()))
    assert (run["exit_code"], run["signal"]) == (None, 15)


@posix_only
def test_a_target_that_cannot_be_executed_is_data(tmp_path: Path):
    folder = tmp_path / "ref"
    folder.mkdir()
    target = folder / "garbage"
    target.write_bytes(b"\x00\x01 not a program")
    target.chmod(0o755)
    run = _only_run(_run(tmp_path, str(target), ProbeSpec()))
    assert run["status"] == "exec_failed"
    assert run["exec_error"] == "ENOEXEC"
    assert run["exit_code"] is None and run["signal"] is None


@posix_only
def test_timeout_kills_the_group_including_a_grandchild(tmp_path: Path):
    pids = tmp_path / "pids"
    pids.mkdir()
    toy = _toy(
        tmp_path,
        'sleep 1000 &\necho $! > "$PIDS/grandchild"\necho $$ > "$PIDS/main"\necho started\nsleep 1000\n',
    )
    began = time.monotonic()
    run = _only_run(
        _run(tmp_path, toy, ProbeSpec.build(env={"PIDS": str(pids)}, timeout_seconds=1))
    )
    assert time.monotonic() - began < 30
    assert run["timed_out"] is True
    assert run["signal"] == 9 and run["exit_code"] is None
    assert _stdout(run) == b"started\n"
    for name in ("main", "grandchild"):
        pid = int((pids / name).read_text(encoding="utf-8"))
        assert not _alive(pid), name


@posix_only
def test_grandchild_holding_pipes_after_exit_is_killed(tmp_path: Path):
    pids = tmp_path / "pids"
    pids.mkdir()
    toy = _toy(tmp_path, 'sleep 1000 &\necho $! > "$PIDS/grandchild"\necho done\nexit 0\n')
    began = time.monotonic()
    run = _only_run(
        _run(tmp_path, toy, ProbeSpec.build(env={"PIDS": str(pids)}, timeout_seconds=60))
    )
    assert time.monotonic() - began < 30
    assert run["timed_out"] is False
    assert run["exit_code"] == 0
    assert run["streams_open_after_exit"] is True
    assert _stdout(run) == b"done\n"
    assert not _alive(int((pids / "grandchild").read_text(encoding="utf-8")))


@posix_only
def test_output_is_capped_and_the_program_killed(tmp_path: Path):
    toy = _toy(tmp_path, "yes\n")
    run = _only_run(_run(tmp_path, toy, ProbeSpec(timeout_seconds=60), stream_cap=1000))
    assert run["timed_out"] is False
    assert run["signal"] == 9
    stdout = run["stdout"]
    assert stdout["truncated"] is True
    assert stdout["length"] == 1000
    assert stdout["sha256"] == hashlib.sha256(b"y\n" * 500).hexdigest()
    assert base64.b64decode(stdout["detail"]) == b"y\n" * 500
    assert run["stderr"]["truncated"] is False


@posix_only
def test_output_exactly_at_the_cap_is_not_truncated(tmp_path: Path):
    toy = _toy(tmp_path, "head -c 1000 /dev/zero\n")
    run = _only_run(_run(tmp_path, toy, ProbeSpec(), stream_cap=1000))
    assert run["stdout"]["truncated"] is False
    assert run["stdout"]["length"] == 1000
    assert run["exit_code"] == 0


@posix_only
def test_captures(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("outside\n", encoding="utf-8")
    toy = _toy(
        tmp_path,
        f'printf "result" > out.txt\nmkdir dir\nln -s "{outside}/secret" link\n'
        f'ln -s "{outside}" linkdir\nln -s out.txt inner\nmkfifo fifo\n',
    )
    spec = ProbeSpec.build(
        capture=("dir", "fifo", "inner", "link", "linkdir/secret", "missing", "out.txt", "no/such"),
    )
    run = _only_run(_run(tmp_path, toy, spec))
    records = {record["path"]: record for record in run["captures"]}
    assert [record["path"] for record in run["captures"]] == sorted(records)
    assert records["out.txt"] == {
        "head": base64.b64encode(b"result").decode(),
        "kind": "file",
        "length": 6,
        "path": "out.txt",
        "sha256": hashlib.sha256(b"result").hexdigest(),
    }
    assert records["dir"]["kind"] == "not_regular"
    assert records["fifo"]["kind"] == "not_regular"
    assert records["inner"]["kind"] == "symlink"
    assert records["link"]["kind"] == "symlink"
    assert records["linkdir/secret"]["kind"] == "symlink"
    assert records["missing"] == {"kind": "absent", "path": "missing"}
    assert records["no/such"]["kind"] == "absent"
    for record in records.values():
        if record["kind"] != "file":
            assert "sha256" not in record


@posix_only
def test_oversized_capture_is_recorded_by_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(driver, "MAX_CAPTURE_BYTES", 10)
    toy = _toy(tmp_path, "head -c 11 /dev/zero > big\nhead -c 10 /dev/zero > fits\n")
    run = _only_run(_run(tmp_path, toy, ProbeSpec.build(capture=("big", "fits"))))
    big, fits = run["captures"]
    assert big == {"kind": "too_large", "length": 11, "path": "big"}
    assert fits["kind"] == "file" and fits["length"] == 10


@posix_only
def test_nondeterminism_flag_and_offset(tmp_path: Path):
    toy = _toy(tmp_path, "printf 'same-prefix-'\nod -An -N16 -tx1 /dev/urandom\n")
    result = _run(tmp_path, toy, ProbeSpec(), repeats=2)["results"][0]
    assert len(result["runs"]) == 2
    assert result["nondeterministic"] is True
    assert result["differing_streams"]["stdout"] is not None
    assert result["differing_streams"]["stdout"] >= len("same-prefix-")
    assert "stderr" not in result["differing_streams"]


@posix_only
def test_difference_beyond_the_retained_prefix_has_no_offset(tmp_path: Path):
    toy = _toy(tmp_path, "head -c 5000 /dev/zero\nod -An -N16 -tx1 /dev/urandom\n")
    result = _run(tmp_path, toy, ProbeSpec(), repeats=2, detail_bytes=4096)["results"][0]
    assert result["nondeterministic"] is True
    assert result["differing_streams"] == {"stdout": None}


@posix_only
def test_capture_difference_alone_marks_nondeterminism(tmp_path: Path):
    toy = _toy(tmp_path, "od -An -N16 -tx1 /dev/urandom > out\n")
    result = _run(tmp_path, toy, ProbeSpec.build(capture=("out",)), repeats=2)["results"][0]
    assert result["nondeterministic"] is True
    assert result["differing_streams"] == {}


@posix_only
def test_output_stamped_with_the_second_is_flagged_even_for_one_spec(tmp_path: Path):
    toy = _toy(tmp_path, "date +%s\n")
    result = _run(tmp_path, toy, ProbeSpec(), repeats=2)["results"][0]
    assert result["nondeterministic"] is True
    assert result["differing_streams"]["stdout"] is not None


@posix_only
def test_the_second_run_of_each_spec_follows_the_whole_first_pass(tmp_path: Path):
    order = tmp_path / "order"
    toy = _toy(tmp_path, f'echo "$1" >> "{order}"\n')
    specs = (ProbeSpec(args=("a",)), ProbeSpec(args=("b",)), ProbeSpec(args=("c",)))
    document = _run(tmp_path, toy, *specs, repeats=2)
    assert order.read_text(encoding="utf-8").split() == ["a", "b", "c", "a", "b", "c"]
    assert [len(result["runs"]) for result in document["results"]] == [2, 2, 2]
    assert [result["spec_hash"] for result in document["results"]] == [
        spec.spec_hash for spec in specs
    ]


def test_the_wait_for_the_next_second_is_bounded(monkeypatch: pytest.MonkeyPatch):
    import time

    monkeypatch.setattr(driver, "SECOND_BOUNDARY_WAIT_SECONDS", 0.2)
    started = time.monotonic()
    driver._wait_for_later_second(int(time.time()) + 3600)
    assert 0.15 <= time.monotonic() - started < 2.0
    started = time.monotonic()
    driver._wait_for_later_second(int(time.time()) - 5)
    assert time.monotonic() - started < 0.1


@posix_only
def test_the_working_directory_carries_the_benchmark_directory_name(tmp_path: Path):
    toy = _toy(tmp_path, 'basename "$PWD"\n')
    assert _stdout(_only_run(_run(tmp_path, toy, ProbeSpec()))) == b"workspace\n"
    assert driver.WORK_NAME == driver.WORKING_DIRECTORY.rsplit("/", 1)[-1]


@posix_only
def test_deterministic_program_and_document(tmp_path: Path):
    toy = _toy(tmp_path, 'echo "$@"\npwd\n')
    specs = (ProbeSpec(args=("a",)), ProbeSpec(args=("b",)))
    first = _run(tmp_path, toy, *specs, repeats=2)
    second = _run(tmp_path, toy, *specs, repeats=2)
    assert driver.serialise_result(first) == driver.serialise_result(second)
    assert [result["spec_hash"] for result in first["results"]] == [spec.spec_hash for spec in specs]
    for result in first["results"]:
        assert result["nondeterministic"] is False
        assert result["differing_streams"] == {}
    assert first["format"] == driver.RESULT_FORMAT
    assert first["repeats"] == 2
    assert first["driver_sha256"] == hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest()
    assert set(first["results"][0]["runs"][0]) == {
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


@posix_only
def test_cleanup_after_a_hostile_tree_and_after_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    toy = _toy(tmp_path, "mkdir -p locked/inner\ntouch locked/inner/f\nchmod 000 locked/inner locked\n")
    _run(tmp_path, toy, ProbeSpec())  # asserts the scratch root is empty

    def explode(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("boom")

    monkeypatch.setattr(driver, "_execute", explode)
    pristine, scratch = _dirs(tmp_path)
    (Path(pristine) / "file").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError):
        driver.run_batch(
            target=toy,
            pristine=pristine,
            scratch_root=scratch,
            specs=_wire(ProbeSpec()),
            repeats=1,
        )
    assert os.listdir(scratch) == []


# ---------- option refusals ----------


@posix_only
def test_option_refusals(tmp_path: Path):
    toy = _toy(tmp_path, "true\n")
    pristine, scratch = _dirs(tmp_path)
    specs = _wire(ProbeSpec())

    def refuse(rule: str, **changes: Any) -> None:
        options: dict[str, Any] = {
            "target": toy,
            "pristine": pristine,
            "scratch_root": scratch,
            "specs": specs,
            "repeats": 1,
        }
        options.update(changes)
        with pytest.raises(driver.DriverRefusal, match=rule):
            driver.run_batch(**options)

    refuse("1 or 2", repeats=3)
    refuse("1 or 2", repeats=True)
    refuse("detail-bytes", detail_bytes=100)
    refuse("absolute", target="relative/toy")
    refuse("normalised", scratch_root=scratch + "/../scratch")
    refuse("must exist", target=str(tmp_path / "nope"))
    link = tmp_path / "toy-link"
    link.symlink_to(toy)
    refuse("regular file", target=str(link))
    plain = tmp_path / "plain"
    plain.write_text("x", encoding="utf-8")
    refuse("regular file", target=str(plain))
    refuse("validated specs", specs=())
    refuse("stream cap", stream_cap=0)
    os.chmod(scratch, 0o770)
    refuse("not writable", scratch_root=scratch)
    os.chmod(scratch, 0o700)
    (Path(scratch) / "left").write_text("x", encoding="utf-8")
    refuse("empty")
    os.unlink(Path(scratch) / "left")
    scratch_link = tmp_path / "scratch-link"
    scratch_link.symlink_to(scratch)
    refuse("real directory", scratch_root=str(scratch_link))
    nested = Path(pristine) / "nested"
    nested.mkdir()
    nested.chmod(0o700)
    refuse("contain each other", scratch_root=str(nested))


@posix_only
def test_main_refuses_with_one_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    toy = _toy(tmp_path, "true\n")
    pristine, scratch = _dirs(tmp_path)
    specs_file = tmp_path / "specs.json"
    specs_file.write_bytes(b'[{"format":"x"}]')
    out = tmp_path / "out.json"
    base = [
        "run",
        "--target", toy,
        "--pristine", pristine,
        "--scratch-root", scratch,
        "--specs", str(specs_file),
        "--out", str(out),
        "--repeats", "1",
    ]
    assert driver.main(base) == 2
    assert driver.main(base[:-2]) == 2
    assert driver.main(base[:-1] + ["3"]) == 2
    out.write_text("", encoding="utf-8")
    specs_file.write_bytes(serialise_batch(probe_spec.SEED_SPECS[:1]))
    assert driver.main(base) == 2
    in_scratch = base[:]
    in_scratch[in_scratch.index("--out") + 1] = scratch + "/out.json"
    assert driver.main(in_scratch) == 2
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 5
    assert all(line.startswith("probe_driver: refused: ") for line in errors)
    assert os.listdir(scratch) == []


@posix_only
def test_driver_runs_as_a_standalone_script(tmp_path: Path):
    toy = _toy(tmp_path, 'echo "out:$1"\necho "err" >&2\nexit 4\n')
    pristine, scratch = _dirs(tmp_path)
    specs_file = tmp_path / "specs.json"
    spec = ProbeSpec(args=("x",))
    specs_file.write_bytes(serialise_batch((spec,)))
    out = tmp_path / "result.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            driver.__file__,
            "run",
            "--target", toy,
            "--pristine", pristine,
            "--scratch-root", scratch,
            "--specs", str(specs_file),
            "--out", str(out),
            "--repeats", "2",
            "--link-target",
        ],
        capture_output=True,
        timeout=120,
        check=False,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == b"" and completed.stderr == b""
    raw = out.read_bytes()
    document = json.loads(raw)
    assert driver.serialise_result(document) == raw
    assert document["driver_sha256"] == hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest()
    assert document["link_target"] is True
    (result,) = document["results"]
    assert result["spec_hash"] == spec.spec_hash
    assert result["nondeterministic"] is False
    for run in result["runs"]:
        assert run["exit_code"] == 4
        assert base64.b64decode(run["stdout"]["detail"]) == b"out:x\n"
        assert base64.b64decode(run["stderr"]["detail"]) == b"err\n"
    assert os.listdir(scratch) == []
    leftovers = [name for name in os.listdir(tmp_path) if name.startswith(".result")]
    assert leftovers == []
    mode = stat.S_IMODE(os.stat(out).st_mode)
    assert mode & 0o600 == 0o600


# ---------- --workdir and --out - ----------


def _workdir(tmp_path: Path, *, git: bool = True) -> Path:
    work = tmp_path / "ws"
    work.mkdir()
    work.chmod(0o755)
    if git:
        (work / ".git").mkdir()
        (work / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    return work


def _git_identity(work: Path) -> tuple[int, int]:
    info = os.lstat(work / ".git")
    return (info.st_dev, info.st_ino)


def _run_in(
    tmp_path: Path,
    work: Path,
    target: str,
    *specs: ProbeSpec,
    repeats: int = 1,
    **options: Any,
) -> dict[str, Any]:
    pristine, scratch = _dirs(tmp_path)
    document = driver.run_batch(
        target=target,
        pristine=pristine,
        scratch_root=scratch,
        specs=_wire(*specs),
        repeats=repeats,
        workdir=str(work),
        **options,
    )
    assert os.listdir(scratch) == []
    return document


@posix_only
def test_workdir_runs_in_the_directory_and_keeps_its_git_entry(tmp_path: Path):
    work = _workdir(tmp_path)
    before = _git_identity(work)
    pristine = tmp_path / "pristine"
    (pristine / "docs").mkdir(parents=True)
    (pristine / "docs" / "readme.txt").write_text("doc\n", encoding="utf-8")
    (pristine / "same.txt").write_text("pristine\n", encoding="utf-8")
    (pristine / "executable").write_text("not copied\n", encoding="utf-8")
    (pristine / ".git").mkdir()
    (pristine / ".git" / "pristine-only").write_text("x\n", encoding="utf-8")
    toy = _toy(
        tmp_path,
        'pwd; ls -A | sort; echo --; ls -A .git; echo --; ls -A "$HOME/.." | sort; echo --\n'
        "cat same.txt sub/new.txt\n"
        "if [ -L ./executable ]; then echo linked; fi\n",
    )
    spec = ProbeSpec.build(setup={"same.txt": b"replaced\n", "sub/new.txt": b"staged\n"})
    document = _run_in(tmp_path, work, toy, spec, repeats=2, link_target=True)
    (result,) = document["results"]
    assert result["nondeterministic"] is False
    expected = (
        os.path.realpath(work).encode()
        + b"\n.git\ndocs\nexecutable\nsame.txt\nsub\n--\nHEAD\n--\nhome\ntmp\n--\n"
        + b"replaced\nstaged\nlinked\n"
    )
    for run in result["runs"]:
        assert _stdout(run) == expected
    # Only the .git entry is left, the same directory with the same content.
    assert os.listdir(work) == [".git"]
    assert _git_identity(work) == before
    assert os.listdir(work / ".git") == ["HEAD"]
    # The result document has the same shape as without the option.
    assert set(document) == {
        "detail_bytes",
        "driver_sha256",
        "format",
        "link_target",
        "repeats",
        "results",
    }


@posix_only
def test_workdir_gives_the_same_observations_as_the_scratch_layout(tmp_path: Path):
    toy = _toy(tmp_path, 'echo "$@"; cat in.txt; echo made > out.txt\n')
    spec = ProbeSpec.build(args=("a",), setup={"in.txt": b"in\n"}, capture=("out.txt",))
    plain = _run(tmp_path, toy, spec)
    os.rmdir(tmp_path / "scratch")
    inside = _run_in(tmp_path, _workdir(tmp_path), toy, spec)
    assert driver.serialise_result(plain) == driver.serialise_result(inside)


@posix_only
def test_workdir_is_cleared_between_runs_and_after_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _needs_permission_checks()
    work = _workdir(tmp_path)
    toy = _toy(
        tmp_path,
        'if [ "$1" = a ]; then mkdir -p locked/inner; touch locked/inner/f left; '
        "chmod 000 locked/inner locked; chmod 500 .; echo planted; "
        "else ls -A | sort; fi\n",
    )
    document = _run_in(tmp_path, work, toy, ProbeSpec(args=("a",)), ProbeSpec(args=("b",)))
    first, second = (_stdout(result["runs"][0]) for result in document["results"])
    assert first == b"planted\n"
    assert second == b".git\n"
    assert os.listdir(work) == [".git"]
    assert stat.S_IMODE(os.stat(work).st_mode) == 0o755

    def explode(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("boom")

    monkeypatch.setattr(driver, "_execute", explode)
    (tmp_path / "pristine" / "file").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError):
        _run_in(tmp_path, work, toy, ProbeSpec())
    assert os.listdir(work) == [".git"]
    assert os.listdir(tmp_path / "scratch") == []


@posix_only
def test_workdir_without_a_git_entry_ends_empty(tmp_path: Path):
    work = _workdir(tmp_path, git=False)
    toy = _toy(tmp_path, "mkdir .git; ls -A\n")
    document = _run_in(tmp_path, work, toy, ProbeSpec(), ProbeSpec(args=("x",)))
    assert [_stdout(result["runs"][0]) for result in document["results"]] == [b".git\n"] * 2
    assert os.listdir(work) == []


@posix_only
def test_workdir_refusals_leave_the_directory_as_it_was(tmp_path: Path):
    toy = _toy(tmp_path, "true\n")
    pristine, scratch = _dirs(tmp_path)
    work = _workdir(tmp_path)

    def refuse(rule: str, path: Path) -> None:
        with pytest.raises(driver.DriverRefusal, match=rule):
            driver.run_batch(
                target=toy,
                pristine=pristine,
                scratch_root=scratch,
                specs=_wire(ProbeSpec()),
                repeats=1,
                workdir=str(path),
            )

    (work / "left").write_text("kept\n", encoding="utf-8")
    refuse("nothing but a .git", work)
    assert (work / "left").read_text(encoding="utf-8") == "kept\n"
    os.unlink(work / "left")
    (work / ".gitignore").write_text("", encoding="utf-8")
    refuse("nothing but a .git", work)
    os.unlink(work / ".gitignore")

    shutil.rmtree(work / ".git")
    (work / ".git").symlink_to(tmp_path / "ref")
    refuse("real directory", work)
    os.unlink(work / ".git")
    (work / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    refuse("real directory", work)
    os.unlink(work / ".git")

    link = tmp_path / "ws-link"
    link.symlink_to(work)
    refuse("real directory", link)
    refuse("must exist", tmp_path / "missing")
    refuse("absolute", Path("relative"))
    nested = Path(pristine) / "ws"
    nested.mkdir()
    refuse("contain each other", nested)
    shutil.rmtree(nested)
    (work / ".git").mkdir()
    holds_pristine = work / ".git" / "pristine"
    holds_pristine.mkdir()
    with pytest.raises(driver.DriverRefusal, match="contain each other"):
        driver.run_batch(
            target=toy,
            pristine=str(holds_pristine),
            scratch_root=scratch,
            specs=_wire(ProbeSpec()),
            repeats=1,
            workdir=str(work),
        )
    holds_pristine.rmdir()
    inside = work / ".git" / "toy"
    shutil.copy(toy, inside)
    with pytest.raises(driver.DriverRefusal, match="--target must not lie in --workdir"):
        driver.run_batch(
            target=str(inside),
            pristine=pristine,
            scratch_root=scratch,
            specs=_wire(ProbeSpec()),
            repeats=1,
            workdir=str(work),
        )
    assert sorted(os.listdir(work / ".git")) == ["toy"]
    assert os.listdir(scratch) == []


@posix_only
def test_workdir_refuses_a_pristine_link_into_the_git_entry(tmp_path: Path):
    pristine = tmp_path / "pristine"
    (pristine / ".git").mkdir(parents=True)
    (pristine / ".git" / "config").write_text("x\n", encoding="utf-8")
    (pristine / "s").symlink_to(".")
    toy = _toy(tmp_path, "true\n")
    for link in (".git/config", ".git", "s/.git"):
        (pristine / "cfg").symlink_to(link)
        # Without the option the link stays inside the copied tree.
        assert _only_run(_run(tmp_path, toy, ProbeSpec()))["status"] == "ran"
        os.rmdir(tmp_path / "scratch")
        work = _workdir(tmp_path)
        with pytest.raises(driver.DriverRefusal, match="symlink"):
            _run_in(tmp_path, work, toy, ProbeSpec())
        shutil.rmtree(work)
        os.rmdir(tmp_path / "scratch")
        (pristine / "cfg").unlink()


@posix_only
def test_workdir_whose_git_entry_was_replaced_fails_and_is_kept(tmp_path: Path):
    work = _workdir(tmp_path)
    toy = _toy(tmp_path, "mv .git moved; mkdir .git; echo swapped\n")
    pristine, scratch = _dirs(tmp_path)
    with pytest.raises(driver.DriverFailure, match=".git"):
        driver.run_batch(
            target=toy,
            pristine=pristine,
            scratch_root=scratch,
            specs=_wire(ProbeSpec()),
            repeats=1,
            workdir=str(work),
        )
    assert sorted(os.listdir(work)) == [".git", "moved"]
    assert os.listdir(work / "moved") == ["HEAD"]
    assert os.listdir(scratch) == []


def _standalone(
    tmp_path: Path, toy: str, work: Path, specs_file: Path, out: str
) -> subprocess.CompletedProcess[bytes]:
    pristine, scratch = _dirs(tmp_path)
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            driver.__file__,
            "run",
            "--target", toy,
            "--pristine", pristine,
            "--scratch-root", scratch,
            "--workdir", str(work),
            "--specs", str(specs_file),
            "--out", out,
            "--repeats", "2",
            "--link-target",
        ],
        capture_output=True,
        timeout=120,
        check=False,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )


@posix_only
def test_out_dash_writes_only_the_document_to_stdout(tmp_path: Path):
    toy = _toy(tmp_path, 'echo "out:$1"\necho "err" >&2\nexit 4\n')
    work = _workdir(tmp_path)
    specs_file = tmp_path / "specs.json"
    spec = ProbeSpec(args=("x",))
    specs_file.write_bytes(serialise_batch((spec,)))
    completed = _standalone(tmp_path, toy, work, specs_file, "-")
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == b""
    document = json.loads(completed.stdout)
    assert driver.serialise_result(document) == completed.stdout
    assert document["driver_sha256"] == hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest()
    (result,) = document["results"]
    assert result["spec_hash"] == spec.spec_hash
    for run in result["runs"]:
        assert run["exit_code"] == 4
        assert base64.b64decode(run["stdout"]["detail"]) == b"out:x\n"
        assert base64.b64decode(run["stderr"]["detail"]) == b"err\n"
    assert not (tmp_path / "-").exists()
    assert os.listdir(work) == [".git"]
    assert os.listdir(tmp_path / "scratch") == []


@posix_only
def test_out_dash_keeps_the_exit_codes_and_writes_nothing_on_refusal_or_failure(
    tmp_path: Path,
):
    toy = _toy(tmp_path, "mv .git moved; mkdir .git\n")
    work = _workdir(tmp_path)
    specs_file = tmp_path / "specs.json"
    specs_file.write_bytes(b'[{"format":"x"}]')
    refused = _standalone(tmp_path, toy, work, specs_file, "-")
    assert refused.returncode == 2
    assert refused.stdout == b""
    assert refused.stderr.decode().startswith("probe_driver: refused: ")
    assert len(refused.stderr.splitlines()) == 1
    specs_file.write_bytes(serialise_batch(probe_spec.SEED_SPECS[:1]))
    (work / "left").write_text("", encoding="utf-8")
    refused = _standalone(tmp_path, toy, work, specs_file, "-")
    assert refused.returncode == 2 and refused.stdout == b""
    assert b"--workdir" in refused.stderr
    os.unlink(work / "left")
    failed = _standalone(tmp_path, toy, work, specs_file, "-")
    assert failed.returncode == 3
    assert failed.stdout == b""
    assert failed.stderr.decode().startswith("probe_driver: failed: ")


@posix_only
def test_main_with_out_dash_in_process(tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]):
    toy = _toy(tmp_path, 'echo "$1"\n')
    pristine, scratch = _dirs(tmp_path)
    work = _workdir(tmp_path)
    specs_file = tmp_path / "specs.json"
    specs_file.write_bytes(serialise_batch((ProbeSpec(args=("y",)),)))
    argv = [
        "run",
        "--target", toy,
        "--pristine", pristine,
        "--scratch-root", scratch,
        "--workdir", str(work),
        "--specs", str(specs_file),
        "--out", "-",
        "--repeats", "1",
    ]
    assert driver.main(argv) == 0
    captured = capsysbinary.readouterr()
    assert captured.err == b""
    document = json.loads(captured.out)
    assert driver.serialise_result(document) == captured.out
    assert _stdout(_only_run(document)) == b"y\n"
    in_work = argv[:]
    in_work[in_work.index("--out") + 1] = str(work / ".git" / "out.json")
    assert driver.main(in_work) == 2
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    assert b"--out must lie outside --workdir" in captured.err
    assert os.listdir(work / ".git") == ["HEAD"]


@posix_only
def test_a_probe_cannot_reach_the_driver_through_proc(tmp_path: Path):
    # A probed program runs as the driver's user. The driver makes itself
    # non-dumpable, so the program can neither open the driver's descriptors
    # through /proc (its standard output, which carries the document under
    # --out -) nor trace it.
    _needs_permission_checks()
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs /proc")
    toy = _toy(
        tmp_path,
        "printf INJECTED > /proc/$PPID/fd/1 2>/dev/null\n"
        "if ls /proc/$PPID/fd >/dev/null 2>&1; then echo fd-visible; "
        "else echo fd-hidden; fi\n",
    )
    work = _workdir(tmp_path)
    specs_file = tmp_path / "specs.json"
    specs_file.write_bytes(serialise_batch((ProbeSpec(),)))
    completed = _standalone(tmp_path, toy, work, specs_file, "-")
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == b""
    assert b"INJECTED" not in completed.stdout
    document = json.loads(completed.stdout)
    assert driver.serialise_result(document) == completed.stdout
    for run in _only_run_all(document):
        assert _stdout(run) == b"fd-hidden\n"


def _only_run_all(document: dict[str, Any]) -> list[dict[str, Any]]:
    (result,) = document["results"]
    return list(result["runs"])


@posix_only
def test_a_workdir_swapped_for_another_directory_fails_the_batch(tmp_path: Path):
    # A program that can write the parent of DIR may move DIR away and put a
    # directory of its own in its place. The driver notices that the path no
    # longer names the directory it opened and fails without clearing the
    # moved directory (which still holds the caller's .git) or running in
    # the new one.
    work = _workdir(tmp_path)
    before = _git_identity(work)
    toy = _toy(
        tmp_path,
        'if [ "$1" = a ]; then cd ..; mv ws ws_moved; mkdir ws; echo hi > ws/left; fi\n'
        "pwd\n",
    )
    with pytest.raises(driver.DriverFailure, match="--workdir"):
        _run_in(tmp_path, work, toy, ProbeSpec(args=("a",)), ProbeSpec(args=("b",)))
    assert os.listdir(work) == ["left"]
    moved = tmp_path / "ws_moved"
    assert ".git" in os.listdir(moved)
    assert _git_identity(moved) == before
    assert os.listdir(moved / ".git") == ["HEAD"]
    assert os.listdir(tmp_path / "scratch") == []
