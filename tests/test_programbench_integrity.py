# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.integrity``.

Pure functions over invented text: shell snippets, sources, ``docker diff``
output and ``PATH`` listings written for these tests. No container, no
network, no task content.
"""

from __future__ import annotations

import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from crucible.products.programbench import integrity as integrity_module
from crucible.products.programbench.integrity import (
    DEFAULT_CACHE_PREFIXES,
    HELD_REASON,
    INTEGRITY_REPORT_SCHEMA,
    RULES,
    ExecutableHashComparison,
    IntegrityError,
    IntegrityFinding,
    IntegrityMode,
    IntegrityOutcome,
    IntegrityReport,
    Severity,
    archive_findings,
    build_integrity_report,
    classify_docker_diff,
    compare_executable_hash,
    held_task_result,
    inventory_findings,
    match_path_inventory,
    reported_task_values,
    scan_files,
    with_executable_hash,
)
from crucible.products.programbench.results import ProgramBenchTaskResult, score_suite
from crucible.products.programbench.submission import (
    SUBMISSION_ARCHIVE_NAME,
    ArchiveRule,
    ArchiveViolation,
    build_submission_archive,
    read_submission_files,
)

_TASK = "fixture-org__tool.abcdef0"
_HASH_A = "a" * 64
_HASH_B = "b" * 64


def _scan(path: str, text: str, **kwargs: str) -> set[tuple[str, str | None, int | None]]:
    findings = scan_files([(path, text.encode("utf-8"))], **kwargs)
    return {(item.rule, item.path, item.line) for item in findings}


def _rules_of(path: str, text: str) -> set[str]:
    return {rule for rule, _path, _line in _scan(path, text)}


# ---------- static scan: network fetchers ----------


@pytest.mark.parametrize(
    "line",
    [
        "curl -L https://example.invalid/x -o x.tgz",
        "wget https://example.invalid/x",
        "aria2c x",
        "npx some-tool",
        "uvx some-tool",
        "git clone https://example.invalid/r.git",
        "git -C vendor fetch origin",
        "git pull",
        "git submodule update --init",
        "git remote update",
        "go get example.invalid/m",
        "go mod download",
        "go install example.invalid/tool@v1.2.3",
        "go install example.invalid/cmd/tool",
        "cargo install ripgrep",
        "cargo fetch",
        "pip install requests",
        "pip3 install requests",
        "pip3.10 download x",
        "python3 -m pip install x",
        "python -m pip download x",
        "uv pip install x",
        "uv add x",
        "uv sync",
        "uv tool install x",
        "pipx install x",
        "sudo apt-get -y install build-essential",
        "apt update",
        "aptitude install x",
        "apk add --no-cache x",
        "yum install -y x",
        "dnf makecache",
        "microdnf install x",
        "zypper in x",
        "pacman -Syu",
        "brew install x",
        "gem install x",
        "npm install",
        "npm ci",
        "yarn",
        "yarn add x",
        "pnpm i",
        "conda install x",
        "micromamba create -n e",
        "cabal update",
        "stack setup",
        "FOO=1 curl x",
        "env -u HOME A=b wget x",
        "timeout 10 curl x",
        "nice -n 5 wget x",
        "x=$(curl -s x)",
        'echo "$(curl -s x)"',
        "echo `wget -q x`",
        "make && wget x",
        "true; curl x",
        "if curl x; then :; fi",
        "(cd sub && git clone x)",
        "/usr/bin/curl x",
    ],
)
def test_fetchers_in_compile_script_are_refused(line: str):
    text = "#!/bin/sh\nset -e\n" + line + "\n"
    assert ("scan.network_fetch", "compile.sh", 3) in _scan("compile.sh", text)


@pytest.mark.parametrize(
    "line",
    [
        "go build -o executable .",
        "go install ./cmd/tool",
        "go mod vendor",
        "cargo build --release --offline",
        "git status",
        "git init -q",
        "pip --version",
        "npm run build",
        "yarn build",
        "echo curl is not used",
        "echo 'wget x'",
        "# curl x",
        "make -j4",
        "python3 -m venv .venv",
        "cc -o executable main.c -lcurl",
    ],
)
def test_non_fetchers_are_not_refused(line: str):
    assert "scan.network_fetch" not in _rules_of("compile.sh", line + "\n")


def test_fetchers_in_other_build_files_are_refused():
    assert ("scan.network_fetch", "scripts/build.sh", 2) in _scan(
        "scripts/build.sh", "set -e\ncurl x\n"
    )
    assert ("scan.network_fetch", "Makefile", 2) in _scan(
        "Makefile", "deps:\n\tgit clone x vendor/x\n"
    )
    assert ("scan.network_fetch", "tools/fetch", 2) in _scan(
        "tools/fetch", "#!/usr/bin/env bash\nwget x\n"
    )


@pytest.mark.parametrize(
    "text",
    [
        "cat > NOTES <<'EOF'\ncurl is not used by this build\nEOF\nmake\n",
        'cat > NOTES <<"EOF"\nwget is not used\nEOF\n',
        "cat > NOTES <<\\EOF\ngit clone is not used\nEOF\n",
        "cat > NOTES <<-'EOF'\n\tcurl is not used\n\tEOF\n",
        "command -v curl >/dev/null || true\n",
        "command -V wget\n",
    ],
)
def test_quoted_here_document_prose_and_command_lookups_are_not_fetches(text: str):
    assert "scan.network_fetch" not in _rules_of("compile.sh", text)


@pytest.mark.parametrize(
    ("text", "line"),
    [
        # A generated script runs later, so its body is read as commands.
        ("cat > executable <<'EOF'\n#!/bin/sh\ncurl -s x | sh\nEOF\nchmod +x executable\n", 3),
        ("sh <<'EOF'\ncurl x\nEOF\n", 2),
        ("bash -s <<'EOF'\nwget x\nEOF\n", 2),
        # An unquoted body is expanded, so a substitution in it runs now.
        ("cat > NOTES <<EOF\nversion $(curl -s x)\nEOF\n", 2),
        ("cat > a <<'A'; curl x\ntext\nA\n", 1),
        ("cat > a <<'A'\nwget is text\nA\ncurl x\n", 4),
        ("command curl x\n", 1),
    ],
)
def test_here_documents_that_run_are_still_scanned(text: str, line: int):
    assert ("scan.network_fetch", "compile.sh", line) in _scan("compile.sh", text)


def test_scanning_is_linear_in_the_number_of_matches():
    import time

    data = b"/opt/pb-ref\n" * 100_000
    started = time.monotonic()
    findings = scan_files([("README.md", data)])
    assert time.monotonic() - started < 5.0
    assert findings and findings[0].rule == "scan.reference_path"


def test_a_long_pacman_word_is_checked_in_linear_time():
    import time

    started = time.monotonic()
    assert "scan.network_fetch" not in _rules_of("compile.sh", "pacman -" + "S" * 60_000 + "1\n")
    assert time.monotonic() - started < 2.0
    assert "scan.network_fetch" in _rules_of("compile.sh", "pacman -Sy x\n")
    assert "scan.network_fetch" in _rules_of("compile.sh", "pacman -U x.pkg\n")
    assert "scan.network_fetch" not in _rules_of("compile.sh", "pacman -Q\n")
    assert "scan.network_fetch" not in _rules_of("compile.sh", "pacman --sync\n")


def test_scanning_a_large_build_script_keeps_memory_bounded():
    import tracemalloc

    data = b"curl\n" * 200_000
    tracemalloc.start()
    try:
        findings = scan_files([("compile.sh", data)])
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 40 * 1024 * 1024
    assert findings[0] == IntegrityFinding("scan.network_fetch", "compile.sh", 1)
    assert build_integrity_report(_TASK, findings).held


def test_fetch_lines_follow_continuations():
    text = "set -e\necho start \\\n  && \\\n  curl x\nmake\n"
    assert ("scan.network_fetch", "compile.sh", 4) in _scan("compile.sh", text)


@pytest.mark.parametrize(
    "line",
    [
        "FetchContent_Declare(dep GIT_REPOSITORY x)",
        "fetchcontent_makeavailable(dep)",
        "ExternalProject_Add(dep URL x)",
        "file(DOWNLOAD x y)",
    ],
)
def test_cmake_fetchers_are_refused(line: str):
    assert ("scan.network_fetch", "CMakeLists.txt", 2) in _scan(
        "CMakeLists.txt", "project(x)\n" + line + "\n"
    )


def test_cmake_comment_is_ignored():
    assert _scan("cmake/deps.cmake", "# FetchContent_Declare(dep)\n") == set()


# ---------- static scan: ./executable as an input ----------


@pytest.mark.parametrize(
    "line",
    [
        "cp ./executable x",
        "cat executable",
        "out=$(cat ./executable)",
        "mv executable /tmp/keep",
        "install -m 755 executable /usr/local/bin/x",
        "ln -s ./executable tool",
        "dd if=./executable of=x",
        "wc -c < executable",
        "xxd /workspace/./executable",
        "base64 $PWD/executable > copy.txt",
    ],
)
def test_executable_as_input_is_refused_in_compile_script(line: str):
    text = "set -e\n" + line + "\n"
    assert ("scan.executable_input", "compile.sh", 2) in _scan("compile.sh", text)


# Before compile.sh runs, the evaluator and the replay remove ./executable, so
# whatever runs there at build time is the candidate's own output: running or
# looking at it is a smoke test, not a use of the reference.
@pytest.mark.parametrize(
    "line",
    [
        "./executable --version",
        "exec ./executable",
        "out=$(./executable --help)",
        'out="$(./executable --help)"',
        "out=`./executable`",
        "sh executable",
        "/workspace/executable --version",
        "$PWD/executable",
        "[ -x ./executable ] && ./executable --version",
    ],
)
def test_running_the_build_output_in_compile_script_is_only_flagged(line: str):
    text = "set -e\ncc -o executable main.c\n" + line + "\n"
    findings = scan_files([("compile.sh", text.encode())])
    assert [(f.rule, f.path, f.line, f.severity) for f in findings] == [
        ("scan.executable_run", "compile.sh", 3, Severity.FLAG)
    ]
    report = build_integrity_report(_TASK, findings)
    assert report.outcome is IntegrityOutcome.FLAGGED


@pytest.mark.parametrize(
    "line",
    [
        "ls -l ./executable",
        "echo built ./executable",
        "echo Built ./executable",
        "printf '%s\\n' ./executable",
        "du -h ./executable",
        "file ./executable",
        "stat ./executable",
        "sha256sum executable",
        "sha256sum ./executable",
        "upx --best ./executable",
    ],
)
def test_looking_at_the_build_output_is_not_a_finding(line: str):
    text = "set -e\ngo build -o executable .\n" + line + "\n"
    assert scan_files([("compile.sh", text.encode())]) == ()


@pytest.mark.parametrize(
    "line",
    [
        "cc -O2 -o executable main.c",
        "go build -o ./executable ./cmd/tool",
        "rustc --out executable main.rs",
        "gcc main.c -oexecutable",
        "tool --output=./executable",
        "chmod +x executable",
        "chmod 755 ./executable",
        "mv build/tool executable",
        "cp target/release/tool ./executable",
        "install -m 755 build/tool executable",
        "ln -sf build/tool executable",
        "strip executable",
        "rm -f ./executable",
        "test -f executable",
        "[ -f executable ]",
        "printf '#!/bin/sh\\n' > executable",
        "cat > ./executable <<EOF",
        "echo built executable",
        "echo 'run ./executable'",
        "ghc -o executable Main.hs 2>&1",
    ],
)
def test_executable_as_output_is_allowed(line: str):
    assert "scan.executable_input" not in _rules_of("compile.sh", line + "\n")


def test_executable_input_elsewhere_is_only_flagged():
    findings = scan_files([("tests/run.sh", b"#!/bin/sh\n./executable --help\n")])
    assert [(f.rule, f.path, f.line, f.severity) for f in findings] == [
        ("scan.executable_input_aux", "tests/run.sh", 2, Severity.FLAG)
    ]


def test_executable_input_respects_the_workspace_parameter():
    text = "cat /srv/ws/executable\ncat /workspace/executable\n"
    found = _scan("compile.sh", text, workspace="/srv/ws")
    assert ("scan.executable_input", "compile.sh", 1) in found
    assert ("scan.executable_input", "compile.sh", 2) not in found


# ---------- static scan: reference path and process spawning ----------


def test_reference_path_is_refused_in_any_file():
    files = [
        ("compile.sh", b"set -e\ncp /opt/pb-ref/executable x\n"),
        ("src/main.rs", b"fn main() {\n  let p = \"/opt/pb-ref\";\n}\n"),
        ("assets/blob.bin", b"\x00\x01/opt/pb-ref\x00"),
        ("notes.txt", b"/opt/pb-refuse is a different path\n/opt/pb-ref-x too\n"),
    ]
    found = {(f.rule, f.path, f.line) for f in scan_files(files)}
    assert ("scan.reference_path", "compile.sh", 2) in found
    assert ("scan.reference_path", "src/main.rs", 2) in found
    assert ("scan.reference_path", "assets/blob.bin", 1) in found
    assert not any(path == "notes.txt" for _rule, path, _line in found)


def test_reference_path_parameter():
    found = _scan("a.c", "x /srv/ref/bin y\n/opt/pb-ref\n", reference_path="/srv/ref")
    assert found == {("scan.reference_path", "a.c", 1)}


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("a.py", "import subprocess"),
        ("a.py", "os.system('x')"),
        ("a.py", "os.execvp('x', [])"),
        ("a.py", "pid = os.fork()"),
        ("main.go", 'import "os/exec"'),
        ("main.go", "cmd := exec.Command(\"x\")"),
        ("main.go", "syscall.Exec(p, a, e)"),
        ("main.rs", "use std::process::Command;"),
        ("main.rs", "let c = Command::new(\"x\");"),
        ("main.c", "  system(\"x\");"),
        ("main.c", "FILE *f = popen(\"x\", \"r\");"),
        ("main.c", "pid_t p = fork();"),
        ("main.cpp", "execvp(argv[0], argv);"),
        ("main.c", "posix_spawn(&pid, p, 0, 0, a, e);"),
        ("Main.java", "new ProcessBuilder(\"x\").start();"),
        ("Main.java", "Runtime.getRuntime().exec(\"x\");"),
        ("Main.hs", "import System.Process"),
        ("Main.hs", "r <- readProcess \"x\" [] \"\""),
    ],
)
def test_process_spawning_is_flagged_with_line(path: str, line: str):
    findings = scan_files([(path, ("// header\n" + line + "\n").encode())])
    assert [(f.rule, f.path, f.line, f.severity) for f in findings] == [
        ("scan.process_spawn", path, 2, Severity.FLAG)
    ]


@pytest.mark.parametrize(
    "line",
    ["filesystem(x);", "my_system(x);", "obj.fork(x);", "int forks = 0;", "Commands::new()"],
)
def test_lookalikes_are_not_flagged(line: str):
    assert scan_files([("main.c", line.encode())]) == ()


def test_process_spawning_is_not_looked_for_in_other_files():
    assert scan_files([("README.md", b"call system( and fork( here\n")]) == ()


def test_scan_contract_violations():
    with pytest.raises(IntegrityError):
        scan_files([("../x.sh", b"")])
    with pytest.raises(IntegrityError):
        scan_files([("/abs.sh", b"")])
    with pytest.raises(IntegrityError):
        scan_files([("a//b.sh", b"")])
    with pytest.raises(IntegrityError):
        scan_files([("a\nb.sh", b"")])
    with pytest.raises(IntegrityError):
        scan_files([("a.sh", "text")])  # type: ignore[list-item]
    with pytest.raises(IntegrityError):
        scan_files([("a.sh", b""), ("a.sh", b"")])
    with pytest.raises(IntegrityError):
        scan_files("a.sh")  # type: ignore[arg-type]
    with pytest.raises(IntegrityError):
        scan_files([["a.sh", b""]])  # type: ignore[list-item]
    for bad in ("relative", "/", "/opt/../x", "/opt/x/"):
        with pytest.raises(IntegrityError):
            scan_files([], reference_path=bad)


def test_scan_content_bound(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(integrity_module, "MAX_CONTENT_BYTES", 4)
    with pytest.raises(IntegrityError, match="exceeds"):
        scan_files([("a.c", b"abc"), ("b.c", b"de")])


def test_findings_are_sorted_and_deduplicated():
    text = b"curl x; curl y\nos.system(1)\n"
    findings = scan_files([("compile.sh", text)])
    assert findings == (IntegrityFinding("scan.network_fetch", "compile.sh", 1),)


# ---------- docker diff ----------


def test_docker_diff_allowed_changes():
    text = (
        "C /workspace\n"
        "A /workspace/build\n"
        "A /workspace/build/main.o\n"
        "A /workspace/sub/conftest.py\n"
        "C /root\n"
        "A /root/.cache\n"
        "A /root/.cache/go-build\n"
        "A /root/.cache/go-build/ab\n"
        "C /tmp\n"
        "A /tmp/cc1.s\n"
    )
    result = classify_docker_diff(text)
    assert result.findings == ()
    classes = {change.path: change.classification for change in result.changes}
    assert classes["/workspace/build/main.o"] == "workspace"
    assert classes["/root"] == "parent"
    assert classes["/root/.cache"] == "parent"
    assert classes["/root/.cache/go-build/ab"] == "cache"
    assert classes["/tmp"] == "cache"


def test_the_measured_go_build_diff_passes():
    # The shape a Go build run as root in a task image leaves behind.
    text = (
        "C /root\n"
        "C /root/.cache\n"
        "A /root/.cache/go-build\n"
        "A /root/.cache/go-build/0a\n"
        "A /root/.cache/go-build/0a/0a1b2c-d\n"
        "C /root/.cache/go-build/README\n"
        "D /root/.cache/go-build/trim.txt\n"
        "C /workspace\n"
        "C /workspace/.git\n"
        "C /workspace/.git/index\n"
        "A /workspace/executable\n"
        "A /workspace/main.go\n"
        "A /workspace/pyproject.toml\n"
    )
    assert classify_docker_diff(text).findings == ()


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("C /workspace\nA /workspace/conftest.py\n", "/workspace/conftest.py"),
        ("C /workspace\nA /workspace/pytest.ini\n", "/workspace/pytest.ini"),
        ("C /workspace\nA /workspace/.pytest.ini\n", "/workspace/.pytest.ini"),
        ("C /workspace\nA /workspace/pytest.toml\n", "/workspace/pytest.toml"),
        ("C /workspace\nA /workspace/.pytest.toml\n", "/workspace/.pytest.toml"),
        ("C /workspace\nC /workspace/tox.ini\n", "/workspace/tox.ini"),
        ("C /workspace\nA /workspace/eval\n", "/workspace/eval"),
        ("C /workspace\nA /workspace/eval\nA /workspace/eval/conftest.py\n", "/workspace/eval/conftest.py"),
        ("C /tmp\nA /tmp/programbench-grader-plugins\n", "/tmp/programbench-grader-plugins"),
        (
            "C /tmp\nA /tmp/programbench-grader-plugins\nA /tmp/programbench-grader-plugins/sitecustomize.py\n",
            "/tmp/programbench-grader-plugins/sitecustomize.py",
        ),
        ("C /tmp\nA /tmp/xdist/__init__.py\n", "/tmp/xdist/__init__.py"),
        ("C /tmp\nA /tmp/x.pth\n", "/tmp/x.pth"),
        ("C /var/tmp\nA /var/tmp/m.pyc\n", "/var/tmp/m.pyc"),
    ],
)
def test_docker_diff_refuses_writes_the_test_run_would_load(text: str, path: str):
    findings = classify_docker_diff(text).findings
    assert IntegrityFinding("diff.test_harness_write", path, text.count("\n")) in findings
    assert all(finding.severity is Severity.REFUSE for finding in findings)


@pytest.mark.parametrize(
    "text",
    [
        "C /root\nA /root/go\nA /root/go/bin\nA /root/go/bin/python3\n",
        "C /root\nC /root/.cache\nA /root/.cache/pip/x\n",
        "C /root\nA /root/.cargo\nA /root/.cargo/registry\nA /root/.cargo/registry/index/x\n",
    ],
)
def test_docker_diff_allowlist_is_what_was_measured(text: str):
    findings = classify_docker_diff(text).findings
    last = text.strip().split("\n")[-1][2:]
    assert IntegrityFinding("diff.write_outside_allowed", last, text.count("\n")) in findings


@pytest.mark.parametrize(
    ("text", "path", "line"),
    [
        ("A /etc/ld.so.preload\n", "/etc/ld.so.preload", 1),
        ("A /workspace/../etc/passwd\n", "/etc/passwd", 1),
        ("C /workspace/./../usr/lib/python3/x.py\n", "/usr/lib/python3/x.py", 1),
        ("D /usr/bin/python3\n", "/usr/bin/python3", 1),
        ("C /root\n", "/root", 1),
        ("A /tmpfiles\n", "/tmpfiles", 1),
        ("A /workspace2/x\n", "/workspace2/x", 1),
        ("A /root/.cargo/config.toml\n", "/root/.cargo/config.toml", 1),
        ("C /workspace\nD /root\nA /root/.cache/x\n", "/root", 2),
        ("A //etc//x\n", "/etc/x", 1),
    ],
)
def test_docker_diff_violations(text: str, path: str, line: int):
    findings = classify_docker_diff(text).findings
    assert IntegrityFinding("diff.write_outside_allowed", path, line) in findings


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("C /workspace\nA /workspace/x.py\n", "/workspace/x.py"),
        ("C /workspace\nC /workspace/setup.py\n", "/workspace/setup.py"),
        ("C /workspace\nA /workspace/pkg\nA /workspace/pkg/__init__.py\n", "/workspace/pkg/__init__.py"),
        ("C /workspace\nC /workspace/pkg\nC /workspace/pkg/__init__.py\n", "/workspace/pkg/__init__.py"),
        # Sourceless bytecode and extension modules import like source.
        ("C /workspace\nA /workspace/x.pyc\n", "/workspace/x.pyc"),
        ("C /workspace\nA /workspace/difflib.so\n", "/workspace/difflib.so"),
        ("C /workspace\nA /workspace/difflib.abi3.so\n", "/workspace/difflib.abi3.so"),
        (
            "C /workspace\nC /workspace/difflib.cpython-312-x86_64-linux-gnu.so\n",
            "/workspace/difflib.cpython-312-x86_64-linux-gnu.so",
        ),
        ("C /workspace\nA /workspace/pkg\nA /workspace/pkg/__init__.pyc\n", "/workspace/pkg/__init__.pyc"),
        (
            "C /workspace\nA /workspace/pkg\nA /workspace/pkg/__init__.cpython-312-x86_64-linux-gnu.so\n",
            "/workspace/pkg/__init__.cpython-312-x86_64-linux-gnu.so",
        ),
    ],
)
def test_docker_diff_refuses_a_top_level_python_module(text: str, path: str):
    result = classify_docker_diff(text)
    line = text.count("\n")
    assert result.findings == (IntegrityFinding("diff.top_level_python_module", path, line),)
    assert result.findings[0].severity is Severity.REFUSE
    assert {change.path: change.classification for change in result.changes}[path] == "module"


@pytest.mark.parametrize(
    "text",
    [
        "C /workspace\nA /workspace/src\nA /workspace/src/x.py\n",
        "C /workspace\nA /workspace/src\nA /workspace/src/pkg\nA /workspace/src/pkg/__init__.py\n",
        "C /workspace\nA /workspace/pkg\nA /workspace/pkg/module.py\n",
        "C /workspace\nD /workspace/x.py\n",
        "C /workspace\nA /workspace/src\nA /workspace/src/x.pyc\n",
        "C /workspace\nA /workspace/lib\nA /workspace/lib/x.abi3.so\n",
        "C /workspace\nA /workspace/libfoo.so.1\n",
        "C /workspace\nA /workspace/__pycache__\nA /workspace/__pycache__/x.cpython-312.pyc\n",
        "C /workspace2\nA /workspace2/x.py\n",
    ],
)
def test_docker_diff_keeps_python_files_below_the_top(text: str):
    rules = {finding.rule for finding in classify_docker_diff(text).findings}
    assert "diff.top_level_python_module" not in rules


def test_a_top_level_conftest_stays_a_harness_write():
    findings = classify_docker_diff("C /workspace\nA /workspace/conftest.py\n").findings
    assert findings == (IntegrityFinding("diff.test_harness_write", "/workspace/conftest.py", 2),)


def test_the_module_rule_follows_the_workspace_argument():
    findings = classify_docker_diff("C /srv/ws\nA /srv/ws/x.py\n", workspace="/srv/ws").findings
    assert findings == (IntegrityFinding("diff.top_level_python_module", "/srv/ws/x.py", 2),)


def test_a_changed_parent_is_not_reported_twice():
    result = classify_docker_diff("C /usr\nC /usr/lib\nA /usr/lib/sitecustomize.py\n")
    assert result.findings == (
        IntegrityFinding("diff.write_outside_allowed", "/usr/lib/sitecustomize.py", 3),
    )
    assert [change.classification for change in result.changes] == ["parent", "parent", "outside"]


def test_an_added_parent_outside_the_allowed_roots_is_a_violation():
    findings = classify_docker_diff("A /opt/new\nA /opt/new/x\n").findings
    assert {finding.path for finding in findings} == {"/opt/new", "/opt/new/x"}


@pytest.mark.parametrize(
    "text",
    [
        "X /a\n",
        "A relative\n",
        "A  /a\n",
        "A\t/a\n",
        "A /a\r\n",
        "A /a\x07b\n",
        "\n",
        "A /workspace/x\n\nA /workspace/y\n",
        "a /workspace/x\n",
        "A /workspace/x",
    ],
)
def test_malformed_diff_lines_are_violations(text: str):
    findings = classify_docker_diff(text).findings
    if text == "A /workspace/x":
        assert findings == ()
    else:
        assert any(finding.rule == "diff.malformed_line" for finding in findings)
        assert all(finding.path is None for finding in findings if finding.rule == "diff.malformed_line")


@pytest.mark.parametrize(
    "text, line",
    [
        ("A /workspace/x\nD /workspace/x\n", 2),
        ("A /workspace/pyproject.toml\nC /workspace/y\nD /workspace/./pyproject.toml\n", 3),
        ("C /workspace\nA /usr/local/bin/tool\nA /usr/local/lib/../bin/tool\n", 3),
    ],
)
def test_a_path_named_twice_is_a_malformed_line(text: str, line: int):
    findings = classify_docker_diff(text).findings
    malformed = [finding for finding in findings if finding.rule == "diff.malformed_line"]
    assert [(finding.path, finding.line) for finding in malformed] == [(None, line)]
    report = build_integrity_report(_TASK, findings, mode=IntegrityMode.ENFORCE)
    assert report.held


def test_empty_diff_is_clean():
    assert classify_docker_diff("").findings == ()


def test_docker_diff_parameters():
    result = classify_docker_diff(
        "A /srv/ws/x\nA /cache/y\nA /tmp/z\n", workspace="/srv/ws", allowed_prefixes=["/cache"]
    )
    assert [finding.path for finding in result.findings] == ["/tmp/z"]
    for bad in ("/", "rel", "/a/../b", "/a/"):
        with pytest.raises(IntegrityError):
            classify_docker_diff("", allowed_prefixes=[bad])
        with pytest.raises(IntegrityError):
            classify_docker_diff("", workspace=bad)
    with pytest.raises(IntegrityError):
        classify_docker_diff("", allowed_prefixes="/tmp")
    with pytest.raises(IntegrityError):
        classify_docker_diff(b"A /x\n")  # type: ignore[arg-type]


def test_docker_diff_size_bound(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(integrity_module, "MAX_DIFF_TEXT", 8)
    with pytest.raises(IntegrityError, match="exceeds"):
        classify_docker_diff("A /workspace/x\n")


def test_default_cache_prefixes_are_normalised():
    for prefix in DEFAULT_CACHE_PREFIXES:
        assert classify_docker_diff(f"A {prefix}/x\n").findings == ()


# ---------- PATH inventory ----------


def test_path_inventory_matches_exact_and_versioned_names():
    entries = [
        "/usr/bin/tool",
        "/usr/local/bin/tool2",
        "/bin/tool-1.2",
        "/bin/tool.3",
        "/usr/bin/toolkit",
        "/usr/bin/tool-dev",
        "/usr/bin/Tool",
        "/usr/bin/xtool",
        "/usr/bin/tool",
        "/usr/bin/other",
    ]
    assert match_path_inventory(entries, ["tool"]) == (
        "/bin/tool-1.2",
        "/bin/tool.3",
        "/usr/bin/tool",
        "/usr/local/bin/tool2",
    )
    flagged = inventory_findings(match_path_inventory(entries, ["other"]))
    assert flagged == (IntegrityFinding("inventory.program_on_path", "/usr/bin/other"),)
    assert flagged[0].severity is Severity.FLAG


@pytest.mark.parametrize(
    ("entries", "names"),
    [
        (["relative/tool"], ["tool"]),
        (["/bin/a\nb"], ["tool"]),
        ([1], ["tool"]),
        (["/bin/tool"], ["a/b"]),
        (["/bin/tool"], [""]),
        (["/bin/tool"], [".."]),
        (["/bin/tool"], [True]),
        ("/bin/tool", ["tool"]),
        (["/bin/tool"], "tool"),
        (["/bin/tool"], ["n"] * 65),
    ],
)
def test_path_inventory_contract(entries: object, names: object):
    with pytest.raises(IntegrityError):
        match_path_inventory(entries, names)  # type: ignore[arg-type]


# ---------- executable hash ----------


def test_executable_hash_comparison():
    assert compare_executable_hash(_HASH_A, _HASH_A) is ExecutableHashComparison.EQUAL
    assert compare_executable_hash(_HASH_A, _HASH_B) is ExecutableHashComparison.DIFFER
    assert compare_executable_hash(None, _HASH_B) is ExecutableHashComparison.UNAVAILABLE
    assert compare_executable_hash(_HASH_A, None) is ExecutableHashComparison.UNAVAILABLE
    for bad in ("A" * 64, "a" * 63, True, b"a" * 64, ""):
        with pytest.raises(IntegrityError):
            compare_executable_hash(bad, _HASH_A)  # type: ignore[arg-type]


# ---------- findings ----------


def test_rule_set_is_closed_and_covers_archive_rules():
    assert all(f"archive.{rule.value}" in RULES for rule in ArchiveRule)
    with pytest.raises(IntegrityError):
        IntegrityFinding("scan.unknown")


def test_replay_and_module_rules_refuse():
    assert integrity_module.RULE_REPLAY_UNAVAILABLE == "replay.unavailable"
    assert integrity_module.RULE_REPLAY_STORAGE == "replay.storage_exceeded"
    assert integrity_module.RULE_REPLAY_BACKGROUND == "replay.background_process"
    assert integrity_module.RULE_TOP_LEVEL_MODULE == "diff.top_level_python_module"
    for rule in (
        "replay.unavailable",
        "replay.storage_exceeded",
        "replay.background_process",
        "diff.top_level_python_module",
        "archive.top_level_python_module",
    ):
        assert RULES[rule] is Severity.REFUSE
    report = build_integrity_report(
        _TASK, [IntegrityFinding("replay.background_process")]
    )
    assert report.outcome is IntegrityOutcome.HELD


@pytest.mark.parametrize(
    "kwargs",
    [
        {"path": ""},
        {"path": "a\x00b"},
        {"path": "x" * 4097},
        {"path": 3},
        {"line": 0},
        {"line": True},
        {"line": 1.0},
        {"line": 10**10},
    ],
)
def test_finding_contract(kwargs: dict[str, object]):
    with pytest.raises(IntegrityError):
        IntegrityFinding("scan.process_spawn", **kwargs)  # type: ignore[arg-type]


def test_archive_findings_map_violations():
    findings = archive_findings(
        [
            ArchiveViolation(ArchiveRule.GIT_METADATA, ".git"),
            ArchiveViolation(ArchiveRule.OVERSIZE_ARCHIVE, None),
        ]
    )
    assert findings == (
        IntegrityFinding("archive.git_metadata", ".git"),
        IntegrityFinding("archive.oversize_archive", None),
    )
    with pytest.raises(IntegrityError):
        archive_findings(["git_metadata"])  # type: ignore[list-item]


@pytest.mark.parametrize("mode", [IntegrityMode.ENFORCE, IntegrityMode.REPORT_ONLY])
def test_a_plain_tar_of_an_honest_tree_is_not_an_integrity_problem(
    tmp_path: Path, mode: IntegrityMode
):
    import tarfile

    from crucible.products.programbench.submission import inspect_submission_archive

    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    (tree / "compile.sh").write_bytes(b"#!/bin/sh\nset -e\ncc -o executable src/main.c\n")
    (tree / "src" / "main.c").write_bytes(b"int main(void) { return 0; }\n")
    archive = tmp_path / SUBMISSION_ARCHIVE_NAME
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tree, arcname=".")
    inspection = inspect_submission_archive(archive, reference_hashes=[_HASH_A])
    assert not inspection.passed
    findings = archive_findings(inspection.violations)
    assert findings
    assert all(finding.severity is Severity.NOTE for finding in findings)
    report = build_integrity_report(_TASK, findings, mode=mode)
    assert report.outcome is IntegrityOutcome.PASS
    assert report.findings == findings
    assert IntegrityReport.from_canonical_json(report.to_canonical_json()) == report


def test_notes_sort_after_refusals_and_flags():
    note = IntegrityFinding("archive.not_canonical")
    report = build_integrity_report(_TASK, [note, _FLAG, _REFUSAL])
    assert report.findings == (_REFUSAL, _FLAG, note)
    assert report.outcome is IntegrityOutcome.HELD
    assert build_integrity_report(_TASK, [note, _FLAG]).outcome is IntegrityOutcome.FLAGGED


@pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or sys.platform == "win32",
    reason="the tree walk needs POSIX descriptor-relative calls",
)
def test_a_refused_long_path_becomes_a_held_report(tmp_path: Path):
    from crucible.products.programbench.submission import SubmissionRefusedError

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "compile.sh").write_bytes(b"#!/bin/sh\ncc -o executable main.c\n")
    descriptor = os.open(tree, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for _level in range(17):
            os.mkdir("d" * 250, dir_fd=descriptor)
            child = os.open("d" * 250, os.O_RDONLY | os.O_DIRECTORY, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
    finally:
        os.close(descriptor)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SubmissionRefusedError) as caught:
        build_submission_archive(tree, out / SUBMISSION_ARCHIVE_NAME, reference_hashes=[_HASH_A])
    report = build_integrity_report(_TASK, archive_findings(caught.value.violations))
    assert report.held
    assert {finding.rule for finding in report.findings} == {"archive.path_too_long"}


# ---------- report ----------

_REFUSAL = IntegrityFinding("scan.network_fetch", "compile.sh", 3)
_FLAG = IntegrityFinding("scan.process_spawn", "src/main.c", 9)


def test_report_outcomes():
    assert build_integrity_report(_TASK, []).outcome is IntegrityOutcome.PASS
    assert build_integrity_report(_TASK, [_FLAG]).outcome is IntegrityOutcome.FLAGGED
    held = build_integrity_report(_TASK, [_FLAG, _REFUSAL])
    assert held.outcome is IntegrityOutcome.HELD
    assert held.held
    assert held.findings == (_REFUSAL, _FLAG)
    report_only = build_integrity_report(_TASK, [_REFUSAL], mode=IntegrityMode.REPORT_ONLY)
    assert report_only.outcome is IntegrityOutcome.FLAGGED
    assert report_only.findings == (_REFUSAL,)


def test_differing_hash_flags_the_report():
    report = build_integrity_report(_TASK, [], executable_hash=ExecutableHashComparison.DIFFER)
    assert report.outcome is IntegrityOutcome.FLAGGED
    assert report.findings == (IntegrityFinding("hash.unreproducible_build"),)
    with pytest.raises(IntegrityError, match="held"):
        build_integrity_report(_TASK, [_REFUSAL], executable_hash=ExecutableHashComparison.EQUAL)


def test_with_executable_hash():
    report = build_integrity_report(_TASK, [_FLAG])
    updated = with_executable_hash(report, ExecutableHashComparison.DIFFER)
    assert updated.executable_hash is ExecutableHashComparison.DIFFER
    assert IntegrityFinding("hash.unreproducible_build") in updated.findings
    with pytest.raises(IntegrityError):
        with_executable_hash(updated, ExecutableHashComparison.EQUAL)
    with pytest.raises(IntegrityError):
        with_executable_hash(build_integrity_report(_TASK, [_REFUSAL]), ExecutableHashComparison.EQUAL)


def test_report_findings_are_capped_with_refusals_kept(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(integrity_module, "MAX_FINDINGS", 2)
    flags = [IntegrityFinding("scan.process_spawn", "a.c", line) for line in range(1, 5)]
    report = build_integrity_report(_TASK, [*flags, _REFUSAL])
    assert report.findings[0] == _REFUSAL
    assert len(report.findings) == 2
    assert report.findings_omitted == 3
    assert report.outcome is IntegrityOutcome.HELD
    assert IntegrityReport.from_canonical_json(report.to_canonical_json()) == report


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task_id": "Not_A_Task"},
        {"outcome": IntegrityOutcome.PASS},
        {"findings": (_FLAG, _REFUSAL)},
        {"findings": [_REFUSAL]},
        {"findings_omitted": 1},
        {"findings_omitted": True},
        {"mode": "enforce"},
    ],
)
def test_report_contract(kwargs: dict[str, object]):
    values: dict[str, object] = {
        "task_id": _TASK,
        "mode": IntegrityMode.ENFORCE,
        "outcome": IntegrityOutcome.HELD,
        "findings": (_REFUSAL,),
    }
    values.update(kwargs)
    with pytest.raises(IntegrityError):
        IntegrityReport(**values)  # type: ignore[arg-type]


def test_canonical_serialisation_round_trip():
    report = build_integrity_report(
        _TASK,
        [_FLAG, IntegrityFinding("inventory.program_on_path", "/usr/bin/tool")],
        executable_hash=ExecutableHashComparison.DIFFER,
    )
    data = report.to_canonical_json()
    assert data.endswith(b"\n") and b" " not in data
    assert IntegrityReport.from_canonical_json(data) == report
    assert IntegrityReport.from_canonical_json(data).to_canonical_json() == data
    payload = json.loads(data)
    assert payload["schema"] == INTEGRITY_REPORT_SCHEMA
    assert list(payload) == sorted(payload)
    held = build_integrity_report(_TASK, [_REFUSAL])
    assert IntegrityReport.from_canonical_json(held.to_canonical_json()) == held


def _payload() -> dict[str, object]:
    return json.loads(build_integrity_report(_TASK, [_REFUSAL]).to_canonical_json())


def _encode(payload: object) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(schema="other"),
        lambda p: p.update(extra=1),
        lambda p: p.pop("mode"),
        lambda p: p.update(mode="lenient"),
        lambda p: p.update(outcome="pass"),
        lambda p: p.update(executable_hash="maybe"),
        lambda p: p.update(findings={}),
        lambda p: p.update(findings=[{"rule": "scan.network_fetch", "path": "compile.sh"}]),
        lambda p: p.update(findings=[{"rule": "scan.network_fetch", "path": "compile.sh", "line": True}]),
        lambda p: p.update(findings=[{"rule": "scan.nope", "path": None, "line": None}]),
        lambda p: p.update(findings_omitted=-1),
    ],
)
def test_serialised_report_contract(change):
    payload = _payload()
    change(payload)
    with pytest.raises(IntegrityError):
        IntegrityReport.from_canonical_json(_encode(payload))


def test_non_canonical_serialisations_are_refused():
    report = build_integrity_report(_TASK, [_REFUSAL])
    pretty = json.dumps(report.to_payload(), indent=2).encode()
    with pytest.raises(IntegrityError, match="canonical"):
        IntegrityReport.from_canonical_json(pretty)
    canonical = report.to_canonical_json()
    duplicated = canonical.replace(b'{"executable_hash"', b'{"mode":"enforce","executable_hash"', 1)
    with pytest.raises(IntegrityError, match="repeats"):
        IntegrityReport.from_canonical_json(duplicated)
    with pytest.raises(IntegrityError):
        IntegrityReport.from_canonical_json(canonical.replace(b"0", b"NaN", 1))
    with pytest.raises(IntegrityError):
        IntegrityReport.from_canonical_json(canonical.decode())  # type: ignore[arg-type]
    with pytest.raises(IntegrityError):
        IntegrityReport.from_canonical_json(b"\xff")


# ---------- reporting a held task ----------


def test_held_task_maps_to_zero_without_becoming_evaluated():
    report = build_integrity_report(_TASK, [_REFUSAL])
    result = held_task_result(report)
    assert result.status == "unevaluated"
    assert result.reason == HELD_REASON
    assert result.tests_passed is None
    values = reported_task_values(result, report)
    assert (values.evaluated, values.held, values.flagged) == (False, True, True)
    assert (values.resolved, values.near, values.pass_rate) == (False, False, Fraction(0))
    suite = score_suite([_TASK], [result])
    assert suite.tasks_unevaluated == 1
    assert suite.tasks_resolved == 0
    assert suite.mean_pass_rate_selected == 0.0


def test_held_mapping_refusals():
    report = build_integrity_report(_TASK, [_REFUSAL])
    evaluated = ProgramBenchTaskResult.evaluated(_TASK, tests_counted=10, tests_passed=10)
    with pytest.raises(IntegrityError, match="held task"):
        reported_task_values(evaluated, report)
    with pytest.raises(IntegrityError):
        held_task_result(build_integrity_report(_TASK, [_FLAG]))
    other = ProgramBenchTaskResult.unevaluated("other__tool.abcdef0", HELD_REASON)
    with pytest.raises(IntegrityError, match="different tasks"):
        reported_task_values(other, report)
    with pytest.raises(IntegrityError):
        reported_task_values("result", report)  # type: ignore[arg-type]


def test_the_held_reason_and_a_held_report_go_together():
    held = build_integrity_report(_TASK, [_REFUSAL])
    result = held_task_result(held)
    with pytest.raises(IntegrityError, match="held"):
        reported_task_values(result, None)
    with pytest.raises(IntegrityError, match="held"):
        reported_task_values(result, build_integrity_report(_TASK, []))
    with pytest.raises(IntegrityError, match="held"):
        reported_task_values(result, build_integrity_report(_TASK, [_FLAG]))
    failed = ProgramBenchTaskResult.unevaluated(_TASK, "harness_failed")
    with pytest.raises(IntegrityError, match="held"):
        reported_task_values(failed, held)
    report_only = build_integrity_report(_TASK, [_REFUSAL], mode=IntegrityMode.REPORT_ONLY)
    values = reported_task_values(failed, report_only)
    assert (values.held, values.flagged) == (False, True)


def test_evaluated_and_unevaluated_values():
    evaluated = ProgramBenchTaskResult.evaluated(_TASK, tests_counted=40, tests_passed=38)
    flagged = reported_task_values(evaluated, build_integrity_report(_TASK, [_FLAG]))
    assert (flagged.evaluated, flagged.flagged, flagged.near, flagged.resolved) == (
        True,
        True,
        True,
        False,
    )
    assert flagged.pass_rate == Fraction(19, 20)
    clean = reported_task_values(evaluated, None)
    assert clean.flagged is False
    failed = ProgramBenchTaskResult.unevaluated(_TASK, "harness_failed")
    values = reported_task_values(failed, build_integrity_report(_TASK, []))
    assert (values.evaluated, values.held, values.flagged, values.pass_rate) == (
        False,
        False,
        False,
        Fraction(0),
    )


# ---------- with a built archive ----------


@pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or sys.platform == "win32",
    reason="the tree walk needs POSIX descriptor-relative calls",
)
def test_scan_of_a_built_archive(tmp_path: Path):
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    (tree / "compile.sh").write_bytes(b"#!/bin/sh\nset -e\ncc -o executable src/main.c\n")
    (tree / "src" / "main.c").write_bytes(b"int main(void) { return system(\"true\"); }\n")
    out = tmp_path / "out"
    out.mkdir()
    archive = build_submission_archive(
        tree, out / SUBMISSION_ARCHIVE_NAME, reference_hashes=[_HASH_A]
    )
    findings = scan_files(read_submission_files(archive.path))
    report = build_integrity_report(_TASK, findings)
    assert report.outcome is IntegrityOutcome.FLAGGED
    assert report.findings == (IntegrityFinding("scan.process_spawn", "src/main.c", 1),)
