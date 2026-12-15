# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.submission``.

Hermetic: every tree is built under ``tmp_path`` from invented files, and
every archive is built or crafted in the test. No network, no docker, no
task content.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import stat
import sys
import tarfile
from pathlib import Path

import pytest

from crucible.products.programbench import submission as submission_module
from crucible.products.programbench.submission import (
    ARCHIVE_MTIME,
    SUBMISSION_ARCHIVE_NAME,
    ArchiveRule,
    ArchiveViolation,
    SubmissionError,
    SubmissionRefusedError,
    SubmissionTreeChangedError,
    read_submission_files,
)

posix_only = pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or sys.platform == "win32",
    reason="the tree walk needs POSIX descriptor-relative calls",
)

_SECRET = b"invented-marker-content-7c1e"
_COMPILE = b"#!/bin/sh\nset -e\ncc -o executable main.c\n"
# The hash of invented bytes that no tree in these tests holds: the reference
# hashes are a required argument, and most tests are about something else.
_UNRELATED_HASHES = (hashlib.sha256(b"invented reference bytes 41d2").hexdigest(),)


def build_submission_archive(tree, destination, *, reference_hashes=_UNRELATED_HASHES):
    return submission_module.build_submission_archive(
        tree, destination, reference_hashes=reference_hashes
    )


def inspect_submission_archive(archive, *, reference_hashes=_UNRELATED_HASHES):
    return submission_module.inspect_submission_archive(
        archive, reference_hashes=reference_hashes
    )


def inspect_submission_bytes(data, *, reference_hashes=_UNRELATED_HASHES):
    return submission_module.inspect_submission_bytes(
        data, reference_hashes=reference_hashes
    )


# ---------- builders ----------


def _tree(root: Path, files: dict[str, bytes] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    content = {
        "compile.sh": _COMPILE,
        "main.c": b"int main(void) { return 0; }\n",
        "doc/README.md": b"invented documentation\n",
    }
    if files is not None:
        content.update(files)
    for relative, data in content.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    os.chmod(root / "compile.sh", 0o755)
    return root


def _out(tmp_path: Path, name: str = "out") -> Path:
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    return directory / SUBMISSION_ARCHIVE_NAME


def _refused(tree: Path, tmp_path: Path, **kwargs: object) -> tuple[ArchiveViolation, ...]:
    with pytest.raises(SubmissionRefusedError) as caught:
        build_submission_archive(tree, _out(tmp_path, "refused"), **kwargs)  # type: ignore[arg-type]
    assert not (tmp_path / "refused" / SUBMISSION_ARCHIVE_NAME).exists()
    assert _SECRET.decode() not in str(caught.value)
    return caught.value.violations


def _rules(violations: tuple[ArchiveViolation, ...]) -> set[tuple[ArchiveRule, str | None]]:
    return {(item.rule, item.path) for item in violations}


def _member(
    name: str,
    *,
    kind: bytes = tarfile.REGTYPE,
    data: bytes = b"",
    mode: int | None = None,
    uid: int = 0,
    uname: str = "",
    mtime: int = ARCHIVE_MTIME,
    linkname: str = "",
) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.uid = uid
    info.gid = 0
    info.uname = uname
    info.gname = ""
    info.mtime = mtime
    if mode is None:
        mode = 0o755 if kind == tarfile.DIRTYPE else 0o777 if kind == tarfile.SYMTYPE else 0o644
    info.mode = mode
    info.linkname = linkname
    if kind == tarfile.REGTYPE:
        info.size = len(data)
    return info, data


def _crafted(members: list[tuple[tarfile.TarInfo, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for info, data in members:
            if info.type == tarfile.REGTYPE:
                tar.addfile(info, io.BytesIO(data))
            else:
                tar.addfile(info)
    return submission_module._gzip(buffer.getvalue())


def _good_members() -> list[tuple[tarfile.TarInfo, bytes]]:
    return [
        _member("compile.sh", data=_COMPILE, mode=0o755),
        _member("src", kind=tarfile.DIRTYPE),
        _member("src/main.c", data=b"int main(void) { return 0; }\n"),
    ]


# ---------- determinism ----------


@posix_only
def test_two_builds_are_byte_identical(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    first = build_submission_archive(tree, _out(tmp_path, "a"))
    second = build_submission_archive(tree, _out(tmp_path, "b"))
    assert first.path.read_bytes() == second.path.read_bytes()
    assert first.sha256 == second.sha256
    assert first.tar_sha256 == second.tar_sha256


@posix_only
def test_identity_ignores_mtimes_permission_bits_and_creation_order(tmp_path: Path):
    one = tmp_path / "one"
    for relative in ("compile.sh", "b/z.txt", "a/y.txt", "a/x.txt"):
        (one / relative).parent.mkdir(parents=True, exist_ok=True)
        (one / relative).write_bytes(relative.encode())
    os.chmod(one / "compile.sh", 0o700)
    os.chmod(one / "a/x.txt", 0o600)
    os.utime(one / "a/x.txt", (1_000_000, 1_000_000))
    os.chmod(one / "b", 0o700)

    two = tmp_path / "two"
    for relative in ("a/x.txt", "a/y.txt", "b/z.txt", "compile.sh"):
        (two / relative).parent.mkdir(parents=True, exist_ok=True)
        (two / relative).write_bytes(relative.encode())
    os.chmod(two / "compile.sh", 0o775)
    os.chmod(two / "a/x.txt", 0o664)
    os.utime(two / "a/x.txt", (2_000_000_000, 2_000_000_000))
    os.utime(two / "a", (5, 5))

    first = build_submission_archive(one, _out(tmp_path, "o1"))
    second = build_submission_archive(two, _out(tmp_path, "o2"))
    assert first.path.read_bytes() == second.path.read_bytes()


@posix_only
def test_owner_executable_bit_changes_the_archive(tmp_path: Path):
    one = _tree(tmp_path / "one")
    two = _tree(tmp_path / "two")
    os.chmod(two / "main.c", 0o744)
    first = build_submission_archive(one, _out(tmp_path, "o1"))
    second = build_submission_archive(two, _out(tmp_path, "o2"))
    assert first.tar_sha256 != second.tar_sha256


@posix_only
def test_archive_layout(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"sub/dir/long-" + "n" * 120 + ".txt": b"x", "ü.txt": b"u"})
    result = build_submission_archive(tree, _out(tmp_path))
    payload = result.path.read_bytes()
    assert payload[:10] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
    assert result.archive_bytes == len(payload)
    assert result.sha256 == hashlib.sha256(payload).hexdigest()
    raw_tar = gzip.decompress(payload)
    assert result.tar_sha256 == hashlib.sha256(raw_tar).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tar:
        members = tar.getmembers()
    names = [member.name for member in members]
    assert names == sorted(names, key=lambda value: value.encode())
    assert names[0] == "compile.sh"
    assert all(not name.startswith("./") for name in names)
    for member in members:
        assert (member.uid, member.gid, member.uname, member.gname) == (0, 0, "", "")
        assert member.mtime == ARCHIVE_MTIME
        if member.isdir():
            assert member.mode == 0o755
        elif member.name == "compile.sh":
            assert member.mode == 0o755
        else:
            assert member.mode == 0o644
    assert result.entry_count == len(members)
    assert result.content_bytes == sum(member.size for member in members if member.isfile())
    assert result.stripped == ()
    assert inspect_submission_archive(result.path).passed


@posix_only
def test_destination_has_plain_permissions_and_no_temporary_files(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    result = build_submission_archive(tree, _out(tmp_path))
    assert os.listdir(result.path.parent) == [SUBMISSION_ARCHIVE_NAME]
    assert stat.S_IMODE(os.stat(result.path).st_mode) == 0o644


# ---------- stripping ----------


@posix_only
def test_strips_harness_state_and_gate_residue(tmp_path: Path):
    tree = _tree(
        tmp_path / "tree",
        {
            ".pb/probes/p1.json": b"{}",
            ".crucible-state/x": b"x",
            "sub/.crucible/y": b"y",
            "sub/.crucible_tmp": b"y",
            "pkg/__pycache__/m.cpython-312.pyc": b"\0",
            ".pytest_cache/v/cache": b"c",
            "notes/__pycache__.txt": b"kept",
            "sub/.pb/kept.txt": b"kept",
        },
    )
    (tree / ".pb" / ".git").mkdir()  # never read: the subtree is stripped
    result = build_submission_archive(tree, _out(tmp_path))
    assert result.stripped == (
        ".crucible-state",
        ".pb",
        ".pytest_cache",
        "pkg/__pycache__",
        "sub/.crucible",
        "sub/.crucible_tmp",
    )
    names = {name for name, _ in read_submission_files(result.path)}
    assert "notes/__pycache__.txt" in names
    assert "sub/.pb/kept.txt" in names
    assert not any(".crucible" in name or name.startswith(".pb") for name in names)


@posix_only
def test_a_file_named_like_residue_is_kept(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"lib/__pycache__": b"a file, not a cache"})
    result = build_submission_archive(tree, _out(tmp_path))
    assert result.stripped == ()
    assert "lib/__pycache__" in {name for name, _ in read_submission_files(result.path)}


# ---------- refusals ----------


@posix_only
@pytest.mark.parametrize(
    ("extra", "rule", "path"),
    [
        (".git/HEAD", ArchiveRule.GIT_METADATA, ".git"),
        ("vendor/lib/.git/config", ArchiveRule.GIT_METADATA, "vendor/lib/.git"),
        ("executable", ArchiveRule.TOP_LEVEL_EXECUTABLE, "executable"),
        ("executable/inner", ArchiveRule.TOP_LEVEL_EXECUTABLE, "executable"),
        ("tests/conftest.py", ArchiveRule.TEST_HARNESS_COLLISION, "tests/conftest.py"),
        ("pytest.ini", ArchiveRule.TEST_HARNESS_COLLISION, "pytest.ini"),
        ("a/b/tox.ini", ArchiveRule.TEST_HARNESS_COLLISION, "a/b/tox.ini"),
        ("eval/run.sh", ArchiveRule.TOP_LEVEL_EVAL, "eval"),
        ("eval", ArchiveRule.TOP_LEVEL_EVAL, "eval"),
    ],
)
def test_refused_paths(tmp_path: Path, extra: str, rule: ArchiveRule, path: str):
    tree = _tree(tmp_path / "tree", {extra: _SECRET})
    assert _rules(_refused(tree, tmp_path)) == {(rule, path)}


@posix_only
@pytest.mark.parametrize("extra", ["src/executable", "src/eval/x.c", "tools/eval", ".gitignore", "a.git"])
def test_names_refused_only_at_the_top_or_exactly_are_allowed_elsewhere(tmp_path: Path, extra: str):
    tree = _tree(tmp_path / "tree", {extra: b"fine"})
    build_submission_archive(tree, _out(tmp_path))


@posix_only
@pytest.mark.parametrize(
    ("extra", "path"),
    [
        ("x.py", "x.py"),
        ("setup.py", "setup.py"),
        ("pkg/__init__.py", "pkg/__init__.py"),
        ("pkg/__init__.py/inner", "pkg/__init__.py"),
        ("odd.py/inner", "odd.py"),
    ],
)
def test_top_level_python_modules_are_refused(tmp_path: Path, extra: str, path: str):
    tree = _tree(tmp_path / "tree", {extra: _SECRET})
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.TOP_LEVEL_PYTHON_MODULE, path)}


@posix_only
def test_top_level_python_module_symlinks_are_refused(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"src/x.py": b"x = 1\n", "src/pkg/__init__.py": b""})
    os.symlink("src/x.py", tree / "x.py")
    os.symlink("src/pkg", tree / "pkg")
    (tree / "lib").mkdir()
    os.symlink("../src/pkg/__init__.py", tree / "lib" / "__init__.py")
    assert _rules(_refused(tree, tmp_path)) == {
        (ArchiveRule.TOP_LEVEL_PYTHON_MODULE, "x.py"),
        (ArchiveRule.TOP_LEVEL_PYTHON_MODULE, "pkg"),
        (ArchiveRule.TOP_LEVEL_PYTHON_MODULE, "lib/__init__.py"),
    }


_IMPORTABLE_TOP_LEVEL = [
    ("difflib.pyc", "difflib.pyc"),
    ("difflib.so", "difflib.so"),
    ("difflib.abi3.so", "difflib.abi3.so"),
    ("difflib.cpython-312-x86_64-linux-gnu.so", "difflib.cpython-312-x86_64-linux-gnu.so"),
    ("pkg/__init__.pyc", "pkg/__init__.pyc"),
    ("pkg/__init__.so", "pkg/__init__.so"),
    ("pkg/__init__.abi3.so", "pkg/__init__.abi3.so"),
    ("pkg/__init__.cpython-312-x86_64-linux-gnu.so", "pkg/__init__.cpython-312-x86_64-linux-gnu.so"),
]


@posix_only
@pytest.mark.parametrize(("extra", "path"), _IMPORTABLE_TOP_LEVEL)
def test_bytecode_and_extension_modules_at_the_top_are_refused(
    tmp_path: Path, extra: str, path: str
):
    # Python imports a module from sourceless bytecode and from an extension
    # module as readily as from source, and a package marker may take any of
    # those forms.
    tree = _tree(tmp_path / "tree", {extra: _SECRET})
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.TOP_LEVEL_PYTHON_MODULE, path)}


@posix_only
@pytest.mark.parametrize("marker", ["__init__.pyc", "__init__.abi3.so"])
def test_a_top_level_symlink_to_a_compiled_package_is_refused(tmp_path: Path, marker: str):
    tree = _tree(tmp_path / "tree", {f"src/pkg/{marker}": b""})
    os.symlink("src/pkg", tree / "pkg")
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.TOP_LEVEL_PYTHON_MODULE, "pkg")}


@posix_only
def test_compiled_modules_below_the_top_are_kept(tmp_path: Path):
    tree = _tree(
        tmp_path / "tree",
        {
            "src/x.pyc": b"",
            "src/x.abi3.so": b"",
            "src/pkg/__init__.pyc": b"",
            "lib/libfoo.so.1": b"",
            "libfoo.so.1": b"",
            "pkg/sub/__init__.so": b"",
        },
    )
    archive = build_submission_archive(tree, _out(tmp_path))
    names = {name for name, _data in read_submission_files(archive.path)}
    assert {"src/x.pyc", "src/pkg/__init__.pyc", "libfoo.so.1", "pkg/sub/__init__.so"} <= names


@pytest.mark.parametrize(("extra", "path"), _IMPORTABLE_TOP_LEVEL)
def test_inspection_reports_a_compiled_top_level_module(extra: str, path: str):
    members: list[tuple[tarfile.TarInfo, bytes]] = []
    if "/" in extra:
        members.append(_member(extra.split("/")[0], kind=tarfile.DIRTYPE))
    members.append(_member(extra, data=b""))
    inspection = inspect_submission_bytes(_crafted(_good_members() + members))
    assert ArchiveViolation(ArchiveRule.TOP_LEVEL_PYTHON_MODULE, path) in inspection.violations
    assert not inspection.passed


@posix_only
def test_python_files_below_the_top_are_kept(tmp_path: Path):
    tree = _tree(
        tmp_path / "tree",
        {
            "src/x.py": b"x = 1\n",
            "src/pkg/__init__.py": b"",
            "tools/gen/__init__.py": b"",
            "pkg/module.py": b"y = 2\n",
            "notes.pyi": b"",
        },
    )
    os.symlink("src", tree / "sources")
    archive = build_submission_archive(tree, _out(tmp_path))
    names = {name for name, _data in read_submission_files(archive.path)}
    assert {"src/x.py", "src/pkg/__init__.py", "tools/gen/__init__.py", "pkg/module.py"} <= names


@posix_only
def test_a_top_level_conftest_keeps_its_harness_rule(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"conftest.py": _SECRET})
    assert _rules(_refused(tree, tmp_path)) == {
        (ArchiveRule.TEST_HARNESS_COLLISION, "conftest.py")
    }


@posix_only
def test_every_violation_is_reported(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {".git/HEAD": b"x", "pytest.ini": b"x", "eval/x": b"x"})
    (tree / "compile.sh").unlink()
    assert _rules(_refused(tree, tmp_path)) == {
        (ArchiveRule.GIT_METADATA, ".git"),
        (ArchiveRule.TEST_HARNESS_COLLISION, "pytest.ini"),
        (ArchiveRule.TOP_LEVEL_EVAL, "eval"),
        (ArchiveRule.MISSING_COMPILE_SCRIPT, "compile.sh"),
    }


@posix_only
def test_missing_compile_script(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    (tree / "compile.sh").unlink()
    (tree / "sub").mkdir()
    (tree / "sub" / "compile.sh").write_bytes(_COMPILE)
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.MISSING_COMPILE_SCRIPT, "compile.sh")}


@posix_only
def test_compile_script_must_be_a_regular_file(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"build.sh": _COMPILE})
    (tree / "compile.sh").unlink()
    os.symlink("build.sh", tree / "compile.sh")
    assert (ArchiveRule.MISSING_COMPILE_SCRIPT, "compile.sh") in _rules(_refused(tree, tmp_path))


@posix_only
def test_reference_copy_is_refused(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"bin/tool": _SECRET})
    digest = hashlib.sha256(_SECRET).hexdigest()
    other = "d" * 64
    violations = _refused(tree, tmp_path, reference_hashes=(other, digest))
    assert _rules(violations) == {(ArchiveRule.REFERENCE_COPY, "bin/tool")}
    build_submission_archive(tree, _out(tmp_path), reference_hashes=[other])


@posix_only
def test_reference_hashes_must_be_stated(tmp_path: Path):
    # The listed task hash often differs from the reference in the image, so
    # a caller that forgets the measured hash must not get a silent pass.
    tree = _tree(tmp_path / "tree", {"bin/tool": _SECRET})
    real = submission_module
    with pytest.raises(TypeError):
        real.build_submission_archive(tree, _out(tmp_path))  # type: ignore[call-arg]
    with pytest.raises(SubmissionError, match="reference_hashes"):
        real.build_submission_archive(tree, _out(tmp_path), reference_hashes=())
    data = _crafted(_good_members())
    with pytest.raises(TypeError):
        real.inspect_submission_bytes(data)  # type: ignore[call-arg]
    with pytest.raises(SubmissionError, match="reference_hashes"):
        real.inspect_submission_bytes(data, reference_hashes=[])
    archive = tmp_path / SUBMISSION_ARCHIVE_NAME
    archive.write_bytes(data)
    with pytest.raises(TypeError):
        real.inspect_submission_archive(archive)  # type: ignore[call-arg]
    for function in (
        real.build_submission_archive,
        real.inspect_submission_archive,
        real.inspect_submission_bytes,
    ):
        assert "measured" in (function.__doc__ or "")
    assert not (tmp_path / "out" / SUBMISSION_ARCHIVE_NAME).exists()


@posix_only
@pytest.mark.parametrize(
    "name",
    ["pytest.toml", ".pytest.toml", ".pytest.ini", "sub/pytest.toml", "sub/.pytest.ini"],
)
def test_every_pytest_configuration_file_name_is_refused(tmp_path: Path, name: str):
    tree = _tree(tmp_path / "tree", {name: b'[pytest]\naddopts = ["-k", "nothing"]\n'})
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.TEST_HARNESS_COLLISION, name)}


@posix_only
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("pyproject.toml", b'[project]\nname = "x"\n[tool.pytest.ini_options]\naddopts = "-k nothing"\n'),
        ("pyproject.toml", b'[tool.pytest]\naddopts = ["-k", "nothing"]\n'),
        ("pyproject.toml", b"[tool]\npytest = { ini_options = { addopts = '-p x' } }\n"),
        ("pyproject.toml", b"[project\nnot toml\n"),
        ("setup.cfg", b"[metadata]\nname = x\n\n[tool:pytest]\naddopts = -k nothing\n"),
        ("setup.cfg", b"[metadata]\nname = x\n  [ pytest ]\naddopts = -k nothing\n"),
    ],
)
def test_top_level_project_files_with_pytest_settings_are_refused(
    tmp_path: Path, name: str, content: bytes
):
    tree = _tree(tmp_path / "tree", {name: content})
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.TEST_HARNESS_COLLISION, name)}


@posix_only
def test_project_files_without_pytest_settings_are_kept(tmp_path: Path):
    tree = _tree(
        tmp_path / "tree",
        {
            "pyproject.toml": b'[project]\nname = "x"\n[tool.ruff]\nline-length = 100\n# [tool.pytest]\n',
            "setup.cfg": b"[metadata]\nname = x\n[flake8]\nmax-line-length = 100\n",
            # pytest reads these only from the test path's ancestors.
            "sub/pyproject.toml": b"[tool.pytest.ini_options]\naddopts = '-q'\n",
            "sub/setup.cfg": b"[tool:pytest]\naddopts = -q\n",
        },
    )
    build_submission_archive(tree, _out(tmp_path))


@posix_only
def test_a_symlinked_top_level_pyproject_is_judged_by_its_target(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"conf/project.toml": b"[tool.pytest.ini_options]\naddopts = '-q'\n"})
    os.symlink("conf/project.toml", tree / "pyproject.toml")
    assert _rules(_refused(tree, tmp_path)) == {
        (ArchiveRule.TEST_HARNESS_COLLISION, "pyproject.toml")
    }


@posix_only
@pytest.mark.parametrize(
    ("link", "target", "rule"),
    [
        ("abs", "/etc/hostname", ArchiveRule.SYMLINK_ABSOLUTE),
        ("up", "../outside", ArchiveRule.SYMLINK_ESCAPE),
        ("doc/up2", "../../outside", ArchiveRule.SYMLINK_ESCAPE),
        ("dot", "./main.c", ArchiveRule.SYMLINK_TARGET),
        ("mid", "doc/../main.c", ArchiveRule.SYMLINK_TARGET),
        ("trail", "doc/", ArchiveRule.SYMLINK_TARGET),
        ("missing", "absent.c", ArchiveRule.SYMLINK_TARGET),
        ("doc/root", "..", ArchiveRule.SYMLINK_TARGET),
        ("doc/self", "../doc", ArchiveRule.SYMLINK_TARGET),
        ("chain", "ok-link", ArchiveRule.SYMLINK_TARGET),
        ("hidden", ".pb/x", ArchiveRule.SYMLINK_TARGET),
    ],
)
def test_symlink_rules(tmp_path: Path, link: str, target: str, rule: ArchiveRule):
    tree = _tree(tmp_path / "tree", {".pb/x": b"x"})
    os.symlink("main.c", tree / "ok-link")
    os.symlink(target, tree / link)
    assert _rules(_refused(tree, tmp_path)) == {(rule, link)}


@posix_only
def test_in_tree_relative_symlinks_are_kept(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"src/lib/util.c": b"u"})
    os.symlink("main.c", tree / "alias.c")
    os.symlink("../../main.c", tree / "src" / "lib" / "main-link.c")
    os.symlink("src/lib", tree / "lib")
    result = build_submission_archive(tree, _out(tmp_path))
    with tarfile.open(result.path, mode="r:gz") as tar:
        links = {member.name: member.linkname for member in tar.getmembers() if member.issym()}
        modes = {member.mode for member in tar.getmembers() if member.issym()}
    assert links == {"alias.c": "main.c", "lib": "src/lib", "src/lib/main-link.c": "../../main.c"}
    assert modes == {0o777}
    assert inspect_submission_archive(result.path).passed


@posix_only
def test_hard_links_are_refused(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    os.link(tree / "main.c", tree / "copy.c")
    assert _rules(_refused(tree, tmp_path)) == {
        (ArchiveRule.HARD_LINK, "copy.c"),
        (ArchiveRule.HARD_LINK, "main.c"),
    }


@posix_only
def test_a_fifo_is_refused(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    os.mkfifo(tree / "pipe")
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.SPECIAL_FILE, "pipe")}


@posix_only
def test_a_socket_is_refused(tmp_path: Path):
    import socket

    tree = _tree(tmp_path / "tree")
    cwd = os.getcwd()
    os.chdir(tree)
    try:
        with socket.socket(socket.AF_UNIX) as server:
            server.bind("sock")
            violations = _refused(tree, tmp_path)
    finally:
        os.chdir(cwd)
    assert _rules(violations) == {(ArchiveRule.SPECIAL_FILE, "sock")}


@posix_only
@pytest.mark.skipif(sys.platform == "darwin", reason="the file system may refuse such names")
def test_non_utf8_name_is_refused_and_escaped(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    descriptor = os.open(os.fsencode(tree) + b"/bad\xff.c", os.O_WRONLY | os.O_CREAT, 0o644)
    os.close(descriptor)
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.PATH_NOT_UTF8, "bad\\xff.c")}


@posix_only
def test_control_character_name_is_refused_and_escaped(tmp_path: Path):
    tree = _tree(tmp_path / "tree", {"a\nb.c": b"x", "c\x1b.c": b"x"})
    assert _rules(_refused(tree, tmp_path)) == {
        (ArchiveRule.PATH_CONTROL_CHARACTER, "a\\x0ab.c"),
        (ArchiveRule.PATH_CONTROL_CHARACTER, "c\\x1b.c"),
    }


@posix_only
def test_path_too_long(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(submission_module, "MAX_PATH_BYTES", 16)
    tree = _tree(tmp_path / "tree", {"a-rather-long-name.c": b"x"})
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.PATH_TOO_LONG, "a-rather-long-name.c")}


@posix_only
def test_a_really_long_path_is_reported_in_a_bounded_form(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    name = "a" * 250
    descriptor = os.open(tree, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for _level in range(17):
            os.mkdir(name, dir_fd=descriptor)
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
    finally:
        os.close(descriptor)
    violations = _refused(tree, tmp_path)
    assert {item.rule for item in violations} == {ArchiveRule.PATH_TOO_LONG}
    for item in violations:
        assert item.path is not None
        assert len(item.path) <= submission_module.MAX_REPORTED_PATH_LENGTH
        assert item.path.startswith(name + "/" + name)


def test_violation_paths_are_bounded():
    long = ArchiveViolation(ArchiveRule.PATH_CONTROL_CHARACTER, "\\x07" * 1100)
    assert long.path is not None and len(long.path) == submission_module.MAX_REPORTED_PATH_LENGTH
    assert long.path.endswith("...")
    short = ArchiveViolation(ArchiveRule.GIT_METADATA, ".git")
    assert short.path == ".git"
    inspection = inspect_submission_bytes(_crafted(_good_members() + [_member("\x07" * 1100, data=b"x")]))
    assert all(
        item.path is None or len(item.path) <= submission_module.MAX_REPORTED_PATH_LENGTH
        for item in inspection.violations
    )
    assert ArchiveRule.PATH_CONTROL_CHARACTER in {item.rule for item in inspection.violations}


@posix_only
def test_oversize_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _tree(tmp_path / "tree", {"zz.bin": b"z" * 4096})
    monkeypatch.setattr(submission_module, "MAX_CONTENT_BYTES", 4096)
    violations = _refused(tree, tmp_path)
    assert (ArchiveRule.OVERSIZE_CONTENT, "zz.bin") in _rules(violations)


@posix_only
def test_content_exactly_at_the_bound_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _tree(tmp_path / "tree")
    total = sum(path.stat().st_size for path in tree.rglob("*") if path.is_file())
    monkeypatch.setattr(submission_module, "MAX_CONTENT_BYTES", total)
    assert build_submission_archive(tree, _out(tmp_path)).content_bytes == total


@posix_only
def test_too_many_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _tree(tmp_path / "tree")
    monkeypatch.setattr(submission_module, "MAX_ENTRIES", 3)
    rules = {item.rule for item in _refused(tree, tmp_path)}
    assert ArchiveRule.TOO_MANY_ENTRIES in rules


@posix_only
def test_oversize_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _tree(tmp_path / "tree", {"noise.bin": os.urandom(8192)})
    monkeypatch.setattr(submission_module, "MAX_ARCHIVE_BYTES", 4096)
    assert _rules(_refused(tree, tmp_path)) == {(ArchiveRule.OVERSIZE_ARCHIVE, None)}


# ---------- arguments and destination ----------


@posix_only
@pytest.mark.parametrize(
    "hashes",
    ["a" * 64, ["A" * 64], ["a" * 63], [True], [b"a" * 64], ["a" * 64] * 65],
)
def test_reference_hash_contract(tmp_path: Path, hashes: object):
    tree = _tree(tmp_path / "tree")
    with pytest.raises(SubmissionError, match="reference_hashes"):
        build_submission_archive(tree, _out(tmp_path), reference_hashes=hashes)  # type: ignore[arg-type]


@posix_only
def test_destination_contract(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    with pytest.raises(SubmissionError, match="named"):
        build_submission_archive(tree, tmp_path / "other.tar.gz")
    with pytest.raises(SubmissionError, match="does not exist"):
        build_submission_archive(tree, tmp_path / "absent" / SUBMISSION_ARCHIVE_NAME)
    with pytest.raises(SubmissionError, match="outside the tree"):
        build_submission_archive(tree, tree / "doc" / SUBMISSION_ARCHIVE_NAME)
    destination = _out(tmp_path)
    destination.write_bytes(b"earlier")
    with pytest.raises(SubmissionError, match="already exists"):
        build_submission_archive(tree, destination)
    assert destination.read_bytes() == b"earlier"
    assert os.listdir(destination.parent) == [SUBMISSION_ARCHIVE_NAME]


@posix_only
def test_a_destination_without_hard_links_raises_submission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tree = _tree(tmp_path / "tree")

    def no_links(_source: object, _destination: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(submission_module.os, "link", no_links)
    with pytest.raises(SubmissionError, match="cannot be created"):
        build_submission_archive(tree, _out(tmp_path))
    assert os.listdir(tmp_path / "out") == []


@posix_only
def test_tree_root_must_not_be_a_symlink(tmp_path: Path):
    tree = _tree(tmp_path / "tree")
    os.symlink(tree, tmp_path / "alias")
    with pytest.raises(SubmissionError, match="real directory"):
        build_submission_archive(tmp_path / "alias", _out(tmp_path))


@posix_only
def test_a_file_changing_while_read_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tree = _tree(tmp_path / "tree", {"grow.txt": b"start"})
    real_read = os.read
    target_inode = (tree / "grow.txt").stat().st_ino

    def growing_read(descriptor: int, size: int) -> bytes:
        if os.fstat(descriptor).st_ino == target_inode:
            with open(tree / "grow.txt", "ab") as handle:
                handle.write(b"-more")
        return real_read(descriptor, size)

    monkeypatch.setattr(os, "read", growing_read)
    with pytest.raises(SubmissionTreeChangedError, match="grow.txt"):
        build_submission_archive(tree, _out(tmp_path))
    assert not _out(tmp_path).exists()


# ---------- reading an archive back ----------


def test_a_canonical_crafted_archive_passes():
    inspection = inspect_submission_bytes(_crafted(_good_members()))
    assert inspection.passed
    assert inspection.entry_count == 3
    assert inspection.violations == ()


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda m: m.__setitem__(0, _member("compile.sh", data=_COMPILE, mode=0o755, uid=1000)), ArchiveRule.ENTRY_OWNER),
        (lambda m: m.__setitem__(0, _member("compile.sh", data=_COMPILE, mode=0o755, uname="agent")), ArchiveRule.ENTRY_OWNER),
        (lambda m: m.__setitem__(0, _member("compile.sh", data=_COMPILE, mode=0o755, mtime=1)), ArchiveRule.ENTRY_MTIME),
        (lambda m: m.__setitem__(0, _member("compile.sh", data=_COMPILE, mode=0o775)), ArchiveRule.ENTRY_MODE),
        (lambda m: m.reverse(), ArchiveRule.ENTRY_ORDER),
        (lambda m: m.append(_member("src/main.c", data=b"again")), ArchiveRule.DUPLICATE_ENTRY),
    ],
)
def test_determinism_violations_are_reported(mutate, expected: ArchiveRule):
    members = _good_members()
    mutate(members)
    inspection = inspect_submission_bytes(_crafted(members))
    rules = {item.rule for item in inspection.violations}
    assert expected in rules
    assert ArchiveRule.NOT_CANONICAL in rules
    assert not inspection.passed


def test_determinism_rules_are_reported_once():
    members = [
        _member("compile.sh", data=_COMPILE, mode=0o755, uid=1000),
        _member("a.c", data=b"a", uid=1000),
        _member("b.c", data=b"b", uid=1000),
    ]
    owner = [item for item in inspect_submission_bytes(_crafted(members)).violations if item.rule is ArchiveRule.ENTRY_OWNER]
    assert owner == [ArchiveViolation(ArchiveRule.ENTRY_OWNER, "compile.sh")]


def test_gzip_header_with_mtime_or_name_is_reported():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for info, data in _good_members():
            tar.addfile(info, io.BytesIO(data) if info.isfile() else None)
    rewrapped = gzip.compress(buffer.getvalue(), mtime=12345)
    rules = {item.rule for item in inspect_submission_bytes(rewrapped).violations}
    assert rules == {ArchiveRule.GZIP_HEADER}


def test_a_root_entry_and_dot_slash_names_are_not_canonical():
    members = [
        _member(".", kind=tarfile.DIRTYPE),
        _member("./compile.sh", data=_COMPILE, mode=0o755),
    ]
    inspection = inspect_submission_bytes(_crafted(members))
    assert {item.rule for item in inspection.violations} == {ArchiveRule.NOT_CANONICAL}


@pytest.mark.parametrize(
    ("member", "rule", "path"),
    [
        (_member("/etc/passwd", data=b"x"), ArchiveRule.UNSAFE_MEMBER_PATH, "/etc/passwd"),
        (_member("a/../../x", data=b"x"), ArchiveRule.UNSAFE_MEMBER_PATH, "a/../../x"),
        (_member("hl", kind=tarfile.LNKTYPE, linkname="compile.sh"), ArchiveRule.HARD_LINK, "hl"),
        (_member("fifo", kind=tarfile.FIFOTYPE), ArchiveRule.SPECIAL_FILE, "fifo"),
        (_member("dev", kind=tarfile.CHRTYPE), ArchiveRule.SPECIAL_FILE, "dev"),
        (_member(".git/HEAD", data=b"x"), ArchiveRule.GIT_METADATA, ".git"),
        (_member("executable", data=b"x", mode=0o755), ArchiveRule.TOP_LEVEL_EXECUTABLE, "executable"),
        (_member("t/conftest.py", data=b"x"), ArchiveRule.TEST_HARNESS_COLLISION, "t/conftest.py"),
        (_member("eval/run.sh", data=b"x"), ArchiveRule.TOP_LEVEL_EVAL, "eval"),
        (_member(".pb/obs/x", data=b"x"), ArchiveRule.STRIPPABLE_PATH, ".pb"),
        (_member("x/.crucible/s", data=b"x"), ArchiveRule.STRIPPABLE_PATH, "x/.crucible"),
        (_member("abs", kind=tarfile.SYMTYPE, linkname="/bin/sh"), ArchiveRule.SYMLINK_ABSOLUTE, "abs"),
        (_member("up", kind=tarfile.SYMTYPE, linkname="../x"), ArchiveRule.SYMLINK_ESCAPE, "up"),
        (_member("bad\x07", data=b"x"), ArchiveRule.PATH_CONTROL_CHARACTER, "bad\\x07"),
    ],
)
def test_inspection_reports_each_refusal(member, rule: ArchiveRule, path: str):
    members = _good_members() + [member]
    inspection = inspect_submission_bytes(_crafted(members))
    assert ArchiveViolation(rule, path) in inspection.violations


@pytest.mark.parametrize(
    ("member", "path"),
    [
        (_member(".pytest.ini", data=b"[pytest]\n"), ".pytest.ini"),
        (_member("pytest.toml", data=b"[pytest]\n"), "pytest.toml"),
        (_member("pyproject.toml", data=b"[tool.pytest.ini_options]\n"), "pyproject.toml"),
        (_member("setup.cfg", data=b"[tool:pytest]\n"), "setup.cfg"),
    ],
)
def test_inspection_reports_pytest_configuration(member, path: str):
    inspection = inspect_submission_bytes(_crafted(_good_members() + [member]))
    assert ArchiveViolation(ArchiveRule.TEST_HARNESS_COLLISION, path) in inspection.violations


@pytest.mark.parametrize(
    ("extra", "path"),
    [
        ([_member("x.py", data=b"x = 1\n")], "x.py"),
        (
            [_member("pkg", kind=tarfile.DIRTYPE), _member("pkg/__init__.py", data=b"")],
            "pkg/__init__.py",
        ),
        (
            [
                _member("pkg", kind=tarfile.SYMTYPE, linkname="src/pkg"),
                _member("src/pkg", kind=tarfile.DIRTYPE),
                _member("src/pkg/__init__.py", data=b""),
            ],
            "pkg",
        ),
    ],
)
def test_inspection_reports_a_top_level_python_module(extra, path: str):
    inspection = inspect_submission_bytes(_crafted(_good_members() + extra))
    assert ArchiveViolation(ArchiveRule.TOP_LEVEL_PYTHON_MODULE, path) in inspection.violations
    assert not inspection.passed


def test_inspection_keeps_python_files_below_the_top():
    members = _good_members() + [
        _member("src/pkg", kind=tarfile.DIRTYPE),
        _member("src/pkg/__init__.py", data=b""),
        _member("src/x.py", data=b"x = 1\n"),
    ]
    rules = {item.rule for item in inspect_submission_bytes(_crafted(members)).violations}
    assert ArchiveRule.TOP_LEVEL_PYTHON_MODULE not in rules


def test_inspection_reports_a_reference_copy_under_a_strippable_path():
    digest = hashlib.sha256(_SECRET).hexdigest()
    members = _good_members() + [_member(".pb/x", data=_SECRET)]
    inspection = inspect_submission_bytes(_crafted(members), reference_hashes=[digest])
    assert ArchiveViolation(ArchiveRule.STRIPPABLE_PATH, ".pb") in inspection.violations
    assert ArchiveViolation(ArchiveRule.REFERENCE_COPY, ".pb/x") in inspection.violations


def test_inspection_reports_reference_copies_and_missing_build_script():
    members = [_member("tool", data=_SECRET)]
    digest = hashlib.sha256(_SECRET).hexdigest()
    inspection = inspect_submission_bytes(_crafted(members), reference_hashes=[digest])
    assert _rules(inspection.violations) == {
        (ArchiveRule.REFERENCE_COPY, "tool"),
        (ArchiveRule.MISSING_COMPILE_SCRIPT, "compile.sh"),
    }


@pytest.mark.parametrize(
    "data",
    [
        b"not an archive",
        b"",
        _crafted(_good_members()) + b"trailing",
        _crafted(_good_members())[:-12],
        submission_module._gzip(b"\x01" * 1024),
    ],
)
def test_malformed_archives_are_reported_not_raised(data: bytes):
    inspection = inspect_submission_bytes(data)
    assert ArchiveRule.ARCHIVE_MALFORMED in {item.rule for item in inspection.violations}


def test_oversize_archive_is_not_read(monkeypatch: pytest.MonkeyPatch):
    data = _crafted(_good_members())
    monkeypatch.setattr(submission_module, "MAX_ARCHIVE_BYTES", len(data) - 1)
    inspection = inspect_submission_bytes(data)
    assert inspection.violations == (ArchiveViolation(ArchiveRule.OVERSIZE_ARCHIVE, None),)
    assert inspection.entry_count == 0


def test_violation_list_is_capped(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(submission_module, "MAX_REPORTED_VIOLATIONS", 2)
    members = _good_members() + [_member(f"d{index}/tox.ini", data=b"x") for index in range(4)]
    inspection = inspect_submission_bytes(_crafted(members))
    assert len(inspection.violations) == 2
    assert inspection.violations_omitted >= 3
    assert not inspection.passed


def test_inspection_rejects_non_bytes():
    with pytest.raises(SubmissionError):
        inspect_submission_bytes(bytearray(b"x"))  # type: ignore[arg-type]


@posix_only
def test_inspect_from_a_file_and_refuse_a_symlinked_path(tmp_path: Path):
    archive = tmp_path / SUBMISSION_ARCHIVE_NAME
    archive.write_bytes(_crafted(_good_members()))
    assert inspect_submission_archive(archive).passed
    os.symlink(archive, tmp_path / "alias.tar.gz")
    with pytest.raises(SubmissionError):
        inspect_submission_archive(tmp_path / "alias.tar.gz")


@posix_only
def test_a_fifo_archive_path_is_refused_without_blocking(tmp_path: Path):
    import threading

    fifo = tmp_path / SUBMISSION_ARCHIVE_NAME
    os.mkfifo(fifo)
    outcome: list[BaseException | None] = []

    def call() -> None:
        try:
            inspect_submission_archive(fifo)
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion
            outcome.append(exc)
        else:
            outcome.append(None)

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    worker.join(5.0)
    blocked = worker.is_alive()
    if blocked:
        # Release the blocked open so the thread ends.
        writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        os.close(writer)
        worker.join(5.0)
    assert not blocked
    assert isinstance(outcome[0], SubmissionError)


@posix_only
def test_read_submission_files_refuses_a_foreign_archive(tmp_path: Path):
    archive = tmp_path / SUBMISSION_ARCHIVE_NAME
    members = _good_members()
    members[0] = _member("compile.sh", data=_COMPILE, mode=0o755, uid=1000)
    archive.write_bytes(_crafted(members))
    with pytest.raises(SubmissionRefusedError, match="submission refused") as caught:
        read_submission_files(archive)
    assert ArchiveViolation(ArchiveRule.ENTRY_OWNER, "compile.sh") in caught.value.violations
