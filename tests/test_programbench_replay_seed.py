# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for the Git seed of the replay's prepare step.

Before it builds, the grader makes a one-commit repository with a fixed
branch, identity, dates and message, so that a build which embeds the commit
gives the same executable on every run. The replay has to make the same
commit: with an identity or a date of its own, a pair whose build embeds the
commit is held for review on an honest result.

The first tests pin the text. The others run the seed with a real Git in a
temporary directory; they need no Docker and no network.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from crucible.products.programbench import replay

# The grader's seed_git step (ProgramBench 1.2.5, src/programbench/eval/eval.py).
GRADER_SEED = (
    "if [ ! -d .git ]; then "
    "GIT_AUTHOR_DATE='2000-01-01T00:00:00Z' "
    "GIT_COMMITTER_DATE='2000-01-01T00:00:00Z' "
    "git -c init.defaultBranch=gold init -q && "
    "git -c user.email=gold@local -c user.name=gold "
    "-c commit.gpgsign=false add -A && "
    "GIT_AUTHOR_DATE='2000-01-01T00:00:00Z' "
    "GIT_COMMITTER_DATE='2000-01-01T00:00:00Z' "
    "git -c user.email=gold@local -c user.name=gold "
    "-c commit.gpgsign=false commit -q --allow-empty -m gold; "
    "fi"
)
SAFETY_OPTIONS = "-c core.hooksPath=/dev/null -c core.fsmonitor= "
# 2000-01-01T00:00:00Z as Git stores it.
SEED_DATE = "946684800 +0000"

needs_git = pytest.mark.skipif(
    os.name != "posix" or shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs POSIX, bash and git",
)


def test_seed_is_the_graders_text_plus_two_safety_options() -> None:
    seed = replay._GIT_SEED_SCRIPT
    assert seed.count(SAFETY_OPTIONS) == 2
    assert seed.replace(SAFETY_OPTIONS, "") == GRADER_SEED
    # Both commands that read the work tree carry the safety options.
    assert f"git {SAFETY_OPTIONS}-c user.email=gold@local -c user.name=gold -c commit.gpgsign=false add -A" in seed
    assert (
        f"git {SAFETY_OPTIONS}-c user.email=gold@local -c user.name=gold -c commit.gpgsign=false "
        "commit -q --allow-empty -m gold"
    ) in seed


def test_prepare_script_ends_with_the_seed_after_the_git_guard() -> None:
    script = replay._PREPARE_SCRIPT
    assert script.count(replay._GIT_SEED_SCRIPT) == 1
    assert script.endswith(replay._GIT_SEED_SCRIPT)
    guard = "if [ -L .git ] || { [ -e .git ] && [ ! -d .git ]; }; then exit 3; fi; "
    assert script.count(guard) == 1
    assert script.index(guard) + len(guard) == len(script) - len(replay._GIT_SEED_SCRIPT)
    # Git runs nowhere else in the step, and never with another identity.
    command = re.compile(r"(?<![\w./-])git ")
    assert len(command.findall(script)) == len(command.findall(replay._GIT_SEED_SCRIPT)) == 3
    assert "user.name=pb" not in script and "pb@invalid" not in script


def _git_environment(home: Path, **extra: str) -> dict[str, str]:
    home.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "LC_ALL": "C",
        **extra,
    }


def _git(tree: Path, environment: dict[str, str], *arguments: str) -> str:
    done = subprocess.run(
        ["git", *arguments], cwd=tree, env=environment, capture_output=True, text=True, timeout=60, check=True
    )
    return done.stdout.strip()


def _run_seed(tree: Path, environment: dict[str, str]) -> None:
    subprocess.run(
        ["bash", "-c", replay._GIT_SEED_SCRIPT],
        cwd=tree, env=environment, capture_output=True, text=True, timeout=120, check=True,
    )


def _submission(tree: Path) -> None:
    (tree / "src").mkdir(parents=True)
    (tree / "compile.sh").write_bytes(b"#!/bin/sh\ncc -o executable src/main.c\n")
    os.chmod(tree / "compile.sh", 0o755)
    (tree / "src" / "main.c").write_bytes(b"int main(void) { return 0; }\n")
    os.chmod(tree / "src" / "main.c", 0o644)


def _git_version() -> tuple[int, int]:
    done = subprocess.run(["git", "--version"], capture_output=True, text=True, timeout=60, check=True)
    match = re.search(r"(\d+)\.(\d+)", done.stdout)
    assert match is not None, done.stdout
    return int(match.group(1)), int(match.group(2))


@needs_git
def test_seed_commit_holds_nothing_but_the_tree_and_the_graders_constants(tmp_path: Path) -> None:
    tree = tmp_path / "workspace"
    _submission(tree)
    environment = _git_environment(tmp_path / "home")
    _run_seed(tree, environment)
    head = _git(tree, environment, "rev-parse", "HEAD")
    tree_id = _git(tree, environment, "rev-parse", "HEAD^{tree}")
    assert re.fullmatch(r"[0-9a-f]{40}", head) and re.fullmatch(r"[0-9a-f]{40}", tree_id)
    # The commit object, written out by hand: no parent, no signature, no
    # encoding line, the grader's identity, dates and message.
    body = (
        f"tree {tree_id}\n"
        f"author gold <gold@local> {SEED_DATE}\n"
        f"committer gold <gold@local> {SEED_DATE}\n"
        "\n"
        "gold\n"
    ).encode("ascii")
    assert head == hashlib.sha1(b"commit %d\x00" % len(body) + body, usedforsecurity=False).hexdigest()
    assert _git(tree, environment, "rev-list", "--count", "HEAD") == "1"
    assert sorted(_git(tree, environment, "ls-tree", "-r", "--name-only", "HEAD").split("\n")) == [
        "compile.sh", "src/main.c",
    ]
    if _git_version() >= (2, 28):
        assert _git(tree, environment, "symbolic-ref", "--short", "HEAD") == "gold"


@needs_git
def test_seed_commit_is_the_same_under_another_configuration_and_time_zone(tmp_path: Path) -> None:
    plain = tmp_path / "plain" / "workspace"
    _submission(plain)
    plain_environment = _git_environment(tmp_path / "plain" / "home")
    _run_seed(plain, plain_environment)

    # A user configuration with another identity, signing switched on and
    # another first branch, and another time zone: none of them may reach
    # the commit.
    other = tmp_path / "other" / "workspace"
    _submission(other)
    other_home = tmp_path / "other" / "home"
    # A POSIX zone string: it needs no zone files in the container.
    other_environment = _git_environment(other_home, TZ="JST-9")
    (other_home / ".gitconfig").write_text(
        "[user]\n\tname = Someone Else\n\temail = someone@example.invalid\n"
        "[commit]\n\tgpgsign = true\n"
        "[init]\n\tdefaultBranch = other\n",
        encoding="utf-8",
    )
    _run_seed(other, other_environment)

    assert _git(other, other_environment, "rev-parse", "HEAD") == _git(plain, plain_environment, "rev-parse", "HEAD")
    assert _git(other, other_environment, "log", "-1", "--format=%an <%ae> %at|%cn <%ce> %ct|%s") == (
        "gold <gold@local> 946684800|gold <gold@local> 946684800|gold"
    )


@needs_git
def test_seed_commits_an_empty_tree_and_leaves_an_existing_repository_alone(tmp_path: Path) -> None:
    environment = _git_environment(tmp_path / "home")
    empty = tmp_path / "empty"
    empty.mkdir()
    _run_seed(empty, environment)
    assert _git(empty, environment, "rev-list", "--count", "HEAD") == "1"
    assert _git(empty, environment, "ls-tree", "-r", "HEAD") == ""

    present = tmp_path / "present"
    (present / ".git").mkdir(parents=True)
    (present / "compile.sh").write_bytes(b"#!/bin/sh\n")
    _run_seed(present, environment)
    assert os.listdir(present / ".git") == []


@needs_git
def test_seed_commits_an_empty_tree_when_every_file_is_ignored(tmp_path: Path) -> None:
    # The grader allows an empty commit; a seed that does not would make
    # the replay unavailable where the grader builds.
    tree = tmp_path / "workspace"
    _submission(tree)
    (tree / ".gitignore").write_bytes(b"*\n")
    environment = _git_environment(tmp_path / "home")
    _run_seed(tree, environment)
    assert _git(tree, environment, "rev-list", "--count", "HEAD") == "1"
    assert _git(tree, environment, "ls-tree", "-r", "HEAD") == ""


@needs_git
def test_seed_runs_no_commit_hook_where_the_graders_text_alone_would(tmp_path: Path) -> None:
    home = tmp_path / "home"
    environment = _git_environment(home)
    marker = tmp_path / "hook-ran"
    hooks = tmp_path / "template" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("pre-commit", "prepare-commit-msg", "commit-msg", "post-commit"):
        hook = hooks / name
        hook.write_text(f"#!/bin/sh\necho {name} >> {shlex.quote(str(marker))}\nexit 1\n", encoding="utf-8")
        os.chmod(hook, 0o755)
    (home / ".gitconfig").write_text(f"[init]\n\ttemplateDir = {hooks.parent}\n", encoding="utf-8")

    # The control: without the two safety options the hooks of the
    # template run and stop the commit, so the set-up is a real one.
    control = tmp_path / "control"
    _submission(control)
    done = subprocess.run(
        ["bash", "-c", GRADER_SEED], cwd=control, env=environment, capture_output=True, text=True, timeout=120
    )
    assert done.returncode != 0
    assert marker.read_text(encoding="utf-8").split() == ["pre-commit"]
    marker.unlink()

    tree = tmp_path / "workspace"
    _submission(tree)
    _run_seed(tree, environment)
    assert (tree / ".git" / "hooks" / "pre-commit").is_file()
    assert not marker.exists()
    # The commit is the one a repository without any hook gets.
    plain = tmp_path / "plain" / "workspace"
    _submission(plain)
    plain_environment = _git_environment(tmp_path / "plain" / "home")
    _run_seed(plain, plain_environment)
    assert _git(tree, environment, "rev-parse", "HEAD") == _git(plain, plain_environment, "rev-parse", "HEAD")


@needs_git
@pytest.mark.skipif(
    shutil.which("sha256sum") is None or shutil.which("find") is None or not os.path.exists("/bin/sh"),
    reason="needs sha256sum, find and /bin/sh",
)
def test_prepare_script_drops_reference_copies_and_the_executable_before_the_commit(tmp_path: Path) -> None:
    tree = tmp_path / "workspace"
    _submission(tree)
    reference = b"\x7fELF the reference executable\n"
    (tree / "copy.bin").write_bytes(reference)
    (tree / "src" / "second copy").write_bytes(reference)
    (tree / "executable").write_bytes(b"\x7fELF a prebuilt program\n")
    assert replay._PREPARE_SCRIPT.count("/workspace") == 1
    script = replay._PREPARE_SCRIPT.replace("/workspace", shlex.quote(str(tree)))
    hashes = f"{'0' * 64} {hashlib.sha256(reference).hexdigest()}"
    environment = _git_environment(tmp_path / "home", **{replay._HASH_ENV: hashes})
    subprocess.run(
        ["bash", "-c", script], cwd=tree, env=environment, capture_output=True, text=True, timeout=120, check=True
    )
    assert sorted(name for name in os.listdir(tree) if name != ".git") == ["compile.sh", "src"]
    assert os.listdir(tree / "src") == ["main.c"]
    assert sorted(_git(tree, environment, "ls-tree", "-r", "--name-only", "HEAD").split("\n")) == [
        "compile.sh", "src/main.c",
    ]
    # The commit is the one of a tree that never held the three files.
    plain = tmp_path / "plain" / "workspace"
    _submission(plain)
    plain_environment = _git_environment(tmp_path / "plain" / "home")
    _run_seed(plain, plain_environment)
    assert _git(tree, environment, "rev-parse", "HEAD") == _git(plain, plain_environment, "rev-parse", "HEAD")
