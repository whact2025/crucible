# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.dataset``.

Hermetic — uses ``tmp_path`` to construct a synthetic task tree per test. No
network, no real task list, no docker. Every repository, commit and hash below
is invented.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from crucible.products.programbench import dataset as dataset_module
from crucible.products.programbench.dataset import (
    FIXTURE_TASK_IDS,
    IMAGE_TAG,
    ProgramBenchCorpus,
    ProgramBenchTask,
    ProgramBenchTaskError,
    filter_tasks,
    load_corpus,
    load_dataset,
)


# ---------- fixture builders ----------

_COMMIT_A = "abcdef0" + "1" * 33
_COMMIT_B = "0123456" + "a" * 33
_HASH = "c" * 64


def _yaml(
    repository: str = "Fixture-Org/Tool.Kit",
    commit: str = _COMMIT_A,
    language: str = "rs",
    extra: str = "",
) -> str:
    return f"repository: {repository}\ncommit: {commit}\nlanguage: {language}\n{extra}"


def _write_task(tasks_root: Path, task_id: str, text: str | None = None) -> Path:
    tasks_root.mkdir(parents=True, exist_ok=True)
    task_dir = tasks_root / task_id
    task_dir.mkdir()
    (task_dir / "task.yaml").write_text(_yaml() if text is None else text, encoding="utf-8")
    return task_dir


_ID_A = "fixture-org__tool.kit.abcdef0"


def _load_one(tmp_path: Path, text: str, task_id: str = _ID_A) -> ProgramBenchTask:
    tasks_root = tmp_path / "tasks"
    _write_task(tasks_root, task_id, text)
    (task,) = load_dataset(tasks_root)
    return task


# ---------- happy path ----------


def test_load_corpus_two_tasks(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    _write_task(
        tasks_root,
        _ID_A,
        _yaml(extra=f"difficulty: easy\neval_clean_hashes:\n- {_HASH}\n"),
    )
    _write_task(
        tasks_root,
        "another__cli.0123456",
        _yaml(repository="another/cli", commit=_COMMIT_B, language="go"),
    )

    corpus = load_corpus(tasks_root)
    assert isinstance(corpus, ProgramBenchCorpus)
    assert corpus.skipped_fixtures == ()
    assert [task.task_id for task in corpus.tasks] == ["another__cli.0123456", _ID_A]

    plain, labelled = corpus.tasks
    assert plain.repository == "another/cli"
    assert plain.commit == _COMMIT_B
    assert plain.language == "go"
    assert plain.difficulty is None
    assert plain.reference_hashes == ()
    assert plain.image_repository == "programbench/another_1776_cli.0123456"
    assert plain.image == f"programbench/another_1776_cli.0123456:{IMAGE_TAG}"

    # The directory name is the lowercase form of repository and commit.
    assert labelled.repository == "Fixture-Org/Tool.Kit"
    assert labelled.difficulty == "easy"
    assert labelled.reference_hashes == (_HASH,)
    assert labelled.image_repository == "programbench/fixture-org_1776_tool.kit.abcdef0"
    assert len(labelled.task_yaml_sha256) == 64


def test_load_dataset_returns_the_corpus_tasks(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    _write_task(tasks_root, _ID_A)
    assert load_dataset(tasks_root) == load_corpus(tasks_root).tasks


def test_evaluator_fixture_task_is_left_out(tmp_path: Path):
    """The evaluator ships one synthetic task for its own tests. It is not a
    benchmark task and its file is never parsed."""

    tasks_root = tmp_path / "tasks"
    _write_task(tasks_root, _ID_A)
    (fixture_id,) = FIXTURE_TASK_IDS
    _write_task(tasks_root, fixture_id, "this: is not a task file\n")
    corpus = load_corpus(tasks_root)
    assert [task.task_id for task in corpus.tasks] == [_ID_A]
    assert corpus.skipped_fixtures == (fixture_id,)


def test_only_fixture_is_an_empty_corpus(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    (fixture_id,) = FIXTURE_TASK_IDS
    _write_task(tasks_root, fixture_id, "x: y\n")
    with pytest.raises(ProgramBenchTaskError, match="holds no task"):
        load_corpus(tasks_root)


def test_a_commit_that_looks_like_a_number_stays_a_string(tmp_path: Path):
    """Forty digits with one ``e`` would be a float to a typed YAML loader."""

    commit = "1234567" + "e" + "8" * 32
    task = _load_one(
        tmp_path,
        _yaml(repository="org/tool", commit=commit),
        task_id="org__tool.1234567",
    )
    assert task.commit == commit


def test_task_order_does_not_depend_on_directory_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ids = {
        "b-org__x.abcdef0": "b-org/x",
        "a-org__x.abcdef0": "a-org/x",
        "a.org__x.abcdef0": "a.org/x",
        "a_org__x.abcdef0": "a_org/x",
    }
    tasks_root = tmp_path / "tasks"
    for task_id, repository in ids.items():
        _write_task(tasks_root, task_id, _yaml(repository=repository))
    real_listdir = os.listdir

    def ordered(reverse: bool):
        def listdir(path):
            return sorted(real_listdir(path), key=os.fsencode, reverse=reverse)

        return listdir

    monkeypatch.setattr(dataset_module.os, "listdir", ordered(False))
    forward = load_corpus(tasks_root)
    monkeypatch.setattr(dataset_module.os, "listdir", ordered(True))
    backward = load_corpus(tasks_root)
    assert [task.task_id for task in backward.tasks] == sorted(ids, key=str.encode)
    assert backward == forward


# ---------- the list of hidden tests is never opened ----------


def test_loader_never_opens_the_hidden_test_list(tmp_path: Path):
    """The evaluator keeps ``tests.json`` beside ``task.yaml``. The loader must
    work without being able to read it, or anything else in the directory."""

    if os.geteuid() == 0:
        pytest.skip("permission bits do not restrain root")
    tasks_root = tmp_path / "tasks"
    task_dir = _write_task(tasks_root, _ID_A)
    locked = [task_dir / "tests.json", task_dir / "tests"]
    locked[0].write_text('{"private": true}', encoding="utf-8")
    locked[1].mkdir()
    for path in locked:
        path.chmod(0)
    try:
        (task,) = load_dataset(tasks_root)
    finally:
        locked[0].chmod(0o600)
        locked[1].chmod(0o700)
    assert task.task_id == _ID_A


def test_identity_ignores_everything_but_task_yaml(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    task_dir = _write_task(tasks_root, _ID_A)
    first = load_corpus(tasks_root).identity_sha256
    (task_dir / "tests.json").write_text("{}", encoding="utf-8")
    assert load_corpus(tasks_root).identity_sha256 == first
    (task_dir / "task.yaml").write_text(_yaml(language="go"), encoding="utf-8")
    assert load_corpus(tasks_root).identity_sha256 != first


# ---------- closed schema ----------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("repository: Fixture-Org/Tool.Kit\ncommit: " + _COMMIT_A + "\n", "missing=\\['language'\\]"),
        (_yaml(extra="tests: 5\n"), "unknown=\\['tests'\\]"),
        (_yaml(language="python"), "language is outside the supported set"),
        (_yaml(language="bash"), "language is outside the supported set"),
        (_yaml(extra="difficulty: trivial\n"), "difficulty is outside the supported set"),
        (_yaml(commit="abcdef0"), "commit has an unsupported form"),
        (_yaml(commit=_COMMIT_A.upper()), "commit has an unsupported form"),
        (_yaml(repository="no-slash"), "repository has an unsupported form"),
        (_yaml(repository="a/b/c"), "repository has an unsupported form"),
        (_yaml(repository="other/tool.kit"), "differs from repository and commit"),
        (_yaml(commit="1234567" + "0" * 33), "differs from repository and commit"),
        (_yaml(extra="eval_clean_hashes: " + _HASH + "\n"), "non-empty list"),
        (_yaml(extra="eval_clean_hashes: []\n"), "non-empty list"),
        (_yaml(extra="eval_clean_hashes:\n- abc\n"), "eval_clean_hashes item has an unsupported form"),
        (_yaml(extra=f"eval_clean_hashes:\n- {_HASH}\n- {_HASH}\n"), "repeats a hash"),
        (_yaml(extra="language: go\n"), "task.yaml parse failed"),
        ("- repository\n- commit\n", "must be one mapping"),
        ("repository: [unclosed\n", "task.yaml parse failed"),
        (_yaml(language="{a: b}"), "language is outside the supported set"),
    ],
)
def test_task_yaml_rejections(tmp_path: Path, text: str, message: str):
    with pytest.raises(ProgramBenchTaskError, match=message):
        _load_one(tmp_path, text)


def test_task_yaml_must_be_utf8(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    task_dir = _write_task(tasks_root, _ID_A)
    (task_dir / "task.yaml").write_bytes(_yaml().encode("utf-8") + b"note: caf\xe9\n")
    with pytest.raises(ProgramBenchTaskError, match="task.yaml parse failed"):
        load_corpus(tasks_root)


# ---------- task directories ----------


def test_missing_tasks_directory_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "absent")


def test_empty_tasks_directory_is_rejected(tmp_path: Path):
    (tmp_path / "tasks").mkdir()
    with pytest.raises(ProgramBenchTaskError, match="holds no task"):
        load_corpus(tmp_path / "tasks")


def test_missing_task_yaml_is_rejected(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    (tasks_root / _ID_A).mkdir(parents=True)
    with pytest.raises(ProgramBenchTaskError, match="missing task.yaml"):
        load_corpus(tasks_root)


def test_symlinked_task_yaml_is_rejected(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    task_dir = tasks_root / _ID_A
    task_dir.mkdir(parents=True)
    outside = tmp_path / "outside.yaml"
    outside.write_text(_yaml(), encoding="utf-8")
    (task_dir / "task.yaml").symlink_to(outside)
    with pytest.raises(ProgramBenchTaskError, match="must not be a symlink"):
        load_corpus(tasks_root)


def test_symlinked_task_directory_is_rejected(tmp_path: Path):
    real = _write_task(tmp_path / "elsewhere", _ID_A)
    tasks_root = tmp_path / "tasks"
    tasks_root.mkdir()
    (tasks_root / _ID_A).symlink_to(real, target_is_directory=True)
    with pytest.raises(ProgramBenchTaskError, match="must not be a symlink"):
        load_corpus(tasks_root)


def test_symlinked_tasks_root_is_rejected(tmp_path: Path):
    real_root = tmp_path / "real"
    _write_task(real_root, _ID_A)
    link = tmp_path / "tasks"
    link.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ProgramBenchTaskError, match="must not be a symlink"):
        load_corpus(link)


def test_symlinked_ancestor_is_resolved_before_the_root_is_opened(tmp_path: Path):
    real_parent = tmp_path / "real"
    _write_task(real_parent / "tasks", _ID_A)
    link = tmp_path / "link"
    link.symlink_to(real_parent, target_is_directory=True)
    assert load_corpus(link / "tasks") == load_corpus(real_parent / "tasks")


def test_stray_file_in_tasks_root_is_rejected(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    _write_task(tasks_root, _ID_A)
    (tasks_root / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ProgramBenchTaskError, match="task directory name"):
        load_corpus(tasks_root)


@pytest.mark.parametrize(
    "name",
    [
        "Fixture-Org__tool.abcdef0",
        "fixture-org__tool",
        "fixture-org_tool.abcdef0",
        "a__b__c.abcdef0",
        "fixture-org__tool.ABCDEF0",
        "fixture-org__tool.abcdef",
        "-org__tool.abcdef0",
        "a" * 90 + "__t.abcdef0",
    ],
)
def test_unsafe_task_directory_name_is_rejected(tmp_path: Path, name: str):
    tasks_root = tmp_path / "tasks"
    _write_task(tasks_root, name)
    with pytest.raises(ProgramBenchTaskError, match="task directory name"):
        load_corpus(tasks_root)


# ---------- filters ----------


def test_filter_tasks(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    _write_task(tasks_root, "a__x.abcdef0", _yaml(repository="a/x", language="c", extra="difficulty: easy\n"))
    _write_task(tasks_root, "b__x.abcdef0", _yaml(repository="b/x", language="rs", extra="difficulty: hard\n"))
    _write_task(tasks_root, "c__x.abcdef0", _yaml(repository="c/x", language="rs"))
    tasks = load_dataset(tasks_root)

    def ids(selected: tuple[ProgramBenchTask, ...]) -> list[str]:
        return [task.task_id for task in selected]

    assert ids(filter_tasks(tasks)) == ["a__x.abcdef0", "b__x.abcdef0", "c__x.abcdef0"]
    assert ids(filter_tasks(tasks, task_ids=["c__x.abcdef0"])) == ["c__x.abcdef0"]
    assert ids(filter_tasks(tasks, task_ids=[])) == ["a__x.abcdef0", "b__x.abcdef0", "c__x.abcdef0"]
    assert ids(filter_tasks(tasks, languages=["rs"])) == ["b__x.abcdef0", "c__x.abcdef0"]
    # A task without a difficulty label matches no difficulty filter.
    assert ids(filter_tasks(tasks, difficulties=["easy", "hard"])) == ["a__x.abcdef0", "b__x.abcdef0"]
    assert ids(filter_tasks(tasks, languages=["rs"], limit=1)) == ["b__x.abcdef0"]
    assert ids(filter_tasks(tasks, task_ids=["missing"])) == []
