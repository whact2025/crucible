# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Load + validate ProgramBench task records from a local task tree.

The task list is distributed with the benchmark's evaluator. Fetch it
out-of-band and point this loader at a directory of task directories via
``load_corpus(<tasks>)``. This module has no network path.

Accepted layout: every entry of the tasks directory is one task directory::

    <tasks>/<task-id>/task.yaml    Repository, commit, language, and optionally
                                   a difficulty label and the hashes of the
                                   reference executable

The evaluator's own copy keeps a ``tests.json`` beside each ``task.yaml``. It
names the task's hidden tests. This loader never opens it, so it works
unchanged on a tree that holds only ``task.yaml`` files.

Nothing in a task record is prompt material. The benchmark tells a solver the
same fixed text for every task; the task itself is the workspace of the task
image (documentation and an execute-only reference program). The upstream
repository name, the commit and the language are operator-facing only: a
solver that is given them is being told which program to recall.

``task.yaml`` is a closed schema here: a key this loader has not reviewed is
rejected rather than ignored.

Pure: stdlib and PyYAML only. No network, no docker calls. Mirrors the
``products/deepswe/dataset.py`` boundary.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from crucible.common.authority_io import AuthorityIOError, read_exact_regular_at


class ProgramBenchTaskError(ValueError):
    """Raised when a task directory or its task.yaml fails validation."""


IMAGE_ORGANISATION = "programbench"
IMAGE_TAG = "task_cleanroom_v6"
"""The task image tag of the reviewed benchmark version. The solver works in
this image and the evaluator grades in a fresh container of the same image."""

# The evaluator package ships one synthetic task for its own tests. It is not
# a benchmark task and is left out of every corpus.
FIXTURE_TASK_IDS = frozenset({"testorg__calculator.abc1234"})


@dataclass(frozen=True)
class ProgramBenchTask:
    """One ProgramBench task. No field is prompt material (see the module
    docstring)."""

    task_id: str  # <owner>__<name>.<first seven digits of the commit>, lowercase
    repository: str  # upstream <owner>/<name>, in its own letter case
    commit: str  # full upstream commit id
    language: str  # language of the reference program
    difficulty: str | None
    # sha256 of the reference executable(s), where the task lists them. The
    # evaluator deletes any submitted file with one of these hashes.
    reference_hashes: tuple[str, ...]
    task_yaml_sha256: str

    @property
    def image_repository(self) -> str:
        """The task image's repository name, without a tag."""

        return f"{IMAGE_ORGANISATION}/{self.task_id.replace('__', '_1776_')}"

    @property
    def image(self) -> str:
        """The task image by tag. Callers resolve it to a digest before use."""

        return f"{self.image_repository}:{IMAGE_TAG}"


@dataclass(frozen=True)
class ProgramBenchCorpus:
    """The loaded tasks, the fixture directories left out, and one digest
    that binds the task files."""

    tasks: tuple[ProgramBenchTask, ...]
    skipped_fixtures: tuple[str, ...]
    identity_sha256: str


_TASK_REQUIRED = frozenset({"repository", "commit", "language"})
_TASK_OPTIONAL = frozenset({"difficulty", "eval_clean_hashes"})
_LANGUAGES = frozenset({"c", "cpp", "go", "hs", "java", "rs"})
_DIFFICULTIES = frozenset({"easy", "medium", "hard"})

# Task ids become filesystem components, image names and record keys.
_SAFE_PART = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
_SAFE_TASK_ID = re.compile(rf"{_SAFE_PART}__{_SAFE_PART}\.[0-9a-f]{{7}}\Z")
_SAFE_REPOSITORY = re.compile(
    r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*/[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*\Z"
)
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MAX_TASK_ID_LENGTH = 96
_MAX_TASKS = 4096
_MAX_TASK_YAML_BYTES = 64 * 1024
_MAX_REFERENCE_HASHES = 16
_CORPUS_DIGEST_HEADER = b"crucible.programbench.corpus.v1\0"


def _validate_task_id(task_id: Any) -> str:
    if (
        type(task_id) is not str
        or len(task_id) > _MAX_TASK_ID_LENGTH
        or task_id.count("__") != 1
        or not _SAFE_TASK_ID.fullmatch(task_id)
    ):
        raise ProgramBenchTaskError(
            "task directory name must be <owner>__<name>.<seven hex digits> in "
            f"lowercase, at most {_MAX_TASK_ID_LENGTH} characters: {task_id!r}"
        )
    return task_id


class _StringLoader(yaml.BaseLoader):
    """Every scalar stays a string, and a repeated key is an error.

    A commit id made only of digits and one ``e`` would otherwise load as a
    number.
    """


def _unique_mapping(loader: yaml.BaseLoader, node: yaml.MappingNode) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if type(key) is not str:
            raise yaml.constructor.ConstructorError(
                None, None, "mapping keys must be plain strings", key_node.start_mark
            )
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                None, None, f"key {key!r} is repeated", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node)
    return mapping


_StringLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _unique_mapping,
)


def _require_string(value: Any, pattern: re.Pattern[str], *, label: str) -> str:
    if type(value) is not str or not pattern.fullmatch(value):
        raise ProgramBenchTaskError(f"{label} has an unsupported form")
    return value


def _require_choice(value: Any, choices: frozenset[str], *, label: str) -> str:
    if type(value) is not str or value not in choices:
        raise ProgramBenchTaskError(
            f"{label} is outside the supported set {sorted(choices)!r}"
        )
    return value


def _construct_task(task_id: str, payload: bytes) -> ProgramBenchTask:
    prefix = f"task {task_id!r}:"
    try:
        data = yaml.load(  # noqa: S506 - a BaseLoader subclass builds strings only
            payload.decode("utf-8", errors="strict"),
            Loader=_StringLoader,
        )
    except (UnicodeDecodeError, yaml.YAMLError, RecursionError) as exc:
        raise ProgramBenchTaskError(f"{prefix} task.yaml parse failed") from exc
    if type(data) is not dict:
        raise ProgramBenchTaskError(f"{prefix} task.yaml must be one mapping")
    observed = set(data)
    missing = sorted(_TASK_REQUIRED - observed)
    unknown = sorted(observed - _TASK_REQUIRED - _TASK_OPTIONAL)
    if missing or unknown:
        raise ProgramBenchTaskError(
            f"{prefix} task.yaml fields differ: missing={missing!r}, "
            f"unknown={unknown!r}"
        )
    repository = _require_string(
        data["repository"],
        _SAFE_REPOSITORY,
        label=f"{prefix} repository",
    )
    commit = _require_string(data["commit"], _COMMIT, label=f"{prefix} commit")
    owner, _, name = repository.partition("/")
    if task_id != f"{owner}__{name}.{commit[:7]}".lower():
        raise ProgramBenchTaskError(
            f"{prefix} directory name differs from repository and commit"
        )
    language = _require_choice(data["language"], _LANGUAGES, label=f"{prefix} language")
    difficulty: str | None = None
    if "difficulty" in data:
        difficulty = _require_choice(
            data["difficulty"],
            _DIFFICULTIES,
            label=f"{prefix} difficulty",
        )
    reference_hashes: tuple[str, ...] = ()
    if "eval_clean_hashes" in data:
        raw = data["eval_clean_hashes"]
        if type(raw) is not list or not raw or len(raw) > _MAX_REFERENCE_HASHES:
            raise ProgramBenchTaskError(
                f"{prefix} eval_clean_hashes must be a non-empty list of at most "
                f"{_MAX_REFERENCE_HASHES} hashes"
            )
        reference_hashes = tuple(
            _require_string(item, _SHA256, label=f"{prefix} eval_clean_hashes item")
            for item in raw
        )
        if len(set(reference_hashes)) != len(reference_hashes):
            raise ProgramBenchTaskError(f"{prefix} eval_clean_hashes repeats a hash")
    return ProgramBenchTask(
        task_id=task_id,
        repository=repository,
        commit=commit,
        language=language,
        difficulty=difficulty,
        reference_hashes=reference_hashes,
        task_yaml_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _nofollow_directory_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if not nofollow or not directory:
        raise ProgramBenchTaskError(
            "descriptor-safe ProgramBench loading requires O_NOFOLLOW and O_DIRECTORY"
        )
    return os.O_RDONLY | nofollow | directory | getattr(os, "O_CLOEXEC", 0)


def _directory_identity(value: os.stat_result) -> tuple[int, ...]:
    return (value.st_dev, value.st_ino, value.st_mode, value.st_uid, value.st_gid)


def _open_real_directory(name: str, *, parent_fd: int, label: str) -> int:
    """Open one directory entry without following a link."""

    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        raise ProgramBenchTaskError(f"missing {label}") from None
    except OSError as exc:
        raise ProgramBenchTaskError(f"cannot inspect {label}") from exc
    if stat.S_ISLNK(before.st_mode):
        raise ProgramBenchTaskError(f"{label} must not be a symlink")
    if not stat.S_ISDIR(before.st_mode):
        raise ProgramBenchTaskError(f"{label} must be a real directory")
    try:
        descriptor = os.open(name, _nofollow_directory_flags(), dir_fd=parent_fd)
    except OSError as exc:
        raise ProgramBenchTaskError(f"cannot open {label}") from exc
    try:
        opened = os.fstat(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    if _directory_identity(before) != _directory_identity(opened):
        os.close(descriptor)
        raise ProgramBenchTaskError(f"{label} changed while opening")
    return descriptor


def _open_directory_chain(path: Path, *, label: str) -> tuple[list[int], list[str]]:
    """Open an absolute directory one component at a time from the root.

    No component is reached through a symlink. The caller owns every returned
    descriptor; the last one is the directory itself.
    """

    descriptors: list[int] = []
    names: list[str] = []
    try:
        try:
            descriptors.append(os.open(os.sep, _nofollow_directory_flags()))
        except OSError as exc:
            raise ProgramBenchTaskError(
                f"cannot open the filesystem root for {label}"
            ) from exc
        components = path.parts[1:]
        for index, component in enumerate(components):
            is_last = index == len(components) - 1
            descriptors.append(
                _open_real_directory(
                    component,
                    parent_fd=descriptors[-1],
                    label=(
                        label
                        if is_last
                        else f"path component {component!r} of {label}"
                    ),
                )
            )
            names.append(component)
        return descriptors, names
    except BaseException:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
        raise


def _directory_chain_is_stable(descriptors: list[int], names: list[str]) -> bool:
    try:
        for parent_fd, child_fd, name in zip(
            descriptors[:-1],
            descriptors[1:],
            names,
            strict=True,
        ):
            entry = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if _directory_identity(entry) != _directory_identity(os.fstat(child_fd)):
                return False
        return True
    except OSError:
        return False


def _load_task(tasks_root_fd: int, task_id: str) -> ProgramBenchTask:
    task_fd = _open_real_directory(
        task_id,
        parent_fd=tasks_root_fd,
        label=f"task directory {task_id!r}",
    )
    try:
        before = os.fstat(task_fd)
        try:
            leaf = os.stat("task.yaml", dir_fd=task_fd, follow_symlinks=False)
        except FileNotFoundError:
            raise ProgramBenchTaskError(
                f"task {task_id!r}: missing task.yaml"
            ) from None
        except OSError as exc:
            raise ProgramBenchTaskError(
                f"task {task_id!r}: cannot inspect task.yaml"
            ) from exc
        if stat.S_ISLNK(leaf.st_mode):
            raise ProgramBenchTaskError(
                f"task {task_id!r}: task.yaml must not be a symlink"
            )
        try:
            payload, _metadata = read_exact_regular_at(
                task_fd,
                "task.yaml",
                maximum=_MAX_TASK_YAML_BYTES,
                allow_empty=False,
            )
        except AuthorityIOError as exc:
            raise ProgramBenchTaskError(
                f"task {task_id!r}: cannot safely read task.yaml"
            ) from exc
        task = _construct_task(task_id, payload)
        try:
            after = os.stat(task_id, dir_fd=tasks_root_fd, follow_symlinks=False)
        except OSError as exc:
            raise ProgramBenchTaskError(
                f"task {task_id!r}: cannot revalidate task directory"
            ) from exc
        if _directory_identity(before) != _directory_identity(after):
            raise ProgramBenchTaskError(
                f"task {task_id!r}: task directory changed while being read"
            )
        return task
    finally:
        os.close(task_fd)


def _corpus_identity(tasks: Iterable[ProgramBenchTask]) -> str:
    digest = hashlib.sha256(_CORPUS_DIGEST_HEADER)
    for task in tasks:
        digest.update(task.task_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(task.task_yaml_sha256.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_corpus(tasks_root: Path) -> ProgramBenchCorpus:
    """Load + validate every task below ``tasks_root``.

    Every entry must be a real task directory; the evaluator's synthetic
    fixture task is left out and named in ``skipped_fixtures``. Tasks are
    returned in byte-wise order of their directory names.

    Raises ``FileNotFoundError`` if the directory is missing, or
    ``ProgramBenchTaskError`` on any validation failure.
    """

    requested = Path(os.path.abspath(Path(tasks_root)))
    if not os.path.lexists(requested):
        raise FileNotFoundError(
            f"ProgramBench tasks directory does not exist: {requested}"
        )
    label = f"ProgramBench tasks directory {requested}"
    # The directories above are resolved once to their canonical path, which
    # is then opened without following any link. The tasks directory itself
    # keeps its given name: it must be a real directory.
    try:
        canonical = requested.parent.resolve(strict=True) / requested.name
    except OSError as exc:
        raise ProgramBenchTaskError(f"cannot resolve the parent of {label}") from exc
    descriptors, names = _open_directory_chain(canonical, label=label)
    root_fd = descriptors[-1]
    try:
        root_before = os.fstat(root_fd)
        entries = os.listdir(root_fd)
        if len(entries) > _MAX_TASKS:
            raise ProgramBenchTaskError(
                f"ProgramBench tasks directory holds more than {_MAX_TASKS} entries"
            )
        skipped = tuple(sorted(entry for entry in entries if entry in FIXTURE_TASK_IDS))
        task_ids = sorted(
            (
                _validate_task_id(entry)
                for entry in entries
                if entry not in FIXTURE_TASK_IDS
            ),
            key=lambda value: value.encode("utf-8"),
        )
        if not task_ids:
            raise ProgramBenchTaskError(
                f"ProgramBench tasks directory holds no task: {requested}"
            )
        tasks = tuple(_load_task(root_fd, task_id) for task_id in task_ids)
        if (
            _directory_identity(root_before) != _directory_identity(os.fstat(root_fd))
            or sorted(os.listdir(root_fd)) != sorted(entries)
            or not _directory_chain_is_stable(descriptors, names)
        ):
            raise ProgramBenchTaskError(
                "ProgramBench tasks directory changed while being read"
            )
        return ProgramBenchCorpus(
            tasks=tasks,
            skipped_fixtures=skipped,
            identity_sha256=_corpus_identity(tasks),
        )
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def load_dataset(tasks_root: Path) -> tuple[ProgramBenchTask, ...]:
    """Return the validated tasks below ``tasks_root`` (see ``load_corpus``)."""

    return load_corpus(tasks_root).tasks


def filter_tasks(
    tasks: Iterable[ProgramBenchTask],
    *,
    task_ids: Iterable[str] | None = None,
    languages: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    limit: int | None = None,
) -> tuple[ProgramBenchTask, ...]:
    """Apply optional filters in declaration order: task_ids → languages →
    difficulties → limit.

    All filters are inclusive whitelists; empty / None means "no filter". A
    task without a difficulty label matches no difficulty filter.
    """

    out = list(tasks)
    if task_ids is not None:
        wanted = set(task_ids)
        if wanted:
            out = [task for task in out if task.task_id in wanted]
    if languages is not None:
        wanted_languages = set(languages)
        if wanted_languages:
            out = [task for task in out if task.language in wanted_languages]
    if difficulties is not None:
        wanted_difficulties = set(difficulties)
        if wanted_difficulties:
            out = [task for task in out if task.difficulty in wanted_difficulties]
    if limit is not None and limit > 0:
        out = out[:limit]
    return tuple(out)


SELECTION_SCHEMA = "crucible.programbench.selection.v1"
SCORED_TASKS = 5
"""Scored tasks in one selection. One more task, picked first, is the
development task: stubs, dry runs and calibration happen on it, and it is
never reported."""

EXCLUSION_REASONS = frozenset(
    {
        "terminal_ui",  # an interactive, full-screen or animated terminal display
        "daemon_or_server",  # a mode that stays running and serves requests
        "network_use",  # any feature that fetches or sends over a network
        "interpreter_or_plugin_loader",  # runs code, scripts or plugins it is given
    }
)
"""Why a candidate is passed over. A reason applies when the documentation
bundled in the candidate's task image describes such a feature at all, however
minor; nothing but that documentation is consulted. The four classes are
programs that argument-and-stdin probes cannot observe, or whose inputs are
code."""

_SELECTION_TIERS = ("easy", "medium")
_SELECTION_DIGEST_HEADER = b"crucible.programbench.selection.v1\0"


@dataclass(frozen=True)
class ProgramBenchExclusion:
    """One candidate passed over while walking the selection order."""

    task_id: str
    reason: str


@dataclass(frozen=True)
class ProgramBenchSelection:
    """The development task and the scored tasks, with the record that makes
    the choice reproducible: every candidate passed over on the way and why.

    ``tiers`` are the difficulty labels walked, in order. ``identity_sha256``
    binds the task files, the rule and its outcome; a pre-registration cites
    it.
    """

    development: ProgramBenchTask
    scored: tuple[ProgramBenchTask, ...]
    excluded: tuple[ProgramBenchExclusion, ...]
    tiers: tuple[str, ...]
    corpus_identity_sha256: str
    identity_sha256: str

    def to_payload(self) -> dict[str, Any]:
        """An operator-facing record. It names tasks, so it is never prompt
        material."""

        return {
            "schema": SELECTION_SCHEMA,
            "corpus_identity_sha256": self.corpus_identity_sha256,
            "tiers": list(self.tiers),
            "development": self.development.task_id,
            "scored": [task.task_id for task in self.scored],
            "excluded": [
                {"task_id": item.task_id, "reason": item.reason}
                for item in self.excluded
            ],
            "identity_sha256": self.identity_sha256,
        }


def selection_order(
    tasks: Iterable[ProgramBenchTask],
    difficulty: str,
) -> tuple[ProgramBenchTask, ...]:
    """The candidates of one difficulty label, in selection order.

    A candidate carries the label and lists at least one reference hash (the
    evaluator can then delete a submitted copy of the reference). The order
    is the byte order of the sha256 of the task id: fixed by the task list
    alone, and unrelated to name, language or repository.
    """

    _require_choice(difficulty, _DIFFICULTIES, label="selection difficulty")
    candidates = [
        task
        for task in tasks
        if task.difficulty == difficulty and task.reference_hashes
    ]
    return tuple(
        sorted(
            candidates,
            key=lambda task: hashlib.sha256(task.task_id.encode("utf-8")).digest(),
        )
    )


def _selection_identity(
    corpus_identity: str,
    tiers: tuple[str, ...],
    walked: list[tuple[str, str]],
) -> str:
    digest = hashlib.sha256(_SELECTION_DIGEST_HEADER)
    digest.update(corpus_identity.encode("ascii"))
    digest.update(b"\n")
    digest.update(",".join(tiers).encode("ascii"))
    digest.update(b"\n")
    for task_id, outcome in walked:
        digest.update(task_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(outcome.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def select_tasks(
    corpus: ProgramBenchCorpus,
    *,
    exclusions: dict[str, str],
    extend_to_medium: bool = False,
) -> ProgramBenchSelection:
    """Pick the development task and ``SCORED_TASKS`` scored tasks.

    The rule is mechanical. Walk ``selection_order`` of the ``easy``
    candidates. A candidate named in ``exclusions`` is passed over and
    recorded with its reason; the first candidate not passed over is the
    development task and the next ``SCORED_TASKS`` are the scored tasks, in
    walk order. Language plays no part.

    ``exclusions`` maps a task id to one of ``EXCLUSION_REASONS``. It is the
    operator's reading of the documentation in each candidate's task image,
    made in walk order. To keep the record exactly what decided the outcome,
    an exclusion is refused when it names a task that is not a candidate or
    one the walk never reaches.

    When the ``easy`` candidates do not yield enough tasks the selection
    fails, unless ``extend_to_medium`` is set: the walk then continues
    through the ``medium`` candidates in their own selection order, and the
    result says so in ``tiers``.
    """

    if type(corpus) is not ProgramBenchCorpus:
        raise ProgramBenchTaskError("selection needs a loaded corpus")
    if type(exclusions) is not dict:
        raise ProgramBenchTaskError("exclusions must be a mapping of task id to reason")
    if type(extend_to_medium) is not bool:
        raise ProgramBenchTaskError("extend_to_medium must be a boolean")
    for task_id, reason in exclusions.items():
        if type(task_id) is not str or type(reason) is not str:
            raise ProgramBenchTaskError("exclusions must map task ids to reasons")
        if reason not in EXCLUSION_REASONS:
            raise ProgramBenchTaskError(
                f"exclusion reason for {task_id!r} is outside the supported set "
                f"{sorted(EXCLUSION_REASONS)!r}"
            )

    wanted = 1 + SCORED_TASKS
    tiers: tuple[str, ...] = _SELECTION_TIERS if extend_to_medium else ("easy",)
    picked: list[ProgramBenchTask] = []
    excluded: list[ProgramBenchExclusion] = []
    walked: list[tuple[str, str]] = []
    used_tiers: list[str] = []
    candidate_ids: set[str] = set()
    for tier in tiers:
        order = selection_order(corpus.tasks, tier)
        candidate_ids.update(task.task_id for task in order)
        if len(picked) == wanted:
            continue
        used_tiers.append(tier)
        for task in order:
            if len(picked) == wanted:
                break
            passed_over = exclusions.get(task.task_id)
            if passed_over is None:
                picked.append(task)
                walked.append((task.task_id, "picked"))
            else:
                excluded.append(ProgramBenchExclusion(task.task_id, passed_over))
                walked.append((task.task_id, passed_over))

    reached = {task_id for task_id, _outcome in walked}
    for task_id in sorted(exclusions):
        if task_id not in candidate_ids:
            raise ProgramBenchTaskError(
                f"exclusion names {task_id!r}, which is not a selection candidate"
            )
        if task_id not in reached:
            raise ProgramBenchTaskError(
                f"exclusion names {task_id!r}, which the selection walk never reaches"
            )
    if len(picked) < wanted:
        raise ProgramBenchTaskError(
            f"selection needs {wanted} tasks and found {len(picked)} among the "
            f"{', '.join(tiers)} candidates"
        )
    final_tiers = tuple(used_tiers)
    return ProgramBenchSelection(
        development=picked[0],
        scored=tuple(picked[1:]),
        excluded=tuple(excluded),
        tiers=final_tiers,
        corpus_identity_sha256=corpus.identity_sha256,
        identity_sha256=_selection_identity(
            corpus.identity_sha256,
            final_tiers,
            walked,
        ),
    )


def task_identifiers_in_text(text: str, task: ProgramBenchTask) -> tuple[str, ...]:
    """Name the task fields whose value appears in ``text``.

    A solver that is told the task id, the upstream repository or the commit
    is being told which program to recall. Text meant for a model is checked
    with this before it is used, and a non-empty answer is a refusal. The
    comparison ignores letter case. The bare program name is not checked: the
    documentation in the workspace states it, and short names occur inside
    ordinary words.
    """

    if type(text) is not str:
        raise ProgramBenchTaskError("text to check must be a string")
    haystack = text.lower()
    owner, _, name = task.repository.lower().partition("/")
    needles = (
        ("task_id", task.task_id),
        ("image", task.image_repository),
        ("repository", f"{owner}/{name}"),
        ("repository", f"{owner}__{name}"),
        ("commit", task.commit),
        ("commit", task.commit[:7]),
    )
    found: list[str] = []
    for field_name, needle in needles:
        if needle.lower() in haystack and field_name not in found:
            found.append(field_name)
    return tuple(found)


__all__ = [
    "EXCLUSION_REASONS",
    "FIXTURE_TASK_IDS",
    "IMAGE_ORGANISATION",
    "IMAGE_TAG",
    "SCORED_TASKS",
    "SELECTION_SCHEMA",
    "ProgramBenchCorpus",
    "ProgramBenchExclusion",
    "ProgramBenchSelection",
    "ProgramBenchTask",
    "ProgramBenchTaskError",
    "filter_tasks",
    "load_corpus",
    "load_dataset",
    "select_tasks",
    "selection_order",
    "task_identifiers_in_text",
]
