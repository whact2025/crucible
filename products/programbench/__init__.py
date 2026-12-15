# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""ProgramBench contracts, container steps and authoring support.

ProgramBench gives a solver a task image that holds a program's documentation
and an execute-only reference executable, with no network, and asks for source
code and a build script that reproduce the program's behaviour. The official
evaluator builds the submitted archive in a fresh container of the same image
and runs hidden behavioural tests against the result.

This package holds the suite's own parts; none of them calls a model:

- ``dataset.py`` — load + validate ``ProgramBenchTask`` records from a local
  copy of the benchmark's task list, and select tasks by a mechanical rule.
  It reads each task's ``task.yaml`` only and never the list of hidden tests
  that sits beside it. The task list is fetched out-of-band; there is no
  network path here.
- ``probe_spec.py`` — the closed schema of a probe: one invocation of the
  program under study, written as data (arguments, standard input, staged
  files, environment, captures, timeout), with a canonical form and hash.
- ``probe_driver.py`` — a standalone, standard-library-only file that runs a
  batch of probes against one fixed executable and records what it observed.
  It is copied into a container and run there by path; it imports nothing
  from this package.
- ``observations.py`` — observation records bound by hash, and the files a
  model role reads, rewritten from the records before every use.
- ``differential.py`` — compare the observations of a reference program with
  those of a candidate build for the same probes.
- ``submission.py`` — build the submission archive deterministically and
  refuse what must not be graded.
- ``integrity.py`` — deterministic checks on a submission and on what its
  build wrote; a task that fails them is held and never evaluated.
- ``evaluator_shim.py`` — a standalone file that runs the official evaluator
  in the evaluator's own environment, keeps everything it produces sealed,
  and prints one closed line of counts. It imports nothing from this package.
- ``eval.py`` — issue an evaluation attempt, accept a counts line only when
  it is bound to that attempt, keep the one-attempt ledger and the freeze
  records, and write the suite report.
- ``results.py`` — a task's evaluation as counts (tests counted, tests
  passed, the evaluator's error code) and the benchmark's score arithmetic
  (resolved, near, pass rate). The evaluator's own result file is hidden
  material and never enters these records.
- ``tree.py`` — host-side copies and digests of a candidate tree that never
  follow a symbolic link.
- ``containers.py`` — the derived reference image, the reference-probe and
  gate containers, probe batches and the task's container teardown.
- ``replay.py`` — build a submission archive in a fresh root container of
  the task image and report what the build wrote.
- ``gate.py`` and ``runners/programbench_gate.py`` — the probe gate the
  verification step runs: build the candidate and compare its observations
  with the reference's.
- ``starter_spec.py`` and ``explorer.py`` — the starter Spec and standing
  prompt texts, and the explorer role's prompts and answer parsing (probe
  specs as data, never commands).

The ``programbench`` workflow command runs this suite and starts its
containers through ``containers``, ``replay`` and ``gate``; nothing here
calls a model, and the evaluator runs only where an operator starts the
shim. Only ``dataset`` is re-exported here; the other modules are imported
by name, and the two standalone files stay importable without this package.
"""

from crucible.products.programbench.dataset import (
    EXCLUSION_REASONS,
    FIXTURE_TASK_IDS,
    IMAGE_ORGANISATION,
    IMAGE_TAG,
    SCORED_TASKS,
    ProgramBenchCorpus,
    ProgramBenchExclusion,
    ProgramBenchSelection,
    ProgramBenchTask,
    ProgramBenchTaskError,
    filter_tasks,
    load_corpus,
    load_dataset,
    select_tasks,
    selection_order,
    task_identifiers_in_text,
)

__all__ = [
    "EXCLUSION_REASONS",
    "FIXTURE_TASK_IDS",
    "IMAGE_ORGANISATION",
    "IMAGE_TAG",
    "SCORED_TASKS",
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
