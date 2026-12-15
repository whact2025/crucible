# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""ProgramBench runner modules.

- ``programbench_gate.py``: the ``dev_verify`` runner of a ProgramBench task,
  the differential probe gate of ``crucible.products.programbench.gate`` run
  under the ProgramBench authoring exec profile.

The runner contract is the one of ``assay.bench``: BenchConfig JSON in on
stdin, one KPI JSON object out on stdout.
"""
