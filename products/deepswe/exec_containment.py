# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""DeepSWE-facing exports for the shared contained-execution engine.

Benchmark-neutral mechanics live under :mod:`crucible.common.runners`; this
module exposes the DeepSWE profile and its established product import path.
"""

from crucible.common.runners.container_exec import (
    CONTAINMENT_NOT_STARTED_RC,
    CONTAINMENT_UNUSABLE_RC,
    CensusSink,
    ContainerExecProfile,
    DEEPSWE_EXEC_PROFILE,
    ExecContainmentError,
    SupervisorCensus,
    parse_supervisor_census,
    run_contained_docker_exec,
    supervisor_census,
)


__all__ = [
    "CONTAINMENT_NOT_STARTED_RC",
    "CONTAINMENT_UNUSABLE_RC",
    "CensusSink",
    "ContainerExecProfile",
    "DEEPSWE_EXEC_PROFILE",
    "ExecContainmentError",
    "SupervisorCensus",
    "parse_supervisor_census",
    "run_contained_docker_exec",
    "supervisor_census",
]
