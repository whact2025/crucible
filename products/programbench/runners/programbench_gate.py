# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The ProgramBench ``dev_verify`` runner: the differential probe gate.

A task's starter Spec names this module as its ``dev_verify`` runner. The
build-and-verify step launches it with BenchConfig JSON on stdin and the
authoring workspace as its working directory; it writes one KPI JSON object on
stdout and nothing on stderr. The containment profile is fixed here, never
taken from BenchConfig: the gate always runs under
``PROGRAMBENCH_EXEC_PROFILE``.
"""

from __future__ import annotations

import sys

from crucible.common.runners.container_exec import PROGRAMBENCH_EXEC_PROFILE
from crucible.products.programbench import gate


def main() -> int:
    """Run the gate on this process's stdin and stdout."""

    return gate.main(sys.stdin, sys.stdout, profile=PROGRAMBENCH_EXEC_PROFILE)


if __name__ == "__main__":
    sys.exit(main())
