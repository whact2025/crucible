# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Shared pytest policy for iterative project-suite verification.

Development verification needs more than the first failure so one repair
turn can address a coherent batch, but it must not let a pathological suite
produce an unbounded failure report.  This cap is deliberately separate from
the exact one-node probes used for breach observations.
"""

from __future__ import annotations


PYTEST_DEV_VERIFY_MAX_FAILURES = 16
PYTEST_DEV_VERIFY_MAXFAIL_ARG = f"--maxfail={PYTEST_DEV_VERIFY_MAX_FAILURES}"
# The short summary must name every failed and errored test so a red clean
# base can be compared test by test.  A project's ``addopts`` may set its own
# ``-r`` (httpx: ``-rxXs``) that drops those lines; a ``-r`` on the command
# line replaces it.  Nothing is deselected.
PYTEST_DEV_VERIFY_REPORT_ARG = "-rfE"


__all__ = [
    "PYTEST_DEV_VERIFY_MAX_FAILURES",
    "PYTEST_DEV_VERIFY_MAXFAIL_ARG",
    "PYTEST_DEV_VERIFY_REPORT_ARG",
]
