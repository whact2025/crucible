# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Planning and the Architect admit a lost attempt with no status.

Every test of the planning suite of the bound (the plan wrapper and its
assay admission, the planning projection, the plan-outcome reconciliation,
the authoritative cost summary, the Architect walk and its tier rollup, the
plan review and selection hand-offs) runs again with each recovered call
played through the real adapter: a request lost on the SDK's own connection
error, with no status, whose retry was served.
"""

from __future__ import annotations

import pytest

from tests import test_server_error_bound as core
from tests import test_server_error_bound_planning as suite
from tests.transport_loss_play import rerun_namespace, transport_srv_result

_ORIGINAL = core.srv_result

globals().update(rerun_namespace(suite))


@pytest.fixture(autouse=True)
def _transport_loss_results(monkeypatch):
    monkeypatch.setattr(suite, "srv_result", transport_srv_result(_ORIGINAL, suite.MODEL))
