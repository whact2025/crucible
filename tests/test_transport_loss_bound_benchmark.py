# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The benchmark row and the single call admit a lost attempt with no status.

Every test of the benchmark suite of the bound (row fields, rollup,
lifecycle row and its validator, reuse and resume, rankability, the cascade
task's grade, the sweep budget, the single call and Implement) runs again with
each recovered call played through the real adapter: a request lost on the
SDK's own connection error, with no status, whose retry was served.
"""

from __future__ import annotations

import pytest

from tests import test_server_error_bound as core
from tests import test_server_error_bound_benchmark as suite
from tests.transport_loss_play import rerun_namespace, transport_srv_result

_ORIGINAL = core.srv_result

globals().update(rerun_namespace(suite))


@pytest.fixture(autouse=True)
def _transport_loss_results(monkeypatch):
    monkeypatch.setattr(suite, "srv_result", transport_srv_result(_ORIGINAL, suite.MODEL))
