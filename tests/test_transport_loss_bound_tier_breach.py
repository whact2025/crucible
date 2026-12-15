# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Reviews, the attack child and the tier admit a lost attempt with no status.

Every test of the tier and attack-phase suite of the bound (the review's
debit and debt stops, implementer completion, the resume partition, the
attack child's paid roles, the tier's record, cleanup terminal and
finalization gates, the fold of a bounded attack child) runs again with each
recovered call played through the real adapter: a request lost on the SDK's
own connection error, with no status, whose retry was served. Where the suite
grafts a lost attempt onto a served reply, the graft takes the lost attempt
the adapter booked.
"""

from __future__ import annotations

import pytest

from crucible.backends.cost_bounds import SERVER_ERROR_BOUND_POLICY

from tests import test_server_error_bound as core
from tests import test_server_error_bound_tier_breach as suite
from tests.transport_loss_play import (
    rerun_namespace,
    transport_loss_play,
    transport_srv_result,
)

_ORIGINAL = core.srv_result
_ORIGINAL_BOUNDED = suite._bounded

globals().update(rerun_namespace(suite))


def _played_bounded(result, upper=suite.UPPER):
    """The suite's graft, with the lost attempt the adapter booked.

    The play's input bound is chosen so that its worst case on the suite's
    price row (one output token sent) is ``upper``.
    """

    output_rate = suite.ROW.output_per_mtok / 1_000_000
    input_rate = suite.ROW.input_per_mtok / 1_000_000
    input_bound = round((upper - output_rate) / input_rate)
    play = transport_loss_play(
        model=suite.MODEL, input_bound=input_bound, output_limit=1, served=(1, 1),
    )
    bounds = play.usage.cost_bounds
    assert bounds is not None, "the adapter booked no bound for the lost attempt"
    (lost,) = [s for s in bounds.segments if s.policy == SERVER_ERROR_BOUND_POLICY]
    assert lost.upper_bound_usd == pytest.approx(upper, rel=1e-9)
    return _ORIGINAL_BOUNDED(result, upper=lost.upper_bound_usd)


@pytest.fixture(autouse=True)
def _transport_loss_results(monkeypatch):
    monkeypatch.setattr(suite, "srv_result", transport_srv_result(_ORIGINAL, suite.MODEL))
    monkeypatch.setattr(suite, "_bounded", _played_bounded)
