# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The plan competition admits a lost attempt with no status.

Every test of the plan competition's suite of the bound (corrections,
candidate reviews, the comparison, drafts, the synthesis review and its
revision, the published block and the budget) runs again with the labelled
call carrying the lost attempt and the trace the real adapter booked for a
request lost on the SDK's own connection error, with no status, whose retry
was served. The served reply stays the pool's.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from assay import (
    UsageCostBoundSegment,
    UsageCostBounds,
    UsagePricingEvidence,
)

from crucible.backends.cost_bounds import (
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)

from tests import test_plan_competition_server_error as suite
from tests.transport_loss_play import rerun_namespace, transport_loss_play

globals().update(rerun_namespace(suite))


def _played_recovered(result, *, output_limit=1000):
    """The pool's served reply after one attempt the adapter lost and bounded."""

    (served,) = result.pricing_evidence.segments
    play = transport_loss_play(
        model=suite.MODEL, input_bound=5000, output_limit=output_limit, served=(1, 1),
    )
    bounds = play.usage.cost_bounds
    assert bounds is not None, "the adapter booked no bound for the lost attempt"
    (lost,) = [s for s in bounds.segments if s.policy == SERVER_ERROR_BOUND_POLICY]
    recovered = replace(
        result,
        usage=replace(result.usage, cost_bounds=UsageCostBounds(
            (
                lost,
                UsageCostBoundSegment(
                    served.input_tokens, served.output_tokens,
                    served.cache_creation_tokens, served.cache_read_tokens,
                    served.cost_usd, served.cost_usd, EXACT_COST_BOUND_POLICY,
                ),
            ),
            True,
        )),
        completeness=replace(
            result.completeness, token_usage_complete=False, cost_complete=False,
        ),
        pricing_evidence=UsagePricingEvidence(
            result.pricing_evidence.segments, complete=False,
        ),
        execution_trace=replace(
            result.execution_trace,
            backend=play.execution_trace.backend,
            requested_model=play.execution_trace.requested_model,
            events=play.execution_trace.events,
        ),
    )
    return recovered, lost.upper_bound_usd


@pytest.fixture(autouse=True)
def _transport_loss_results(monkeypatch):
    monkeypatch.setattr(suite, "_as_recovered_server_error", _played_recovered)
