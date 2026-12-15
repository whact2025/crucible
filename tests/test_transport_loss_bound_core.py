# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The bound's core readers admit a lost attempt with no status.

The admitting and refusing tests of the bound's core suite (coverage, debit,
accumulator, budget ledger, invocation-limit guard, run coverage) run again
with each recovered call played through the real adapter: a request lost on
the SDK's own connection error, with no status, whose retry was served. The
tests that forge a status into the trace stay in their own suite; the replay
of this kind of loss is tested beside the adapter.
"""

from __future__ import annotations

import pytest

from tests import test_server_error_bound as suite
from tests.transport_loss_play import rerun_namespace, transport_srv_result

_ORIGINAL = suite.srv_result

globals().update(rerun_namespace(suite, names=(
    "test_a_recovered_server_error_is_covered_with_its_worst_case_debit",
    "test_shape_rejects_every_other_bound",
    "test_shape_refuses_a_segment_of_another_policy_beside_a_server_error_segment",
    "test_a_record_without_a_trace_needs_a_replaying_ledger",
    "test_a_diagnostic_run_never_admits_a_server_error_bound",
    "test_accumulator_debits_the_worst_case_and_keeps_raw_debt_visible",
    "test_record_level_debt_is_explained_only_with_admission",
    "test_any_other_debt_beside_a_bound_still_zeroes_remaining",
    "test_an_unexplained_incomplete_call_beside_a_bound_is_not_covered",
    "test_exact_segments_must_equal_the_served_pricing_segments",
    "test_a_diagnostic_accumulator_treats_a_server_error_bound_as_debt",
    "test_the_cap_trips_on_the_worst_case_not_the_observed_cost",
    "test_summary_check_rejects_forged_or_mismatched_entries",
    "test_a_covered_label_does_not_explain_an_incomplete_call_without_an_entry",
    "test_ledger_admits_a_replayed_bound_and_debits_its_worst_case",
    "test_ledger_revokes_any_other_incomplete_call",
    "test_ledger_ends_on_budget_when_the_worst_case_crosses_the_role_cap",
    "test_under_a_limit_mode_a_rescued_call_still_revokes_and_the_next_call_raises",
    "test_run_bound_coverage_needs_the_run_to_admit_the_policy",
)))


@pytest.fixture(autouse=True)
def _transport_loss_results(monkeypatch):
    monkeypatch.setattr(suite, "srv_result", transport_srv_result(_ORIGINAL, suite.MODEL))
