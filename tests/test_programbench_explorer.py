# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.explorer``.

Pure: no filesystem, no Docker, no model. Answers below are written by hand.
"""

from __future__ import annotations

import json
from typing import Any

import jsonschema
import pytest

from crucible.products.programbench import explorer, probe_spec
from crucible.products.programbench.explorer import (
    MAX_ERROR_CHARACTERS,
    OUTCOME_INVALID,
    OUTCOME_SPECS,
    OUTCOME_STOP,
    OUTCOME_UNAVAILABLE,
    ROUND_RECORD_SCHEMA,
    SYSTEM_PROMPT,
    ExplorerRound,
    ExplorerRoundRecord,
    parse_response,
    round_record,
    user_prompt,
)
from crucible.products.programbench.probe_spec import (
    SEED_SPECS,
    ProbeSpec,
    batch_response_schema,
    parse_batch,
)

# Hard cap of every generated batch, independent of the product constant.
_MAX_LENGTH = min(probe_spec.MAX_BATCH_SPECS, 64)


def _payloads(count: int) -> list[dict[str, Any]]:
    return [ProbeSpec(args=(f"p{index}",)).to_payload() for index in range(count)]


def _dump(value: object) -> str:
    return json.dumps(value)


def _fence(body: str) -> str:
    return f"```json\n{body}\n```"


def _validator() -> jsonschema.Draft202012Validator:
    schema = batch_response_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _refuse_parse(*_args: object, **_kwargs: object) -> tuple[ProbeSpec, ...]:
    raise AssertionError("parse_batch must not be called")


# ---------- answer forms ----------


def test_bare_array_is_accepted() -> None:
    body = _dump(_payloads(2))
    parsed = parse_response(f"  \n{body}\n\t", already_run=())
    assert parsed.outcome == OUTCOME_SPECS
    assert parsed.specs == (ProbeSpec(args=("p0",)), ProbeSpec(args=("p1",)))
    assert parsed.error is None


def test_one_whole_json_fence_is_accepted() -> None:
    parsed = parse_response("\n" + _fence(_dump(_payloads(3))) + "\n", already_run=())
    assert parsed.outcome == OUTCOME_SPECS
    assert len(parsed.specs) == 3


@pytest.mark.parametrize(
    "text",
    [
        "Here are the probes:\n" + _fence(_dump(_payloads(1))),
        _fence(_dump(_payloads(1))) + "\nDone.",
        _fence(_dump(_payloads(1))) + "\n" + _fence(_dump(_payloads(1))),
        "```JSON\n" + _dump(_payloads(1)) + "\n```",
        "```\n" + _dump(_payloads(1)) + "\n```",
        "```json " + _dump(_payloads(1)) + "```",
        " " + _dump(_payloads(1)),
        _dump(_payloads(1)) + " trailing words",
        _dump({"specs": _payloads(1)}),
        _dump(_payloads(1)[0]),
        "",
        "   ",
        "no json at all",
    ],
)
def test_anything_else_is_invalid(text: str) -> None:
    parsed = parse_response(text, already_run=())
    assert parsed.outcome == OUTCOME_INVALID
    assert parsed.specs == ()
    assert parsed.error


def test_no_text_is_invalid() -> None:
    parsed = parse_response(None, already_run=())
    assert parsed.outcome == OUTCOME_INVALID
    assert parsed.error == "the answer holds no text"


def test_oversize_answer_is_refused_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(explorer, "_MAX_RESPONSE_CHARACTERS", 100)
    monkeypatch.setattr(probe_spec, "parse_batch", _refuse_parse)
    parsed = parse_response("[" + " " * 100 + "]", already_run=())
    assert parsed.outcome == OUTCOME_INVALID
    assert parsed.error is not None and "exceeds" in parsed.error


def test_bad_spec_is_invalid_with_the_refusal_text() -> None:
    bad = _payloads(2)
    bad[1]["args"] = [".git/config"]
    parsed = parse_response(_dump(bad), already_run=())
    assert parsed.outcome == OUTCOME_INVALID
    assert parsed.error is not None and parsed.error.startswith("batch[1]")
    assert ".git/config" not in parsed.error


# ---------- the empty answer ----------


@pytest.mark.parametrize(
    "text", ["[]", "  []\n", "[ \n\t\r ]", _fence("[]"), _fence("[\n]"), "\n" + _fence(" [ ] ")]
)
def test_empty_array_is_stop_without_parse_batch(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.setattr(probe_spec, "parse_batch", _refuse_parse)
    parsed = parse_response(text, already_run=())
    assert parsed.outcome == OUTCOME_STOP
    assert parsed.specs == () and parsed.error is None
    assert parsed.already_run_hashes == ()


def test_parse_batch_itself_refuses_the_empty_answer() -> None:
    # The reason the empty answer is decided first.
    with pytest.raises(probe_spec.ProbeSpecError):
        parse_batch("[]")


# ---------- duplicates and de-duplication ----------


def test_duplicate_hashes_in_one_answer_are_invalid() -> None:
    one = ProbeSpec(args=("x",)).to_payload()
    reordered = dict(reversed(list(one.items())))
    parsed = parse_response(_dump([one, reordered]), already_run=())
    assert parsed.outcome == OUTCOME_INVALID
    assert parsed.error is not None and "same spec hash" in parsed.error


def test_specs_already_run_are_dropped() -> None:
    seed_hashes = {spec.spec_hash for spec in SEED_SPECS}
    answer = [SEED_SPECS[1].to_payload(), *_payloads(2), SEED_SPECS[3].to_payload()]
    parsed = parse_response(_dump(answer), already_run=seed_hashes)
    assert parsed.outcome == OUTCOME_SPECS
    assert parsed.specs == (ProbeSpec(args=("p0",)), ProbeSpec(args=("p1",)))
    assert parsed.already_run_hashes == (SEED_SPECS[1].spec_hash, SEED_SPECS[3].spec_hash)
    assert parsed.spec_hashes == tuple(spec.spec_hash for spec in parsed.specs)


def test_an_answer_of_only_run_specs_is_stop() -> None:
    hashes = [spec.spec_hash for spec in SEED_SPECS]
    answer = [spec.to_payload() for spec in SEED_SPECS[:2]]
    parsed = parse_response(_fence(_dump(answer)), already_run=hashes)
    assert parsed.outcome == OUTCOME_STOP
    assert parsed.already_run_hashes == tuple(hashes[:2])


def test_spec_bytes_round_trip() -> None:
    parsed = parse_response(_dump(_payloads(3)), already_run=())
    raw = parsed.spec_bytes()
    assert parse_batch(raw, canonical=True) == parsed.specs
    with pytest.raises(ValueError):
        ExplorerRound(outcome=OUTCOME_STOP).spec_bytes()


# ---------- the response schema agrees with parse_batch ----------


@pytest.mark.parametrize("length", range(1, _MAX_LENGTH + 1))
def test_schema_and_parsing_agree_for_every_length(length: int) -> None:
    validator = _validator()
    valid = _payloads(length)
    assert validator.is_valid(valid)
    parsed = parse_response(_dump(valid), already_run=())
    assert parsed.outcome == OUTCOME_SPECS
    assert len(parsed.specs) == length

    timeout = _payloads(length)
    timeout[-1]["timeout_seconds"] = 0
    extra = _payloads(length)
    extra[0]["shell"] = "true"
    missing = _payloads(length)
    del missing[length // 2]["format"]
    for invalid in (timeout, extra, missing):
        assert not validator.is_valid(invalid)
        assert parse_response(_dump(invalid), already_run=()).outcome == OUTCOME_INVALID


def test_schema_and_parsing_agree_on_the_count_limit_and_the_empty_answer() -> None:
    validator = _validator()
    too_many = _payloads(_MAX_LENGTH + 1)
    if _MAX_LENGTH == probe_spec.MAX_BATCH_SPECS:
        assert not validator.is_valid(too_many)
        assert parse_response(_dump(too_many), already_run=()).outcome == OUTCOME_INVALID
    assert validator.is_valid([])
    assert parse_response("[]", already_run=()).outcome == OUTCOME_STOP


# ---------- prompts ----------


def test_system_prompt_states_the_answer_rules() -> None:
    assert probe_spec.SPEC_FORMAT in SYSTEM_PROMPT
    assert "`[]`" in SYSTEM_PROMPT
    assert "```json" in SYSTEM_PROMPT
    assert "UNTRUSTED DATA" in SYSTEM_PROMPT
    assert ".pb/obs/" in SYSTEM_PROMPT
    assert f"At\nmost {probe_spec.MAX_BATCH_SPECS} specs" in SYSTEM_PROMPT


def test_system_prompt_example_is_a_valid_answer() -> None:
    example = SYSTEM_PROMPT.split("Example answer:\n", 1)[1]
    parsed = parse_response(example, already_run=())
    assert parsed.outcome == OUTCOME_SPECS
    assert len(parsed.specs) == 1


def test_user_prompt() -> None:
    text = user_prompt(round_number=2, rounds_left=4, already_run=9)
    assert text.startswith("Exploration round 2.")
    assert "4 more round(s)" in text
    assert "9 distinct probe spec(s)" in text
    assert "last round" in user_prompt(round_number=6, rounds_left=0, already_run=0)
    for bad in (
        {"round_number": 0, "rounds_left": 0, "already_run": 0},
        {"round_number": 1, "rounds_left": -1, "already_run": 0},
        {"round_number": 1, "rounds_left": 0, "already_run": -1},
        {"round_number": True, "rounds_left": 0, "already_run": 0},
    ):
        with pytest.raises(ValueError):
            user_prompt(**bad)


# ---------- the round record ----------


def test_explorer_round_invariants() -> None:
    spec = ProbeSpec(args=("a",))
    with pytest.raises(ValueError):
        ExplorerRound(outcome="unavailable")
    with pytest.raises(ValueError):
        ExplorerRound(outcome=OUTCOME_SPECS)
    with pytest.raises(ValueError):
        ExplorerRound(outcome=OUTCOME_STOP, specs=(spec,))
    with pytest.raises(ValueError):
        ExplorerRound(outcome=OUTCOME_INVALID)
    with pytest.raises(ValueError):
        ExplorerRound(outcome=OUTCOME_STOP, already_run_hashes=("x",))


def test_specs_round_record() -> None:
    response = _dump(_payloads(2))
    parsed = parse_response(response, already_run=())
    record = round_record(
        round_number=3,
        response=response,
        parsed=parsed,
        container_id="c0ffee",
        usage={"output_tokens": 120, "cost_usd": 0.25},
    )
    assert record.outcome == OUTCOME_SPECS
    assert record.observation_round == 4
    assert record.spec_hashes == parsed.spec_hashes
    assert record.usage == (("cost_usd", 0.25), ("output_tokens", 120))
    payload = json.loads(record.canonical_bytes())
    assert payload == record.to_payload()
    assert payload["schema"] == ROUND_RECORD_SCHEMA
    assert payload["round"] == 3
    assert payload["observation_round"] == 4
    assert payload["response"] == response
    assert payload["container_id"] == "c0ffee"
    assert payload["usage"] == {"cost_usd": 0.25, "output_tokens": 120}
    assert record.canonical_bytes().isascii()
    with pytest.raises(ValueError, match="reference container"):
        round_record(round_number=3, response=response, parsed=parsed)


def test_unavailable_round_record_keeps_hashes_and_no_observation_round() -> None:
    parsed = parse_response(_dump(_payloads(1)), already_run=())
    record = round_record(
        round_number=1,
        response="x",
        parsed=parsed,
        unavailable_error="E" * (MAX_ERROR_CHARACTERS + 50),
    )
    assert record.outcome == OUTCOME_UNAVAILABLE
    assert record.observation_round is None
    assert record.spec_hashes == parsed.spec_hashes
    assert record.container_id is None
    assert record.error is not None and len(record.error) == MAX_ERROR_CHARACTERS


def test_stop_and_invalid_round_records() -> None:
    stop = round_record(round_number=2, response="[]", parsed=parse_response("[]", already_run=()))
    assert stop.outcome == OUTCOME_STOP
    assert stop.spec_hashes == () and stop.error is None
    assert stop.observation_round is None
    invalid = round_record(round_number=2, response=None, parsed=parse_response(None, already_run=()))
    assert invalid.outcome == OUTCOME_INVALID and invalid.error
    assert invalid.response_sha256 is None
    assert stop.response_sha256 is not None and len(stop.response_sha256) == 64
    with pytest.raises(ValueError, match="only a specs round"):
        round_record(
            round_number=2,
            response="[]",
            parsed=parse_response("[]", already_run=()),
            unavailable_error="boom",
        )
    with pytest.raises(ValueError, match="names a container"):
        round_record(
            round_number=2,
            response="[]",
            parsed=parse_response("[]", already_run=()),
            container_id="c0ffee",
        )


@pytest.mark.parametrize(
    "usage",
    [{"Cost": 1.0}, {"cost": -1.0}, {"cost": float("nan")}, {"cost": True}, {"cost": "1"}],
)
def test_round_record_refuses_bad_usage(usage: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        round_record(
            round_number=1,
            response="[]",
            parsed=parse_response("[]", already_run=()),
            usage=usage,
        )


def test_round_record_refuses_round_zero() -> None:
    with pytest.raises(ValueError):
        ExplorerRoundRecord(
            round_number=0,
            outcome=OUTCOME_STOP,
            response=None,
            spec_hashes=(),
            already_run_hashes=(),
            error=None,
            container_id=None,
            usage=(),
        )
