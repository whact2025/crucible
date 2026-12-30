<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Rubric calibration

Calibration measures decision accuracy, false passes/rejections, criterion
coverage, evidence recall, injection resistance, and stability against retained
cases. The offline fixtures cover every active rubric.

```bash
uv run python -m pytest tests/test_rubric_calibration.py tests/test_rubrics.py
```

[The calibration module](../rubrics/calibration.py) loads cases and
predictions, checks inventory coverage and scores the predictions. The rubric
digest covers the loaded rubric. The input digest includes that digest and the
ordered artifact, context and prior sources. Generation checks both digests
and the case ID. Predictions record provider and model separately. Switching
routes alone leaves the input digest unchanged.

Keep generated proposals separate from source evidence. Include adversarial
cases for missing sources, prompt injection, contradictory prior findings,
truncation, unsupported decisions, and false approval. Update the fixture
inventory when an active rubric changes. Golden offline scores test contract
behavior; they do not establish a model's real-world quality.

The [threshold test](../tests/test_rubric_calibration_live.py) carries the
`llm_live` marker. It scores a prediction JSONL file supplied through
`CRUCIBLE_RUBRIC_CALIBRATION_PREDICTIONS` and skips when that variable is
unset. It makes no model calls. The default p95 cost and latency thresholds
are US$0.25 and 120 seconds. They apply to reported results after generation.

For new predictions, `generate_with_backend` takes a caller-supplied backend
and adapter. The caller must arrange authorization, credentials, budget
enforcement and route provenance separately. Retain token and cost
completeness and terminal outcomes alongside the prediction file.
See [rubric contracts](../rubrics/README.md).
