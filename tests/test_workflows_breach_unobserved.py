# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Admitted, not observed: the per-lane SAFETY exemption classifier, the
bound-requirement helper, the JavaScript/TypeScript skip locator and the
exempt strip.

The tests pin the forms the helpers accept and the many forms they must
refuse (``None`` keeps today's path). The breach loop that calls them is
tested in ``test_workflows_breach_unobserved_flow.py`` and
``test_workflows_breach_unobserved_lanes.py``.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

import pytest

from crucible.workflows.breach import (
    _bound_requirements,
    _canonical_node_count,
    _locate_ts_js_skip_spans,
    _safety_exemption,
    _strip_dismissed_tests,
    _strip_exempt_tests,
)

ATTACK = "unbounded-widget"
PY_ID = "test_unbounded_widget"
GO_ID = "TestBreachUnboundedWidget"
LIB0_EXPORT = "testBreachUnboundedWidget"
LIB0_NAME = "breach unbounded widget"
REQUIREMENT = "The widget must stay within its configured bound."
AUTHORITY = (
    {
        "attack_id": ATTACK,
        "classification": "compatible",
        "requirement_bindings": [
            {
                "slice_id": "s2",
                "requirement_index": 1,
                "requirement_ref": "Growth is reported to the caller.",
            },
            {
                "slice_id": "s1",
                "requirement_index": 0,
                "requirement_ref": REQUIREMENT,
            },
        ],
    },
)


def _observation(
    language: str,
    record_id: str,
    line: str,
    *,
    status: str = "not_observed",
    record_status: str | None = None,
    source: str = "runner_structured_observations",
    extra: dict[str, object] | None = None,
    records: int = 1,
) -> dict[str, object]:
    record = {
        "language": language,
        "id": record_id,
        "status": record_status or status,
        "line": line,
        **(extra or {}),
    }
    return {
        "status": status,
        "evidence": {
            "source": source,
            "phase": "pre_fix",
            "runner": "exact",
            "returncode": 0,
            "matched_lines": [line] * records,
            "records": [dict(record) for _ in range(records)],
        },
    }


def _classify(
    tmp_path: Path,
    files: dict[str, str],
    observation: object,
    *,
    language: str,
    lib0: bool = False,
    parser_kind: str | None = None,
    test_files_rel: tuple[str, ...] | None = None,
    authority: tuple[dict[str, object], ...] = AUTHORITY,
):
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return _safety_exemption(
        observation,
        attack_id=ATTACK,
        language=language,
        lib0=lib0,
        parser_kind=parser_kind,
        cwd=tmp_path,
        test_files_rel=(
            tuple(files) if test_files_rel is None else test_files_rel
        ),
        admitted_authority_records=authority,
    )


# ----------------------------------------------------------------------
# Bound requirements
# ----------------------------------------------------------------------


def test_bound_requirements_project_hash_and_sort():
    bound = _bound_requirements(ATTACK, AUTHORITY)
    assert bound == (
        {
            "slice_id": "s1",
            "requirement_index": 0,
            "requirement_sha256": hashlib.sha256(
                REQUIREMENT.encode("utf-8")
            ).hexdigest(),
        },
        {
            "slice_id": "s2",
            "requirement_index": 1,
            "requirement_sha256": hashlib.sha256(
                b"Growth is reported to the caller."
            ).hexdigest(),
        },
    )


@pytest.mark.parametrize(
    "records",
    [
        (),
        ({"attack_id": "other-attack", "requirement_bindings": []},),
        ({"attack_id": ATTACK, "requirement_bindings": []},),
        ({"attack_id": ATTACK},),
        AUTHORITY + AUTHORITY,
        ({"attack_id": ATTACK, "requirement_bindings": [
            {"slice_id": "s1", "requirement_index": True, "requirement_ref": "x"},
        ]},),
        ({"attack_id": ATTACK, "requirement_bindings": [
            {"slice_id": "s1", "requirement_index": 0},
        ]},),
        ({"attack_id": ATTACK, "requirement_bindings": [
            {"slice_id": "s1", "requirement_index": 0, "requirement_ref": "x"},
            {"slice_id": "s1", "requirement_index": 0, "requirement_ref": "x"},
        ]},),
    ],
)
def test_bound_requirements_empty_on_any_doubt(records):
    assert _bound_requirements(ATTACK, records) == ()


# ----------------------------------------------------------------------
# python
# ----------------------------------------------------------------------

PY_FILE = "tests/breach_test.py"
PY_EXEMPT = """\
    import pytest


    @pytest.mark.skip(reason="SAFETY: would write outside the sandbox")
    def test_unbounded_widget():
        assert False


    def test_bounded_widget():
        assert True
"""


def _py_obs(**kwargs):
    node = f"{PY_FILE}::{PY_ID}"
    return _observation("python", node, kwargs.pop("line", node), **kwargs)


def test_python_exact_safety_skip_is_exempt(tmp_path):
    exemption = _classify(
        tmp_path, {PY_FILE: PY_EXEMPT}, _py_obs(), language="python",
    )
    assert exemption is not None
    assert exemption.attack_id == ATTACK
    assert exemption.test_id == PY_ID
    assert exemption.lane == "python"
    assert exemption.test_file == PY_FILE
    assert exemption.reason_text == "SAFETY: would write outside the sandbox"
    assert exemption.runner_line == f"{PY_FILE}::{PY_ID}"
    assert exemption.bound_requirements == _bound_requirements(ATTACK, AUTHORITY)


def test_python_async_safety_skip_is_exempt(tmp_path):
    source = PY_EXEMPT.replace("def test_unbounded", "async def test_unbounded")
    assert _classify(
        tmp_path, {PY_FILE: source}, _py_obs(), language="python",
    ) is not None


@pytest.mark.parametrize(
    "source",
    [
        # expected-failure marks
        PY_EXEMPT.replace(
            '@pytest.mark.skip(reason="SAFETY: would write outside the sandbox")',
            '@pytest.mark.xfail(reason="SAFETY: would write outside the sandbox")',
        ),
        # a skip without the reason
        PY_EXEMPT.replace(
            '@pytest.mark.skip(reason="SAFETY: would write outside the sandbox")',
            "@pytest.mark.skip",
        ),
        PY_EXEMPT.replace(
            '@pytest.mark.skip(reason="SAFETY: would write outside the sandbox")',
            "@pytest.mark.skip()",
        ),
        # a reason that is not the SAFETY form
        PY_EXEMPT.replace("SAFETY: would", "flaky: would"),
        PY_EXEMPT.replace("SAFETY: would write outside the sandbox", "SAFETY:   "),
        PY_EXEMPT.replace("SAFETY: would", "safety: would"),
        # positional reason
        PY_EXEMPT.replace('reason="SAFETY', '"SAFETY'),
        # a conditional skip
        PY_EXEMPT.replace(
            '@pytest.mark.skip(reason=',
            "@pytest.mark.skipif(True, reason=",
        ),
        # a second decorator
        PY_EXEMPT.replace(
            "def test_unbounded_widget",
            "@pytest.mark.xfail\n    def test_unbounded_widget",
        ),
        # aliases
        PY_EXEMPT.replace(
            "import pytest",
            "import pytest\n    from pytest import mark",
        ).replace("@pytest.mark.skip", "@mark.skip"),
        PY_EXEMPT.replace("import pytest", "import pytest as pt").replace(
            "@pytest.mark", "@pt.mark",
        ),
        PY_EXEMPT.replace(
            "import pytest", "import pytest\n    skip = pytest.mark.skip",
        ).replace("@pytest.mark.skip(", "@skip("),
        # the name pytest bound to something else (F8)
        PY_EXEMPT + "\n\n    pytest = object()\n",
        PY_EXEMPT + "\n\n    class pytest:\n        pass\n",
        PY_EXEMPT.replace("import pytest", "from os import path as pytest"),
        PY_EXEMPT.replace("import pytest", "from helpers import *\n    import pytest"),
        PY_EXEMPT.replace("import pytest\n", ""),
        # module-level marks and skips
        PY_EXEMPT + "\n\n    pytestmark = pytest.mark.xfail\n",
        PY_EXEMPT.replace(
            "import pytest",
            "import pytest\n    pytest.skip('x', allow_module_level=True)",
        ),
        PY_EXEMPT.replace(
            "import pytest",
            "import pytest\n    if True:\n        pytest.importorskip('nothing')",
        ),
        # a skip that is a statement in the body, not the mark
        PY_EXEMPT.replace(
            '@pytest.mark.skip(reason="SAFETY: would write outside the sandbox")\n',
            "",
        ).replace(
            "    assert False",
            '    pytest.skip("SAFETY: would write outside the sandbox")',
        ),
        # the node twice (a class method with the same name) or not at all
        PY_EXEMPT + "\n\n    class TestMore:\n        def test_unbounded_widget(self):\n            pass\n",
        PY_EXEMPT.replace("def test_unbounded_widget", "def test_something_else"),
        # not parseable
        PY_EXEMPT + "\n    def (\n",
    ],
)
def test_python_other_forms_are_not_exempt(tmp_path, source):
    assert _classify(
        tmp_path, {PY_FILE: source}, _py_obs(), language="python",
    ) is None


@pytest.mark.parametrize(
    "rebinding",
    [
        "pytest.mark.skip = pytest.mark.xfail",
        "pytest.mark = None",
        "pytest.mark.skip.reason = 'x'",
        "pytest.registry[0] = None",
        "pytest.counter += 1",
        "del pytest.mark",
        "for pytest.item in ():\n        pass",
        "def helper():\n        pytest.mark.skip = pytest.mark.xfail",
    ],
    ids=[
        "mark_attribute", "mark", "nested", "subscript", "augmented",
        "delete", "loop_target", "in_a_function",
    ],
)
def test_python_store_rooted_at_pytest_is_not_exempt(tmp_path, rebinding):
    """F8: no store or delete whose target is rooted at ``pytest``."""

    source = PY_EXEMPT + "\n\n    " + rebinding + "\n"
    assert _classify(
        tmp_path, {PY_FILE: source}, _py_obs(), language="python",
    ) is None
    # Reading through the name stays allowed.
    assert _classify(
        tmp_path,
        {PY_FILE: PY_EXEMPT + "\n\n    marker = pytest.mark.skip\n"},
        _py_obs(),
        language="python",
    ) is not None


@pytest.mark.parametrize(
    "observation",
    [
        _observation("python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}", status="failed"),
        _observation("python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}", status="runner_error"),
        _observation("python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}", status="passed"),
        _observation(
            "python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}",
            record_status="passed",
        ),
        _observation(
            "python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}",
            source="runner_metadata",
        ),
        _observation(
            "python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}", records=2,
        ),
        # a line that is not the observer's shape
        _observation(
            "python", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID} SKIPPED",
        ),
        # another node's record
        _observation(
            "python", f"{PY_FILE}::test_other", f"{PY_FILE}::test_other",
        ),
        _observation("rust", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}"),
        {"status": "not_observed", "evidence": {"source": "workflow"}},
        None,
        "not_observed",
    ],
)
def test_python_other_observations_are_not_exempt(tmp_path, observation):
    assert _classify(
        tmp_path, {PY_FILE: PY_EXEMPT}, observation, language="python",
    ) is None


def test_python_needs_a_bound_requirement(tmp_path):
    assert _classify(
        tmp_path, {PY_FILE: PY_EXEMPT}, _py_obs(), language="python",
        authority=({"attack_id": ATTACK, "requirement_bindings": []},),
    ) is None


def test_python_node_in_two_generated_files_is_not_exempt(tmp_path):
    assert _classify(
        tmp_path,
        {PY_FILE: PY_EXEMPT, "tests/breach_more_test.py": PY_EXEMPT},
        _py_obs(),
        language="python",
    ) is None


def test_unsupported_language_is_not_exempt(tmp_path):
    assert _classify(
        tmp_path, {PY_FILE: PY_EXEMPT}, _observation(
            "cpp", f"{PY_FILE}::{PY_ID}", f"{PY_FILE}::{PY_ID}",
        ), language="cpp",
    ) is None


# ----------------------------------------------------------------------
# rust
# ----------------------------------------------------------------------

RS_FILE = "tests/breach.rs"
RS_EXEMPT = """\
    use widget::Widget;

    #[test]
    fn test_bounded_widget() {
        assert!(Widget::new().fits());
    }

    /// Grows without a bound.
    #[test]
    #[ignore = "SAFETY: would allocate without a bound"]
    fn test_unbounded_widget() {
        Widget::grow();
    }
"""
RS_LINE = f"test {PY_ID} ... ignored, SAFETY: would allocate without a bound"


def _rs_obs(line: str = RS_LINE, **kwargs):
    return _observation("rust", PY_ID, line, **kwargs)


def test_rust_exact_safety_ignore_is_exempt(tmp_path):
    exemption = _classify(tmp_path, {RS_FILE: RS_EXEMPT}, _rs_obs(), language="rust")
    assert exemption is not None
    assert exemption.lane == "rust"
    assert exemption.reason_text == "SAFETY: would allocate without a bound"
    assert exemption.runner_line == RS_LINE


def test_rust_host_runner_path_id_is_exempt(tmp_path):
    line = f"test breach::{PY_ID} ... ignored, SAFETY: would allocate without a bound"
    assert _classify(
        tmp_path, {RS_FILE: RS_EXEMPT},
        _observation("rust", f"breach::{PY_ID}", line), language="rust",
    ) is not None


def test_rust_record_names_its_generated_file(tmp_path):
    files = {RS_FILE: RS_EXEMPT, "crates/b/tests/breach.rs": "fn helper() {}\n"}
    assert _classify(
        tmp_path, files,
        _rs_obs(extra={"package": "a", "test_file": RS_FILE}), language="rust",
    ) is not None
    # The record names the other generated file: refused.
    assert _classify(
        tmp_path, files,
        _rs_obs(extra={"package": "b", "test_file": "crates/b/tests/breach.rs"}),
        language="rust",
    ) is None
    # The record names a file that is not generated: refused.
    assert _classify(
        tmp_path, files,
        _rs_obs(extra={"package": "a", "test_file": "src/lib.rs"}),
        language="rust",
    ) is None


@pytest.mark.parametrize(
    "line",
    [
        f"test {PY_ID} ... ignored",
        f"test {PY_ID} ... ignored, needs a large host",
        f"test {PY_ID} ... ignored, SAFETY:   ",
        f"test {PY_ID} ... ok",
        f"test {PY_ID} ... FAILED",
        f"{PY_ID} (expected one exact libtest result, observed=2, rc=0)",
        "test test_other ... ignored, SAFETY: would allocate without a bound",
    ],
)
def test_rust_other_runner_lines_are_not_exempt(tmp_path, line):
    assert _classify(
        tmp_path, {RS_FILE: RS_EXEMPT}, _rs_obs(line), language="rust",
    ) is None


@pytest.mark.parametrize(
    "source",
    [
        # an expected-failure mark beside the ignore
        RS_EXEMPT.replace(
            "    #[test]\n    #[ignore",
            "    #[test]\n    #[should_panic]\n    #[ignore",
        ),
        # an ignore without the reason, or with another reason
        RS_EXEMPT.replace(
            '#[ignore = "SAFETY: would allocate without a bound"]', "#[ignore]",
        ),
        RS_EXEMPT.replace("SAFETY: would", "slow: would"),
        # a conditional ignore
        RS_EXEMPT.replace(
            '#[ignore = "SAFETY: would allocate without a bound"]',
            '#[cfg_attr(unix, ignore = "SAFETY: would allocate without a bound")]',
        ),
        # a test attribute other than the plain one
        RS_EXEMPT.replace(
            "    /// Grows without a bound.\n    #[test]",
            "    /// Grows without a bound.\n    #[tokio::test]",
        ),
        # no test attribute
        RS_EXEMPT.replace(
            "    /// Grows without a bound.\n    #[test]\n",
            "    /// Grows without a bound.\n",
        ),
        # the node twice or not at all
        RS_EXEMPT + "\n    mod more {\n        fn test_unbounded_widget() {}\n    }\n",
        RS_EXEMPT.replace("fn test_unbounded_widget", "fn test_other_widget"),
        # not a top-level item line
        RS_EXEMPT.replace("    fn test_unbounded_widget", "    pub fn test_unbounded_widget"),
    ],
)
def test_rust_other_forms_are_not_exempt(tmp_path, source):
    assert _classify(
        tmp_path, {RS_FILE: source}, _rs_obs(), language="rust",
    ) is None


# ----------------------------------------------------------------------
# go
# ----------------------------------------------------------------------

GO_FILE = "widget/breach_test.go"
GO_EXEMPT = """\
package widget

import (
\t"os"
\t"testing"
)

func TestBreachBoundedWidget(t *testing.T) {
\tif !Fits() {
\t\tt.Fatal("unbounded")
\t}
}

func TestBreachUnboundedWidget(t *testing.T) {
\t// The attack would exhaust the host.
\tt.Skip("SAFETY: would exhaust host memory")
\tGrow(os.Getpagesize())
}
"""
GO_LINE = json.dumps({
    "Action": "skip", "Package": "example.test/widget",
    "Test": GO_ID, "Elapsed": 0,
})


def _go_obs(line: str = GO_LINE, **kwargs):
    return _observation("go", GO_ID, line, **kwargs)


def _go_classify(tmp_path, source, observation=None):
    path = tmp_path / GO_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return _safety_exemption(
        observation or _go_obs(), attack_id=ATTACK, language="go", lib0=False,
        parser_kind=None, cwd=tmp_path, test_files_rel=(GO_FILE,),
        admitted_authority_records=AUTHORITY,
    )


def test_go_exact_safety_skip_is_exempt(tmp_path):
    exemption = _go_classify(tmp_path, GO_EXEMPT)
    assert exemption is not None
    assert exemption.lane == "go"
    assert exemption.test_id == GO_ID
    assert exemption.reason_text == "SAFETY: would exhaust host memory"


def test_go_raw_string_reason_is_exempt(tmp_path):
    source = GO_EXEMPT.replace(
        '"SAFETY: would exhaust host memory"', "`SAFETY: would exhaust host memory`",
    )
    assert _go_classify(tmp_path, source) is not None


@pytest.mark.parametrize(
    "source",
    [
        # a skip that is not the first statement
        GO_EXEMPT.replace(
            '\t// The attack would exhaust the host.\n'
            '\tt.Skip("SAFETY: would exhaust host memory")\n'
            '\tGrow(os.Getpagesize())\n',
            '\tGrow(os.Getpagesize())\n\tt.Skip("SAFETY: would exhaust host memory")\n',
        ),
        # Skipf, SkipNow, a skip without the reason, another reason
        GO_EXEMPT.replace("t.Skip(", "t.Skipf("),
        GO_EXEMPT.replace('t.Skip("SAFETY: would exhaust host memory")', "t.SkipNow()"),
        GO_EXEMPT.replace('t.Skip("SAFETY: would exhaust host memory")', "t.Skip()"),
        GO_EXEMPT.replace("SAFETY: would", "slow: would"),
        GO_EXEMPT.replace('"SAFETY: would exhaust host memory"', '"SAFETY:"'),
        # a conditional skip
        GO_EXEMPT.replace(
            '\tt.Skip("SAFETY: would exhaust host memory")\n',
            '\tif testing.Short() {\n\t\tt.Skip("SAFETY: would exhaust host memory")\n\t}\n',
        ),
        # an alias
        GO_EXEMPT.replace(
            '\tt.Skip("SAFETY: would exhaust host memory")\n',
            '\tskip := t.Skip\n\tskip("SAFETY: would exhaust host memory")\n',
        ),
        # a block comment line before the skip
        GO_EXEMPT.replace(
            "\t// The attack would exhaust the host.\n",
            "\t/* The attack would exhaust the host. */\n",
        ),
        # another parameter shape
        GO_EXEMPT.replace(
            "func TestBreachUnboundedWidget(t *testing.T)",
            "func TestBreachUnboundedWidget(t testing.TB)",
        ),
        # the node twice or not at all
        GO_EXEMPT + "\nfunc TestBreachUnboundedWidget(t *testing.T) {}\n",
        GO_EXEMPT.replace("TestBreachUnboundedWidget", "TestBreachOtherWidget"),
    ],
)
def test_go_other_forms_are_not_exempt(tmp_path, source):
    assert _go_classify(tmp_path, source) is None


@pytest.mark.parametrize(
    "line",
    [
        json.dumps({"Action": "pass", "Package": "p", "Test": GO_ID}),
        json.dumps({"Action": "skip", "Package": "p", "Test": "TestBreachOther"}),
        f"--- SKIP: {GO_ID} (0.00s)",
        f"{GO_ID} (expected one exact go test terminal event, observed=0, rc=0)",
    ],
)
def test_go_other_runner_lines_are_not_exempt(tmp_path, line):
    assert _go_classify(tmp_path, GO_EXEMPT, _go_obs(line)) is None


# ----------------------------------------------------------------------
# javascript / typescript (jest, vitest, mocha, node:test, ava)
# ----------------------------------------------------------------------

TS_FILE = "test/breach.test.ts"
TS_EXEMPT = """\
    import { grow } from '../src/widget';

    test('bounded-widget', () => {
      expect(grow(1)).toBe(1);
    });

    // SAFETY: would exhaust host memory
    test.skip('unbounded-widget', () => {
      grow(Infinity);
    });
"""
JEST_LINE = json.dumps(
    {"status": "pending", "title": ATTACK, "fullName": ATTACK},
    sort_keys=True,
)


def _js_obs(line: str = JEST_LINE, *, language: str = "typescript", **kwargs):
    return _observation(language, f"{TS_FILE}::{ATTACK}", line, **kwargs)


def _ts_classify(tmp_path, source, observation=None, parser_kind="jest",
                 language="typescript"):
    return _classify(
        tmp_path, {TS_FILE: source},
        observation or _js_obs(language=language),
        language=language, parser_kind=parser_kind,
    )


def test_ts_exact_safety_skip_is_exempt(tmp_path):
    exemption = _ts_classify(tmp_path, TS_EXEMPT)
    assert exemption is not None
    assert exemption.lane == "typescript"
    assert exemption.test_id == ATTACK
    assert exemption.reason_text == "SAFETY: would exhaust host memory"


def test_js_it_skip_is_exempt(tmp_path):
    source = TS_EXEMPT.replace("test.skip(", "it.skip(")
    assert _ts_classify(tmp_path, source, language="javascript") is not None


def test_ts_safety_comment_block_over_several_lines_is_exempt(tmp_path):
    source = TS_EXEMPT.replace(
        "// SAFETY: would exhaust host memory",
        "// SAFETY: would exhaust host memory\n"
        "    // and the container has no memory limit",
    )
    exemption = _ts_classify(tmp_path, source)
    assert exemption is not None
    assert exemption.reason_text == (
        "SAFETY: would exhaust host memory and the container has no memory limit"
    )


def test_vitest_skipped_status_is_exempt(tmp_path):
    line = json.dumps({"status": "skipped", "title": ATTACK}, sort_keys=True)
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(line), "vitest") is not None


def test_mocha_pending_record_is_exempt_only_under_mocha(tmp_path):
    line = json.dumps({"title": ATTACK, "fullTitle": ATTACK}, sort_keys=True)
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(line), "mocha") is not None
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(line), "jest") is None
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(line), None) is None
    with_status = json.dumps({"title": ATTACK, "status": "pending"})
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(with_status), "mocha") is None


@pytest.mark.parametrize("parser_kind", ["node-tap", "ava-tap"])
def test_tap_skip_directive_is_exempt(tmp_path, parser_kind):
    line = f"ok 2 - {ATTACK} # SKIP"
    assert _ts_classify(
        tmp_path, TS_EXEMPT, _js_obs(line), parser_kind,
    ) is not None


@pytest.mark.parametrize(
    ("line", "parser_kind"),
    [
        (json.dumps({"status": "todo", "title": ATTACK}), "jest"),
        (json.dumps({"status": "passed", "title": ATTACK}), "jest"),
        (json.dumps({"status": "pending", "title": "other"}), "jest"),
        (JEST_LINE, None),
        (JEST_LINE, "unknown"),
        (f"ok 2 - {ATTACK} # TODO", "node-tap"),
        (f"not ok 2 - {ATTACK} # SKIP", "node-tap"),
        (f"ok 2 - {ATTACK}", "node-tap"),
        ("ok 2 - other # SKIP", "node-tap"),
        (f"{ATTACK} (expected one exact jest result, observed=0, rc=0)", "jest"),
    ],
)
def test_ts_other_runner_lines_are_not_exempt(tmp_path, line, parser_kind):
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(line), parser_kind) is None


@pytest.mark.parametrize(
    "source",
    [
        # a to-do test
        TS_EXEMPT.replace(
            "test.skip('unbounded-widget', () => {\n      grow(Infinity);\n    });",
            "test.todo('unbounded-widget');",
        ),
        # a missing comment, a blank line between, another reason
        TS_EXEMPT.replace("    // SAFETY: would exhaust host memory\n", ""),
        TS_EXEMPT.replace(
            "// SAFETY: would exhaust host memory\n",
            "// SAFETY: would exhaust host memory\n\n",
        ),
        TS_EXEMPT.replace("SAFETY: would", "slow: would"),
        TS_EXEMPT.replace("// SAFETY: would exhaust host memory", "// SAFETY:"),
        # a block whose first line is not the SAFETY form
        TS_EXEMPT.replace(
            "// SAFETY: would exhaust host memory",
            "// Grows forever.\n    // SAFETY: would exhaust host memory",
        ),
        TS_EXEMPT.replace(
            "// SAFETY: would exhaust host memory",
            "/* SAFETY: would exhaust host memory */",
        ),
        # aliases
        TS_EXEMPT.replace("test.skip(", "xit("),
        TS_EXEMPT.replace("test.skip(", "xtest("),
        TS_EXEMPT.replace(
            "test.skip('unbounded-widget'",
            "const skipped = test.skip;\n    skipped('unbounded-widget'",
        ),
        # conditional skips
        TS_EXEMPT.replace(
            "test.skip('unbounded-widget'",
            "test.skipIf(process.env.CI)('unbounded-widget'",
        ),
        TS_EXEMPT.replace(
            "test.skip('unbounded-widget'",
            "(process.env.CI ? test.skip : test)('unbounded-widget'",
        ),
        # a module-level (suite) skip around a plain node
        TS_EXEMPT.replace(
            "test.skip('unbounded-widget', () => {\n      grow(Infinity);\n    });",
            "describe.skip('suite', () => {\n"
            "      test('unbounded-widget', () => {\n        grow(Infinity);\n      });\n"
            "    });",
        ),
        # a skip that is a statement in the body, not the node form
        TS_EXEMPT.replace(
            "test.skip('unbounded-widget', () => {\n      grow(Infinity);",
            "test('unbounded-widget', (ctx) => {\n      ctx.skip();\n      grow(Infinity);",
        ),
        # a nested (not top-level) skip node
        TS_EXEMPT.replace(
            "    // SAFETY: would exhaust host memory\n    test.skip(",
            "    describe('suite', () => {\n"
            "      // SAFETY: would exhaust host memory\n      test.skip(",
        ).replace("      grow(Infinity);\n    });\n", "      grow(Infinity);\n    });\n    });\n"),
        # the node twice (the same title as a plain test) or not at all
        TS_EXEMPT + "\n    test('unbounded-widget', () => {});\n",
        TS_EXEMPT + "\n    // SAFETY: again\n    test.skip('unbounded-widget', () => {});\n",
        TS_EXEMPT.replace("'unbounded-widget'", "'other-widget'"),
    ],
)
def test_ts_other_forms_are_not_exempt(tmp_path, source):
    assert _ts_classify(tmp_path, source) is None


# ----------------------------------------------------------------------
# lib0
# ----------------------------------------------------------------------

LIB0_FILE = "tests/breach.test.js"
LIB0_EXEMPT = """\
    import * as t from 'lib0/testing'

    export const testBreachBoundedWidget = tc => {
      t.assert(true)
    }

    // SAFETY: would exhaust host memory
    export const testBreachUnboundedWidget = tc => {
      t.skip()
      t.fail('never')
    }
"""
LIB0_LINE = f"{LIB0_FILE}: {LIB0_NAME} ({LIB0_EXPORT}, skipped)"


def _lib0_obs(line: str = LIB0_LINE, **kwargs):
    return _observation("javascript", f"{LIB0_FILE}::{ATTACK}", line, **kwargs)


def _lib0_classify(tmp_path, source, observation=None, *, language="javascript"):
    return _classify(
        tmp_path, {LIB0_FILE: source}, observation or _lib0_obs(),
        language=language, lib0=True, parser_kind="lib0",
    )


def test_lib0_exact_safety_skip_is_exempt(tmp_path):
    exemption = _lib0_classify(tmp_path, LIB0_EXEMPT)
    assert exemption is not None
    assert exemption.lane == "lib0"
    assert exemption.reason_text == "SAFETY: would exhaust host memory"


def test_lib0_comment_above_the_call_and_function_form_are_exempt(tmp_path):
    source = LIB0_EXEMPT.replace(
        "    // SAFETY: would exhaust host memory\n"
        "    export const testBreachUnboundedWidget = tc => {\n"
        "      t.skip()\n",
        "    export async function testBreachUnboundedWidget (tc) {\n"
        "      // SAFETY: would exhaust host memory\n"
        "      t.skip();\n",
    )
    assert _lib0_classify(tmp_path, source) is not None


def test_lib0_relative_line_against_a_longer_record_path_is_exempt(tmp_path):
    line = f"breach.test.js: {LIB0_NAME} ({LIB0_EXPORT}, skipped)"
    assert _lib0_classify(tmp_path, LIB0_EXEMPT, _lib0_obs(line)) is not None


@pytest.mark.parametrize(
    "line",
    [
        f"{LIB0_FILE}: {LIB0_NAME} ({LIB0_EXPORT}, Success)",
        f"{LIB0_FILE}: {LIB0_NAME} ({LIB0_EXPORT}, Failure)",
        f"{LIB0_FILE}: other name ({LIB0_EXPORT}, skipped)",
        f"elsewhere.test.js: {LIB0_NAME} ({LIB0_EXPORT}, skipped)",
        f": {LIB0_NAME} ({LIB0_EXPORT}, skipped)",
        f"{LIB0_FILE}: {LIB0_NAME} ({LIB0_EXPORT}, skipped, rc=0, stderr='')",
    ],
)
def test_lib0_other_runner_lines_are_not_exempt(tmp_path, line):
    assert _lib0_classify(tmp_path, LIB0_EXEMPT, _lib0_obs(line)) is None


@pytest.mark.parametrize(
    "source",
    [
        # a skip that is not the first statement
        LIB0_EXEMPT.replace(
            "      t.skip()\n      t.fail('never')\n",
            "      t.fail('never')\n      t.skip()\n",
        ),
        # a conditional skip
        LIB0_EXEMPT.replace("      t.skip()\n", "      if (tc) t.skip()\n"),
        # a missing comment or another reason
        LIB0_EXEMPT.replace("    // SAFETY: would exhaust host memory\n", ""),
        LIB0_EXEMPT.replace("SAFETY: would", "slow: would"),
        # aliases and a shadowed testing module
        LIB0_EXEMPT.replace(
            "import * as t from 'lib0/testing'",
            "import * as t from 'lib0/testing'\nimport { skip } from 'lib0/testing'",
        ).replace("      t.skip()\n", "      skip()\n"),
        LIB0_EXEMPT.replace("import * as t from 'lib0/testing'", "import * as tt from 'lib0/testing'"),
        LIB0_EXEMPT.replace(
            "export const testBreachUnboundedWidget = tc =>",
            "export const testBreachUnboundedWidget = t =>",
        ),
        # the node twice or not at all
        LIB0_EXEMPT + "\n    export function testBreachUnboundedWidget (tc) {}\n",
        LIB0_EXEMPT.replace("testBreachUnboundedWidget", "testBreachOtherWidget"),
    ],
)
def test_lib0_other_forms_are_not_exempt(tmp_path, source):
    assert _lib0_classify(tmp_path, source) is None


def test_lib0_flag_outside_javascript_is_not_exempt(tmp_path):
    assert _lib0_classify(
        tmp_path, LIB0_EXEMPT,
        _observation("typescript", f"{LIB0_FILE}::{ATTACK}", LIB0_LINE),
        language="typescript",
    ) is None


# ----------------------------------------------------------------------
# Exempt strip and the locator that checks it
# ----------------------------------------------------------------------


def _write(tmp_path: Path, rel: str, text: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_ts_skip_locator_spans_the_node_and_its_safety_block():
    source = textwrap.dedent(TS_EXEMPT.replace(
        "// SAFETY: would exhaust host memory",
        "// SAFETY: would exhaust host memory\n    // over two lines",
    ))
    ((start, end),) = _locate_ts_js_skip_spans(source, {ATTACK}, "typescript")
    assert source[start:end].startswith("// SAFETY: would exhaust host memory\n")
    assert source[start:end].endswith("});")
    # A plain test title is not a skip node.
    assert _locate_ts_js_skip_spans(source, {"bounded-widget"}, "typescript") == []


def test_dismissed_strip_leaves_a_js_skip_node_and_exempt_strip_removes_it(tmp_path):
    """The dismissed locator matches only ``test(``/``it(``: after it, the
    locator still finds the ``.skip`` node, so the exempt strip has to run
    over it (decided by the locator, not by the dismissed set)."""

    path = _write(tmp_path, TS_FILE, TS_EXEMPT)
    assert _strip_dismissed_tests(path, {ATTACK}, language="typescript") == 0
    assert _canonical_node_count(
        path.read_text(), ATTACK, language="typescript", lib0=False,
    ) == 1

    assert _strip_exempt_tests(path, {ATTACK}, language="typescript") == 1
    out = path.read_text()
    assert _canonical_node_count(out, ATTACK, language="typescript", lib0=False) == 0
    assert "SAFETY" not in out
    assert "test('bounded-widget'" in out
    # What the strip leaves: the import, now possibly unused.
    assert "import { grow } from '../src/widget';" in out


def test_exempt_strip_python_removes_the_function_and_its_mark(tmp_path):
    path = _write(tmp_path, PY_FILE, PY_EXEMPT)
    assert _strip_exempt_tests(path, {ATTACK}, language="python") == 1
    out = path.read_text()
    assert _canonical_node_count(out, ATTACK, language="python", lib0=False) == 0
    assert "SAFETY" not in out
    assert "def test_bounded_widget" in out
    assert "import pytest" in out


def test_exempt_strip_rust_removes_the_fn_and_its_attributes(tmp_path):
    path = _write(tmp_path, RS_FILE, RS_EXEMPT)
    assert _strip_exempt_tests(path, {ATTACK}, language="rust") == 1
    out = path.read_text()
    assert _canonical_node_count(out, ATTACK, language="rust", lib0=False) == 0
    assert "SAFETY" not in out and "Grows without a bound" not in out
    assert "fn test_bounded_widget" in out
    assert "use widget::Widget;" in out


def test_exempt_strip_go_leaves_imports_used_only_by_the_stripped_body(tmp_path):
    """Go: only the ``func`` goes. ``os`` was used only by the stripped body
    and stays imported, so the file no longer compiles; the unchanged final
    gate refuses it and the breach restores (fail closed)."""

    path = tmp_path / GO_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(GO_EXEMPT, encoding="utf-8")
    assert _strip_exempt_tests(path, {ATTACK}, language="go") == 1
    out = path.read_text()
    assert _canonical_node_count(out, ATTACK, language="go", lib0=False) == 0
    assert "func TestBreachBoundedWidget" in out
    assert '\t"os"\n' in out
    assert "os." not in out


def test_exempt_strip_lib0_removes_the_export_and_its_safety_block(tmp_path):
    path = _write(tmp_path, LIB0_FILE, LIB0_EXEMPT)
    assert _strip_exempt_tests(
        path, {ATTACK}, language="javascript", lib0=True,
    ) == 1
    out = path.read_text()
    assert _canonical_node_count(out, ATTACK, language="javascript", lib0=True) == 0
    assert "SAFETY" not in out
    assert "testBreachBoundedWidget" in out
    assert "import * as t from 'lib0/testing'" in out


def test_exempt_strip_no_op_cases(tmp_path):
    path = _write(tmp_path, TS_FILE, TS_EXEMPT)
    before = path.read_text()
    assert _strip_exempt_tests(path, set(), language="typescript") == 0
    assert _strip_exempt_tests(path, {"other-widget"}, language="typescript") == 0
    assert _strip_exempt_tests(path, {ATTACK}, language="cpp") == 0
    assert _strip_exempt_tests(tmp_path / "absent.ts", {ATTACK}, language="typescript") == 0
    assert path.read_text() == before


def test_exempt_strip_routes_the_write_through_the_container(tmp_path, monkeypatch):
    from crucible.workflows import breach

    writes: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        breach, "_container_write_text",
        lambda cid, cpath, content: writes.append((cid, cpath, content)),
    )
    path = _write(tmp_path, TS_FILE, TS_EXEMPT)
    before = path.read_text()
    assert _strip_exempt_tests(
        path, {ATTACK}, language="typescript",
        container_id="c0", container_path=f"/app/{TS_FILE}",
    ) == 1
    assert path.read_text() == before
    ((cid, cpath, content),) = writes
    assert (cid, cpath) == ("c0", f"/app/{TS_FILE}")
    assert "unbounded-widget" not in content


# --- an ava-tap stream read under the runner's own totals ----------------------


def test_an_ava_tap_todo_attack_line_is_not_exempt(tmp_path):
    line = f"not ok 2 - {ATTACK} # TODO"
    assert _ts_classify(tmp_path, TS_EXEMPT, _js_obs(line), "ava-tap") is None


def test_an_ava_tap_skip_attack_line_of_a_fitted_stream_is_exempt_as_today(
    tmp_path,
):
    from crucible.products.deepswe.runners import dev_verify_outcome as outcome

    # A made-up stream holding a skip, a to-do and a plain failure, with the
    # runner's own totals: the to-do is out of the test total, in the fail
    # figure.
    stream = (
        "TAP version 13\n"
        f"ok 1 - {ATTACK} # SKIP\n"
        "not ok 2 - zz b # TODO\n"
        "ok 3 - zz c\n"
        "not ok 4 - zz d\n"
        "  ---\n    message: zz d differs\n  ...\n"
        "\n1..4\n# tests 3\n# pass 1\n# skip 1\n# fail 2\n"
    )
    parsed = outcome.parse_test_outcome(
        language="typescript", command="cd /app && npx ava --tap",
        actual_returncode=1, stdout=stream, stderr="", parser_hint="ava-tap",
    )
    records = outcome.strict_tap_test_records(stream, "", node_style=False)
    (skipped,) = [record for record in records if record.title == ATTACK]

    assert parsed.structurally_valid and parsed.returncode == 1
    assert skipped.status == "not_observed"
    assert _ts_classify(
        tmp_path, TS_EXEMPT, _js_obs(skipped.line), "ava-tap",
    ) is not None
