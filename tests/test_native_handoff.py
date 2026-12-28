# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Exercise both native entry points in a fresh, credential-free interpreter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def _probe() -> int:
    # Install the guard before importing Crucible. Keep a record even if the
    # application catches the exception and tries a different path.
    forbidden = {"pydantic_ai", "pydantic_ai_harness", "pydantic_graph", "temporalio"}
    attempted: list[str] = []

    def audit(event: str, args: tuple) -> None:
        if event == "import" and args[0].partition(".")[0] in forbidden:
            attempted.append(args[0])
        elif event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            attempted.append(event)
        elif event == "subprocess.Popen" and Path(args[0]).name not in {"git", "uname"}:
            attempted.append(Path(args[0]).name)
        else:
            return
        raise RuntimeError("Unexpected dependency during native handoff")

    assert forbidden.isdisjoint(sys.modules)
    sys.addaudithook(audit)
    # Check the guard itself without importing an optional package or making
    # a connection. The final check catches attempts swallowed by the app.
    for event, value in (("import", "temporalio"), ("socket.connect", None)):
        try:
            sys.audit(event, value)
        except RuntimeError:
            assert attempted.pop() == (value or event)
        else:
            raise AssertionError(f"Guard missed {event}")
    try:
        from crucible import __file__ as package
        from crucible.backends.config import lint_routing_config, routing_fingerprint
        from crucible.workflows import handoff
        from crucible.workflows.__main__ import main

        assert Path(package).resolve().parent == Path(__file__).resolve().parents[1]
        route = b"schema_version: crucible.backend-routing.v1\ndefault: {backend: claude, model: offline}"
        original = lint_routing_config(route)
        changed = lint_routing_config(route.replace(b"offline", b"replacement"))
        assert routing_fingerprint(original) != routing_fingerprint(changed)
        for invalid, reason in (
            (route + b"\ndriver: temporal", "unknown root fields"),
            (route.replace(b"claude", b"unsupported"), "expected one of"),
        ):
            try:
                lint_routing_config(invalid)
            except ValueError as exc:
                assert reason in str(exc)
            else:
                raise AssertionError("Unknown execution settings were accepted")

        mode, *args = sys.argv[1:]
        if mode == "cli":
            return main(["handoff", *args])
        assert mode == "api"
        return handoff.main(args)
    finally:
        assert not attempted, attempted
        assert forbidden.isdisjoint(sys.modules)


def test_native_handoff_without_optional_services(tmp_path: Path) -> None:
    from assay import Spec
    from assay.corpus.store import Corpus
    from assay.types.artifacts import Implementation
    from tests.test_workflows_handoff import MINIMAL_YAML, _init_repo, _spec_with_dag

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    spec_dir = tmp_path / "corpus"
    corpus = Corpus(spec_dir)
    base = Spec.from_yaml(MINIMAL_YAML)
    corpus.put_spec(base)
    corpus.put_spec(base.with_tier_dag(_spec_with_dag().tier_dag))
    (repo / "seed.txt").write_text("external edit\n")
    (repo / "other.txt").write_text("outside this slice\n")

    def invoke(mode: str, *options: str, expected: int = 0) -> dict:
        child = subprocess.run(
            [
                sys.executable, "-I", __file__, mode, "--spec", str(spec_dir),
                "--slice", "s0", "--cwd", str(repo), *options,
            ],
            cwd=tmp_path, text=True, capture_output=True, timeout=60,
            env={"HOME": str(tmp_path), "PATH": os.defpath},
        )
        assert child.returncode == expected, (child.stdout, child.stderr)
        (row,) = json.loads(child.stdout)["targets"]
        return row

    # The dry run and the recorded edit must agree on scope. A recorded
    # edit with waived verification is only a diagnostic result.
    preview = invoke("cli", "--dry-run")
    assert preview["action"] == "would-record"
    assert preview["files_modified"] == ["seed.txt"]
    assert preview["out_of_scope_changes"] == ["other.txt"]
    assert corpus.latest_spec().implementation_refs == ()

    recorded = invoke("api", "--skip-verify")
    assert recorded["action"] == "recorded"
    assert recorded["verify"] == "skipped"
    assert recorded["files_modified"] == preview["files_modified"]
    (ref,) = corpus.latest_spec().implementation_refs
    implementation = corpus.get_record(ref, as_type=Implementation)
    assert str(implementation.diff_ref) == recorded["diff_ref"]
    patch = corpus.get_artifact(implementation.diff_ref)
    assert b"external edit" in patch and b"other.txt" not in patch

    (repo / "seed.txt").write_text("seed\n")
    failed = invoke("cli", "--redo", "--skip-verify", expected=1)
    assert failed["action"] == "failed" and "empty diff" in failed["reason"]
    assert corpus.latest_spec().implementation_refs == (ref,)


if __name__ == "__main__":
    raise SystemExit(_probe())
