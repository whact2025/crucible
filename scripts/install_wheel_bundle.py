# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Install reviewed local wheels into a new environment without a checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import venv


_PAIR = ("assay", "crucible")
_ENTRY = re.compile(r"([0-9a-f]{64})  (([A-Za-z0-9_.]+)-[A-Za-z0-9_.!+-]+\.whl)")


def _stage(bundle: Path, pin: str, stage: Path) -> dict[str, str]:
    sums = bundle / "SHA256SUMS"
    if sums.is_symlink() or not sums.is_file():
        raise ValueError("expected a regular SHA256SUMS file")
    manifest = sums.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != pin:
        raise ValueError("SHA256SUMS does not match the reviewed digest")

    wheels = {}
    for line in manifest.decode("ascii").splitlines():
        entry = _ENTRY.fullmatch(line)
        if not entry:
            raise ValueError("expected a SHA256SUMS entry for a wheel basename")
        digest, filename, project = entry.groups()
        name = re.sub(r"[_.]+", "-", project.lower())
        if name in wheels:
            raise ValueError(f"multiple wheels for {name}")
        source = bundle / filename
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"expected a regular file for {filename}")
        # Install only these private copies, even if the bundle changes later.
        copy = stage / filename
        shutil.copyfile(source, copy)
        with copy.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {filename}")
        wheels[name] = filename
    if not all(name in wheels for name in _PAIR):
        raise ValueError("both assay and crucible wheels are required")
    return wheels


_PROBE = """
import importlib.util, json, sys, sysconfig
from pathlib import Path
site = Path(sysconfig.get_path("purelib"))
paths = {}
for name in sys.argv[1:]:
    spec = importlib.util.find_spec(name)
    expected = site / name / "__init__.py"
    if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
        raise SystemExit(f"{name} must resolve to {expected}")
    paths[name] = str(expected)
import assay, crucible
print(json.dumps(paths))
"""


def install(bundle: Path, pin: str, target: Path) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="crucible-install-") as directory:
        stage = Path(directory)
        wheels = _stage(bundle, pin, stage)
        uv = shutil.which("uv")
        if not uv:
            raise ValueError("uv is required")
        # The subprocess runs from the private staging directory.
        uv = os.path.abspath(uv)
        target = target.parent.resolve() / target.name
        target.mkdir(mode=0o700)
        venv.create(target, with_pip=False)
        python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = {"HOME": directory, "USERPROFILE": directory, "PATH": str(python.parent)}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        def run(*args: str, stdout: int | None = None) -> subprocess.CompletedProcess:
            return subprocess.run(
                args,
                cwd=stage,
                env=env,
                check=True,
                timeout=180,
                stdout=stdout,
                text=True,
            )

        pip = [uv, "--offline", "--no-config", "--no-cache", "pip"]
        # Never follow dependency URLs. Validate closure after installing the list.
        run(
            *pip,
            "install",
            "--python",
            str(python),
            "--no-index",
            "--no-build",
            "--no-deps",
            # Explicit paths avoid interpreting a version epoch as a requirement.
            *(str(stage / filename) for filename in wheels.values()),
        )
        run(*pip, "check", "--python", str(python))
        paths = run(str(python), "-I", "-c", _PROBE, *_PAIR, stdout=subprocess.PIPE)
        run(
            str(python),
            "-I",
            "-m",
            "crucible",
            "handoff",
            "--help",
            stdout=subprocess.DEVNULL,
        )
        return {
            "manifest_sha256": pin,
            "wheel_count": len(wheels),
            "pair": {name: wheels[name] for name in _PAIR},
            "modules": json.loads(paths.stdout),
            "smoke": "python -I -m crucible handoff --help",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--manifest-sha256", required=True, help="independently reviewed digest"
    )
    parser.add_argument("--venv", type=Path, required=True, help="new environment path")
    args = parser.parse_args()
    try:
        result = install(args.bundle, args.manifest_sha256, args.venv)
    except subprocess.CalledProcessError as exc:
        parser.error(f"{Path(exc.cmd[0]).name} exited with status {exc.returncode}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
