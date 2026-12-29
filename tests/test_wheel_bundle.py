# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import zipfile

import pytest

from scripts.install_wheel_bundle import install


_ROOT = Path(__file__).resolve().parents[1]


def _wheel(
    bundle: Path, name: str, files: dict[str, str], requires: str = "", *, version: str = "1.0",
) -> Path:
    dist = f"{name}-{version}.dist-info"
    path = bundle / f"{name}-{version}-py3-none-any.whl"
    files[f"{dist}/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{requires}"
    )
    files[f"{dist}/WHEEL"] = (
        "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    files[f"{dist}/RECORD"] = "".join(f"{f},,\n" for f in [*files, f"{dist}/RECORD"])
    with zipfile.ZipFile(path, "w") as wheel:
        for filename, data in files.items():
            wheel.writestr(filename, data)
    return path


def _pin(bundle: Path, *wheels: Path) -> str:
    manifest = "".join(
        f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}\n"
        for wheel in wheels
    ).encode()
    (bundle / "SHA256SUMS").write_bytes(manifest)
    return hashlib.sha256(manifest).hexdigest()


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    assay = _wheel(tmp_path, "assay", {"assay/__init__.py": "value = 1"})
    crucible = _wheel(
        tmp_path,
        "crucible",
        {
            "crucible/__init__.py": "",
            "crucible/__main__.py": (
                "import assay, sys\n"
                "assert sys.flags.isolated and assay.value == 1\n"
                "assert sys.argv[1:] == ['handoff', '--help']\n"
            ),
        },
        "Requires-Dist: assay\n",
    )
    return assay, crucible


def test_standalone_install_ignores_checkout_and_unlisted_wheels(
    tmp_path, pair, monkeypatch
):
    pin = _pin(tmp_path, *pair)
    (tmp_path / "assay.py").write_text("raise RuntimeError('checkout imported')")
    (tmp_path / "assay-2.0-py3-none-any.whl").write_bytes(b"unlisted")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("UV_TARGET", str(tmp_path / "wrong"))
    script = shutil.copy(_ROOT / "scripts/install_wheel_bundle.py", tmp_path)
    target = tmp_path / "clean"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            script,
            "--bundle",
            tmp_path,
            "--manifest-sha256",
            pin,
            "--venv",
            target,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["manifest_sha256"] == pin
    assert report["pair"] == {"assay": pair[0].name, "crucible": pair[1].name}
    assert report["wheel_count"] == 2
    for name in ("assay", "crucible"):
        path = Path(report["modules"][name])
        assert path.is_relative_to(target) and path.is_file()
    assert not (tmp_path / "wrong").exists()


def test_relative_uv_search_path_survives_staging(tmp_path, pair, monkeypatch):
    uv = Path(shutil.which("uv")).resolve()
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "uv").symlink_to(uv)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "tools")
    pin = _pin(tmp_path, *pair)
    report = install(tmp_path, pin, tmp_path / "clean")
    assert report["wheel_count"] == 2


def test_epoch_version_is_a_valid_wheel_basename(tmp_path, pair):
    other = _wheel(tmp_path, "other", {"other/__init__.py": ""}, version="1!2.0")
    report = install(tmp_path, _pin(tmp_path, *pair, other), tmp_path / "clean")
    assert report["wheel_count"] == 3


@pytest.mark.parametrize("rewrite_manifest", [False, True])
def test_rejects_same_name_replacement_before_install(tmp_path, pair, rewrite_manifest):
    pin = _pin(tmp_path, *pair)
    _wheel(tmp_path, "assay", {"assay/__init__.py": "raise RuntimeError('unrelated')"})
    if rewrite_manifest:
        _pin(tmp_path, *pair)
    expected = "reviewed digest" if rewrite_manifest else "SHA-256 mismatch for assay"
    with pytest.raises(ValueError, match=expected):
        install(tmp_path, pin, tmp_path / "clean")
    assert not (tmp_path / "clean").exists()


def test_cannot_reuse_existing_environment_or_omit_assay(tmp_path, pair):
    with pytest.raises(ValueError, match="both assay and crucible"):
        install(tmp_path, _pin(tmp_path, pair[1]), tmp_path)
    with pytest.raises(ValueError, match="multiple wheels"):
        install(tmp_path, _pin(tmp_path, *pair, pair[0]), tmp_path)
    with pytest.raises(FileExistsError):
        install(tmp_path, _pin(tmp_path, *pair), tmp_path)


def test_editable_assay_cannot_supply_the_module(tmp_path, pair, capfd):
    source = tmp_path / "source"
    (source / "assay").mkdir(parents=True)
    (source / "assay/__init__.py").write_text("value = 1")
    _wheel(tmp_path, "assay", {"assay.pth": f"{source}\n"})
    with pytest.raises(subprocess.CalledProcessError):
        install(tmp_path, _pin(tmp_path, *pair), tmp_path / "clean")
    assert "assay must resolve to" in capfd.readouterr().err


def test_unlisted_dependency_is_never_fetched_from_a_local_url(tmp_path, pair):
    other = _wheel(tmp_path, "other", {"other/__init__.py": ""})
    _wheel(
        tmp_path,
        "assay",
        {"assay/__init__.py": "value = 1"},
        f"Requires-Dist: other @ {other.as_uri()}\n",
    )
    with pytest.raises(subprocess.CalledProcessError) as failure:
        install(tmp_path, _pin(tmp_path, *pair), tmp_path / "clean")
    assert "check" in failure.value.cmd


def test_handoff_runtime_dependencies_include_psutil():
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]
    assert "psutil>=5.9" in project["dependencies"]
