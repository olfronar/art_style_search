from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_toml(path: Path) -> dict:
    return tomllib.loads(path.read_text())


def test_pyproject_uses_direct_hps_runtime_dependencies() -> None:
    pyproject = _load_toml(REPO_ROOT / "pyproject.toml")
    dependencies = pyproject["project"]["dependencies"]

    assert any(dependency.startswith("open-clip-torch") for dependency in dependencies)
    assert any(dependency.startswith("huggingface-hub") for dependency in dependencies)
    assert not any(dependency.startswith("hpsv2") for dependency in dependencies)
    assert not any(dependency.startswith("protobuf") for dependency in dependencies)


def test_uv_lock_has_no_hpsv2_or_protobuf() -> None:
    lock = _load_toml(REPO_ROOT / "uv.lock")
    package_names = {package["name"] for package in lock["package"]}

    assert "hpsv2" not in package_names
    assert "protobuf" not in package_names


def test_pyproject_requires_torch_2_6_or_newer() -> None:
    pyproject = _load_toml(REPO_ROOT / "pyproject.toml")
    dependencies = pyproject["project"]["dependencies"]

    torch_requirements = [
        requirement
        for requirement in map(Requirement, dependencies)
        if requirement.name == "torch"
    ]

    assert torch_requirements
    for requirement in torch_requirements:
        lower_bounds = [
            Version(specifier.version)
            for specifier in requirement.specifier
            if specifier.operator in (">=", ">", "==", "~=")
        ]
        assert lower_bounds, f"torch requirement has no lower bound: {requirement}"
        assert min(lower_bounds) >= Version("2.6.0"), (
            f"torch lower bound {min(lower_bounds)} is below 2.6.0: {requirement}"
        )


def test_uv_lock_uses_torch_2_6_or_newer() -> None:
    lock = _load_toml(REPO_ROOT / "uv.lock")
    torch_package = next(package for package in lock["package"] if package["name"] == "torch")

    assert Version(torch_package["version"]) >= Version("2.6.0")
