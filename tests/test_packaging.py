"""Packaging/metadata checks that do not need Warp."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_metadata_and_cmake_defaults():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = data["project"]
    assert project["name"] == "warp-finufft"
    assert "warp-lang" in " ".join(project["dependencies"])
    assert project["requires-python"] == ">=3.12"
    assert "version" in project.get("dynamic", [])

    skbuild = data["tool"]["scikit-build"]
    dynamic_metadata = data["tool"]["dynamic-metadata"]
    assert any(
        item.get("field") == "version"
        and item.get("provider")
        == "scikit_build_core.metadata.setuptools_scm"
        for item in dynamic_metadata
    )
    define = skbuild["cmake"]["define"]
    assert define["WARP_FINUFFT_USE_CUDA"] == "ON"
    assert define["WARP_FINUFFT_USE_CPU"] == "ON"

    sdist = skbuild["sdist"]
    assert sdist["inclusion-mode"] == "explicit"
    include = sdist["include"]
    assert any(path.startswith("vendor/finufft/src/") for path in include)
    assert any(path.startswith("vendor/finufft/cmake/") for path in include)
    assert any(path.startswith("vendor/finufft/include/") for path in include)

    scm = data["tool"]["setuptools_scm"]
    assert scm["version_file"] == "src/warp_finufft/_version.py"


def test_cibuildwheel_matrix():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cibw = data["tool"]["cibuildwheel"]
    assert cibw["build"] == "cp312-* cp313-* cp314-*"
    assert "cp315" not in cibw["build"]
    assert "win" in cibw["skip"]
    assert "musllinux" in cibw["skip"]
    assert cibw["test-command"] == "pytest {project}/tests"

    linux = cibw["linux"]
    assert linux["repair-wheel-command"].startswith("auditwheel")
    assert "libcudart.so.12" in linux["repair-wheel-command"]
    assert "libcufft.so.11" in linux["repair-wheel-command"]

    overrides = cibw.get("overrides", [])
    x86_64 = [
        item for item in overrides if item.get("select") == "*-manylinux_x86_64"
    ]
    assert len(x86_64) == 1
    x86_settings = x86_64[0]["config-settings"]
    assert x86_settings["cmake.define.WARP_FINUFFT_USE_CUDA"] == "ON"
    assert x86_settings["cmake.define.WARP_FINUFFT_USE_CPU"] == "ON"
    assert x86_settings["cmake.define.CMAKE_CUDA_ARCHITECTURES"] == "all"


def test_docs_and_build_scripts_exist():
    for name in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "RELEASING.md",
        "docs/INSTALL.md",
        "docs/INSTALL.zh-CN.md",
        "docs/MIGRATION.md",
        "docs/MIGRATION.zh-CN.md",
        "docs/COMPATIBILITY.md",
        "docs/COMPATIBILITY.zh-CN.md",
        "scripts/build_wheel.sh",
        "scripts/build_cpu_wheel.sh",
        "scripts/build_cuda_wheel.sh",
        "scripts/build_sdist.sh",
        "examples/basic_cuda.py",
        "examples/basic_cpu.py",
        "examples/surface_nufft2.py",
    ):
        assert (ROOT / name).exists(), name


def test_workflows_exist():
    for name in (
        ".github/workflows/ci.yml",
        ".github/workflows/wheels.yml",
    ):
        assert (ROOT / name).exists(), name
