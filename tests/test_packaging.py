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
    assert any(path.startswith("vendor/finufft/examples/") for path in include)

    scm = data["tool"]["setuptools_scm"]
    assert scm["version_file"] == "src/warp_finufft/_version.py"


def test_cibuildwheel_matrix():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cibw = data["tool"]["cibuildwheel"]
    assert cibw["build"] == (
        "cp312-manylinux_x86_64 cp313-manylinux_x86_64 cp314-manylinux_x86_64"
    )
    assert "cp315" not in cibw["build"]
    assert "win" in cibw["skip"]
    assert "musllinux" in cibw["skip"]
    assert "aarch64" in cibw["skip"]
    assert "macosx" in cibw["skip"]
    assert cibw["test-command"] == "pytest {project}/tests"

    settings = cibw["config-settings"]
    assert settings["cmake.define.WARP_FINUFFT_USE_CUDA"] == "ON"
    assert settings["cmake.define.WARP_FINUFFT_USE_CPU"] == "ON"
    # The release CUDA architecture list is owned by CMake so workflow
    # dispatch can override it with CMAKE_CUDA_ARCHITECTURES for fast builds.
    assert "cmake.define.CMAKE_CUDA_ARCHITECTURES" not in settings
    cmake_text = (ROOT / "CMakeLists.txt").read_text()
    assert 'set(CMAKE_CUDA_ARCHITECTURES "89;90;100;120")' in cmake_text

    linux = cibw["linux"]
    assert "cuda12_9" in linux["manylinux-x86_64-image"]
    assert "manylinux-aarch64-image" not in linux
    assert linux["before-all"].endswith("scripts/cibw_before_all_cuda_math.sh")
    assert linux["repair-wheel-command"].startswith("auditwheel")
    assert "libcudart.so.12" in linux["repair-wheel-command"]
    assert "libcufft.so.11" in linux["repair-wheel-command"]
    assert linux["environment"]["WARP_FINUFFT_REQUIRED_MODULES"] == "cuda,cpu"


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
        "scripts/cibw_before_all_cuda_math.sh",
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
