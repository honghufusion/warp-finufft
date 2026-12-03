"""Phase 5 packaging/metadata checks that do not need Warp."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_metadata_and_cmake_defaults():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert data["project"]["name"] == "warp-finufft"
    assert "warp-lang" in " ".join(data["project"]["dependencies"])
    define = data["tool"]["scikit-build"]["cmake"]["define"]
    assert define["WARP_FINUFFT_USE_CUDA"] == "ON"
    assert define["WARP_FINUFFT_USE_CPU"] == "OFF"


def test_docs_and_build_scripts_exist():
    for name in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "docs/INSTALL.md",
        "docs/INSTALL.zh-CN.md",
        "docs/MIGRATION.md",
        "docs/MIGRATION.zh-CN.md",
        "docs/COMPATIBILITY.md",
        "docs/COMPATIBILITY.zh-CN.md",
        "scripts/build_cuda_wheel.sh",
        "scripts/build_cpu_wheel.sh",
        "examples/basic_cuda.py",
        "examples/basic_cpu.py",
        "examples/warpdesc_nufft2.py",
    ):
        assert (ROOT / name).exists(), name


def test_ci_workflow_exists():
    assert (ROOT / ".github/workflows/ci.yml").exists()
