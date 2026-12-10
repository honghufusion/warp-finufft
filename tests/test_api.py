from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pytest

import warp_finufft as wf


def test_version():
    assert isinstance(wf.__version__, str)
    assert wf.__version__


def test_public_signatures_match_jax_finufft():
    sig1 = inspect.signature(wf.nufft1)
    sig2 = inspect.signature(wf.nufft2)
    sig3 = inspect.signature(wf.nufft3)

    assert list(sig1.parameters)[:2] == ["output_shape", "source"]
    assert list(sig2.parameters)[:1] == ["source"]
    assert list(sig3.parameters)[:1] == ["source"]
    assert sig1.parameters["iflag"].default == 1
    assert sig2.parameters["iflag"].default == -1
    assert sig3.parameters["iflag"].default == -1
    assert sig1.parameters["eps"].default == 1e-6
    assert sig2.parameters["eps"].default == 1e-6
    assert sig3.parameters["eps"].default == 1e-6


def test_opts_defaults():
    opts = wf.Opts()
    assert opts.modeord == 0
    assert opts.gpu_upsampfac == 2.0
    assert opts.gpu_method == wf.GpuMethod.Auto
    native = opts.to_cufinufft_opts()
    assert native["modeord"] == 0
    assert native["upsampfac"] == 2.0


def test_backend_info_shape():
    info = wf.backend_info()
    assert isinstance(info, dict)
    assert info["name"] == "warp_finufft"
    assert "native" in info
    assert "cuda" in info
    assert "cpu" in info
    assert "cuda_module" in info
    assert "cpu_module" in info
    assert isinstance(info["native"], bool)
    assert isinstance(info["cuda"], bool)
    assert isinstance(info["cpu"], bool)
    assert isinstance(info["cuda_module"], bool)
    assert isinstance(info["cpu_module"], bool)


def test_native_extension_modules_are_independent():
    from importlib.util import find_spec

    info = wf.backend_info()
    if info.get("cuda_module"):
        assert find_spec("warp_finufft._warp_finufft_cuda") is not None
    if info.get("cpu_module"):
        assert find_spec("warp_finufft._warp_finufft_cpu") is not None


def test_required_native_modules_from_environment():
    required = os.getenv("WARP_FINUFFT_REQUIRED_MODULES", "")
    if not required:
        pytest.skip("WARP_FINUFFT_REQUIRED_MODULES not set")
    info = wf.backend_info()
    for name in required.split(","):
        name = name.strip()
        if not name:
            continue
        key = f"{name}_module"
        assert info.get(key) is True, info


def test_finufft_cmake_package_is_installed():
    info = wf.backend_info()
    if not info.get("native"):
        pytest.skip("native extension modules are not installed")
    package_dir = Path(wf.__file__).resolve().parent
    if not any(package_dir.glob("_warp_finufft_*")):
        pytest.skip("editable/source install does not contain the CMake install tree")
    assert (package_dir / "include" / "finufft.h").exists()
    assert (package_dir / "lib" / "cmake" / "finufft" / "finufftConfig.cmake").exists()
    assert (package_dir / "share" / "licenses" / "finufft" / "LICENSE").exists()


def test_cuda_runtime_discovery_in_namespace_packages(tmp_path, monkeypatch):
    """nvidia-*-cu12 wheels are implicit namespace packages (no __init__.py)."""
    backend = pytest.importorskip("warp_finufft._backend")
    helper = getattr(backend, "_package_library_dirs", None)
    if helper is None:
        pytest.skip("installed warp_finufft predates the namespace-package fix")

    libdir = tmp_path / "fakenv" / "cuda_runtime" / "lib"
    libdir.mkdir(parents=True)
    (libdir / "libcudart.so.12").write_bytes(b"")
    monkeypatch.syspath_prepend(str(tmp_path))

    roots = helper("fakenv.cuda_runtime")
    assert libdir in [root / "lib" for root in roots], roots


def test_nufft_argument_validation():
    with pytest.raises(ValueError):
        wf.nufft2(np.zeros((2, 2), dtype=complex), *[np.zeros(2)] * 4)
    with pytest.raises(ValueError):
        wf.nufft1((2, 2), np.zeros(2, dtype=complex))
    with pytest.raises(ValueError):
        wf.nufft3(np.zeros(2, dtype=complex), np.zeros(2), np.zeros(2),
                  np.zeros(2))


def test_nufft2_rejects_non_warp_input():
    with pytest.raises(TypeError):
        wf.nufft2(np.zeros((4,), dtype=complex), np.zeros((3,)))
