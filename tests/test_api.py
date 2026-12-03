from __future__ import annotations

import inspect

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
    assert isinstance(info["cuda"], bool)
    assert isinstance(info["cpu"], bool)


def test_nufft_argument_validation():
    with pytest.raises(ValueError):
        wf.nufft2(np.zeros((2, 2), dtype=complex), *[np.zeros(2)] * 4)
    with pytest.raises(ValueError):
        wf.nufft1((2, 2), np.zeros(2, dtype=complex))
    with pytest.raises(ValueError):
        wf.nufft3(np.zeros(2, dtype=complex), np.zeros(2), np.zeros(2),
                  np.zeros(2))


def test_nufft2_reports_missing_backend_or_phase():
    # Phase 0: either the native module is missing (source checkout) or the
    # entry point is not implemented yet.  Both are acceptable; the test fails
    # if the call silently succeeds with a wrong result.
    with pytest.raises((ImportError, NotImplementedError)):
        wf.nufft2(np.zeros((4,), dtype=complex), np.zeros((3,)))
