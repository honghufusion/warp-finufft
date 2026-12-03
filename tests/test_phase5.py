"""Phase 5 acceptance tests: CPU backends and packaging."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import warp_finufft as wf  # noqa: E402
from warp_finufft import _backend, _reference  # noqa: E402


def _cpu_available():
    return bool(wf.backend_info().get("cpu"))


def _ca(values, device="cpu"):
    interleaved = np.ascontiguousarray(
        np.stack((values.real, values.imag), axis=-1)
    )
    return wp.array(interleaved, dtype=wp.vec2d, device=device)


def _ra(values, device="cpu"):
    return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.float64,
                    device=device)


def _cn(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def _case(nufft_type, ndim, seed=1):
    rng = np.random.default_rng(seed)
    modes = tuple((4, 3, 5)[:ndim])
    n_j = 11
    n_k = 7
    source = (
        rng.normal(size=modes) + 1j * rng.normal(size=modes)
        if nufft_type == 2
        else rng.normal(size=n_j) + 1j * rng.normal(size=n_j)
    )
    points = [rng.uniform(0, 2 * np.pi, size=n_j) for _ in range(ndim)]
    targets = [rng.uniform(-2, 2, size=n_k) for _ in range(ndim)]
    return source, points, targets, modes


@pytest.mark.parametrize(
    "nufft_type,ndim", list(itertools.product((1, 2, 3), (1, 2, 3)))
)
def test_cpu_native_matches_reference(nufft_type, ndim):
    if not _cpu_available():
        pytest.skip("CPU FINUFFT backend not built")
    source, points, targets, modes = _case(
        nufft_type, ndim, seed=10 + nufft_type * 3 + ndim
    )
    src = _ca(source)
    pts = [_ra(p) for p in points]
    tgt = [_ra(t) for t in targets]
    if nufft_type == 1:
        got = wf.nufft1(modes, src, *pts, iflag=1, eps=1e-10)
        expected = _reference.nufft1(modes, source, *points, iflag=1)
    elif nufft_type == 2:
        got = wf.nufft2(src, *pts, iflag=-1, eps=1e-10)
        expected = _reference.nufft2(source, *points, iflag=-1)
    else:
        got = wf.nufft3(src, *pts, *tgt, iflag=-1, eps=1e-10)
        expected = _reference.nufft3(source, *points, *targets, iflag=-1)
    assert got.device.is_cpu
    assert np.allclose(_cn(got), expected, rtol=1e-6, atol=1e-7)


def test_cpu_plan_cache_reuse():
    if not _cpu_available():
        pytest.skip("CPU FINUFFT backend not built")
    source, points, _, modes = _case(2, 2, seed=31)
    src = _ca(source)
    pts = [_ra(p) for p in points]
    before = len(_backend._CPU_PLANS)
    wf.nufft2(src, *pts, eps=1e-9)
    after_first = len(_backend._CPU_PLANS)
    wf.nufft2(src, *pts, eps=1e-9)
    after_second = len(_backend._CPU_PLANS)
    assert after_first == before + 1
    assert after_second == after_first


def test_cpu_direct_fallback_without_native(monkeypatch):
    source, points, _, modes = _case(2, 2, seed=41)
    src = _ca(source)
    pts = [_ra(p) for p in points]
    before = len(_backend._CPU_PLANS)
    monkeypatch.setattr(
        _backend, "backend_info", lambda: {"native": True, "cuda": False, "cpu": False}
    )
    got = wf.nufft2(src, *pts, eps=1e-9)
    expected = _reference.nufft2(source, *points, iflag=-1)
    assert np.allclose(_cn(got), expected, rtol=1e-12, atol=1e-12)
    assert len(_backend._CPU_PLANS) == before


def test_backend_info_reports_cpu_and_cuda():
    info = wf.backend_info()
    assert "cpu" in info and isinstance(info["cpu"], bool)
    assert "cuda" in info and isinstance(info["cuda"], bool)


def test_cpu_example_importable():
    assert (__import__("pathlib").Path(__file__).parents[1] / "examples" /
            "basic_cpu.py").exists()
