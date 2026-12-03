"""Phase 3 acceptance tests: zero-copy, streams, graphs, devices, threads."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import warp_finufft as wf  # noqa: E402
from warp_finufft import _backend, _reference  # noqa: E402


def _cuda_available():
    return bool(wf.backend_info().get("cuda"))


def _complex_array(values, device="cuda:0"):
    interleaved = np.ascontiguousarray(
        np.stack((values.real, values.imag), axis=-1)
    )
    return wp.array(interleaved, dtype=wp.vec2d, device=device)


def _complex_numpy(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def _case(seed=1, n_modes=8, n_points=17):
    rng = np.random.default_rng(seed)
    source = rng.normal(size=n_modes) + 1j * rng.normal(size=n_modes)
    points = rng.uniform(0, 2 * np.pi, size=n_points)
    return source, points


def test_native_path_is_zero_copy(monkeypatch):
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    source, points = _case(seed=2, n_modes=9, n_points=13)
    src = _complex_array(source)
    x = wp.array(points, dtype=wp.float64, device="cuda:0")

    def fail(*_args, **_kwargs):
        raise AssertionError("native path must not convert through NumPy")

    monkeypatch.setattr(_backend, "_complex_from_warp", fail)
    got = wf.nufft2(src, x, eps=1e-9)
    assert np.allclose(
        _complex_numpy(got), _reference.nufft2(source, points, iflag=-1),
        rtol=1e-7, atol=1e-8,
    )


def test_native_path_does_not_synchronize(monkeypatch):
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    source, points = _case(seed=6, n_modes=11, n_points=19)
    src = _complex_array(source)
    x = wp.array(points, dtype=wp.float64, device="cuda:0")

    def fail(*_args, **_kwargs):
        raise AssertionError("native path must not call wp.synchronize()")

    monkeypatch.setattr(wp, "synchronize", fail)
    # Warm up outside the monkeypatched window is not required: plan creation
    # is a host-side setup step, but the call itself must not synchronize.
    got = wf.nufft2(src, x, eps=1e-9)
    assert got.shape == (len(points),)


def test_cuda_graph_capture_after_warmup():
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    source, points = _case(seed=3, n_modes=10, n_points=21)
    src = _complex_array(source)
    x = wp.array(points, dtype=wp.float64, device="cuda:0")
    expected = _reference.nufft2(source, points, iflag=-1)

    # Plan creation is not capture-safe; warm the cache first.
    wf.nufft2(src, x, eps=1e-9)
    wp.synchronize()

    wp.capture_begin()
    out = wf.nufft2(src, x, eps=1e-9)
    graph = wp.capture_end()
    wp.capture_launch(graph)
    wp.synchronize()

    assert np.allclose(_complex_numpy(out), expected, rtol=1e-7, atol=1e-8)


def test_multi_device_plan_cache():
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    if wp.get_cuda_device_count() < 2:
        pytest.skip("needs two CUDA devices")
    source, points = _case(seed=4, n_modes=7, n_points=15)
    expected = _reference.nufft2(source, points, iflag=-1)
    for device in ("cuda:0", "cuda:1"):
        got = wf.nufft2(
            _complex_array(source, device),
            wp.array(points, dtype=wp.float64, device=device),
            eps=1e-9,
        )
        assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-8)
    device_ids = {key[-2] for key in _backend._PLANS}
    assert {0, 1}.issubset(device_ids)


def test_plan_cache_is_thread_safe():
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    source, points = _case(seed=5, n_modes=6, n_points=11)
    src = _complex_array(source)
    x = wp.array(points, dtype=wp.float64, device="cuda:0")
    expected = _reference.nufft2(source, points, iflag=-1)
    eps_values = [1e-6, 2e-6, 4e-6, 8e-6]

    def run(eps):
        got = wf.nufft2(src, x, eps=eps)
        return np.max(np.abs(_complex_numpy(got) - expected))

    with ThreadPoolExecutor(max_workers=len(eps_values)) as pool:
        errors = list(pool.map(run, eps_values))
    assert max(errors) < 1e-5
    assert all(
        any(key[5] == eps for key in _backend._PLANS)
        for eps in eps_values
    )
