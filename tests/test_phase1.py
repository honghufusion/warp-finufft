"""Phase 1 acceptance tests for the type-2 value path."""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import warp_finufft as wf  # noqa: E402
from warp_finufft import _backend, _reference  # noqa: E402


def _complex_array(values, dtype, device):
    interleaved = np.ascontiguousarray(
        np.stack((values.real, values.imag), axis=-1)
    )
    return wp.array(interleaved, dtype=dtype, device=device)


def _complex_numpy(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def _devices():
    return ["cuda:0", "cpu"] if wf.backend_info().get("cuda") else ["cpu"]


def _make_case(ndim, n_modes, n_points, dtype, seed=1234):
    rng = np.random.default_rng(seed)
    source = rng.normal(size=n_modes) + 1j * rng.normal(size=n_modes)
    points = [
        rng.uniform(0.0, 2.0 * np.pi, size=n_points) for _ in range(ndim)
    ]
    return source, points


@pytest.mark.parametrize("device", _devices())
def test_nufft2_1d_double_matches_direct_dft(device):
    source, points = _make_case(1, (16,), 37, np.complex128)
    got = wf.nufft2(
        _complex_array(source, wp.vec2d, device),
        wp.array(points[0], dtype=wp.float64, device=device),
        eps=1e-10,
    )
    expected = _reference.nufft2(source, *points, iflag=-1, modeord=0)
    assert got.shape == (37,)
    assert got.dtype is wp.vec2d
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("device", _devices())
def test_nufft2_2d_double_matches_direct_dft(device):
    source, points = _make_case(2, (8, 6), 41, np.complex128)
    got = wf.nufft2(
        _complex_array(source, wp.vec2d, device),
        wp.array(points[0], dtype=wp.float64, device=device),
        wp.array(points[1], dtype=wp.float64, device=device),
        eps=1e-10,
    )
    expected = _reference.nufft2(source, *points, iflag=-1, modeord=0)
    assert got.shape == (41,)
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("device", _devices())
def test_nufft2_iflag_and_modeord(device):
    source, points = _make_case(1, (12,), 23, np.complex128, seed=7)
    opts = wf.Opts(modeord=1)
    got = wf.nufft2(
        _complex_array(source, wp.vec2d, device),
        wp.array(points[0], dtype=wp.float64, device=device),
        iflag=1,
        eps=1e-10,
        opts=opts,
    )
    expected = _reference.nufft2(
        source, *points, iflag=1, modeord=1
    )
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("device", _devices())
def test_nufft2_2d_iflag_and_modeord(device):
    source, points = _make_case(2, (6, 7), 29, np.complex128, seed=9)
    opts = wf.Opts(modeord=1)
    got = wf.nufft2(
        _complex_array(source, wp.vec2d, device),
        wp.array(points[0], dtype=wp.float64, device=device),
        wp.array(points[1], dtype=wp.float64, device=device),
        iflag=1,
        eps=1e-10,
        opts=opts,
    )
    expected = _reference.nufft2(source, *points, iflag=1, modeord=1)
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-9)


def test_nufft2_single_precision_cuda():
    if not wf.backend_info().get("cuda"):
        pytest.skip("CUDA backend not built")
    source, points = _make_case(2, (7, 5), 31, np.complex64, seed=11)
    got = wf.nufft2(
        _complex_array(source.astype(np.complex64), wp.vec2f, "cuda:0"),
        wp.array(points[0].astype(np.float32), dtype=wp.float32, device="cuda:0"),
        wp.array(points[1].astype(np.float32), dtype=wp.float32, device="cuda:0"),
        eps=1e-5,
    )
    expected = _reference.nufft2(source, *points, iflag=-1, modeord=0)
    assert got.dtype is wp.vec2f
    assert np.allclose(
        _complex_numpy(got), expected, rtol=2e-3, atol=2e-4
    )


def test_nufft2_cpu_fallback_uses_reference(monkeypatch):
    source, points = _make_case(2, (5, 4), 19, np.complex128, seed=21)
    monkeypatch.setattr(
        _backend, "backend_info",
        lambda: {"native": True, "cuda": False, "cpu": False},
    )
    got = wf.nufft2(
        _complex_array(source, wp.vec2d, "cpu"),
        wp.array(points[0], dtype=wp.float64, device="cpu"),
        wp.array(points[1], dtype=wp.float64, device="cpu"),
        eps=1e-10,
    )
    expected = _reference.nufft2(source, *points, iflag=-1, modeord=0)
    assert got.device.is_cpu
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-12, atol=1e-12)


def test_nufft2_reuses_plan_for_same_key():
    if not wf.backend_info().get("cuda"):
        pytest.skip("CUDA backend not built")
    source, points = _make_case(1, (10,), 17, np.complex128, seed=31)
    src = _complex_array(source, wp.vec2d, "cuda:0")
    x = wp.array(points[0], dtype=wp.float64, device="cuda:0")
    x2 = wp.array(points[0] + 0.25, dtype=wp.float64, device="cuda:0")
    before = len(_backend._PLANS)
    first = wf.nufft2(src, x, eps=1e-9)
    after_first = len(_backend._PLANS)
    second = wf.nufft2(src, x2, eps=1e-9)
    after_second = len(_backend._PLANS)
    assert after_first == before + 1
    assert after_second == after_first
    expected = _reference.nufft2(source, points[0] + 0.25, iflag=-1, modeord=0)
    assert np.allclose(_complex_numpy(second), expected, rtol=1e-7, atol=1e-9)
    assert not np.allclose(_complex_numpy(first), _complex_numpy(second))


def test_nufft2_many_calls_keep_one_plan():
    if not wf.backend_info().get("cuda"):
        pytest.skip("CUDA backend not built")
    source, points = _make_case(1, (8,), 13, np.complex128, seed=41)
    src = _complex_array(source, wp.vec2d, "cuda:0")
    x = wp.array(points[0], dtype=wp.float64, device="cuda:0")
    before = len(_backend._PLANS)
    for _ in range(1000):
        wf.nufft2(src, x, eps=1e-9)
    assert len(_backend._PLANS) == before + 1


def test_nufft2_stream_is_part_of_plan_key():
    if not wf.backend_info().get("cuda"):
        pytest.skip("CUDA backend not built")
    source, points = _make_case(1, (9,), 15, np.complex128, seed=51)
    src = _complex_array(source, wp.vec2d, "cuda:0")
    x = wp.array(points[0], dtype=wp.float64, device="cuda:0")
    expected = _reference.nufft2(source, *points, iflag=-1, modeord=0)
    before = len(_backend._PLANS)
    stream = wp.Stream(device=wp.get_device())
    with wp.ScopedStream(stream):
        got = wf.nufft2(src, x, eps=1e-9)
    assert len(_backend._PLANS) == before + 1
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-9)


def test_nufft2_rejects_shape_mismatch():
    source = wp.zeros((4,), dtype=wp.vec2d, device="cpu")
    x = wp.zeros((3,), dtype=wp.float64, device="cpu")
    y = wp.zeros((3,), dtype=wp.float64, device="cpu")
    with pytest.raises(ValueError):
        wf.nufft2(source, x, y)


def test_nufft2_rejects_wrong_complex_dtype():
    source = wp.zeros((4,), dtype=wp.float64, device="cpu")
    x = wp.zeros((3,), dtype=wp.float64, device="cpu")
    with pytest.raises(TypeError):
        wf.nufft2(source, x)


def test_nufft2_rejects_mixed_devices():
    if not wf.backend_info().get("cuda"):
        pytest.skip("CUDA backend not built")
    source = wp.zeros((4,), dtype=wp.vec2d, device="cuda:0")
    x = wp.zeros((3,), dtype=wp.float64, device="cpu")
    with pytest.raises(ValueError):
        wf.nufft2(source, x)
