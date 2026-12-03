"""Phase 2 acceptance tests: full type/dimension/batch interface."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import warp_finufft as wf  # noqa: E402
from warp_finufft import _backend, _reference, shapes  # noqa: E402

MODES = {1: (5,), 2: (5, 4), 3: (5, 4, 3)}


def _device():
    return "cuda:0" if wf.backend_info().get("cuda") else "cpu"


def _complex_array(values, dtype, device):
    values = np.asarray(values, dtype=dtype)
    wp_dtype = wp.vec2f if dtype is np.complex64 else wp.vec2d
    interleaved = np.ascontiguousarray(
        np.stack((values.real, values.imag), axis=-1)
    )
    return wp.array(interleaved, dtype=wp_dtype, device=device)


def _real_array(values, dtype, device):
    wp_dtype = wp.float32 if dtype is np.float32 else wp.float64
    return wp.array(np.asarray(values, dtype=dtype), dtype=wp_dtype, device=device)


def _complex_numpy(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def _tol(dtype, nufft_type):
    if dtype is np.complex128:
        return (1e-7, 1e-6 if nufft_type == 3 else 1e-8)
    return (2e-3, 1e-2 if nufft_type == 3 else 2e-4)


def _make_case(nufft_type, ndim, batch, dtype, seed=101):
    rng = np.random.default_rng(seed)
    modes = MODES[ndim]
    n_j = 13
    n_k = 9
    lead = (3,) if batch else ()
    if nufft_type == 1:
        source = rng.normal(size=lead + (n_j,)) + 1j * rng.normal(
            size=lead + (n_j,)
        )
    elif nufft_type == 2:
        source = rng.normal(size=lead + modes) + 1j * rng.normal(
            size=lead + modes
        )
    else:
        source = rng.normal(size=lead + (n_j,)) + 1j * rng.normal(
            size=lead + (n_j,)
        )
    points = [
        rng.uniform(0.0, 2.0 * np.pi, size=lead + (n_j,))
        for _ in range(ndim)
    ]
    targets = [
        rng.uniform(-3.0, 3.0, size=lead + (n_k,))
        for _ in range(ndim)
    ]
    source = source.astype(dtype)
    points = [p.astype(np.float64 if dtype is np.complex128 else np.float32) for p in points]
    targets = [t.astype(np.float64 if dtype is np.complex128 else np.float32) for t in targets]
    return source, points, targets, modes, lead


@pytest.mark.parametrize(
    "nufft_type,ndim,dtype,batch",
    list(
        itertools.product(
            (1, 2, 3), (1, 2, 3), (np.complex128, np.complex64), (False, True)
        )
    ),
)
def test_full_matrix_matches_direct_dft(nufft_type, ndim, dtype, batch):
    device = _device()
    source, points, targets, modes, _ = _make_case(nufft_type, ndim, batch, dtype)
    src = _complex_array(source, dtype, device)
    pts = [_real_array(p, np.float64 if dtype is np.complex128 else np.float32, device) for p in points]
    tgt = [_real_array(t, np.float64 if dtype is np.complex128 else np.float32, device) for t in targets]
    eps = 1e-10 if dtype is np.complex128 else 1e-5

    if nufft_type == 1:
        got = wf.nufft1(modes, src, *pts, iflag=1, eps=eps)
        expected = _reference.nufft1(modes, source, *points, iflag=1, modeord=0)
    elif nufft_type == 2:
        got = wf.nufft2(src, *pts, iflag=-1, eps=eps)
        expected = _reference.nufft2(source, *points, iflag=-1, modeord=0)
    else:
        got = wf.nufft3(src, *pts, *tgt, iflag=-1, eps=eps)
        expected = _reference.nufft3(source, *points, *targets, iflag=-1)

    rtol, atol = _tol(dtype, nufft_type)
    assert got.shape == expected.shape
    assert got.dtype is (wp.vec2d if dtype is np.complex128 else wp.vec2f)
    assert np.allclose(_complex_numpy(got), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("nufft_type,dtype", [(1, np.complex128), (2, np.complex128), (1, np.complex64), (2, np.complex64)])
def test_shared_points_batch_uses_ntrans(nufft_type, dtype):
    if not wf.backend_info().get("cuda"):
        pytest.skip("CUDA backend not built")
    device = _device()
    rng = np.random.default_rng(202)
    modes = (5, 4)
    batch = 4
    n_j = 11
    pdtype = np.float64 if dtype is np.complex128 else np.float32
    if nufft_type == 1:
        source = rng.normal(size=(batch, n_j)) + 1j * rng.normal(size=(batch, n_j))
    else:
        source = rng.normal(size=(batch,) + modes) + 1j * rng.normal(size=(batch,) + modes)
    points = [rng.uniform(0.0, 2.0 * np.pi, size=n_j).astype(pdtype) for _ in range(2)]
    src = _complex_array(source.astype(dtype), dtype, device)
    pts = [_real_array(p, pdtype, device) for p in points]
    eps = 1e-10 if dtype is np.complex128 else 1e-5
    if nufft_type == 1:
        got = wf.nufft1(modes, src, *pts, iflag=1, eps=eps)
        expected = _reference.nufft1(modes, source, *points, iflag=1)
    else:
        got = wf.nufft2(src, *pts, iflag=-1, eps=eps)
        expected = _reference.nufft2(source, *points, iflag=-1)
    rtol, atol = _tol(dtype, nufft_type)
    assert got.shape == expected.shape
    assert np.allclose(_complex_numpy(got), expected, rtol=rtol, atol=atol)
    assert any(
        plan.type == nufft_type and plan.ntrans == batch
        for plan in _backend._PLANS.values()
    )


@pytest.mark.parametrize("nufft_type", (1, 2, 3))
def test_broadcast_source_and_point_batches(nufft_type):
    device = _device()
    rng = np.random.default_rng(303)
    mode_shape = (5, 4)
    n_j = 9
    n_k = 7
    source_lead = (2, 1)
    point_lead = (1, 3)
    if nufft_type == 1:
        source = rng.normal(size=source_lead + (n_j,)) + 1j * rng.normal(
            size=source_lead + (n_j,)
        )
    elif nufft_type == 2:
        source = rng.normal(size=source_lead + mode_shape) + 1j * rng.normal(
            size=source_lead + mode_shape
        )
    else:
        source = rng.normal(size=source_lead + (n_j,)) + 1j * rng.normal(
            size=source_lead + (n_j,)
        )
    points = [rng.uniform(0, 2 * np.pi, size=point_lead + (n_j,)) for _ in range(2)]
    targets = [rng.uniform(-3, 3, size=point_lead + (n_k,)) for _ in range(2)]
    src = _complex_array(source, np.complex128, device)
    pts = [_real_array(p, np.float64, device) for p in points]
    tgt = [_real_array(t, np.float64, device) for t in targets]
    if nufft_type == 1:
        got = wf.nufft1(mode_shape, src, *pts, iflag=1, eps=1e-10)
        expected = _reference.nufft1(mode_shape, source, *points, iflag=1)
    elif nufft_type == 2:
        got = wf.nufft2(src, *pts, iflag=-1, eps=1e-10)
        expected = _reference.nufft2(source, *points, iflag=-1)
    else:
        got = wf.nufft3(src, *pts, *tgt, iflag=-1, eps=1e-10)
        expected = _reference.nufft3(source, *points, *targets, iflag=-1)
    assert got.shape == expected.shape
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize("nufft_type", (1, 2, 3))
def test_cpu_fallback_full_interface(nufft_type, monkeypatch):
    source, points, targets, modes, _ = _make_case(
        nufft_type, 2, True, np.complex128, seed=606
    )
    device = "cpu"
    src = _complex_array(source, np.complex128, device)
    pts = [_real_array(p, np.float64, device) for p in points]
    tgt = [_real_array(t, np.float64, device) for t in targets]
    # Force the zero-dependency path even when the CPU FINUFFT backend exists.
    monkeypatch.setattr(
        _backend, "backend_info",
        lambda: {"native": True, "cuda": False, "cpu": False},
    )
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
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-12, atol=1e-12)


def test_type3_iflag_plus():
    device = _device()
    rng = np.random.default_rng(707)
    source = rng.normal(size=(9,)) + 1j * rng.normal(size=(9,))
    x = rng.uniform(0, 2 * np.pi, size=9)
    s = rng.uniform(-2, 2, size=7)
    got = wf.nufft3(
        _complex_array(source, np.complex128, device),
        _real_array(x, np.float64, device),
        _real_array(s, np.float64, device),
        iflag=1,
        eps=1e-10,
    )
    expected = _reference.nufft3(source, x, s, iflag=1)
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-6)


def test_nested_opts_selects_type_options():
    device = _device()
    rng = np.random.default_rng(404)
    source = rng.normal(size=(6,)) + 1j * rng.normal(size=(6,))
    points = rng.uniform(0, 2 * np.pi, size=17)
    src = _complex_array(source, np.complex128, device)
    x = _real_array(points, np.float64, device)
    opts = wf.NestedOpts(type2=wf.Opts(modeord=1))
    got = wf.nufft2(src, x, eps=1e-10, opts=opts)
    expected = _reference.nufft2(source, points, iflag=-1, modeord=1)
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-8)


def test_type1_modeord_one_with_batch():
    device = _device()
    rng = np.random.default_rng(414)
    modes = (5, 4)
    batch = 2
    n_j = 9
    source = rng.normal(size=(batch, n_j)) + 1j * rng.normal(size=(batch, n_j))
    points = [
        rng.uniform(0, 2 * np.pi, size=(batch, n_j)) for _ in range(2)
    ]
    opts = wf.NestedOpts(type1=wf.Opts(modeord=1))
    got = wf.nufft1(
        modes,
        _complex_array(source, np.complex128, device),
        *[_real_array(p, np.float64, device) for p in points],
        iflag=1,
        eps=1e-10,
        opts=opts,
    )
    expected = _reference.nufft1(modes, source, *points, iflag=1, modeord=1)
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-8)


def test_nufft1_accepts_scalar_output_shape():
    device = _device()
    rng = np.random.default_rng(505)
    source = rng.normal(size=(8,)) + 1j * rng.normal(size=(8,))
    points = rng.uniform(0, 2 * np.pi, size=8)
    got = wf.nufft1(
        11,
        _complex_array(source, np.complex128, device),
        _real_array(points, np.float64, device),
        eps=1e-10,
    )
    expected = _reference.nufft1((11,), source, points, iflag=1)
    assert got.shape == (11,)
    assert np.allclose(_complex_numpy(got), expected, rtol=1e-7, atol=1e-8)


def test_empty_arrays():
    device = _device()
    source = wp.zeros((4,), dtype=wp.vec2d, device=device)
    points = wp.zeros((0,), dtype=wp.float64, device=device)
    out = wf.nufft2(source, points, eps=1e-8)
    assert out.shape == (0,)
    assert out.dtype is wp.vec2d

    src1 = wp.zeros((0,), dtype=wp.vec2d, device=device)
    out1 = wf.nufft1((6,), src1, points, eps=1e-8)
    assert out1.shape == (6,)
    assert np.allclose(_complex_numpy(out1), 0.0)

    src3 = wp.zeros((5,), dtype=wp.vec2d, device=device)
    xs = wp.zeros((5,), dtype=wp.float64, device=device)
    ts = wp.zeros((0,), dtype=wp.float64, device=device)
    out3 = wf.nufft3(src3, xs, ts, eps=1e-8)
    assert out3.shape == (0,)


def test_empty_source_with_nonempty_points_is_zero():
    device = _device()
    x = wp.array(np.linspace(0, 2 * np.pi, 7), dtype=wp.float64, device=device)
    empty = wp.zeros((0,), dtype=wp.vec2d, device=device)
    out1 = wf.nufft1((5, 4), empty, x, x, eps=1e-8)
    assert out1.shape == (5, 4)
    assert np.allclose(_complex_numpy(out1), 0.0)
    target = wp.array(np.linspace(-2, 2, 6), dtype=wp.float64, device=device)
    out3 = wf.nufft3(empty, x, x, target, target, eps=1e-8)
    assert out3.shape == (6,)
    assert np.allclose(_complex_numpy(out3), 0.0)


def test_non_contiguous_points_rejected():
    device = _device()
    source = wp.zeros((4,), dtype=wp.vec2d, device=device)
    base = _real_array(np.arange(10, dtype=np.float64), np.float64, device)
    with pytest.raises(ValueError):
        wf.nufft2(source, base[::2])


def test_broadcast_metadata_shape():
    array = wp.zeros((2, 1, 4), dtype=wp.vec2d, device=_device())
    points = wp.zeros((1, 3, 7), dtype=wp.float64, device=_device())
    idx = shapes.broadcast_and_flatten_inputs(2, None, array, points)
    assert idx.expected_output_shape == (2, 3, 7)
    assert idx.size_in == 3
    assert idx.size_bcast == 2
