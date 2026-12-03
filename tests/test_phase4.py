"""Phase 4 acceptance tests: explicit JVP/VJP rules."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import warp_finufft as wf  # noqa: E402


def _cuda_available():
    return bool(wf.backend_info().get("cuda"))


def _ca(values):
    values = np.asarray(values, dtype=np.complex128)
    interleaved = np.ascontiguousarray(
        np.stack((values.real, values.imag), axis=-1)
    )
    return wp.array(interleaved, dtype=wp.vec2d, device="cuda:0")


def _ra(values):
    return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.float64,
                    device="cuda:0")


def _cn(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def _case(nufft_type, ndim, seed=1):
    rng = np.random.default_rng(seed)
    modes = tuple((4, 3, 5)[:ndim])
    n_j = 7
    n_k = 5
    if nufft_type == 1:
        source = rng.normal(size=n_j) + 1j * rng.normal(size=n_j)
    elif nufft_type == 2:
        source = rng.normal(size=modes) + 1j * rng.normal(size=modes)
    else:
        source = rng.normal(size=n_j) + 1j * rng.normal(size=n_j)
    dsource = rng.normal(size=source.shape) + 1j * rng.normal(size=source.shape)
    points = [rng.uniform(0, 2 * np.pi, size=n_j) for _ in range(ndim)]
    dpoints = [rng.normal(size=n_j) for _ in range(ndim)]
    targets = [rng.uniform(-2, 2, size=n_k) for _ in range(ndim)]
    dtargets = [rng.normal(size=n_k) for _ in range(ndim)]
    return source, dsource, points, dpoints, targets, dtargets, modes


@pytest.mark.parametrize(
    "nufft_type,ndim",
    list(itertools.product((1, 2, 3), (1, 2, 3))),
)
def test_jvp_matches_finite_difference(nufft_type, ndim):
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    source, dsource, points, dpoints, targets, dtargets, modes = _case(
        nufft_type, ndim, seed=10 + nufft_type * 3 + ndim
    )
    src = _ca(source)
    dsrc = _ca(dsource)
    pts = [_ra(p) for p in points]
    dpts = [_ra(p) for p in dpoints]
    tgt = [_ra(t) for t in targets]
    dtgt = [_ra(t) for t in dtargets]
    h = 1e-6

    if nufft_type == 1:
        jvp = wf.jvp1(
            modes, src, *pts, tangents=(dsrc, *dpts),
            iflag=1, eps=1e-12,
        )
        plus = wf.nufft1(modes, _ca(source + h * dsource),
                         *[_ra(p + h * dp) for p, dp in zip(points, dpoints)],
                         iflag=1, eps=1e-12)
        minus = wf.nufft1(modes, _ca(source - h * dsource),
                          *[_ra(p - h * dp) for p, dp in zip(points, dpoints)],
                          iflag=1, eps=1e-12)
    elif nufft_type == 2:
        jvp = wf.jvp2(src, *pts, tangents=(dsrc, *dpts),
                      iflag=-1, eps=1e-12)
        plus = wf.nufft2(_ca(source + h * dsource),
                         *[_ra(p + h * dp) for p, dp in zip(points, dpoints)],
                         iflag=-1, eps=1e-12)
        minus = wf.nufft2(_ca(source - h * dsource),
                          *[_ra(p - h * dp) for p, dp in zip(points, dpoints)],
                          iflag=-1, eps=1e-12)
    else:
        jvp = wf.jvp3(
            src, *pts, *tgt, tangents=(dsrc, *dpts, *dtgt),
            iflag=-1, eps=1e-12,
        )
        plus = wf.nufft3(
            _ca(source + h * dsource),
            *[_ra(p + h * dp) for p, dp in zip(points, dpoints)],
            *[_ra(t + h * dt) for t, dt in zip(targets, dtargets)],
            iflag=-1, eps=1e-12,
        )
        minus = wf.nufft3(
            _ca(source - h * dsource),
            *[_ra(p - h * dp) for p, dp in zip(points, dpoints)],
            *[_ra(t - h * dt) for t, dt in zip(targets, dtargets)],
            iflag=-1, eps=1e-12,
        )
    finite_difference = (_cn(plus) - _cn(minus)) / (2 * h)
    assert np.allclose(_cn(jvp), finite_difference, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "nufft_type,ndim",
    list(itertools.product((1, 2, 3), (1, 2, 3))),
)
def test_vjp_source_adjoint_identity(nufft_type, ndim):
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    rng = np.random.default_rng(40 + nufft_type * 3 + ndim)
    source, dsource, points, _, targets, _, modes = _case(
        nufft_type, ndim, seed=50 + nufft_type * 3 + ndim
    )
    src = _ca(source)
    dsrc = _ca(dsource)
    pts = [_ra(p) for p in points]
    tgt = [_ra(t) for t in targets]

    if nufft_type == 1:
        cot = rng.normal(size=modes) + 1j * rng.normal(size=modes)
        jvp = wf.jvp1(modes, src, *pts, tangents=(dsrc, *([None] * ndim)),
                      iflag=1, eps=1e-12)
        vjp = wf.vjp1(modes, _ca(cot), *pts, iflag=1, eps=1e-12)
    elif nufft_type == 2:
        cot = rng.normal(size=points[0].shape) + 1j * rng.normal(
            size=points[0].shape
        )
        jvp = wf.jvp2(src, *pts, tangents=(dsrc, *([None] * ndim)),
                      iflag=-1, eps=1e-12)
        vjp = wf.vjp2(_ca(cot), src, *pts, iflag=-1, eps=1e-12)
    else:
        cot = rng.normal(size=targets[0].shape) + 1j * rng.normal(
            size=targets[0].shape
        )
        jvp = wf.jvp3(src, *pts, *tgt,
                      tangents=(dsrc, *([None] * (2 * ndim))),
                      iflag=-1, eps=1e-12)
        vjp = wf.vjp3(_ca(cot), src, *pts, *tgt, iflag=-1, eps=1e-12)

    # jax-finufft's transpose is the bilinear (not Hermitian) adjoint.
    left = np.sum(_cn(vjp) * dsource)
    right = np.sum(cot * _cn(jvp))
    assert np.allclose(left, right, rtol=1e-6, atol=1e-6)


def test_wp_tape_does_not_record_nufft(monkeypatch):
    if not _cuda_available():
        pytest.skip("CUDA backend not built")
    source = np.arange(8, dtype=np.float64) + 1j * np.arange(8)
    points = np.linspace(0, 2 * np.pi, 10)
    calls = []
    original = wp.Tape.record_launch

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(wp.Tape, "record_launch", counting)
    with wp.Tape():
        wf.nufft2(_ca(source), _ra(points), eps=1e-9)
    assert calls == []
