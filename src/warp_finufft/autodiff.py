"""Explicit JVP/VJP rules for the NUFFT value path.

``wp.Tape`` cannot see the external cuFINUFFT call, so differentiation is
explicit.  The JVP follows the same formulas as jax-finufft; the VJP maps the
source-coefficient cotangent back with the transpose transform (type 2 -> type
1, type 1 -> type 2, type 3 -> type 3 with source/target points swapped).

Point-coordinate VJPs are intentionally not implemented here: jax-finufft also
returns ``None`` for point cotangents, and a full point VJP needs a separate
scatter/reduction kernel.  Point JVPs are implemented.
"""

from __future__ import annotations

import numpy as np

from . import ops
from ._backend import _complex_from_warp, _complex_to_warp
from ._reference import frequencies
from .options import Opts, unpack_opts

__all__ = ["jvp1", "jvp2", "jvp3", "vjp1", "vjp2", "vjp3"]


def _opts(opts, nufft_type):
    return unpack_opts(opts, nufft_type, forward=True) or Opts()


def _real(array):
    return array.numpy()


def _weighted_source(source, real_weights):
    values = _complex_from_warp(source) * _real(real_weights)
    return _complex_to_warp(values, source.dtype, source.device)


def _weighted_modes(source, freqs, axis):
    values = _complex_from_warp(source)
    shape = [1] * values.ndim
    shape[axis] = len(freqs)
    values = values * freqs.reshape(shape)
    return _complex_to_warp(values, source.dtype, source.device)


def _weighted_output(values, freqs, axis):
    raw = _complex_from_warp(values)
    shape = [1] * raw.ndim
    shape[axis] = len(freqs)
    return _complex_to_warp(
        raw * freqs.reshape(shape), values.dtype, values.device
    )


def _sum_arrays(arrays, dtype, device):
    if not arrays:
        raise ValueError("at least one tangent term is required")
    total = _complex_from_warp(arrays[0])
    for value in arrays[1:]:
        total = total + _complex_from_warp(value)
    return _complex_to_warp(total, dtype, device)


def jvp1(output_shape, source, *points, tangents, iflag=1, eps=1e-6,
         opts=None):
    """JVP of :func:`nufft1` for source and point tangents."""
    ndim = len(points)
    if len(tangents) != 1 + ndim:
        raise ValueError("tangents must match (source, *points)")
    dsource, *dpoints = tangents
    opts = _opts(opts, 1)
    terms = []
    if dsource is not None:
        terms.append(
            ops.nufft1(output_shape, dsource, *points, iflag=iflag, eps=eps,
                       opts=opts)
        )
    for d, dx in enumerate(dpoints):
        if dx is None:
            continue
        g = ops.nufft1(
            output_shape, _weighted_source(source, dx), *points,
            iflag=iflag, eps=eps, opts=opts,
        )
        k = frequencies(int(output_shape[d]), int(opts.modeord))
        axis = len(g.shape) - ndim + d
        terms.append(
            _weighted_output(g, 1j * iflag * k, axis)
        )
    return _sum_arrays(terms, source.dtype, source.device)


def jvp2(source, *points, tangents, iflag=-1, eps=1e-6, opts=None):
    """JVP of :func:`nufft2` for coefficient and point tangents."""
    ndim = len(points)
    if len(tangents) != 1 + ndim:
        raise ValueError("tangents must match (source, *points)")
    dsource, *dpoints = tangents
    opts = _opts(opts, 2)
    terms = []
    if dsource is not None:
        terms.append(
            ops.nufft2(dsource, *points, iflag=iflag, eps=eps, opts=opts)
        )
    for d, dx in enumerate(dpoints):
        if dx is None:
            continue
        k = frequencies(int(source.shape[-ndim + d]), int(opts.modeord))
        scaled = _weighted_modes(source, k, source.ndim - ndim + d)
        g = ops.nufft2(scaled, *points, iflag=iflag, eps=eps, opts=opts)
        raw = _complex_from_warp(g) * (1j * iflag * _real(dx))
        terms.append(_complex_to_warp(raw, source.dtype, source.device))
    return _sum_arrays(terms, source.dtype, source.device)


def jvp3(source, *points, tangents, iflag=-1, eps=1e-6, opts=None):
    """JVP of :func:`nufft3` for source, source-point, and target tangents."""
    if len(points) % 2:
        raise ValueError("nufft3 requires an even number of point arrays")
    ndim = len(points) // 2
    if len(tangents) != 1 + len(points):
        raise ValueError("tangents must match (source, *source_points, *targets)")
    dsource, *dpoints = tangents
    _opts(opts, 3)
    terms = []
    if dsource is not None:
        terms.append(
            ops.nufft3(dsource, *points, iflag=iflag, eps=eps, opts=opts)
        )
    for d, dx in enumerate(dpoints[:ndim]):
        if dx is None:
            continue
        g = ops.nufft3(
            _weighted_source(source, dx), *points,
            iflag=iflag, eps=eps, opts=opts,
        )
        raw = _complex_from_warp(g) * (1j * iflag * _real(points[ndim + d]))
        terms.append(_complex_to_warp(raw, source.dtype, source.device))
    for d, ds in enumerate(dpoints[ndim:]):
        if ds is None:
            continue
        g = ops.nufft3(
            _weighted_source(source, points[d]), *points,
            iflag=iflag, eps=eps, opts=opts,
        )
        raw = _complex_from_warp(g) * (1j * iflag * _real(ds))
        terms.append(_complex_to_warp(raw, source.dtype, source.device))
    return _sum_arrays(terms, source.dtype, source.device)


def vjp1(output_shape, cotangent, *points, iflag=1, eps=1e-6, opts=None):
    """VJP of :func:`nufft1` with respect to its source coefficients."""
    return ops.nufft2(
        cotangent, *points, iflag=iflag, eps=eps, opts=_opts(opts, 2)
    )


def vjp2(cotangent, source, *points, iflag=-1, eps=1e-6, opts=None):
    """VJP of :func:`nufft2` with respect to its source coefficients."""
    ndim = len(points)
    return ops.nufft1(
        tuple(int(n) for n in source.shape[-ndim:]),
        cotangent, *points, iflag=iflag, eps=eps, opts=_opts(opts, 1),
    )


def vjp3(cotangent, source, *points, iflag=-1, eps=1e-6, opts=None):
    """VJP of :func:`nufft3` with respect to its source coefficients."""
    if len(points) % 2:
        raise ValueError("nufft3 requires an even number of point arrays")
    ndim = len(points) // 2
    return ops.nufft3(
        cotangent, *points[ndim:], *points[:ndim],
        iflag=iflag, eps=eps, opts=_opts(opts, 3),
    )
