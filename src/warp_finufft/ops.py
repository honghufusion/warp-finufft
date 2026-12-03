"""Public NUFFT interface, aligned with :mod:`jax_finufft.ops`.

The function signatures, defaults, and ``opts`` semantics follow
``jax_finufft`` 1.3.1.  Arrays are ``wp.array`` objects; complex values use an
interleaved ``wp.vec2f`` / ``wp.vec2d`` dtype because Warp has no scalar
complex type.

Argument validation is deliberately shared by all backends.  The actual
transform is launched by :mod:`warp_finufft._backend`.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from . import _backend
from .options import NestedOpts, Opts, unpack_opts

__all__ = ["nufft1", "nufft2", "nufft3"]


def _validate_ndim(points: Sequence[object], *, type3: bool = False) -> int:
    n = len(points)
    if type3:
        if n % 2:
            raise ValueError("nufft3 requires an even number of point arrays")
        ndim = n // 2
    else:
        ndim = n
    if not 1 <= ndim <= 3:
        raise ValueError("Only 1-, 2-, and 3-dimensions are supported")
    return ndim


def _validate_params(iflag: int, eps: float) -> tuple[int, float]:
    iflag = int(iflag)
    if iflag not in (-1, 1):
        raise ValueError(f"iflag must be -1 or 1, got {iflag!r}")
    eps = float(eps)
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps!r}")
    return iflag, eps


def _select_opts(
    opts: Optional[Opts | NestedOpts], finufft_type: int
) -> Optional[Opts]:
    return unpack_opts(opts, finufft_type, forward=True)


def nufft1(
    output_shape,
    source,
    *points,
    iflag: int = 1,
    eps: float = 1e-6,
    opts: Optional[Opts | NestedOpts] = None,
):
    """Type-1 NUFFT: nonuniform points to uniform Fourier modes.

    ``f[k] = sum_j c[j] exp(iflag * i * k . x[j])``

    Parameters
    ----------
    output_shape
        Number of modes in each dimension, one integer per spatial dimension.
    source
        Complex coefficients ``c`` with shape ``(..., n_points)``.
    *points
        One real ``wp.array`` per dimension, each of shape ``(..., n_points)``.
    iflag, eps, opts
        As in :mod:`jax_finufft`.
    """
    ndim = _validate_ndim(points)
    iflag, eps = _validate_params(iflag, eps)
    output_shape = np.atleast_1d(output_shape).astype(np.int64)
    if output_shape.shape != (ndim,):
        raise ValueError(f"output_shape must have shape: ({ndim},)")
    if np.any(output_shape <= 0):
        raise ValueError("output_shape entries must be positive")
    return _backend.nufft1(
        tuple(int(n) for n in output_shape),
        source,
        *points,
        iflag=iflag,
        eps=eps,
        opts=_select_opts(opts, 1),
    )


def nufft2(
    source,
    *points,
    iflag: int = -1,
    eps: float = 1e-6,
    opts: Optional[Opts | NestedOpts] = None,
):
    """Type-2 NUFFT: uniform Fourier modes to nonuniform points.

    ``c[j] = sum_k f[k] exp(iflag * i * k . x[j])``

    ``source`` has shape ``(..., *n_modes)``; each point array has shape
    ``(..., n_points)``.
    """
    _validate_ndim(points)
    iflag, eps = _validate_params(iflag, eps)
    return _backend.nufft2(
        source,
        *points,
        iflag=iflag,
        eps=eps,
        opts=_select_opts(opts, 2),
    )


def nufft3(
    source,
    *points,
    iflag: int = -1,
    eps: float = 1e-6,
    opts: Optional[Opts | NestedOpts] = None,
):
    """Type-3 NUFFT: nonuniform points to nonuniform target frequencies.

    The first half of ``points`` are source coordinates; the second half are
    target frequencies.  ``source`` has shape ``(..., n_source)`` and the
    result has shape ``(..., n_target)``.
    """
    ndim = _validate_ndim(points, type3=True)
    iflag, eps = _validate_params(iflag, eps)
    return _backend.nufft3(
        source,
        *points,
        iflag=iflag,
        eps=eps,
        opts=_select_opts(opts, 3),
    )
