"""Direct NumPy DFT used as the oracle and zero-dependency CPU fallback.

The normalisation and frequency convention match ``jax_finufft``.  This path is
intentionally O(K Q); it is exact and has no external dependencies, so it is
also the reference for the cuFINUFFT tests.
"""

from __future__ import annotations

import numpy as np

__all__ = ["frequencies", "nufft1", "nufft2", "nufft3"]


def frequencies(n: int, modeord: int = 0) -> np.ndarray:
    """Integer frequencies in the convention used by jax-finufft."""
    if modeord == 0:
        return np.arange(-(n // 2), (n + 1) // 2)
    if modeord == 1:
        f = np.empty(n, dtype=np.int64)
        f[: (n + 1) // 2] = np.arange(0, (n + 1) // 2)
        f[(n + 1) // 2 :] = np.arange(-(n // 2), 0)
        return f
    raise ValueError(f"Unsupported modeord: {modeord}")


def _outer_modes(points: list[np.ndarray], n_modes: tuple[int, ...],
                 modeord: int) -> np.ndarray:
    """Phase array with shape ``points[0].shape[:-1] + n_modes + (n_points,)``."""
    phases = []
    ndim = len(n_modes)
    for d, n in enumerate(n_modes):
        lead = points[d].shape[:-1]
        shape = [1] * (len(lead) + ndim + 1)
        shape[len(lead) + d] = n
        k = frequencies(n, modeord).reshape(shape)
        p = points[d].reshape(lead + (1,) * ndim + (points[d].shape[-1],))
        phases.append(k * p)
    return sum(phases)


def nufft1(output_shape, source, *points, iflag=1, modeord=0):
    output_shape = tuple(int(n) for n in np.atleast_1d(output_shape))
    source = np.asarray(source)
    points = [np.asarray(x) for x in points]
    phases = _outer_modes(points, output_shape, modeord)
    src = source.reshape(
        source.shape[:-1] + (1,) * len(output_shape) + (source.shape[-1],)
    )
    return np.sum(src * np.exp(1j * iflag * phases), axis=-1)


def nufft2(source, *points, iflag=-1, modeord=0):
    source = np.asarray(source)
    points = [np.asarray(x) for x in points]
    n_modes = source.shape[-len(points):]
    phases = _outer_modes(points, tuple(int(n) for n in n_modes), modeord)
    axes = tuple(range(source.ndim - len(points), source.ndim))
    return np.sum(source[..., None] * np.exp(1j * iflag * phases), axis=axes)


def nufft3(source, *points, iflag=-1):
    ndim = len(points) // 2
    source = np.asarray(source)
    x = [np.asarray(p) for p in points[:ndim]]
    s = [np.asarray(p) for p in points[ndim:]]
    phases = sum(s[d][..., None, :] * x[d][..., :, None] for d in range(ndim))
    return np.sum(source[..., :, None] * np.exp(1j * iflag * phases), axis=-2)
