"""Direct NumPy DFT used as a correctness oracle in tests.

This is intentionally O(K Q): it is slow, but it has no spreading kernel and
no eps-dependent approximation, so it fixes the meaning of ``iflag`` and
``modeord`` independently of cuFINUFFT.
"""

from __future__ import annotations

import numpy as np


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
    for d, n in enumerate(n_modes):
        k = frequencies(n, modeord).reshape((1,) * len(points[d].shape[:-1]) + (n, 1))
        phases.append(k * points[d][..., None, :])
    total = sum(phases)
    return total


def nufft1(output_shape, source, *points, iflag=1, modeord=0):
    output_shape = tuple(int(n) for n in np.atleast_1d(output_shape))
    source = np.asarray(source)
    points = [np.asarray(x) for x in points]
    phases = _outer_modes(points, output_shape, modeord)
    return np.sum(source[..., None, :] * np.exp(1j * iflag * phases), axis=-1)


def nufft2(source, *points, iflag=-1, modeord=0):
    source = np.asarray(source)
    points = [np.asarray(x) for x in points]
    n_modes = source.shape[-len(points):]
    phases = _outer_modes(points, tuple(int(n) for n in n_modes), modeord)
    # (..., *modes, n_points) x (..., *modes, 1) -> (..., n_points)
    return np.sum(source[..., None] * np.exp(1j * iflag * phases), axis=tuple(
        range(source.ndim - len(points), source.ndim)))


def nufft3(source, *points, iflag=-1):
    ndim = len(points) // 2
    source = np.asarray(source)
    x = [np.asarray(p) for p in points[:ndim]]
    s = [np.asarray(p) for p in points[ndim:]]
    phases = sum(s[d][..., None, :] * x[d][..., :, None] for d in range(ndim))
    return np.sum(source[..., None, :] * np.exp(1j * iflag * phases), axis=-1)
