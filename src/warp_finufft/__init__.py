"""Warp bindings for the Flatiron Institute NUFFT library.

The public API mirrors :mod:`jax_finufft`::

    nufft1(output_shape, source, *points, iflag=1,  eps=1e-6, opts=None)
    nufft2(source, *points,               iflag=-1, eps=1e-6, opts=None)
    nufft3(source, *points,               iflag=-1, eps=1e-6, opts=None)

Complex arrays are represented by interleaved ``wp.vec2f`` / ``wp.vec2d``
values.  See ``docs/DESIGN.md`` for the array and stream contract.
"""

from __future__ import annotations

from ._backend import backend_info, clear_plan_cache, native_available

try:
    from ._version import __version__
except ImportError:  # pragma: no cover - pre-build source checkout
    __version__ = "0.0.0"
from .autodiff import jvp1, jvp2, jvp3, vjp1, vjp2, vjp3
from .ops import nufft1, nufft2, nufft3
from .options import (
    DebugLevel,
    FftwFlags,
    GpuDebugLevel,
    GpuMethod,
    NestedOpts,
    Opts,
    SpreadSort,
    SpreadThread,
    unpack_opts,
)

__all__ = [
    "__version__",
    "backend_info",
    "clear_plan_cache",
    "native_available",
    "nufft1",
    "nufft2",
    "nufft3",
    "jvp1",
    "jvp2",
    "jvp3",
    "vjp1",
    "vjp2",
    "vjp3",
    "Opts",
    "NestedOpts",
    "DebugLevel",
    "GpuDebugLevel",
    "FftwFlags",
    "SpreadSort",
    "SpreadThread",
    "GpuMethod",
    "unpack_opts",
]
