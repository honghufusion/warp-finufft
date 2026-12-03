"""Options for the cuFINUFFT backend.

The option set mirrors :mod:`jax_finufft.options` so that callers can port an
existing JAX configuration without renaming fields.  Only the CUDA-relevant
fields are forwarded to cuFINUFFT; CPU-only fields are kept for interface
compatibility and are ignored by the CUDA backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Union


class DebugLevel(IntEnum):
    Silent = 0
    Verbose = 1
    Noisy = 2


class GpuDebugLevel(IntEnum):
    Silent = 0
    Verbose = 1


class FftwFlags(IntEnum):
    """CPU-only FINUFFT flags, kept for jax-finufft compatibility."""

    Estimate = 64
    Measure = 0
    Patient = 32
    Exhaustive = 8
    WisdomOnly = 2048


class SpreadSort(IntEnum):
    NoSort = 0
    Sort = 1
    Heuristic = 2


class SpreadThread(IntEnum):
    Auto = 0
    Sequential = 1
    Parallel = 2


class GpuMethod(IntEnum):
    """cuFINUFFT spread/interp method.

    Values follow ``cufinufft_opts.gpu_method``.
    """

    Auto = 0
    Driven = 1
    Shared = 2
    OutputDriven = 3


@dataclass(frozen=True)
class Opts:
    """cuFINUFFT options, named as in :class:`jax_finufft.options.Opts`."""

    # --- shared / CPU-compatible fields ---
    modeord: int = 0
    debug: int = DebugLevel.Silent
    spread_debug: int = DebugLevel.Silent
    showwarn: bool = False
    nthreads: int = 0
    fftw: int = FftwFlags.Estimate
    spread_sort: int = SpreadSort.Heuristic
    spread_kerevalmeth: bool = True
    spread_kerpad: bool = True
    upsampfac: float = 0.0
    spread_thread: int = SpreadThread.Auto
    maxbatchsize: int = 0
    spread_nthr_atomic: int = -1
    spread_max_sp_size: int = 0

    # --- cuFINUFFT fields ---
    gpu_upsampfac: float = 2.0
    gpu_method: int = GpuMethod.Auto
    gpu_sort: bool = True
    gpu_binsizex: int = 0
    gpu_binsizey: int = 0
    gpu_binsizez: int = 0
    gpu_obinsizex: int = 0
    gpu_obinsizey: int = 0
    gpu_obinsizez: int = 0
    gpu_maxsubprobsize: int = 1024
    gpu_kerevalmeth: bool = True
    gpu_spreadinterponly: bool = False
    gpu_maxbatchsize: int = 0
    gpu_debug: int = GpuDebugLevel.Silent

    def to_cufinufft_opts(self) -> dict[str, object]:
        """Return the subset of options understood by cuFINUFFT 2.6.

        The result is a plain dictionary so the Python layer can pass it to a
        future nanobind binding without importing a compiled module here.
        """
        return {
            "modeord": int(self.modeord),
            "upsampfac": float(self.gpu_upsampfac),
            "gpu_method": int(self.gpu_method),
            "gpu_sort": int(self.gpu_sort),
            "gpu_kerevalmeth": int(self.gpu_kerevalmeth),
            "gpu_maxbatchsize": int(self.gpu_maxbatchsize),
            "debug": int(self.gpu_debug),
        }


@dataclass(frozen=True)
class NestedOpts:
    """Per-transform options, matching jax-finufft's nested option layout."""

    type1: Optional[Opts] = None
    type2: Optional[Opts] = None
    type3: Optional[Opts] = None

    forward: Optional[Opts] = None
    backward: Optional[Union[Opts, "NestedOpts"]] = None


def unpack_opts(
    opts: Optional[Union[Opts, NestedOpts]],
    finufft_type: int,
    forward: bool = True,
) -> Optional[Opts]:
    """Select the :class:`Opts` for one transform direction."""
    if opts is None or isinstance(opts, Opts):
        return opts
    if forward:
        if opts.forward is not None:
            return opts.forward
        return {1: opts.type1, 2: opts.type2, 3: opts.type3}[finufft_type]
    if isinstance(opts.backward, NestedOpts):
        return unpack_opts(opts.backward, finufft_type, forward=True)
    return opts.backward
