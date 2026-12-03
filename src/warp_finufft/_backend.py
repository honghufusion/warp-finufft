"""Native backend dispatch for :mod:`warp_finufft`.

The compiled module is optional at import time.  Keeping the import lazy lets
``import warp_finufft`` succeed in a source checkout that has not been built
yet, and gives a useful error when a numerical call is attempted.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np

from . import _reference
from .options import Opts

try:  # pragma: no cover - depends on the build
    _native = import_module(f"{__package__}._warp_finufft")
except ImportError as exc:  # pragma: no cover - depends on the build
    _native = None
    _native_import_error: ImportError | None = exc
else:
    _native_import_error = None

# Plan cache.  The key includes the stream because cuFINUFFT 2.6 binds the
# stream at plan creation.  Plans are intentionally kept for the process
# lifetime in phase 1; a bounded cache is a phase 3 concern.
_PLANS: dict[tuple[Any, ...], Any] = {}


def native_available() -> bool:
    """Whether the compiled extension can be imported."""
    return _native is not None


def backend_info() -> dict[str, Any]:
    """Return build and device information from the native module."""
    if _native is None:
        return {
            "name": "warp_finufft",
            "native": False,
            "cuda": False,
            "cpu": False,
            "error": str(_native_import_error),
        }
    return dict(_native.backend_info())


def _warp():
    try:
        import warp as wp
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "warp_finufft requires warp-lang for array inputs. "
            "Install it with 'pip install warp-lang'."
        ) from exc
    return wp


def _is_warp_array(value: Any) -> bool:
    return all(hasattr(value, attr) for attr in ("ptr", "dtype", "device", "shape"))


def _require_warp_array(name: str, value: Any):
    if not _is_warp_array(value):
        raise TypeError(f"{name} must be a wp.array, got {type(value).__name__}")
    return value


def _complex_from_warp(array):
    raw = array.numpy()
    if raw.shape[-1] != 2:
        raise TypeError("complex wp.array must use vec2f or vec2d storage")
    return raw[..., 0] + 1j * raw[..., 1]


def _complex_to_warp(values: np.ndarray, dtype, device):
    wp = _warp()
    values = np.asarray(values)
    interleaved = np.ascontiguousarray(
        np.stack((values.real, values.imag), axis=-1)
    )
    return wp.array(interleaved, dtype=dtype, device=device)


def _reference_nufft2(source, points, iflag, eps, opts):
    # The reference is exact, so eps is intentionally unused.
    del eps
    wp = _warp()
    result = _reference.nufft2(
        _complex_from_warp(source),
        *[point.numpy() for point in points],
        iflag=iflag,
        modeord=int(opts.modeord),
    )
    return _complex_to_warp(result, source.dtype, source.device)


def _validate_nufft2(source, points, opts):
    _require_warp_array("source", source)
    for i, point in enumerate(points):
        _require_warp_array(f"points[{i}]", point)

    wp = _warp()
    if source.dtype not in (wp.vec2d, wp.vec2f):
        raise TypeError("source dtype must be wp.vec2d or wp.vec2f")
    single = source.dtype is wp.vec2f
    point_dtype = wp.float32 if single else wp.float64
    if any(point.dtype is not point_dtype for point in points):
        raise TypeError(
            f"point dtype must be {point_dtype.__name__} for source dtype "
            f"{source.dtype.__name__}"
        )

    ndim = len(points)
    if ndim not in (1, 2):
        raise NotImplementedError(
            "Phase 1 supports only 1D and 2D type-2 transforms"
        )
    if source.ndim != ndim:
        raise ValueError(
            "Phase 1 supports unbatched source with one mode axis per dimension"
        )

    n_modes = tuple(int(n) for n in source.shape)
    n_points = int(points[0].shape[0])
    if any(point.ndim != 1 or int(point.shape[0]) != n_points for point in points):
        raise ValueError("all point arrays must have shape (n_points,)")
    if any(int(n) <= 0 for n in n_modes):
        raise ValueError("source mode dimensions must be positive")

    device_aliases = [source.device.alias, *(point.device.alias for point in points)]
    if len(set(device_aliases)) != 1:
        raise ValueError("source and points must be on the same device")
    if not source.is_contiguous or any(not point.is_contiguous for point in points):
        raise ValueError("source and points must be contiguous")

    return n_modes, n_points, single


def _plan_key(n_modes, iflag, eps, single, opts, device, stream):
    return (
        n_modes,
        iflag,
        eps,
        single,
        int(opts.modeord),
        float(opts.gpu_upsampfac),
        int(opts.gpu_method),
        int(opts.gpu_sort),
        int(opts.gpu_kerevalmeth),
        int(opts.gpu_maxbatchsize),
        int(opts.gpu_debug),
        int(device.ordinal),
        int(stream),
    )


def _get_plan(n_modes, iflag, eps, single, opts, device, stream):
    key = _plan_key(n_modes, iflag, eps, single, opts, device, stream)
    plan = _PLANS.get(key)
    if plan is None:
        if _native is None:
            raise ImportError(
                "The compiled warp_finufft extension is not available. "
                "Build the package with 'pip install -e .' and make sure CUDA "
                "is discoverable by CMake."
            ) from _native_import_error
        plan = _native.Plan(
            2,
            len(n_modes),
            list(reversed(n_modes)),
            int(iflag),
            1,
            float(eps),
            bool(single),
            int(opts.modeord),
            float(opts.gpu_upsampfac),
            int(opts.gpu_method),
            int(opts.gpu_sort),
            int(opts.gpu_kerevalmeth),
            int(opts.gpu_maxbatchsize),
            int(opts.gpu_debug),
            int(device.ordinal),
            int(stream),
        )
        _PLANS[key] = plan
    return plan


def nufft1(output_shape, source, *points, iflag, eps, opts):
    raise NotImplementedError(
        "nufft1 is scheduled for phase 2; see docs/TASKS.md"
    )


def nufft2(source, *points, iflag, eps, opts):
    opts = opts or Opts()
    n_modes, n_points, single = _validate_nufft2(source, points, opts)
    wp = _warp()

    info = backend_info()
    if not info.get("cuda") or not source.device.is_cuda:
        return _reference_nufft2(source, points, iflag, eps, opts)

    stream = wp.get_stream(source.device)
    if stream is None:
        raise RuntimeError("Warp did not return a CUDA stream for the device")

    plan = _get_plan(
        n_modes, iflag, eps, single, opts, source.device, stream.cuda_stream
    )
    out = wp.empty(n_points, dtype=source.dtype, device=source.device)
    # cuFINUFFT uses Fortran order: reverse the point axes as well as n_modes.
    native_points = tuple(reversed(points))
    plan.setpts(
        int(native_points[0].ptr),
        int(native_points[1].ptr) if len(native_points) > 1 else 0,
        int(n_points),
    )
    plan.execute(int(out.ptr), int(source.ptr))
    return out


def nufft3(source, *points, iflag, eps, opts):
    raise NotImplementedError(
        "nufft3 is scheduled for phase 2; see docs/TASKS.md"
    )
