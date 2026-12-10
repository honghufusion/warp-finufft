"""Native backend dispatch for :mod:`warp_finufft`.

The package can ship two independent extension modules in the same wheel:

* ``_warp_finufft_cuda`` -- cuFINUFFT / CUDA backend
* ``_warp_finufft_cpu``  -- FINUFFT CPU backend

Each module is optional at import time.  CUDA arrays use cuFINUFFT when the
CUDA module is available; CPU arrays use FINUFFT when the CPU module is
available; otherwise the direct-DFT reference is used.  Batch and broadcast
metadata is computed without materialising arrays; pointer offsets are passed
to the native plan.
"""

from __future__ import annotations

import ctypes
import os
import threading
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _reference, shapes
from .options import Opts


def _package_library_dirs(module_name: str) -> list[Path]:
    """Return the directories that may contain a package's shared libraries.

    The ``nvidia-*-cu12`` wheels ship implicit namespace packages: there is
    no ``__init__.py``, so ``find_spec(...).origin`` is ``None`` and the
    package directory has to come from ``submodule_search_locations``.
    """
    try:
        spec = find_spec(module_name)
    except (ImportError, ValueError):
        return []
    if spec is None:
        return []
    roots: list[Path] = []
    if spec.origin:
        roots.append(Path(spec.origin).resolve().parent)
    for location in spec.submodule_search_locations or ():
        root = Path(location).resolve()
        if root not in roots:
            roots.append(root)
    return roots


def _preload_cuda_runtime() -> None:
    """Load CUDA runtime libraries from ``nvidia`` pip packages if present.

    The CUDA extension is linked against ``libcudart.so.12`` and
    ``libcufft.so.11``.  Those libraries are not bundled in the wheel; they can
    come from a system CUDA installation or from the optional ``cuda12`` extra.
    Preloading them with ``RTLD_GLOBAL`` makes the second module importable
    without requiring the user to set ``LD_LIBRARY_PATH``.
    """
    if os.name != "posix":
        return
    candidates = (
        ("nvidia.cuda_runtime", ("libcudart.so.12",)),
        ("nvidia.cufft", ("libcufft.so.11",)),
    )
    for module_name, libraries in candidates:
        for root in _package_library_dirs(module_name):
            for library in libraries:
                for library_dir in ("lib", "lib64"):
                    library_path = root / library_dir / library
                    if not library_path.exists():
                        continue
                    try:
                        ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        # The system may already provide the library, or the
                        # driver may be missing.  Let the normal import below
                        # report the error.
                        pass


_cuda_native = None
_cuda_native_import_error: ImportError | None = None
_cpu_native = None
_cpu_native_import_error: ImportError | None = None

_preload_cuda_runtime()

try:  # pragma: no cover - depends on the build
    _cuda_native = import_module(f"{__package__}._warp_finufft_cuda")
except ImportError as exc:  # pragma: no cover - depends on the build
    _cuda_native_import_error = exc

try:  # pragma: no cover - depends on the build
    _cpu_native = import_module(f"{__package__}._warp_finufft_cpu")
except ImportError as exc:  # pragma: no cover - depends on the build
    _cpu_native_import_error = exc

# ``_native`` is a lightweight view over whichever extension modules loaded.
# It keeps the historical ``_backend._native.Plan`` / ``CpuPlan`` access path
# working while the underlying modules remain independent.
_native = SimpleNamespace()
if _cuda_native is not None:
    _native.Plan = _cuda_native.Plan
    _native.cufinufft_version = _cuda_native.cufinufft_version
if _cpu_native is not None:
    _native.CpuPlan = _cpu_native.CpuPlan


def _merged_backend_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": "warp_finufft",
        "native": _cuda_native is not None or _cpu_native is not None,
        "cuda": False,
        "cpu": False,
        "cuda_module": _cuda_native is not None,
        "cpu_module": _cpu_native is not None,
    }
    if _cuda_native is not None:
        cuda_info = dict(_cuda_native.backend_info())
        cuda_info.pop("name", None)
        cuda_info.pop("backend", None)
        info.update(cuda_info)
    if _cpu_native is not None:
        cpu_info = dict(_cpu_native.backend_info())
        cpu_info.pop("name", None)
        cpu_info.pop("backend", None)
        info.update(cpu_info)
    if _cuda_native is None and _cuda_native_import_error is not None:
        info["cuda_error"] = str(_cuda_native_import_error)
    if _cpu_native is None and _cpu_native_import_error is not None:
        info["cpu_error"] = str(_cpu_native_import_error)
    if not info["native"]:
        info["error"] = (
            "no native extension modules loaded; "
            f"cuda_error={info.get('cuda_error', 'missing')!r}, "
            f"cpu_error={info.get('cpu_error', 'missing')!r}"
        )
    return info


_native.backend_info = _merged_backend_info
_native_import_error = (
    _cuda_native_import_error or _cpu_native_import_error
)

# The key includes stream/device because cuFINUFFT binds both at makeplan.
_PLANS: dict[tuple[Any, ...], Any] = {}
_PLAN_LOCK = threading.RLock()
_CPU_PLANS: dict[tuple[Any, ...], Any] = {}
_MAX_PLANS = 64
# Keep Warp Stream objects alive as long as any cached Plan may reference them;
# a destroyed Stream would make Plan::~Plan synchronize an invalid handle.
_STREAMS: dict[int, Any] = {}
_PROCESS_PID = os.getpid()


def native_available() -> bool:
    return _cuda_native is not None or _cpu_native is not None


def _check_process():
    global _PROCESS_PID
    pid = os.getpid()
    if pid == _PROCESS_PID:
        return
    if _PLANS or _CPU_PLANS:
        raise RuntimeError(
            "warp_finufft plan cache was inherited across fork. "
            "Native CUDA plans are not fork-safe; use multiprocessing 'spawn' "
            "or clear the cache before forking."
        )
    _PROCESS_PID = pid


def clear_plan_cache():
    """Drop all cached CUDA/CPU plans; destructors release the native plans."""
    with _PLAN_LOCK:
        _PLANS.clear()
        _CPU_PLANS.clear()
        _STREAMS.clear()


def _store_plan(cache, key, plan):
    if len(cache) >= _MAX_PLANS:
        oldest = next(iter(cache))
        del cache[oldest]
    cache[key] = plan


def backend_info() -> dict[str, Any]:
    return dict(_native.backend_info())


def _warp():
    try:
        import warp as wp
    except ImportError as exc:  # pragma: no cover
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


def _check_arrays(source, points, targets, opts):
    _require_warp_array("source", source)
    for i, point in enumerate(points + targets):
        _require_warp_array(f"points[{i}]", point)

    wp = _warp()
    if source.dtype not in (wp.vec2d, wp.vec2f):
        raise TypeError("source dtype must be wp.vec2d or wp.vec2f")
    single = source.dtype is wp.vec2f
    point_dtype = wp.float32 if single else wp.float64
    arrays = (source,) + points + targets
    for i, point in enumerate(points + targets):
        if point.dtype is not point_dtype:
            raise TypeError(
                f"points[{i}] dtype must be {point_dtype.__name__} for source "
                f"dtype {source.dtype.__name__}"
            )
    if any(not array.is_contiguous for array in arrays):
        raise ValueError("all arrays must be contiguous")
    aliases = {array.device.alias for array in arrays}
    if len(aliases) != 1:
        raise ValueError("source, points, and targets must be on the same device")
    return single


def _broadcast_numpy(raw, target_shape, extra):
    lead = raw.shape[:-extra] if extra else raw.shape
    pad = (1,) * (len(target_shape) - len(lead))
    extra_shape = raw.shape[-extra:] if extra else ()
    raw = raw.reshape(pad + lead + extra_shape)
    return np.broadcast_to(raw, target_shape + extra_shape)


def _run_reference(nufft_type, idx, source, points, targets, iflag, opts):
    src = _broadcast_numpy(
        _complex_from_warp(source), idx.target_shape, len(idx.source_extra)
    )
    pts = [_broadcast_numpy(p.numpy(), idx.target_shape, 1) for p in points]
    tgt = [_broadcast_numpy(t.numpy(), idx.target_shape, 1) for t in targets]
    if nufft_type == 1:
        out = _reference.nufft1(
            idx.output_extra, src, *pts,
            iflag=iflag, modeord=int(opts.modeord),
        )
    elif nufft_type == 2:
        out = _reference.nufft2(
            src, *pts, iflag=iflag, modeord=int(opts.modeord)
        )
    else:
        out = _reference.nufft3(src, *pts, *tgt, iflag=iflag)
    return _complex_to_warp(out, source.dtype, source.device)


def _plan_key(nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts, device, stream):
    return (
        int(nufft_type),
        int(dim),
        tuple(n_modes),
        int(ntrans),
        int(iflag),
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


def _get_plan(
    nufft_type,
    dim,
    n_modes,
    ntrans,
    iflag,
    eps,
    single,
    opts,
    device,
    stream,
    *,
    allow_create=True,
):
    key = _plan_key(
        nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts, device, stream
    )
    with _PLAN_LOCK:
        plan = _PLANS.get(key)
        if plan is not None:
            return plan
        if not allow_create:
            raise RuntimeError(
                "cuFINUFFT plan is not cached for this stream/shape. "
                "Run one non-captured call before CUDA graph capture; "
                "makeplan is not capture-safe."
            )
        if _cuda_native is None:
            raise ImportError(
                "The CUDA warp_finufft extension is not available. "
                "Build the package with WARP_FINUFFT_USE_CUDA=ON, or install "
                "a CUDA wheel."
            ) from _cuda_native_import_error
        native_modes = tuple(n_modes) if nufft_type == 3 else tuple(reversed(n_modes))
        plan = _native.Plan(
            int(nufft_type),
            int(dim),
            list(native_modes),
            int(iflag),
            int(ntrans),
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
        _store_plan(_PLANS, key, plan)
        return plan


def _can_use_ntrans(idx, out_view, i_in, nufft_type):
    if idx.size_bcast <= 1:
        return False
    if idx.bcast_axes != (len(idx.target_shape) - 1,):
        return False
    itemsize = 2 * int(np.dtype(np.float64).itemsize)
    if idx.source.dtype.__name__.endswith("f"):
        itemsize = 2 * int(np.dtype(np.float32).itemsize)
    source_step = idx.source_ptr(i_in, 1) - idx.source_ptr(i_in, 0)
    output_step = idx.output_ptr(out_view, i_in, 1) - idx.output_ptr(out_view, i_in, 0)
    source_block = int(np.prod(idx.source_extra, dtype=np.int64)) * itemsize
    output_block = int(np.prod(idx.output_extra, dtype=np.int64)) * itemsize
    if source_step not in (0, source_block) or output_step != output_block:
        return False
    if source_step == 0:
        return False
    if nufft_type == 3:
        target_block = idx.n_target * itemsize
        for dim in range(len(idx.targets)):
            step = idx.target_ptr(dim, i_in, 1) - idx.target_ptr(dim, i_in, 0)
            if step not in (0, target_block):
                return False
            if step == 0:
                return False
    return True


def _output_n_modes(nufft_type, idx, source, dim):
    if nufft_type == 1:
        return idx.output_extra
    if nufft_type == 2:
        return tuple(int(n) for n in source.shape[-dim:])
    return (idx.n_target,)


def _execute_plan_loop(nufft_type, idx, source, points, targets, out, n_modes, get_plan):
    out_view = shapes.ArrayView.from_warp(out)
    dim = len(points)

    def setpts(plan, i_in, i_trans):
        pts = tuple(reversed([idx.point_ptr(d, i_in) for d in range(dim)]))
        if nufft_type == 3:
            tgt = tuple(
                reversed([idx.target_ptr(d, i_in, i_trans) for d in range(dim)])
            )
            n_k = idx.n_target
        else:
            tgt = (0, 0, 0)
            n_k = 0
        plan.setpts(
            int(pts[0] if len(pts) > 0 else 0),
            int(pts[1] if len(pts) > 1 else 0),
            int(pts[2] if len(pts) > 2 else 0),
            int(idx.n_points),
            int(tgt[0] if len(tgt) > 0 else 0),
            int(tgt[1] if len(tgt) > 1 else 0),
            int(tgt[2] if len(tgt) > 2 else 0),
            int(n_k),
        )

    def execute(plan, i_in, i_trans):
        src = idx.source_ptr(i_in, i_trans)
        dst = idx.output_ptr(out_view, i_in, i_trans)
        if nufft_type == 2:
            plan.execute(int(dst), int(src))
        else:
            plan.execute(int(src), int(dst))

    for i_in in range(idx.size_in):
        if _can_use_ntrans(idx, out_view, i_in, nufft_type):
            plan = get_plan(idx.size_bcast)
            setpts(plan, i_in, 0)
            execute(plan, i_in, 0)
            continue
        for i_trans in range(idx.size_bcast):
            plan = get_plan(1)
            setpts(plan, i_in, i_trans)
            execute(plan, i_in, i_trans)
    return out


def _run_native(nufft_type, idx, source, points, targets, iflag, eps, opts, single):
    wp = _warp()
    out = wp.empty(
        idx.expected_output_shape, dtype=source.dtype, device=source.device
    )
    dim = len(points)
    n_modes = _output_n_modes(nufft_type, idx, source, dim)
    stream = wp.get_stream(source.device)
    if stream is None:
        raise RuntimeError("Warp did not return a CUDA stream for the device")
    capturing = bool(stream.is_capturing)
    stream_ptr = int(stream.cuda_stream) if stream.cuda_stream is not None else 0
    _STREAMS[stream_ptr] = stream

    def get_plan(ntrans):
        return _get_plan(
            nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts,
            source.device, stream_ptr, allow_create=not capturing,
        )

    return _execute_plan_loop(
        nufft_type, idx, source, points, targets, out, n_modes, get_plan
    )


def _cpu_plan_key(nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts):
    return (
        int(nufft_type),
        int(dim),
        tuple(n_modes),
        int(ntrans),
        int(iflag),
        float(eps),
        bool(single),
        int(opts.modeord),
        float(opts.upsampfac),
        int(opts.nthreads),
        int(opts.fftw),
        int(opts.spread_sort),
        int(opts.spread_kerevalmeth),
        int(opts.spread_kerpad),
        int(opts.spread_thread),
        int(opts.maxbatchsize),
        int(opts.debug),
    )


def _get_cpu_plan(nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts):
    key = _cpu_plan_key(
        nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts
    )
    with _PLAN_LOCK:
        plan = _CPU_PLANS.get(key)
        if plan is not None:
            return plan
        if _cpu_native is None:
            raise ImportError(
                "FINUFFT CPU backend is not available in this build."
            ) from _cpu_native_import_error
        native_modes = tuple(n_modes) if nufft_type == 3 else tuple(reversed(n_modes))
        plan = _native.CpuPlan(
            int(nufft_type),
            int(dim),
            list(native_modes),
            int(iflag),
            int(ntrans),
            float(eps),
            bool(single),
            int(opts.modeord),
            float(opts.upsampfac),
            int(opts.nthreads),
            int(opts.fftw),
            int(opts.spread_sort),
            int(opts.spread_kerevalmeth),
            int(opts.spread_kerpad),
            int(opts.spread_thread),
            int(opts.maxbatchsize),
            int(opts.debug),
        )
        _store_plan(_CPU_PLANS, key, plan)
        return plan


def _run_cpu_native(nufft_type, idx, source, points, targets, iflag, eps, opts, single):
    wp = _warp()
    out = wp.empty(
        idx.expected_output_shape, dtype=source.dtype, device=source.device
    )
    dim = len(points)
    n_modes = _output_n_modes(nufft_type, idx, source, dim)

    def get_plan(ntrans):
        return _get_cpu_plan(
            nufft_type, dim, n_modes, ntrans, iflag, eps, single, opts
        )

    return _execute_plan_loop(
        nufft_type, idx, source, points, targets, out, n_modes, get_plan
    )

def _dispatch(nufft_type, output_shape, source, points, targets, iflag, eps, opts):
    _check_process()
    opts = opts or Opts()
    _check_arrays(source, points, targets, opts)
    idx = shapes.broadcast_and_flatten_inputs(
        nufft_type, output_shape, source, *points, *targets
    )
    if idx.n_points == 0 or int(np.prod(idx.expected_output_shape, dtype=np.int64)) == 0:
        wp = _warp()
        return wp.zeros(
            idx.expected_output_shape, dtype=source.dtype, device=source.device
        )
    if nufft_type in (1, 3) and int(source.shape[-1]) == 0:
        wp = _warp()
        return wp.zeros(
            idx.expected_output_shape, dtype=source.dtype, device=source.device
        )
    info = backend_info()
    single = source.dtype is _warp().vec2f
    if info.get("cuda") and source.device.is_cuda:
        return _run_native(
            nufft_type, idx, source, points, targets, iflag, eps, opts, single
        )
    if info.get("cpu") and source.device.is_cpu:
        return _run_cpu_native(
            nufft_type, idx, source, points, targets, iflag, eps, opts, single
        )
    return _run_reference(nufft_type, idx, source, points, targets, iflag, opts)


def nufft1(output_shape, source, *points, iflag, eps, opts):
    return _dispatch(1, output_shape, source, points, (), iflag, eps, opts)


def nufft2(source, *points, iflag, eps, opts):
    return _dispatch(2, None, source, points, (), iflag, eps, opts)


def nufft3(source, *points, iflag, eps, opts):
    ndim = len(points) // 2
    return _dispatch(
        3, None, source, points[:ndim], points[ndim:], iflag, eps, opts
    )
