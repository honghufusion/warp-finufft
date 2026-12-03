"""Native backend dispatch for :mod:`warp_finufft`.

The compiled module is optional at import time.  Keeping the import lazy lets
``import warp_finufft`` succeed in a source checkout that has not been built
yet, and gives a useful error when a numerical call is attempted.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

try:  # pragma: no cover - depends on the build
    _native = import_module(f"{__package__}._warp_finufft")
except ImportError as exc:  # pragma: no cover - depends on the build
    _native = None
    _native_import_error: ImportError | None = exc
else:
    _native_import_error = None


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


def _call(name: str, *args: Any, **kwargs: Any) -> Any:
    if _native is None:
        raise ImportError(
            "The compiled warp_finufft extension is not available. "
            "Build the package with 'pip install -e .' and make sure CUDA is "
            "discoverable by CMake."
        ) from _native_import_error

    fn = getattr(_native, name, None)
    if fn is None:
        raise NotImplementedError(
            f"warp_finufft.{name} is not implemented in this build. "
            "See docs/TASKS.md for the current phase."
        )
    return fn(*args, **kwargs)


def nufft1(output_shape, source, *points, iflag, eps, opts):
    return _call("nufft1", output_shape, source, *points,
                 iflag=iflag, eps=eps, opts=opts)


def nufft2(source, *points, iflag, eps, opts):
    return _call("nufft2", source, *points, iflag=iflag, eps=eps, opts=opts)


def nufft3(source, *points, iflag, eps, opts):
    return _call("nufft3", source, *points, iflag=iflag, eps=eps, opts=opts)
