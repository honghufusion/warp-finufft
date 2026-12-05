"""Provider adapters: NumPy CPU, JAX CPU/GPU, and Warp CPU/GPU."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .cases import Case
from .inputs import Inputs, from_interleaved, interleaved
from .oracle import call_reference


@dataclass
class Prepared:
    fn: Callable[[], Any]
    sync: Callable[[], None]
    to_numpy: Callable[[Any], np.ndarray]
    cold: bool = False
    reset: Callable[[], None] | None = None


class Provider:
    name: str
    platform: str

    def environment(self) -> dict[str, Any]:
        raise NotImplementedError

    def supports(self, case: Case) -> bool:
        return True

    def prepare(self, case: Case, inputs: Inputs) -> Prepared:
        raise NotImplementedError


class NumpyProvider(Provider):
    name = "numpy-cpu"
    platform = "cpu"

    def environment(self) -> dict[str, Any]:
        return {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "software": {"numpy": np.__version__},
            "hardware": {"device": "cpu"},
        }

    def prepare(self, case: Case, inputs: Inputs) -> Prepared:
        return Prepared(
            fn=lambda: call_reference(case, inputs),
            sync=lambda: None,
            to_numpy=lambda value: np.asarray(value),
        )


class JaxProvider(Provider):
    def __init__(self, platform_name: str):
        self.platform = platform_name
        self.name = f"jax-{platform_name}"

    def environment(self) -> dict[str, Any]:
        import jax
        import jax_finufft
        return {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "software": {
                "numpy": np.__version__,
                "jax": jax.__version__,
                "jax_finufft": getattr(jax_finufft, "__version__", "unknown"),
            },
            "hardware": {
                "device": str(jax.devices()[0]) if jax.devices() else "unknown",
                "backend": jax.default_backend(),
            },
            "config": {
                "jax_platforms": os.environ.get("JAX_PLATFORMS"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        }

    def supports(self, case: Case) -> bool:
        # jax-finufft 1.3.1 in this environment rejects complex64.
        return case.dtype == "double"

    def prepare(self, case: Case, inputs: Inputs) -> Prepared:
        import jax
        import jax.numpy as jnp
        import jax_finufft as jf

        jax.config.update("jax_enable_x64", True)
        source = jnp.asarray(inputs.source)
        points = [jnp.asarray(p) for p in inputs.points]
        if case.nufft_type == 1:
            def raw():
                return jf.nufft1(case.n_modes, source, *points, iflag=1,
                                 eps=case.eps)
        elif case.nufft_type == 2:
            def raw():
                return jf.nufft2(source, *points, iflag=-1, eps=case.eps)
        else:
            targets = [jnp.asarray(t) for t in inputs.targets]
            def raw():
                return jf.nufft3(source, *points, *targets, iflag=-1,
                                 eps=case.eps)
        call = jax.jit(raw)

        def fn():
            return call().block_until_ready()

        return Prepared(fn=fn, sync=lambda: None,
                        to_numpy=lambda value: np.asarray(value))


class WarpProvider(Provider):
    def __init__(self, platform_name: str, device: int = 5, threads: int = 0):
        self.platform = platform_name
        self.name = f"warp-{platform_name}"
        self.device = device
        self.threads = threads

    def environment(self) -> dict[str, Any]:
        import warp as wp
        import warp_finufft as wf
        info = wf.backend_info()
        env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "software": {
                "numpy": np.__version__,
                "warp": wp.__version__,
                "warp_finufft": info,
            },
            "config": {"threads": self.threads},
        }
        if self.platform == "gpu":
            dev = wp.get_device(f"cuda:{self.device}")
            env["hardware"] = {
                "device": f"cuda:{self.device}",
                "name": dev.name,
                "ordinal": dev.ordinal,
            }
            env["config"]["device"] = self.device
        else:
            env["hardware"] = {"device": "cpu"}
        return env

    def supports(self, case: Case) -> bool:
        return True

    def prepare(self, case: Case, inputs: Inputs) -> Prepared:
        import warp as wp
        import warp_finufft as wf
        from warp_finufft import clear_plan_cache
        from warp_finufft.options import Opts

        if self.platform == "gpu":
            device = f"cuda:{self.device}"
            sync = lambda: wp.synchronize()
            opts = Opts()
        else:
            device = "cpu"
            sync = lambda: None
            opts = Opts(nthreads=self.threads)
        wp_dtype = wp.vec2f if case.dtype == "single" else wp.vec2d
        point_dtype = wp.float32 if case.dtype == "single" else wp.float64
        src = wp.array(interleaved(inputs.source), dtype=wp_dtype,
                       device=device)
        pts = [wp.array(np.asarray(p, dtype=case.point_dtype),
                        dtype=point_dtype, device=device)
               for p in inputs.points]
        tgt = [wp.array(np.asarray(t, dtype=case.point_dtype),
                        dtype=point_dtype, device=device)
               for t in inputs.targets]
        if case.nufft_type == 1:
            def fn():
                return wf.nufft1(case.n_modes, src, *pts, iflag=1,
                                 eps=case.eps, opts=opts)
        elif case.nufft_type == 2:
            def fn():
                return wf.nufft2(src, *pts, iflag=-1, eps=case.eps, opts=opts)
        else:
            def fn():
                return wf.nufft3(src, *pts, *tgt, iflag=-1, eps=case.eps,
                                 opts=opts)
        return Prepared(
            fn=fn, sync=sync,
            to_numpy=lambda value: from_interleaved(value.numpy()),
            cold=True, reset=clear_plan_cache,
        )
