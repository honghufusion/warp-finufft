"""Reproducible NUFFT benchmarks for warp-finufft.

Examples:

    # GPU cuFINUFFT, default sweep
    PYTHONPATH=src python benchmarks/bench_nufft.py --backend warp

    # NumPy direct-DFT baseline
    PYTHONPATH=src python benchmarks/bench_nufft.py --backend reference

    # jax-finufft, in an environment that has jax + jax_finufft
    PYTHONPATH=src python benchmarks/bench_nufft.py --backend jax

The sweep is type-2, 2D.  ``ntrans`` is exercised by giving the source a
leading batch axis and sharing the point array, which is the cuFINUFFT batch
path.  Timings include output allocation unless a backend caches it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from warp_finufft import _reference  # noqa: E402

CASES = [
    # (modes, n_points, ntrans)
    ((16, 16), 256, 1),
    ((16, 16), 1024, 1),
    ((16, 16), 1024, 4),
    ((32, 32), 1024, 1),
    ((32, 32), 4096, 1),
    ((32, 32), 4096, 4),
]
EPS_VALUES = (1e-6, 1e-9)


def _make_case(modes, n_points, ntrans, seed=123):
    rng = np.random.default_rng(seed)
    lead = (ntrans,) if ntrans > 1 else ()
    source = rng.normal(size=lead + modes) + 1j * rng.normal(size=lead + modes)
    points = [
        rng.uniform(0.0, 2.0 * np.pi, size=n_points) for _ in range(2)
    ]
    return source, points


def _time(fn, reps, sync):
    for _ in range(2):
        fn()
    sync()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - start) / reps


def _run_reference(source, points, eps, reps):
    del eps
    return _time(
        lambda: _reference.nufft2(source, *points, iflag=-1),
        reps,
        lambda: None,
    )


def _run_warp(source, points, eps, reps, device):
    import warp as wp
    import warp_finufft as wf

    interleaved = np.ascontiguousarray(
        np.stack((source.real, source.imag), axis=-1)
    )
    src = wp.array(interleaved, dtype=wp.vec2d, device=device)
    xs = [wp.array(p, dtype=wp.float64, device=device) for p in points]

    def call():
        return wf.nufft2(src, *xs, eps=eps)

    return _time(call, reps, lambda: wp.synchronize())


def _run_jax(source, points, eps, reps):
    import jax
    import jax.numpy as jnp
    import jax_finufft as jf

    jax.config.update("jax_enable_x64", True)
    src = jnp.asarray(source)
    xs = [jnp.asarray(p) for p in points]
    call = jax.jit(lambda: jf.nufft2(src, *xs, eps=eps, iflag=-1))

    def timed():
        call().block_until_ready()

    return _time(timed, reps, lambda: None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("warp", "reference", "jax"),
                        default="warp")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    print(
        f"backend={args.backend} reps={args.reps} "
        f"device={args.device if args.backend == 'warp' else 'n/a'}"
    )
    print("type=2 dim=2 dtype=complex128")
    print("K\tQ\tB\teps\tms\tGpair/s")
    for modes, n_points, ntrans in CASES:
        source, points = _make_case(modes, n_points, ntrans)
        k_total = int(np.prod(modes))
        for eps in EPS_VALUES:
            reps = args.reps if args.backend != "reference" else max(2, args.reps // 3)
            if args.backend == "warp":
                seconds = _run_warp(source, points, eps, reps, args.device)
            elif args.backend == "jax":
                seconds = _run_jax(source, points, eps, reps)
            else:
                seconds = _run_reference(source, points, eps, reps)
            ms = seconds * 1e3
            gpair = k_total * n_points * ntrans / seconds / 1e9
            print(
                f"{k_total}\t{n_points}\t{ntrans}\t{eps:g}\t"
                f"{ms:.4f}\t{gpair:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
