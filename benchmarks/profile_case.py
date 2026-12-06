#!/usr/bin/env python3
"""Profile the per-stage pipeline of one provider for one benchmark case.

The unified result JSON stores only a single ``median_ms`` per case, so the
"why is warp fastest" breakdown has to be measured directly.  This script runs
one provider (in the environment that provides it), mirrors that provider's
real code path, and times each pipeline stage separately.  Every stage time is
the median over several steady-state calls; the one-time setup cost
(cuFINUFFT makeplan or XLA JIT compile) is measured and reported on its own,
not folded into the per-call total.

Stages are tagged with a ``color`` role so the flow diagram can colour them
consistently:

* ``setup``    one-time plan build / JIT compile (hatched)
* ``dispatch`` host launch / Python / setpts / enqueue
* ``compute``  the transform itself (NUFFT or direct-DFT kernel)
* ``datamove`` data preparation or movement (phase buffer, upload, fetch)

Run once per provider in the matching environment; each run merges that
provider's record into a single per-case file ``results/profile_<case>.json``
(one entry per provider), which is exactly the input ``benchmarks/plot_flow.py``
needs for one flow figure.

Examples (cmp_t2_2d_4k, all five providers)::

    python benchmarks/profile_case.py --provider numpy-cpu
    JAX_PLATFORMS=cpu python benchmarks/profile_case.py --provider jax-cpu
    CUDA_VISIBLE_DEVICES=5 python benchmarks/profile_case.py --provider jax-gpu
    python benchmarks/profile_case.py --provider warp-cpu
    CUDA_VISIBLE_DEVICES=5 python benchmarks/profile_case.py --provider warp-gpu
    python benchmarks/plot_flow.py --case cmp_t2_2d_4k
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib.cases import select_cases  # noqa: E402
from benchlib.inputs import make_inputs, interleaved  # noqa: E402


def _med(values):
    return float(statistics.median(values))


def profile_numpy(case, inputs, reps, warmup):
    from warp_finufft import _reference

    source = inputs.source
    points = [np.asarray(p) for p in inputs.points]
    n_modes = tuple(int(n) for n in source.shape[-len(points):])
    iflag = -1
    axes = tuple(range(source.ndim - len(points), source.ndim))

    def phase_build():
        return _reference._outer_modes(points, n_modes, 0)

    def dft(phases):
        return np.sum(source[..., None] * np.exp(1j * iflag * phases), axis=axes)

    for _ in range(warmup):
        dft(phase_build())
    pt, dt = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        phases = phase_build()
        t1 = time.perf_counter()
        dft(phases)
        t2 = time.perf_counter()
        pt.append((t1 - t0) * 1e3)
        dt.append((t2 - t1) * 1e3)
    return {
        "setup_ms": 0.0,
        "setup_label": "none (no plan, no compiler)",
        "stages": [
            {"label": "build phase buffer", "ms": _med(pt), "color": "datamove",
             "note": "Kx*Ky*Q floats"},
            {"label": "direct DFT  exp + sum", "ms": _med(dt), "color": "compute",
             "note": "O(K*Q)"},
        ],
    }


def profile_jax(case, inputs, plat, reps, warmup, nthreads=1):
    if plat == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import jax_finufft as jf
    from jax_finufft.options import Opts

    jax.config.update("jax_enable_x64", True)
    source = jnp.asarray(inputs.source)
    points = [jnp.asarray(p) for p in inputs.points]
    # nthreads only affects the CPU path (GPU ignores it); use nthreads=1 to
    # match warp-cpu for a fair CPU comparison.
    opts = Opts(nthreads=nthreads) if plat == "cpu" else Opts()
    raw = (lambda: jf.nufft2(source, *points, iflag=-1, eps=case.eps,
                             opts=opts))  # noqa: E731
    call = jax.jit(raw)

    t0 = time.perf_counter()
    first = call()
    first.block_until_ready()
    t1 = time.perf_counter()
    first_total = (t1 - t0) * 1e3

    for _ in range(warmup):
        call().block_until_ready()
    host, dev, fetch = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = call()
        t1 = time.perf_counter()
        res.block_until_ready()
        t2 = time.perf_counter()
        np.asarray(res)
        t3 = time.perf_counter()
        host.append((t1 - t0) * 1e3)
        dev.append((t2 - t1) * 1e3)
        fetch.append((t3 - t2) * 1e3)
    warm_total = _med(host) + _med(dev) + _med(fetch)
    if plat == "cpu":
        stages = [
            {"label": "XLA dispatch + CPU NUFFT", "ms": _med(host), "color": "compute",
             "note": "CPU is synchronous inside call()"},
            {"label": "result fetch", "ms": _med(fetch), "color": "datamove",
             "note": "CPU, near 0"},
        ]
    else:
        stages = [
            {"label": "XLA host dispatch", "ms": _med(host), "color": "dispatch",
             "note": "Python -> XLA -> launch"},
            {"label": "GPU NUFFT kernel", "ms": _med(dev), "color": "compute",
             "note": "block_until_ready"},
            {"label": "result fetch", "ms": _med(fetch), "color": "datamove",
             "note": "device -> host"},
        ]
    return {
        "setup_ms": max(0.0, first_total - warm_total),
        "setup_label": "XLA JIT compile (one-time)",
        "stages": stages,
    }


def profile_warp(case, inputs, plat, device, threads, reps, warmup):
    import warp as wp
    import warp_finufft as wf
    from warp_finufft import clear_plan_cache
    from warp_finufft.options import Opts

    if plat == "gpu":
        dev = f"cuda:{device}"
        sync = lambda: wp.synchronize()  # noqa: E731
        opts = Opts()
    else:
        dev = "cpu"
        sync = lambda: None  # noqa: E731
        opts = Opts(nthreads=threads)
    src = wp.array(interleaved(inputs.source), dtype=wp.vec2d, device=dev)
    pts = [wp.array(np.asarray(p, dtype=inputs_point_dtype(case)), dtype=wp.float64,
                    device=dev) for p in inputs.points]

    clear_plan_cache()
    t0 = time.perf_counter()
    wf.nufft2(src, *pts, iflag=-1, eps=case.eps, opts=opts)
    sync()
    t1 = time.perf_counter()
    first_total = (t1 - t0) * 1e3

    for _ in range(warmup):
        wf.nufft2(src, *pts, iflag=-1, eps=case.eps, opts=opts)
        sync()
    host, devt, fetch = [], [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = wf.nufft2(src, *pts, iflag=-1, eps=case.eps, opts=opts)
        t1 = time.perf_counter()
        sync()
        t2 = time.perf_counter()
        out.numpy()
        t3 = time.perf_counter()
        host.append((t1 - t0) * 1e3)
        devt.append((t2 - t1) * 1e3)
        fetch.append((t3 - t2) * 1e3)
    warm_total = _med(host) + _med(devt) + _med(fetch)
    if plat == "cpu":
        stages = [
            {"label": "host dispatch + CPU NUFFT", "ms": _med(host), "color": "compute",
             "note": "FINUFFT CPU (sync inside call)"},
            {"label": "result fetch", "ms": _med(fetch), "color": "datamove",
             "note": "CPU copy, near 0"},
        ]
    else:
        stages = [
            {"label": "host dispatch + setpts + enqueue", "ms": _med(host),
             "color": "dispatch", "note": "cached plan, pointer setpts"},
            {"label": "GPU NUFFT kernel", "ms": _med(devt), "color": "compute",
             "note": "wp.synchronize"},
            {"label": "result fetch", "ms": _med(fetch), "color": "datamove",
             "note": "device -> host"},
        ]
    return {
        "setup_ms": max(0.0, first_total - warm_total),
        "setup_label": "cuFINUFFT / FINUFFT makeplan (one-time, cached)",
        "stages": stages,
    }


def inputs_point_dtype(case):
    return "float32" if case.dtype == "single" else "float64"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", required=True,
                        choices=["numpy-cpu", "jax-cpu", "jax-gpu",
                                 "warp-cpu", "warp-gpu"])
    parser.add_argument("--case", default="cmp_t2_2d_4k",
                        help="benchmark case id (default: cmp_t2_2d_4k)")
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", type=int, default=5)
    parser.add_argument("--jax-nthreads", type=int, default=1,
                        help="FINUFFT CPU nthreads for the jax-cpu profile; "
                             "default 1 to match warp-cpu (fair CPU comparison)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output file (default: results/profile_<case>.json, "
                             "merged across providers)")
    args = parser.parse_args()

    case = select_cases("compare", [args.case])[0]
    inputs = make_inputs(case, seed=123)

    if args.provider == "numpy-cpu":
        res = profile_numpy(case, inputs, args.reps, args.warmup)
    elif args.provider == "jax-cpu":
        res = profile_jax(case, inputs, "cpu", args.reps, args.warmup,
                          args.jax_nthreads)
    elif args.provider == "jax-gpu":
        res = profile_jax(case, inputs, "gpu", args.reps, args.warmup,
                          args.jax_nthreads)
    elif args.provider == "warp-cpu":
        # run_warp_cpu.py uses WarpProvider("cpu", threads=1); nthreads=0
        # (Auto) is pathological at this size on this host.
        res = profile_warp(case, inputs, "cpu", args.device, 1, args.reps, args.warmup)
    elif args.provider == "warp-gpu":
        res = profile_warp(case, inputs, "gpu", args.device, 0, args.reps, args.warmup)

    record = {
        "setup_ms": res["setup_ms"],
        "setup_label": res["setup_label"],
        "stages": res["stages"],
        "total_ms": sum(s["ms"] for s in res["stages"]),
    }
    if args.provider == "jax-cpu":
        record["nthreads"] = args.jax_nthreads

    path = args.out or Path(__file__).resolve().parent / "results" / (
        f"profile_{args.case}.json")
    data = merge_profile(path, case, args.provider, record)
    print(f"{args.provider} {args.case}: total "
          f"{data['providers'][args.provider]['total_ms']:.4g} ms")
    print(f"results: {path}  (providers: {', '.join(sorted(data['providers']))})",
          file=sys.stderr)
    return 0


def merge_profile(path: Path, case, provider: str, record: dict) -> dict:
    """Merge one provider's record into the per-case profile file (locked)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            data = json.loads(path.read_text())
        else:
            data = {
                "schema_version": 1,
                "case": case.case_id,
                "workload": {"type": case.nufft_type, "dim": case.dim,
                             "k": case.k, "q": case.n_points,
                             "ntrans": case.ntrans, "dtype": case.dtype},
                "n_pair_ops": case.k * case.n_points * case.ntrans,
                "n_nufft_ops": (case.k + case.n_points) * case.ntrans,
                "providers": {},
            }
        data["providers"][provider] = record
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                   dir=path.parent)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, path)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
        fcntl.flock(lk, fcntl.LOCK_UN)
    return data


if __name__ == "__main__":
    raise SystemExit(main())
