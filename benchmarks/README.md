# Benchmarks

`benchmarks/bench_nufft.py` is the reproducible type-2 benchmark used for
Phase 3. It sweeps mode count (`K`), query points (`Q`), `ntrans`, and `eps`,
and can run the cuFINUFFT path, the NumPy direct-DFT path, or jax-finufft.

## Commands

CUDA / Warp:

```bash
PYTHONPATH=src python benchmarks/bench_nufft.py --backend warp --reps 20
```

NumPy direct DFT:

```bash
PYTHONPATH=src python benchmarks/bench_nufft.py --backend reference --reps 5
```

jax-finufft (in an environment with JAX and `jax_finufft`):

```bash
PYTHONPATH=src python benchmarks/bench_nufft.py --backend jax --reps 5
```

The script prints one row per `(K, Q, ntrans, eps)`. `ms` is wall time per
call; `Gpair/s` is `K * Q * ntrans / time`. The Warp backend synchronizes
before and after the timed loop, not per call. The reference backend is CPU
NumPy and does not need Warp.

## Sample results

Hardware: NVIDIA RTX PRO 6000 Blackwell, CUDA 12.9, Warp 1.19.0,
FINUFFT 2.6.0, complex128, 2D type-2.

warp-finufft:

| K | Q | ntrans | eps | ms | Gpair/s |
|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 1 | 1e-6 | 0.108 | 0.61 |
| 256 | 1024 | 1 | 1e-6 | 0.099 | 2.64 |
| 256 | 1024 | 4 | 1e-6 | 0.154 | 6.83 |
| 1024 | 1024 | 1 | 1e-6 | 0.105 | 9.96 |
| 1024 | 4096 | 1 | 1e-6 | 0.097 | 43.1 |
| 1024 | 4096 | 4 | 1e-6 | 0.153 | 109.8 |

NumPy direct DFT on the same machine:

| K | Q | ntrans | ms |
|---:|---:|---:|---:|
| 256 | 256 | 1 | 3.34 |
| 256 | 1024 | 1 | 14.46 |
| 1024 | 1024 | 1 | 61.7 |
| 1024 | 4096 | 1 | 200.9 |

jax-finufft (same GPU, same inputs, Python dispatch included):

| K | Q | ntrans | ms |
|---:|---:|---:|---:|
| 256 | 256 | 1 | 2.82 |
| 1024 | 4096 | 1 | 2.80 |
| 1024 | 4096 | 4 | 2.96 |

The jax-finufft timings are flat at these sizes because JAX Python dispatch,
not the GPU kernel, dominates. Use larger `Q` or repeated calls without
per-call blocking when measuring the JAX kernel itself.

## Recommendation

- CPU: use the direct-DFT fallback for small/medium `KQ`; enable FINUFFT CPU
  when the transform is large enough to amortise plan/FFTW overhead.
- CUDA: use `warp_finufft` for normal application sizes. The cuFINUFFT path is
  already around 0.1 ms at `K=1024, Q=4096`, so it is launch-bound below that.
- For a GPU direct-sum kernel, expect it to win for very small `KQ` because
  the cuFINUFFT plan/launch overhead is comparable to the whole small
  transform. A reasonable starting threshold is
  `KQ < ~1e6` -> direct sum, `KQ > ~1e7` -> cuFINUFFT; measure the actual
  crossover in the target application before hard-coding it.
- These `KQ` thresholds are caller guidance. `warp_finufft` itself dispatches
  by array device, not by problem size.
- Do not call `makeplan` per transform. The plan cache is keyed by device,
  stream, shape, dtype, `eps`, and option set.
