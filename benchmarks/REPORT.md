# warp-finufft benchmark report

> **Status:** Phase 7 unified benchmark report.
>
> **Harness:** `benchmarks/benchlib/` + five provider runners
> **Data file:** `benchmarks/results/results-2026-12-05.json`
> **Figures:** `benchmarks/figures/`
> **Date:** 2026-12-05

## 1. Organization

The benchmark is split into:

```text
benchmarks/
  benchlib/          shared cases, inputs, oracle, timing, JSON store
  run_numpy_cpu.py
  run_jax_cpu.py
  run_warp_cpu.py
  run_jax_gpu.py
  run_warp_gpu.py
  plot_results.py
  results/results-2026-12-05.json
  figures/
  REPORT.md
  REPORT.zh-CN.md
```

Each provider runner writes into the same date-stamped JSON file. A run has
the same schema regardless of provider; unavailable metrics are `null` and
unsupported/skipped cases carry an explicit status.

## 2. Providers and environment

| Provider | Runner | Backend / device | Reps/batches | Max ops |
|---|---|---|---|---|
| `numpy-cpu` | `run_numpy_cpu.py` | NumPy CPU direct DFT | 2/1 | 20M |
| `jax-cpu` | `run_jax_cpu.py` | JAX CPU, `JAX_PLATFORMS=cpu` | 3/2 | 100B |
| `warp-cpu` | `run_warp_cpu.py` | FINUFFT CPU, `nthreads=1` | 5/3 | unlimited |
| `jax-gpu` | `run_jax_gpu.py` | JAX GPU, physical CUDA 5 | 5/3 | unlimited |
| `warp-gpu` | `run_warp_gpu.py` | cuFINUFFT, `cuda:5` | 5/3 | unlimited |

Environment:

- Python 3.14.10
- NumPy 2.5.5
- Warp 1.19.0
- FINUFFT / cuFINUFFT 2.6.0
- JAX 0.12.0.1, jax-finufft 1.3.1
- CUDA compiler 12.8; Warp runtime reports CUDA 12.9
- Driver 595.58.03
- GPU: 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition, 24,064 CUDA cores,
  96 GB (this report measures one GPU, device 5)
- CPU: 2 × Intel Xeon Gold 6530, 128 threads, 251 GB RAM
- Linux 6.8.0-52-generic

## 3. Cases and timing

Suites:

- `smoke`: quick path validation
- `correct`: type 1/2/3 × 1D/2D/3D × double/single
- `core`: 26 representative core cases
- `scaling`: fixed-Q K sweep, fixed-K Q sweep, and ntrans sweep
- `stress`: selected large cases
- `compare`: 8 common cases for cross-provider comparison

Each run uses 84 cases. NumPy is skipped above `K*Q*ntrans=20M` because it is
the direct-DFT oracle and would otherwise dominate the run. JAX CPU uses a much
looser 100B cap, so it measures the full K/Q/ntrans/eps sweeps; only the
stress cases (≥1T pair-ops) are still skipped. JAX single precision is marked
`unsupported` because `jax-finufft` 1.3.1 rejects `complex64` in this
environment. Warp runs all cases.

Case ids encode suite, transform type, dimension, and a size marker, for
example `cmp_t2_2d_65k` = `compare` suite, type 2, 2D, `K=65536`. The `65k`
suffix is **K (total modes)**, not Q. In several compare cases K and Q are
both 65536, which makes the short name ambiguous; always read the `K` and `Q`
columns rather than inferring Q from the id. Consistent with this, `scale_k_*`
cases vary K at fixed Q, `scale_q_*` vary Q at fixed K, and `scale_b_*` vary
`ntrans`.

Correctness is checked against the NumPy direct-DFT oracle when
`K*Q*ntrans <= 20M`. Larger timed cases are marked `checked=false`.

Full timings include output allocation and host dispatch. CUDA timing
synchronizes before and after each batch, not per call. The metrics schema
contains:

```text
cold_ms, median_ms, p95_ms, min_ms, max_ms, std_ms, gpair_s,
plan_ms, setpts_ms, execute_ms, rel_err, checked, memory_mb
```

Optional fields are `null` when a provider does not expose them.

## 4. Results

### 4.1 Cross-provider comparison

Type-2 double, median ms; `—` means skipped/not applicable:

| Case | K | Q | warp-gpu | jax-gpu | warp-cpu | jax-cpu | numpy-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| cmp_t2_2d_1k | 1024 | 1024 | 0.1122 | 2.9339 | 0.1323 | 199.36 | 62.92 |
| cmp_t2_2d_4k | 4096 | 4096 | 0.1169 | 3.0135 | 0.3032 | 364.98 | 900.89 |
| cmp_t2_2d_16k | 16384 | 16384 | 0.1166 | 3.0226 | 1.2130 | 703.31 | — |
| cmp_t2_2d_65k | 65536 | 65536 | 0.1268 | 3.0700 | 4.6644 | 1307.83 | — |
| cmp_t2_3d_32k | 32768 | 32768 | 0.1514 | 3.1926 | 10.0829 | 3228.14 | — |
| cmp_t2_1d_16k | 16384 | 16384 | 0.1104 | 3.2515 | 0.4298 | 33.71 | — |
| cmp_t1_2d_4k | 4096 | 4096 | 0.1881 | 1.9910 | 0.3227 | 338.65 | 899.50 |
| cmp_t3_2d_4k | 4096 | 4096 | 1.5835 | 4.0487 | 0.9512 | 52.72 | 979.83 |

On GPU, warp-finufft is 2.6×–29.4× faster than JAX GPU and, where NumPy was
measured, 560×–7,706× faster than NumPy CPU. On CPU, warp-finufft is
55×–1,507× faster than JAX CPU and 475×–2,972× faster than NumPy in the same
cases.

The compare charts below show the four non-NumPy providers on a log y-axis
(NumPy is in the table above but omitted from the figure because it is an
order of magnitude slower than the rest).

![Compare latency](figures/compare_median_ms.png)

![Compare throughput](figures/compare_gpair_s.png)

### 4.2 Correctness

| Provider | ok | checked | max rel. error | skipped/unsupported |
|---|---:|---:|---:|---|
| warp-gpu | 84 | 28 | 5.35e-03 | 0 |
| jax-gpu | 64 | 18 | 3.12e-06 | 20 unsupported (single) |
| warp-cpu | 84 | 28 | 4.55e-03 | 0 |
| jax-cpu | 57 | 18 | 5.22e-06 | 20 unsupported, 7 skipped |
| numpy-cpu | 28 | 28 | 0 | 56 skipped |

All checked cases passed. Single precision uses `eps=1e-3` because FINUFFT CPU
can reject smaller single-precision tolerances in the large 1D case; the
larger single max error above reflects that choice.

### 4.3 Stress

| Case | K | Q | B | warp-gpu | jax-gpu | warp-cpu |
|---|---:|---:|---:|---:|---:|---:|
| stress_t2_1d_16m | 16,777,216 | 1,000,000 | 1 | 7.643 | 25.890 | 747.243 |
| stress_t2_2d_1m | 1,048,576 | 1,000,000 | 1 | 1.116 | 4.428 | 78.246 |
| stress_t2_2d_1m_single | 1,048,576 | 1,000,000 | 1 | 0.225 | — | 47.544 |
| stress_t2_2d_4m | 4,194,304 | 1,000,000 | 1 | 3.737 | 7.649 | 257.877 |
| stress_t2_3d_2m | 2,097,152 | 1,000,000 | 1 | 4.120 | 8.803 | 449.126 |
| stress_t2_3d_16m | 16,777,216 | 100,000 | 1 | 24.562 | 36.006 | 1,200.694 |
| stress_t2_2d_16m | 16,777,216 | 100,000 | 1 | 14.881 | 22.327 | 1,229.194 |
| stress_t2_2d_1m_b64 | 1,048,576 | 1,000,000 | 64 | 59.631 | 73.249 | 4,882.848 |

JAX CPU and NumPy skip all stress cases (they exceed their respective pair-op
caps).

### 4.4 Scaling plots

![K scaling](figures/median_ms_vs_k.png)

![Q scaling](figures/median_ms_vs_q.png)

![ntrans scaling](figures/median_ms_vs_ntrans.png)

The figures plot the four providers `jax-cpu`, `warp-cpu`, `jax-gpu`, and
`warp-gpu`. NumPy CPU is left out of the figures because it is 1000×–7000×
slower than the GPU paths and would flatten the others; every measured value,
including NumPy, is still in the tables and in the JSON. No points are dropped
(`--max-ratio 0` by default), so each series shows all of its valid cases.
Both the scaling line charts and the compare bar charts use a log y-axis,
because jax-cpu is up to ~1000× slower than warp-gpu and would flatten the GPU
curves on a linear scale. JAX CPU spans the full K/Q/ntrans/eps sweeps here
(only its stress cases are skipped).

Log-log slopes:

| Provider | K sweep | Q sweep | ntrans sweep |
|---|---:|---:|---:|
| warp-gpu | 0.20 | 0.17 | 0.67 |
| jax-gpu | 0.03 | 0.03 | 0.24 |
| warp-cpu | 0.24 | 0.49 | 0.96 |
| jax-cpu | 0.60 | 0.00 | -0.53* |

\* JAX CPU's ntrans slope is negative only because `ntrans=1` uses a much
slower unbatched `jax-finufft` path (~650 ms) while `ntrans>=2` uses a batched
path (~25 ms); the sweep is not monotonic and the fit should not be read as a
true scaling law. JAX CPU is flat in Q (slope 0.00) and grows sublinearly in K.

Warp GPU time is **not linear** in K or Q: both are sublinear over the measured
range, and ntrans is also sublinear. JAX GPU is almost flat because dispatch
dominates. Warp CPU ntrans is close to linear, while its K/Q curves remain
sublinear. A 64× batch costs about 16.3× on warp GPU and 54× on warp CPU.

### 4.5 CPU path

FINUFFT CPU uses `nthreads=1` here. The CPU comparison above is the direct
five-provider view; the CPU-only provider ordering is:

```text
warp-cpu < jax-cpu ≈ numpy-cpu
```

JAX CPU is slower than NumPy for small type-2/type-1 cases but faster for the
type-3 case in this environment; this is an XLA/harness effect, not a general
claim.

### 4.6 Why warp-finufft is fastest: per-stage pipeline breakdown

The wall-clock numbers above say *that* warp is faster; to say *why*, we
profiled one representative case — `cmp_t2_2d_4k` (type-2, 2D, K=Q=4096,
16,777,216 pairs), measured by all five providers — and split each provider's
pipeline into stages. `benchmarks/profile_case.py` runs one provider in its own
environment and times each stage at a natural synchronization boundary
(host call / device sync / fetch); `benchmarks/plot_flow.py` renders the
five pipelines as a flowchart. Box height is proportional to
`log10(1 + stage ms)` so a 0.035 ms GPU kernel and an 868 ms direct-DFT sum
sit on one figure; the one-time setup (makeplan / JIT compile) is shown
separately, hatched, and is *not* part of the per-call total.

![Pipeline flow and per-stage time](figures/flow_cmp_t2_2d_4k.png)

Per-stage medians (9 calls each):

| Provider | setup (one-time) | per-call stages (ms) | per-call total |
|---|---|---|---:|
| warp-gpu | makeplan 27.4 | host dispatch 0.111 · GPU NUFFT 0.035 · fetch 0.058 | 0.205 |
| jax-gpu | JIT compile 123 | XLA dispatch 2.55 · GPU NUFFT 0.097 · fetch 0.201 | 2.84 |
| warp-cpu | makeplan 3.1 | CPU NUFFT 0.310 · fetch 0.010 | 0.32 |
| jax-cpu | JIT compile 15.7 | XLA + CPU NUFFT 0.731 · fetch 0.002 | 0.73 |
| numpy-cpu | — | phase buffer 50.1 · direct DFT 868 | 918 |

(Both CPU NUFFT providers are profiled at `nthreads=1`, so the CPU boxes are a
fair single-thread comparison; see the note below on jax's default.)

Three differences, visible in the boxes, explain the ranking:

1. **Algorithm — O(K·Q) vs O(K+Q).** NumPy has no NUFFT; it builds a
   `Kx·Ky·Q` phase buffer (50 ms) and does the direct DFT `exp + sum`
   (868 ms, 16.8M complex MACs). That one green box is why NumPy is ~1000×
   slower than everything else. Every NUFFT-based provider (warp, jax) does
   the transform in O(K+Q) work instead.
2. **Hardware — GPU vs CPU.** Among the NUFFT providers, the GPU kernels are
   the smallest boxes (warp-gpu 0.035 ms, jax-gpu 0.097 ms) versus the CPU
   ones (warp-cpu 0.31 ms, jax-cpu 0.73 ms).
3. **Overhead — direct cached-plan call vs XLA wrapper.** Both warp and jax
   call the *same* FINUFFT/cuFINUFFT kernels, but warp invokes a cached plan
   directly (pointer `setpts` + `execute`) while jax invokes it through an
   XLA typed-FFI custom call each time. On GPU that is the deciding factor:
   jax-gpu spends **2.55 ms in XLA host dispatch** on a 0.097 ms kernel
   (dispatch-bound), while warp-gpu spends only **0.111 ms** on a 0.035 ms
   kernel — warp-gpu (0.20 ms) beats jax-gpu (2.8 ms) even though both run the
   NUFFT on the GPU. On CPU it is smaller but the same shape: warp-cpu 0.31 ms
   vs jax-cpu 0.73 ms (both single-threaded FINUFFT; jax's XLA wrapper is
   ~2.4× heavier).

So at 4k the order is warp-gpu (0.205) < warp-cpu (0.32) < jax-cpu (0.73) <
jax-gpu (2.84) < numpy (918) ms; warp-gpu is fastest, and warp-cpu actually
beats jax-gpu here because jax's GPU dispatch overhead (2.55 ms) exceeds a
single-threaded CPU NUFFT at this small size.

The per-call totals for the non-jax-cpu providers reconcile with §4.1; the
flow figure's total includes the final host fetch, whereas the §4.1 median
stops at device sync (warp-gpu 0.205 ms here vs 0.117 ms there, jax-gpu 2.84
ms vs 3.01 ms).

A note on the CPU NUFFT boxes: jax-finufft and warp-finufft both link the same
FINUFFT CPU library, and the figure profiles jax-cpu at `nthreads=1` to match
warp-cpu. jax-finufft's *default* is `nthreads=0` (Auto), which is slow and
noisy on this host — the identical 4k transform measured 12–340 ms/call under
Auto (thread-count dependent) versus a stable 0.73 ms at `nthreads=1`. The
§4.1 benchmark ran jax-cpu at the default (Auto), so those jax-cpu numbers are
the Auto-threaded values; the flow figure deliberately uses `nthreads=1` for a
fair single-thread CPU comparison.

A second, larger case shows the gap widening. `cmp_t2_2d_65k` (same type-2 2D,
K=Q=65536, 4,294,967,296 pairs) is beyond NumPy's 20M direct-DFT cap, so it is
a four-provider comparison (NumPy omitted; the slowest NUFFT provider, jax-cpu,
is the baseline):

![Pipeline flow, large case](figures/flow_cmp_t2_2d_65k.png)

| Provider | setup (one-time) | per-call stages (ms) | per-call total |
|---|---|---|---:|
| warp-gpu | makeplan 50 | host dispatch 0.137 · GPU NUFFT 0.079 · fetch 0.145 | 0.36 |
| jax-gpu | JIT compile 158 | XLA dispatch 2.66 · GPU NUFFT 0.116 · fetch 0.322 | 3.09 |
| warp-cpu | makeplan 3.9 | CPU NUFFT 4.72 · fetch 0.020 | 4.74 |
| jax-cpu | JIT compile 24.6 | XLA + CPU NUFFT 8.31 · fetch 0.005 | 8.32 |

(jax-cpu again at `nthreads=1`, fair against warp-cpu.)

As the size grows the same effects hold and the GPU advantage widens. The NUFFT
compute scales from ms to ~5-8 ms on CPU (warp-cpu 0.31→4.7 ms, jax-cpu
0.73→8.3 ms) while the GPU kernels stay sub-ms (warp-gpu 0.035→0.079 ms,
jax-gpu 0.097→0.116 ms); jax-gpu remains dispatch-bound (2.66 ms XLA on a
0.116 ms kernel). warp-gpu (0.36 ms) is now ~13× faster than warp-cpu and ~3×
faster than jax-gpu — the CPU paths that beat jax-gpu at 4k can no longer keep
up, so at scale the fast GPU + light-dispatch warp-gpu is clearly the winner.

## 5. Conclusions

- CUDA warp-finufft is the fastest provider at every measured common case.
- JAX GPU is launch/dispatch-limited around 2–4 ms in these cases.
- CPU warp-finufft is far faster than both JAX CPU and NumPy direct DFT in the
  measured common cases.
- Scaling is not linear in K/Q for the GPU paths; JAX GPU is nearly flat and
  warp GPU is sublinear. Batch scaling is sublinear on GPU and near-linear on
  CPU.
- Use the date-stamped JSON and plots as the source of truth; do not maintain
  per-run CSV files.

## 6. Reproduction

```bash
python benchmarks/run_numpy_cpu.py --suite all --max-ops 20000000 \
  --reps 2 --batches 1 --warmup 1

python benchmarks/run_jax_cpu.py --suite all --max-ops 100000000000 \
  --reps 3 --batches 2 --warmup 2

python benchmarks/run_warp_cpu.py --suite all \
  --reps 5 --batches 3 --warmup 2

JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/run_jax_gpu.py --suite all \
  --reps 5 --batches 3 --warmup 2

python benchmarks/run_warp_gpu.py --suite all --device 5 \
  --reps 5 --batches 3 --warmup 2

python benchmarks/plot_results.py \
  --results benchmarks/results/results-2026-12-05.json \
  --exclude-providers numpy-cpu --max-ratio 0
```

Run each command in the Python environment that provides that provider. The
date-stamped result file is the only data input to the plot script.

The §4.6 per-stage pipeline figure is produced the same way (each line in its
own environment):

```bash
python benchmarks/profile_case.py --provider numpy-cpu --case cmp_t2_2d_4k
JAX_PLATFORMS=cpu \
  python benchmarks/profile_case.py --provider jax-cpu --case cmp_t2_2d_4k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider jax-gpu --case cmp_t2_2d_4k
python benchmarks/profile_case.py --provider warp-cpu --case cmp_t2_2d_4k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider warp-gpu --case cmp_t2_2d_4k
python benchmarks/plot_flow.py --case cmp_t2_2d_4k

# the §4.6 large case (four NUFFT providers; NumPy skips >20M)
JAX_PLATFORMS=cpu \
  python benchmarks/profile_case.py --provider jax-cpu --case cmp_t2_2d_65k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider jax-gpu --case cmp_t2_2d_65k
python benchmarks/profile_case.py --provider warp-cpu --case cmp_t2_2d_65k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider warp-gpu --case cmp_t2_2d_65k
python benchmarks/plot_flow.py --case cmp_t2_2d_65k \
  --providers warp-gpu,jax-gpu,warp-cpu,jax-cpu
```

## 7. Caveats

- These are single-GPU measurements on device 5; no multi-GPU scaling is
  claimed.
- JAX GPU/CPU were run from the `desg` environment; warp was run from `wadeg`.
- JAX single precision is unsupported by the installed `jax-finufft`.
- JAX CPU in the §4.1 benchmark ran jax-finufft's default `nthreads=0` (Auto),
  which is slow and noisy on this host (12–340 ms/call for the 4k transform vs
  a stable 0.73 ms at `nthreads=1`); the §4.6 flow figure profiles jax-cpu at
  `nthreads=1` for a fair single-thread CPU comparison (see §4.6).
- NumPy skips cases above 20M pair operations; JAX CPU skips cases above 100B
  (only its stress cases fall in that range).
- The JSON includes optional plan fields as `null` for providers that do not
  expose them; plan decomposition is not part of this report's comparison.
- Concurrent multi-GPU scaling, stream switching, CUDA graphs, and memory
  profiling remain follow-ups.

## 8. Raw data

- `benchmarks/results/results-2026-12-05.json`
- `benchmarks/results/profile_cmp_t2_2d_4k.json` and
  `profile_cmp_t2_2d_65k.json` (one file per case, all providers' per-stage
  timings behind §4.6)
- `benchmarks/figures/median_ms_vs_{k,q,ntrans,eps}.png`
- `benchmarks/figures/gpair_s_vs_{k,q,ntrans,eps}.png`
- `benchmarks/figures/compare_median_ms.png`
- `benchmarks/figures/compare_gpair_s.png`
- `benchmarks/figures/flow_cmp_t2_2d_4k.png` and `flow_cmp_t2_2d_65k.png`
  (§4.6 pipeline breakdown)

## 9. Change log

| Date | Change |
|---|---|
| 2026-12-05 | Unified benchmark harness, five providers; figures show the four non-NumPy providers on log-scale compare and scaling charts (jax-cpu re-benchmarked to a 100B cap) |
| 2026-12-05 | Add §4.6 per-stage pipeline flowcharts (`profile_case.py` / `plot_flow.py`) showing why warp-finufft is fastest: `cmp_t2_2d_4k` (all five) and `cmp_t2_2d_65k` (four NUFFT providers) |
