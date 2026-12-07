# warp-finufft design

## 1. Scope

`warp-finufft` is a **Warp binding for cuFINUFFT**, not a reimplementation of
the NUFFT algorithm.

```text
user code
  └── warp_finufft.nufft1/2/3          Python API, aligned with jax-finufft
        └── warp_finufft._backend      native / fallback dispatch
              ├── _warp_finufft_cuda   optional nanobind CUDA extension
              │     └── cufinufft      FINUFFT 2.6.0 CUDA backend
              │           ├── spread / interp CUDA kernels
              │           └── cuFFT (oversampled FFT)
              └── _warp_finufft_cpu    optional nanobind CPU extension
                    └── finufft        FINUFFT 2.6.0 CPU backend (FFTW or DUCC0)
```

Design principles:

1. **Do not rewrite the algorithm.** Spreading, deconvolution, and type-3 stay
   in cuFINUFFT.
2. **Match jax-finufft.** Function names, argument order, defaults, and `Opts`
   fields should stay as close as practical.
3. **CUDA first.** The default build binds cuFINUFFT only. FINUFFT CPU is an
   optional backend; when it is absent, CPU uses a direct DFT fallback.
4. **Do not hide lifetime.** Plan, stream, and device ownership are documented.
5. **Value path and explicit AD.** `wp.Tape` cannot cross an external call;
   provide explicit rules instead of pretending it can.

Chinese version: [`DESIGN.zh-CN.md`](DESIGN.zh-CN.md).

---

## 2. Public API

`jax_finufft` 1.3.1 exposes exactly three public functions:

```python
nufft1(output_shape, source, *points, iflag=1,  eps=1e-6, opts=None)
nufft2(source, *points,               iflag=-1, eps=1e-6, opts=None)
nufft3(source, *points,               iflag=-1, eps=1e-6, opts=None)
```

The mathematical definitions (same as jax-finufft):

| Type | Inputs | Output |
|---|---|---|
| type-1 | nonuniform points `x_j`, coefficients `c_j` | uniform modes `f_k = Σ_j c_j exp(iflag·i·k·x_j)` |
| type-2 | uniform modes `f_k`, nonuniform points `x_j` | point values `c_j = Σ_k f_k exp(iflag·i·k·x_j)` |
| type-3 | source points `x_j`, coefficients `c_j`, target frequencies `s_k` | `f_k = Σ_j c_j exp(iflag·i·s_k·x_j)` |

### 2.1 Differences from jax-finufft

| Item | jax-finufft | warp-finufft |
|---|---|---|
| arrays | `jax.Array` | `wp.array` |
| complex | `complex64/128` | `wp.vec2f/vec2d` (interleaved real/imag) |
| execution | JAX primitive / JIT | Python entry + CUDA launch |
| batch | flatten in `shapes.py` | same rule, implemented in `shapes.py` |
| AD | `custom_jvp` + transpose | explicit `jvp*`/`vjp*`; source-coefficient VJPs (point VJPs not implemented) |
| stream | XLA platform stream | `wp.get_stream()` |
| CPU | FINUFFT CPU | FINUFFT CPU (optional) or direct DFT fallback |

`wp.vec2d` stores `(real, imag)` interleaved, matching `cuDoubleComplex`, so the
native layer can pass `wp.array.ptr` directly to cuFINUFFT without a copy.

### 2.2 `Opts`

`warp_finufft.options.Opts` keeps the jax-finufft field names and defaults. The
CUDA backend reads only:

```text
modeord, gpu_upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
gpu_maxbatchsize, gpu_debug
```

The plan also receives `gpu_device_id` and `gpu_stream` as explicit native-plan
arguments; they are not `Opts` fields.

CPU-only fields (`nthreads`, `fftw`, `spread_*`) are retained for interface
compatibility and ignored on the CUDA path.

Note: cuFINUFFT 2.6 reports a default `upsampfac` of 0 (auto), whereas
jax-finufft's `Opts.gpu_upsampfac` default is 2.0. `warp-finufft` keeps the
jax-finufft default for portability; the native plan receives 2.0 unless the
caller overrides it.

---

## 3. Native layer

### 3.1 Files

```text
csrc/
├── bindings.cpp             nanobind module: backend_info, Plan, CpuPlan
├── plan.*                   CUDA Plan: type 1/2/3, ntrans
├── cpu_plan.*               FINUFFT CPU Plan
├── cufinufft_wrapper.*      CUDA typed plan helpers
└── finufft_wrapper.*        CPU typed FINUFFT helpers
```

`cufinufft_wrapper` follows the jax-finufft file of the same name. It does two
things:

1. Dispatch `float` / `double` to `cufinufftf_*` / `cufinufft_*`.
2. Reinterpret `std::complex<T>*` as `cuFloatComplex*` / `cuDoubleComplex*`.

### 3.2 Plan lifetime

```text
PlanCache.get(key)
  ├── hit:  plan.setpts(points)
  └── miss:
        makeplan(type, dim, n_modes, iflag, ntrans, eps, opts)
        setpts(points)
  execute(plan, source, out)
```

The cache key must include:

```text
(type, dim, n_modes, n_transforms, iflag, eps, dtype,
 modeord, gpu_upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
 gpu_maxbatchsize, gpu_debug, device_id, stream)
```

Reasons:

- `n_modes`, `eps`, `iflag`, and `modeord` are fixed at `makeplan`.
- In cuFINUFFT 2.6.0, `gpu_stream` is read from `opts` only at `makeplan`;
  there is no `cufinufft_setstream`.
- `gpu_device_id` also fixes the plan's device.

### 3.3 `setpts` and moving points

Moving query points change every iteration, but `n_modes`, `eps`, and
`dtype` do not. Therefore:

- cache plans by `(shape, eps, ...)`;
- call only `setpts` + `execute` per iteration;
- benchmark `setpts` separately, since it may sort/allocate internally;
- never put `makeplan` on the per-call hot path.

The Python cache is protected by a re-entrant lock.  Plans are keyed by device
and stream as well as shape/dtype/options, so `cuda:0` and `cuda:1` never share
a plan.  A plan is not safe for simultaneous execution from two threads; the
cache itself is thread-safe.

### 3.4 Stream and CUDA graph

Warp side:

```python
stream = wp.get_stream(device)
# Pass stream.cuda_stream (and the device ordinal) to the native plan.
# Python `Opts` has no gpu_stream field.
```

Notes:

- If the caller uses `wp.ScopedStream` or switches streams, an old plan's
  `gpu_stream` no longer matches. Rebuild the plan or include the stream in the
  cache key.
- `makeplan` may allocate and call Thrust; do not put it inside CUDA graph
  capture.  The Python layer detects `stream.is_capturing` and raises if the
  required plan is not cached.
- `setpts` / `execute` **are** capturable in the tested CUDA 12.9 setup, once
  the plan has been warmed outside capture.  The test captures a type-2 call,
  replays the graph, and compares against the oracle.
- If a future cuFINUFFT build is not capture-safe, the documented fallback is
  a normal non-captured call; the plan cache and stream key remain unchanged.

### 3.5 Error handling

The cuFINUFFT C API returns `FINUFFT_ERR_*` integers. The native layer must:

- check `makeplan` / `setpts` / `execute` return values;
- translate them to `std::runtime_error` or a custom exception;
- `destroy` any plan created on the failing path;
- never place a half-initialized plan in the cache.

### 3.6 Hardening

- **Bounded caches.**  Both CUDA and CPU plan caches hold at most 64 entries;
  the oldest entry is dropped on overflow.  `clear_plan_cache()` releases all
  cached plans explicitly.
- **Stream lifetime.**  Cached CUDA plans may reference a stream from a scoped
  stream.  The Python cache retains the `wp.Stream` object so the native
  `cudaStreamSynchronize` in the plan destructor never sees a freed handle.
- **3D double.**  When `gpu_method == 0` (auto), 3D double plans use
  `gpu_method = 1` (nonuniform-points driven, non-shared-memory), matching
  jax-finufft's fallback.
- **Non-finite points.**  They are not prevalidated on device; NaN propagates
  through the transform.  Callers that require finite input should validate
  before the call.
- **Fork.**  CUDA plans are not fork-safe.  A process that inherits a
  non-empty plan cache gets a clear `RuntimeError`; use `spawn` or clear the
  cache before forking.

---

## 4. Array and dtype contract

### 4.1 Complex values

Warp has no scalar complex type. Contract:

| Precision | Complex dtype | Point dtype | cuFINUFFT |
|---|---|---|---|
| single | `wp.vec2f` | `wp.float32` | `cufinufftf_*` |
| double | `wp.vec2d` | `wp.float64` | `cufinufft_*` |

Python entry points check:

- `source.dtype` is `wp.vec2f` or `wp.vec2d`
- every `points[i].dtype` matches the source precision
- all arrays are on the same device
- memory is contiguous (`wp.array` is contiguous by default; slices need an
  explicit stride check)

### 4.2 Shape and broadcasting

All three transform types support 1D/2D/3D and leading batch dimensions.  The
leading shape is the broadcast of the source leading shape and all point
leading shapes:

```text
output_shape = broadcast(source leading shape, all point leading shapes)
               + transform extra axes
```

The extra axes are output modes for type 1, nonuniform points for type 2, and
target frequencies for type 3.  Axes where every point array is singleton or
missing are the `ntrans` axes; points are shared across those transforms.  The
source array is not transposed.

`shapes.broadcast_and_flatten_inputs` records byte strides and computes pointer
offsets, so broadcasting does not materialise a copy.  When the source/output/
target transform blocks are contiguous, one plan with `ntrans > 1` is used;
otherwise the Python layer loops over transform blocks with `ntrans = 1`.
Non-contiguous arrays are rejected rather than silently copied.

### 4.3 `modeord`

`jax_finufft` defaults to `modeord=0` (CMCL order: `-n//2` through
`(n-1)//2`) and supports `modeord=1` (FFT order: 0..n//2-1, then negative
frequencies). cuFINUFFT uses the same convention in
`cufinufft_opts.modeord`. This is pinned by the type-1/type-2 tests, including
the 2D case.

### 4.4 Fortran order

cuFINUFFT treats the mode array as Fortran-order (first dimension fastest).
For 2D, the Python layer reverses both the point arrays and `n_modes` before
calling the native plan; the source array itself is not transposed. This
matches jax-finufft's `lowering.py` and is covered by the 2D parity tests.

### 4.5 Explicit autodiff

`wp.Tape` records Warp kernel launches only; it does not see the external
cuFINUFFT call.  `warp_finufft.autodiff` therefore provides explicit rules:

- `jvp1`, `jvp2`, `jvp3` for source, point, and (type 3) target tangents;
- `vjp1`, `vjp2`, `vjp3` for the source-coefficient cotangent.

The JVP uses the same terms as jax-finufft: the tangent transform plus
`i * iflag * frequency` weighted transforms for each point/target direction.
The VJP maps type 2 -> type 1 and type 1 -> type 2 (and swaps source/target
points for type 3), matching jax-finufft's `transpose` and its bilinear
complex-adjoint convention.

Point-coordinate VJPs are not implemented.  This matches jax-finufft, whose
transpose returns `None` for points, and keeps the source-coefficient path
usable without a scatter/reduction kernel.  Elementwise tangent preparation
(frequency/point weighting) currently uses NumPy for clarity; the transform
terms themselves run through the native NUFFT.  A caller can keep its existing
dense/analytic transpose until a point VJP is needed.

---

## 5. Testing strategy

### 5.1 Reference implementation

`tests/reference_dft.py` uses a NumPy direct sum:

```python
f_k = sum_j c_j * exp(1j * iflag * (k @ x_j))
```

It is slow but has no spreading approximation. It is the oracle for cuFINUFFT.

### 5.2 Comparison layers

1. `warp_finufft` vs. NumPy direct DFT
2. `warp_finufft` vs. `jax_finufft` (same input, `iflag/eps/modeord`)
3. single vs. double precision (tolerance by dtype)
4. boundaries: `n_j=1`, `n_modes=1`, non-integer points, negative coordinates,
   extreme `eps`

### 5.3 Performance tests

Keep them in `benchmarks/`, separate from unit tests. Record:

- `K` (modes), `Q` (points), `ntrans`
- `eps`
- plan cache hit/miss
- separate `setpts` and `execute` timings
- comparison with direct-sum and `jax_finufft`

---

## 6. Build and dependencies

### 6.1 Dependencies

- `warp-lang >= 1.17`
- `numpy >= 1.24`
- CUDA toolkit (12.x; CUDA 13 to be verified)
- CMake ≥ 3.24
- nanobind ≥ 2.9
- scikit-build-core ≥ 0.11
- optional CPU backend: FFTW3 (double + single) and OpenMP; `FINUFFT_USE_DUCC0`
  can replace FFTW3

### 6.2 FINUFFT

`vendor/finufft` is a git submodule pinned to v2.6.0:

```bash
git submodule update --init --recursive
```

Current `CMakeLists.txt` configuration:

```cmake
FINUFFT_USE_CPU=OFF          # WARP_FINUFFT_USE_CPU, optional
FINUFFT_USE_CUDA=ON          # WARP_FINUFFT_USE_CUDA
FINUFFT_STATIC_LINKING=ON
```

The default wheel carries only the CUDA backend and does not depend on FFTW.
`WARP_FINUFFT_USE_CPU=ON` adds FINUFFT CPU and its FFTW3 dependency; that build
is intended for a separate CPU wheel or a CPU-only environment. When CPU
FINUFFT is not built, the CPU path uses the direct DFT fallback. The `KQ`
comparison is caller guidance when choosing between direct sum and FINUFFT,
not an automatic runtime switch.

### 6.3 Why static linking

- It matches jax-finufft.
- The wheel does not need a separate `libcufinufft.so`.
- The cost is a longer build and the need for
  `CMAKE_CUDA_SEPARABLE_COMPILATION=ON`.

If a production wheel hits symbol/ABI issues, switch to shared linking and
bundle the resulting `.so` during `auditwheel`.

### 6.4 CPU dispatch and packaging

The CPU path uses `CpuPlan` when `WARP_FINUFFT_USE_CPU=ON`, keyed by the same
shape/dtype/options plus the CPU-specific options (`nthreads`, `fftw`,
`spread_*`).  If the native CPU backend is absent, the same public functions
fall back to `_reference`.  The runtime choice is:

```text
CUDA array + CUDA backend -> cuFINUFFT
CPU array + CPU backend   -> FINUFFT CPU
otherwise                 -> direct-DFT fallback
```

Wheel variants are separate so CUDA users do not inherit FFTW:
`scripts/build_cuda_wheel.sh` and `scripts/build_cpu_wheel.sh`.  The CI
workflow builds and tests the CPU/FINUFFT path on Linux; CUDA 13 is not in the
tested matrix yet.  See `docs/INSTALL.md` and `docs/COMPATIBILITY.md`.

---

## 7. Integration with a Warp application

A Warp application can call `warp_finufft.nufft2` directly when it already
holds Fourier coefficients and nonuniform evaluation points.

When replacing an existing direct-sum evaluation:

1. Keep `nufft2` input/output shapes aligned with `jax_finufft`.
2. On CPU, use FINUFFT CPU when it is built and `KQ` is above the measured
   threshold; otherwise use the direct-sum path. This is caller policy, not
   automatic library dispatch. Use `warp_finufft` on CUDA.
3. Benchmark before replacing the existing evaluation path with NUFFT.
4. Keep the gradient path on the application's existing dense-matrix /
   analytic derivatives until a point-coordinate VJP is needed;
   source-coefficient JVP/VJP rules are available now.

---

## 7.1 Performance

`benchmarks/REPORT.md` is the authoritative Phase 7 record. On the test GPU
(RTX PRO 6000 Blackwell, CUDA 12.9, Warp 1.19.0, FINUFFT 2.6.0), the core
CUDA type-2 cases are about 0.10–0.46 ms, type-1 is about 0.15–0.52 ms, and
type-3 is about 0.96–5.69 ms. Stress cases reach `K=256^3` in 3D and
`K=4096^2` in 2D while remaining below 25 ms in the sampled set.
`ntrans=4` costs about 2.9x a single transform; `ntrans=64` with
`K=1e6` is about 56x. Controlled K/Q sweeps are sublinear at the high end
(log-log slopes ~0.5–0.7), not linear, and a 64× batch costs 16.7× a single
transform. See the report for correctness, CPU/GPU crossover, scaling plots,
plan-lifecycle data, caveats, and raw data.

## 8. Resolved decisions and remaining questions

Resolved:

- `gpu_stream` cannot be switched after plan creation; the cache key includes
  the stream.
- `setpts` / `execute` are CUDA-graph capturable after a warmup call; the plan
  must be created outside capture (Phase 3).
- 3D double uses `gpu_method=1` when the automatic method is requested, which
  avoids the shared-memory limit (Phase 6).
- `vmap`/batch rules: broadcast leading shapes, use pointer-stride metadata,
  and place singleton point axes in `ntrans` when blocks are contiguous
  (Phase 2).
- Crossover: at `KQ≈16.8M`, FINUFFT CPU is 1,060x–3,187x faster than NumPy
  direct DFT; the naive GPU direct sum loses at `KQ=65,536` and above. No
  direct-sum crossover was observed in the measured range (Phase 7).
- Plan lifecycle: cold plan/first call is roughly 1–2 ms in the core cases;
  warm cache reuse is essential (Phase 7).
- Double-precision `jax-finufft` comparison: cuFINUFFT is 2.7x–30.2x faster
  with Python/JAX dispatch included (Phase 7). On CPU, warp-finufft is
  64x–1,503x faster than JAX and 433x–2,864x faster than NumPy in the
  measured cases.

Remaining:

- If CPU FINUFFT is enabled, should it use FFTW3 or DUCC0? FFTW3 is the default
  and is GPLv2+; DUCC0 avoids that license but adds another C++ dependency.
- Concurrent multi-GPU scaling, single-precision JAX comparison, and
  stream/graph timing remain follow-ups.
