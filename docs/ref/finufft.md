# FINUFFT / cuFINUFFT implementation notes

Upstream: FINUFFT **2.6.0** (`vendor/finufft`).

## 1. Two libraries, one API shape

FINUFFT builds two independent libraries:

- `libfinufft` — CPU, FFTW3 or DUCC0, optional OpenMP.
- `libcufinufft` — CUDA, cuFFT plus custom spread/interp kernels.

The CUDA library does **not** depend on the CPU library. `FINUFFT_USE_CPU` and
`FINUFFT_USE_CUDA` are independent CMake options, which is why a CUDA-only
wheel does not need FFTW.

Both expose the same four-step guru interface:

```text
default_opts(opts)
makeplan(type, dim, n_modes, iflag, n_transf, eps, &plan, &opts)
setpts(plan, M, x, y, z, N, s, t, u)
execute(plan, c, fk)
destroy(plan)
```

One-shot entry points (`cufinufft1d2`, `cufinufft2d2many`, …) exist, but the
plan API is the one that can be reused across calls.

## 2. Transform types and argument order

| Type | Meaning | `makeplan` `n_modes` | `setpts` arguments | `execute(c, fk)` |
|---|---|---|---|---|
| 1 | nonuniform points → uniform modes | output modes | source points `M`, `N=0` | `c`=source points, `fk`=modes |
| 2 | uniform modes → nonuniform points | input modes | evaluation points `M`, `N=0` | `c`=output points, `fk`=modes |
| 3 | nonuniform points → nonuniform frequencies | target `n_k` | source `M` and target `N`, `s/t/u` | `c`=source, `fk`=target |

The `execute` argument order is the easiest place to get type 2 and type 1
backwards. In type 2, the point values are the **first** pointer and the modes
are the second.

`ntransf` is the batch size. For batch mode, contiguous blocks are assumed:
`c` and `fk` advance by `n_j * n_transf` and `n_k_total * n_transf`
respectively.

## 3. `iflag`, `modeord`, and `eps`

- `iflag = +1` uses `exp(+i k·x)`, `iflag = -1` uses `exp(-i k·x)`.
- `modeord = 0` is the CMCL/centered order: frequencies run
  `-n//2 ... (n-1)//2`.
- `modeord = 1` is FFT order: `0 ... n//2-1`, then negative frequencies.
- `eps` is a requested relative tolerance, not an exact error bound. FINUFFT
  chooses kernel width/oversampling from it; very small values can return
  warning code `1` (`FINUFFT_WARN_EPS_TOO_SMALL`) and are clamped internally.
- `upsampfac = 0` means auto (FINUFFT 2.6 default). `2.0` is the usual explicit
  choice.

The GPU and CPU libraries use the same conventions, which is why CPU/GPU
parity is expected at the `eps` level.

## 4. Memory and dtype

- Complex arrays are interleaved `(real, imag)` in C order, matching
  `cuDoubleComplex` / `cuFloatComplex`. Warp `vec2d` / `vec2f` has the same
  layout, so no copy is needed.
- Point coordinates must be `double` for double transforms and `float` for
  single transforms. Mixing precision is not allowed.
- `n_modes` is `int64_t[3]`; unused dimensions are ignored.
- The transform domain is one period of `2π`; points outside are allowed but
  the caller owns the resulting phase convention.

### 4.1 Fortran-order mode arrays

FINUFFT describes mode arrays as Fortran-style: the first transform dimension
is fastest, then the second, then the third. A row-major NumPy/Warp array with
shape `(n_k1, n_k2)` therefore needs its **point arrays and `n_modes` reversed**
when calling the native library. The source array itself is not transposed;
reversing the axes and point order is enough.

jax-finufft does exactly this in `lowering.py`:

```python
n_k_full[:ndim] = n_k[::-1]
points_fortran = points[:ndim][::-1] + points[ndim:][::-1]
```

This is easy to miss in 1D because reversal is a no-op. It becomes visible in
2D as a transposed/misordered result if only one of the two is reversed.

## 5. Plan lifetime and cost

- `makeplan` allocates the FFT plan and internal workspace; it is the expensive
  setup step.
- `setpts` updates the nonuniform points. It can sort/reallocate and must be
  measured separately from `execute`.
- `execute` enqueues work on the plan's stream.
- `destroy` frees the plan. Do not destroy a plan while work is still in
  flight on its stream; synchronize or otherwise order the destruction.
- cuFINUFFT 2.6 reads `gpu_stream` and `gpu_device_id` from `opts` **at
  makeplan time**. There is no `cufinufft_setstream`. A stream or device change
  therefore requires a new plan.

## 6. CUDA-specific options

The fields we currently map from `Opts`:

- `modeord`
- `gpu_upsampfac` -> `upsampfac`
- `gpu_method` (0 auto, 1 nonuniform-points driven, 2 shared memory,
  3 output driven)
- `gpu_sort`
- `gpu_kerevalmeth`
- `gpu_maxbatchsize`
- `gpu_debug` -> `debug`

The native plan also receives `gpu_device_id` and `gpu_stream`; they are plan
arguments, not `Opts` fields.

Known cuFINUFFT behavior:

- 3D double precision can exhaust shared memory with the default method;
  jax-finufft falls back to `gpu_method = 1` for `dim > 2`.
- `gpu_stream` is a raw `cudaStream_t` stored as `void*`.
- The CUDA library uses CCCL/Thrust/CUB internally; the build needs a matching
  CUDA toolkit and a supported host compiler.

## 7. Errors and warnings

Return codes are integers from `finufft_errors.h`:

- `0` success
- `1` warning (`FINUFFT_WARN_EPS_TOO_SMALL`)
- `> 1` error

Our wrapper treats `> 1` as an exception and accepts `1` as a warning. Error
paths must destroy a partially created plan.

## 8. Build notes

- `FINUFFT_USE_CPU=ON` pulls FFTW3 (`fftw3`, `fftw3f`, optional OpenMP
  variants) or DUCC0.
- FFTW3 is GPLv2+; this matters for binary distribution. DUCC0 is an
  alternative but adds another C++ dependency.
- `FINUFFT_STATIC_LINKING=ON` is convenient for wheels but increases build
  time.
- `FINUFFT_POSITION_INDEPENDENT_CODE=ON` is required when linking into a Python
  extension.
- CUDA builds need `CMAKE_CUDA_SEPARABLE_COMPILATION=ON` when linking a static
  `libcufinufft` into a shared module.

## 9. Pitfalls worth testing explicitly

- type-2 `execute` argument order;
- `modeord` for even and odd mode counts;
- Nyquist handling for real/one-sided data;
- `eps` warning vs. error;
- plan stream/device mismatch;
- float vs. double point coordinates;
- 1D `setpts` must pass `nullptr` for `y`/`z`;
- 2D source shape `(n_k1, n_k2)` and point arrays `(n_j,)`;
- repeated `setpts` with the same plan.
