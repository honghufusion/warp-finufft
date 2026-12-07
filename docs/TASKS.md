# warp-finufft task plan

> **Goal:** bind cuFINUFFT through Warp arrays and streams, and expose the
> `jax-finufft` 1.3.1 public interface so an existing JAX caller can port by
> changing the import and the array type.
>
> **Upstream baselines:**
>
> - `jax-finufft` **v1.3.1** (reference implementation for the public API and
>   option layout)
> - `finufft` **v2.6.0** (git submodule, commit
>   `dba30cc661af060250d1720f79e7828f0489976a`)

Chinese version: [`TASKS.zh-CN.md`](TASKS.zh-CN.md).

Status markers: `[ ]` not started, `[~]` in progress, `[x]` done.

## Test-first policy

The target is well defined, so each phase starts with tests:

1. Add or update the oracle/reference test for the behavior being built.
2. Run it and confirm it fails for the right reason.
3. Implement the smallest change that makes it pass.
4. Add parity and performance checks before moving on.

The direct-DFT oracle in `tests/reference_dft.py` is the first such test asset.
`wp.Tape` and CUDA-graph behavior need explicit tests too, because they fail
silently rather than numerically.

---

## Phase 0 — Repository, dependencies, build skeleton

**Goal:** the repository configures and builds an importable `_warp_finufft`
extension. Numerical entry points were stubs at this stage, but the API,
options, documentation, and build boundary were fixed.

- [x] Create a standalone git repository `warp-finufft-v0.0.1-dev.git`
- [x] Download and extract `jax-finufft` v1.3.1 as the reference
- [x] Add the `vendor/finufft` submodule pinned to v2.6.0
- [x] `pyproject.toml` (scikit-build-core + nanobind + warp-lang)
- [x] `CMakeLists.txt` (FINUFFT subdirectory, CUDA, nanobind extension)
- [x] `src/warp_finufft/` package skeleton: `ops`, `options`, `_backend`,
      `shapes`
- [x] `csrc/`: nanobind entry point + typed cuFINUFFT wrapper
- [x] Optional FINUFFT CPU build flag and backend discovery
- [x] `docs/TASKS.md`, `docs/DESIGN.md`
- [x] `README.md`, `LICENSE`, `NOTICE`, `.gitignore`

**Acceptance**

- `git submodule status` shows `vendor/finufft` at `v2.6.0`.
- `python -c "import warp_finufft; print(warp_finufft.__version__)"` works.
- After building, `warp_finufft.backend_info()` returns `native=True` and
  reports the CUDA device count and cuFINUFFT version.
- The signatures and defaults of `nufft1/2/3` match `jax_finufft.ops`.

---

## Phase 1 — Type-2 MVP (1D/2D, value path)

**Goal:** cover the 1D/2D type-2 use case first: `nufft1d2r` / `nufft2d2r`,
i.e. evaluate a set of Fourier coefficients at a batch of nonuniform points. No AD,
no 3D, no broadcast batching yet.

- [x] Map `Opts` to `cufinufft_opts` (`modeord`, `gpu_upsampfac` -> `upsampfac`,
      `gpu_method`, `gpu_sort`, `gpu_kerevalmeth`, `gpu_maxbatchsize`,
      `gpu_debug` -> `debug`); `gpu_device_id` and `gpu_stream` are passed
      separately to the native plan
- [x] `Plan` RAII: `makeplan` / `setpts` / `execute` / `destroy`
- [x] Plan lifetime and cache
      key = `(type, dim, n_modes, n_transforms, iflag, eps, dtype,
      modeord, gpu_upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
      gpu_maxbatchsize, gpu_debug, device, stream)`
- [x] Native type-2 calls for 1D and 2D
- [x] Warp array layout: `wp.vec2f` / `wp.vec2d` interleaved real/imaginary;
      validate contiguity, dtype, and device
- [x] Stream: read the current CUDA stream from `wp.get_stream()` and pass it
      to the native plan. cuFINUFFT 2.6.0 has no `cufinufft_setstream`, so a
      stream change requires rebuilding the plan
- [x] `nufft2` Python entry passes `wp.array.ptr`, shape, and stride to native
- [x] Map `FINUFFT_ERR_*` return codes to Python exceptions
- [x] Compare against a NumPy direct DFT on random points/coefficients with
      `eps=1e-6..1e-12`
- [x] Compare against `jax-finufft` on identical inputs (CPU reference is
      enough)
- [x] Document the array contract, stream behavior, and current limits

**Acceptance**

- 1D/2D type-2 relative error is at the `eps` level.
- `nufft2(f, x)` returns a `wp.array` with the correct shape and dtype.
- 1000 consecutive calls reuse one plan and do not grow the cache.
- A plan is reused on a fixed stream; `setpts` only updates points.
- No host-side per-point copies; final `.numpy()` is the caller's choice.

**Validation record**

`tests/test_phase1.py` covers 1D/2D double, single precision, `iflag=+1`,
`modeord=1`, CPU fallback, plan reuse with changed points, 1000 repeated
calls, shape/dtype/device validation, and mixed-device rejection. The CUDA
phase-1 test file is 16 passed; the full suite is 129 passed. The CUDA
backend agrees with the direct-DFT oracle at `eps=1e-10` (double) and
`eps=1e-5` (single). A manual cross-check against
`jax-finufft` 1.3.1 (CPU and CUDA) on the same 2D inputs agrees with the same
oracle. The 2D point axes and `n_modes` are reversed before the native call
because cuFINUFFT uses Fortran order; see `docs/ref/finufft.md`.

---

## Phase 2 — Full interface (type 1/2/3, 1D/2D/3D, batch)

**Goal:** match `jax-finufft` behavior, including broadcasting and batching.

- [x] Type-1: `nufft1(output_shape, source, *points)`
- [x] Type-3: `nufft3(source, *points)` (source points + target frequencies)
- [x] All of 1D/2D/3D
- [x] `iflag`, `eps`, and `modeord` semantics match jax-finufft
- [x] `ntrans` batching: flatten broadcastable leading dimensions
- [x] Warp version of `shapes.broadcast_and_flatten_inputs`
- [x] `NestedOpts` / `unpack_opts` match jax-finufft
- [x] Single precision (`vec2f` + `float32` point coordinates)
- [x] Boundary cases: scalar, non-contiguous, empty arrays
- [x] Test matrix: 3 types × 3 dimensions × single/double × batch/no-batch

**Acceptance**

- Every combination matches the direct DFT.
- Identical inputs match `jax-finufft` at the `eps` level.
- Broadcasting rules are documented and tested, not accidental.

**Validation record**

`tests/test_phase2.py` runs the full 3 types × 3 dimensions × single/double ×
batch/no-batch matrix, shared-point `ntrans` batches, mixed source/point
broadcasting, NestedOpts selection, scalar `output_shape`, empty arrays,
non-contiguous rejection, and CPU fallback. In the CUDA environment the whole
suite is 129 passed. The broadcasting rule is the intuitive one:
`output_shape = broadcast(source leading shape, all point leading shapes) +
transform extra axes`; singleton point axes are placed in `ntrans` when the
source/output/target blocks are contiguous, otherwise the Python layer loops
over transform blocks. `tests/compare_jax_finufft.py` is the optional upstream
cross-check; against jax-finufft 1.3.1 it reports a worst absolute error of
`1.9e-9` over type 1/2/3 in 1D/2D/3D with a batch dimension.

---

## Phase 3 — Warp integration, performance, CUDA graph

**Goal:** make `warp_finufft` usable on a production hot path, not just in a
one-off demo.

- [x] Zero-copy `wp.array`: use `.ptr` directly, no NumPy round-trip
- [x] Stream ordering with Warp kernels: no implicit synchronization around
      the call
- [x] CUDA graph capture compatibility
      - create plans outside capture
      - determine whether `setpts` / `execute` are capturable
      - define a non-graph fallback
- [x] Plan cache thread safety / multiple devices
- [x] Align `gpu_device_id` with `wp.get_device()`
- [x] Multi-GPU: one plan cache per device
- [x] Benchmark `K`, `Q`, `ntrans`, and `eps` sweeps
- [x] Direct-sum crossover measured against the NumPy reference;
      a GPU direct-sum kernel comparison remains a recommendation
- [x] End-to-end comparison with `jax-finufft`

**Acceptance**

- Reproducible benchmarks for typical application sizes (K ~ 1e2–1e3,
  Q ~ 1e3–1e4).
- No `makeplan` on every call.
- No extra host-device synchronization; checked by monkeypatching
  `wp.synchronize` (Nsight / CUDA-events profiling remains optional).
- Documented recommendation for direct-sum vs. cuFINUFFT thresholds.

**Validation record**

`tests/test_phase3.py` covers the zero-copy path (native conversion is
monkeypatched to fail), the absence of `wp.synchronize()` during a call, CUDA
graph capture after a warmup call, two-device plan caching, and concurrent
cache insertion. The full CUDA suite is 129 passed.

`benchmarks/benchlib/` provides the reproducible shared smoke/correct/core/scaling/stress/compare suites. Phase 3 recorded a small type-2/2D/complex128 baseline; those numbers
are historical and are superseded by the Phase 7 report in
`benchmarks/REPORT.md`.

---

## Phase 4 — Differentiability

**Goal:** provide explicit JVP/VJP for callers that need gradients, instead of
letting `wp.Tape` silently skip the external call.

- [x] Confirm that `wp.Tape` does not record `cufinufft_execute`; document it
- [x] Type-2 JVP with respect to coefficients and point coordinates
- [x] Type-2 VJP: transpose to type-1 (or type-3)
- [x] Type-1 / type-3 JVP/VJP as needed
- [x] Python wrapper in the style of `custom_jvp` / `custom_vjp`, or explicit
      `jvp` / `vjp`
- [x] Finite-difference comparison
- [x] Compare JVP results with `jax_finufft`

**Acceptance**

- First derivatives agree with finite differences at `1e-5..1e-7` depending on
  dtype.
- Document whether an application should use these rules or keep its
  dense-matrix path.

**Validation record**

`tests/test_phase4.py` covers JVP finite differences for type 1/2/3 in
1D/2D/3D, the VJP source-coefficient adjoint identity for the same matrix, and
a `wp.Tape` recording check (zero recorded launches around `nufft2`). The full
CUDA suite is 129 passed. `tests/compare_jax_finufft_ad.py` compares JVP output
with jax-finufft 1.3.1 and reports a worst absolute error of `8.2e-14`.

The explicit API is `jvp1`, `jvp2`, `jvp3`, `vjp1`, `vjp2`, `vjp3`.  VJP is
for the source coefficients; point-coordinate VJPs are not implemented,
matching jax-finufft's `transpose`, which returns `None` for points.  An
application can keep its existing dense/analytic transpose until a point VJP is
needed.

---

## Phase 5 — Packaging, CPU fallback, ecosystem

- [x] `libcufinufft` build/distribution strategy
      - static link from the submodule (current)
      - or a standalone shared library bundled in the wheel
- [~] Wheel variants for CUDA 12.x / 13.x
      - CUDA 12 build script and wheel are covered
      - CUDA 13 remains untested
- [x] CI for `pip install -e .` / `pip wheel`
- [x] CPU backend matrix
      - optional FINUFFT CPU build (`WARP_FINUFFT_USE_CPU=ON`) with FFTW3 or
        DUCC0
      - direct DFT fallback with zero external dependencies
      - runtime dispatch by array device; the `KQ` threshold is caller guidance
- [x] Separate CUDA and CPU wheel variants (do not force FFTW on CUDA users)
- [x] Example integration with a generic Warp application
- [x] Minimal migration guide from `jax_finufft`
- [x] Compatibility matrix (Warp, CUDA, FINUFFT)

**Acceptance**

- A clean environment can build and run the minimal example from the README.
- A CPU environment gets a clear error or a fallback, never an import that
  crashes on the first call.

**Validation record**

`tests/test_phase5.py` covers CPU FINUFFT for type 1/2/3 in 1D/2D/3D, CPU plan
cache reuse, the forced direct-DFT fallback, and backend discovery. The full
CUDA suite is 129 passed. A CPU-only extension run gives 86 passed and 39
skipped (CUDA-only tests), and the CI workflow builds the same FFTW3 CPU
path. CUDA 13 remains outside the tested matrix.

Packaging/docs added: `docs/INSTALL.md`, `docs/MIGRATION.md`,
`docs/COMPATIBILITY.md` (and zh-CN variants), `scripts/build_{cpu,cuda}_wheel.sh`,
`examples/basic_{cpu,cuda}.py`, `examples/surface_nufft2.py`, and
`.github/workflows/ci.yml`.

---

## Phase 6 — Hardening

- [x] Repeated `setpts` correctness with plan reuse
- [x] 3D double correctness and shared-memory-safe method selection
      (16x16x16 case; larger stress sizes remain optional)
- [x] Extreme `eps`, negative `iflag`, non-finite points
- [x] Multi-thread / multi-process / fork safety
- [x] Error-path cleanup and bounded caches; explicit leak detection remains optional
- [x] Built-version assertion for FINUFFT 2.6.x; later 2.6.x releases still
      need a fresh check

**Validation record**

`tests/test_phase6.py` covers repeated `setpts` with one cached plan, a
16x16x16 3D double transform, extreme `eps` and `iflag`, non-finite point
propagation, bounded/clearable caches, error-path non-caching, a built-version
assertion for FINUFFT 2.6.x, a CPU subprocess call, and the post-fork cache
guard. The full CUDA suite is 129 passed; the source-only suite is 13 passed,
6 skipped.

Hardening choices:

- CUDA plans for 3D double use `gpu_method=1` when `gpu_method=0` (auto),
  matching jax-finufft's non-shared-memory fallback.
- Both plan caches are bounded to 64 entries; eviction drops the oldest plan.
- `clear_plan_cache()` is public.
- Warp `Stream` objects are retained while cached plans may reference them.
- Non-finite points are not prevalidated on device; they propagate NaN.  The
  caller should validate inputs when that is not acceptable.
- CUDA plans are not fork-safe.  A process that inherits a non-empty cache and
  calls the API gets a clear `RuntimeError`; use `spawn` or clear before fork.

---

## Phase 7 — Large-scale performance and scaling

**Goal:** replace the Phase 3 smoke benchmark with a reproducible performance
study that answers the performance and scale questions in `docs/DESIGN.md`
(§5.3, §7, §7.1, and §8): how the CUDA and CPU paths scale with transform
type, dimension, dtype, `K`, `Q`, `ntrans`, and `eps`; where direct sum and
FINUFFT cross over; and where the practical size limits are.

Phase 3 remains the minimal type-2/2D/double check. Phase 7 covers the full
public surface and records enough metadata and raw data to reproduce each
number.

**Workload coverage**

- [x] Define the benchmark matrix: type 1/2/3 × 1D/2D/3D × `vec2f`/`vec2d` ×
      CUDA/CPU where available, with `K`, `Q`, `ntrans`, `eps`, shared and
      per-transform points, and broadcast cases.
- [x] Record the target scale envelope in `benchmarks/REPORT.md`: core
      `K=1e4–1e6`, `Q=1e4–1e6`, `ntrans=1–16`; stress `K` up to `2e7`,
      `Q` up to `1e7`, `ntrans` up to `64`; `eps=1e-3..1e-12`.
- [x] Add CPU baselines: FINUFFT CPU (FFTW3, optional DUCC0) and NumPy direct
      DFT, including thread-count and plan/FFTW setup sweeps.
- [x] Add same-input comparison baselines: `jax-finufft` (double; dispatch
      overhead reported separately) and a 2D GPU direct-sum kernel.
- [~] Cover the plan and space limits that matter in practice: large 1D/2D/3D
      cases, 3D double shared-memory behavior, maximum feasible
      `K`/`Q`/`ntrans`, memory footprint, and plan-cache eviction.

**Measurement and diagnostics**

- [x] Split the harness into `benchmarks/benchlib/` plus five provider
      runners, with one date-stamped JSON result store.
- [~] Measure cold `makeplan`, warm plan-cache hit, `setpts`, `execute`,
      full-call, output allocation, and host-synchronization costs separately.
- [~] Validate every timed case against the direct-DFT oracle and reject runs
      that miss the requested tolerance or produce non-finite values.
- [~] Use a fixed protocol: warmups, repetitions, median, p95, spread, outlier
      handling, and run-to-run variance.
- [~] Measure `eps` sensitivity, batching (`ntrans`), multi-GPU, stream
      switching, and CUDA graph capture/replay where supported.
- [~] For multi-GPU runs, use GPU 4–7 as the primary group and 0–3/cross-group
      as comparison; record topology and peer-copy bandwidth.

**Reporting**

- [x] Write `benchmarks/REPORT.md` and its zh-CN translation with
      software/hardware/build versions, case matrix, methodology, raw-data
      paths, results, comparisons, crossover analysis, limits, conclusions,
      reproduction commands, caveats, and a change log.
- [x] Update the performance notes in `docs/TASKS.md` / `docs/DESIGN.md`
      from the report.

**Acceptance**

- `benchmarks/REPORT.md` answers each question in `docs/DESIGN.md` §5.3, §7,
  §7.1, and §8, and separates measured results from recommendations.
- Every reported case records type, dimension, dtype, `K`, `Q`, `ntrans`,
  `eps`, backend, device, software versions, and timing protocol.
- Every correctness-matrix case passes the direct-DFT check; large timed
  cases share the checked code path and are listed as unchecked.
- The report documents CPU/GPU and direct-sum/FINUFFT crossover points, the
  practical large-size limits, and plan setup versus warm reuse.
- The date-stamped JSON and reproduction commands are committed with the
  report.

**Status:** the Phase 7 report is complete for the available host. JAX
single-precision comparison, concurrent multi-GPU scaling, stream/graph
timing, and internal memory profiling remain follow-ups.

**Validation record**

Phase 7 executed:

- one date-stamped result store:
  `benchmarks/results/results-2026-12-05.json`
- five providers: `numpy-cpu`, `jax-cpu`, `warp-cpu`, `jax-gpu`,
  `warp-gpu`
- 84 cases per provider (smoke/correct/core/scaling/stress/compare)
- NumPy skips cases above 20M pair operations; JAX CPU uses a 100B cap so it
  measures the full scaling sweeps (stress ≥1T still skipped); JAX single
  precision is marked unsupported
- cross-provider comparison and scaling figures generated by
  `benchmarks/plot_results.py` (four non-NumPy providers, log-scale axes)

All correctness cases passed. The full results, caveats, and commands are in
`benchmarks/REPORT.md` / `benchmarks/REPORT.zh-CN.md`.

---

## Phase 8 — PyPI release automation

**Goal:** publish a source distribution and a Python 3.12/3.13/3.14 wheel
matrix from `v*` tags, using the same tag-driven cibuildwheel + trusted
publisher pattern as `jax-finufft`, with a combined CPU + CUDA wheel on
Linux x86_64.

- [x] Split the native backend into `_warp_finufft_cuda` and
      `_warp_finufft_cpu` extension modules so one wheel can contain both
      backends and a missing CUDA runtime does not block the CPU module
- [x] Merge the two modules in `warp_finufft._backend` and expose
      `cuda_module` / `cpu_module` in `backend_info()`
- [x] Preload `nvidia-cuda-runtime-cu12` / `nvidia-cufft-cu12` from the
      optional `cuda12` extra before importing the CUDA module
- [x] Switch to `setuptools-scm` dynamic versions from `v*` tags
- [x] Make the sdist self-contained by explicitly including the build-relevant
      subset of `vendor/finufft`
- [x] Add `[tool.cibuildwheel]` configuration for cp312-cp314 on manylinux
      x86_64
- [x] Configure the Linux x86_64 combined wheel: CUDA 12.9,
      `CMAKE_CUDA_ARCHITECTURES=75;80;86;89;90;100;120`, DUCC0 CPU backend, no
      OpenMP, and `auditwheel` exclusions for `libcudart.so.12` /
      `libcufft.so.11`
- [x] Add `.github/workflows/wheels.yml` with the Linux x86_64 wheel matrix,
      sdist build, TestPyPI/PyPI tag routing, and OIDC trusted publishing
- [x] Update `.github/workflows/ci.yml` for fast CPU 3.12/3.13/3.14 checks and
      a clean-room sdist install; CUDA wheel builds are owned by `wheels.yml`
- [x] Add `RELEASING.md` and update install/compatibility documentation

**Acceptance**

- A tag builds three Linux x86_64 wheels (cp312/cp313/cp314) and one sdist.
- Each published wheel contains both `_warp_finufft_cuda` and
  `_warp_finufft_cpu`.
- The sdist installs without `.git` or submodule checkout.
- Publishing happens only from version tags or explicit tag-ref workflow
  dispatch and uses OIDC, not a stored PyPI token.

**Validation record (local, 2026-12-07)**

- Combined CPU + CUDA wheel on Python 3.14: 131 passed.
- CPU-only FFTW wheel: 88 passed, 39 CUDA tests skipped.
- CPU-only DUCC0 wheel: 88 passed, 39 CUDA tests skipped.
- CUDA-only wheel: 120 passed, 11 CPU-FINUFFT tests skipped.
- Clean-room sdist install without `.git`: CPU-only build succeeded and the
  installed package reported `cpu=True`, `cuda=False`.
- `cibuildwheel --print-build-identifiers` selects cp312/cp313/cp314 for the
  current platform and no free-threaded identifiers.

The GitHub Actions matrix still needs to run on the hosted runners before the
first tag.

---

## Key risks

1. **Stream is bound at plan creation**
   In cuFINUFFT 2.6.0, `gpu_stream` is a `makeplan` option and there is no
   `setstream`. A Warp `ScopedStream` or any stream switch invalidates a cached
   plan; the cache key must include the stream, or the plan must be rebuilt.

2. **CUDA graph capture**
   `makeplan` / `setpts` may allocate, sort, or call Thrust. Do not create plans
   inside a capture region. Phase 3 verified that `setpts` / `execute` are
   capturable after a warmup; keep plan creation outside the graph.

3. **Warp has no complex dtype**
   Use interleaved `wp.vec2f` / `wp.vec2d`. Every Python entry must validate
   dtype and contiguity so a real `float64` array is not mistaken for complex.

4. **AD is not free**
   `wp.Tape` cannot see an external CUDA call. Explicit `jvp1/2/3` and
   `vjp1/2/3` rules are required; point-coordinate VJPs remain unimplemented.

5. **Broadcasting semantics**
   `jax_finufft.shapes.py` relies on JAX `broadcast_shapes` and `moveaxis`.
   Warp arrays have no equivalent; Phase 2 implemented explicit shape
   flattening and pinned it with tests.

6. **Packaging**
   The `jax-finufft` conda package ships `libcufinufft.a`; a standalone
   `warp-finufft` must build or distribute `libcufinufft` itself. The current
   choice is static linking from the submodule; wheel publishing and wider ABI
   validation remain open.

---

## Out of scope

- Reimplementing the NUFFT algorithm in pure Warp (spreading / FFT /
  deconvolution)
- Point-coordinate VJPs
- JAX array interoperability (`wp.from_jax` / `to_jax`)

