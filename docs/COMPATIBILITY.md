# Compatibility matrix

| Component | Supported / tested | Notes |
|---|---|---|
| Python | 3.12, 3.13, 3.14 | first release wheel matrix |
| Warp | >= 1.19 | 1.19/1.20 tested |
| CUDA | 12.x | 12.8/12.9 tested; wheels built against CUDA 12.9; CUDA 13 not yet validated |
| FINUFFT / cuFINUFFT | 2.6.0 | pinned `vendor/finufft` submodule |
| CPU FFT | DUCC0 | default for published CPU wheels; FFTW3 remains a source-build option |
| C++ | C++17 | host compiler matching the CUDA toolkit |
| CMake | >= 3.24 | 3.28 used |
| nanobind | >= 2.9 | 3.1 used |
| scikit-build-core | >= 0.11 | build backend |
| setuptools-scm | >= 8 | dynamic version from git tags |

## Extension modules

The package can build two independent extension modules:

| Module | Built when | Loads when |
|---|---|---|
| `_warp_finufft_cuda` | `WARP_FINUFFT_USE_CUDA=ON` | CUDA 12 runtime libraries are available |
| `_warp_finufft_cpu` | `WARP_FINUFFT_USE_CPU=ON` | always (DUCC0/FFTW are built in) |

`backend_info()` distinguishes module availability from runtime availability:

* `cuda_module` / `cpu_module` -- the extension module imported successfully
* `cuda` -- a CUDA device is visible
* `cpu` -- the CPU FINUFFT backend is available

## Backend combinations

| `WARP_FINUFFT_USE_CUDA` | `WARP_FINUFFT_USE_CPU` | Runtime |
|---|---|---|
| ON | ON | default combined build; dispatch by array device |
| ON | OFF | CUDA cuFINUFFT; CPU arrays use direct-DFT fallback |
| OFF | ON | CPU FINUFFT; no CUDA dependency |
| OFF | OFF | no native backend; all arrays use direct-DFT fallback |

The first hosted wheel matrix publishes only the Linux x86_64 `ON/ON`
combined wheel.  Other platforms should be built from source with the desired
backend combination.

## Known constraints

- `cufinufft` binds `gpu_stream` and `gpu_device_id` at `makeplan`; stream or
  device changes require a new plan.
- CUDA graph capture needs a warmed plan; `makeplan` is not capture-safe.
- Point-coordinate VJPs are not implemented; source-coefficient VJPs are.
- CUDA plan caches are bounded to 64 entries and are not fork-safe; use
  `spawn` or call `clear_plan_cache()` before forking.
- Non-finite points are not prevalidated and propagate NaN.
- 3D double uses the non-shared-memory cuFINUFFT method when `gpu_method=0`.
- The CUDA extension is linked against `libcudart.so.12` and
  `libcufft.so.11`; those libraries are not bundled in the wheel.  Use a system
  CUDA 12 runtime or the `cuda12` extra.
- CPU wheels use DUCC0 to avoid bundling the GPL FFTW libraries.  A source
  build can still use FFTW3, but review the distribution implications.
- CUDA 13 and future FINUFFT 2.6.x releases need a fresh compatibility check.
