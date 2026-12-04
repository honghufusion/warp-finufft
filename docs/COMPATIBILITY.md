# Compatibility matrix

| Component | Supported / tested | Notes |
|---|---|---|
| Python | 3.10+ | 3.14 used for the CUDA test suite |
| Warp | >= 1.17 | 1.19.0 tested |
| CUDA | 12.x | 12.8 and 12.9 tested; 13 not yet validated |
| FINUFFT / cuFINUFFT | 2.6.0 | pinned `vendor/finufft` submodule |
| CPU FFT | FFTW3 3.3.10 | optional; DUCC0 can replace it |
| C++ | C++17 | host compiler matching the CUDA toolkit |
| CMake | >= 3.24 | 3.28 used |
| nanobind | >= 2.9 | 3.1 used |
| scikit-build-core | >= 0.11 | build backend |

## Backend combinations

| `WARP_FINUFFT_USE_CUDA` | `WARP_FINUFFT_USE_CPU` | Runtime |
|---|---|---|
| ON | OFF | CUDA cuFINUFFT; CPU arrays use direct-DFT fallback |
| OFF | ON | CPU FINUFFT; no CUDA dependency |
| ON | ON | Both native backends; dispatch by array device |
| OFF | OFF | No native backend; all arrays use direct-DFT fallback |

The default wheel is `ON/OFF`.  A CPU wheel is `OFF/ON`.  Keep them separate
to avoid forcing FFTW onto CUDA users.

## Known constraints

- `cufinufft` binds `gpu_stream` and `gpu_device_id` at `makeplan`; stream or
  device changes require a new plan.
- CUDA graph capture needs a warmed plan; `makeplan` is not capture-safe.
- Point-coordinate VJPs are not implemented; source-coefficient VJPs are.
- CUDA plan caches are bounded to 64 entries and are not fork-safe; use
  `spawn` or call `clear_plan_cache()` before forking.
- Non-finite points are not prevalidated and propagate NaN.
- 3D double uses the non-shared-memory cuFINUFFT method when `gpu_method=0`.
- FFTW3 is GPLv2+; a CPU FINUFFT wheel has different distribution terms from
  the Apache-2.0 CUDA wheel.
- CUDA 13 and future FINUFFT 2.6.x releases need a fresh compatibility check.
