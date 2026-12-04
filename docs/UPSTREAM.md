# Upstream versions and references

Chinese version: [`UPSTREAM.zh-CN.md`](UPSTREAM.zh-CN.md).

## jax-finufft

- Version: **v1.3.1**
- Source: https://github.com/flatironinstitute/jax-finufft/archive/refs/tags/v1.3.1.tar.gz
- SHA-256: `b2f3742470daac3675df1763af2b5a08c0f05cb07f03521832d8c6fff87c2ee5`
- Git commit: `12564d95ade937478e61878df94723bf3ba775df`

Used for:

- the public API (`nufft1`/`nufft2`/`nufft3`, `Opts`, `NestedOpts`)
- the typed plan wrapper in `lib/cufinufft_wrapper.{h,cc}`
- the FFI call sequence in `lib/jax_finufft_gpu.cc`
- field names and defaults in `src/jax_finufft/options.py`
- the broadcast rules in `src/jax_finufft/shapes.py`

## finufft / cuFINUFFT

- Version: **v2.6.0**
- Upstream: https://github.com/flatironinstitute/finufft
- Submodule path: `vendor/finufft`
- Git commit: `dba30cc661af060250d1720f79e7828f0489976a`

Default CMake configuration (`CMakeLists.txt` also forces OpenMP and PIC):

```cmake
FINUFFT_USE_CPU=OFF          # WARP_FINUFFT_USE_CPU, optional
FINUFFT_USE_CUDA=ON          # WARP_FINUFFT_USE_CUDA
FINUFFT_USE_OPENMP=ON
FINUFFT_STATIC_LINKING=ON
FINUFFT_POSITION_INDEPENDENT_CODE=ON
FINUFFT_BUILD_TESTS=OFF
FINUFFT_BUILD_EXAMPLES=OFF
FINUFFT_BUILD_PYTHON=OFF
```

Key facts about cuFINUFFT 2.6.0:

- `cufinufft_opts.gpu_stream` is read by `cufinufft_makeplan`;
- there is no `cufinufft_setstream`, so a stream change requires a new plan;
- `gpu_device_id` is also fixed when the plan is created;
- `gpu_method` defaults to 0 (auto) and `upsampfac` to 0 (auto);
- 2.6.0 provides one-shot entry points (`cufinufft1d1`, `cufinufft1d2`, …)
  and the four-step plan API; this project uses the plan API for reuse.
