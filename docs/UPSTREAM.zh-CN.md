# 上游版本与参考材料

English version: [`UPSTREAM.md`](UPSTREAM.md).

## jax-finufft

- 版本：**v1.3.1**
- 源码：https://github.com/flatironinstitute/jax-finufft/archive/refs/tags/v1.3.1.tar.gz
- SHA-256：`b2f3742470daac3675df1763af2b5a08c0f05cb07f03521832d8c6fff87c2ee5`
- git commit：`12564d95ade937478e61878df94723bf3ba775df`

用途：

- 公开 API（`nufft1`/`nufft2`/`nufft3`、`Opts`、`NestedOpts`）
- `lib/cufinufft_wrapper.{h,cc}` 的 typed plan 封装
- `lib/jax_finufft_gpu.cc` 的 FFI 调用顺序
- `src/jax_finufft/options.py` 的字段名和默认值
- `src/jax_finufft/shapes.py` 的广播规则

## finufft / cuFINUFFT

- 版本：**v2.6.0**
- 上游：https://github.com/flatironinstitute/finufft
- 子模块路径：`vendor/finufft`
- git commit：`dba30cc661af060250d1720f79e7828f0489976a`

默认 CMake 配置（`CMakeLists.txt` 还会强制 OpenMP 和 PIC）：

```cmake
FINUFFT_USE_CPU=OFF          # WARP_FINUFFT_USE_CPU，可选
FINUFFT_USE_CUDA=ON          # WARP_FINUFFT_USE_CUDA
FINUFFT_USE_OPENMP=ON
FINUFFT_STATIC_LINKING=ON
FINUFFT_POSITION_INDEPENDENT_CODE=ON
FINUFFT_BUILD_TESTS=OFF
FINUFFT_BUILD_EXAMPLES=OFF
FINUFFT_BUILD_PYTHON=OFF
```

cuFINUFFT 2.6.0 的关键事实：

- `cufinufft_opts.gpu_stream` 在 `cufinufft_makeplan` 时写入；
- 没有 `cufinufft_setstream`，stream 改变需要重建 plan；
- `gpu_device_id` 同样在 plan 创建时固定；
- `gpu_method` 默认 0（auto），`upsampfac` 默认 0（auto）；
- 2.6.0 提供 one-shot 接口（`cufinufft1d1`、`cufinufft1d2` 等）和
  4 步 plan 接口；本项目用 plan 接口以便复用。
