# 兼容矩阵

| 组件 | 支持 / 已测试 | 说明 |
|---|---|---|
| Python | 3.10+ | CUDA 测试使用 3.14 |
| Warp | >= 1.17 | 已测试 1.19.0 |
| CUDA | 12.x | 已测试 12.8、12.9；CUDA 13 尚未验证 |
| FINUFFT / cuFINUFFT | 2.6.0 | 固定 `vendor/finufft` 子模块 |
| CPU FFT | FFTW3 3.3.10 | 可选；可用 DUCC0 替代 |
| C++ | C++17 | 主机编译器需匹配 CUDA toolkit |
| CMake | >= 3.24 | 使用 3.28 |
| nanobind | >= 2.9 | 使用 3.1 |
| scikit-build-core | >= 0.11 | build backend |

## 后端组合

| `WARP_FINUFFT_USE_CUDA` | `WARP_FINUFFT_USE_CPU` | 运行时 |
|---|---|---|
| ON | OFF | CUDA cuFINUFFT；CPU 数组走 direct-DFT fallback |
| OFF | ON | CPU FINUFFT；无 CUDA 依赖 |
| ON | ON | 两个 native 后端；按数组 device 分派 |
| OFF | OFF | 无 native 后端；所有数组走 direct-DFT fallback |

默认 wheel 是 `ON/OFF`。CPU wheel 是 `OFF/ON`。两者分开，避免 CUDA 用户被迫
安装 FFTW。

## 已知限制

- `cufinufft` 在 `makeplan` 时绑定 `gpu_stream` 和 `gpu_device_id`；换
  stream/device 必须新建 plan。
- CUDA graph capture 需要先 warmup plan；`makeplan` 不是 capture-safe。
- 点坐标 VJP 未实现；source-coefficient VJP 已实现。
- CUDA plan cache 上限 64，且不是 fork-safe；使用 `spawn` 或 fork 前调用
  `clear_plan_cache()`。
- 非有限点不预检，会传播 NaN。
- 3D double 在 `gpu_method=0` 时使用非 shared-memory 的 cuFINUFFT 方法。
- FFTW3 是 GPLv2+；CPU FINUFFT wheel 的分发条款与 Apache-2.0 的 CUDA wheel
  不同。
- CUDA 13 和未来 FINUFFT 2.6.x 需要重新做兼容检查。
