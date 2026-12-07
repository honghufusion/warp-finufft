# 兼容矩阵

| 组件 | 支持 / 已测试 | 说明 |
|---|---|---|
| Python | 3.12、3.13、3.14 | 首发 wheel 矩阵 |
| Warp | >= 1.19 | 已测试 1.19/1.20 |
| CUDA | 12.x | 已测试 12.8、12.9；wheel 基于 CUDA 12.9 构建；CUDA 13 尚未验证 |
| FINUFFT / cuFINUFFT | 2.6.0 | 固定 `vendor/finufft` 子模块 |
| CPU FFT | DUCC0 | 发布 CPU wheel 的默认选择；源码构建仍可选 FFTW3 |
| C++ | C++17 | 主机编译器需匹配 CUDA toolkit |
| CMake | >= 3.24 | 使用 3.28 |
| nanobind | >= 2.9 | 使用 3.1 |
| scikit-build-core | >= 0.11 | build backend |
| setuptools-scm | >= 8 | 从 git tag 生成动态版本 |

## 扩展模块

包可以构建两个独立的扩展模块：

| 模块 | 构建条件 | 加载条件 |
|---|---|---|
| `_warp_finufft_cuda` | `WARP_FINUFFT_USE_CUDA=ON` | 存在 CUDA 12 运行库 |
| `_warp_finufft_cpu` | `WARP_FINUFFT_USE_CPU=ON` | 总是可加载（DUCC0/FFTW 已静态构建） |

`backend_info()` 区分模块可用性和运行时可用性：

* `cuda_module` / `cpu_module` —— 扩展模块是否成功导入
* `cuda` —— 是否能看到 CUDA 设备
* `cpu` —— CPU FINUFFT 后端是否可用

## 后端组合

| `WARP_FINUFFT_USE_CUDA` | `WARP_FINUFFT_USE_CPU` | 运行时 |
|---|---|---|
| ON | ON | 默认合并构建；按数组 device 分派 |
| ON | OFF | CUDA cuFINUFFT；CPU 数组走 direct-DFT fallback |
| OFF | ON | CPU FINUFFT；无 CUDA 依赖 |
| OFF | OFF | 无 native 后端；所有数组走 direct-DFT fallback |

默认发布的 Linux x86_64 wheel 是 `ON/ON`。Linux aarch64 和 macOS arm64
wheel 是 `OFF/ON`。

## 已知限制

- `cufinufft` 在 `makeplan` 时绑定 `gpu_stream` 和 `gpu_device_id`；换
  stream/device 必须新建 plan。
- CUDA graph capture 需要先 warmup plan；`makeplan` 不是 capture-safe。
- 点坐标 VJP 未实现；source-coefficient VJP 已实现。
- CUDA plan cache 上限 64，且不是 fork-safe；使用 `spawn` 或 fork 前调用
  `clear_plan_cache()`。
- 非有限点不预检，会传播 NaN。
- 3D double 在 `gpu_method=0` 时使用非 shared-memory 的 cuFINUFFT 方法。
- CUDA 扩展动态链接 `libcudart.so.12` 和 `libcufft.so.11`；这些库不打包进
  wheel。请使用系统 CUDA 12 运行库或 `cuda12` extra。
- CPU wheel 使用 DUCC0，避免打包 GPL 的 FFTW。源码构建仍可使用 FFTW3，但需
  自行确认分发影响。
- CUDA 13 和未来 FINUFFT 2.6.x 需要重新做兼容检查。
