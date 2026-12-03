# 安装与 wheel 变体

`warp-finufft` 只构建一个 Python 扩展，但 native 后端在 CMake 配置时选择。
默认是 CUDA wheel；CPU FINUFFT 后端和零依赖 direct-DFT fallback 是独立选项。

## 依赖

- Python >= 3.10
- `warp-lang >= 1.17`（已测试 1.19）
- CMake >= 3.24
- nanobind >= 2.9
- scikit-build-core >= 0.11
- CUDA 后端需要 CUDA toolkit
- 可选 CPU FINUFFT 后端需要 FFTW3 开发库
- C++17 编译器

## CUDA wheel（默认）

```bash
git submodule update --init --recursive
pip install -e '.[test]'
```

等价于：

```cmake
WARP_FINUFFT_USE_CUDA=ON
WARP_FINUFFT_USE_CPU=OFF
```

`libcufinufft.a` 从 vendored FINUFFT 子模块构建，并静态链接进
`_warp_finufft`。wheel 不需要额外的 `libcufinufft.so`。

构建可分发 wheel：

```bash
./scripts/build_cuda_wheel.sh
```

输出在 `dist/`。CUDA 12.x 是已测试版本；CUDA 13 需要单独构建，暂未列入
兼容矩阵。

## 带 FINUFFT 的 CPU wheel

```bash
sudo apt-get install libfftw3-dev   # 或提供其他 FFTW3
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON
```

或：

```bash
./scripts/build_cpu_wheel.sh
```

这会加入 `libfinufft` 并链接 FFTW3（`fftw3`、`fftw3f`，可选 OpenMP 变体）。
FFTW3 是 GPLv2+；发布 wheel 前要确认分发影响。构建时可用
`FINUFFT_USE_DUCC0=ON` 替代 FFTW3。

CPU 和 CUDA wheel 分开，避免 CUDA 用户被迫安装 FFTW。两者的 Python API
完全相同。

## 无 FINUFFT 的 CPU

如果 `WARP_FINUFFT_USE_CPU=OFF`（或扩展没有 CPU 后端），CPU 数组使用
`warp_finufft._reference` 的 direct-DFT fallback。它没有额外 native 依赖，
是精确的，但复杂度为 O(KQ)。分派是自动的：

```python
import warp as wp
import warp_finufft as wf

x = wp.array(points, dtype=wp.float64, device="cpu")
f = wp.array(coefficients, dtype=wp.vec2d, device="cpu")
out = wf.nufft2(f, x)          # 有 CPU FINUFFT 就用，否则 direct DFT
```

`wf.backend_info()` 返回 `{"cuda": bool, "cpu": bool, ...}`，应用可以显式选择。

## 运行时检查

```python
import warp_finufft as wf
print(wf.backend_info())
```

CPU-only 构建中 `cuda=False`；CUDA 构建没有 CPU 后端时 `cpu=False`。缺失后端
会走 fallback，而不是 import 时崩溃。

## CI

`.github/workflows/ci.yml` 在 Linux 上跑 CPU 构建/测试路径。CUDA wheel
构建较重且需要匹配的 toolkit；在 CUDA 构建机或 self-hosted GPU runner 上使用
`scripts/build_cuda_wheel.sh`。
