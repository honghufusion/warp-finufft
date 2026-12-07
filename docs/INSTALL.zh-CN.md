# 安装与 wheel 变体

`warp-finufft` 构建两个可选的 Python 扩展模块：

* `_warp_finufft_cuda` —— CUDA / cuFINUFFT 后端
* `_warp_finufft_cpu`  —— FINUFFT CPU 后端

同一个 wheel 可以同时包含这两个模块。CUDA 数组走 cuFINUFFT，CPU 数组走
FINUFFT；当对应 native 模块无法加载时，使用 `warp_finufft._reference` 的
direct-DFT fallback。

## 已发布的 wheel

首发只支持 Python 3.12、3.13、3.14 的 Linux x86_64：

| 平台 | 内容 | 说明 |
|---|---|---|
| Linux x86_64 `manylinux_2_28` | `_warp_finufft_cuda` + `_warp_finufft_cpu` | CUDA 模块需要 CUDA 12 运行库；CPU 模块使用 DUCC0 |
| 源码分发 | 构建所需 `vendor/finufft` 子集 | 可从源码构建受支持的组合 |

macOS、Linux aarch64、Windows、PyPy、musllinux、free-threaded Python 和
CUDA 13 不在首发 hosted wheel 矩阵中；在依赖可满足的情况下仍可从源码构建。

安装默认二进制：

```bash
pip install warp-finufft
```

在 Linux x86_64 上，CUDA 模块需要 CUDA 12 运行库。可以使用系统 CUDA 12，
也可以从 PyPI 安装运行库：

```bash
pip install 'warp-finufft[cuda12]'
```

`cuda12` extra 会安装 `nvidia-cuda-runtime-cu12` 和 `nvidia-cufft-cu12`。
`warp_finufft` 在导入 CUDA 扩展前会预加载这些库，因此不需要设置
`LD_LIBRARY_PATH`。

支持的显卡：compute capability 8.9 及以上，即 Ada Lovelace 及更新的架构
（RTX 40 系、L4/L40、H100/H200、B100/B200、RTX 50 系、RTX PRO 6000
Blackwell）。Blackwell 显卡还需要 CUDA 12.8+ 运行时。CUDA 模块不兼容更老的
显卡（Turing、Ampere、Volta）：kernel 在启动时会报 "no kernel image" 错误。
在这类机器上请改用 CPU device，CPU 模块仍然可用。

## 源码构建依赖

- Python 3.12、3.13 或 3.14
- `warp-lang >= 1.19`
- CMake >= 3.24
- nanobind >= 2.9
- scikit-build-core >= 0.11
- setuptools-scm >= 8
- CUDA 后端需要 CUDA toolkit 12.x
- CPU 后端需要 FFTW3 开发库 **或** DUCC0
- C++17 编译器

## CPU + CUDA 合并构建（默认）

```bash
git submodule update --init --recursive
pip install -e '.[test]'
```

等价于：

```cmake
WARP_FINUFFT_USE_CUDA=ON
WARP_FINUFFT_USE_CPU=ON
```

CUDA 后端从 vendored FINUFFT 子模块构建。CPU 后端默认使用 FFTW；设置
`WARP_FINUFFT_USE_DUCC0=ON` 可改用 DUCC0，避免 GPL FFTW 依赖。

构建可分发的合并 wheel：

```bash
./scripts/build_wheel.sh
```

构建标准源码包：

```bash
./scripts/build_sdist.sh
```

发布 wheel 时应显式设置 `CMAKE_CUDA_ARCHITECTURES`（PyPI 构建使用 `all`），
不要使用 `native`。

## CPU-only 构建

```bash
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON \
  -C cmake.define.WARP_FINUFFT_USE_DUCC0=ON
```

或：

```bash
./scripts/build_cpu_wheel.sh
```

CPU wheel 使用 DUCC0，因此不打包也不依赖 FFTW。发布 wheel 默认关闭 OpenMP；
如果需要本地多线程 CPU 构建，可打开 `WARP_FINUFFT_USE_OPENMP=ON`，前提是平台
提供 OpenMP 运行库。

## CUDA-only 构建

```bash
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=ON \
  -C cmake.define.WARP_FINUFFT_USE_CPU=OFF
```

或：

```bash
./scripts/build_cuda_wheel.sh
```

## direct-DFT fallback

如果两个 native 模块都不可用，CPU 和 CUDA 数组都会走 direct-DFT fallback。
它精确但复杂度为 O(KQ)，只适合小问题或缺少对应 native 后端的机器：

```python
import warp as wp
import warp_finufft as wf

x = wp.array(points, dtype=wp.float64, device="cpu")
f = wp.array(coefficients, dtype=wp.vec2d, device="cpu")
out = wf.nufft2(f, x)  # 有 CPU FINUFFT 就用，否则 direct DFT
```

## 安装的 FINUFFT 文件

和 `jax-finufft` 一样，wheel 会把构建出的 FINUFFT CMake package 安装到 Python
包内部：

```text
warp_finufft/
├── _warp_finufft_cuda...so
├── _warp_finufft_cpu...so
├── include/
├── lib/
│   ├── libfinufft.a
│   ├── libcufinufft.a          # CUDA wheel
│   └── cmake/finufft/
└── share/
    ├── finufft/examples/
    └── licenses/finufft/
```

Python API 本身不需要这些文件。它们用于下游 CMake 项目从已安装包中查找
FINUFFT：

```cmake
set(FINUFFT_DIR "${Python_SitePackages}/warp_finufft/lib/cmake/finufft")
find_package(finufft REQUIRED)
```

## 运行时检查

```python
import warp_finufft as wf
print(wf.backend_info())
```

关键字段：

* `cuda_module` —— `_warp_finufft_cuda` 是否成功加载
* `cpu_module`  —— `_warp_finufft_cpu` 是否成功加载
* `cuda` —— 当前是否能看到 CUDA 设备
* `cpu` —— CPU FINUFFT 后端是否可用
* `cuda_error` / `cpu_error` —— 模块加载或驱动错误（如存在）

缺失模块会走 fallback，而不是在 import 时崩溃。在没有 CUDA 运行库的机器上，
`cuda_module` 为 `False`，但 `cpu_module` 仍然可以是 `True`。

## CI 分工

* `.github/workflows/ci.yml` 是快速开发检查：在 Linux 上构建 CPU-only DUCC0
  路径，支持 Python 3.12/3.13/3.14，并做 clean-room sdist 安装。它不构建
  CUDA wheel。
* `.github/workflows/wheels.yml` 是发布/构建 workflow：用 `cibuildwheel` 构建
  Linux x86_64 的 CPU + CUDA 合并 wheel 矩阵和 sdist，并在 exact version tag
  时上传 TestPyPI/PyPI。

打 tag 前应在 GPU 主机上完整验证 CUDA 正确性；见 `RELEASING.md`。
