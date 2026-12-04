# jax-finufft 实现笔记

上游参考：jax-finufft **1.3.1**。

## 1. 这个包到底是什么

jax-finufft 是一个很薄的 JAX 绑定，不是 NUFFT 实现：

```text
src/jax_finufft/
  ops.py        公开 nufft1/nufft2/nufft3，JVP/transpose，batch 规则
  lowering.py   MLIR lowering 到 XLA typed FFI
  shapes.py     广播 + 压平 leading dimensions
  options.py    Opts / NestedOpts 和 native 选项转换
lib/
  jax_finufft_cpu.cc   CPU XLA FFI 绑定
  jax_finufft_gpu.cc   CUDA XLA FFI 绑定
  kernels.cc.cu        GPU type-1/2/3 实现
  cufinufft_wrapper.*  typed cuFINUFFT plan helper
```

Python 侧大约 900 行；数值工作全部交给 FINUFFT/cuFINUFFT。

## 2. 公开 API

```python
nufft1(output_shape, source, *points, iflag=1,  eps=1e-6, opts=None)
nufft2(source, *points,               iflag=-1, eps=1e-6, opts=None)
nufft3(source, *points,               iflag=-1, eps=1e-6, opts=None)
```

默认值随类型不同：type 1 用 `iflag=+1`，type 2/3 用 `iflag=-1`。`eps`
默认 `1e-6`。

## 3. shape 和 batch 规则

`shapes.broadcast_and_flatten_inputs` 是移植时最容易漏掉的部分：

- 点数组彼此广播；
- source 的 leading dims 和输入点广播；
- 所有 leading/broadcast 维度压进 cuFINUFFT 的 `ntransf`；
- type 2 source 每个空间维度有一个模式轴，再加 leading batch 维；
  type 1/3 source 有一个点轴；
- source 缺少 series 轴时自动补一个 singleton：type 1/3 补
  `(..., 1, n_j)`，type 2 补一个 singleton 模式轴。

Phase 1 最初只支持无 batch 的 1D/2D type 2。Phase 2 已显式移植这个压平规则
并用测试固定，而不是依赖 Warp 的广播。

## 4. 选项

`options.Opts` 是 frozen dataclass，包含 CPU 和 CUDA 字段。两个转换方法：

- `to_finufft_opts()` 给 CPU
- `to_cufinufft_opts()` 给 CUDA

`NestedOpts` 按变换类型和 forward/backward 方向选择选项；
`unpack_opts(opts, finufft_type, forward)` 做选择。

CUDA 映射：

```text
modeord, gpu_upsampfac -> upsampfac, gpu_method, gpu_sort,
gpu_kerevalmeth, gpu_maxbatchsize, gpu_debug -> debug
```

jax-finufft 还会从 XLA 执行上下文设置 `gpu_stream` 和 `gpu_device_id`。

## 5. 自动微分

jax-finufft 为三种变换都定义了 custom JVP：

- type 1：对点求导使用频率因子；
- type 2：对系数求导是另一次 type-2；对点求导使用频率因子；
- type 3：涉及源点、目标频率和系数；
- transpose（VJP）把 type 2 映射到 type 1，反之亦然。

`wp.Tape` 看不到外部 cuFINUFFT 调用。Phase 4 已加入显式 JVP 规则和
source-coefficient VJP；point-coordinate VJP 仍未实现。

## 6. GPU 执行顺序

CUDA 实现对每个 plan 的顺序：

1. 从 primitive 属性构造 `cufinufft_opts`；
2. 在 options 中写入 stream 和当前 device；
3. `makeplan` 一次；
4. 每个 batch item：`setpts`，然后 `execute`；
5. 同步 stream；
6. `destroy` plan；
7. 检查 `cudaGetLastError`。

这是有用的基线，但 Warp 绑定不应把无条件同步放进热路径。我们只在 plan
析构时同步，其他时候依赖 stream 顺序。

## 7. 构建和打包

- build backend：scikit-build-core + nanobind。
- `libnanobind` 和 XLA FFI headers 编译进扩展。
- FINUFFT 是 `vendor/finufft` 下的 git submodule。
- CPU 和 CUDA 扩展是两个独立模块（`jax_finufft_cpu`、
  `jax_finufft_gpu`）；CUDA 模块只在 `JAX_FINUFFT_USE_CUDA=ON` 时构建。
- Python 包无条件 import CPU 模块，所以 JAX 包必须总是有 CPU 构建。
  Warp 绑定可以避免这一点：native 模块可选，缺失时回退 direct DFT。

## 8. 我们复用和改变的部分

复用：

- 公开函数名、默认值和 `Opts` 字段名；
- typed plan wrapper 结构；
- type-2 `execute(out, modes)` 顺序；
- `modeord` 和 `iflag` 约定。

为 Warp 改变：

- 数组是 `wp.array`；复数是 `vec2f`/`vec2d`；
- 没有 JAX primitive/JIT/vmap；主机侧编排 launch；
- 没有隐式多平台 dispatch；
- CPU FINUFFT 可选，不是强制 CPU 模块；
- CPU 数组且没有 CPU backend 时使用 direct DFT fallback；
- plan cache key 包含 stream 和 device，因为 cuFINUFFT 2.6 在建 plan 时
  固定两者。

## 9. Warp 移植的坑

- 不要假设 `wp.Tape` 能穿过 cuFINUFFT 求导。
- 不要把 `wp.vec2f` 指针传给 double 版 cuFINUFFT。
- 不要在 stream 或 device 之间复用 plan。
- 不要随便加一个 leading batch 轴就当作 batch；cuFINUFFT 要求连续的 batch
  块压进 `ntransf`。
- 记住 Fortran 顺序：2D/3D 要反转 `n_modes` 和点轴，但不要转置 source。
- 不要把 jax-finufft 的无条件同步直接搬进热路径而不测量。
- `eps` 在 API 中仍是请求容差，即使 fallback 路径是精确的。
