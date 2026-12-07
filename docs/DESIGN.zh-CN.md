# warp-finufft 设计说明

English version: [`DESIGN.md`](DESIGN.md).

## 1. 定位

`warp-finufft` 是 **cuFINUFFT 的 Warp 绑定**，不是 NUFFT 算法的重写。

```text
用户代码
  └── warp_finufft.nufft1/2/3          Python API，签名对齐 jax-finufft
        └── warp_finufft._backend      native / fallback 分派
              ├── _warp_finufft_cuda   可选 nanobind CUDA 扩展
              │     └── cufinufft      FINUFFT 2.6.0 的 CUDA 后端
              │           ├── spread / interp CUDA kernels
              │           └── cuFFT（oversampled FFT）
              └── _warp_finufft_cpu    可选 nanobind CPU 扩展
                    └── finufft        FINUFFT 2.6.0 的 CPU 后端（FFTW 或 DUCC0）
```

设计原则：

1. **算法不重写**。spreading、deconvolution、type-3 都交给 cuFINUFFT。
2. **接口对齐 jax-finufft**。函数名、参数顺序、默认值、`Opts` 字段尽量一致。
3. **CUDA 优先**。默认构建只绑定 cuFINUFFT。FINUFFT CPU 是可选后端；
   没有它时，CPU 走直接 DFT fallback。
4. **不隐藏生命周期**。plan、stream、device 的所有权在文档中写清楚。
5. **value path 与显式 AD**。`wp.Tape` 无法自动穿过外部调用，应提供显式规则，而不是制造“看起来可微”的假象。

---

## 2. 公开 API

`jax_finufft` 1.3.1 的公开函数只有三个：

```python
nufft1(output_shape, source, *points, iflag=1,  eps=1e-6, opts=None)
nufft2(source, *points,               iflag=-1, eps=1e-6, opts=None)
nufft3(source, *points,               iflag=-1, eps=1e-6, opts=None)
```

对应的数学定义（与 jax-finufft 一致）：

| 类型 | 输入 | 输出 |
|---|---|---|
| type-1 | 非均匀点 `x_j`、系数 `c_j` | 均匀模式 `f_k = Σ_j c_j exp(iflag·i·k·x_j)` |
| type-2 | 均匀模式 `f_k`、非均匀点 `x_j` | 点值 `c_j = Σ_k f_k exp(iflag·i·k·x_j)` |
| type-3 | 源点 `x_j`、系数 `c_j`、目标频率 `s_k` | `f_k = Σ_j c_j exp(iflag·i·s_k·x_j)` |

### 2.1 与 jax-finufft 的差异

| 项目 | jax-finufft | warp-finufft |
|---|---|---|
| 数组 | `jax.Array` | `wp.array` |
| 复数 | `complex64/128` | `wp.vec2f/vec2d`（实部/虚部交错） |
| 执行 | JAX primitive / JIT | Python 入口 + CUDA launch |
| batch | `shapes.py` 广播后压平 | 同样规则，已在 `shapes.py` 实现 |
| AD | `custom_jvp` + transpose | 显式 `jvp*`/`vjp*`；source-coefficient VJP（point VJP 未实现） |
| stream | XLA platform stream | `wp.get_stream()` |
| CPU | FINUFFT CPU | FINUFFT CPU（可选）或直接 DFT fallback |

`wp.vec2d` 的内存布局是 `(real, imag)` 交错，和 `cuDoubleComplex` 一致，
所以 native 层可以直接把 `wp.array.ptr` 交给 cuFINUFFT，不需要拷贝。

### 2.2 `Opts`

`warp_finufft.options.Opts` 保留 jax-finufft 的字段名和默认值；CUDA 后端
只读取以下字段：

```text
modeord, gpu_upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
gpu_maxbatchsize, gpu_debug
```

plan 还会接收 `gpu_device_id` 和 `gpu_stream`，但它们是 native plan 参数，
不是 `Opts` 字段。

注意：cuFINUFFT 2.6 的默认 `upsampfac` 是 0（auto），而 jax-finufft 的
`Opts.gpu_upsampfac` 默认是 2.0。`warp-finufft` 为可移植性保留 jax-finufft
默认值；除非调用方覆盖，native plan 收到 2.0。

CPU-only 字段（`nthreads`、`fftw`、`spread_*`）保留是为了接口兼容，
CUDA 路径忽略。

---

## 3. native 层设计

### 3.1 文件

```text
csrc/
├── bindings.cpp             nanobind 模块：backend_info、Plan、CpuPlan
├── plan.*                   CUDA Plan：type 1/2/3、ntrans
├── cpu_plan.*               FINUFFT CPU Plan
├── cufinufft_wrapper.*      CUDA typed plan helpers
└── finufft_wrapper.*        CPU typed FINUFFT helpers
```

`cufinufft_wrapper` 参考 `jax-finufft` 的同名文件，做两件事：

1. 用模板把 `float` / `double` 分派到 `cufinufftf_*` / `cufinufft_*`。
2. 把 `std::complex<T>*` 重新解释为 `cuFloatComplex*` / `cuDoubleComplex*`。

### 3.2 plan 生命周期

```text
PlanCache.get(key)
  ├── 命中：plan.setpts(points)
  └── 未命中：
        makeplan(type, dim, n_modes, iflag, ntrans, eps, opts)
        setpts(points)
  execute(plan, source, out)
```

`PlanCache` key 必须包含：

```text
(type, dim, n_modes, n_transforms, iflag, eps, dtype,
 modeord, gpu_upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
 gpu_maxbatchsize, gpu_debug, device_id, stream)
```

原因：

- `n_modes` / `eps` / `iflag` / `modeord` 在 `makeplan` 时固定。
- cuFINUFFT 2.6.0 的 `gpu_stream` 只在 `makeplan` 的 `opts` 里生效，
  没有 `cufinufft_setstream`。
- `gpu_device_id` 决定 plan 所属设备。

### 3.3 `setpts` 与移动点

移动查询点每次迭代都会变，但 `n_modes`、`eps`、`dtype`
不变。因此：

- plan 按 `(shape, eps, ...)` 缓存；
- 每次调用只 `setpts` + `execute`；
- `setpts` 内部可能排序/分配，性能要单独 benchmark；
- 不要把 `makeplan` 放进每次调用的热路径。

Python cache 由可重入锁保护。plan key 包含 device 和 stream，因此 `cuda:0`
和 `cuda:1` 不会共享 plan。plan 本身不支持两个线程同时 execute；线程安全的是
cache。

### 3.4 stream 与 CUDA graph

Warp 侧：

```python
stream = wp.get_stream(device)
# 把 stream.cuda_stream（以及 device ordinal）传给 native plan。
# Python `Opts` 没有 gpu_stream 字段。
```

注意：

- 如果调用方使用 `wp.ScopedStream` 切换到别的 stream，旧 plan 的
  `gpu_stream` 不再匹配，必须重建或 cache key 加 stream。
- `makeplan` 里可能有分配和 Thrust 调用，不要放进 CUDA graph capture。
  Python 层会检测 `stream.is_capturing`，如果所需 plan 未缓存就报错。
- 在 CUDA 12.9 的实测中，plan 先在 capture 外 warmup 后，`setpts` /
  `execute` **可以** capture。测试会 capture 一次 type-2 调用、回放 graph
  并与 oracle 对拍。
- 如果未来 cuFINUFFT 构建不支持 capture，文档中的 fallback 是普通
  non-captured 调用；plan cache 和 stream key 不变。

### 3.5 错误处理

cuFINUFFT 的 C API 返回 `FINUFFT_ERR_*` 整数。native 层必须：

- 检查 `makeplan` / `setpts` / `execute` 返回值；
- 转换为 `std::runtime_error` 或自定义异常；
- 在异常路径上 `destroy` 已创建的 plan；
- 不把半初始化的 plan 放进 cache。

### 3.6 硬化

- **cache 上界。** CUDA 和 CPU plan cache 各最多 64 项；溢出时淘汰最旧项。
  `clear_plan_cache()` 可显式释放所有缓存 plan。
- **Stream 生命周期。** 缓存 plan 可能引用 scoped stream；Python cache 保留
  `wp.Stream` 对象，确保 native plan 析构里的 `cudaStreamSynchronize` 不会
  遇到已释放句柄。
- **3D double。** `gpu_method == 0`（auto）时，3D double plan 使用
  `gpu_method = 1`（nonuniform-points driven，non-shared-memory），与
  jax-finufft 的 fallback 一致。
- **非有限点。** 不在 device 上预检，NaN 会传播。需要有限输入时由调用方先
  校验。
- **Fork。** CUDA plan 不是 fork-safe。继承非空 plan cache 的进程会得到明确
  `RuntimeError`；使用 `spawn` 或 fork 前清空 cache。

---

## 4. 数组与 dtype 约定

### 4.1 复数

Warp 没有 scalar complex type。约定：

| 精度 | 复数 dtype | 点坐标 dtype | cuFINUFFT |
|---|---|---|---|
| single | `wp.vec2f` | `wp.float32` | `cufinufftf_*` |
| double | `wp.vec2d` | `wp.float64` | `cufinufft_*` |

Python 入口检查：

- `source.dtype` 是 `wp.vec2f` 或 `wp.vec2d`
- 所有 `points[i].dtype` 与 source 精度一致
- 数组在同一个 device
- 连续内存（`wp.array` 默认连续；如果支持 slice，需要显式检查 stride）

### 4.2 shape 与广播

三种变换都支持 1D/2D/3D 和 leading batch 维。leading shape 是 source leading
shape 与所有 point leading shape 的广播结果：

```text
output_shape = broadcast(source leading shape, all point leading shapes)
               + transform extra axes
```

extra axes 对 type 1 是输出模式，对 type 2 是非均匀点，对 type 3 是目标频率。
所有 point 数组都是 singleton 或缺失的轴就是 `ntrans` 轴；这些 transform 共享
点。source 数组不做转置。

`shapes.broadcast_and_flatten_inputs` 记录 byte strides 并计算指针偏移，
因此广播不需要物化拷贝。当 source/output/target 的 transform block 连续时，
使用一个 `ntrans > 1` 的 plan；否则 Python 层按 transform block 循环，使用
`ntrans = 1`。非连续数组会显式拒绝，而不是静默拷贝。

### 4.3 `modeord`

`jax_finufft` 的默认 `modeord=0` 是 CMCL 风格（频率从 `-n//2` 到
`(n-1)//2`），`modeord=1` 是 FFT 风格（0..n//2-1，然后负频率）。
cuFINUFFT 的 `cufinufft_opts.modeord` 使用同样的约定。type-1/type-2 测试
（包括 2D）固定了这个行为。

### 4.4 Fortran 顺序

cuFINUFFT 把模式数组当作 Fortran 顺序（第一维最快）。2D 时 Python 层在调用
native plan 前会同时反转点数组和 `n_modes`，源数组本身不转置。这与
jax-finufft 的 `lowering.py` 一致，并由 2D parity 测试覆盖。

### 4.5 显式自动微分

`wp.Tape` 只记录 Warp kernel launch，看不到外部 cuFINUFFT 调用。因此
`warp_finufft.autodiff` 提供显式规则：

- `jvp1`、`jvp2`、`jvp3`：对 source、点坐标和（type 3）目标频率的切向；
- `vjp1`、`vjp2`、`vjp3`：对 source coefficient 的 cotangent。

JVP 使用与 jax-finufft 相同的项：切向变换加上每个点/目标方向的
`i * iflag * frequency` 加权变换。VJP 把 type 2 映射到 type 1、type 1
映射到 type 2（type 3 交换 source/target 点），与 jax-finufft 的
`transpose` 及其双线性复伴随约定一致。

点坐标 VJP 未实现。这与 jax-finufft 对点返回 `None` 的 transpose 一致，
也避免在没有 scatter/reduction kernel 时引入半成品。逐元素切向准备
（频率/点权重）目前用 NumPy，保证清晰；实际变换项仍走 native NUFFT。调用方可以
在需要点 VJP 之前继续使用现有稠密/解析转置。

---

## 5. 测试策略

### 5.1 参考实现

`tests/reference_dft.py` 用 NumPy 直接求和：

```python
f_k = sum_j c_j * exp(1j * iflag * (k @ x_j))
```

它慢，但没有近似误差，是 cuFINUFFT 的 oracle。

### 5.2 对拍层级

1. `warp_finufft` vs NumPy 直接 DFT
2. `warp_finufft` vs `jax_finufft`（相同输入、相同 `iflag/eps/modeord`）
3. 单双精度互相对拍（容差按 dtype）
4. 边界：`n_j=1`、`n_modes=1`、非整数点、负坐标、极端 `eps`

### 5.3 性能测试

单独放 `benchmarks/`，不混在单元测试里。记录：

- `K`（模式数）、`Q`（点数）、`ntrans`
- `eps`
- plan cache 命中/未命中
- `setpts` 和 `execute` 分开计时
- 与 direct-sum、`jax_finufft` 的对比

---

## 6. 构建与依赖

### 6.1 依赖

- `warp-lang >= 1.17`
- `numpy >= 1.24`
- CUDA toolkit（12.x；CUDA 13 另行验证）
- CMake ≥ 3.24
- nanobind ≥ 2.9
- scikit-build-core ≥ 0.11
- 可选 CPU 后端：FFTW3（double + single）和 OpenMP；可用
  `FINUFFT_USE_DUCC0` 替代 FFTW3

### 6.2 FINUFFT

`vendor/finufft` 是 git submodule，固定到 v2.6.0：

```bash
git submodule update --init --recursive
```

`CMakeLists.txt` 当前设置：

```cmake
FINUFFT_USE_CPU=OFF          # WARP_FINUFFT_USE_CPU，可选
FINUFFT_USE_CUDA=ON          # WARP_FINUFFT_USE_CUDA
FINUFFT_STATIC_LINKING=ON
```

默认 wheel 只带 CUDA 后端，不引入 FFTW。`WARP_FINUFFT_USE_CPU=ON`
会加入 FINUFFT CPU 和 FFTW3 依赖，适合单独的 CPU wheel 或纯 CPU 环境。
没有构建 CPU FINUFFT 时，CPU 路径使用直接 DFT fallback。`KQ` 比较是调用方
在 direct sum 与 FINUFFT 之间选择时的建议，不是自动运行时分派。

### 6.3 为什么用静态链接

- 与 `jax-finufft` 的做法一致；
- wheel 不需要额外安装 `libcufinufft.so`；
- 代价是编译时间较长，且需要 `CMAKE_CUDA_SEPARABLE_COMPILATION=ON`。

生产 wheel 如果遇到符号/ABI 问题，可以切到 shared linking，再在
`auditwheel` 阶段打包 `.so`。

### 6.4 CPU 分派与打包

`WARP_FINUFFT_USE_CPU=ON` 时 CPU 路径使用 `CpuPlan`，key 包含同样的
shape/dtype/options 以及 CPU 专属选项（`nthreads`、`fftw`、`spread_*`）。
如果 native CPU 后端缺失，同一套公开函数回退到 `_reference`。运行时选择：

```text
CUDA 数组 + CUDA 后端 -> cuFINUFFT
CPU 数组 + CPU 后端   -> FINUFFT CPU
其它                  -> direct-DFT fallback
```

CPU/CUDA wheel 分开，避免 CUDA 用户被迫安装 FFTW：
`scripts/build_cuda_wheel.sh` 和 `scripts/build_cpu_wheel.sh`。CI 在 Linux
上构建并测试 CPU/FINUFFT 路径；CUDA 13 暂不在测试矩阵。详见
`docs/INSTALL.md` 和 `docs/COMPATIBILITY.md`。

---

## 7. 与 Warp 应用的接入点

当 Warp 应用已经持有 Fourier 系数和非均匀求值点时，可以直接调用
`warp_finufft.nufft2`。

替换现有 direct-sum 求值时：

1. 保持 `nufft2` 的输入输出形状与 `jax_finufft` 一致；
2. CPU 上如果构建了 FINUFFT CPU 且 `KQ` 超过实测阈值，用 FINUFFT CPU；
   否则走 direct-sum。这是调用方策略，不是库内自动分派。CUDA 上走
   `warp_finufft`；
3. 用 benchmark 决定是否把现有求值路径换成 NUFFT；
4. 梯度路径继续用应用现有的稠密矩阵/解析导数，直到需要 point-coordinate
   VJP；source-coefficient JVP/VJP 现在已经可用。

---

## 7.1 性能

`benchmarks/REPORT.md` 是 Phase 7 的权威记录。在测试 GPU（RTX PRO 6000
Blackwell，CUDA 12.9，Warp 1.19.0，FINUFFT 2.6.0）上，CUDA type-2 core
case 约 0.10–0.46 ms，type-1 约 0.15–0.52 ms，type-3 约 0.96–5.69 ms。
Stress case 在 3D 达到 `K=256^3`、2D 达到 `K=4096^2`，采样结果均在 25 ms
以内。`ntrans=4` 约为单次 transform 的 2.9 倍；`K=1e6` 时 `ntrans=64`
约为 56 倍。受控 K/Q 扫描在高端呈次线性（log-log 斜率约 0.5–0.7），
不是线性；64× batch 的成本是单次的 16.7 倍。正确性、CPU/GPU 交叉点、
规模图、plan 生命周期、注意事项和原始数据见报告。

## 8. 已解决的决定与剩余问题

已解决：

- `gpu_stream` 不能在 plan 创建后切换；cache key 包含 stream。
- warmup 后 `setpts` / `execute` 可以 CUDA-graph capture；plan 必须在
  capture 外创建（Phase 3）。
- 请求自动方法时，3D double 使用 `gpu_method=1`，避开 shared-memory 限制
  （Phase 6）。
- `vmap`/batch 规则：广播 leading shape，用指针 stride 元数据，单例点轴在
  block 连续时放进 `ntrans`（Phase 2）。
- 交叉点：`KQ≈16.8M` 时 FINUFFT CPU 比 NumPy direct DFT 快 1,060–3,187 倍；
  朴素 GPU direct sum 在 `KQ=65,536` 以上已经落后。测量范围内未观察到
  direct-sum 交叉点（Phase 7）。
- plan 生命周期：core case 中冷 plan/first call 约 1–2 ms；warm cache 复用
  很关键（Phase 7）。
- double `jax-finufft` 对比：包含 Python/JAX dispatch 时，cuFINUFFT 快
  2.7–30.2 倍（Phase 7）。CPU 上 warp-finufft 比 JAX 快 64–1,503 倍，
  比 NumPy 快 433–2,864 倍（实测 case）。

剩余问题：

- 如果启用 CPU FINUFFT，用 FFTW3 还是 DUCC0？FFTW3 是默认选择，但它是
  GPLv2+；DUCC0 避开该许可证，但增加另一个 C++ 依赖。
- 并发多 GPU 扩展、单精度 JAX 对比和 stream/graph 计时仍为后续工作。
