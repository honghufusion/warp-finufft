# FINUFFT / cuFINUFFT 实现笔记

上游：FINUFFT **2.6.0**（`vendor/finufft`）。

## 1. 两个库，一套接口形状

FINUFFT 构建两个相互独立的库：

- `libfinufft` —— CPU，FFTW3 或 DUCC0，可选 OpenMP。
- `libcufinufft` —— CUDA，cuFFT 加自写 spread/interp kernel。

CUDA 库**不**依赖 CPU 库。`FINUFFT_USE_CPU` 和 `FINUFFT_USE_CUDA` 是独立的
CMake 选项，因此 CUDA-only wheel 不需要 FFTW。

两者都暴露同样的四步 guru 接口：

```text
default_opts(opts)
makeplan(type, dim, n_modes, iflag, n_transf, eps, &plan, &opts)
setpts(plan, M, x, y, z, N, s, t, u)
execute(plan, c, fk)
destroy(plan)
```

也有 one-shot 接口（`cufinufft1d2`、`cufinufft2d2many` 等），但只有
plan 接口适合跨调用复用。

## 2. 变换类型和参数顺序

| 类型 | 含义 | `makeplan` 的 `n_modes` | `setpts` 参数 | `execute(c, fk)` |
|---|---|---|---|---|
| 1 | 非均匀点 → 均匀模式 | 输出模式 | 源点 `M`，`N=0` | `c`=源点，`fk`=模式 |
| 2 | 均匀模式 → 非均匀点 | 输入模式 | 求值点 `M`，`N=0` | `c`=输出点，`fk`=模式 |
| 3 | 非均匀点 → 非均匀频率 | 目标 `n_k` | 源点 `M` 和目标 `N`，`s/t/u` | `c`=源，`fk`=目标 |

`execute` 的参数顺序是 type 1/type 2 最容易写反的地方。type 2 中，点值是
**第一个**指针，模式是第二个。

`ntransf` 是 batch 大小。batch 模式假定连续块：`c` 和 `fk` 分别按
`n_j * n_transf` 和 `n_k_total * n_transf` 推进。

## 3. `iflag`、`modeord` 和 `eps`

- `iflag = +1` 使用 `exp(+i k·x)`，`iflag = -1` 使用 `exp(-i k·x)`。
- `modeord = 0` 是 CMCL/居中顺序：频率从 `-n//2 ... (n-1)//2`。
- `modeord = 1` 是 FFT 顺序：`0 ... n//2-1`，然后是负频率。
- `eps` 是请求的相对容差，不是严格误差上界。FINUFFT 根据它选择 kernel
  宽度和 oversampling；太小的值可能返回警告码 `1`
  （`FINUFFT_WARN_EPS_TOO_SMALL`），内部会做截断。
- `upsampfac = 0` 表示自动（FINUFFT 2.6 默认）。`2.0` 是常用的显式值。

CPU 和 GPU 库使用相同的约定，因此 CPU/GPU 的 parity 预期在 `eps` 量级。

## 4. 内存和 dtype

- 复数数组按 `(real, imag)` 交错、C 顺序存储，对应 `cuDoubleComplex` /
  `cuFloatComplex`。Warp `vec2d` / `vec2f` 布局相同，因此不需要拷贝。
- double 变换的点坐标必须是 `double`，single 必须是 `float`；不允许混用。
- `n_modes` 是 `int64_t[3]`，未使用的维度忽略。
- 变换域是一个 `2π` 周期；点可以超出，但相位约定由调用方负责。

### 4.1 Fortran 顺序的模式数组

FINUFFT 的文档把模式数组描述为 Fortran 风格：第一个变换维度最快，然后
第二、第三。因此，形状为 `(n_k1, n_k2)` 的 row-major NumPy/Warp 数组在
调用 native 库时，需要把**点数组和 `n_modes` 都反过来**。源数组本身不转置；
只反转轴和点顺序就够了。

jax-finufft 在 `lowering.py` 里就是这样做的：

```python
n_k_full[:ndim] = n_k[::-1]
points_fortran = points[:ndim][::-1] + points[ndim:][::-1]
```

1D 中反转是 no-op，所以很容易忽略；2D 中如果只反转其中一个，结果会表现成
转置/错位。

## 5. plan 生命周期和开销

- `makeplan` 分配 FFT plan 和内部 workspace；它是昂贵的初始化步骤。
- `setpts` 更新非均匀点，可能排序/重新分配，必须和 `execute` 分开计时。
- `execute` 在 plan 的 stream 上排队执行。
- `destroy` 释放 plan。不要在 plan 的 stream 还有未完成工作时销毁；需要
  同步或做顺序保证。
- cuFINUFFT 2.6 在 **makeplan 时**读取 `opts.gpu_stream` 和
  `opts.gpu_device_id`。没有 `cufinufft_setstream`。所以换 stream 或换设备
  必须重建 plan。

## 6. CUDA 专属选项

目前从 `Opts` 映射的字段：

- `modeord`
- `gpu_upsampfac` -> `upsampfac`
- `gpu_method`（0 auto，1 nonuniform-points driven，2 shared memory，
  3 output driven）
- `gpu_sort`
- `gpu_kerevalmeth`
- `gpu_maxbatchsize`
- `gpu_debug` -> `debug`

native plan 还会接收 `gpu_device_id` 和 `gpu_stream`；它们是 plan 参数，
不是 `Opts` 字段。

已知 cuFINUFFT 行为：

- 3D double 默认方法可能耗尽 shared memory；jax-finufft 在 `dim > 2` 时
  回退到 `gpu_method = 1`。
- `gpu_stream` 是以 `void*` 保存的裸 `cudaStream_t`。
- CUDA 库内部使用 CCCL/Thrust/CUB；构建需要匹配的 CUDA toolkit 和受支持的
  主机编译器。

## 7. 错误和警告

返回码来自 `finufft_errors.h`：

- `0` 成功
- `1` 警告（`FINUFFT_WARN_EPS_TOO_SMALL`）
- `> 1` 错误

wrapper 把 `> 1` 转成异常，把 `1` 当作警告接受。错误路径必须销毁已部分
创建的 plan。

## 8. 构建注意

- `FINUFFT_USE_CPU=ON` 会引入 FFTW3（`fftw3`、`fftw3f`，可选 OpenMP
  变体）或 DUCC0。
- FFTW3 是 GPLv2+；二进制分发时要注意。DUCC0 是替代方案，但增加另一个
  C++ 依赖。
- `FINUFFT_STATIC_LINKING=ON` 方便做 wheel，但构建时间更长。
- 链接进 Python 扩展需要 `FINUFFT_POSITION_INDEPENDENT_CODE=ON`。
- CUDA 构建在把静态 `libcufinufft` 链接进 shared module 时，需要
  `CMAKE_CUDA_SEPARABLE_COMPILATION=ON`。

## 9. 值得显式测试的坑

- type-2 `execute` 参数顺序；
- 偶数和奇数模式数下的 `modeord`；
- real/one-sided 数据的 Nyquist 处理；
- `eps` 警告和错误的区分；
- plan 的 stream/device 不匹配；
- float 和 double 点坐标；
- 1D `setpts` 必须给 `y`/`z` 传 `nullptr`；
- 2D 源形状 `(n_k1, n_k2)` 和点数组 `(n_j,)`；
- 同一 plan 重复 `setpts`。
