# warp-finufft 任务清单

English version: [`TASKS.md`](TASKS.md).

> 目标：用 Warp 的数组和流绑定 cuFINUFFT，公开接口与
> `jax-finufft` 1.3.1 对齐，使现有 JAX 调用方可以只替换 import 和数组类型。
>
> 上游基线：
>
> - `jax-finufft` **v1.3.1**（公开 API 与选项布局的参考实现）
> - `finufft` **v2.6.0**（git submodule，commit
>   `dba30cc661af060250d1720f79e7828f0489976a`）

状态标记：`[ ]` 未开始，`[~]` 进行中，`[x]` 完成。

## 测试先行

目标明确，因此每个阶段都先写测试：

1. 先为要做的行为补上 oracle/reference 测试；
2. 运行测试，确认它是因为正确的原因失败；
3. 做最小实现让测试通过；
4. 再补 parity 和性能检查，然后进入下一阶段。

`tests/reference_dft.py` 的直接 DFT 就是第一个测试资产。`wp.Tape` 和
CUDA graph 的行为也要显式测试，因为它们出错时往往是静默的，不会表现为
数值误差。

---

## Phase 0 — 仓库、依赖、构建骨架

**目标**：仓库可以配置、编译出一个可导入的 `_warp_finufft` 扩展；
数值接口在这一阶段仍是 stub，但 API、选项、文档和构建边界已经固定。

- [x] 新建独立 git 仓库 `warp-finufft-v0.0.1-dev.git`
- [x] 下载并解压 `jax-finufft` v1.3.1 作为参考
- [x] 添加 `vendor/finufft` 子模块并固定到 v2.6.0
- [x] `pyproject.toml`（scikit-build-core + nanobind + warp-lang）
- [x] `CMakeLists.txt`（FINUFFT 子目录、CUDA、nanobind 扩展）
- [x] `src/warp_finufft/` 包骨架：`ops`、`options`、`_backend`、`shapes`
- [x] `csrc/`：nanobind 入口 + cuFINUFFT typed wrapper
- [x] 可选 FINUFFT CPU 构建开关和后端发现
- [x] `docs/TASKS.md`、`docs/DESIGN.md`
- [x] `README.md`、`LICENSE`、`NOTICE`、`.gitignore`

**验收**

- `git submodule status` 显示 `vendor/finufft` 在 `v2.6.0`。
- `python -c "import warp_finufft; print(warp_finufft.__version__)"` 可运行。
- 构建后 `warp_finufft.backend_info()` 返回 `native=True` 且能报告 CUDA
  设备数和 cuFINUFFT 版本。
- `nufft1/2/3` 的签名、默认值与 `jax_finufft.ops` 一致。

---

## Phase 1 — Type-2 MVP（1D/2D，value path）

**目标**：先覆盖 1D/2D type-2 的典型场景：`nufft1d2r` / `nufft2d2r`，
给定一组 Fourier 系数，在一批非均匀点上求值。先不做 AD，不做 3D，
不做广播 batch。

- [x] `Opts` → `cufinufft_opts` 的字段映射（`modeord`、`gpu_upsampfac` →
      `upsampfac`、`gpu_method`、`gpu_sort`、`gpu_kerevalmeth`、
      `gpu_maxbatchsize`、`gpu_debug` → `debug`）；`gpu_device_id` 和
      `gpu_stream` 作为 native plan 参数单独传入
- [x] `Plan` RAII：`makeplan` / `setpts` / `execute` / `destroy`
- [x] Plan 生命周期与缓存
      key = `(type, dim, n_modes, n_transforms, iflag, eps, dtype,
      modeord, gpu_upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
      gpu_maxbatchsize, gpu_debug, device, stream)`
- [x] type-2 的 1D/2D 原生调用
- [x] Warp 数组布局：`wp.vec2f` / `wp.vec2d` 交错实虚部，
      校验连续性、dtype、device
- [x] stream：从 `wp.get_stream()` 取当前 CUDA stream，并传给 native plan；
      2.6.0 没有 `cufinufft_setstream`，因此 stream 变化必须重建 plan
- [x] `nufft2` Python 入口把 `wp.array.ptr`、shape、stride 传给 native
- [x] 错误码到 Python 异常的映射（`FINUFFT_ERR_*`）
- [x] 与 NumPy 直接 DFT 对拍：随机点、随机系数、`eps=1e-6..1e-12`
- [x] 与 `jax-finufft` 在相同输入上对拍（CPU 参考即可）
- [x] 文档：数组约定、stream、当前限制

**验收**

- 1D/2D type-2 与直接 DFT 的相对误差在 `eps` 量级。
- `nufft2(f, x)` 返回 `wp.array`，形状和 dtype 正确。
- 连续调用 1000 次复用同一个 plan，缓存不增长。
- 同一个 plan 在固定 stream 上复用；`setpts` 每步只更新点。
- 不引入主机端逐点拷贝；只允许最终结果 `.numpy()` 由调用方决定。

**验证记录**

`tests/test_phase1.py` 覆盖 1D/2D double、single、`iflag=+1`、`modeord=1`、
CPU fallback、改变点后复用 plan、1000 次重复调用、shape/dtype/device 校验
以及混合设备拒绝；phase 1 测试文件为 16 passed，全套为 129 passed。CUDA
后端与直接 DFT oracle 在 double `eps=1e-10`、single `eps=1e-5` 下一致。用相同 2D 输入与 `jax-finufft` 1.3.1（CPU 和
CUDA）手工对拍，结果也与同一个 oracle 一致。2D 调用前会反转点轴和
`n_modes`，因为 cuFINUFFT 使用 Fortran 顺序；见 `docs/ref/finufft.md`。

---

## Phase 2 — 完整接口（type 1/2/3，1D/2D/3D，batch）

**目标**：公开 API 的行为与 `jax_finufft` 一致，包括广播和 batch。

- [x] Type-1：`nufft1(output_shape, source, *points)`
- [x] Type-3：`nufft3(source, *points)`（源点 + 目标频率）
- [x] 1D/2D/3D 全部维度
- [x] `iflag`、`eps`、`modeord` 语义与 jax-finufft 对齐
- [x] `ntrans` 批处理：把可广播的 leading dimensions 压平
- [x] `shapes.broadcast_and_flatten_inputs` 的 Warp 版本
- [x] `NestedOpts` / `unpack_opts` 与 jax-finufft 对齐
- [x] 单精度 `vec2f` + `float32` 点坐标
- [x] 标量/非连续/空数组等边界情况
- [x] 对拍矩阵：3 类型 × 3 维度 × 单双精度 × 有/无 batch

**验收**

- 所有组合与直接 DFT 对拍通过。
- 与 `jax-finufft` 相同输入输出在 `eps` 量级一致。
- 广播规则有文档和测试，不依赖“碰巧能跑”。

**验证记录**

`tests/test_phase2.py` 覆盖 3 类型 × 3 维度 × 单双精度 × 有/无 batch 的完整
矩阵、共享点 `ntrans` batch、source/point 混合广播、`NestedOpts`、标量
`output_shape`、空数组、非连续数组拒绝和 CPU fallback。CUDA 环境全套测试为
129 passed。广播规则采用直觉定义：
`output_shape = broadcast(source leading shape, all point leading shapes) +
transform extra axes`；当 source/output/target 的块连续时，单例点轴会放进
`ntrans`，否则 Python 层按 transform block 循环。`tests/compare_jax_finufft.py`
是可选的上游对拍脚本；对 jax-finufft 1.3.1，type 1/2/3 在 1D/2D/3D 带 batch
下的最坏绝对误差为 `1.9e-9`。

---

## Phase 3 — Warp 集成、性能、CUDA graph

**目标**：让 `warp_finufft` 可用于生产热路径，而不是只能做单次 demo。

- [x] `wp.array` 零拷贝：直接使用 `.ptr`，不经过 NumPy
- [x] 与 Warp kernel 的 stream 顺序：调用前后不隐式同步
- [x] CUDA graph capture 兼容性评估
      - plan 创建在 capture 外
      - `setpts` / `execute` 是否可 capture
      - 不可 capture 时的降级路径
- [x] plan cache 的线程安全 / 多设备
- [x] `gpu_device_id` 与 `wp.get_device()` 对齐
- [x] 多 GPU：每设备独立 plan cache
- [x] benchmark：`K`、`Q`、`ntrans`、`eps` 扫描
- [x] 与 NumPy reference 的 direct-sum 交叉点；GPU direct-sum kernel 对比
      仅作为推荐
- [x] 与 `jax-finufft` 的端到端性能对比

**验收**

- 典型应用规模（K ~ 10²–10³，Q ~ 10³–10⁴）有可复现的 benchmark。
- 不在每次调用重新 `makeplan`。
- 不引入额外 host-device 同步；通过 monkeypatch `wp.synchronize` 检查
  （Nsight / CUDA event profiling 仍为可选项）。
- 文档写明 direct-sum 与 cuFINUFFT 的建议切换阈值。

**验证记录**

`tests/test_phase3.py` 覆盖零拷贝路径（把 native 转换 monkeypatch 成失败）、
调用期间不出现 `wp.synchronize()`、warmup 后的 CUDA graph capture、双设备
plan cache 和并发 cache 插入。CUDA 全套测试为 129 passed。

`benchmarks/benchlib/` 提供共享的 smoke/correct/core/scaling/stress/compare 套件。
Phase 3 记录了一个小的 type-2/2D/complex128 基线；这些数字是历史记录，
已由 `benchmarks/REPORT.md` 中的 Phase 7 报告取代。

---

## Phase 4 — 可微性

**目标**：给需要反向传播的调用方提供明确的 JVP/VJP，而不是让
`wp.Tape` 静默漏掉外部调用。

- [x] 确认 `wp.Tape` 不会记录 `cufinufft_execute`，在文档中明确
- [x] Type-2 的 JVP：对系数、对点坐标分别求导
- [x] Type-2 的 VJP：转置为 type-1（或 type-3）
- [x] Type-1 / Type-3 的 JVP/VJP（按需）
- [x] Python 层 `custom_jvp` / `custom_vjp` 风格包装，或显式 `jvp`/`vjp`
- [x] 有限差分对拍
- [x] 与 `jax_finufft` 的 JVP 结果对拍

**验收**

- 一阶导数的有限差分相对误差在 `1e-5..1e-7`（按 dtype）。
- 文档明确：应用应使用这些规则，还是继续使用稠密矩阵路径。

**验证记录**

`tests/test_phase4.py` 覆盖 type 1/2/3 在 1D/2D/3D 下的 JVP 有限差分、
同矩阵的 VJP source-coefficient adjoint 恒等式，以及 `wp.Tape` 记录检查
（`nufft2` 周围记录到的 Warp launch 数为 0）。CUDA 全套测试为 129 passed。
`tests/compare_jax_finufft_ad.py` 与 jax-finufft 1.3.1 对拍 JVP，最坏绝对
误差 `8.2e-14`。

显式 API 为 `jvp1`、`jvp2`、`jvp3`、`vjp1`、`vjp2`、`vjp3`。VJP 只对
source coefficients 实现；点坐标 VJP 未实现，这与 jax-finufft 的
`transpose` 对点返回 `None` 一致。应用在需要点 VJP 之前可以继续使用现有
稠密/解析转置。

---

## Phase 5 — 打包、CPU fallback、生态

- [x] `libcufinufft` 的构建/分发策略
      - 子模块静态链接（当前）
      - 或独立 shared library + wheel 内打包
- [~] CUDA 12.x / 13.x 的 wheel 变体
      - CUDA 12 构建脚本和 wheel 已覆盖
      - CUDA 13 尚未测试
- [x] `pip install -e .` / `pip wheel` 的 CI
- [x] CPU 后端矩阵
      - 可选 FINUFFT CPU 构建（`WARP_FINUFFT_USE_CPU=ON`），依赖 FFTW3 或
        DUCC0
      - 零额外依赖的直接 DFT fallback
      - 按数组 device 做运行时分派；`KQ` 阈值属于调用方建议
- [x] 分离 CUDA 与 CPU wheel 变体，不把 FFTW 强加给 CUDA 用户
- [x] 通用 Warp 应用接入示例
- [x] 最小使用文档：从 `jax_finufft` 迁移的 diff
- [x] 版本兼容矩阵（Warp、CUDA、FINUFFT）

**验收**

- 干净环境按 README 可以构建并运行最小示例。
- CPU 环境给出明确错误或 fallback，不出现“导入成功但调用崩溃”。

**验证记录**

`tests/test_phase5.py` 覆盖 type 1/2/3 在 1D/2D/3D 的 CPU FINUFFT、CPU plan
缓存复用、强制 direct-DFT fallback 和后端发现。CUDA 全套测试为 129 passed。
CPU-only 扩展运行结果为 86 passed、39 skipped（仅 CUDA 测试跳过），CI 工作流
构建同一条 FFTW3 CPU 路径。CUDA 13 不在已验证矩阵内。

新增文档和脚本：`docs/INSTALL.md`、`docs/MIGRATION.md`、
`docs/COMPATIBILITY.md`（含 zh-CN）、`scripts/build_{cpu,cuda}_wheel.sh`、
`examples/basic_{cpu,cuda}.py`、`examples/surface_nufft2.py` 和
`.github/workflows/ci.yml`。

---

## Phase 6 — 硬化

- [x] plan 复用下的重复 `setpts` 正确性
- [x] 3D double 正确性与 shared-memory-safe 方法选择
      （16x16x16 用例；更大的压力测试仍为可选项）
- [x] `eps` 极端值、负 `iflag`、非有限点
- [x] 多线程 / 多进程 / fork 安全
- [x] 错误路径清理与缓存上界；显式泄漏检测仍为可选项
- [x] 对 FINUFFT 2.6.x 构建版本的断言；后续 2.6.x 版本仍需重新检查

**验证记录**

`tests/test_phase6.py` 覆盖同一 plan 下重复 `setpts`、16x16x16 的 3D double
变换、极端 `eps` 和 `iflag`、非有限点传播、缓存上界/清理、错误路径不缓存、
FINUFFT 2.6.x 构建版本断言、CPU 子进程调用和 fork 后的缓存守卫。CUDA 全套
测试为 129 passed；源码环境 13 passed、6 skipped。

硬化选择：

- 3D double 在 `gpu_method=0`（auto）时使用 `gpu_method=1`，对齐 jax-finufft
  的 non-shared-memory fallback。
- 两个 plan cache 都限制为 64 项；淘汰最旧 plan。
- 公开 `clear_plan_cache()`。
- 缓存 plan 可能引用 Warp `Stream`，因此保留 Stream 对象生命周期。
- 非有限点不在 device 上预检；会传播 NaN，调用方需自行校验。
- CUDA plan 不是 fork-safe。继承非空 cache 后调用会得到明确
  `RuntimeError`；使用 `spawn` 或 fork 前清理。

---

## Phase 7 — 大规模性能与扩展性

**目标**：把 Phase 3 的 smoke benchmark 扩展成可复现的性能研究，回答
`docs/DESIGN.md` §5.3、§7、§7.1 和 §8 中的性能与规模问题：CUDA/CPU 路径
随 transform 类型、维度、dtype、`K`、`Q`、`ntrans`、`eps` 如何变化；
direct sum 与 FINUFFT 的交叉点在哪里；实际规模边界在哪里。

Phase 3 保留为 type-2/2D/double 的最小检查；Phase 7 覆盖完整公开接口，
并记录足够的元数据和原始数据，使每个数字都可复现。

**覆盖用例**

- [x] 定义 benchmark 矩阵：type 1/2/3 × 1D/2D/3D × `vec2f`/`vec2d` ×
      CUDA/CPU（可用时），覆盖 `K`、`Q`、`ntrans`、`eps`、共享点/
      每 transform 独立点以及广播 case。
- [x] 在 `benchmarks/REPORT.md` 写清目标规模：core 为
      `K=1e4–1e6`、`Q=1e4–1e6`、`ntrans=1–16`；stress 为 `K` 最高 `2e7`、
      `Q` 最高 `1e7`、`ntrans` 最高 `64`；`eps=1e-3..1e-12`。
- [x] 增加 CPU 基线：FINUFFT CPU（FFTW3，可选 DUCC0）和 NumPy direct DFT，
      包括线程数及 plan/FFTW 初始化扫描。
- [x] 增加同输入对比基线：`jax-finufft`（double；单独报告 dispatch
      开销）和 2D GPU direct-sum kernel。
- [~] 覆盖实际重要的规模边界：大型 1D/2D/3D case、3D double 的
      shared-memory 行为、可运行的最大 `K`/`Q`/`ntrans`、内存占用和
      plan cache 淘汰。

**测量与诊断**

- [x] 将 harness 拆分为 `benchmarks/benchlib/` 和五个 provider runner，
      使用一个按日期命名的 JSON 结果库。
- [~] 分别测量冷启动 `makeplan`、plan cache 命中、`setpts`、`execute`、
      完整调用、输出分配和主机同步开销。
- [~] 每个计时 case 都与 direct-DFT oracle 对拍，拒绝超出请求容差或产生
      非有限值的结果。
- [~] 固定统计协议：warmup、重复次数、median、p95、离散度、异常值处理和
      多次运行方差。
- [~] 测量 `eps` 敏感性、batching（`ntrans`）、多 GPU、stream 切换以及
      可用时的 CUDA graph capture/replay。
- [~] 多 GPU 主测试使用 GPU 4–7 组，0–3 和跨组作为对照；记录拓扑和
      peer-copy 带宽。

**报告**

- [x] 编写 `benchmarks/REPORT.md` 及其中文版，记录软件/硬件/构建版本、
      case 矩阵、方法、原始数据路径、结果、对比、交叉点分析、规模边界、
      结论、复现命令、注意事项和变更记录。
- [x] 用报告结果更新 `docs/TASKS.md` / `docs/DESIGN.md` 中的性能说明。

**验收**

- `benchmarks/REPORT.md` 回答 `docs/DESIGN.md` §5.3、§7、§7.1 和 §8 中的
  每个问题，并区分实测结果与建议。
- 每个报告 case 都记录类型、维度、dtype、`K`、`Q`、`ntrans`、`eps`、
  backend、device、软件版本和计时协议。
- correctness 矩阵每个 case 都通过 direct-DFT 检查；大型计时 case 复用
  相同代码路径，并明确标注为未逐项检查。
- 报告记录 CPU/GPU 和 direct-sum/FINUFFT 交叉点、实际规模边界，以及
  plan 初始化与 warm reuse 的成本。
- 日期命名的 JSON 和复现命令随报告一起提交。

**状态：** Phase 7 报告已在当前主机上完成。单精度 JAX 对比、并发多 GPU
扩展、stream/graph 计时和内部内存 profile 仍为后续工作。

**验证记录**

Phase 7 已执行：

- 单一日期结果文件：
  `benchmarks/results/results-2026-12-05.json`
- 五个 provider：`numpy-cpu`、`jax-cpu`、`warp-cpu`、`jax-gpu`、`warp-gpu`
- 每个 provider 84 个 case（smoke/correct/core/scaling/stress/compare）
- NumPy 跳过 20M ops 以上 case；JAX CPU 用 100B 上限，可测完整个 scaling
  扫描（stress ≥1T 仍跳过）；JAX single 标记为 unsupported
- 跨 provider 对比和规模图由 `benchmarks/plot_results.py` 生成（四个非 NumPy
  provider，对数坐标）

所有 correctness case 通过。完整结果、注意事项和命令见
`benchmarks/REPORT.md` / `benchmarks/REPORT.zh-CN.md`。

---

## 关键风险

1. **stream 绑定在 plan 创建时**
   cuFINUFFT 2.6.0 的 `gpu_stream` 是 `makeplan` 时的 option，没有
   `setstream`。Warp 的 `ScopedStream` 或 stream 切换会使缓存 plan 失效；
   cache key 必须包含 stream，或者显式重建。

2. **CUDA graph capture**
   `makeplan`/`setpts` 可能包含分配、排序、Thrust 调用。不要在 capture
   区域内创建 plan。Phase 3 已验证 warmup 后 `setpts/execute` 可 capture；
   把 plan 创建留在 graph 外。

3. **Warp 没有 complex dtype**
   统一用 `wp.vec2f` / `wp.vec2d` 交错存储。所有 Python 入口都要检查
   dtype 和连续性，避免把 `float64` 实数组误当复数。

4. **AD 不是免费的**
   `wp.Tape` 看不到外部 CUDA 调用。必须提供显式 `jvp1/2/3` 和
   `vjp1/2/3` 规则；point-coordinate VJP 仍未实现。

5. **广播语义**
   `jax_finufft` 的 `shapes.py` 依赖 JAX 的 `broadcast_shapes` 和
   `moveaxis`。Warp 数组没有等价物；Phase 2 已实现显式 shape 压平，
   并用测试固定行为。

6. **打包**
   `jax-finufft` 的 conda 包已经带 `libcufinufft.a`；独立 `warp-finufft`
   需要自己解决 `libcufinufft` 的构建和分发。当前先用子模块静态链接；
   wheel 发布和更广的 ABI 验证仍待完成。

---

## 当前范围外

- 不实现纯 Warp 的 NUFFT 算法（spreading / FFT / deconvolution）
- point-coordinate VJP
- 不做 JAX 数组互操作（`wp.from_jax` / `to_jax`）

