# warp-finufft 基准测试报告

> **状态：** Phase 7 统一基准测试报告。
>
> **测试框架：** `benchmarks/benchlib/` + 五个 provider runner
> **数据文件：** `benchmarks/results/results-2026-12-05.json`
> **图：** `benchmarks/figures/`
> **日期：** 2026-12-05

## 1. 组织方式

基准测试拆分为：

```text
benchmarks/
  benchlib/          共享 case、输入、oracle、计时和 JSON store
  run_numpy_cpu.py
  run_jax_cpu.py
  run_warp_cpu.py
  run_jax_gpu.py
  run_warp_gpu.py
  plot_results.py
  results/results-2026-12-05.json
  figures/
  REPORT.md
  REPORT.zh-CN.md
```

每个 provider runner 写入同一个按日期命名的 JSON 文件。所有 run 使用相同
schema；不可测指标为 `null`，跳过/不支持 case 有明确状态。

## 2. Provider 与环境

| Provider | Runner | 后端 / 设备 | reps/batches | Max ops |
|---|---|---|---|---|
| `numpy-cpu` | `run_numpy_cpu.py` | NumPy CPU direct DFT | 2/1 | 20M |
| `jax-cpu` | `run_jax_cpu.py` | JAX CPU，`JAX_PLATFORMS=cpu` | 3/2 | 100B |
| `warp-cpu` | `run_warp_cpu.py` | FINUFFT CPU，`nthreads=1` | 5/3 | 无限制 |
| `jax-gpu` | `run_jax_gpu.py` | JAX GPU，物理 CUDA 5 | 5/3 | 无限制 |
| `warp-gpu` | `run_warp_gpu.py` | cuFINUFFT，`cuda:5` | 5/3 | 无限制 |

环境：

- Python 3.14.10
- NumPy 2.5.5
- Warp 1.19.0
- FINUFFT / cuFINUFFT 2.6.0
- JAX 0.12.0.1，jax-finufft 1.3.1
- CUDA 编译器 12.8；Warp runtime 报告 CUDA 12.9
- Driver 595.58.03
- GPU：1 × NVIDIA RTX PRO 6000 Blackwell Server Edition，24,064 CUDA cores，
  96 GB（本报告只测单张 GPU，device 5）
- CPU：2 × Intel Xeon Gold 6530，128 线程，251 GB RAM
- Linux 6.8.0-52-generic

## 3. Case 与计时

Suite：

- `smoke`：快速路径检查
- `correct`：type 1/2/3 × 1D/2D/3D × double/single
- `core`：26 个代表性 core case
- `scaling`：固定 Q 扫 K、固定 K 扫 Q、扫 ntrans
- `stress`：选定的大尺寸 case
- `compare`：8 个跨 provider 对比 case

每个 run 包含 84 个 case。NumPy 在 `K*Q*ntrans=20M` 以上跳过，因为它是 direct
DFT oracle，否则主导整个运行。JAX CPU 用更宽松的 100B 上限，因此能测完整个
K/Q/ntrans/eps 扫描；只有 stress case（≥1T 对运算）仍被跳过。JAX 单精度因
`jax-finufft` 1.3.1 在当前环境拒绝 `complex64` 而标记为 `unsupported`。Warp
运行所有 case。

Case id 编码 suite、类型、维度和尺寸标记：`cmp_t2_2d_65k` 即 compare、type 2、
2D、`K=65536`。`65k` 后缀是 **K（总模数）**，不是 Q；K=Q 时短名有歧义，应以
表中 `K`/`Q` 列为准，而非 id。同理 `scale_k_*` 固定 Q 扫 K、`scale_q_*` 扫
Q、`scale_b_*` 扫 `ntrans`。

`K*Q*ntrans <= 20M` 时与 NumPy direct-DFT oracle 对拍；更大的计时 case 标记
`checked=false`。

Full-call 时间包含输出分配和主机 dispatch。CUDA 在每个 batch 前后同步，
不是每次调用同步。metrics schema：

```text
cold_ms, median_ms, p95_ms, min_ms, max_ms, std_ms, gpair_s,
plan_ms, setpts_ms, execute_ms, rel_err, checked, memory_mb
```

provider 不暴露的字段为 `null`。

## 4. 结果

### 4.1 跨 provider 对比

Type-2 double，median ms；`—` 表示跳过/不适用：

| Case | K | Q | warp-gpu | jax-gpu | warp-cpu | jax-cpu | numpy-cpu |
|---|---:|---:|---:|---:|---:|---:|---:|
| cmp_t2_2d_1k | 1024 | 1024 | 0.1122 | 2.9339 | 0.1323 | 199.36 | 62.92 |
| cmp_t2_2d_4k | 4096 | 4096 | 0.1169 | 3.0135 | 0.3032 | 364.98 | 900.89 |
| cmp_t2_2d_16k | 16384 | 16384 | 0.1166 | 3.0226 | 1.2130 | 703.31 | — |
| cmp_t2_2d_65k | 65536 | 65536 | 0.1268 | 3.0700 | 4.6644 | 1307.83 | — |
| cmp_t2_3d_32k | 32768 | 32768 | 0.1514 | 3.1926 | 10.0829 | 3228.14 | — |
| cmp_t2_1d_16k | 16384 | 16384 | 0.1104 | 3.2515 | 0.4298 | 33.71 | — |
| cmp_t1_2d_4k | 4096 | 4096 | 0.1881 | 1.9910 | 0.3227 | 338.65 | 899.50 |
| cmp_t3_2d_4k | 4096 | 4096 | 1.5835 | 4.0487 | 0.9512 | 52.72 | 979.83 |

GPU 上，warp-finufft 比 JAX GPU 快 2.6×–29.4×；在 NumPy 可测量的范围内比
NumPy CPU 快 560×–7,706×。CPU 上，warp-finufft 比 JAX CPU 快
55×–1,507×，比 NumPy 快 475×–2,972×。

下面的 compare 图只画四个非 NumPy provider，y 轴取对数（NumPy 在上表中，因
远慢而不画入图）。

![Compare latency](figures/compare_median_ms.png)

![Compare throughput](figures/compare_gpair_s.png)

### 4.2 正确性

| Provider | ok | checked | max rel. error | skipped/unsupported |
|---|---:|---:|---:|---|
| warp-gpu | 84 | 28 | 5.35e-03 | 0 |
| jax-gpu | 64 | 18 | 3.12e-06 | 20 unsupported（single） |
| warp-cpu | 84 | 28 | 4.55e-03 | 0 |
| jax-cpu | 57 | 18 | 5.22e-06 | 20 unsupported，7 skipped |
| numpy-cpu | 28 | 28 | 0 | 56 skipped |

所有 checked case 通过。single 精度用 `eps=1e-3`，因 FINUFFT CPU 在大型 1D
case 下会拒绝更小容差，故上表 single 最大误差偏大。

### 4.3 Stress

| Case | K | Q | B | warp-gpu | jax-gpu | warp-cpu |
|---|---:|---:|---:|---:|---:|---:|
| stress_t2_1d_16m | 16,777,216 | 1,000,000 | 1 | 7.643 | 25.890 | 747.243 |
| stress_t2_2d_1m | 1,048,576 | 1,000,000 | 1 | 1.116 | 4.428 | 78.246 |
| stress_t2_2d_1m_single | 1,048,576 | 1,000,000 | 1 | 0.225 | — | 47.544 |
| stress_t2_2d_4m | 4,194,304 | 1,000,000 | 1 | 3.737 | 7.649 | 257.877 |
| stress_t2_3d_2m | 2,097,152 | 1,000,000 | 1 | 4.120 | 8.803 | 449.126 |
| stress_t2_3d_16m | 16,777,216 | 100,000 | 1 | 24.562 | 36.006 | 1,200.694 |
| stress_t2_2d_16m | 16,777,216 | 100,000 | 1 | 14.881 | 22.327 | 1,229.194 |
| stress_t2_2d_1m_b64 | 1,048,576 | 1,000,000 | 64 | 59.631 | 73.249 | 4,882.848 |

JAX CPU 和 NumPy 都因超过各自 pair-op 上限而跳过全部 stress case。

### 4.4 规模图

![K scaling](figures/median_ms_vs_k.png)

![Q scaling](figures/median_ms_vs_q.png)

![ntrans scaling](figures/median_ms_vs_ntrans.png)

图绘制 `jax-cpu`、`warp-cpu`、`jax-gpu`、`warp-gpu` 四个 provider，y 轴取
对数、不丢任何点。NumPy 在表中、不画入图（远慢）；此处 JAX CPU 覆盖了完整
的 K/Q/ntrans/eps 扫描（仅 stress 被跳过）。

log-log 斜率：

| Provider | K 扫描 | Q 扫描 | ntrans 扫描 |
|---|---:|---:|---:|
| warp-gpu | 0.20 | 0.17 | 0.67 |
| jax-gpu | 0.03 | 0.03 | 0.24 |
| warp-cpu | 0.24 | 0.49 | 0.96 |
| jax-cpu | 0.60 | 0.00 | -0.53* |

\* JAX CPU 的 ntrans 斜率为负，只是因为 `ntrans=1` 走了更慢的非 batched
`jax-finufft` 路径（~650ms），而 `ntrans>=2` 走 batched 路径（~25ms）；该扫描
并非单调，这个拟合值不应被当作真实 scaling 律。JAX CPU 在 Q 上平坦（斜率
0.00），在 K 上次线性增长。

warp GPU 时间在 K、Q、ntrans 上均**次线性**；JAX GPU 接近平坦（dispatch
主导）。warp CPU 在 ntrans 上近线性、在 K/Q 上次线性。64× batch 在 warp GPU
上约 16.3×、warp CPU 上约 54×。

### 4.5 CPU 路径

FINUFFT CPU 使用 `nthreads=1`。仅 CPU 的排序为：

```text
warp-cpu < jax-cpu ≈ numpy-cpu
```

JAX CPU 在小 type-1/2 case 上比 NumPy 慢、在 type-3 上更快——这是
XLA/harness 现象，不是普遍结论。

### 4.6 warp-finufft 为何最快：分阶段流水线剖析

上面的时间说明了 warp 更快这个*结果*；要说明*原因*，我们对 `cmp_t2_2d_4k`
（type-2 2D，K=Q=4096，16.8M 对）在五个 provider 上做分阶段计时。
`profile_case.py` 在各 provider 环境里于同步边界（host 调用 / 设备 sync /
fetch）处计时；`plot_flow.py` 把结果画成流程图。方框高度 ∝ `log10(1 + 阶段
ms)`，故 0.035 ms 的 GPU kernel 与 868 ms 的 direct-DFT 能同图；一次性 setup
（makeplan / JIT）用斜纹标出、*不计入* 每次调用合计。

![流水线流程与分阶段耗时](figures/flow_cmp_t2_2d_4k.png)

各阶段中位数（各 9 次调用）：

| Provider | setup（一次性） | 每次调用各阶段（ms） | 每次调用合计 |
|---|---|---|---:|
| warp-gpu | makeplan 27.4 | host dispatch 0.111 · GPU NUFFT 0.035 · fetch 0.058 | 0.205 |
| jax-gpu | JIT 编译 123 | XLA dispatch 2.55 · GPU NUFFT 0.097 · fetch 0.201 | 2.84 |
| warp-cpu | makeplan 3.1 | CPU NUFFT 0.310 · fetch 0.010 | 0.32 |
| jax-cpu | JIT 编译 15.7 | XLA + CPU NUFFT 0.731 · fetch 0.002 | 0.73 |
| numpy-cpu | — | phase buffer 50.1 · direct DFT 868 | 918 |

（两个 CPU NUFFT provider 都按 `nthreads=1` 计时，因此 CPU 框是公平的单线程
对比；见下文关于 jax 默认线程数的说明。）

图中三个差异解释了排名：

1. **算法——O(K·Q) 对 O(K+Q)。** NumPy 没有 NUFFT：先建 `Kx·Ky·Q` 的 phase
   buffer（50 ms），再做 direct DFT `exp + sum`（868 ms），属 O(K·Q)，因此比
   四个 O(K+Q) 的 NUFFT provider 慢 300×–4,500×（16× pair 让 NumPy 慢 ~14×，
   4096× pair 才让 NUFFT 慢 ~35×）。
2. **硬件——GPU 对 CPU。** NUFFT 各 provider 中，GPU kernel 是最小的框
   （warp-gpu 0.035 ms、jax-gpu 0.097 ms），CPU 的较大（warp-cpu 0.31 ms、
   jax-cpu 0.73 ms）。
3. **开销——直调缓存 plan 对 XLA 封装。** warp 和 jax 调的是*同一套*
   FINUFFT/cuFINUFFT kernel，但 warp 直接调缓存的 plan（指针 `setpts` +
   `execute`），jax 则每次经 XLA typed-FFI custom call 调用。在 GPU 上这是
   决定性因素：jax-gpu 在 0.097 ms 的 kernel 上花 **2.55 ms 的 XLA host
   dispatch**（受 dispatch 支配），而 warp-gpu 只花 **0.111 ms**、kernel
   0.035 ms——所以 warp-gpu（0.20 ms）尽管和 jax-gpu 都在 GPU 上跑 NUFFT，
   仍快过 jax-gpu（2.8 ms）。在 CPU 上差距较小但形态相同：warp-cpu 0.31 ms
   对 jax-cpu 0.73 ms（都是单线程 FINUFFT，jax 的 XLA 封装重 ~2.4×）。

因此在 4k 上顺序为 warp-gpu（0.205）< warp-cpu（0.32）< jax-cpu（0.73）<
jax-gpu（2.84）< numpy（918）ms；warp-gpu 最快，而且此处 warp-cpu 反超
jax-gpu——因为 jax 的 GPU dispatch 开销（2.55 ms）超过了这个尺寸下单线程
CPU NUFFT 的时间。

除 jax-cpu 外，各 provider 的每次调用合计与 §4.1 一致；流程图里的合计包含
最后的 host fetch，而 §4.1 的中位数在设备 sync 处截止（warp-gpu 这里
0.205 ms 对那里 0.117 ms，jax-gpu 2.84 ms 对 3.01 ms）。

关于 CPU NUFFT 框的说明：两个引擎都链接同一套 FINUFFT CPU 库，图中 jax-cpu
按 `nthreads=1` 计时以对齐 warp-cpu。而 jax-finufft 的*默认*是 `nthreads=0`
（Auto），在本机偏慢且有噪声——同一个 4k transform 在 Auto 下实测 12–340
ms/次、`nthreads=1` 稳定 0.73 ms——所以 §4.1 里的 jax-cpu 数字是 Auto 线程值，
流程图则用 `nthreads=1` 做公平的单线程对比。

再选一个更大的 case 可以看到差距进一步拉大。`cmp_t2_2d_65k`（同样 type-2 2D，
K=Q=65536，4,294,967,296 对）超过了 NumPy 的 20M direct-DFT 上限，因此是四方
对比（去掉 NumPy；以四个 NUFFT provider 中最慢的 jax-cpu 为 baseline）：

![流水线流程，大 case](figures/flow_cmp_t2_2d_65k.png)

| Provider | setup（一次性） | 每次调用各阶段（ms） | 每次调用合计 |
|---|---|---|---:|
| warp-gpu | makeplan 50 | host dispatch 0.137 · GPU NUFFT 0.079 · fetch 0.145 | 0.36 |
| jax-gpu | JIT 编译 158 | XLA dispatch 2.66 · GPU NUFFT 0.116 · fetch 0.322 | 3.09 |
| warp-cpu | makeplan 3.9 | CPU NUFFT 4.72 · fetch 0.020 | 4.74 |
| jax-cpu | JIT 编译 24.6 | XLA + CPU NUFFT 8.31 · fetch 0.005 | 8.32 |

（jax-cpu 同样按 `nthreads=1`，与 warp-cpu 公平对比。）

65k 下 CPU NUFFT 涨到 ~5–8 ms（warp-cpu 0.31→4.7、jax-cpu 0.73→8.3），GPU 仍
平坦（warp-gpu 0.21→0.36、jax-gpu 2.84→3.09，后者是 ~2.7 ms 的 XLA dispatch
下限）。warp-gpu（0.36 ms）此时比自身 CPU 引擎快 ~13×（4k 只有 ~1.6×）、比
jax-gpu 快 ~8×——规模一大，“快 GPU + 最轻 dispatch” 的 warp-gpu 胜出。

## 5. 结论

- CUDA warp-finufft 在所有测量的共同 case 上最快。
- JAX GPU 在这些 case 上约 2–4 ms，主要受 launch/dispatch 影响。
- CPU warp-finufft 明显快于 JAX CPU 和 NumPy direct DFT。
- GPU 路径的 K/Q 扩展不是线性；JAX GPU 接近平坦，warp GPU 次线性。
  batch 在 GPU 上也是次线性，在 CPU 上接近线性。
- 以日期命名的 JSON 和图作为唯一数据源，不再维护 per-run CSV。

## 6. 复现

```bash
python benchmarks/run_numpy_cpu.py --suite all --max-ops 20000000 \
  --reps 2 --batches 1 --warmup 1

python benchmarks/run_jax_cpu.py --suite all --max-ops 100000000000 \
  --reps 3 --batches 2 --warmup 2

python benchmarks/run_warp_cpu.py --suite all \
  --reps 5 --batches 3 --warmup 2

JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/run_jax_gpu.py --suite all \
  --reps 5 --batches 3 --warmup 2

python benchmarks/run_warp_gpu.py --suite all --device 5 \
  --reps 5 --batches 3 --warmup 2

python benchmarks/plot_results.py \
  --results benchmarks/results/results-2026-12-05.json \
  --exclude-providers numpy-cpu --max-ratio 0
```

每个命令在提供对应 provider 的 Python 环境中运行。绘图脚本只读取日期
JSON。

§4.6 的分阶段流水线图用同样方式生成（每行在各自环境里运行）：

```bash
python benchmarks/profile_case.py --provider numpy-cpu --case cmp_t2_2d_4k
JAX_PLATFORMS=cpu \
  python benchmarks/profile_case.py --provider jax-cpu --case cmp_t2_2d_4k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider jax-gpu --case cmp_t2_2d_4k
python benchmarks/profile_case.py --provider warp-cpu --case cmp_t2_2d_4k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider warp-gpu --case cmp_t2_2d_4k
python benchmarks/plot_flow.py --case cmp_t2_2d_4k

# §4.6 大 case（四个 NUFFT provider；NumPy 跳过 >20M）
JAX_PLATFORMS=cpu \
  python benchmarks/profile_case.py --provider jax-cpu --case cmp_t2_2d_65k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider jax-gpu --case cmp_t2_2d_65k
python benchmarks/profile_case.py --provider warp-cpu --case cmp_t2_2d_65k
CUDA_VISIBLE_DEVICES=5 \
  python benchmarks/profile_case.py --provider warp-gpu --case cmp_t2_2d_65k
python benchmarks/plot_flow.py --case cmp_t2_2d_65k \
  --providers warp-gpu,jax-gpu,warp-cpu,jax-cpu
```

## 7. 注意事项

- 本报告是 device 5 上的单 GPU 测量，不声称多 GPU 扩展性。
- JAX GPU/CPU 来自 `desg` 环境；warp 来自 `wadeg` 环境。
- 当前 `jax-finufft` 不支持 single，标记为 `unsupported`。
- §4.1 基准里的 JAX CPU 用 jax-finufft 默认 `nthreads=0`（Auto），在本机偏慢
  且有噪声（4k 下 12–340 ms/次，`nthreads=1` 稳定 0.73 ms）；§4.6 流程图用
  `nthreads=1` 对 jax-cpu 计时，做公平的单线程 CPU 对比（见 §4.6）。
- NumPy 跳过 20M 以上 case；JAX CPU 跳过 100B 以上（仅 stress 落在该范围）。
- 不暴露的 plan 字段为 `null`；本报告的对比不包含 plan 拆分。
- 并发多 GPU、stream、CUDA graph 和内存 profile 仍是后续工作。

## 8. 原始数据

- `benchmarks/results/results-2026-12-05.json`
- `benchmarks/results/profile_cmp_t2_2d_4k.json` 与
  `profile_cmp_t2_2d_65k.json`（每个 case 一个文件，含所有 provider 的分阶段
  计时，即 §4.6 的数据）
- `benchmarks/figures/median_ms_vs_{k,q,ntrans,eps}.png`
- `benchmarks/figures/gpair_s_vs_{k,q,ntrans,eps}.png`
- `benchmarks/figures/compare_median_ms.png`
- `benchmarks/figures/compare_gpair_s.png`
- `benchmarks/figures/flow_cmp_t2_2d_4k.png` 与 `flow_cmp_t2_2d_65k.png`
  （§4.6 流水线剖析）

## 9. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-05 | 统一 benchmark 框架、五个 provider；图只画四个非 NumPy provider，compare 与规模图均用对数坐标（jax-cpu 重跑至 100B 上限） |
| 2026-12-05 | 新增 §4.6 分阶段流水线流程图（`profile_case.py` / `plot_flow.py`），说明 warp-finufft 为何最快：`cmp_t2_2d_4k`（五个 provider）与 `cmp_t2_2d_65k`（四个 NUFFT provider） |
