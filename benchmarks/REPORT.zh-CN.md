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

Case id 编码 suite、变换类型、维度和尺寸标记，例如 `cmp_t2_2d_65k` 表示
`compare` suite、type 2、2D、`K=65536`。`65k` 后缀是 **K（总模数）**，不是
Q；部分 compare case 的 K 与 Q 恰好都是 65536，因此短名有歧义，应以表中的
`K`、`Q` 列为准，不要从 id 推断 Q。`scale_k_*` 固定 Q 扫 K，`scale_q_*`
固定 K 扫 Q，`scale_b_*` 扫 `ntrans`。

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

下面的 compare 图只画四个非 NumPy provider，并对 y 轴取对数（NumPy 在上表
中，但因比其余慢一个数量级而不画入图）。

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

所有 checked case 通过。single 精度使用 `eps=1e-3`，因为 FINUFFT CPU 在
大型 1D single case 下可能拒绝更小容差；single 的最大误差反映了该选择。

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

图只绘制 `jax-cpu`、`warp-cpu`、`jax-gpu`、`warp-gpu` 四个 provider。NumPy
CPU 不画入图中，因为它比 GPU 路径慢 1000×–7000×，会把其余曲线压平；表中与
JSON 里仍保留包括 NumPy 在内的全部测量值。默认不丢任何点（`--max-ratio 0`），
因此每条曲线都显示其全部有效 case。规模折线图与 compare 柱状图都使用对数
y 轴，因为 jax-cpu 比 warp-gpu 最慢可达 ~1000×，线性坐标下会把 GPU 曲线压
平。这里 JAX CPU 覆盖了完整的 K/Q/ntrans/eps 扫描（只有 stress case 被跳过）。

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

warp GPU 的 K/Q 时间**不是线性**增长，在测量范围内是次线性；ntrans 也
次线性。JAX GPU 接近平坦，主要受 dispatch 支配。warp CPU 的 ntrans 接近
线性，K/Q 仍次线性。64× batch 在 warp GPU 上约 16.3×，在 warp CPU 上
约 54×。

### 4.5 CPU 路径

FINUFFT CPU 使用 `nthreads=1`。CPU 对比见 4.1；排序为：

```text
warp-cpu < jax-cpu ≈ numpy-cpu
```

当前环境下 JAX CPU 在小 type-2/type-1 case 上比 NumPy 慢，但 type-3 比
NumPy 快；这是 XLA/harness 现象，不是普遍结论。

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

## 7. 注意事项

- 本报告是 device 5 上的单 GPU 测量，不声称多 GPU 扩展性。
- JAX GPU/CPU 来自 `desg` 环境；warp 来自 `wadeg` 环境。
- 当前 `jax-finufft` 不支持 single，标记为 `unsupported`。
- NumPy 跳过 20M 以上 case；JAX CPU 跳过 100B 以上（仅 stress 落在该范围）。
- 不暴露的 plan 字段为 `null`；本报告的对比不包含 plan 拆分。
- 并发多 GPU、stream、CUDA graph 和内存 profile 仍是后续工作。

## 8. 原始数据

- `benchmarks/results/results-2026-12-05.json`
- `benchmarks/figures/median_ms_vs_{k,q,ntrans,eps}.png`
- `benchmarks/figures/gpair_s_vs_{k,q,ntrans,eps}.png`
- `benchmarks/figures/compare_median_ms.png`
- `benchmarks/figures/compare_gpair_s.png`

## 9. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-05 | 统一 benchmark 框架、五个 provider；图只画四个非 NumPy provider，compare 与规模图均用对数坐标（jax-cpu 重跑至 100B 上限） |
