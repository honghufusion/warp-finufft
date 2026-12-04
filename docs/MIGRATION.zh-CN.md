# 从 jax-finufft 迁移

value API 的形状刻意保持一致。大多数移植只需要改 import 和数组类型。

## 1. import 和数组

之前：

```python
import jax.numpy as jnp
import jax_finufft as jf

f = jnp.asarray(coeff)
x = jnp.asarray(points)
out = jf.nufft2(f, x, eps=1e-9, iflag=-1)
```

之后：

```python
import numpy as np
import warp as wp
import warp_finufft as wf

coeff = np.asarray(coeff, dtype=np.complex128)
f = wp.array(np.stack((coeff.real, coeff.imag), axis=-1),
             dtype=wp.vec2d, device="cuda:0")
x = wp.array(points, dtype=wp.float64, device="cuda:0")
out = wf.nufft2(f, x, eps=1e-9, iflag=-1)
```

Warp 没有标量 complex dtype；使用 `wp.vec2f` / `wp.vec2d` 的交错实虚部。

## 2. API 映射

| jax-finufft | warp-finufft |
|---|---|
| `nufft1(output_shape, source, *points)` | 相同 |
| `nufft2(source, *points)` | 相同 |
| `nufft3(source, *points)` | 相同 |
| `Opts`、`NestedOpts`、`unpack_opts` | 同名 |
| `jax.jvp(lambda: nufft2(...), ...)` | `wf.jvp2(source, *points, tangents=(...))` |
| `jax.vjp(lambda: nufft2(...), ...)` | `wf.vjp2(cotangent, source, *points)` |

`jvp1/2/3` 和 `vjp1/2/3` 是显式的，因为 `wp.Tape` 看不到外部 cuFINUFFT
调用。VJP 只针对 source coefficients；点 VJP 未实现，与 jax-finufft 的
transpose 一致。

## 3. 执行模型

- 没有 `jax.jit`；直接调用函数。
- plan 会自动缓存。相同 shape/`eps`/stream 才能复用。
- CUDA graph capture 前先做一次普通调用创建 plan；`makeplan` 不是
  capture-safe。
- 数组必须连续，且在同一 device。
- CUDA 下 `wp.array` 在当前 Warp device 上；多 GPU 用
  `device="cuda:1"` 等。

## 4. batch

`warp_finufft` 支持与 jax-finufft 相同的 leading 维广播：source 和 point
leading shape 广播，单例点轴进入 `ntrans`。精确规则见 `docs/DESIGN.md`
4.2 节。

## 5. CPU

CPU-only 环境中，`nufft2` 优先用 FINUFFT CPU（如果构建了），否则用精确的
direct-DFT fallback。签名不变。用 `wf.backend_info()["cpu"]` 查看当前路径。
