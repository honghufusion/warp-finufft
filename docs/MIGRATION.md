# Migrating from jax-finufft

The value API is intentionally the same shape.  Most ports are an import
change plus an array-type change.

## 1. Imports and arrays

Before:

```python
import jax.numpy as jnp
import jax_finufft as jf

f = jnp.asarray(coeff)
x = jnp.asarray(points)
out = jf.nufft2(f, x, eps=1e-9, iflag=-1)
```

After:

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

Warp has no scalar complex dtype; use `wp.vec2f` / `wp.vec2d` with
interleaved real/imaginary values.

## 2. API mapping

| jax-finufft | warp-finufft |
|---|---|
| `nufft1(output_shape, source, *points)` | same |
| `nufft2(source, *points)` | same |
| `nufft3(source, *points)` | same |
| `Opts`, `NestedOpts`, `unpack_opts` | same names |
| `jax.jvp(lambda: nufft2(...), ...)` | `wf.jvp2(source, *points, tangents=(...))` |
| `jax.vjp(lambda: nufft2(...), ...)` | `wf.vjp2(cotangent, source, *points)` |

`jvp1/2/3` and `vjp1/2/3` are explicit because `wp.Tape` cannot see the
external cuFINUFFT call.  VJP is for source coefficients; point VJPs are not
implemented, matching jax-finufft's transpose.

## 3. Execution model

- No `jax.jit`; call the function directly.
- Plans are cached automatically.  Use the same shapes/`eps`/stream for reuse.
- For CUDA graph capture, run one normal call first to create the plan, then
  capture subsequent calls.  `makeplan` is not capture-safe.
- Keep arrays contiguous and on one device.
- For CUDA, `wp.array` allocations are on the current Warp device; use
  `device="cuda:1"` etc. for multi-GPU.

## 4. Batching

`warp_finufft` supports the same broadcast leading dimensions as
jax-finufft: source and point leading shapes broadcast, and singleton point
axes become the `ntrans` batch.  See `docs/DESIGN.md` section 4.2 for the exact
rule.

## 5. CPU

On a CPU-only environment, `nufft2` uses FINUFFT CPU if it was built,
otherwise the exact direct-DFT fallback.  The signature does not change.
Check `wf.backend_info()["cpu"]` to know which path is in use.
