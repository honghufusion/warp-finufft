# jax-finufft implementation notes

Upstream reference: jax-finufft **1.3.1**.

## 1. What the package actually is

jax-finufft is a small JAX binding, not a NUFFT implementation:

```text
src/jax_finufft/
  ops.py        public nufft1/nufft2/nufft3, JVP/transpose, batching rules
  lowering.py   MLIR lowering to XLA typed FFI
  shapes.py     broadcast + flatten leading dimensions
  options.py    Opts / NestedOpts and native option conversion
lib/
  jax_finufft_cpu.cc   CPU XLA FFI bindings
  jax_finufft_gpu.cc   CUDA XLA FFI bindings
  kernels.cc.cu        GPU type-1/2/3 implementations
  cufinufft_wrapper.*  typed cuFINUFFT plan helpers
```

The Python side is roughly 900 lines. The numerical work is delegated to
FINUFFT/cuFINUFFT.

## 2. Public API

```python
nufft1(output_shape, source, *points, iflag=1,  eps=1e-6, opts=None)
nufft2(source, *points,               iflag=-1, eps=1e-6, opts=None)
nufft3(source, *points,               iflag=-1, eps=1e-6, opts=None)
```

Defaults differ by type: type 1 uses `iflag=+1`, type 2 and type 3 use
`iflag=-1`. The `eps` default is `1e-6`.

## 3. Shape and batching rules

`shapes.broadcast_and_flatten_inputs` is the part most easily lost in a port:

- Point arrays are broadcast against each other.
- The leading input dimensions are broadcast against the source.
- All leading/broadcast dimensions are packed into cuFINUFFT's `ntransf`
  dimension.
- Type 2 source has one mode axis per spatial dimension plus leading batch
  dimensions; type 1/3 source has one point axis.
- A missing "series" axis is added when the source has no batch axis:
  type 1/3 source gets `(..., 1, n_j)`, type 2 source gets an extra singleton
  mode axis.

Phase 1 initially supported only unbatched 1D/2D type 2. Phase 2 ported this
flattening rule explicitly and pinned it with tests, rather than relying on
Warp broadcasting.

## 4. Options

`options.Opts` is a frozen dataclass with CPU and CUDA fields. Two conversion
methods exist:

- `to_finufft_opts()` for CPU
- `to_cufinufft_opts()` for CUDA

`NestedOpts` selects options by transform type and by forward/backward
direction. `unpack_opts(opts, finufft_type, forward)` performs the selection.

For CUDA, jax-finufft maps:

```text
modeord, gpu_upsampfac -> upsampfac, gpu_method, gpu_sort,
gpu_kerevalmeth, gpu_maxbatchsize, gpu_debug -> debug
```

It also sets `gpu_stream` and `gpu_device_id` from the XLA execution context.

## 5. Autodiff

jax-finufft defines custom JVPs for all three transform types:

- Type 1: derivative with respect to points uses the frequency factor.
- Type 2: derivative with respect to coefficients is another type-2 transform;
  derivative with respect to points uses the frequency factor.
- Type 3: derivatives involve source points, target frequencies, and the
  coefficients.
- The transpose (VJP) maps type 2 to type 1 and vice versa.

`wp.Tape` cannot see an external cuFINUFFT call. Phase 4 added explicit JVP
rules and source-coefficient VJPs; point-coordinate VJPs remain unimplemented.

## 6. GPU execution sequence

The CUDA implementation follows this order for each plan:

1. Build `cufinufft_opts` from the primitive attributes.
2. Set the stream and current device in the options.
3. `makeplan` once.
4. For each batch item: `setpts`, then `execute`.
5. Synchronize the stream.
6. `destroy` the plan.
7. Check `cudaGetLastError`.

This is a useful baseline, but a Warp binding should avoid the unconditional
stream synchronize in the hot path. We synchronize only in the plan
destructor, and otherwise rely on stream ordering.

## 7. Build and packaging

- Build backend: scikit-build-core + nanobind.
- `libnanobind` and the XLA FFI headers are compiled into the extension.
- FINUFFT is a git submodule under `vendor/finufft`.
- The CPU and CUDA extensions are separate modules (`jax_finufft_cpu`,
  `jax_finufft_gpu`); the CUDA module is only built when
  `JAX_FINUFFT_USE_CUDA=ON`.
- The Python package imports the CPU module unconditionally, which is why the
  CPU build must always exist in the JAX package. A Warp binding can avoid this
  by keeping the native module optional and falling back to direct DFT.

## 8. What we reuse and what we change

Reused:

- public function names, defaults, and `Opts` field names;
- typed plan wrapper structure;
- type-2 `execute(out, modes)` ordering;
- modeord and iflag conventions.

Changed for Warp:

- arrays are `wp.array`; complex values are `vec2f`/`vec2d`;
- no JAX primitive/JIT/vmap; host-orchestrated launches;
- no implicit multi-platform dispatch;
- optional CPU FINUFFT instead of mandatory CPU module;
- direct DFT fallback for CPU arrays without a CPU backend;
- plan cache keyed by stream and device because cuFINUFFT 2.6 binds both at
  plan creation.

## 9. Pitfalls for the Warp port

- Do not assume `wp.Tape` differentiates through cuFINUFFT.
- Do not pass `wp.vec2f` pointers to double-precision cuFINUFFT entry points.
- Do not reuse a plan across streams or devices.
- Do not batch by adding an arbitrary leading axis without flattening it into
  `ntransf`; cuFINUFFT expects contiguous batch blocks.
- Remember the Fortran-order convention: reverse `n_modes` and the point axes
  for 2D/3D, but do not transpose the source array.
- Do not copy jax-finufft's unconditional synchronization into the hot path
  without measuring it.
- Keep `eps` as a requested tolerance in the API, even when the fallback path
  is exact.
