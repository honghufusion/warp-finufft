# warp-finufft

Warp bindings for the Flatiron Institute Nonuniform Fast Fourier Transform
library ([FINUFFT](https://github.com/flatironinstitute/finufft)).

`warp-finufft` exposes the same public NUFFT interface as
[jax-finufft](https://github.com/flatironinstitute/jax-finufft) — `nufft1`,
`nufft2`, and `nufft3` — but operates on [Warp](https://github.com/NVIDIA/warp)
arrays and launches NVIDIA's cuFINUFFT on the CUDA backend.  The goal is that a
JAX caller can port code by replacing the import and the array type, without
rethinking the transform API.

> **Status: Phase 6 (0.0.1.dev0).**
> The build system, jax-finufft-compatible API, vendored FINUFFT 2.6.0
> submodule, type-1/2/3 value path for 1D/2D/3D, single precision,
> broadcasting, batching, zero-copy pointer dispatch, per-device/stream plan
> caching, CUDA graph capture, explicit JVP/VJP, optional FINUFFT CPU,
> packaging/CI, and reproducible benchmarks are implemented. Phase 6 adds
> bounded caches, `clear_plan_cache()`, fork/capture guards, the 3D
> non-shared-memory fallback, and lifecycle hardening; see
> [`docs/TASKS.md`](docs/TASKS.md).

## Why

`jax-finufft` is a thin JAX FFI layer over FINUFFT/cuFINUFFT.  In the same
spirit, `warp-finufft` does not reimplement the NUFFT algorithm: it binds
cuFINUFFT, which already contains the spreading/interpolation kernels and uses
cuFFT for the oversampled FFT.  That keeps the project small and keeps the
numerical behaviour on the same code path as the JAX package.

The main differences from `jax-finufft` are consequences of the host framework:

| | `jax-finufft` | `warp-finufft` |
|---|---|---|
| array type | JAX arrays | `wp.array` |
| complex storage | native complex dtypes | interleaved `wp.vec2f` / `wp.vec2d` |
| execution | JAX primitive, JIT/vmap | host-orchestrated cuFINUFFT launch |
| autodiff | `custom_jvp` + transpose rules | explicit `jvp*` / `vjp*`; source-coefficient VJPs (point VJPs not implemented) |
| stream | XLA platform stream | Warp stream (`wp.get_stream()`) |
| backends | CPU (FINUFFT) + CUDA (cuFINUFFT) | CUDA (cuFINUFFT); optional FINUFFT CPU; direct DFT fallback |

`warp_finufft` targets CUDA first.  The default wheel builds cuFINUFFT only.
An optional FINUFFT CPU backend can be enabled at build time; when it is not
built, the CPU path falls back to a direct DFT that has no external
dependencies.

## API

The signatures mirror `jax_finufft.ops`:

```python
nufft1(output_shape, source, *points, iflag=1,  eps=1e-6, opts=None)
nufft2(source, *points,               iflag=-1, eps=1e-6, opts=None)
nufft3(source, *points,               iflag=-1, eps=1e-6, opts=None)
```

Explicit derivatives use the same argument layout:

```python
jvp1(output_shape, source, *points, tangents=(dsource, *dpoints), ...)
jvp2(source, *points, tangents=(dsource, *dpoints), ...)
jvp3(source, *points, tangents=(dsource, *dx, *ds), ...)
vjp1(output_shape, cotangent, *points, ...)
vjp2(cotangent, source, *points, ...)
vjp3(cotangent, source, *points, ...)
```

`vjp*` returns the source-coefficient gradient; point-coordinate VJPs are not
implemented, matching jax-finufft's transpose. `wp.Tape` does not see the
cuFINUFFT call, so these explicit rules are required.

For Warp, complex arrays are stored as interleaved `vec2` values:

```python
import numpy as np
import warp as wp
import warp_finufft as wf

# Complex coefficients as interleaved (real, imag) doubles.
coeff = np.asarray(coeff, dtype=np.complex128)
f = wp.array(np.stack((coeff.real, coeff.imag), axis=-1),
             dtype=wp.vec2d)
x = wp.array(points, dtype=wp.float64)

c = wf.nufft2(f, x, eps=1e-9)
```

`Opts` mirrors the `jax-finufft` option set (`modeord`, `upsampfac`,
`gpu_method`, `gpu_sort`, …), with CUDA options mapped to the
`cufinufft_opts` fields.  See [`src/warp_finufft/options.py`](src/warp_finufft/options.py).

## Layout

```text
warp-finufft-v0.0.1-dev.git/
├── CMakeLists.txt          # nanobind extension + vendored FINUFFT
├── pyproject.toml          # scikit-build-core project
├── csrc/
│   ├── bindings.cpp        # nanobind module
│   ├── plan.*              # CUDA Plan: type 1/2/3, ntrans
│   ├── cpu_plan.*          # FINUFFT CPU Plan
│   ├── cufinufft_wrapper.* # CUDA typed plan helpers
│   └── finufft_wrapper.*   # CPU typed FINUFFT helpers
├── src/warp_finufft/
│   ├── __init__.py
│   ├── _backend.py         # native/fallback dispatch, plan cache
│   ├── _reference.py       # direct-DFT oracle and CPU fallback
│   ├── autodiff.py         # explicit jvp1/2/3 and vjp1/2/3
│   ├── _version.py
│   ├── ops.py              # public nufft1/2/3
│   ├── options.py          # jax-finufft-compatible Opts
│   └── shapes.py           # broadcasting / flattening
├── tests/
├── benchmarks/
│   ├── REPORT.md
│   ├── REPORT.zh-CN.md
│   ├── benchlib/              # shared cases, inputs, timing, JSON store
│   ├── run_numpy_cpu.py
│   ├── run_jax_cpu.py
│   ├── run_warp_cpu.py
│   ├── run_jax_gpu.py
│   ├── run_warp_gpu.py
│   ├── plot_results.py
│   ├── results/               # date-stamped results-YYYY-MM-DD.json
│   └── figures/
├── examples/
│   ├── README.md
│   ├── basic_cpu.py
│   ├── basic_cuda.py
│   └── surface_nufft2.py
├── scripts/
│   ├── build_cpu_wheel.sh
│   └── build_cuda_wheel.sh
├── docs/
│   ├── README.md
│   ├── DESIGN.md
│   ├── DESIGN.zh-CN.md
│   ├── INSTALL.md
│   ├── INSTALL.zh-CN.md
│   ├── MIGRATION.md
│   ├── MIGRATION.zh-CN.md
│   ├── COMPATIBILITY.md
│   ├── COMPATIBILITY.zh-CN.md
│   ├── TASKS.md
│   ├── TASKS.zh-CN.md
│   ├── UPSTREAM.md
│   ├── UPSTREAM.zh-CN.md
│   └── ref/
│       ├── README.md
│       ├── finufft.md
│       ├── finufft.zh-CN.md
│       ├── jax-finufft.md
│       └── jax-finufft.zh-CN.md
└── vendor/finufft/         # git submodule, pinned to v2.6.0
```

## Install

See [`docs/INSTALL.md`](docs/INSTALL.md) for the CUDA wheel, optional CPU
FINUFFT wheel, and direct-DFT fallback.  The short version:

```bash
# CUDA (default)
pip install -e '.[test]'

# CPU with FINUFFT
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON
```

## Build from source

Prerequisites:

- CUDA toolkit (12.x tested; default CUDA build)
- FFTW3 development libraries (only for `WARP_FINUFFT_USE_CPU=ON`)
- CMake ≥ 3.24
- Python ≥ 3.10
- a C++17 compiler

```bash
git clone --recursive <this-repo>
cd warp-finufft-v0.0.1-dev.git

# Editable install; scikit-build-core invokes CMake and nanobind.
pip install -e '.[test]'
```

CPU-only build with FINUFFT (adds FFTW3; see `docs/DESIGN.md`):

```bash
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON
```

If the submodule was not cloned recursively:

```bash
git submodule update --init --recursive
```

Check that the extension and selected backend are reachable:

```python
import warp_finufft as wf
print(wf.__version__)
print(wf.backend_info())
```

## Benchmarks

The benchmark report is [`benchmarks/REPORT.md`](benchmarks/REPORT.md)
([中文](benchmarks/REPORT.zh-CN.md)). It contains the harness commands and the
Phase 7 study, including a per-stage pipeline flowchart (§4.6) that breaks down
each provider's wall time and shows why warp-finufft is fastest.

```bash
python benchmarks/run_warp_gpu.py --suite all --device 5 \
  --reps 5 --batches 3 --warmup 2
python benchmarks/run_warp_cpu.py --suite all \
  --reps 5 --batches 3 --warmup 2
python benchmarks/plot_results.py --exclude-providers numpy-cpu \
  --max-ratio 0
```

## Upstream versions

- `jax-finufft` reference: **v1.3.1**
- `finufft` submodule: **v2.6.0** (`dba30cc661af060250d1720f79e7828f0489976a`)

## License

Apache-2.0.  The binding is derived in part from `jax-finufft` (Apache-2.0) and
links against FINUFFT (Apache-2.0).  See [`NOTICE`](NOTICE) for attribution.
