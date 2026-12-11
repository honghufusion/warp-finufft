# warp-finufft

[![CI](https://github.com/honghufusion/warp-finufft/actions/workflows/ci.yml/badge.svg)](https://github.com/honghufusion/warp-finufft/actions/workflows/ci.yml)
[![Wheels](https://github.com/honghufusion/warp-finufft/actions/workflows/wheels.yml/badge.svg)](https://github.com/honghufusion/warp-finufft/actions/workflows/wheels.yml)
[![PyPI version](https://img.shields.io/pypi/v/warp-finufft)](https://pypi.org/project/warp-finufft/)
[![Python versions](https://img.shields.io/pypi/pyversions/warp-finufft)](https://pypi.org/project/warp-finufft/)
[![Downloads](https://img.shields.io/pypi/dm/warp-finufft)](https://pypistats.org/packages/warp-finufft)
[![License](https://img.shields.io/github/license/honghufusion/warp-finufft)](https://github.com/honghufusion/warp-finufft/blob/main/LICENSE)

Warp bindings for the Flatiron Institute Nonuniform Fast Fourier Transform
library ([FINUFFT](https://github.com/flatironinstitute/finufft)).

`warp-finufft` exposes the same public NUFFT interface as
[jax-finufft](https://github.com/flatironinstitute/jax-finufft) — `nufft1`,
`nufft2`, and `nufft3` — but operates on [Warp](https://github.com/NVIDIA/warp)
arrays and launches NVIDIA's cuFINUFFT on the CUDA backend.  The goal is that a
JAX caller can port code by replacing the import and the array type, without
rethinking the transform API.

> **Status: alpha.**
> The jax-finufft-compatible API (`nufft1`, `nufft2`, `nufft3`), CUDA
> cuFINUFFT backend, FINUFFT CPU backend, direct-DFT fallback, plan caching,
> CUDA graph capture, and explicit JVP/VJP are implemented, and wheels are
> available on PyPI. Point-coordinate VJPs are not implemented yet. The native
> backend is split into `_warp_finufft_cuda` and `_warp_finufft_cpu` extension
> modules so both can ship in the same wheel without blocking each other; see
> [`docs/TASKS.md`](https://github.com/honghufusion/warp-finufft/blob/main/docs/TASKS.md) for the roadmap.

## Install

Install the binary from PyPI:

```bash
pip install warp-finufft
```

The Linux x86_64 wheels contain both the CUDA and CPU extension modules.
The CUDA module needs a CUDA 12 runtime; install the optional `cuda12` extra
to get the runtime from PyPI instead of a system CUDA installation.  CUDA
wheels target compute capability 8.9+ (Ada Lovelace and newer, e.g. RTX 40
series, H100/H200, B100/B200, RTX 50 series, RTX PRO 6000 Blackwell;
Blackwell additionally needs a CUDA 12.8+ runtime):

```bash
pip install 'warp-finufft[cuda12]'
```

See [`docs/INSTALL.md`](https://github.com/honghufusion/warp-finufft/blob/main/docs/INSTALL.md) for the full wheel matrix and the
direct-DFT fallback.  To build from source instead, see
[Build from source](#build-from-source).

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
`cufinufft_opts` fields.  See [`src/warp_finufft/options.py`](https://github.com/honghufusion/warp-finufft/blob/main/src/warp_finufft/options.py).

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
| backends | CPU (FINUFFT) + CUDA (cuFINUFFT) | CUDA (cuFINUFFT) + FINUFFT CPU in one wheel; direct DFT fallback |

`warp_finufft` targets CUDA first.  The default build produces two extension
modules, `_warp_finufft_cuda` and `_warp_finufft_cpu`; a single wheel can
contain both.  CUDA arrays use cuFINUFFT, CPU arrays use FINUFFT, and a
direct-DFT fallback is used when the matching native module is unavailable.

## Benchmarks

The benchmark report is [`benchmarks/REPORT.md`](https://github.com/honghufusion/warp-finufft/blob/main/benchmarks/REPORT.md)
([中文](https://github.com/honghufusion/warp-finufft/blob/main/benchmarks/REPORT.zh-CN.md)). It contains the harness commands and the
benchmark study, including a per-stage pipeline flowchart (§4.6) that breaks down
each provider's wall time and shows why warp-finufft is fastest.

```bash
python benchmarks/run_warp_gpu.py --suite all --device 5 \
  --reps 5 --batches 3 --warmup 2
python benchmarks/run_warp_cpu.py --suite all \
  --reps 5 --batches 3 --warmup 2
python benchmarks/plot_results.py --exclude-providers numpy-cpu \
  --max-ratio 0
```

<img src="https://raw.githubusercontent.com/honghufusion/warp-finufft/main/benchmarks/figures/flow_cmp_t2_2d_65k.png"
     alt="flow_cmp_t2_2d_65k"
     width="550">

## Build from source

Prerequisites:

- Python 3.12, 3.13, or 3.14
- CMake ≥ 3.24 and a C++17 compiler
- CUDA toolkit 12.x for the CUDA backend
- FFTW3 development libraries **or** DUCC0 for the CPU backend
  (`WARP_FINUFFT_USE_DUCC0=ON` avoids the GPL FFTW dependency)

```bash
git clone --recursive <this-repo>
cd warp-finufft.git

# Editable install; scikit-build-core invokes CMake and nanobind.
# The default builds both _warp_finufft_cuda and _warp_finufft_cpu.
pip install -e '.[test]'
```

CPU-only build:

```bash
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON \
  -C cmake.define.WARP_FINUFFT_USE_DUCC0=ON
```

If the submodule was not cloned recursively:

```bash
git submodule update --init --recursive
```

Check that the extension modules and selected backends are reachable:

```python
import warp_finufft as wf
print(wf.__version__)
print(wf.backend_info())
```

`backend_info()` reports both module availability (`cuda_module`,
`cpu_module`) and runtime availability (`cuda`, `cpu`).

## Layout

```text
warp-finufft.git/
├── CMakeLists.txt          # nanobind extensions + vendored FINUFFT
├── pyproject.toml          # scikit-build-core + cibuildwheel configuration
├── RELEASING.md            # PyPI release checklist
├── csrc/
│   ├── bindings.h          # shared nanobind registration helpers
│   ├── bindings.cpp        # CUDA/CPU registration implementations
│   ├── module_cuda.cpp     # `_warp_finufft_cuda` entry point
│   ├── module_cpu.cpp      # `_warp_finufft_cpu` entry point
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
│   ├── build_wheel.sh      # default combined CPU + CUDA wheel
│   ├── build_cpu_wheel.sh  # CPU-only wheel
│   ├── build_cuda_wheel.sh # CUDA-only wheel
│   └── build_sdist.sh      # standard source distribution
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

## Release

`.github/workflows/wheels.yml` builds the Python 3.12/3.13/3.14 Linux x86_64
wheel matrix and the source distribution.  Version tags are published to
TestPyPI or PyPI according to the tag name.  The release checklist, TestPyPI
procedure, and trusted-publisher setup are in [`RELEASING.md`](https://github.com/honghufusion/warp-finufft/blob/main/RELEASING.md).

## Upstream versions

| Component | Version | Notes |
|---|---|---|
| `jax-finufft` reference | v1.3.1 | API compatibility target |
| `finufft` submodule | v2.6.0 (`dba30cc6`) | vendored, pinned |

## License

Apache-2.0.  The binding is derived in part from `jax-finufft` (Apache-2.0) and
links against FINUFFT (Apache-2.0).  See [`NOTICE`](https://github.com/honghufusion/warp-finufft/blob/main/NOTICE) for attribution.
