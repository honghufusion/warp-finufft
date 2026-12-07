# Installation and wheel variants

`warp-finufft` builds two optional Python extension modules:

* `_warp_finufft_cuda` -- CUDA / cuFINUFFT backend
* `_warp_finufft_cpu`  -- FINUFFT CPU backend

A single wheel can contain both modules.  CUDA arrays are dispatched to
cuFINUFFT, CPU arrays are dispatched to FINUFFT, and the direct-DFT fallback
in `warp_finufft._reference` is used when the matching native module cannot be
loaded.

## Published wheels

The first release targets Python 3.12, 3.13, and 3.14 on Linux x86_64 only:

| Platform | Contents | Notes |
|---|---|---|
| Linux x86_64 `manylinux_2_28` | `_warp_finufft_cuda` + `_warp_finufft_cpu` | CUDA 12 runtime required for the CUDA module; CPU module uses DUCC0 |
| source distribution | build-relevant `vendor/finufft` subset | build any supported combination from source |

macOS, Linux aarch64, Windows, PyPy, musllinux, free-threaded Python, and
CUDA 13 are not part of the first hosted wheel matrix.  Source builds remain
available for those platforms where the dependencies can be satisfied.

Install the default binary:

```bash
pip install warp-finufft
```

On Linux x86_64, the CUDA module needs CUDA 12 runtime libraries.  Either use
a system CUDA 12 installation, or install the runtime from PyPI:

```bash
pip install 'warp-finufft[cuda12]'
```

The `cuda12` extra installs `nvidia-cuda-runtime-cu12` and
`nvidia-cufft-cu12`.  `warp_finufft` preloads those libraries before importing
the CUDA extension, so `LD_LIBRARY_PATH` is not required.

Supported GPUs: compute capability 8.9 and newer, i.e. Ada Lovelace and
later (RTX 40 series, L4/L40, H100/H200, B100/B200, RTX 50 series,
RTX PRO 6000 Blackwell).  Blackwell GPUs additionally require a CUDA 12.8+
runtime.  The CUDA module is not compatible with older GPUs (Turing, Ampere,
Volta): kernels fail at launch with a "no kernel image" error.  On such
machines use a CPU device instead; the CPU module still works.

## Requirements for source builds

- Python 3.12, 3.13, or 3.14
- `warp-lang >= 1.19`
- CMake >= 3.24
- nanobind >= 2.9
- scikit-build-core >= 0.11
- setuptools-scm >= 8
- CUDA toolkit 12.x for the CUDA backend
- FFTW3 development libraries **or** DUCC0 for the CPU backend
- a C++17 compiler

## Combined CPU + CUDA build (default)

```bash
git submodule update --init --recursive
pip install -e '.[test]'
```

This sets:

```cmake
WARP_FINUFFT_USE_CUDA=ON
WARP_FINUFFT_USE_CPU=ON
```

The CUDA backend is built from the vendored FINUFFT submodule.  The CPU
backend uses FFTW by default; set `WARP_FINUFFT_USE_DUCC0=ON` to use DUCC0
instead and avoid the GPL FFTW dependency.

Build a redistributable combined wheel:

```bash
./scripts/build_wheel.sh
```

Build the standard source distribution:

```bash
./scripts/build_sdist.sh
```

For release wheels, `CMAKE_CUDA_ARCHITECTURES` should be set explicitly
(`all` in the PyPI build) rather than left as `native`.

## CPU-only build

```bash
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON \
  -C cmake.define.WARP_FINUFFT_USE_DUCC0=ON
```

Or:

```bash
./scripts/build_cpu_wheel.sh
```

The CPU wheel uses DUCC0, so it does not bundle or require FFTW.  OpenMP is
disabled in published wheels; enable `WARP_FINUFFT_USE_OPENMP=ON` for a
local multi-threaded CPU build if your platform provides an OpenMP runtime.

## CUDA-only build

```bash
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=ON \
  -C cmake.define.WARP_FINUFFT_USE_CPU=OFF
```

Or:

```bash
./scripts/build_cuda_wheel.sh
```

## Direct-DFT fallback

If neither native module is available, CPU and CUDA arrays use the direct-DFT
fallback.  It is exact but O(KQ), so it is intended for small problems and for
machines without the matching native backend:

```python
import warp as wp
import warp_finufft as wf

x = wp.array(points, dtype=wp.float64, device="cpu")
f = wp.array(coefficients, dtype=wp.vec2d, device="cpu")
out = wf.nufft2(f, x)  # FINUFFT CPU if available, otherwise direct DFT
```

## Installed FINUFFT files

Like `jax-finufft`, the wheel installs the built FINUFFT CMake package inside
the Python package:

```text
warp_finufft/
├── _warp_finufft_cuda...so
├── _warp_finufft_cpu...so
├── include/
├── lib/
│   ├── libfinufft.a
│   ├── libcufinufft.a          # CUDA wheels
│   └── cmake/finufft/
└── share/
    ├── finufft/examples/
    └── licenses/finufft/
```

These files are not needed for the Python API.  They allow downstream CMake
projects to locate FINUFFT from the installed package:

```cmake
set(FINUFFT_DIR "${Python_SitePackages}/warp_finufft/lib/cmake/finufft")
find_package(finufft REQUIRED)
```

## Runtime checks

```python
import warp_finufft as wf
print(wf.backend_info())
```

Useful fields:

* `cuda_module` -- `_warp_finufft_cuda` loaded successfully
* `cpu_module`  -- `_warp_finufft_cpu` loaded successfully
* `cuda` -- a CUDA device is currently visible
* `cpu` -- the CPU FINUFFT backend is available
* `cuda_error` / `cpu_error` -- module load or driver errors, when present

A missing module is a fallback, not an import-time crash.  On a machine
without CUDA runtime libraries, `cuda_module` is `False` while
`cpu_module` can still be `True`.

## CI分工

* `.github/workflows/ci.yml` is the fast development check.  It builds the
  CPU-only DUCC0 path on Linux for Python 3.12/3.13/3.14 and performs a
  clean-room source-distribution install.  It does not build CUDA wheels.
* `.github/workflows/wheels.yml` is the release/build workflow.  It builds the
  Linux x86_64 combined CPU + CUDA wheel matrix with `cibuildwheel`, builds the
  sdist, and publishes exact version tags to TestPyPI/PyPI.

Full CUDA correctness should be verified on a GPU host before tagging a
release; see `RELEASING.md`.
