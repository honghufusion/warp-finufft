# Installation and wheel variants

`warp-finufft` builds a single Python extension, but the native backend is
selected at CMake time.  The default is a CUDA wheel; the CPU FINUFFT backend
and the zero-dependency direct-DFT fallback are separate choices.

## Requirements

- Python >= 3.10
- `warp-lang >= 1.17` (tested with 1.19)
- CMake >= 3.24
- nanobind >= 2.9
- scikit-build-core >= 0.11
- CUDA toolkit for the CUDA backend
- FFTW3 development libraries for the optional CPU FINUFFT backend
- a C++17 compiler

## CUDA wheel (default)

```bash
git submodule update --init --recursive
pip install -e '.[test]'
```

This sets:

```cmake
WARP_FINUFFT_USE_CUDA=ON
WARP_FINUFFT_USE_CPU=OFF
```

`libcufinufft.a` is built from the vendored FINUFFT submodule and linked
statically into `_warp_finufft`.  The wheel does not need a separate
`libcufinufft.so`.

Build a redistributable wheel:

```bash
./scripts/build_cuda_wheel.sh
```

The wheel is written to `dist/`.  CUDA 12.x is the tested line; CUDA 13 needs
a separate build and is not yet in the compatibility matrix.

## CPU wheel with FINUFFT

```bash
sudo apt-get install libfftw3-dev   # or provide FFTW3 another way
pip install -e '.[test]' \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON
```

Or:

```bash
./scripts/build_cpu_wheel.sh
```

This adds `libfinufft` and links FFTW3 (`fftw3`, `fftw3f`, optional OpenMP
variants).  FFTW3 is GPLv2+; review the distribution implications before
shipping a wheel.  `FINUFFT_USE_DUCC0=ON` can replace FFTW3 at build time.

Keep CPU and CUDA wheels separate so CUDA users are not forced to install
FFTW.  Both variants expose the same Python API.

## CPU without FINUFFT

If `WARP_FINUFFT_USE_CPU=OFF` (or the extension has no CPU backend), CPU
arrays use the direct-DFT fallback in `warp_finufft._reference`.  It has no
external native dependency and is exact, but is O(KQ).  The dispatch is
automatic:

```python
import warp as wp
import warp_finufft as wf

x = wp.array(points, dtype=wp.float64, device="cpu")
f = wp.array(coefficients, dtype=wp.vec2d, device="cpu")
out = wf.nufft2(f, x)          # FINUFFT CPU if built, otherwise direct DFT
```

`wf.backend_info()` reports `{"cuda": bool, "cpu": bool, ...}` so an
application can make the choice explicit.

## Runtime checks

```python
import warp_finufft as wf
print(wf.backend_info())
```

On a CPU-only build, `cuda=False`; on a CUDA build without a CPU backend,
`cpu=False`.  A missing backend is a fallback, not an import-time crash.

## CI

`.github/workflows/ci.yml` runs the CPU build/test path on Linux.  CUDA wheel
builds are heavier and require a matching toolkit; use `scripts/build_cuda_wheel.sh`
on a CUDA build host or a self-hosted GPU runner.
