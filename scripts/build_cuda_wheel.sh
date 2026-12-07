#!/usr/bin/env bash
# Build a CUDA-only wheel (no FINUFFT CPU backend, no FFTW).
set -euo pipefail
cd "$(dirname "$0")/.."

if ! python -c "import build" >/dev/null 2>&1; then
    echo "error: the Python 'build' package is required." >&2
    echo "Install it with: python -m pip install build" >&2
    exit 1
fi

CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-native}"

python -m build --wheel \
  --config-setting "cmake.define.WARP_FINUFFT_USE_CUDA=ON" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_CPU=OFF" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_OPENMP=OFF" \
  --config-setting "cmake.define.CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
