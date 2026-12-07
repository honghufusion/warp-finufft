#!/usr/bin/env bash
# Build a CPU-only wheel using DUCC0 (no FFTW, no CUDA runtime).
set -euo pipefail
cd "$(dirname "$0")/.."

if ! python -c "import build" >/dev/null 2>&1; then
    echo "error: the Python 'build' package is required." >&2
    echo "Install it with: python -m pip install build" >&2
    exit 1
fi

python -m build --wheel \
  --config-setting "cmake.define.WARP_FINUFFT_USE_CUDA=OFF" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_CPU=ON" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_DUCC0=ON" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_OPENMP=OFF" \
  --config-setting "cmake.define.FINUFFT_ARCH_FLAGS="
