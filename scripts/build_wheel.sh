#!/usr/bin/env bash
# Build the default combined wheel (CUDA + CPU) for the local platform.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! python -c "import build" >/dev/null 2>&1; then
    echo "error: the Python 'build' package is required." >&2
    echo "Install it with: python -m pip install build" >&2
    exit 1
fi

USE_CUDA="${WARP_FINUFFT_USE_CUDA:-ON}"
USE_CPU="${WARP_FINUFFT_USE_CPU:-ON}"
USE_DUCC0="${WARP_FINUFFT_USE_DUCC0:-OFF}"
USE_OPENMP="${WARP_FINUFFT_USE_OPENMP:-ON}"
CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-native}"

python -m build --wheel \
  --config-setting "cmake.define.WARP_FINUFFT_USE_CUDA=${USE_CUDA}" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_CPU=${USE_CPU}" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_DUCC0=${USE_DUCC0}" \
  --config-setting "cmake.define.WARP_FINUFFT_USE_OPENMP=${USE_OPENMP}" \
  --config-setting "cmake.define.CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
