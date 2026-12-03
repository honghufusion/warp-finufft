#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip wheel . --no-deps -w dist \
  -C cmake.define.WARP_FINUFFT_USE_CUDA=OFF \
  -C cmake.define.WARP_FINUFFT_USE_CPU=ON
