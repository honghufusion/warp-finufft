#!/usr/bin/env bash
# Install the CUDA math development packages required by cuFINUFFT if the
# manylinux_cuda image does not already provide them.
set -euo pipefail

has_any() {
    local path
    for path in "$@"; do
        if [ -e "${path}" ]; then
            return 0
        fi
    done
    return 1
}

missing=0

has_any \
    /usr/local/cuda/include/cufft.h \
    /usr/local/cuda/targets/x86_64-linux/include/cufft.h || missing=1

has_any \
    /usr/local/cuda/lib64/libcufft.so \
    /usr/local/cuda/targets/x86_64-linux/lib/libcufft.so || missing=1

has_any \
    /usr/local/cuda/include/cublas_api.h \
    /usr/local/cuda/targets/x86_64-linux/include/cublas_api.h || missing=1

has_any \
    /usr/local/cuda/lib64/libcublas.so \
    /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so || missing=1

if [ "${missing}" -eq 1 ]; then
    yum install -y yum-utils
    yum-config-manager --add-repo \
        https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo || true
    yum install -y \
        libcufft-12-9 \
        libcufft-devel-12-9 \
        libcublas-12-9 \
        libcublas-devel-12-9
fi

yum clean all
