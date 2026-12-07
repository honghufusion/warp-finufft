#include <nanobind/nanobind.h>

#include "bindings.h"

NB_MODULE(_warp_finufft_cuda, m) {
  m.doc() = "CUDA/cuFINUFFT backend for warp_finufft";
  warp_finufft::register_common(m);
  warp_finufft::register_cuda(m);
}
