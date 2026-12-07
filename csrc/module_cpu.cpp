#include <nanobind/nanobind.h>

#include "bindings.h"

NB_MODULE(_warp_finufft_cpu, m) {
  m.doc() = "FINUFFT CPU backend for warp_finufft";
  warp_finufft::register_common(m);
  warp_finufft::register_cpu(m);
}
