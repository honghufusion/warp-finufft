#pragma once

#include <nanobind/nanobind.h>

namespace warp_finufft {

void register_common(nanobind::module_ &m);
void register_cuda(nanobind::module_ &m);
void register_cpu(nanobind::module_ &m);

}  // namespace warp_finufft
