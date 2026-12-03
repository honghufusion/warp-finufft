// nanobind entry point for warp_finufft.
//
// The numerical plan/execute bindings are implemented in phase 1 (see
// docs/TASKS.md).  This file deliberately exposes only backend discovery so a
// built wheel can be smoke-tested before the NUFFT entry points land.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <string>

#ifdef WARP_FINUFFT_HAVE_CUDA
#include <cuda_runtime.h>

#include "cufinufft_wrapper.h"
#endif

#ifdef WARP_FINUFFT_HAVE_CPU
#include "finufft_wrapper.h"
#endif

namespace nb = nanobind;

NB_MODULE(_warp_finufft, m) {
  m.doc() = "Compiled backend for warp_finufft";
  m.attr("__version__") = WARP_FINUFFT_VERSION;

  m.def("cufinufft_version", []() {
#ifdef WARP_FINUFFT_HAVE_CUDA
    return std::string(WARP_FINUFFT_FINUFFT_VERSION);
#else
    return std::string();
#endif
  });

  m.def("backend_info", []() {
    nb::dict info;
    info["name"] = "warp_finufft";
    info["native"] = true;
#ifdef WARP_FINUFFT_HAVE_CPU
    info["cpu"] = true;
    info["finufft_version"] = std::string(WARP_FINUFFT_FINUFFT_VERSION);
    finufft_opts cpu_opts;
    warp_finufft::cpu::default_opts<double>(&cpu_opts);
    info["cpu_default_upsampfac"] = cpu_opts.upsampfac;
#else
    info["cpu"] = false;
    info["finufft_version"] = "";
#endif
#ifdef WARP_FINUFFT_HAVE_CUDA
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    info["cuda"] = (status == cudaSuccess && device_count > 0);
    info["cuda_device_count"] = device_count;
    info["cuda_error"] = std::string(cudaGetErrorString(status));
    info["cufinufft_version"] = std::string(WARP_FINUFFT_FINUFFT_VERSION);

    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    info["default_upsampfac"] = opts.upsampfac;
    info["default_gpu_method"] = opts.gpu_method;
#else
    info["cuda"] = false;
    info["cuda_device_count"] = 0;
    info["cuda_error"] = "built without WARP_FINUFFT_USE_CUDA";
    info["cufinufft_version"] = "";
#endif
    return info;
  });
}
