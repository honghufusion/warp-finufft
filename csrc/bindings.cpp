// nanobind entry point for warp_finufft.
//
// The numerical plan/execute bindings are implemented in phase 1 (see
// docs/TASKS.md).  This file deliberately exposes only backend discovery so a
// built wheel can be smoke-tested before the NUFFT entry points land.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <string>
#include <vector>

#ifdef WARP_FINUFFT_HAVE_CUDA
#include <cuda_runtime.h>

#include "cufinufft_wrapper.h"
#include "plan.h"
#endif

#ifdef WARP_FINUFFT_HAVE_CPU
#include "cpu_plan.h"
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

#ifdef WARP_FINUFFT_HAVE_CUDA
  nb::class_<warp_finufft::Plan>(m, "Plan")
      .def(nb::init<int, int, const std::vector<int64_t>&, int, int, double,
                    bool, int, double, int, int, int, int, int, int,
                    uint64_t>(),
           nb::arg("type"), nb::arg("dim"), nb::arg("n_modes"),
           nb::arg("iflag"), nb::arg("ntrans"), nb::arg("eps"),
           nb::arg("single"), nb::arg("modeord"), nb::arg("upsampfac"),
           nb::arg("gpu_method"), nb::arg("gpu_sort"),
           nb::arg("gpu_kerevalmeth"), nb::arg("gpu_maxbatchsize"),
           nb::arg("debug"), nb::arg("device_id"), nb::arg("stream"))
      .def("setpts", &warp_finufft::Plan::setpts, nb::arg("x"), nb::arg("y"),
           nb::arg("z"), nb::arg("n_j"), nb::arg("s"), nb::arg("t"),
           nb::arg("u"), nb::arg("n_k"))
      .def("execute", &warp_finufft::Plan::execute, nb::arg("c"),
           nb::arg("fk"))
      .def_prop_ro("type", &warp_finufft::Plan::type)
      .def_prop_ro("dim", &warp_finufft::Plan::dim)
      .def_prop_ro("ntrans", &warp_finufft::Plan::ntrans);
#endif

#ifdef WARP_FINUFFT_HAVE_CPU
  nb::class_<warp_finufft::CpuPlan>(m, "CpuPlan")
      .def(nb::init<int, int, const std::vector<int64_t>&, int, int, double,
                    bool, int, double, int, int, int, int, int, int, int,
                    int>(),
           nb::arg("type"), nb::arg("dim"), nb::arg("n_modes"),
           nb::arg("iflag"), nb::arg("ntrans"), nb::arg("eps"),
           nb::arg("single"), nb::arg("modeord"), nb::arg("upsampfac"),
           nb::arg("nthreads"), nb::arg("fftw"), nb::arg("spread_sort"),
           nb::arg("spread_kerevalmeth"), nb::arg("spread_kerpad"),
           nb::arg("spread_thread"), nb::arg("maxbatchsize"),
           nb::arg("debug"))
      .def("setpts", &warp_finufft::CpuPlan::setpts, nb::arg("x"),
           nb::arg("y"), nb::arg("z"), nb::arg("n_j"), nb::arg("s"),
           nb::arg("t"), nb::arg("u"), nb::arg("n_k"))
      .def("execute", &warp_finufft::CpuPlan::execute, nb::arg("c"),
           nb::arg("fk"))
      .def_prop_ro("type", &warp_finufft::CpuPlan::type)
      .def_prop_ro("dim", &warp_finufft::CpuPlan::dim)
      .def_prop_ro("ntrans", &warp_finufft::CpuPlan::ntrans);
#endif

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
