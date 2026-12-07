// Shared nanobind registration helpers for warp_finufft.
//
// The package can build two independent extension modules in the same wheel:
//
//   * ``_warp_finufft_cuda`` -- cuFINUFFT / CUDA backend
//   * ``_warp_finufft_cpu``  -- FINUFFT CPU backend
//
// Keeping the modules separate means a machine without CUDA runtime libraries
// can still load the CPU module.  See ``csrc/module_cuda.cpp`` and
// ``csrc/module_cpu.cpp`` for the actual module entry points.

#include "bindings.h"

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

namespace warp_finufft {

void register_common(nb::module_ &m) {
  m.attr("__version__") = std::string(WARP_FINUFFT_VERSION);
}

#ifdef WARP_FINUFFT_HAVE_CUDA
void register_cuda(nb::module_ &m) {
  m.def("cufinufft_version", []() {
    return std::string(WARP_FINUFFT_FINUFFT_VERSION);
  });

  nb::class_<warp_finufft::Plan>(m, "Plan")
      .def(nb::init<int, int, const std::vector<int64_t> &, int, int, double,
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

  m.def("backend_info", []() {
    nb::dict info;
    info["name"] = "warp_finufft_cuda";
    info["backend"] = "cuda";
    info["native"] = true;
    info["cuda_module"] = true;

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
    return info;
  });
}
#endif

#ifdef WARP_FINUFFT_HAVE_CPU
void register_cpu(nb::module_ &m) {
  nb::class_<warp_finufft::CpuPlan>(m, "CpuPlan")
      .def(nb::init<int, int, const std::vector<int64_t> &, int, int, double,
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

  m.def("backend_info", []() {
    nb::dict info;
    info["name"] = "warp_finufft_cpu";
    info["backend"] = "cpu";
    info["native"] = true;
    info["cpu_module"] = true;
    info["cpu"] = true;
    info["finufft_version"] = std::string(WARP_FINUFFT_FINUFFT_VERSION);
    finufft_opts cpu_opts;
    warp_finufft::cpu::default_opts<double>(&cpu_opts);
    info["cpu_default_upsampfac"] = cpu_opts.upsampfac;
    return info;
  });
}
#endif

}  // namespace warp_finufft
