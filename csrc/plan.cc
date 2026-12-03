#include "plan.h"

#include <cuda_runtime_api.h>

#include <complex>
#include <stdexcept>
#include <string>

#include "cufinufft_wrapper.h"

namespace warp_finufft {
namespace {

void check_finufft(int code, const char* what) {
  // cuFINUFFT returns 1 for FINUFFT_WARN_EPS_TOO_SMALL, which is a warning.
  if (code > 1) {
    throw std::runtime_error(std::string(what) + " failed with code " +
                             std::to_string(code));
  }
}

}  // namespace

Plan::Plan(int type, int dim, const std::vector<int64_t>& n_modes, int iflag,
           int ntrans, double eps, bool single, int modeord, double upsampfac,
           int gpu_method, int gpu_sort, int gpu_kerevalmeth,
           int gpu_maxbatchsize, int debug, int device_id, uint64_t stream)
    : dim_(dim), single_(single), stream_(stream) {
  if (type != 2) {
    throw std::invalid_argument("Phase 1 supports only type-2 plans");
  }
  if (dim != 1 && dim != 2) {
    throw std::invalid_argument("Phase 1 supports only 1D and 2D plans");
  }
  if (ntrans != 1) {
    throw std::invalid_argument("Phase 1 supports ntrans == 1 only");
  }
  if (static_cast<int>(n_modes.size()) != dim) {
    throw std::invalid_argument("n_modes length must equal dim");
  }
  for (int64_t n : n_modes) {
    if (n <= 0) {
      throw std::invalid_argument("n_modes entries must be positive");
    }
  }

  if (single_) {
    make_impl<float>(n_modes, type, dim, iflag, ntrans, eps, modeord,
                     upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
                     gpu_maxbatchsize, debug, device_id);
  } else {
    make_impl<double>(n_modes, type, dim, iflag, ntrans, eps, modeord,
                      upsampfac, gpu_method, gpu_sort, gpu_kerevalmeth,
                      gpu_maxbatchsize, debug, device_id);
  }
}

template <typename T>
void Plan::make_impl(const std::vector<int64_t>& n_modes, int type, int dim,
                     int iflag, int ntrans, double eps, int modeord,
                     double upsampfac, int gpu_method, int gpu_sort,
                     int gpu_kerevalmeth, int gpu_maxbatchsize, int debug,
                     int device_id) {
  using plan_t = typename gpu::plan_type<T>::type;

  cufinufft_opts opts;
  gpu::default_opts<T>(&opts);
  opts.modeord = modeord;
  opts.upsampfac = upsampfac;
  opts.gpu_method = gpu_method;
  opts.gpu_sort = gpu_sort;
  opts.gpu_kerevalmeth = gpu_kerevalmeth;
  opts.gpu_maxbatchsize = gpu_maxbatchsize;
  opts.debug = debug;
  opts.gpu_device_id = device_id;
  opts.gpu_stream = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_));

  int64_t n_k[3] = {n_modes[0], 1, 1};
  if (dim > 1) {
    n_k[1] = n_modes[1];
  }

  plan_t plan = nullptr;
  const int ret = gpu::makeplan<T>(type, dim, n_k, iflag, ntrans,
                                   static_cast<T>(eps), &plan, &opts);
  check_finufft(ret, "cuFINUFFT makeplan");
  plan_ = reinterpret_cast<void*>(plan);
}

Plan::~Plan() {
  if (plan_ == nullptr) {
    return;
  }
  if (stream_ != 0) {
    cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_));
  }
  if (single_) {
    gpu::destroy<float>(reinterpret_cast<gpu::plan_type<float>::type>(plan_));
  } else {
    gpu::destroy<double>(reinterpret_cast<gpu::plan_type<double>::type>(plan_));
  }
  plan_ = nullptr;
}

void Plan::setpts(uint64_t x, uint64_t y, int64_t n_j) {
  if (plan_ == nullptr) {
    throw std::runtime_error("cuFINUFFT plan is not initialized");
  }
  if (n_j < 0) {
    throw std::invalid_argument("n_j must be non-negative");
  }
  if (x == 0) {
    throw std::invalid_argument("x pointer must not be null");
  }

  int ret = 0;
  if (single_) {
    ret = gpu::setpts<float>(
        reinterpret_cast<gpu::plan_type<float>::type>(plan_), n_j,
        reinterpret_cast<float*>(x), reinterpret_cast<float*>(y), nullptr, 0,
        nullptr, nullptr, nullptr);
  } else {
    ret = gpu::setpts<double>(
        reinterpret_cast<gpu::plan_type<double>::type>(plan_), n_j,
        reinterpret_cast<double*>(x), reinterpret_cast<double*>(y), nullptr, 0,
        nullptr, nullptr, nullptr);
  }
  check_finufft(ret, "cuFINUFFT setpts");
}

void Plan::execute(uint64_t out, uint64_t src) {
  if (plan_ == nullptr) {
    throw std::runtime_error("cuFINUFFT plan is not initialized");
  }
  if (out == 0 || src == 0) {
    throw std::invalid_argument("input and output pointers must not be null");
  }

  int ret = 0;
  if (single_) {
    ret = gpu::execute<float>(
        reinterpret_cast<gpu::plan_type<float>::type>(plan_),
        reinterpret_cast<std::complex<float>*>(out),
        reinterpret_cast<std::complex<float>*>(src));
  } else {
    ret = gpu::execute<double>(
        reinterpret_cast<gpu::plan_type<double>::type>(plan_),
        reinterpret_cast<std::complex<double>*>(out),
        reinterpret_cast<std::complex<double>*>(src));
  }
  check_finufft(ret, "cuFINUFFT execute");
}

}  // namespace warp_finufft
