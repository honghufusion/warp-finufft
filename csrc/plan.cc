#include "plan.h"

#include <cuda_runtime_api.h>

#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>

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
    : type_(type), dim_(dim), ntrans_(ntrans), single_(single), stream_(stream) {
  if (type != 1 && type != 2 && type != 3) {
    throw std::invalid_argument("type must be 1, 2, or 3");
  }
  if (dim < 1 || dim > 3) {
    throw std::invalid_argument("dim must be 1, 2, or 3");
  }
  if (ntrans < 1) {
    throw std::invalid_argument("ntrans must be positive");
  }
  if (type == 3) {
    if (n_modes.size() != 1) {
      throw std::invalid_argument("type-3 n_modes must contain n_target");
    }
  } else if (static_cast<int>(n_modes.size()) != dim) {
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
  // jax-finufft uses the non-shared-memory method for 3D double, where the
  // default shared-memory path can exhaust per-block shared memory.
  if (std::is_same<T, double>::value && dim > 2 && opts.gpu_method == 0) {
    opts.gpu_method = 1;
  }
  opts.gpu_sort = gpu_sort;
  opts.gpu_kerevalmeth = gpu_kerevalmeth;
  opts.gpu_maxbatchsize = gpu_maxbatchsize;
  opts.debug = debug;
  opts.gpu_device_id = device_id;
  opts.gpu_stream = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_));

  int64_t n_k[3] = {1, 1, 1};
  if (type == 3) {
    n_k[0] = n_modes[0];
  } else {
    for (int d = 0; d < dim; ++d) {
      n_k[d] = n_modes[d];
    }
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

void Plan::setpts(uint64_t x, uint64_t y, uint64_t z, int64_t n_j,
                  uint64_t s, uint64_t t, uint64_t u, int64_t n_k) {
  if (plan_ == nullptr) {
    throw std::runtime_error("cuFINUFFT plan is not initialized");
  }
  if (n_j < 0) {
    throw std::invalid_argument("n_j must be non-negative");
  }
  if (x == 0) {
    throw std::invalid_argument("x pointer must not be null");
  }
  if (type_ == 3 && s == 0) {
    throw std::invalid_argument("type-3 s pointer must not be null");
  }

  int ret = 0;
  if (single_) {
    ret = gpu::setpts<float>(
        reinterpret_cast<gpu::plan_type<float>::type>(plan_), n_j,
        reinterpret_cast<float*>(x), reinterpret_cast<float*>(y),
        reinterpret_cast<float*>(z), n_k, reinterpret_cast<float*>(s),
        reinterpret_cast<float*>(t), reinterpret_cast<float*>(u));
  } else {
    ret = gpu::setpts<double>(
        reinterpret_cast<gpu::plan_type<double>::type>(plan_), n_j,
        reinterpret_cast<double*>(x), reinterpret_cast<double*>(y),
        reinterpret_cast<double*>(z), n_k, reinterpret_cast<double*>(s),
        reinterpret_cast<double*>(t), reinterpret_cast<double*>(u));
  }
  check_finufft(ret, "cuFINUFFT setpts");
}

void Plan::execute(uint64_t c, uint64_t fk) {
  if (plan_ == nullptr) {
    throw std::runtime_error("cuFINUFFT plan is not initialized");
  }
  if (c == 0 || fk == 0) {
    throw std::invalid_argument("c and fk pointers must not be null");
  }

  int ret = 0;
  if (single_) {
    ret = gpu::execute<float>(
        reinterpret_cast<gpu::plan_type<float>::type>(plan_),
        reinterpret_cast<std::complex<float>*>(c),
        reinterpret_cast<std::complex<float>*>(fk));
  } else {
    ret = gpu::execute<double>(
        reinterpret_cast<gpu::plan_type<double>::type>(plan_),
        reinterpret_cast<std::complex<double>*>(c),
        reinterpret_cast<std::complex<double>*>(fk));
  }
  check_finufft(ret, "cuFINUFFT execute");
}

}  // namespace warp_finufft
