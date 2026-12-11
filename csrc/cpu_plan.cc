#include "cpu_plan.h"

#include <complex>
#include <stdexcept>
#include <string>

#include "finufft_wrapper.h"

namespace warp_finufft {
namespace {

void check_finufft(int code, const char* what) {
  if (code > 1) {
    throw std::runtime_error(std::string(what) + " failed with code " +
                             std::to_string(code));
  }
}

}  // namespace

CpuPlan::CpuPlan(int type, int dim, const std::vector<int64_t>& n_modes,
                 int iflag, int ntrans, double eps, bool single, int modeord,
                 double upsampfac, int nthreads, int fftw, int spread_sort,
                 int spread_kerevalmeth, int spread_kerpad, int spread_thread,
                 int maxbatchsize, int debug)
    : type_(type), dim_(dim), ntrans_(ntrans), single_(single) {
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
                     upsampfac, nthreads, fftw, spread_sort,
                     spread_kerevalmeth, spread_kerpad, spread_thread,
                     maxbatchsize, debug);
  } else {
    make_impl<double>(n_modes, type, dim, iflag, ntrans, eps, modeord,
                      upsampfac, nthreads, fftw, spread_sort,
                      spread_kerevalmeth, spread_kerpad, spread_thread,
                      maxbatchsize, debug);
  }
}

template <typename T>
void CpuPlan::make_impl(const std::vector<int64_t>& n_modes, int type, int dim,
                        int iflag, int ntrans, double eps, int modeord,
                        double upsampfac, int nthreads, int fftw,
                        int spread_sort, int spread_kerevalmeth,
                        int spread_kerpad, int spread_thread,
                        int maxbatchsize, int debug) {
  using plan_t = typename cpu::plan_type<T>::type;

  finufft_opts opts;
  cpu::default_opts<T>(&opts);
  opts.modeord = modeord;
  opts.upsampfac = upsampfac;
  opts.nthreads = nthreads;
  opts.fftw = fftw;
  opts.spread_sort = spread_sort;
  // spread_kerevalmeth, spread_kerpad, and spread_thread are deprecated
  // no-ops in FINUFFT 2.6: Horner evaluation, internal padding, and
  // whole-batch spreading are unconditional.  The parameters and the Python
  // Opts fields stay for jax-finufft compatibility but are not forwarded.
  (void)spread_kerevalmeth;
  (void)spread_kerpad;
  (void)spread_thread;
  opts.maxbatchsize = maxbatchsize;
  opts.debug = debug;

  int64_t n_k[3] = {1, 1, 1};
  if (type == 3) {
    n_k[0] = n_modes[0];
  } else {
    for (int d = 0; d < dim; ++d) {
      n_k[d] = n_modes[d];
    }
  }

  plan_t plan = nullptr;
  const int ret = cpu::makeplan<T>(type, dim, n_k, iflag, ntrans,
                                   static_cast<T>(eps), &plan, &opts);
  check_finufft(ret, "FINUFFT makeplan");
  plan_ = reinterpret_cast<void*>(plan);
}

CpuPlan::~CpuPlan() {
  if (plan_ == nullptr) {
    return;
  }
  if (single_) {
    cpu::destroy<float>(reinterpret_cast<cpu::plan_type<float>::type>(plan_));
  } else {
    cpu::destroy<double>(reinterpret_cast<cpu::plan_type<double>::type>(plan_));
  }
  plan_ = nullptr;
}

void CpuPlan::setpts(uint64_t x, uint64_t y, uint64_t z, int64_t n_j,
                     uint64_t s, uint64_t t, uint64_t u, int64_t n_k) {
  if (plan_ == nullptr) {
    throw std::runtime_error("FINUFFT plan is not initialized");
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
    ret = cpu::setpts<float>(
        reinterpret_cast<cpu::plan_type<float>::type>(plan_), n_j,
        reinterpret_cast<float*>(x), reinterpret_cast<float*>(y),
        reinterpret_cast<float*>(z), n_k, reinterpret_cast<float*>(s),
        reinterpret_cast<float*>(t), reinterpret_cast<float*>(u));
  } else {
    ret = cpu::setpts<double>(
        reinterpret_cast<cpu::plan_type<double>::type>(plan_), n_j,
        reinterpret_cast<double*>(x), reinterpret_cast<double*>(y),
        reinterpret_cast<double*>(z), n_k, reinterpret_cast<double*>(s),
        reinterpret_cast<double*>(t), reinterpret_cast<double*>(u));
  }
  check_finufft(ret, "FINUFFT setpts");
}

void CpuPlan::execute(uint64_t c, uint64_t fk) {
  if (plan_ == nullptr) {
    throw std::runtime_error("FINUFFT plan is not initialized");
  }
  if (c == 0 || fk == 0) {
    throw std::invalid_argument("c and fk pointers must not be null");
  }

  int ret = 0;
  if (single_) {
    ret = cpu::execute<float>(
        reinterpret_cast<cpu::plan_type<float>::type>(plan_),
        reinterpret_cast<std::complex<float>*>(c),
        reinterpret_cast<std::complex<float>*>(fk));
  } else {
    ret = cpu::execute<double>(
        reinterpret_cast<cpu::plan_type<double>::type>(plan_),
        reinterpret_cast<std::complex<double>*>(c),
        reinterpret_cast<std::complex<double>*>(fk));
  }
  check_finufft(ret, "FINUFFT execute");
}

}  // namespace warp_finufft
