#include "finufft_wrapper.h"

namespace warp_finufft {
namespace cpu {

template <>
void default_opts<float>(finufft_opts* opts) {
  finufftf_default_opts(opts);
}

template <>
void default_opts<double>(finufft_opts* opts) {
  finufft_default_opts(opts);
}

template <>
int makeplan<float>(int type, int dim, int64_t* nmodes, int iflag, int ntr,
                    float eps, typename plan_type<float>::type* plan,
                    finufft_opts* opts) {
  return finufftf_makeplan(type, dim, nmodes, iflag, ntr, eps, plan, opts);
}

template <>
int makeplan<double>(int type, int dim, int64_t* nmodes, int iflag, int ntr,
                     double eps, typename plan_type<double>::type* plan,
                     finufft_opts* opts) {
  return finufft_makeplan(type, dim, nmodes, iflag, ntr, eps, plan, opts);
}

template <>
int setpts<float>(typename plan_type<float>::type plan, int64_t M, float* x,
                  float* y, float* z, int64_t N, float* s, float* t,
                  float* u) {
  return finufftf_setpts(plan, M, x, y, z, N, s, t, u);
}

template <>
int setpts<double>(typename plan_type<double>::type plan, int64_t M, double* x,
                   double* y, double* z, int64_t N, double* s, double* t,
                   double* u) {
  return finufft_setpts(plan, M, x, y, z, N, s, t, u);
}

template <>
int execute<float>(typename plan_type<float>::type plan, std::complex<float>* c,
                   std::complex<float>* f) {
  return finufftf_execute(plan, c, f);
}

template <>
int execute<double>(typename plan_type<double>::type plan,
                    std::complex<double>* c, std::complex<double>* f) {
  return finufft_execute(plan, c, f);
}

template <>
void destroy<float>(typename plan_type<float>::type plan) {
  finufftf_destroy(plan);
}

template <>
void destroy<double>(typename plan_type<double>::type plan) {
  finufft_destroy(plan);
}

}  // namespace cpu
}  // namespace warp_finufft
