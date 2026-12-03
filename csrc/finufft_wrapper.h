// Typed FINUFFT CPU plan helpers.
//
// Derived from jax-finufft 1.3.1 (Apache-2.0); the interface is unchanged and
// the namespace is warp_finufft::cpu.

#ifndef _WARP_FINUFFT_FINUFFT_WRAPPER_H_
#define _WARP_FINUFFT_FINUFFT_WRAPPER_H_

#include <complex>
#include <cstdint>

#include "finufft.h"

namespace warp_finufft {
namespace cpu {

template <typename T>
struct plan_type;

template <>
struct plan_type<double> {
  typedef finufft_plan type;
};

template <>
struct plan_type<float> {
  typedef finufftf_plan type;
};

template <typename T>
void default_opts(finufft_opts* opts);

template <typename T>
int makeplan(int type, int dim, int64_t* nmodes, int iflag, int ntr, T eps,
             typename plan_type<T>::type* plan, finufft_opts* opts);

template <typename T>
int setpts(typename plan_type<T>::type plan, int64_t M, T* x, T* y, T* z,
           int64_t N, T* s, T* t, T* u);

template <typename T>
int execute(typename plan_type<T>::type plan, std::complex<T>* c,
            std::complex<T>* f);

template <typename T>
void destroy(typename plan_type<T>::type plan);

}  // namespace cpu
}  // namespace warp_finufft

#endif
