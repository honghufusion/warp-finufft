#ifndef _WARP_FINUFFT_PLAN_H_
#define _WARP_FINUFFT_PLAN_H_

#include <cstdint>
#include <vector>

namespace warp_finufft {

// A type-2 cuFINUFFT plan with a fixed shape/dtype/stream/device.
//
// Phase 1 supports type 2, 1D/2D, one transform per plan.  The Python layer
// owns the cache key; this class owns the native plan lifetime.
class Plan {
 public:
  Plan(int type, int dim, const std::vector<int64_t>& n_modes, int iflag,
       int ntrans, double eps, bool single, int modeord, double upsampfac,
       int gpu_method, int gpu_sort, int gpu_kerevalmeth,
       int gpu_maxbatchsize, int debug, int device_id, uint64_t stream);
  ~Plan();

  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;

  void setpts(uint64_t x, uint64_t y, int64_t n_j);
  void execute(uint64_t out, uint64_t src);

 private:
  template <typename T>
  void make_impl(const std::vector<int64_t>& n_modes, int type, int dim,
                 int iflag, int ntrans, double eps, int modeord,
                 double upsampfac, int gpu_method, int gpu_sort,
                 int gpu_kerevalmeth, int gpu_maxbatchsize, int debug,
                 int device_id);

  void* plan_ = nullptr;
  int dim_ = 0;
  bool single_ = false;
  uint64_t stream_ = 0;
};

}  // namespace warp_finufft

#endif
