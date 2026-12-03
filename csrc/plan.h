#ifndef _WARP_FINUFFT_PLAN_H_
#define _WARP_FINUFFT_PLAN_H_

#include <cstdint>
#include <vector>

namespace warp_finufft {

// A cuFINUFFT plan with a fixed type, shape, dtype, stream, and device.
//
// Phase 2 supports type 1/2/3, 1D/2D/3D, and an ntrans batch.  The Python
// layer owns the cache key; this class owns the native plan lifetime.
class Plan {
 public:
  Plan(int type, int dim, const std::vector<int64_t>& n_modes, int iflag,
       int ntrans, double eps, bool single, int modeord, double upsampfac,
       int gpu_method, int gpu_sort, int gpu_kerevalmeth,
       int gpu_maxbatchsize, int debug, int device_id, uint64_t stream);
  ~Plan();

  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;

  // Type 1/2 use x/y/z and no target frequencies.  Type 3 also uses
  // s/t/u with n_k target frequencies.
  void setpts(uint64_t x, uint64_t y, uint64_t z, int64_t n_j,
              uint64_t s, uint64_t t, uint64_t u, int64_t n_k);

  // Type 1/3: c is the source, fk is the output.
  // Type 2:   c is the output, fk is the source.
  void execute(uint64_t c, uint64_t fk);

  int type() const { return type_; }
  int dim() const { return dim_; }
  int ntrans() const { return ntrans_; }

 private:
  template <typename T>
  void make_impl(const std::vector<int64_t>& n_modes, int type, int dim,
                 int iflag, int ntrans, double eps, int modeord,
                 double upsampfac, int gpu_method, int gpu_sort,
                 int gpu_kerevalmeth, int gpu_maxbatchsize, int debug,
                 int device_id);

  void* plan_ = nullptr;
  int type_ = 0;
  int dim_ = 0;
  int ntrans_ = 1;
  bool single_ = false;
  uint64_t stream_ = 0;
};

}  // namespace warp_finufft

#endif
