#ifndef _WARP_FINUFFT_CPU_PLAN_H_
#define _WARP_FINUFFT_CPU_PLAN_H_

#include <cstdint>
#include <vector>

namespace warp_finufft {

// A FINUFFT CPU plan with fixed type, shape, dtype, and options.
class CpuPlan {
 public:
  CpuPlan(int type, int dim, const std::vector<int64_t>& n_modes, int iflag,
          int ntrans, double eps, bool single, int modeord, double upsampfac,
          int nthreads, int fftw, int spread_sort, int spread_kerevalmeth,
          int spread_kerpad, int spread_thread, int maxbatchsize, int debug);
  ~CpuPlan();

  CpuPlan(const CpuPlan&) = delete;
  CpuPlan& operator=(const CpuPlan&) = delete;

  void setpts(uint64_t x, uint64_t y, uint64_t z, int64_t n_j,
              uint64_t s, uint64_t t, uint64_t u, int64_t n_k);
  void execute(uint64_t c, uint64_t fk);

  int type() const { return type_; }
  int dim() const { return dim_; }
  int ntrans() const { return ntrans_; }

 private:
  template <typename T>
  void make_impl(const std::vector<int64_t>& n_modes, int type, int dim,
                 int iflag, int ntrans, double eps, int modeord,
                 double upsampfac, int nthreads, int fftw, int spread_sort,
                 int spread_kerevalmeth, int spread_kerpad,
                 int spread_thread, int maxbatchsize, int debug);

  void* plan_ = nullptr;
  int type_ = 0;
  int dim_ = 0;
  int ntrans_ = 1;
  bool single_ = false;
};

}  // namespace warp_finufft

#endif
