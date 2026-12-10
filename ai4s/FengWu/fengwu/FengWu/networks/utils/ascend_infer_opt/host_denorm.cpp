// Private benchmark candidate. No fast-math or fused FP64 multiply-add.
#include <cstdint>
#include <omp.h>
extern "C" void fengwu_denorm(const float* __restrict__ x,
                              const double* __restrict__ stds,
                              const double* __restrict__ means,
                              double* __restrict__ y,
                              int64_t channels, int64_t plane, int threads) {
  constexpr int64_t chunk = 32768;
  const int64_t chunks = (plane + chunk - 1) / chunk;
  #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
  for (int64_t c = 0; c < channels; ++c) {
    for (int64_t block = 0; block < chunks; ++block) {
      const int64_t start = block * chunk;
      const int64_t end = (start + chunk < plane ? start + chunk : plane);
      const double s = stds[c], m = means[c];
      #pragma omp simd
      for (int64_t p = start; p < end; ++p) {
        const double product = static_cast<double>(x[c * plane + p]) * s;
        y[c * plane + p] = product + m;
      }
    }
  }
}
