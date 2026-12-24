#pragma once

#include <cmath>
#include <cuda_runtime.h>
#include "integrate.cuh"

// Compact read-only spectrum descriptor passed by value into GPU kernels.
struct LinearSpectrumView {
  const double2* __restrict__ ps; // {logp0[i], slope[i]}
  double logk0;
  double dk;
  double inv_dk;
  int max_idx;                    // length - 2

  __host__ __device__ __forceinline__ double eval(double logk) const {
    const double rel = logk - logk0;
    int idx = static_cast<int>(floor(rel * inv_dk));
    idx = (idx < 0) ? 0 : ((idx > max_idx) ? max_idx : idx);
#ifdef __CUDA_ARCH__
    const double2 ab = __ldg(&ps[idx]);
#else
    const double2 ab = ps[idx];
#endif
    return fma(rel - static_cast<double>(idx) * dk, ab.y, ab.x);
  }
};

__host__ __device__ __forceinline__ LinearSpectrumView make_spectrum_view(const int_data* data) {
  LinearSpectrumView v;
  v.ps = data->ps;
  v.logk0 = data->logk0;
  v.dk = data->dk;
  v.inv_dk = data->inv_dk;
  v.max_idx = data->length - 2;
  return v;
}

__host__ __device__ __forceinline__ double lin_interp(const int_data* data, double logk) {
  if (data->ps != nullptr) {
    const double rel = logk - data->logk0;
    int idx = static_cast<int>(floor(rel * data->inv_dk));
    const int max_idx = data->length - 2;
    idx = (idx < 0) ? 0 : ((idx > max_idx) ? max_idx : idx);
#ifdef __CUDA_ARCH__
    const double2 ab = __ldg(&data->ps[idx]);
#else
    const double2 ab = data->ps[idx];
#endif
    return fma(rel - static_cast<double>(idx) * data->dk, ab.y, ab.x);
  }
  // Legacy fallback if caller manually populated int_data without int_init
  int idx = static_cast<int>(floor((logk - data->logk[0]) / data->dk));
  const int max_idx = data->length - 2;
  idx = (idx < 0) ? 0 : ((idx > max_idx) ? max_idx : idx);
  return data->logp0[idx] + (logk - data->logk[idx]) * data->slopes[idx];
}
