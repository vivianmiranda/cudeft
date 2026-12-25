#ifndef __CUDEFT_STRUCTS_CUDA_H
#define __CUDEFT_STRUCTS_CUDA_H
#include <cuda_runtime.h>
#include "structs.h"

// ---------------------------------------------------------------------------
// structs_cuda.h: the constants and structs of the CUDA code
// ---------------------------------------------------------------------------

static constexpr int NREP          = 16;
static constexpr int GRID_NCELLS   = 64;
static constexpr int MAX_BATCH_K   = 64;
static constexpr int BLOCK_THREADS = 128;
static constexpr int NUM_WARPS     = BLOCK_THREADS / 32;
static constexpr int MLMC_STRIDE   = 64;  // 1-in-64 exact FP64 control-variate sublattice (100% active lanes!)
static constexpr int MLMC_MASK     = MLMC_STRIDE - 1;
static constexpr uint32_t MAX_HARD_CAP = 2097152u; // 16 MB compacted hard buffer (chunks guarantee zero overflow)

// The importance grid in 32 bits
typedef struct
{
  float edge[CUDEFT_MAX_NDIM][GRID_NCELLS + 1];
} grid_float;

// Fast exact-FP64 P(k) evaluator: stores {P_i = exp(logP_i), slope_i} (same 16 B as {logP_i, slope_i}!).
// Since exp(logP_i + u) = P_i * exp(u) with |u| <= dk*|slope| (~0.06 on 1024-pt grids),
// an 8-FMA Horner polynomial for |u| <= 0.10 matches exp(u) to < 3e-15 (full FP64 precision)
// at ~6x lower latency than libm exp(double) on RTX GPUs!
struct LinearSpectrumPView64 {
  const double2* __restrict__ ps_P; // .x = exp(logP[i]), .y = d(logP)/d(logk)
  double logk0;
  double dk;
  double inv_dk;
  int max_idx;

  __device__ __forceinline__ double eval_P(double logk) const {
    const double rel = logk - logk0;
    int idx = static_cast<int>(floor(rel * inv_dk));
    idx = (idx < 0) ? 0 : ((idx > max_idx) ? max_idx : idx);
    const double2 ab = __ldg(&ps_P[idx]);
    const double u = (rel - static_cast<double>(idx) * dk) * ab.y;
    if (fabs(u) <= 0.10) {
      double e = fma(u, 1.0 / 40320.0, 1.0 / 5040.0);
      e = fma(u, e, 1.0 / 720.0);
      e = fma(u, e, 1.0 / 120.0);
      e = fma(u, e, 1.0 / 24.0);
      e = fma(u, e, 1.0 / 6.0);
      e = fma(u, e, 0.5);
      e = fma(u, e, 1.0);
      e = fma(u, e, 1.0);
      return ab.x * e;
    }
    return ab.x * exp(u);
  }
};

// Compact FP32 linear spectrum view for fast-path RTX evaluation
struct LinearSpectrumView32 {
  const float2* __restrict__ ps;
  float logk0;
  float dk;
  float inv_dk;
  int max_idx;

  __device__ __forceinline__ float eval(float logk) const {
    const float rel = logk - logk0;
    int idx = __float2int_rd(rel * inv_dk);
    idx = (idx < 0) ? 0 : ((idx > max_idx) ? max_idx : idx);
    const float2 ab = __ldg(&ps[idx]);
    return fmaf(rel - static_cast<float>(idx) * dk, ab.y, ab.x);
  }
};

// Active-k descriptor stored in device memory and cooperatively loaded into __shared__
// (keeps kernel parameter block < 1 KB for CUDA 11.x+ compatibility and lower launch overhead!)
struct BatchKDesc {
  int nk;
  double logk[MAX_BATCH_K];
  double k3[MAX_BATCH_K];
  double k6[MAX_BATCH_K];
  double P_k[MAX_BATCH_K];
  double adapt_w[MAX_BATCH_K];
  float  logk_f[MAX_BATCH_K];
  float  log_Pk_f[MAX_BATCH_K];
  double lnr_lo;
  double lnr_hi;
  double L;
  double log_qmin;
  double log_cutoff;
  float  lnr_lo_f;
  float  L_f;
  float  log_qmin_f;
  float  log_cutoff_f;
};

// Pre-rescaled FP32 bispectrum triangle descriptor (eliminates ~25 divisions/logs/casts per sample!)
struct BispecTriangle32 {
  float inv_k1;
  float lnk1;
  float k2x, k2z;
  float k2_2, k3_2;
  float k1dk2, k1dk3, k2dk3;
  float P1s, P2s, P3s;
  float P1P2s, P1P3s, P2P3s;
  float c1s, c2s, c3s;
  float pscale;
  float inv_pscale2;
  float kmin_s;
  float kmax_s;
  float kmax2_s;
};

#endif // __CUDEFT_STRUCTS_CUDA_H
