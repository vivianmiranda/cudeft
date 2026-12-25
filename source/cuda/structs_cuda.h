#ifndef __CUDEFT_STRUCTS_CUDA_H
#define __CUDEFT_STRUCTS_CUDA_H
#include <cuda_runtime.h>
#include "structs.h"

// ---------------------------------------------------------------------------
// structs_cuda.h: the constants and structs of the CUDA code
// ---------------------------------------------------------------------------

#define THREADS_PER_BLOCK 128  // threads of every block
#define WARPS_PER_BLOCK (THREADS_PER_BLOCK/32)
#define CORRECTION_STEP 64     // one sample in 64 corrects the 32-bit sums
#define MAX_HARD 2097152u      // length of the list of the hard samples
#define MAX_HORNER 0.10        // |u| up to which linear_spectrum_double
                               // computes exp(u) with a polynomial

// The importance grid in 32 bits
typedef struct
{
  float edge[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS + 1];
} grid_float;

// The linear spectrum in 64 bits
typedef struct
{
  const double2* row;  // P of each row, and d ln P/d ln k after it [nrows]
  double logk0;        // ln k of the first row
  double dk;           // spacing in ln k
  double inv_dk;       // 1/dk
  int max_idx;         // last interval, nrows - 2
} spectrum_double;

// The linear spectrum in 32 bits
typedef struct
{
  const float2* row;   // ln P of each row, and d ln P/d ln k after it [nrows]
  float logk0;
  float dk;
  float inv_dk;
  int max_idx;
} spectrum_float;

// Active-k descriptor stored in device memory and cooperatively loaded into __shared__
// (keeps kernel parameter block < 1 KB for CUDA 11.x+ compatibility and lower launch overhead!)
struct gpu_bucket {
  int nk;
  double logk[CUDEFT_MAX_BATCH_K];
  double k3[CUDEFT_MAX_BATCH_K];
  double k6[CUDEFT_MAX_BATCH_K];
  double P_k[CUDEFT_MAX_BATCH_K];
  double adapt_w[CUDEFT_MAX_BATCH_K];
  float  logk_f[CUDEFT_MAX_BATCH_K];
  float  log_Pk_f[CUDEFT_MAX_BATCH_K];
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
struct triangle_float {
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
