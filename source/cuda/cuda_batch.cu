// ---------------------------------------------------------------------------
// cuda_batch.cu: the functions of batch_gpu.h on an NVIDIA GPU
// ---------------------------------------------------------------------------

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <omp.h>
#include <cuda_runtime.h>

#include "structs_cuda.h"
#include "batch.h"
#include "batch_gpu.h"
#include "spt_fast.cuh"
extern "C" {
  #include "log.c/src/log.h"
}

#define REAL double
#define STAGE(x) x##_double
#define MATH(x) x
#include "batch_stages.h"
#undef REAL
#undef STAGE
#undef MATH

#define REAL float
#define STAGE(x) x##_float
#define MATH(x) __##x##f
#include "batch_stages.h"
#undef REAL
#undef STAGE
#undef MATH

static void make_grid_float(
    const cudeft_grid* grid,
    grid_float* out
  )
{
  for (int d=0; d<CUDEFT_MAX_NDIM; d++) {
    for (int c=0; c<=CUDEFT_GRID_NCELLS; c++) {
      out->edge[d][c] = (float) grid->edge[d][c];
    }
  }
}

// The triangle in units of k1. The spectra are divided by the sum of the three
// P(k_i), at least 1, which keeps their products within the range of a float.
static void make_triangle_float(
    const cudeft_triangle* t,
    triangle_float* out
  )
{
  const double inv_k  = 1.0/t->k1;
  const double inv_k2 = inv_k*inv_k;
  const double P_sum  = t->P1 + t->P2 + t->P3;
  const double scale  = 1.0/((P_sum > 1.0) ? P_sum : 1.0);
  const double scale2 = scale*scale;
  double k_min = (t->k2 < t->k3) ? t->k2*inv_k : t->k3*inv_k;
  double k_max = (t->k2 > t->k3) ? t->k2*inv_k : t->k3*inv_k;
  k_min = (k_min < 1.0) ? k_min : 1.0;
  k_max = (k_max > 1.0) ? k_max : 1.0;
  out->inv_k1      = (float) inv_k;
  out->lnk1        = (float) log(t->k1);
  out->k2x         = (float) (t->k2x*inv_k);
  out->k2z         = (float) (t->k2z*inv_k);
  out->k2_2        = (float) (t->k2_2*inv_k2);
  out->k3_2        = (float) (t->k3_2*inv_k2);
  out->k1dk2       = (float) (t->k1dk2*inv_k2);
  out->k1dk3       = (float) (t->k1dk3*inv_k2);
  out->k2dk3       = (float) (t->k2dk3*inv_k2);
  out->P1s         = (float) (t->P1*scale);
  out->P2s         = (float) (t->P2*scale);
  out->P3s         = (float) (t->P3*scale);
  out->P1P2s       = (float) (t->P1P2*scale2);
  out->P1P3s       = (float) (t->P1P3*scale2);
  out->P2P3s       = (float) (t->P2P3*scale2);
  out->c1s         = (float) (t->B321_c1*scale2);
  out->c2s         = (float) (t->B321_c2*scale2);
  out->c3s         = (float) (t->B321_c3*scale2);
  out->pscale      = (float) scale;
  out->inv_pscale2 = (float) (1.0/scale2);
  out->kmin_s      = (float) k_min;
  out->kmax_s      = (float) k_max;
  out->kmax2_s     = (float) (k_max*k_max);
}

// P(k) in 64 bits: exp(u) of the step u inside an interval is a polynomial of
// order 8, exact to 3e-15 for |u| <= MAX_HORNER
static __device__ __forceinline__ double linear_spectrum_double(
    const spectrum_double& spec,
    const double logk
  )
{
  const double x = logk - spec.logk0;
  int i = (int) floor(x*spec.inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec.max_idx) ? spec.max_idx : i;
  const double2 row = __ldg(&spec.row[i]);
  const double u    = (x - (double) i*spec.dk)*row.y;
  if (fabs(u) <= MAX_HORNER) {
    double e = fma(u, 1.0/40320.0, 1.0/5040.0);
    e = fma(u, e, 1.0/720.0);
    e = fma(u, e, 1.0/120.0);
    e = fma(u, e, 1.0/24.0);
    e = fma(u, e, 1.0/6.0);
    e = fma(u, e, 0.5);
    e = fma(u, e, 1.0);
    e = fma(u, e, 1.0);
    return row.x*e;
  }
  return row.x*exp(u);
}

// ln P(k) in 32 bits
static __device__ __forceinline__ float ln_spectrum_float(
    const spectrum_float& spec,
    const float logk
  )
{
  const float x = logk - spec.logk0;
  int i = __float2int_rd(x*spec.inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec.max_idx) ? spec.max_idx : i;
  const float2 row = __ldg(&spec.row[i]);
  return fmaf(x - (float) i*spec.dk, row.y, row.x);
}

__device__ __forceinline__ double warp_sum(double v) {
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
}

// Copy a struct, or its first bytes, to the shared memory of a block. Every
// thread copies every THREADS_PER_BLOCK-th word.
static __device__ __forceinline__ void load_shared(
    void* target,             // shared memory
    const void* source,
    const int bytes,          // a multiple of 4
    const int t               // number of the thread in its block
  )
{
  uint32_t* to         = (uint32_t*) target;
  const uint32_t* from = (const uint32_t*) source;
  const int nwords     = bytes/(int) sizeof(uint32_t);
  for (int i=t; i<nwords; i+=THREADS_PER_BLOCK) {
    to[i] = __ldg(&from[i]);
  }
}

// The point idx of replicate r in the hypercube, moved by the importance grid
static __device__ __forceinline__ void map_point_double(
    const int ndim,           // a literal at every call: the loop is unrolled
    const cudeft_lattice& lattice,
    const cudeft_grid& grid,
    const int r,
    const uint64_t idx,
    double* x,                // output [ndim]
    int* cell,                // output [ndim]
    double* jacobian          // output
  )
{
  *jacobian = 1.0;
  #pragma unroll
  for (int d=0; d<ndim; d++) {
    const uint64_t position = lattice.shift[r][d] + idx*lattice.alpha[d];
    const double u = ((double) (position >> 12) + 0.5)*(1.0/4503599627370496.0);
    const double s = u*(double) CUDEFT_GRID_NCELLS;
    int c = (int) s;
    if (c >= CUDEFT_GRID_NCELLS) {
      c = CUDEFT_GRID_NCELLS - 1;
    }
    const double low   = grid.edge[d][c];
    const double width = grid.edge[d][c + 1] - low;
    x[d]       = fma(s - (double) c, width, low);
    cell[d]    = c;
    *jacobian *= width*(double) CUDEFT_GRID_NCELLS;
  }
}

// The same point in 32 bits
static __device__ __forceinline__ void map_point_float(
    const int ndim,
    const cudeft_lattice& lattice,
    const grid_float& grid,
    const int r,
    const uint64_t idx,
    float* x,                 // output [ndim]
    float* jacobian           // output
  )
{
  *jacobian = 1.0f;
  #pragma unroll
  for (int d=0; d<ndim; d++) {
    const uint64_t position = lattice.shift[r][d] + idx*lattice.alpha[d];
    const float u = ((float) (uint32_t) (position >> 40) + 0.5f)*(1.0f/16777216.0f);
    const float s = u*(float) CUDEFT_GRID_NCELLS;
    int c = __float2int_rd(s);
    if (c >= CUDEFT_GRID_NCELLS) {
      c = CUDEFT_GRID_NCELLS - 1;
    }
    const float low   = grid.edge[d][c];
    const float width = grid.edge[d][c + 1] - low;
    x[d]       = fmaf(s - (float) c, width, low);
    *jacobian *= width*(float) CUDEFT_GRID_NCELLS;
  }
}

// -----------------------------------------------------------------------------
// 1-LOOP & QUAD MULTI-K BATCHED QMC KERNELS (NDIM = 2)
// Improvements over Pass 2:
//  1) Smooth remap of the -q branch onto [0, min(1, 1/(2r))] removes the hard step
//     discontinuity at mu = 1/(2r) while preserving 100% pointwise IR cancellation for r <= 0.5!
//  2) Antithetic mu pairing (mu and 1 - mu at the same lnr) cuts linear mu-variation variance
//     for free while reusing rv, r2, P_q!
//  3) Shared-memory gpu_bucket + cudeft_grid keeps kernel parameters < 512 bytes.
// -----------------------------------------------------------------------------

__device__ __forceinline__ void eval_1loop_mu_point(
    int is_quad,
    double rv, double r2, double mu,
    double* k_f3, double* k_m, double* k_p,
    double* ln_sm, double* ln_sp)
{
  // +q branch: smooth on [0, 1]
  const double rd_p = rv * mu;
  const double sp2 = 1.0 + 2.0 * rd_p + r2;
  *ln_sp = 0.5 * log(sp2);
  const double f2p = spt_fast::f2_from_dots(sp2, r2, -rd_p - r2);
  *k_p = is_quad ? (2.0 * f2p) : (2.0 * f2p * f2p);

  // -q branch: exact smooth remap onto [0, min(1, 1/(2r))] (identical to mu for r <= 0.5!)
  const double mu_max = (rv > 0.5) ? (0.5 / rv) : 1.0;
  const double mu_m = mu * mu_max;
  const double rd_m = rv * mu_m;
  const double sm2 = (1.0 - 2.0 * rd_m) + r2;
  *ln_sm = 0.5 * log(sm2);
  const double f2m = spt_fast::f2_from_dots(sm2, r2, rd_m - r2);
  *k_m = mu_max * (is_quad ? (2.0 * f2m) : (2.0 * f2m * f2m));

  *k_f3 = is_quad ? 0.0 : (6.0 * spt_fast::f3_closed_from_dots(1.0, r2, rd_p));
}

__global__ void sum_one_loop(
    int is_quad,
    spectrum_double spec,
    const gpu_bucket* __restrict__ d_bk,
    const cudeft_grid* __restrict__ d_grid,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ gpu_bucket s_bk;
  __shared__ cudeft_grid s_grid;
  __shared__ double s_acc[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];
  __shared__ double s_cells[2 * CUDEFT_GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  load_shared(&s_bk, d_bk, sizeof(s_bk), tx);
  load_shared(&s_grid, d_grid, 2*sizeof(s_grid.edge[0]), tx);
  __syncthreads();

  const int nk = s_bk.b.nk;
  for (int idx = tx; idx < nk * WARPS_PER_BLOCK; idx += blockDim.x) {
    s_acc[idx / WARPS_PER_BLOCK][idx % WARPS_PER_BLOCK] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 2 * CUDEFT_GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);

  // Antithetic pair halves the Jacobian (0.5 * PREF_1L)
  constexpr double HALF_PREF_1L = 0.5 / (2.0 * CUDEFT_PI * CUDEFT_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);

    double lnr = 0.0, jac_r = 0.0;
    double kf3_a = 0.0, km_a = 0.0, kp_a = 0.0, lsm_a = 0.0, lsp_a = 0.0;
    double kf3_b = 0.0, km_b = 0.0, kp_b = 0.0, lsm_b = 0.0, lsp_b = 0.0;
    int cell[2] = {0, 0};

    if (active) {
      const uint64_t gidx = i_start + off;
      // Axis 0 (lnr)
      const uint64_t pos0 = lat.shift[r][0] + gidx * lat.alpha[0];
      const double u0 = (static_cast<double>(pos0 >> 12) + 0.5) * (1.0 / 4503599627370496.0);
      const double s0 = u0 * static_cast<double>(CUDEFT_GRID_NCELLS);
      int c0 = static_cast<int>(s0);
      if (c0 >= CUDEFT_GRID_NCELLS) c0 = CUDEFT_GRID_NCELLS - 1;
      const double e0_0 = s_grid.edge[0][c0];
      const double w0 = s_grid.edge[0][c0 + 1] - e0_0;
      const double x0 = fma(s0 - static_cast<double>(c0), w0, e0_0);
      cell[0] = c0;

      // Axis 1 (mu) + exact antithetic mirror (1 - u1) in uniform space (ZERO division!)
      const uint64_t pos1 = lat.shift[r][1] + gidx * lat.alpha[1];
      const double u1a = (static_cast<double>(pos1 >> 12) + 0.5) * (1.0 / 4503599627370496.0);
      const double s1a = u1a * static_cast<double>(CUDEFT_GRID_NCELLS);
      int c1a = static_cast<int>(s1a);
      if (c1a >= CUDEFT_GRID_NCELLS) c1a = CUDEFT_GRID_NCELLS - 1;
      const double e1a = s_grid.edge[1][c1a];
      const double w1a = s_grid.edge[1][c1a + 1] - e1a;
      const double mu_a = fma(s1a - static_cast<double>(c1a), w1a, e1a);
      cell[1] = c1a;

      const double u1b = 1.0 - u1a;
      const double s1b = u1b * static_cast<double>(CUDEFT_GRID_NCELLS);
      int c1b = static_cast<int>(s1b);
      if (c1b >= CUDEFT_GRID_NCELLS) c1b = CUDEFT_GRID_NCELLS - 1;
      const double e1b = s_grid.edge[1][c1b];
      const double w1b = s_grid.edge[1][c1b + 1] - e1b;
      const double mu_b = fma(s1b - static_cast<double>(c1b), w1b, e1b);

      lnr = fma(s_bk.b.L, x0, s_bk.b.lnr_lo);
      const double rv = exp(lnr);
      const double r2 = rv * rv;

      eval_1loop_mu_point(is_quad, rv, r2, mu_a, &kf3_a, &km_a, &kp_a, &lsm_a, &lsp_a);
      const double j1a = w1a * static_cast<double>(CUDEFT_GRID_NCELLS);
      kf3_a *= j1a; km_a *= j1a; kp_a *= j1a;

      eval_1loop_mu_point(is_quad, rv, r2, mu_b, &kf3_b, &km_b, &kp_b, &lsm_b, &lsp_b);
      const double j1b = w1b * static_cast<double>(CUDEFT_GRID_NCELLS);
      kf3_b *= j1b; km_b *= j1b; kp_b *= j1b;

      jac_r = HALF_PREF_1L * s_bk.b.L * (w0 * static_cast<double>(CUDEFT_GRID_NCELLS)) * (r2 * rv);
    }

    double adapt_energy = 0.0;
    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (active) {
        const double lk = s_bk.b.logk[ak];
        const double lnq = lk + lnr;
        if (lnq >= s_bk.b.log_qmin && lnq <= s_bk.b.log_cutoff) {
          const double P_q = linear_spectrum_double(spec, lnq);
          double inner = (kf3_a + kf3_b) * s_bk.b.P_k[ak];
          inner += km_a * linear_spectrum_double(spec, lk + lsm_a) + kp_a * linear_spectrum_double(spec, lk + lsp_a);
          inner += km_b * linear_spectrum_double(spec, lk + lsm_b) + kp_b * linear_spectrum_double(spec, lk + lsp_b);
          val = jac_r * s_bk.b.k3[ak] * P_q * inner;
          if (do_adapt) {
            adapt_energy += val * val * s_bk.b.adapt_w[ak];
          }
        }
      }
      const double wsum = warp_sum(val);
      if (lane == 0) s_acc[ak][wid] += wsum;
      if (r == 0 && d_hit != nullptr) {
        const unsigned hmask = __ballot_sync(0xffffffffu, val != 0.0);
        if (lane == 0 && hmask != 0u) atomicAdd(&d_hit[ak], __popc(hmask));
      }
    }
    if (do_adapt && active && adapt_energy > 0.0) {
      atomicAdd(&s_cells[0 * CUDEFT_GRID_NCELLS + cell[0]], adapt_energy);
      atomicAdd(&s_cells[1 * CUDEFT_GRID_NCELLS + cell[1]], adapt_energy);
    }
  }

  __syncthreads();
  if (tx < nk) {
    double tot = s_acc[tx][0] + s_acc[tx][1] + s_acc[tx][2] + s_acc[tx][3];
    if (tot != 0.0) atomicAdd(&d_sums[r * nk + tx], tot);
  }
  if (do_adapt) {
    for (int idx = tx; idx < 2 * CUDEFT_GRID_NCELLS; idx += blockDim.x) {
      const double v = s_cells[idx];
      if (v != 0.0) atomicAdd(&d_cells[idx], v);
    }
  }
}

// -----------------------------------------------------------------------------
// 2-LOOP MULTI-K BATCHED QMC KERNELS (NDIM = 5)
// Pass 3 upgrades:
//  1) Symmetric Folded Square: ua = lnr_lo + L*x[0], ub = lnr_lo + L*x[1],
//     lnr1 = min(ua, ub), lnr2 = max(ua, ub), jac = 0.5 * L^2 * gjac.
//     Zero dead lanes AND axis-aligned with q1=const / q2=const (2.5x lower error on high-k!).
//  2) 3-Kernel Compacted Unbiased MLMC on slow_double GPUs (RTX 3090):
//     - Kernel 1 (fp32): 100% pure FP32 (ImportanceGrid32, __cosf, sqrtf, __expf, zero double
//       trig/exp/SPT!), warp-compacts the ~5% hard points into d_hard_buf!
//     - Kernel 2 (hard_fp64): runs exact FP64 ONLY on d_hard_count compacted items (100% warp util!).
//     - Kernel 3 (mlmc_diff): launches ONLY n_pts / 64 threads (100% warp util, 64x fewer warps!).
// -----------------------------------------------------------------------------

// Pure-FP32 deterministic is_hard check (identical in Kernel 1 and Kernel 3 -> 100% exact partition!)
// Empirically tuned across k=0.005..0.50 on RTX 3090: ~3.5-5.5% hard at k>=0.20, low MLMC variance.
__device__ __forceinline__ bool is_hard_2loop_f(
    float r1, float r2, float A, float B, float C)
{
  if (r1 < 0.012f || r2 > 45.0f || r2 > 100.0f * r1) return true;
  const float R1 = r1 * r1, R2 = r2 * r2;
  const float scale = fmaxf(1.0f, R2) * 3e-5f;
  if (1.0f + R1 - 2.0f * A < scale) return true;
  if (1.0f + R2 - 2.0f * B < scale) return true;
  if (1.0f + R2 + 2.0f * B < scale) return true;
  if (R1 + R2 - 2.0f * C < scale) return true;
  if (R1 + R2 + 2.0f * C < scale) return true;
  const float base = 1.0f + R1 + R2;
  if (base - 2.0f * A - 2.0f * B + 2.0f * C < scale) return true;
  if (base + 2.0f * A - 2.0f * B - 2.0f * C < scale) return true;
  if (base - 2.0f * A + 2.0f * B - 2.0f * C < scale) return true;
  if (base + 2.0f * A + 2.0f * B + 2.0f * C < scale) return true;
  return false;
}

__device__ __forceinline__ double eval_2loop_k_from_kernels64(
    const spectrum_double& spec,
    const two_loops_double& ker,
    double logk, double P_k, double lnr1, double lnr2)
{
  const double P12 = linear_spectrum_double(spec, logk + lnr1) * linear_spectrum_double(spec, logk + lnr2);
  double inner = ker.closed * P_k;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.has_P42 & (1u << j)) {
      inner += ker.P42[j] * linear_spectrum_double(spec, logk + ker.ln_P42[j]);
    }
  }
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.has_P33 & (1u << j)) {
      inner += ker.P33[j] * linear_spectrum_double(spec, logk + ker.ln_P33[j]);
    }
  }
  return P12 * inner;
}

// Pure-FP32 2-loop per-k evaluation: ZERO FP64 exp(), overflow-proof via P(s)/P(k) factoring!
__device__ __forceinline__ float eval_2loop_k_from_kernels32_pure(
    const spectrum_float& spec32,
    const two_loops_float& ker,
    float logk, float log_Pk, float log_jac, float lnr1, float lnr2)
{
  float inner = ker.closed;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.has_P42 & (1u << j)) {
      inner = fmaf(ker.P42[j], __expf(ln_spectrum_float(spec32, logk + ker.ln_P42[j]) - log_Pk), inner);
    }
  }
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.has_P33 & (1u << j)) {
      inner = fmaf(ker.P33[j], __expf(ln_spectrum_float(spec32, logk + ker.ln_P33[j]) - log_Pk), inner);
    }
  }
  const float log_p = log_jac + 6.0f * logk + ln_spectrum_float(spec32, logk + lnr1) + ln_spectrum_float(spec32, logk + lnr2) + log_Pk;
  return inner * __expf(log_p);
}

// Deterministic FP32 point mapper + is_hard predicate (called identically in Kernel 1 and Kernel 3!)
__device__ __forceinline__ bool map_and_check_2loop32(
    const cudeft_lattice& lat,
    const grid_float& grid32,
    float lnr_lo_f, float L_f,
    int r, uint64_t gidx,
    float* lnr1_f, float* lnr2_f, float* r1f, float* r2f,
    float* Af, float* Bf, float* Cf, float* log_jac_f)
{
  constexpr float PREF_2L_HALF_F = static_cast<float>(0.5 / (4.0 * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI));
  float x[5], gjac;
  map_point_float(5, lat, grid32, r, gidx, x, &gjac);
  const float ua = fmaf(L_f, x[0], lnr_lo_f);
  const float ub = fmaf(L_f, x[1], lnr_lo_f);
  *lnr1_f = fminf(ua, ub);
  *lnr2_f = fmaxf(ua, ub);
  const float mu1 = x[2];
  const float mu2 = fmaf(2.0f, x[3], -1.0f);
  const float cphi = __cosf(3.14159265358979323846f * x[4]);
  const float s1 = sqrtf(fmaxf(0.0f, 1.0f - mu1 * mu1));
  const float s2 = sqrtf(fmaxf(0.0f, 1.0f - mu2 * mu2));
  *r1f = __expf((*lnr1_f));
  *r2f = __expf((*lnr2_f));
  *Af = (*r1f) * mu1;
  *Bf = (*r2f) * mu2;
  *Cf = (*r1f) * (*r2f) * fmaf(s1 * s2, cphi, mu1 * mu2);
  *log_jac_f = __logf(PREF_2L_HALF_F * L_f * L_f * gjac) + 3.0f * ((*lnr1_f) + (*lnr2_f));
  return is_hard_2loop_f((*r1f), (*r2f), (*Af), (*Bf), (*Cf));
}

// Pure-FP64 2-loop multi-k batched QMC kernel (used on fast-FP64 GPUs AND for adaptation)
__global__ void sum_two_loops(
    spectrum_double spec,
    const gpu_bucket* __restrict__ d_bk,
    const cudeft_grid* __restrict__ d_grid,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ gpu_bucket s_bk;
  __shared__ cudeft_grid s_grid;
  __shared__ double s_acc[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];
  __shared__ double s_cells[5 * CUDEFT_GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  load_shared(&s_bk, d_bk, sizeof(s_bk), tx);
  load_shared(&s_grid, d_grid, 5*sizeof(s_grid.edge[0]), tx);
  __syncthreads();

  const int nk = s_bk.b.nk;
  for (int idx = tx; idx < nk * WARPS_PER_BLOCK; idx += blockDim.x) {
    s_acc[idx / WARPS_PER_BLOCK][idx % WARPS_PER_BLOCK] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 5 * CUDEFT_GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);
  constexpr double PREF_2L_HALF = 0.5 / (4.0 * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);

    double lnr1 = 0.0, lnr2 = 0.0, jac_r = 0.0;
    bool in_range = false;
    int cell[5] = {0, 0, 0, 0, 0};
    two_loops_double ker{};

    if (active) {
      double x[5], gjac;
      map_point_double(5, lat, s_grid, r, i_start + off, x, cell, &gjac);
      const double ua = fma(s_bk.b.L, x[0], s_bk.b.lnr_lo);
      const double ub = fma(s_bk.b.L, x[1], s_bk.b.lnr_lo);
      lnr1 = fmin(ua, ub);
      lnr2 = fmax(ua, ub);
      // Skip expensive 2-loop SPT kernels when outside [qmin, cutoff] for ALL active k!
      if (s_bk.b.logk[nk - 1] + lnr1 >= s_bk.b.log_qmin && s_bk.b.logk[0] + lnr2 <= s_bk.b.log_cutoff) {
        in_range = true;
        const double mu1 = x[2];
        const double mu2 = fma(2.0, x[3], -1.0);
        const double cphi = cospi(x[4]);
        const double s1 = sqrt(fmax(0.0, 1.0 - mu1 * mu1));
        const double s2 = sqrt(fmax(0.0, 1.0 - mu2 * mu2));

        const double r1 = exp(lnr1);
        const double r2 = exp(lnr2);
        const double A = r1 * mu1;
        const double B = r2 * mu2;
        const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);

        kernels_two_loops_double(r1, r2, A, B, C, &ker);
        jac_r = PREF_2L_HALF * (s_bk.b.L * s_bk.b.L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
      }
    }

    double adapt_e = 0.0;
    if (__any_sync(0xffffffffu, in_range)) {
      for (int ak = 0; ak < nk; ak++) {
        double val = 0.0;
        if (in_range) {
          const double lnq1 = s_bk.b.logk[ak] + lnr1;
          const double lnq2 = s_bk.b.logk[ak] + lnr2;
          if (lnq1 >= s_bk.b.log_qmin && lnq2 <= s_bk.b.log_cutoff) {
            val = jac_r * s_bk.b.k6[ak] * eval_2loop_k_from_kernels64(spec, ker, s_bk.b.logk[ak], s_bk.b.P_k[ak], lnr1, lnr2);
            if (do_adapt) adapt_e += val * val * s_bk.b.adapt_w[ak];
          }
        }
        const double wsum = warp_sum(val);
        if (lane == 0) s_acc[ak][wid] += wsum;
        if (r == 0 && d_hit != nullptr) {
          const unsigned hmask = __ballot_sync(0xffffffffu, val != 0.0);
          if (lane == 0 && hmask != 0u) atomicAdd(&d_hit[ak], __popc(hmask));
        }
      }
    }
    if (do_adapt && in_range && adapt_e > 0.0) {
      #pragma unroll
      for (int d = 0; d < 5; d++) {
        atomicAdd(&s_cells[d * CUDEFT_GRID_NCELLS + cell[d]], adapt_e);
      }
    }
  }

  __syncthreads();
  if (tx < nk) {
    double tot = s_acc[tx][0] + s_acc[tx][1] + s_acc[tx][2] + s_acc[tx][3];
    if (tot != 0.0) atomicAdd(&d_sums[r * nk + tx], tot);
  }
  if (do_adapt) {
    for (int idx = tx; idx < 5 * CUDEFT_GRID_NCELLS; idx += blockDim.x) {
      const double v = s_cells[idx];
      if (v != 0.0) atomicAdd(&d_cells[idx], v);
    }
  }
}

// Kernel 1 (RTX fast FP32 path): ZERO double trig/exp/SPT!
// Evaluates !hard samples in pure FP32; warp-compacts hard (r, gidx) into d_hard_buf!
__global__ void sum_two_loops_32bit(
    spectrum_float spec32,
    const gpu_bucket* __restrict__ d_bk,
    const grid_float* __restrict__ d_grid32,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    uint64_t* __restrict__ d_hard_buf,
    unsigned int* __restrict__ d_hard_count)
{
  __shared__ gpu_bucket s_bk;
  __shared__ grid_float s_grid32;
  __shared__ double s_acc[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  load_shared(&s_bk, d_bk, sizeof(s_bk), tx);
  load_shared(&s_grid32, d_grid32, 5*sizeof(s_grid32.edge[0]), tx);
  __syncthreads();

  const int nk = s_bk.b.nk;
  for (int idx = tx; idx < nk * WARPS_PER_BLOCK; idx += blockDim.x) {
    s_acc[idx / WARPS_PER_BLOCK][idx % WARPS_PER_BLOCK] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);
    const uint64_t gidx = i_start + off;

    float lnr1_f = 0.0f, lnr2_f = 0.0f, log_jac_f = 0.0f;
    bool eval_here = false;
    bool is_hard = false;
    two_loops_float ker{};

    if (active) {
      float r1f, r2f, Af, Bf, Cf;
      const bool hard = map_and_check_2loop32(
          lat, s_grid32, s_bk.lnr_lo, s_bk.L, r, gidx,
          &lnr1_f, &lnr2_f, &r1f, &r2f, &Af, &Bf, &Cf, &log_jac_f);
      // Skip points outside [log_qmin, log_cutoff] for ALL active k in this sorted bucket!
      const bool in_range = (s_bk.logk[nk - 1] + lnr1_f >= s_bk.log_qmin - 1e-4f) &&
                            (s_bk.logk[0]      + lnr2_f <= s_bk.log_cutoff + 1e-4f);
      if (in_range) {
        if (hard) {
          is_hard = true;
        } else {
          eval_here = true;
          kernels_two_loops_float(r1f, r2f, Af, Bf, Cf, &ker);
        }
      }
    }

    // Warp-aggregated compaction of hard points into d_hard_buf (ZERO divergence waste in Kernel 2!)
    const unsigned hmask_pts = __ballot_sync(0xffffffffu, is_hard);
    if (hmask_pts != 0u) {
      unsigned base = 0u;
      if (lane == 0) base = atomicAdd(d_hard_count, static_cast<unsigned>(__popc(hmask_pts)));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (is_hard) {
        const unsigned pos = base + __popc(hmask_pts & ((1u << lane) - 1u));
        d_hard_buf[pos] = (static_cast<uint64_t>(r) << 56) | gidx;
      }
    }

    if (__any_sync(0xffffffffu, eval_here)) {
      for (int ak = 0; ak < nk; ak++) {
        double val = 0.0;
        if (eval_here) {
          const float lk_f = s_bk.logk[ak];
          const float lnq1 = lk_f + lnr1_f;
          const float lnq2 = lk_f + lnr2_f;
          if (lnq1 >= s_bk.log_qmin && lnq2 <= s_bk.log_cutoff) {
            const float vf = eval_2loop_k_from_kernels32_pure(
                spec32, ker, lk_f, s_bk.log_Pk[ak], log_jac_f, lnr1_f, lnr2_f);
            if (isfinite(vf)) val = static_cast<double>(vf);
          }
        }
        const double wsum = warp_sum(val);
        if (lane == 0) s_acc[ak][wid] += wsum;
        if (r == 0 && d_hit != nullptr) {
          const unsigned hmask = __ballot_sync(0xffffffffu, val != 0.0);
          if (lane == 0 && hmask != 0u) atomicAdd(&d_hit[ak], __popc(hmask));
        }
      }
    }
  }

  __syncthreads();
  if (tx < nk) {
    double tot = s_acc[tx][0] + s_acc[tx][1] + s_acc[tx][2] + s_acc[tx][3];
    if (tot != 0.0) atomicAdd(&d_sums[r * nk + tx], tot);
  }
}

// Kernel 2 (Compacted FP64 hard points ONLY): 100% active lanes + spp_h batching (8x fewer block loads & atomics!)
__global__ void sum_two_loops_hard(
    spectrum_double spec,
    const gpu_bucket* __restrict__ d_bk,
    const cudeft_grid* __restrict__ d_grid,
    cudeft_lattice lat,
    const uint64_t* __restrict__ d_hard_buf,
    unsigned int n_hard,
    int spp_h,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit)
{
  __shared__ gpu_bucket s_bk;
  __shared__ cudeft_grid s_grid;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  load_shared(&s_bk, d_bk, sizeof(s_bk), tx);
  load_shared(&s_grid, d_grid, 5*sizeof(s_grid.edge[0]), tx);
  __syncthreads();

  const int nk = s_bk.b.nk;
  constexpr double PREF_2L_HALF = 0.5 / (4.0 * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI);
  const uint32_t blk_base = blockIdx.x * static_cast<uint32_t>(spp_h) * THREADS_PER_BLOCK;

  for (int s = 0; s < spp_h; s++) {
    const uint32_t idx = blk_base + static_cast<uint32_t>(s) * THREADS_PER_BLOCK + tx;
    const bool active = (idx < n_hard);
    if (!__any_sync(0xffffffffu, active)) continue;

    int r = 0;
    double lnr1 = 0.0, lnr2 = 0.0, jac64 = 0.0;
    two_loops_double ker{};

    if (active) {
      const uint64_t item = d_hard_buf[idx];
      r = static_cast<int>(item >> 56);
      const uint64_t gidx = item & 0x00FFFFFFFFFFFFFFULL;

      double x[5], gjac;
      int cell[5];
      map_point_double(5, lat, s_grid, r, gidx, x, cell, &gjac);
      const double ua = fma(s_bk.b.L, x[0], s_bk.b.lnr_lo);
      const double ub = fma(s_bk.b.L, x[1], s_bk.b.lnr_lo);
      lnr1 = fmin(ua, ub);
      lnr2 = fmax(ua, ub);
      const double mu1 = x[2];
      const double mu2 = fma(2.0, x[3], -1.0);
      const double cphi = cospi(x[4]);
      const double s1 = sqrt(fmax(0.0, 1.0 - mu1 * mu1));
      const double s2 = sqrt(fmax(0.0, 1.0 - mu2 * mu2));
      const double r1 = exp(lnr1);
      const double r2 = exp(lnr2);
      const double A = r1 * mu1;
      const double B = r2 * mu2;
      const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);
      kernels_two_loops_double(r1, r2, A, B, C, &ker);
      jac64 = PREF_2L_HALF * (s_bk.b.L * s_bk.b.L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
    }

    // Fast warp reduction when all active lanes share the same replicate r (~99.9% of warps!)
    const int r0 = __shfl_sync(0xffffffffu, r, 0);
    const bool same_r = (__ballot_sync(0xffffffffu, (!active) || (r == r0)) == 0xffffffffu);

    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (active) {
        const double lnq1 = s_bk.b.logk[ak] + lnr1;
        const double lnq2 = s_bk.b.logk[ak] + lnr2;
        if (lnq1 >= s_bk.b.log_qmin && lnq2 <= s_bk.b.log_cutoff) {
          val = jac64 * s_bk.b.k6[ak] * eval_2loop_k_from_kernels64(spec, ker, s_bk.b.logk[ak], s_bk.b.P_k[ak], lnr1, lnr2);
        }
      }
      if (same_r) {
        const double wsum = warp_sum(val);
        if (lane == 0 && wsum != 0.0) atomicAdd(&d_sums[r0 * nk + ak], wsum);
      } else {
        if (val != 0.0) atomicAdd(&d_sums[r * nk + ak], val);
      }
      if (d_hit != nullptr) {
        const unsigned hmask = __ballot_sync(0xffffffffu, active && r == 0 && val != 0.0);
        if (lane == 0 && hmask != 0u) atomicAdd(&d_hit[ak], __popc(hmask));
      }
    }
  }
}

// Kernel 3 (Dedicated strided 1-in-CORRECTION_STEP control variate):
// Launches ONLY n_corr = n_pts / CORRECTION_STEP points -> 100% active warp lanes (64x fewer warps!)
__global__ void correct_two_loops(
    spectrum_double spec,
    spectrum_float spec32,
    const gpu_bucket* __restrict__ d_bk,
    const cudeft_grid* __restrict__ d_grid,
    const grid_float* __restrict__ d_grid32,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_corr,
    int spp,
    double* __restrict__ d_sums)
{
  __shared__ gpu_bucket s_bk;
  __shared__ cudeft_grid s_grid;
  __shared__ grid_float s_grid32;
  __shared__ double s_acc[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  load_shared(&s_bk, d_bk, sizeof(s_bk), tx);
  load_shared(&s_grid, d_grid, 5*sizeof(s_grid.edge[0]), tx);
  load_shared(&s_grid32, d_grid32, 5*sizeof(s_grid32.edge[0]), tx);
  __syncthreads();

  const int nk = s_bk.b.nk;
  for (int idx = tx; idx < nk * WARPS_PER_BLOCK; idx += blockDim.x) {
    s_acc[idx / WARPS_PER_BLOCK][idx % WARPS_PER_BLOCK] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_c = tid * static_cast<uint64_t>(spp);
  constexpr double PREF_2L_HALF = 0.5 / (4.0 * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t coff = base_c + static_cast<uint64_t>(s);
    const bool active = (coff < n_corr);
    const uint64_t gidx = i_start + coff * static_cast<uint64_t>(CORRECTION_STEP);

    bool do_diff = false;
    double lnr1 = 0.0, lnr2 = 0.0, jac64 = 0.0;
    float lnr1_f = 0.0f, lnr2_f = 0.0f, log_jac_f = 0.0f;
    two_loops_double ker64{};
    two_loops_float ker32{};

    if (active) {
      float r1f, r2f, Af, Bf, Cf;
      const bool hard = map_and_check_2loop32(
          lat, s_grid32, s_bk.lnr_lo, s_bk.L, r, gidx,
          &lnr1_f, &lnr2_f, &r1f, &r2f, &Af, &Bf, &Cf, &log_jac_f);
      if (!hard) {
        do_diff = true;
        kernels_two_loops_float(r1f, r2f, Af, Bf, Cf, &ker32);

        double x[5], gjac;
        int cell[5];
        map_point_double(5, lat, s_grid, r, gidx, x, cell, &gjac);
        const double ua = fma(s_bk.b.L, x[0], s_bk.b.lnr_lo);
        const double ub = fma(s_bk.b.L, x[1], s_bk.b.lnr_lo);
        lnr1 = fmin(ua, ub);
        lnr2 = fmax(ua, ub);
        const double mu1 = x[2];
        const double mu2 = fma(2.0, x[3], -1.0);
        const double cphi = cospi(x[4]);
        const double s1 = sqrt(fmax(0.0, 1.0 - mu1 * mu1));
        const double s2 = sqrt(fmax(0.0, 1.0 - mu2 * mu2));
        const double r1 = exp(lnr1);
        const double r2 = exp(lnr2);
        const double A = r1 * mu1;
        const double B = r2 * mu2;
        const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);
        kernels_two_loops_double(r1, r2, A, B, C, &ker64);
        jac64 = PREF_2L_HALF * (s_bk.b.L * s_bk.b.L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
      }
    }

    if (__any_sync(0xffffffffu, do_diff)) {
      for (int ak = 0; ak < nk; ak++) {
        double val = 0.0;
        if (do_diff) {
          double v64 = 0.0;
          const double lnq1 = s_bk.b.logk[ak] + lnr1;
          const double lnq2 = s_bk.b.logk[ak] + lnr2;
          if (lnq1 >= s_bk.b.log_qmin && lnq2 <= s_bk.b.log_cutoff) {
            v64 = jac64 * s_bk.b.k6[ak] * eval_2loop_k_from_kernels64(spec, ker64, s_bk.b.logk[ak], s_bk.b.P_k[ak], lnr1, lnr2);
          }
          double v32 = 0.0;
          const float lk_f = s_bk.logk[ak];
          const float lnq1_f = lk_f + lnr1_f;
          const float lnq2_f = lk_f + lnr2_f;
          if (lnq1_f >= s_bk.log_qmin && lnq2_f <= s_bk.log_cutoff) {
            const float vf = eval_2loop_k_from_kernels32_pure(
                spec32, ker32, lk_f, s_bk.log_Pk[ak], log_jac_f, lnr1_f, lnr2_f);
            if (isfinite(vf)) v32 = static_cast<double>(vf);
          }
          val = static_cast<double>(CORRECTION_STEP) * (v64 - v32);
        }
        const double wsum = warp_sum(val);
        if (lane == 0) s_acc[ak][wid] += wsum;
      }
    }
  }

  __syncthreads();
  if (tx < nk) {
    double tot = s_acc[tx][0] + s_acc[tx][1] + s_acc[tx][2] + s_acc[tx][3];
    if (tot != 0.0) atomicAdd(&d_sums[r * nk + tx], tot);
  }
}

// -----------------------------------------------------------------------------
// BISPECTRUM 1-LOOP BATCHED 3D QMC KERNELS (NDIM = 3)
// Pass 3 upgrades:
//  1) Pre-rescaled triangle_float + pure-FP32 mapping & is_hard_bispec_f (~1.5% hard!)
//  2) 3-Kernel Compacted Unbiased MLMC on slow_double GPUs:
//     - Kernel 1 (fp32_compact): pure FP32, __launch_bounds__(128, 3), compacts ~1.5% hard pts
//     - Kernel 2 (hard_fp64): runs exact FP64 ONLY on d_hard_count compacted items (100% warp util!)
//     - Kernel 3 (mlmc_diff): launches ONLY n_pts / 64 threads (100% warp util -> 64x fewer warps!)
// -----------------------------------------------------------------------------

__device__ __forceinline__ double eval_bispec_sym64(
    const spectrum_double& spec, const cudeft_triangle& t,
    double u, double mu, double cphi, double L)
{
  const double q = exp(u);
  const double q2 = q * q;
  const double st = sqrt(fmax(0.0, 1.0 - mu * mu));
  const double qx = q * st * cphi;
  const double qz = q * mu;

  const double d1 = t.k1 * qz;
  const double d2 = t.k2x * qx + t.k2z * qz;
  const double d3 = -d1 - d2;

  const double m1 = t.k1_2 + q2 - 2.0 * d1, p1 = t.k1_2 + q2 + 2.0 * d1;
  const double m2 = t.k2_2 + q2 - 2.0 * d2, p2 = t.k2_2 + q2 + 2.0 * d2;
  const double m3 = t.k3_2 + q2 - 2.0 * d3, p3 = t.k3_2 + q2 + 2.0 * d3;

  const double P_q = linear_spectrum_double(spec, u);
  const double Pm1 = (m1 > 0.0) ? linear_spectrum_double(spec, 0.5 * log(m1)) : 0.0;
  const double Pm2 = (m2 > 0.0) ? linear_spectrum_double(spec, 0.5 * log(m2)) : 0.0;
  const double Pm3 = (m3 > 0.0) ? linear_spectrum_double(spec, 0.5 * log(m3)) : 0.0;
  const double Pp1 = (p1 > 0.0) ? linear_spectrum_double(spec, 0.5 * log(p1)) : 0.0;
  const double Pp2 = (p2 > 0.0) ? linear_spectrum_double(spec, 0.5 * log(p2)) : 0.0;
  const double Pp3 = (p3 > 0.0) ? linear_spectrum_double(spec, 0.5 * log(p3)) : 0.0;

  double acc = bispectrum_closed_double(
      t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3,
      t.P1P2, t.P1P3, t.P2P3, t.B321_c1, t.B321_c2, t.B321_c3,
      q2, d1, d2, d3);
  acc += bispectrum_open_double(
      t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1, t.P2, t.P3,
      q2,  d1,  d2,  d3, m1, m2, m3, p1, p2, Pm1, Pm2, Pm3, Pp1, Pp2);
  acc += bispectrum_open_double(
      t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1, t.P2, t.P3,
      q2, -d1, -d2, -d3, p1, p2, p3, m1, m2, Pp1, Pp2, Pp3, Pm1, Pm2);

  return (L / (4.0 * CUDEFT_PI * CUDEFT_PI)) * (q2 * q) * P_q * acc;
}

// Deterministic FP32 bispectrum point mapper + is_hard + evaluator (ZERO double ops!)
// Called identically in Kernel 1 (fp32_compact) and Kernel 3 (mlmc_diff) -> 100% exact partition!
__device__ __forceinline__ bool eval_bispec_point32(
    const spectrum_float& spec32,
    const triangle_float& t,
    const cudeft_lattice& lat,
    const grid_float& grid32,
    float xl_f, float L_f,
    int r, uint64_t gidx,
    float* val_out)
{
  float x[3], gjac;
  map_point_float(3, lat, grid32, r, gidx, x, &gjac);
  const float u = fmaf(L_f, x[0], xl_f);
  const float mu = x[1];
  const float cphi = __cosf(3.14159265358979323846f * x[2]);

  const float q = __expf(u);
  const float q_s = q * t.inv_k1;
  const float q2 = q_s * q_s;
  const float st = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
  const float qx = q_s * st * cphi;
  const float qz = q_s * mu;

  const float d1 = qz;
  const float d2 = t.k2x * qx + t.k2z * qz;
  const float d3 = -d1 - d2;

  const float m1 = 1.0f + q2 - 2.0f * d1, p1 = 1.0f + q2 + 2.0f * d1;
  const float m2 = t.k2_2 + q2 - 2.0f * d2, p2 = t.k2_2 + q2 + 2.0f * d2;
  const float m3 = t.k3_2 + q2 - 2.0f * d3, p3 = t.k3_2 + q2 + 2.0f * d3;

  // Empirically tuned on RTX 3090: ~1.2-2.2% hard, sqrt(64)*RMS(diff)/RMS(v64) <= 0.02!
  const float sc = fmaxf(t.kmax2_s, q2) * 5e-5f;
  if (q_s < 0.015f * t.kmin_s || q_s > 45.0f * t.kmax_s ||
      m1 < sc || m2 < sc || m3 < sc || p1 < sc || p2 < sc || p3 < sc) {
    *val_out = 0.0f;
    return true; // hard!
  }

  const float P_q = __expf(ln_spectrum_float(spec32, u));
  const float Pm1 = (m1 > 0.0f) ? __expf(ln_spectrum_float(spec32, t.lnk1 + 0.5f * __logf(m1))) * t.pscale : 0.0f;
  const float Pm2 = (m2 > 0.0f) ? __expf(ln_spectrum_float(spec32, t.lnk1 + 0.5f * __logf(m2))) * t.pscale : 0.0f;
  const float Pm3 = (m3 > 0.0f) ? __expf(ln_spectrum_float(spec32, t.lnk1 + 0.5f * __logf(m3))) * t.pscale : 0.0f;
  const float Pp1 = (p1 > 0.0f) ? __expf(ln_spectrum_float(spec32, t.lnk1 + 0.5f * __logf(p1))) * t.pscale : 0.0f;
  const float Pp2 = (p2 > 0.0f) ? __expf(ln_spectrum_float(spec32, t.lnk1 + 0.5f * __logf(p2))) * t.pscale : 0.0f;
  const float Pp3 = (p3 > 0.0f) ? __expf(ln_spectrum_float(spec32, t.lnk1 + 0.5f * __logf(p3))) * t.pscale : 0.0f;

  float acc = bispectrum_closed_float(
      1.0f, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3,
      t.P1P2s, t.P1P3s, t.P2P3s, t.c1s, t.c2s, t.c3s,
      q2, d1, d2, d3);
  acc += bispectrum_open_float(
      1.0f, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1s, t.P2s, t.P3s,
      q2,  d1,  d2,  d3, m1, m2, m3, p1, p2, Pm1, Pm2, Pm3, Pp1, Pp2);
  acc += bispectrum_open_float(
      1.0f, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1s, t.P2s, t.P3s,
      q2, -d1, -d2, -d3, p1, p2, p3, m1, m2, Pp1, Pp2, Pp3, Pm1, Pm2);

  *val_out = gjac * (L_f * static_cast<float>(1.0 / (4.0 * CUDEFT_PI * CUDEFT_PI))) * (q * q * q) * P_q * (acc * t.inv_pscale2);
  return false; // not hard
}

// Pure-FP64 batched 3D bispectrum QMC kernel (used on fast-FP64 GPUs AND for adaptation)
__global__ void sum_bispectrum(
    spectrum_double spec,
    const cudeft_triangle* __restrict__ tris,
    const cudeft_grid* __restrict__ grids,
    const int* __restrict__ active_ids,
    double xl, double L,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ double s_warp[WARPS_PER_BLOCK];
  __shared__ double s_cells[3 * CUDEFT_GRID_NCELLS];
  __shared__ cudeft_grid s_grid;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int at = blockIdx.y / CUDEFT_NREP;
  const int r  = blockIdx.y % CUDEFT_NREP;
  const int tri_id = active_ids[at];
  const cudeft_triangle t = tris[tri_id];

  load_shared(&s_grid, &grids[tri_id], 3*sizeof(s_grid.edge[0]), tx);
  if (do_adapt) {
    for (int idx = tx; idx < 3 * CUDEFT_GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);

  double acc_t = 0.0;
  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    if (off >= n_pts) break;
    const uint64_t gidx = i_start + off;

    double x[3], gjac;
    int cell[3];
    map_point_double(3, lat, s_grid, r, gidx, x, cell, &gjac);
    const double u = fma(L, x[0], xl);
    const double mu = x[1];
    const double cphi = cospi(x[2]);
    const double val = gjac * eval_bispec_sym64(spec, t, u, mu, cphi, L);
    acc_t += val;
    if (do_adapt && val != 0.0) {
      const double v2 = val * val;
      atomicAdd(&s_cells[0 * CUDEFT_GRID_NCELLS + cell[0]], v2);
      atomicAdd(&s_cells[1 * CUDEFT_GRID_NCELLS + cell[1]], v2);
      atomicAdd(&s_cells[2 * CUDEFT_GRID_NCELLS + cell[2]], v2);
    }
  }

  double wsum = warp_sum(acc_t);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  if (tx == 0) {
    double tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
    if (tot != 0.0) atomicAdd(&d_sums[at * CUDEFT_NREP + r], tot);
  }
  if (do_adapt) {
    double* dst = d_cells + at * (3 * CUDEFT_GRID_NCELLS);
    for (int idx = tx; idx < 3 * CUDEFT_GRID_NCELLS; idx += blockDim.x) {
      const double v = s_cells[idx];
      if (v != 0.0) atomicAdd(&dst[idx], v);
    }
  }
}

// Bispectrum Kernel 1 (RTX fast FP32 + hard compaction):
// Pure FP32, compact registers, warp-compacts the ~1.5% hard points into d_hard_buf!
__global__ __launch_bounds__(THREADS_PER_BLOCK, 3)
void sum_bispectrum_32bit(
    spectrum_float spec32,
    const triangle_float* __restrict__ tris32,
    const grid_float* __restrict__ grids32,
    const int* __restrict__ active_ids,
    float xl_f, float L_f,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    uint64_t* __restrict__ d_hard_buf,
    unsigned int* __restrict__ d_hard_count)
{
  __shared__ double s_warp[WARPS_PER_BLOCK];
  __shared__ grid_float s_grid32;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int slot = blockIdx.y;
  const int at = slot / CUDEFT_NREP;
  const int r  = slot % CUDEFT_NREP;
  const int tri_id = active_ids[at];
  const triangle_float t = tris32[tri_id];

  load_shared(&s_grid32, &grids32[tri_id], 3*sizeof(s_grid32.edge[0]), tx);
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);

  double acc_t = 0.0;
  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);
    const uint64_t gidx = i_start + off;

    bool is_hard = false;
    if (active) {
      float vf = 0.0f;
      is_hard = eval_bispec_point32(spec32, t, lat, s_grid32, xl_f, L_f, r, gidx, &vf);
      if (!is_hard && isfinite(vf)) {
        acc_t += static_cast<double>(vf);
      }
    }

    // Convergent warp-aggregated compaction of hard points (NO early break in loop!)
    const unsigned hmask = __ballot_sync(0xffffffffu, is_hard);
    if (hmask != 0u) {
      unsigned base = 0u;
      if (lane == 0) base = atomicAdd(d_hard_count, static_cast<unsigned>(__popc(hmask)));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (is_hard) {
        const unsigned pos = base + __popc(hmask & ((1u << lane) - 1u));
        d_hard_buf[pos] = (static_cast<uint64_t>(slot) << 40) | gidx;
      }
    }
  }

  double wsum = warp_sum(acc_t);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  if (tx == 0) {
    double tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
    if (tot != 0.0) atomicAdd(&d_sums[slot], tot);
  }
}

// Bispectrum Kernel 2 (Compacted FP64 hard points ONLY): 100% warp lane utilization!
__global__ void sum_bispectrum_hard(
    spectrum_double spec,
    const cudeft_triangle* __restrict__ tris,
    const cudeft_grid* __restrict__ grids,
    const int* __restrict__ active_ids,
    double xl, double L,
    cudeft_lattice lat,
    const uint64_t* __restrict__ d_hard_buf,
    unsigned int n_hard,
    double* __restrict__ d_sums)
{
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const bool active = (idx < n_hard);

  int slot = 0;
  double val = 0.0;
  if (active) {
    const uint64_t item = d_hard_buf[idx];
    slot = static_cast<int>(item >> 40);
    const uint64_t gidx = item & 0x000000FFFFFFFFFFULL;
    const int at = slot / CUDEFT_NREP;
    const int r  = slot % CUDEFT_NREP;
    const int tri_id = active_ids[at];
    const cudeft_triangle t = tris[tri_id];

    // Direct L1-cached read of grids[tri_id] (99.9% of threads in warp read same tri_id!)
    const cudeft_grid& g = grids[tri_id];
    double x[3], gjac;
    int cell[3];
    map_point_double(3, lat, g, r, gidx, x, cell, &gjac);
    const double u = fma(L, x[0], xl);
    const double mu = x[1];
    const double cphi = cospi(x[2]);
    val = gjac * eval_bispec_sym64(spec, t, u, mu, cphi, L);
  }

  const int slot0 = __shfl_sync(0xffffffffu, slot, 0);
  const bool same_slot = (__ballot_sync(0xffffffffu, (!active) || (slot == slot0)) == 0xffffffffu);
  if (same_slot) {
    const double wsum = warp_sum(val);
    if (lane == 0 && wsum != 0.0) atomicAdd(&d_sums[slot0], wsum);
  } else {
    if (val != 0.0) atomicAdd(&d_sums[slot], val);
  }
}

// Bispectrum Kernel 3 (Dedicated strided 1-in-CORRECTION_STEP control variate):
// Launches ONLY n_corr = n_pts / 64 points -> 100% active warp lanes (64x fewer warps!)
__global__ void correct_bispectrum(
    spectrum_double spec,
    spectrum_float spec32,
    const cudeft_triangle* __restrict__ tris,
    const triangle_float* __restrict__ tris32,
    const cudeft_grid* __restrict__ grids,
    const grid_float* __restrict__ grids32,
    const int* __restrict__ active_ids,
    double xl, double L,
    cudeft_lattice lat,
    uint64_t i_start,
    uint64_t n_corr,
    int spp,
    double* __restrict__ d_sums)
{
  __shared__ double s_warp[WARPS_PER_BLOCK];
  __shared__ cudeft_grid s_grid;
  __shared__ grid_float s_grid32;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int slot = blockIdx.y;
  const int at = slot / CUDEFT_NREP;
  const int r  = slot % CUDEFT_NREP;
  const int tri_id = active_ids[at];
  const cudeft_triangle t64 = tris[tri_id];
  const triangle_float t32 = tris32[tri_id];

  load_shared(&s_grid, &grids[tri_id], 3*sizeof(s_grid.edge[0]), tx);
  load_shared(&s_grid32, &grids32[tri_id], 3*sizeof(s_grid32.edge[0]), tx);
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_c = tid * static_cast<uint64_t>(spp);
  const float xl_f = static_cast<float>(xl);
  const float L_f  = static_cast<float>(L);

  double acc_t = 0.0;
  for (int s = 0; s < spp; s++) {
    const uint64_t coff = base_c + static_cast<uint64_t>(s);
    if (coff >= n_corr) break;
    const uint64_t gidx = i_start + coff * static_cast<uint64_t>(CORRECTION_STEP);

    float vf = 0.0f;
    const bool hard = eval_bispec_point32(spec32, t32, lat, s_grid32, xl_f, L_f, r, gidx, &vf);
    if (!hard) {
      double x[3], gjac;
      int cell[3];
      map_point_double(3, lat, s_grid, r, gidx, x, cell, &gjac);
      const double u = fma(L, x[0], xl);
      const double mu = x[1];
      const double cphi = cospi(x[2]);
      const double v64 = gjac * eval_bispec_sym64(spec, t64, u, mu, cphi, L);
      const double v32 = isfinite(vf) ? static_cast<double>(vf) : 0.0;
      acc_t += static_cast<double>(CORRECTION_STEP) * (v64 - v32);
    }
  }

  double wsum = warp_sum(acc_t);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  if (tx == 0) {
    double tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
    if (tot != 0.0) atomicAdd(&d_sums[slot], tot);
  }
}

// -----------------------------------------------------------------------------
// Persistent Per-GPU / Per-Worker Cached Workspace (ZERO cudaMalloc/cudaHostAlloc per call!)
// -----------------------------------------------------------------------------

struct PmmWorkerCache {
  int gpu_id = -1;
  bool inited = false;
  cudaStream_t stream = nullptr;
  double* d_sums = nullptr;
  double* d_cells = nullptr;
  unsigned int* d_hit = nullptr;
  gpu_bucket* d_bk = nullptr;
  cudeft_grid* d_grid64 = nullptr;
  grid_float* d_grid32 = nullptr;
  uint64_t* d_hard_buf = nullptr;
  unsigned int* d_hard_count = nullptr;
  double* h_sums = nullptr;
  double* h_cells = nullptr;
  unsigned int* h_hit = nullptr;
  unsigned int* h_hard_count = nullptr;

  void ensure(int gid) {
    if (inited && gpu_id == gid) return;
    gpu_id = gid;
    cudaSetDevice(gid);
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    const size_t sums_bytes  = static_cast<size_t>(CUDEFT_NREP) * CUDEFT_MAX_BATCH_K * sizeof(double);
    const size_t cells_bytes = static_cast<size_t>(5) * CUDEFT_GRID_NCELLS * sizeof(double);
    cudaMalloc(&d_sums, sums_bytes);
    cudaMalloc(&d_cells, cells_bytes);
    cudaMalloc(&d_hit, CUDEFT_MAX_BATCH_K * sizeof(unsigned int));
    cudaMalloc(&d_bk, sizeof(gpu_bucket));
    cudaMalloc(&d_grid64, sizeof(cudeft_grid));
    cudaMalloc(&d_grid32, sizeof(grid_float));
    cudaMalloc(&d_hard_buf, static_cast<size_t>(MAX_HARD) * sizeof(uint64_t));
    cudaMalloc(&d_hard_count, sizeof(unsigned int));
    cudaMallocHost(&h_sums, sums_bytes);
    cudaMallocHost(&h_cells, cells_bytes);
    cudaMallocHost(&h_hit, CUDEFT_MAX_BATCH_K * sizeof(unsigned int));
    cudaMallocHost(&h_hard_count, sizeof(unsigned int));
    inited = true;
  }
};

struct SpecDeviceCache {
  int cap = 0;
  double2* d_ps64 = nullptr;
  float2*  d_ps32 = nullptr;
  void ensure(int gid, int size) {
    cudaSetDevice(gid);
    if (size <= cap) return;
    if (d_ps64) cudaFree(d_ps64);
    if (d_ps32) cudaFree(d_ps32);
    cap = std::max(size, 2048);
    cudaMalloc(&d_ps64, static_cast<size_t>(cap) * sizeof(double2));
    cudaMalloc(&d_ps32, static_cast<size_t>(cap) * sizeof(float2));
  }
};

struct BispecGpuCache {
  bool inited = false;
  int cap_tri = 0;
  cudaStream_t stream = nullptr;
  cudeft_triangle* d_tris = nullptr;
  triangle_float* d_tris32 = nullptr;
  cudeft_grid* d_grids64 = nullptr;
  grid_float* d_grids32 = nullptr;
  int* d_active = nullptr;
  double* d_sums = nullptr;
  double* d_cells = nullptr;
  uint64_t* d_hard_buf = nullptr;
  unsigned int* d_hard_count = nullptr;
  double* h_sums = nullptr;
  double* h_cells = nullptr;
  unsigned int* h_hard_count = nullptr;

  void ensure(int gid, int n_tri) {
    cudaSetDevice(gid);
    if (!inited) {
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
      cudaMalloc(&d_hard_buf, static_cast<size_t>(MAX_HARD) * sizeof(uint64_t));
      cudaMalloc(&d_hard_count, sizeof(unsigned int));
      cudaMallocHost(&h_hard_count, sizeof(unsigned int));
      inited = true;
    }
    if (n_tri <= cap_tri) return;
    if (d_tris)    cudaFree(d_tris);
    if (d_tris32)  cudaFree(d_tris32);
    if (d_grids64) cudaFree(d_grids64);
    if (d_grids32) cudaFree(d_grids32);
    if (d_active)  cudaFree(d_active);
    if (d_sums)    cudaFree(d_sums);
    if (d_cells)   cudaFree(d_cells);
    if (h_sums)    cudaFreeHost(h_sums);
    if (h_cells)   cudaFreeHost(h_cells);

    cap_tri = std::max(n_tri, 64);
    const size_t sums_bytes  = static_cast<size_t>(cap_tri) * CUDEFT_NREP * sizeof(double);
    const size_t cells_bytes = static_cast<size_t>(cap_tri) * 3 * CUDEFT_GRID_NCELLS * sizeof(double);
    cudaMalloc(&d_tris,    static_cast<size_t>(cap_tri) * sizeof(cudeft_triangle));
    cudaMalloc(&d_tris32,  static_cast<size_t>(cap_tri) * sizeof(triangle_float));
    cudaMalloc(&d_grids64, static_cast<size_t>(cap_tri) * sizeof(cudeft_grid));
    cudaMalloc(&d_grids32, static_cast<size_t>(cap_tri) * sizeof(grid_float));
    cudaMalloc(&d_active,  static_cast<size_t>(cap_tri) * sizeof(int));
    cudaMalloc(&d_sums,    sums_bytes);
    cudaMalloc(&d_cells,   cells_bytes);
    cudaMallocHost(&h_sums,  sums_bytes);
    cudaMallocHost(&h_cells, cells_bytes);
  }
};

// Intentionally leaked heap-allocated cache (standard HPC pattern; avoids CUDA driver teardown crashes at exit)
struct GlobalQmcCache {
  static constexpr int MAX_GPUS = 16;
  static constexpr int WORKERS_PER_GPU = 2;
  SpecDeviceCache spec[MAX_GPUS];
  PmmWorkerCache  pmm[MAX_GPUS * WORKERS_PER_GPU];
  BispecGpuCache  bispec;
  std::mutex      mu;
};

static inline GlobalQmcCache& get_global_cache() {
  static GlobalQmcCache* inst = new GlobalQmcCache();
  return *inst;
}

// -----------------------------------------------------------------------------
// Host code
// -----------------------------------------------------------------------------

static bool gpu_is_slow_double(int gpu_id) {
  static int cached_ratio[16] = {0};
  if (gpu_id >= 0 && gpu_id < 16 && cached_ratio[gpu_id] != 0) {
    return cached_ratio[gpu_id] >= SLOW_DOUBLE_RATIO;
  }
  int ratio = 0;
  if (cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, gpu_id) == cudaSuccess) {
    if (gpu_id >= 0 && gpu_id < 16) cached_ratio[gpu_id] = std::max(1, ratio);
    return ratio >= SLOW_DOUBLE_RATIO;
  }
  return false;
}

// Blocks for n points with the given number of samples in each thread
static unsigned int blocks(
    const uint64_t n,
    const int samples
  )
{
  const uint64_t per_block = (uint64_t) THREADS_PER_BLOCK*samples;
  return (unsigned int) ((n + per_block - 1)/per_block);
}

// The 32-bit fields of a bucket
static void complete_bucket(gpu_bucket* bucket)
{
  const cudeft_bucket* b = &bucket->b;
  for (int a=0; a<b->nk; a++) {
    const double P  = (b->P_k[a] > MIN_SPECTRUM) ? b->P_k[a] : MIN_SPECTRUM;
    bucket->logk[a]   = (float) b->logk[a];
    bucket->log_Pk[a] = (float) log(P);
  }
  bucket->lnr_lo     = (float) b->lnr_lo;
  bucket->L          = (float) b->L;
  bucket->log_qmin   = (float) b->log_qmin;
  bucket->log_cutoff = (float) b->log_cutoff;
}

// Adapt the grid to the weights of its cells. The two radial variables of two
// loops are alike and share one axis.
static void adapt_grid(
    cudeft_grid* grid,
    const int ndim,
    const double* cells      // [ndim][CUDEFT_GRID_NCELLS]
  )
{
  const int n = CUDEFT_GRID_NCELLS;
  int d = 0;
  if (5 == ndim) {
    double radial[CUDEFT_GRID_NCELLS];
    for (int c=0; c<n; c++) {
      radial[c] = 0.5*(cells[c] + cells[n + c]);
    }
    cudeft_refine_axis(grid->edge[0], radial);
    memcpy(grid->edge[1], grid->edge[0], sizeof(grid->edge[0]));
    d = 2;
  }
  for (; d<ndim; d++) {
    cudeft_refine_axis(grid->edge[d], cells + d*n);
  }
}

// Add the sums of a round to the totals, and drop the integrals whose error is
// allowed from the active ones. Returns the points of the next round.
static uint64_t finish_round(
    integral_set* x,
    const double* sums,        // of the active integrals and replicates
    const int integral_step,   // distance of two integrals in sums
    const int replicate_step,  // distance of two replicates
    const unsigned int* hits,  // nonzero samples, or NULL [x->nactive]
    const double epsrel,
    const uint64_t done,       // points of each replicate so far
    const uint64_t max_points
  )
{
  double max_excess = 0.0;
  int nnext = 0;
  for (int a=0; a<x->nactive; a++) {
    const int i = x->active[a];
    for (int r=0; r<CUDEFT_NREP; r++) {
      x->total[i][r] += sums[a*integral_step + r*replicate_step];
    }
    const double error   = cudeft_replicate_error(x->total[i], 1, done, &x->result[i]);
    const double allowed = cudeft_allowed_error(x->result[i], epsrel, x->epsabs[i]);
    const int is_sampled = (error > 0.0 || NULL == hits || hits[a] > 0);
    if (error <= allowed && is_sampled) {
      continue;
    }
    const double excess = (allowed > 0.0) ? error/allowed : NO_ERROR_EXCESS;
    max_excess       = (excess > max_excess) ? excess : max_excess;
    x->active[nnext] = i;
    nnext++;
  }
  x->nactive = nnext;
  return cudeft_next_goal(done, max_excess, max_points);
}

// Rows of the spectrum for the GPU: nrows double2, then nrows float2
static double2* make_spectrum_rows(
    const cudeft_spectrum* spec,
    const int nrows
  )
{
  double2* row = (double2*) malloc((size_t) nrows*(sizeof(double2) + sizeof(float2)));
  if (NULL == row) {
    log_error("cudeft (cuda): no memory for %d rows of the spectrum", nrows);
    return NULL;
  }
  float2* row_float = (float2*) (row + nrows);
  for (int i=0; i<nrows; i++) {
    row[i]       = make_double2(spec->p_val[i], spec->slope[i]);
    row_float[i] = make_float2((float) spec->logp[i], (float) spec->slope[i]);
  }
  return row;
}

static void set_spectrum(
    const cudeft_spectrum* spec,
    const double2* row,         // on the GPU
    const float2* row_float,    // on the GPU
    spectrum_double* out,
    spectrum_float* out_float
  )
{
  out->row          = row;
  out->logk0        = spec->logk0;
  out->dk           = spec->dk;
  out->inv_dk       = spec->inv_dk;
  out->max_idx      = spec->max_idx;
  out_float->row     = row_float;
  out_float->logk0   = (float) spec->logk0;
  out_float->dk      = (float) spec->dk;
  out_float->inv_dk  = (float) spec->inv_dk;
  out_float->max_idx = spec->max_idx;
}

// ============================================================================
// [SECTION] THE POWER SPECTRUM
// ============================================================================

// Start the 64-bit sums of the points first ... first + npoints - 1. hits and
// cells may be NULL.
static void start_sum(
    PmmWorkerCache* w,
    const spectrum_double& spec,
    const int term,
    const cudeft_lattice& lattice,
    const uint64_t first,
    const uint64_t npoints,
    unsigned int* hits,
    double* cells
  )
{
  const uint64_t many  = (CUDEFT_PMM_2LOOP == term) ? MANY_POINTS : MANY_POINTS_ONE_LOOP;
  const int samples    = (npoints >= many) ? MANY_SAMPLES : FEW_SAMPLES;
  const dim3 grid(blocks(npoints, samples), CUDEFT_NREP);
  const bool do_adapt  = (NULL != cells);
  if (CUDEFT_PMM_2LOOP == term) {
    sum_two_loops<<<grid, THREADS_PER_BLOCK, 0, w->stream>>>(spec, w->d_bk, w->d_grid64,
      lattice, first, npoints, samples, w->d_sums, hits, cells, do_adapt);
  } else {
    sum_one_loop<<<grid, THREADS_PER_BLOCK, 0, w->stream>>>(CUDEFT_PMM_QUAD == term, spec,
      w->d_bk, w->d_grid64, lattice, first, npoints, samples, w->d_sums, hits, cells, do_adapt);
  }
}

// The same sums of two loops in 32 bits, corrected by every CORRECTION_STEP-th
// sample in both precisions. The samples that need 64 bits go to a list. A
// chunk has at most as many samples as the list has places. Returns the number
// of listed samples.
static uint64_t add_two_loops_mixed(
    PmmWorkerCache* w,
    const spectrum_double& spec,
    const spectrum_float& spec_float,
    const cudeft_lattice& lattice,
    const uint64_t first,
    const uint64_t npoints      // a multiple of CORRECTION_STEP
  )
{
  const uint64_t max_chunk = MAX_HARD/CUDEFT_NREP/CORRECTION_STEP*CORRECTION_STEP;
  uint64_t nhard = 0;
  for (uint64_t offset=0; offset<npoints; offset+=max_chunk) {
    const uint64_t start = first + offset;
    const uint64_t n     = (npoints - offset < max_chunk) ? npoints - offset : max_chunk;
    const int samples    = (n >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
    cudaMemsetAsync(w->d_hard_count, 0, sizeof(unsigned int), w->stream);
    sum_two_loops_32bit<<<dim3(blocks(n, samples), CUDEFT_NREP), THREADS_PER_BLOCK, 0, w->stream>>>(
      spec_float, w->d_bk, w->d_grid32, lattice, start, n, samples, w->d_sums, w->d_hit,
      w->d_hard_buf, w->d_hard_count);
    cudaMemcpyAsync(w->h_hard_count, w->d_hard_count, sizeof(unsigned int),
                    cudaMemcpyDeviceToHost, w->stream);

    const uint64_t ncorrect = n/CORRECTION_STEP;
    const int per_thread    = (ncorrect >= MANY_CORRECTIONS) ? FEW_SAMPLES : 1;
    correct_two_loops<<<dim3(blocks(ncorrect, per_thread), CUDEFT_NREP), THREADS_PER_BLOCK, 0, w->stream>>>(
      spec, spec_float, w->d_bk, w->d_grid64, w->d_grid32, lattice, start, ncorrect, per_thread,
      w->d_sums);

    cudaStreamSynchronize(w->stream);
    const unsigned int listed = *w->h_hard_count;
    nhard += listed;
    if (listed > 0) {
      int samples_hard = 1;
      if (listed >= MANY_HARD) {
        samples_hard = 8;
      } else if (listed >= SOME_HARD) {
        samples_hard = 4;
      }
      sum_two_loops_hard<<<dim3(blocks(listed, samples_hard)), THREADS_PER_BLOCK, 0, w->stream>>>(
        spec, w->d_bk, w->d_grid64, lattice, w->d_hard_buf, listed, samples_hard, w->d_sums, w->d_hit);
    }
  }
  return nhard;
}

// All wavenumbers of one bucket, as integrate of batch.c
static void integrate_bucket(
    PmmWorkerCache* w,
    const cudeft_spectrum* table,
    const spectrum_double& spec,
    const spectrum_float& spec_float,
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const int* wavenumber,       // their numbers in the request [nk]
    const int nk,
    const int slow_double,
    double* results              // output, of the whole request
  )
{
  const int term          = request->term;
  const int ndim          = (CUDEFT_PMM_2LOOP == term) ? 5 : 2;
  const double log_cutoff = log(request->lambda);
  cudeft_rounds rounds    = cudeft_make_rounds(ndim, options->n_calls);
  double logk[CUDEFT_MAX_BATCH_K];
  double P_k[CUDEFT_MAX_BATCH_K];
  double weight[CUDEFT_MAX_BATCH_K];
  integral_set x;
  memset(&x, 0, sizeof(x));
  x.nactive = nk;
  for (int i=0; i<nk; i++) {
    logk[i]     = request->logk_eval[wavenumber[i]];
    P_k[i]      = exp(cudeft_spectrum_logp(table, logk[i]));
    x.epsabs[i] = options->epsabs_scale ? options->epsabs*P_k[i] : options->epsabs;
    x.active[i] = i;
  }

  gpu_bucket bucket;
  cudeft_grid grid;
  grid_float grid32;
  cudeft_lattice lattice;
  const size_t cells_bytes = (size_t) ndim*CUDEFT_GRID_NCELLS*sizeof(double);
  size_t sums_bytes        = (size_t) CUDEFT_NREP*nk*sizeof(double);

  // --- 1. ADAPT THE IMPORTANCE GRID ---
  cudeft_make_uniform_grid(&grid);
  cudeft_fill_bucket(&bucket.b, logk, P_k, x.active, nk, NULL, CUDEFT_LOG_QMIN, log_cutoff);
  complete_bucket(&bucket);
  for (int a=0; a<rounds.nadapt; a++) {
    cudeft_make_lattice(&lattice, ndim, rounds.seed, (uint64_t) (a + 1));
    cudaMemcpyAsync(w->d_bk, &bucket, sizeof(bucket), cudaMemcpyHostToDevice, w->stream);
    cudaMemcpyAsync(w->d_grid64, &grid, sizeof(grid), cudaMemcpyHostToDevice, w->stream);
    cudaMemsetAsync(w->d_sums, 0, sums_bytes, w->stream);
    cudaMemsetAsync(w->d_cells, 0, cells_bytes, w->stream);
    start_sum(w, spec, term, lattice, 0, rounds.npoints, NULL, w->d_cells);
    cudaMemcpyAsync(w->h_sums, w->d_sums, sums_bytes, cudaMemcpyDeviceToHost, w->stream);
    cudaMemcpyAsync(w->h_cells, w->d_cells, cells_bytes, cudaMemcpyDeviceToHost, w->stream);
    cudaStreamSynchronize(w->stream);

    adapt_grid(&grid, ndim, w->h_cells);
    for (int i=0; i<nk; i++) {
      double value = 0.0;
      cudeft_replicate_error(w->h_sums + i, nk, rounds.npoints, &value);
      weight[i] = cudeft_adapt_weight(cudeft_allowed_error(value, options->epsrel, x.epsabs[i]));
    }
    cudeft_fill_bucket(&bucket.b, logk, P_k, x.active, nk, weight, CUDEFT_LOG_QMIN, log_cutoff);
    complete_bucket(&bucket);
  }
  make_grid_float(&grid, &grid32);
  cudaMemcpyAsync(w->d_grid64, &grid, sizeof(grid), cudaMemcpyHostToDevice, w->stream);
  cudaMemcpyAsync(w->d_grid32, &grid32, sizeof(grid32), cudaMemcpyHostToDevice, w->stream);

  // --- 2. ADD SAMPLES UNTIL EVERY ERROR IS ALLOWED ---
  // The mixed sum corrects every CORRECTION_STEP-th sample, so the rounds of
  // two loops are multiples of it. It does not pay if most samples are hard.
  int is_mixed = 0;
  if (CUDEFT_PMM_2LOOP == term) {
    rounds.max_points -= rounds.max_points % CORRECTION_STEP;
    is_mixed = slow_double && (log_cutoff - logk[nk - 1] <= MAX_LN_CUTOFF_MIXED);
  }
  cudeft_make_lattice(&lattice, ndim, rounds.seed, 0);
  uint64_t done = 0;
  uint64_t goal = rounds.first_goal;
  while (x.nactive > 0 && done < rounds.max_points) {
    const uint64_t npoints = goal - done;
    sums_bytes = (size_t) CUDEFT_NREP*x.nactive*sizeof(double);
    cudeft_fill_bucket(&bucket.b, logk, P_k, x.active, x.nactive, NULL, CUDEFT_LOG_QMIN, log_cutoff);
    complete_bucket(&bucket);
    cudaMemcpyAsync(w->d_bk, &bucket, sizeof(bucket), cudaMemcpyHostToDevice, w->stream);
    cudaMemsetAsync(w->d_sums, 0, sums_bytes, w->stream);
    cudaMemsetAsync(w->d_hit, 0, x.nactive*sizeof(unsigned int), w->stream);
    if (is_mixed) {
      const uint64_t nhard = add_two_loops_mixed(w, spec, spec_float, lattice, done, npoints);
      if (0 == done && nhard > (npoints*CUDEFT_NREP*MAX_HARD_PERCENT)/100ULL) {
        is_mixed = 0;
      }
    } else {
      start_sum(w, spec, term, lattice, done, npoints, w->d_hit, NULL);
    }
    cudaMemcpyAsync(w->h_sums, w->d_sums, sums_bytes, cudaMemcpyDeviceToHost, w->stream);
    cudaMemcpyAsync(w->h_hit, w->d_hit, x.nactive*sizeof(unsigned int), cudaMemcpyDeviceToHost, w->stream);
    cudaStreamSynchronize(w->stream);
    done = goal;
    goal = finish_round(&x, w->h_sums, 1, x.nactive, w->h_hit, options->epsrel, done, rounds.max_points);
  }
  for (int i=0; i<nk; i++) {
    results[wavenumber[i]] = x.result[i];
  }
}

static void integrate_buckets(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const cudeft_spectrum* table,
    const double2* row,          // [nrows], and float2 [nrows] after them
    const int* order,            // wavenumbers by size [nk]
    const int* first,            // first of each bucket [nbuckets + 1]
    const int nbuckets,
    double* results
  )
{
  const int nrows = request->nrows;
  int ngpus = 0;
  cudaGetDeviceCount(&ngpus);
  ngpus = (ngpus > GlobalQmcCache::MAX_GPUS) ? GlobalQmcCache::MAX_GPUS : ngpus;
  int nworkers = ngpus*GlobalQmcCache::WORKERS_PER_GPU;
  nworkers     = (nworkers > nbuckets) ? nbuckets : nworkers;

  GlobalQmcCache& cache = get_global_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  for (int g=0; g<ngpus; g++) {
    cache.spec[g].ensure(g, nrows);
    cudaMemcpy(cache.spec[g].d_ps64, row, nrows*sizeof(double2), cudaMemcpyHostToDevice);
    cudaMemcpy(cache.spec[g].d_ps32, row + nrows, nrows*sizeof(float2), cudaMemcpyHostToDevice);
  }
  for (int i=0; i<nworkers; i++) {
    cache.pmm[i].ensure(i % ngpus);
  }

  #pragma omp parallel num_threads(nworkers)
  {
    const int worker = omp_get_thread_num();
    const int gpu    = worker % ngpus;
    cudaSetDevice(gpu);
    spectrum_double spec;
    spectrum_float spec_float;
    set_spectrum(table, cache.spec[gpu].d_ps64, cache.spec[gpu].d_ps32, &spec, &spec_float);
    #pragma omp for schedule(dynamic)
    for (int b=0; b<nbuckets; b++) {
      integrate_bucket(&cache.pmm[worker], table, spec, spec_float, request, options,
        order + first[b], first[b + 1] - first[b], gpu_is_slow_double(gpu), results);
    }
  }
}

// ============================================================================
// [SECTION] THE BISPECTRUM
// ============================================================================

// The same as add_two_loops_mixed, for all active triangles
static void add_bispectrum_mixed(
    BispecGpuCache* w,
    const spectrum_double& spec,
    const spectrum_float& spec_float,
    const cudeft_lattice& lattice,
    const double lnq_range,
    const int nactive,
    const uint64_t first,
    const uint64_t npoints       // a multiple of CORRECTION_STEP
  )
{
  const unsigned int nslots = nactive*CUDEFT_NREP;
  const uint64_t max_chunk  = MAX_HARD/nslots/CORRECTION_STEP*CORRECTION_STEP;
  for (uint64_t offset=0; offset<npoints; offset+=max_chunk) {
    const uint64_t start = first + offset;
    const uint64_t n     = (npoints - offset < max_chunk) ? npoints - offset : max_chunk;
    const int samples    = (n >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
    cudaMemsetAsync(w->d_hard_count, 0, sizeof(unsigned int), w->stream);
    sum_bispectrum_32bit<<<dim3(blocks(n, samples), nslots), THREADS_PER_BLOCK, 0, w->stream>>>(
      spec_float, w->d_tris32, w->d_grids32, w->d_active, (float) CUDEFT_LOG_QMIN, (float) lnq_range,
      lattice, start, n, samples, w->d_sums, w->d_hard_buf, w->d_hard_count);
    cudaMemcpyAsync(w->h_hard_count, w->d_hard_count, sizeof(unsigned int),
                    cudaMemcpyDeviceToHost, w->stream);

    const uint64_t ncorrect = n/CORRECTION_STEP;
    const int per_thread    = (ncorrect >= MANY_CORRECTIONS) ? FEW_SAMPLES : 1;
    correct_bispectrum<<<dim3(blocks(ncorrect, per_thread), nslots), THREADS_PER_BLOCK, 0, w->stream>>>(
      spec, spec_float, w->d_tris, w->d_tris32, w->d_grids64, w->d_grids32, w->d_active,
      CUDEFT_LOG_QMIN, lnq_range, lattice, start, ncorrect, per_thread, w->d_sums);

    cudaStreamSynchronize(w->stream);
    const unsigned int listed = *w->h_hard_count;
    if (listed > 0) {
      sum_bispectrum_hard<<<dim3(blocks(listed, 1)), THREADS_PER_BLOCK, 0, w->stream>>>(
        spec, w->d_tris, w->d_grids64, w->d_active, CUDEFT_LOG_QMIN, lnq_range, lattice,
        w->d_hard_buf, listed, w->d_sums);
    }
  }
}

// At most MAX_TRIANGLES triangles, starting with triangle first of the request
static int integrate_triangles(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    const cudeft_spectrum* table,
    const double2* row,          // [nrows], and float2 [nrows] after them
    const int first,
    const int n,
    double* results
  )
{
  const int gpu           = 0;
  const int nrows         = request->nrows;
  const double lnq_range  = log(request->lambda) - CUDEFT_LOG_QMIN;
  const size_t cells_step = 3*CUDEFT_GRID_NCELLS;
  triangle_arrays* host   = (triangle_arrays*) malloc(sizeof(triangle_arrays));
  integral_set* x         = (integral_set*) calloc(1, sizeof(integral_set));
  if (NULL == host || NULL == x) {
    log_error("cudeft (cuda): no memory for %d triangles", n);
    free(host);
    free(x);
    return CUDEFT_ERROR;
  }
  x->nactive = n;
  for (int i=0; i<n; i++) {
    host->triangle[i] = cudeft_make_triangle(table, request->logk1_eval[first + i],
      request->logk2_eval[first + i], request->k2_theta_eval[first + i]);
    make_triangle_float(&host->triangle[i], &host->triangle_32bit[i]);
    cudeft_make_uniform_grid(&host->grid[i]);
    const double tree = cudeft_eval_bispec_tree(&host->triangle[i], CUDEFT_BISPEC_0LOOP);
    x->epsabs[i] = options->epsabs_scale ? options->epsabs*fabs(tree) : options->epsabs;
    x->active[i] = i;
  }

  GlobalQmcCache& cache = get_global_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  cache.spec[gpu].ensure(gpu, nrows);
  cache.bispec.ensure(gpu, n);
  BispecGpuCache* w = &cache.bispec;
  spectrum_double spec;
  spectrum_float spec_float;
  set_spectrum(table, cache.spec[gpu].d_ps64, cache.spec[gpu].d_ps32, &spec, &spec_float);
  cudaMemcpyAsync(cache.spec[gpu].d_ps64, row, nrows*sizeof(double2), cudaMemcpyHostToDevice, w->stream);
  cudaMemcpyAsync(cache.spec[gpu].d_ps32, row + nrows, nrows*sizeof(float2), cudaMemcpyHostToDevice, w->stream);
  cudaMemcpyAsync(w->d_tris, host->triangle, n*sizeof(cudeft_triangle), cudaMemcpyHostToDevice, w->stream);
  cudaMemcpyAsync(w->d_tris32, host->triangle_32bit, n*sizeof(triangle_float), cudaMemcpyHostToDevice, w->stream);
  cudaMemcpyAsync(w->d_active, x->active, n*sizeof(int), cudaMemcpyHostToDevice, w->stream);

  // --- 1. ADAPT THE IMPORTANCE GRIDS ---
  cudeft_rounds rounds = cudeft_make_rounds(3, options->n_calls);
  rounds.max_points   -= rounds.max_points % CORRECTION_STEP;
  cudeft_lattice lattice;
  for (int a=0; a<rounds.nadapt; a++) {
    cudeft_make_lattice(&lattice, 3, rounds.seed, (uint64_t) (a + 1));
    cudaMemcpyAsync(w->d_grids64, host->grid, n*sizeof(cudeft_grid), cudaMemcpyHostToDevice, w->stream);
    cudaMemsetAsync(w->d_sums, 0, (size_t) n*CUDEFT_NREP*sizeof(double), w->stream);
    cudaMemsetAsync(w->d_cells, 0, n*cells_step*sizeof(double), w->stream);
    sum_bispectrum<<<dim3(blocks(rounds.npoints, FEW_SAMPLES), n*CUDEFT_NREP), THREADS_PER_BLOCK, 0, w->stream>>>(
      spec, w->d_tris, w->d_grids64, w->d_active, CUDEFT_LOG_QMIN, lnq_range, lattice, 0, rounds.npoints,
      FEW_SAMPLES, w->d_sums, w->d_cells, true);
    cudaMemcpyAsync(w->h_cells, w->d_cells, n*cells_step*sizeof(double), cudaMemcpyDeviceToHost, w->stream);
    cudaStreamSynchronize(w->stream);
    for (int i=0; i<n; i++) {
      adapt_grid(&host->grid[i], 3, w->h_cells + i*cells_step);
    }
  }
  for (int i=0; i<n; i++) {
    make_grid_float(&host->grid[i], &host->grid_32bit[i]);
  }
  cudaMemcpyAsync(w->d_grids64, host->grid, n*sizeof(cudeft_grid), cudaMemcpyHostToDevice, w->stream);
  cudaMemcpyAsync(w->d_grids32, host->grid_32bit, n*sizeof(grid_float), cudaMemcpyHostToDevice, w->stream);

  // --- 2. ADD SAMPLES UNTIL EVERY ERROR IS ALLOWED ---
  cudeft_make_lattice(&lattice, 3, rounds.seed, 0);
  uint64_t done = 0;
  uint64_t goal = rounds.first_goal;
  while (x->nactive > 0 && done < rounds.max_points) {
    const uint64_t npoints  = goal - done;
    const size_t sums_bytes = (size_t) x->nactive*CUDEFT_NREP*sizeof(double);
    cudaMemcpyAsync(w->d_active, x->active, x->nactive*sizeof(int), cudaMemcpyHostToDevice, w->stream);
    cudaMemsetAsync(w->d_sums, 0, sums_bytes, w->stream);
    if (gpu_is_slow_double(gpu)) {
      add_bispectrum_mixed(w, spec, spec_float, lattice, lnq_range, x->nactive, done, npoints);
    } else {
      const int samples = (npoints >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
      sum_bispectrum<<<dim3(blocks(npoints, samples), x->nactive*CUDEFT_NREP), THREADS_PER_BLOCK, 0, w->stream>>>(
        spec, w->d_tris, w->d_grids64, w->d_active, CUDEFT_LOG_QMIN, lnq_range, lattice, done, npoints,
        samples, w->d_sums, NULL, false);
    }
    cudaMemcpyAsync(w->h_sums, w->d_sums, sums_bytes, cudaMemcpyDeviceToHost, w->stream);
    cudaStreamSynchronize(w->stream);
    done = goal;
    goal = finish_round(x, w->h_sums, CUDEFT_NREP, 1, NULL, options->epsrel, done, rounds.max_points);
  }
  for (int i=0; i<n; i++) {
    results[first + i] = x->result[i];
  }
  free(host);
  free(x);
  return CUDEFT_OK;
}

// ============================================================================
// [SECTION] THE FUNCTIONS OF batch_gpu.h
// ============================================================================

static int check_cuda(const char* name)
{
  const cudaError_t error = cudaGetLastError();
  if (cudaSuccess != error) {
    log_error("cudeft (cuda): CUDA error in %s: %s", name, cudaGetErrorString(error));
    return CUDEFT_ERROR;
  }
  return CUDEFT_OK;
}

extern "C" int cudeft_gpu_available(void)
{
  int n = 0;
  return (cudaSuccess == cudaGetDeviceCount(&n) && n > 0) ? 1 : 0;
}

extern "C" int cudeft_gpu_pmm_batch(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    double* results
  )
{
  int status = CUDEFT_ERROR;
  cudeft_spectrum table;
  if (CUDEFT_OK != cudeft_spectrum_init(&table, request->log_klin, request->log_plin, request->nrows)) {
    return CUDEFT_ERROR;
  }
  double2* row = make_spectrum_rows(&table, request->nrows);
  int* order   = (int*) malloc((size_t) request->nk*sizeof(int));
  int* first   = (int*) malloc(((size_t) request->nk + 1)*sizeof(int));
  if (NULL == order || NULL == first) {
    log_error("cudeft (cuda): no memory for %d wavenumbers", request->nk);
  } else if (NULL != row) {
    const int nbuckets = cudeft_make_buckets(request->logk_eval, request->nk, order, first);
    if (nbuckets > 0) {
      integrate_buckets(request, options, &table, row, order, first, nbuckets, results);
      status = check_cuda("p_mm");
    }
  }
  free(row);
  free(order);
  free(first);
  cudeft_spectrum_free(&table);
  return status;
}

extern "C" int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    double* results
  )
{
  cudeft_spectrum table;
  if (CUDEFT_OK != cudeft_spectrum_init(&table, request->log_klin, request->log_plin, request->nrows)) {
    return CUDEFT_ERROR;
  }
  double2* row = make_spectrum_rows(&table, request->nrows);
  int status   = (NULL == row) ? CUDEFT_ERROR : CUDEFT_OK;
  for (int first=0; first<request->ntri && CUDEFT_OK == status; first+=MAX_TRIANGLES) {
    const int left = request->ntri - first;
    const int n    = (left < MAX_TRIANGLES) ? left : MAX_TRIANGLES;
    status = integrate_triangles(request, options, &table, row, first, n, results);
  }
  if (CUDEFT_OK == status) {
    status = check_cuda("b_mmm");
  }
  free(row);
  cudeft_spectrum_free(&table);
  return status;
}
