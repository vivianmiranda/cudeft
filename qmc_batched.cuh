#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>
#include <mutex>
#include <omp.h>
#include <cuda_runtime.h>

#include "spt_fast.cuh"
#include "interpolator.cuh"
#include "matter.cuh"

namespace cudeft_qmc {

static constexpr int NREP          = 16;
static constexpr int GRID_NCELLS   = 64;
static constexpr int MAX_BATCH_K   = 64;
static constexpr int BLOCK_THREADS = 128;
static constexpr int NUM_WARPS     = BLOCK_THREADS / 32;
static constexpr int MLMC_STRIDE   = 64;  // 1-in-64 exact FP64 control-variate sublattice (100% active lanes!)
static constexpr int MLMC_MASK     = MLMC_STRIDE - 1;
static constexpr uint32_t MAX_HARD_CAP = 2097152u; // 16 MB compacted hard buffer (chunks guarantee zero overflow)

// Exact generalized golden-ratio R_d Kronecker lattice steps (odd 64-bit integers):
// 2D and 5D match bias_2L; 3D is exact floor(2^64 / phi_3^(j+1)) | 1.
static constexpr uint64_t ALPHA_2D[2] = {
  0xC13FA9A902A6328FULL, 0x91E10DA5C79E7B1DULL
};
static constexpr uint64_t ALPHA_3D[3] = {
  0xD1B54A32D192ED03ULL, 0xABC98388FB8FAC03ULL, 0x8CB92BA72F3D8DD7ULL
};
static constexpr uint64_t ALPHA_5D[5] = {
  0xE19B01AA9D42C633ULL, 0xC6D1D6C8ED0C9631ULL, 0xAF36D01EF7518DBBULL,
  0x9A69443F36F710E7ULL, 0x881403B9339BD42DULL
};

static inline uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

template <int NDIM>
struct Lattice {
  uint64_t alpha[NDIM];
  uint64_t shift[NREP][NDIM];
};

template <int NDIM>
static inline Lattice<NDIM> make_lattice(uint64_t seed, uint64_t round) {
  Lattice<NDIM> lat{};
  for (int d = 0; d < NDIM; d++) {
    if constexpr (NDIM == 2) lat.alpha[d] = ALPHA_2D[d];
    else if constexpr (NDIM == 3) lat.alpha[d] = ALPHA_3D[d];
    else lat.alpha[d] = ALPHA_5D[d];
  }
  uint64_t st = seed * 0xD1342543DE82EF95ULL + round;
  for (int r = 0; r < NREP; r++) {
    for (int d = 0; d < NDIM; d++) {
      lat.shift[r][d] = splitmix64(st);
    }
  }
  return lat;
}

template <int NDIM>
struct ImportanceGrid {
  double edge[NDIM][GRID_NCELLS + 1];
};

template <int NDIM>
struct ImportanceGrid32 {
  float edge[NDIM][GRID_NCELLS + 1];
};

template <int NDIM>
static inline ImportanceGrid<NDIM> make_uniform_grid() {
  ImportanceGrid<NDIM> g{};
  for (int d = 0; d < NDIM; d++) {
    for (int c = 0; c <= GRID_NCELLS; c++) {
      g.edge[d][c] = static_cast<double>(c) / static_cast<double>(GRID_NCELLS);
    }
  }
  return g;
}

template <int NDIM>
static inline ImportanceGrid32<NDIM> to_grid32(const ImportanceGrid<NDIM>& g64) {
  ImportanceGrid32<NDIM> g32{};
  for (int d = 0; d < NDIM; d++) {
    for (int c = 0; c <= GRID_NCELLS; c++) {
      g32.edge[d][c] = static_cast<float>(g64.edge[d][c]);
    }
  }
  return g32;
}

// Smooth + damped VEGAS axis refinement (Lepage alpha = 1.5), matching bias_2L/VEGAS.
static inline void refine_axis(double edge[GRID_NCELLS + 1], const double cells[GRID_NCELLS]) {
  double smooth[GRID_NCELLS];
  smooth[0] = 0.5 * (cells[0] + cells[1]);
  for (int i = 1; i < GRID_NCELLS - 1; i++) {
    smooth[i] = (cells[i - 1] + cells[i] + cells[i + 1]) * (1.0 / 3.0);
  }
  smooth[GRID_NCELLS - 1] = 0.5 * (cells[GRID_NCELLS - 2] + cells[GRID_NCELLS - 1]);

  double total = 0.0;
  for (int i = 0; i < GRID_NCELLS; i++) total += smooth[i];
  if (!(total > 0.0)) return;

  double r[GRID_NCELLS];
  double r_sum = 0.0;
  const double inv_tot = 1.0 / total;
  for (int i = 0; i < GRID_NCELLS; i++) {
    const double frac = smooth[i] * inv_tot;
    if (frac > 0.0 && frac < 1.0) {
      r[i] = pow((1.0 - frac) / (-log(frac)), 1.5);
    } else if (frac >= 1.0) {
      r[i] = 1.0;
    } else {
      r[i] = 0.0;
    }
    r_sum += r[i];
  }
  if (!(r_sum > 0.0)) return;

  const double rc = r_sum / static_cast<double>(GRID_NCELLS);
  double new_edge[GRID_NCELLS + 1];
  new_edge[0] = 0.0;
  new_edge[GRID_NCELLS] = 1.0;

  int k = 0;
  double dr = 0.0;
  for (int i = 1; i < GRID_NCELLS; i++) {
    while (rc > dr && k < GRID_NCELLS) {
      dr += r[k++];
    }
    const double xo = edge[k - 1];
    const double xn = edge[k];
    dr -= rc;
    new_edge[i] = xn - (xn - xo) * (dr / r[k - 1]);
  }
  for (int i = 1; i < GRID_NCELLS; i++) {
    if (new_edge[i] > new_edge[i - 1] && new_edge[i] < 1.0) {
      edge[i] = new_edge[i];
    }
  }
}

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

static inline BispecTriangle32 make_bispec_triangle32(const BispecTriangle& t) {
  BispecTriangle32 s{};
  const double inv_k = 1.0 / t.k1;
  const double inv_k2 = inv_k * inv_k;
  const double pscale = 1.0 / std::max(1.0, t.P1 + t.P2 + t.P3);
  const double pscale2 = pscale * pscale;

  s.inv_k1      = static_cast<float>(inv_k);
  s.lnk1        = static_cast<float>(log(t.k1));
  s.k2x         = static_cast<float>(t.k2x * inv_k);
  s.k2z         = static_cast<float>(t.k2z * inv_k);
  s.k2_2        = static_cast<float>(t.k2_2 * inv_k2);
  s.k3_2        = static_cast<float>(t.k3_2 * inv_k2);
  s.k1dk2       = static_cast<float>(t.k1dk2 * inv_k2);
  s.k1dk3       = static_cast<float>(t.k1dk3 * inv_k2);
  s.k2dk3       = static_cast<float>(t.k2dk3 * inv_k2);
  s.P1s         = static_cast<float>(t.P1 * pscale);
  s.P2s         = static_cast<float>(t.P2 * pscale);
  s.P3s         = static_cast<float>(t.P3 * pscale);
  s.P1P2s       = static_cast<float>(t.P1P2 * pscale2);
  s.P1P3s       = static_cast<float>(t.P1P3 * pscale2);
  s.P2P3s       = static_cast<float>(t.P2P3 * pscale2);
  s.c1s         = static_cast<float>(t.B321_c1 * pscale2);
  s.c2s         = static_cast<float>(t.B321_c2 * pscale2);
  s.c3s         = static_cast<float>(t.B321_c3 * pscale2);
  s.pscale      = static_cast<float>(pscale);
  s.inv_pscale2 = static_cast<float>(1.0 / pscale2);
  const double kmin_s = std::min(1.0, std::min(t.k2, t.k3) * inv_k);
  const double kmax_s = std::max(1.0, std::max(t.k2, t.k3) * inv_k);
  s.kmin_s      = static_cast<float>(kmin_s);
  s.kmax_s      = static_cast<float>(kmax_s);
  s.kmax2_s     = static_cast<float>(kmax_s * kmax_s);
  return s;
}

__device__ __forceinline__ double warp_sum(double v) {
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
}

template <typename T>
__device__ __forceinline__ void coop_load_struct(T& dst, const T* __restrict__ src, int tx) {
  const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
  uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
  constexpr int nwords = static_cast<int>(sizeof(T) / sizeof(uint32_t));
  for (int i = tx; i < nwords; i += BLOCK_THREADS) {
    d[i] = __ldg(&s[i]);
  }
}

template <int NDIM>
__device__ __forceinline__ void map_lattice_point(
    const Lattice<NDIM>& lat,
    const ImportanceGrid<NDIM>& grid,
    int r, uint64_t idx,
    double x[NDIM], int cell_out[NDIM], double& grid_jac)
{
  grid_jac = 1.0;
  #pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const uint64_t pos = lat.shift[r][d] + idx * lat.alpha[d];
    const double u = (static_cast<double>(pos >> 12) + 0.5) * (1.0 / 4503599627370496.0);
    const double s = u * static_cast<double>(GRID_NCELLS);
    int c = static_cast<int>(s);
    if (c >= GRID_NCELLS) c = GRID_NCELLS - 1;
    const double frac = s - static_cast<double>(c);
    const double e0 = grid.edge[d][c];
    const double width = grid.edge[d][c + 1] - e0;
    x[d] = fma(frac, width, e0);
    cell_out[d] = c;
    grid_jac *= width * static_cast<double>(GRID_NCELLS);
  }
}

// Pure-FP32 lattice mapping (ZERO double instructions! Deterministic & identical in Kernel 1 and Kernel 3.)
template <int NDIM>
__device__ __forceinline__ void map_lattice_point32(
    const Lattice<NDIM>& lat,
    const ImportanceGrid32<NDIM>& grid,
    int r, uint64_t idx,
    float x[NDIM], float& grid_jac)
{
  grid_jac = 1.0f;
  #pragma unroll
  for (int d = 0; d < NDIM; d++) {
    const uint64_t pos = lat.shift[r][d] + idx * lat.alpha[d];
    const float u = (static_cast<float>(static_cast<uint32_t>(pos >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    const float s = u * static_cast<float>(GRID_NCELLS);
    int c = __float2int_rd(s);
    if (c >= GRID_NCELLS) c = GRID_NCELLS - 1;
    const float frac = s - static_cast<float>(c);
    const float e0 = grid.edge[d][c];
    const float width = grid.edge[d][c + 1] - e0;
    x[d] = fmaf(frac, width, e0);
    grid_jac *= width * static_cast<float>(GRID_NCELLS);
  }
}

// -----------------------------------------------------------------------------
// 1-LOOP & QUAD MULTI-K BATCHED QMC KERNELS (NDIM = 2)
// Improvements over Pass 2:
//  1) Smooth remap of the -q branch onto [0, min(1, 1/(2r))] removes the hard step
//     discontinuity at mu = 1/(2r) while preserving 100% pointwise IR cancellation for r <= 0.5!
//  2) Antithetic mu pairing (mu and 1 - mu at the same lnr) cuts linear mu-variation variance
//     for free while reusing rv, r2, P_q!
//  3) Shared-memory BatchKDesc + ImportanceGrid<2> keeps kernel parameters < 512 bytes.
// -----------------------------------------------------------------------------

template <bool IS_QUAD>
__device__ __forceinline__ void eval_1loop_mu_point(
    double rv, double r2, double mu,
    double& k_f3, double& k_m, double& k_p,
    double& ln_sm, double& ln_sp)
{
  // +q branch: smooth on [0, 1]
  const double rd_p = rv * mu;
  const double sp2 = 1.0 + 2.0 * rd_p + r2;
  ln_sp = 0.5 * log(sp2);
  const double f2p = spt_fast::f2_from_dots(sp2, r2, -rd_p - r2);
  k_p = IS_QUAD ? (2.0 * f2p) : (2.0 * f2p * f2p);

  // -q branch: exact smooth remap onto [0, min(1, 1/(2r))] (identical to mu for r <= 0.5!)
  const double mu_max = (rv > 0.5) ? (0.5 / rv) : 1.0;
  const double mu_m = mu * mu_max;
  const double rd_m = rv * mu_m;
  const double sm2 = (1.0 - 2.0 * rd_m) + r2;
  ln_sm = 0.5 * log(sm2);
  const double f2m = spt_fast::f2_from_dots(sm2, r2, rd_m - r2);
  k_m = mu_max * (IS_QUAD ? (2.0 * f2m) : (2.0 * f2m * f2m));

  if constexpr (!IS_QUAD) {
    k_f3 = 6.0 * spt_fast::f3_closed_from_dots(1.0, r2, rd_p);
  }
}

template <bool IS_QUAD>
__global__ void qmc_1loop_batch_kernel(
    LinearSpectrumPView64 spec,
    const BatchKDesc* __restrict__ d_bk,
    const ImportanceGrid<2>* __restrict__ d_grid,
    Lattice<2> lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ BatchKDesc s_bk;
  __shared__ ImportanceGrid<2> s_grid;
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];
  __shared__ double s_cells[2 * GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  coop_load_struct(s_bk, d_bk, tx);
  coop_load_struct(s_grid, d_grid, tx);
  __syncthreads();

  const int nk = s_bk.nk;
  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 2 * GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);

  // Antithetic pair halves the Jacobian (0.5 * PREF_1L)
  constexpr double HALF_PREF_1L = 0.5 / (2.0 * M_PI * M_PI);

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
      const double s0 = u0 * static_cast<double>(GRID_NCELLS);
      int c0 = static_cast<int>(s0);
      if (c0 >= GRID_NCELLS) c0 = GRID_NCELLS - 1;
      const double e0_0 = s_grid.edge[0][c0];
      const double w0 = s_grid.edge[0][c0 + 1] - e0_0;
      const double x0 = fma(s0 - static_cast<double>(c0), w0, e0_0);
      cell[0] = c0;

      // Axis 1 (mu) + exact antithetic mirror (1 - u1) in uniform space (ZERO division!)
      const uint64_t pos1 = lat.shift[r][1] + gidx * lat.alpha[1];
      const double u1a = (static_cast<double>(pos1 >> 12) + 0.5) * (1.0 / 4503599627370496.0);
      const double s1a = u1a * static_cast<double>(GRID_NCELLS);
      int c1a = static_cast<int>(s1a);
      if (c1a >= GRID_NCELLS) c1a = GRID_NCELLS - 1;
      const double e1a = s_grid.edge[1][c1a];
      const double w1a = s_grid.edge[1][c1a + 1] - e1a;
      const double mu_a = fma(s1a - static_cast<double>(c1a), w1a, e1a);
      cell[1] = c1a;

      const double u1b = 1.0 - u1a;
      const double s1b = u1b * static_cast<double>(GRID_NCELLS);
      int c1b = static_cast<int>(s1b);
      if (c1b >= GRID_NCELLS) c1b = GRID_NCELLS - 1;
      const double e1b = s_grid.edge[1][c1b];
      const double w1b = s_grid.edge[1][c1b + 1] - e1b;
      const double mu_b = fma(s1b - static_cast<double>(c1b), w1b, e1b);

      lnr = fma(s_bk.L, x0, s_bk.lnr_lo);
      const double rv = exp(lnr);
      const double r2 = rv * rv;

      eval_1loop_mu_point<IS_QUAD>(rv, r2, mu_a, kf3_a, km_a, kp_a, lsm_a, lsp_a);
      const double j1a = w1a * static_cast<double>(GRID_NCELLS);
      kf3_a *= j1a; km_a *= j1a; kp_a *= j1a;

      eval_1loop_mu_point<IS_QUAD>(rv, r2, mu_b, kf3_b, km_b, kp_b, lsm_b, lsp_b);
      const double j1b = w1b * static_cast<double>(GRID_NCELLS);
      kf3_b *= j1b; km_b *= j1b; kp_b *= j1b;

      jac_r = HALF_PREF_1L * s_bk.L * (w0 * static_cast<double>(GRID_NCELLS)) * (r2 * rv);
    }

    double adapt_energy = 0.0;
    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (active) {
        const double lk = s_bk.logk[ak];
        const double lnq = lk + lnr;
        if (lnq >= s_bk.log_qmin && lnq <= s_bk.log_cutoff) {
          const double P_q = spec.eval_P(lnq);
          double inner = 0.0;
          if constexpr (!IS_QUAD) {
            inner = (kf3_a + kf3_b) * s_bk.P_k[ak];
          }
          inner += km_a * spec.eval_P(lk + lsm_a) + kp_a * spec.eval_P(lk + lsp_a);
          inner += km_b * spec.eval_P(lk + lsm_b) + kp_b * spec.eval_P(lk + lsp_b);
          val = jac_r * s_bk.k3[ak] * P_q * inner;
          if (do_adapt) {
            adapt_energy += val * val * s_bk.adapt_w[ak];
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
      atomicAdd(&s_cells[0 * GRID_NCELLS + cell[0]], adapt_energy);
      atomicAdd(&s_cells[1 * GRID_NCELLS + cell[1]], adapt_energy);
    }
  }

  __syncthreads();
  if (tx < nk) {
    double tot = s_acc[tx][0] + s_acc[tx][1] + s_acc[tx][2] + s_acc[tx][3];
    if (tot != 0.0) atomicAdd(&d_sums[r * nk + tx], tot);
  }
  if (do_adapt) {
    for (int idx = tx; idx < 2 * GRID_NCELLS; idx += blockDim.x) {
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

template <typename Real>
struct Loop2Kernels {
  Real k_closed;
  Real k4[4];
  Real ln_s4[4];
  Real k3[4];
  Real ln_s3[4];
  uint8_t mask4;
  uint8_t mask3;
};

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

template <typename Real>
__device__ __forceinline__ void eval_2loop_kernels_dimless(
    Real r1, Real r2, Real A, Real B, Real C,
    Loop2Kernels<Real>& out)
{
  const Real R1 = r1 * r1;
  const Real R2 = r2 * r2;

  Real f3_1, f3_2;
  const Real f5 = spt_fast::f5_closed_from_dots<Real>(Real(1.0), R1, R2, A, B, C, f3_1, f3_2);
  out.k_closed = Real(60.0) * f5 + Real(18.0) * f3_1 * f3_2;

  out.mask4 = 0;
  out.mask3 = 0;

  auto fast_log = [](Real x) -> Real {
    if constexpr (sizeof(Real) == sizeof(float)) return __logf(x);
    else return log(x);
  };

  // F2 * F4 (4 sign permutations)
  const Real dm1 = Real(1.0) - Real(2.0) * A;
  if (dm1 > Real(0.0)) {
    const Real s2 = dm1 + R1;
    Real f2;
    const Real f4 = spt_fast::f4_pair_from_dots<Real>(R1, s2, R2, A - R1, C, B - C, &f2);
    out.k4[0] = Real(24.0) * f2 * f4;
    out.ln_s4[0] = Real(0.5) * fast_log(s2);
    out.mask4 |= 1u;
  }
  const Real dp1 = Real(1.0) + Real(2.0) * A;
  if (dp1 > Real(0.0)) {
    const Real s2 = dp1 + R1;
    Real f2;
    const Real f4 = spt_fast::f4_pair_from_dots<Real>(R1, s2, R2, -A - R1, -C, B + C, &f2);
    out.k4[1] = Real(24.0) * f2 * f4;
    out.ln_s4[1] = Real(0.5) * fast_log(s2);
    out.mask4 |= 2u;
  }
  const Real dm2 = Real(1.0) - Real(2.0) * B;
  if (dm2 > Real(0.0)) {
    const Real s2 = dm2 + R2;
    Real f2;
    const Real f4 = spt_fast::f4_pair_from_dots<Real>(R2, s2, R1, B - R2, C, A - C, &f2);
    out.k4[2] = Real(24.0) * f2 * f4;
    out.ln_s4[2] = Real(0.5) * fast_log(s2);
    out.mask4 |= 4u;
  }
  const Real dp2 = Real(1.0) + Real(2.0) * B;
  if (dp2 > Real(0.0)) {
    const Real s2 = dp2 + R2;
    Real f2;
    const Real f4 = spt_fast::f4_pair_from_dots<Real>(R2, s2, R1, -B - R2, -C, A + C, &f2);
    out.k4[3] = Real(24.0) * f2 * f4;
    out.ln_s4[3] = Real(0.5) * fast_log(s2);
    out.mask4 |= 8u;
  }

  // F3^2 (4 sign permutations)
  const Real base = Real(1.0) + R1;
  const Real d_mm = base - Real(2.0) * A - Real(2.0) * B + Real(2.0) * C;
  if (d_mm > Real(0.0)) {
    const Real cc = d_mm + R2;
    const Real f3 = spt_fast::f3_from_dots<Real>(R1, R2, cc,  C,  A - R1 - C,  B - C - R2);
    out.k3[0] = Real(9.0) * f3 * f3;
    out.ln_s3[0] = Real(0.5) * fast_log(cc);
    out.mask3 |= 1u;
  }
  const Real d_pm = base + Real(2.0) * A - Real(2.0) * B - Real(2.0) * C;
  if (d_pm > Real(0.0)) {
    const Real cc = d_pm + R2;
    const Real f3 = spt_fast::f3_from_dots<Real>(R1, R2, cc, -C, -A - R1 + C,  B + C - R2);
    out.k3[1] = Real(9.0) * f3 * f3;
    out.ln_s3[1] = Real(0.5) * fast_log(cc);
    out.mask3 |= 2u;
  }
  const Real d_mp = base - Real(2.0) * A + Real(2.0) * B - Real(2.0) * C;
  if (d_mp > Real(0.0)) {
    const Real cc = d_mp + R2;
    const Real f3 = spt_fast::f3_from_dots<Real>(R1, R2, cc, -C,  A - R1 + C, -B + C - R2);
    out.k3[2] = Real(9.0) * f3 * f3;
    out.ln_s3[2] = Real(0.5) * fast_log(cc);
    out.mask3 |= 4u;
  }
  const Real d_pp = base + Real(2.0) * A + Real(2.0) * B + Real(2.0) * C;
  if (d_pp > Real(0.0)) {
    const Real cc = d_pp + R2;
    const Real f3 = spt_fast::f3_from_dots<Real>(R1, R2, cc,  C, -A - R1 - C, -B - C - R2);
    out.k3[3] = Real(9.0) * f3 * f3;
    out.ln_s3[3] = Real(0.5) * fast_log(cc);
    out.mask3 |= 8u;
  }
}

__device__ __forceinline__ double eval_2loop_k_from_kernels64(
    const LinearSpectrumPView64& spec,
    const Loop2Kernels<double>& ker,
    double logk, double P_k, double lnr1, double lnr2)
{
  const double P12 = spec.eval_P(logk + lnr1) * spec.eval_P(logk + lnr2);
  double inner = ker.k_closed * P_k;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask4 & (1u << j)) {
      inner += ker.k4[j] * spec.eval_P(logk + ker.ln_s4[j]);
    }
  }
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask3 & (1u << j)) {
      inner += ker.k3[j] * spec.eval_P(logk + ker.ln_s3[j]);
    }
  }
  return P12 * inner;
}

// Pure-FP32 2-loop per-k evaluation: ZERO FP64 exp(), overflow-proof via P(s)/P(k) factoring!
__device__ __forceinline__ float eval_2loop_k_from_kernels32_pure(
    const LinearSpectrumView32& spec32,
    const Loop2Kernels<float>& ker,
    float logk, float log_Pk, float log_jac, float lnr1, float lnr2)
{
  float inner = ker.k_closed;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask4 & (1u << j)) {
      inner = fmaf(ker.k4[j], __expf(spec32.eval(logk + ker.ln_s4[j]) - log_Pk), inner);
    }
  }
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask3 & (1u << j)) {
      inner = fmaf(ker.k3[j], __expf(spec32.eval(logk + ker.ln_s3[j]) - log_Pk), inner);
    }
  }
  const float log_p = log_jac + 6.0f * logk + spec32.eval(logk + lnr1) + spec32.eval(logk + lnr2) + log_Pk;
  return inner * __expf(log_p);
}

// Deterministic FP32 point mapper + is_hard predicate (called identically in Kernel 1 and Kernel 3!)
__device__ __forceinline__ bool map_and_check_2loop32(
    const Lattice<5>& lat,
    const ImportanceGrid32<5>& grid32,
    float lnr_lo_f, float L_f,
    int r, uint64_t gidx,
    float& lnr1_f, float& lnr2_f, float& r1f, float& r2f,
    float& Af, float& Bf, float& Cf, float& log_jac_f)
{
  constexpr float PREF_2L_HALF_F = static_cast<float>(0.5 / (4.0 * M_PI * M_PI * M_PI * M_PI));
  float x[5], gjac;
  map_lattice_point32<5>(lat, grid32, r, gidx, x, gjac);
  const float ua = fmaf(L_f, x[0], lnr_lo_f);
  const float ub = fmaf(L_f, x[1], lnr_lo_f);
  lnr1_f = fminf(ua, ub);
  lnr2_f = fmaxf(ua, ub);
  const float mu1 = x[2];
  const float mu2 = fmaf(2.0f, x[3], -1.0f);
  const float cphi = __cosf(3.14159265358979323846f * x[4]);
  const float s1 = sqrtf(fmaxf(0.0f, 1.0f - mu1 * mu1));
  const float s2 = sqrtf(fmaxf(0.0f, 1.0f - mu2 * mu2));
  r1f = __expf(lnr1_f);
  r2f = __expf(lnr2_f);
  Af = r1f * mu1;
  Bf = r2f * mu2;
  Cf = r1f * r2f * fmaf(s1 * s2, cphi, mu1 * mu2);
  log_jac_f = __logf(PREF_2L_HALF_F * L_f * L_f * gjac) + 3.0f * (lnr1_f + lnr2_f);
  return is_hard_2loop_f(r1f, r2f, Af, Bf, Cf);
}

// Pure-FP64 2-loop multi-k batched QMC kernel (used on fast-FP64 GPUs AND for adaptation)
__global__ void qmc_2loop_batch_fp64_kernel(
    LinearSpectrumPView64 spec,
    const BatchKDesc* __restrict__ d_bk,
    const ImportanceGrid<5>* __restrict__ d_grid,
    Lattice<5> lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ BatchKDesc s_bk;
  __shared__ ImportanceGrid<5> s_grid;
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];
  __shared__ double s_cells[5 * GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  coop_load_struct(s_bk, d_bk, tx);
  coop_load_struct(s_grid, d_grid, tx);
  __syncthreads();

  const int nk = s_bk.nk;
  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 5 * GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);
  constexpr double PREF_2L_HALF = 0.5 / (4.0 * M_PI * M_PI * M_PI * M_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);

    double lnr1 = 0.0, lnr2 = 0.0, jac_r = 0.0;
    bool in_range = false;
    int cell[5] = {0, 0, 0, 0, 0};
    Loop2Kernels<double> ker{};

    if (active) {
      double x[5], gjac;
      map_lattice_point<5>(lat, s_grid, r, i_start + off, x, cell, gjac);
      const double ua = fma(s_bk.L, x[0], s_bk.lnr_lo);
      const double ub = fma(s_bk.L, x[1], s_bk.lnr_lo);
      lnr1 = fmin(ua, ub);
      lnr2 = fmax(ua, ub);
      // Skip expensive 2-loop SPT kernels when outside [qmin, cutoff] for ALL active k!
      if (s_bk.logk[nk - 1] + lnr1 >= s_bk.log_qmin && s_bk.logk[0] + lnr2 <= s_bk.log_cutoff) {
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

        eval_2loop_kernels_dimless<double>(r1, r2, A, B, C, ker);
        jac_r = PREF_2L_HALF * (s_bk.L * s_bk.L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
      }
    }

    double adapt_e = 0.0;
    if (__any_sync(0xffffffffu, in_range)) {
      for (int ak = 0; ak < nk; ak++) {
        double val = 0.0;
        if (in_range) {
          const double lnq1 = s_bk.logk[ak] + lnr1;
          const double lnq2 = s_bk.logk[ak] + lnr2;
          if (lnq1 >= s_bk.log_qmin && lnq2 <= s_bk.log_cutoff) {
            val = jac_r * s_bk.k6[ak] * eval_2loop_k_from_kernels64(spec, ker, s_bk.logk[ak], s_bk.P_k[ak], lnr1, lnr2);
            if (do_adapt) adapt_e += val * val * s_bk.adapt_w[ak];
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
        atomicAdd(&s_cells[d * GRID_NCELLS + cell[d]], adapt_e);
      }
    }
  }

  __syncthreads();
  if (tx < nk) {
    double tot = s_acc[tx][0] + s_acc[tx][1] + s_acc[tx][2] + s_acc[tx][3];
    if (tot != 0.0) atomicAdd(&d_sums[r * nk + tx], tot);
  }
  if (do_adapt) {
    for (int idx = tx; idx < 5 * GRID_NCELLS; idx += blockDim.x) {
      const double v = s_cells[idx];
      if (v != 0.0) atomicAdd(&d_cells[idx], v);
    }
  }
}

// Kernel 1 (RTX fast FP32 path): ZERO double trig/exp/SPT!
// Evaluates !hard samples in pure FP32; warp-compacts hard (r, gidx) into d_hard_buf!
__global__ void qmc_2loop_batch_fp32_compact_kernel(
    LinearSpectrumView32 spec32,
    const BatchKDesc* __restrict__ d_bk,
    const ImportanceGrid32<5>* __restrict__ d_grid32,
    Lattice<5> lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    uint64_t* __restrict__ d_hard_buf,
    unsigned int* __restrict__ d_hard_count)
{
  __shared__ BatchKDesc s_bk;
  __shared__ ImportanceGrid32<5> s_grid32;
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  coop_load_struct(s_bk, d_bk, tx);
  coop_load_struct(s_grid32, d_grid32, tx);
  __syncthreads();

  const int nk = s_bk.nk;
  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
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
    Loop2Kernels<float> ker{};

    if (active) {
      float r1f, r2f, Af, Bf, Cf;
      const bool hard = map_and_check_2loop32(
          lat, s_grid32, s_bk.lnr_lo_f, s_bk.L_f, r, gidx,
          lnr1_f, lnr2_f, r1f, r2f, Af, Bf, Cf, log_jac_f);
      // Skip points outside [log_qmin, log_cutoff] for ALL active k in this sorted bucket!
      const bool in_range = (s_bk.logk_f[nk - 1] + lnr1_f >= s_bk.log_qmin_f - 1e-4f) &&
                            (s_bk.logk_f[0]      + lnr2_f <= s_bk.log_cutoff_f + 1e-4f);
      if (in_range) {
        if (hard) {
          is_hard = true;
        } else {
          eval_here = true;
          eval_2loop_kernels_dimless<float>(r1f, r2f, Af, Bf, Cf, ker);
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
          const float lk_f = s_bk.logk_f[ak];
          const float lnq1 = lk_f + lnr1_f;
          const float lnq2 = lk_f + lnr2_f;
          if (lnq1 >= s_bk.log_qmin_f && lnq2 <= s_bk.log_cutoff_f) {
            const float vf = eval_2loop_k_from_kernels32_pure(
                spec32, ker, lk_f, s_bk.log_Pk_f[ak], log_jac_f, lnr1_f, lnr2_f);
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
__global__ void qmc_2loop_hard_fp64_kernel(
    LinearSpectrumPView64 spec,
    const BatchKDesc* __restrict__ d_bk,
    const ImportanceGrid<5>* __restrict__ d_grid,
    Lattice<5> lat,
    const uint64_t* __restrict__ d_hard_buf,
    unsigned int n_hard,
    int spp_h,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit)
{
  __shared__ BatchKDesc s_bk;
  __shared__ ImportanceGrid<5> s_grid;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  coop_load_struct(s_bk, d_bk, tx);
  coop_load_struct(s_grid, d_grid, tx);
  __syncthreads();

  const int nk = s_bk.nk;
  constexpr double PREF_2L_HALF = 0.5 / (4.0 * M_PI * M_PI * M_PI * M_PI);
  const uint32_t blk_base = blockIdx.x * static_cast<uint32_t>(spp_h) * BLOCK_THREADS;

  for (int s = 0; s < spp_h; s++) {
    const uint32_t idx = blk_base + static_cast<uint32_t>(s) * BLOCK_THREADS + tx;
    const bool active = (idx < n_hard);
    if (!__any_sync(0xffffffffu, active)) continue;

    int r = 0;
    double lnr1 = 0.0, lnr2 = 0.0, jac64 = 0.0;
    Loop2Kernels<double> ker{};

    if (active) {
      const uint64_t item = d_hard_buf[idx];
      r = static_cast<int>(item >> 56);
      const uint64_t gidx = item & 0x00FFFFFFFFFFFFFFULL;

      double x[5], gjac;
      int cell[5];
      map_lattice_point<5>(lat, s_grid, r, gidx, x, cell, gjac);
      const double ua = fma(s_bk.L, x[0], s_bk.lnr_lo);
      const double ub = fma(s_bk.L, x[1], s_bk.lnr_lo);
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
      eval_2loop_kernels_dimless<double>(r1, r2, A, B, C, ker);
      jac64 = PREF_2L_HALF * (s_bk.L * s_bk.L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
    }

    // Fast warp reduction when all active lanes share the same replicate r (~99.9% of warps!)
    const int r0 = __shfl_sync(0xffffffffu, r, 0);
    const bool same_r = (__ballot_sync(0xffffffffu, (!active) || (r == r0)) == 0xffffffffu);

    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (active) {
        const double lnq1 = s_bk.logk[ak] + lnr1;
        const double lnq2 = s_bk.logk[ak] + lnr2;
        if (lnq1 >= s_bk.log_qmin && lnq2 <= s_bk.log_cutoff) {
          val = jac64 * s_bk.k6[ak] * eval_2loop_k_from_kernels64(spec, ker, s_bk.logk[ak], s_bk.P_k[ak], lnr1, lnr2);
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

// Kernel 3 (Dedicated strided 1-in-MLMC_STRIDE control variate):
// Launches ONLY n_corr = n_pts / MLMC_STRIDE points -> 100% active warp lanes (64x fewer warps!)
__global__ void qmc_2loop_mlmc_diff_kernel(
    LinearSpectrumPView64 spec,
    LinearSpectrumView32 spec32,
    const BatchKDesc* __restrict__ d_bk,
    const ImportanceGrid<5>* __restrict__ d_grid,
    const ImportanceGrid32<5>* __restrict__ d_grid32,
    Lattice<5> lat,
    uint64_t i_start,
    uint64_t n_corr,
    int spp,
    double* __restrict__ d_sums)
{
  __shared__ BatchKDesc s_bk;
  __shared__ ImportanceGrid<5> s_grid;
  __shared__ ImportanceGrid32<5> s_grid32;
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;

  coop_load_struct(s_bk, d_bk, tx);
  coop_load_struct(s_grid, d_grid, tx);
  coop_load_struct(s_grid32, d_grid32, tx);
  __syncthreads();

  const int nk = s_bk.nk;
  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_c = tid * static_cast<uint64_t>(spp);
  constexpr double PREF_2L_HALF = 0.5 / (4.0 * M_PI * M_PI * M_PI * M_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t coff = base_c + static_cast<uint64_t>(s);
    const bool active = (coff < n_corr);
    const uint64_t gidx = i_start + coff * static_cast<uint64_t>(MLMC_STRIDE);

    bool do_diff = false;
    double lnr1 = 0.0, lnr2 = 0.0, jac64 = 0.0;
    float lnr1_f = 0.0f, lnr2_f = 0.0f, log_jac_f = 0.0f;
    Loop2Kernels<double> ker64{};
    Loop2Kernels<float> ker32{};

    if (active) {
      float r1f, r2f, Af, Bf, Cf;
      const bool hard = map_and_check_2loop32(
          lat, s_grid32, s_bk.lnr_lo_f, s_bk.L_f, r, gidx,
          lnr1_f, lnr2_f, r1f, r2f, Af, Bf, Cf, log_jac_f);
      if (!hard) {
        do_diff = true;
        eval_2loop_kernels_dimless<float>(r1f, r2f, Af, Bf, Cf, ker32);

        double x[5], gjac;
        int cell[5];
        map_lattice_point<5>(lat, s_grid, r, gidx, x, cell, gjac);
        const double ua = fma(s_bk.L, x[0], s_bk.lnr_lo);
        const double ub = fma(s_bk.L, x[1], s_bk.lnr_lo);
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
        eval_2loop_kernels_dimless<double>(r1, r2, A, B, C, ker64);
        jac64 = PREF_2L_HALF * (s_bk.L * s_bk.L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
      }
    }

    if (__any_sync(0xffffffffu, do_diff)) {
      for (int ak = 0; ak < nk; ak++) {
        double val = 0.0;
        if (do_diff) {
          double v64 = 0.0;
          const double lnq1 = s_bk.logk[ak] + lnr1;
          const double lnq2 = s_bk.logk[ak] + lnr2;
          if (lnq1 >= s_bk.log_qmin && lnq2 <= s_bk.log_cutoff) {
            v64 = jac64 * s_bk.k6[ak] * eval_2loop_k_from_kernels64(spec, ker64, s_bk.logk[ak], s_bk.P_k[ak], lnr1, lnr2);
          }
          double v32 = 0.0;
          const float lk_f = s_bk.logk_f[ak];
          const float lnq1_f = lk_f + lnr1_f;
          const float lnq2_f = lk_f + lnr2_f;
          if (lnq1_f >= s_bk.log_qmin_f && lnq2_f <= s_bk.log_cutoff_f) {
            const float vf = eval_2loop_k_from_kernels32_pure(
                spec32, ker32, lk_f, s_bk.log_Pk_f[ak], log_jac_f, lnr1_f, lnr2_f);
            if (isfinite(vf)) v32 = static_cast<double>(vf);
          }
          val = static_cast<double>(MLMC_STRIDE) * (v64 - v32);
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
//  1) Pre-rescaled BispecTriangle32 + pure-FP32 mapping & is_hard_bispec_f (~1.5% hard!)
//  2) 3-Kernel Compacted Unbiased MLMC on slow_double GPUs:
//     - Kernel 1 (fp32_compact): pure FP32, __launch_bounds__(128, 3), compacts ~1.5% hard pts
//     - Kernel 2 (hard_fp64): runs exact FP64 ONLY on d_hard_count compacted items (100% warp util!)
//     - Kernel 3 (mlmc_diff): launches ONLY n_pts / 64 threads (100% warp util -> 64x fewer warps!)
// -----------------------------------------------------------------------------

template <typename Real>
__device__ __forceinline__ Real eval_bispec_open_sign_t(
    Real k1_2, Real k2_2, Real k3_2,
    Real k1dk2, Real k1dk3, Real k2dk3,
    Real P1, Real P2, Real P3,
    Real q2, Real d1, Real d2, Real d3,
    Real m1, Real m2, Real m3, Real p1, Real p2,
    Real Pm1, Real Pm2, Real Pm3, Real Pp1, Real Pp2)
{
  Real acc = Real(0.0);
  if (m2 > q2) {
    const Real f2 = spt_fast::f2_from_dots<Real>(q2, m2, d2 - q2);
    const Real f3_a = spt_fast::f3_from_dots<Real>(k3_2, q2, m2, d3, k2dk3 - d3, d2 - q2);
    const Real f3_b = spt_fast::f3_from_dots<Real>(k1_2, q2, m2, d1, k1dk2 - d1, d2 - q2);
    acc += Real(12.0) * f2 * Pm2 * (f3_a * P3 + f3_b * P1);
  }
  if (m3 > q2) {
    const Real f2 = spt_fast::f2_from_dots<Real>(q2, m3, d3 - q2);
    const Real f3_a = spt_fast::f3_from_dots<Real>(k2_2, q2, m3, d2, k2dk3 - d2, d3 - q2);
    const Real f3_b = spt_fast::f3_from_dots<Real>(k1_2, q2, m3, d1, k1dk3 - d1, d3 - q2);
    acc += Real(12.0) * f2 * Pm3 * (f3_a * P2 + f3_b * P1);
  }
  if (m1 > q2) {
    const Real f2 = spt_fast::f2_from_dots<Real>(q2, m1, d1 - q2);
    const Real f3_a = spt_fast::f3_from_dots<Real>(k3_2, q2, m1, d3, k1dk3 - d3, d1 - q2);
    const Real f3_b = spt_fast::f3_from_dots<Real>(k2_2, q2, m1, d2, k1dk2 - d2, d1 - q2);
    acc += Real(12.0) * f2 * Pm1 * (f3_a * P3 + f3_b * P2);
  }

  const bool k3mq_g_q = (m3 > q2);
  const bool k2pq_g_q = (p2 > q2);
  const bool q1_or_q4 = (k3mq_g_q && k2pq_g_q) || ((q2 > m3) && (q2 > p2));
  const bool do_q2    = k3mq_g_q && (p1 > m3);
  const bool do_q3    = k2pq_g_q && (m1 > p2);

  Real f2_m3_q = Real(0.0);
  if (q1_or_q4 || do_q2) f2_m3_q = spt_fast::f2_from_dots<Real>(m3, q2, d3 - q2);
  Real f2_p2_mq = Real(0.0);
  if (q1_or_q4 || do_q3) f2_p2_mq = spt_fast::f2_from_dots<Real>(p2, q2, -d2 - q2);

  if (q1_or_q4) {
    const Real f2_3 = spt_fast::f2_from_dots<Real>(m3, p2, k2dk3 + d3 - d2 - q2);
    acc += Real(8.0) * f2_m3_q * f2_p2_mq * f2_3 * Pm3 * Pp2;
  }
  if (do_q2) {
    const Real f2_2 = spt_fast::f2_from_dots<Real>(p1, m3, k1dk3 - d1 + d3 - q2);
    const Real f2_3 = spt_fast::f2_from_dots<Real>(p1, q2, -d1 - q2);
    acc += Real(8.0) * f2_m3_q * f2_2 * f2_3 * Pm3 * Pp1;
  }
  if (do_q3) {
    const Real f2_1 = spt_fast::f2_from_dots<Real>(m1, p2, k1dk2 + d1 - d2 - q2);
    const Real f2_3 = spt_fast::f2_from_dots<Real>(m1, q2, d1 - q2);
    acc += Real(8.0) * f2_1 * f2_p2_mq * f2_3 * Pm1 * Pp2;
  }
  return acc;
}

template <typename Real>
__device__ __forceinline__ Real eval_bispec_closed_t(
    Real k1_2, Real k2_2, Real k3_2,
    Real k1dk2, Real k1dk3, Real k2dk3,
    Real P1P2, Real P1P3, Real P2P3,
    Real c1, Real c2, Real c3,
    Real q2, Real d1, Real d2, Real d3)
{
  const Real m1 = k1_2 + q2 - Real(2.0) * d1, p1 = k1_2 + q2 + Real(2.0) * d1;
  const Real m2 = k2_2 + q2 - Real(2.0) * d2, p2 = k2_2 + q2 + Real(2.0) * d2;
  const Real m3 = k3_2 + q2 - Real(2.0) * d3, p3 = k3_2 + q2 + Real(2.0) * d3;

  const auto k1p = spt_fast::fg2_from_dots<Real>(k1_2, q2,  d1);
  const auto k1m = spt_fast::fg2_from_dots<Real>(k1_2, q2, -d1);
  const auto k2p = spt_fast::fg2_from_dots<Real>(k2_2, q2,  d2);
  const auto k2m = spt_fast::fg2_from_dots<Real>(k2_2, q2, -d2);
  const auto k3p = spt_fast::fg2_from_dots<Real>(k3_2, q2,  d3);
  const auto k3m = spt_fast::fg2_from_dots<Real>(k3_2, q2, -d3);

  const Real g3_00 = Real(7.0 / 18.0), g3_01 = Real(1.0 / 9.0);
  const Real g3_10 = Real(1.0 / 6.0),  g3_11 = Real(1.0 / 3.0);
  const Real fac3 = Real(2.0 / 3.0);

  spt_fast::FG<Real> g3_1 = {Real(0.0), Real(0.0)};
  spt_fast::combine_1n_fg(g3_1, q2, m1,  d1 - q2, k1m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_1, q2, p1, -d1 - q2, k1p, fac3, g3_00, g3_01, g3_10, g3_11);

  spt_fast::FG<Real> g3_2 = {Real(0.0), Real(0.0)};
  spt_fast::combine_1n_fg(g3_2, q2, m2,  d2 - q2, k2m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_2, q2, p2, -d2 - q2, k2p, fac3, g3_00, g3_01, g3_10, g3_11);

  spt_fast::FG<Real> g3_3 = {Real(0.0), Real(0.0)};
  spt_fast::combine_1n_fg(g3_3, q2, m3,  d3 - q2, k3m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_3, q2, p3, -d3 - q2, k3p, fac3, g3_00, g3_01, g3_10, g3_11);

  Real acc = c1 * g3_1.f + c2 * g3_2.f + c3 * g3_3.f;

  auto f4_from_pre = [&](Real aa, Real bb, Real ab, Real ap, Real bp,
                         Real cc, Real cp_n2, Real cm_n2,
                         Real ap2, Real am2, Real bp2, Real bm2,
                         spt_fast::FG<Real> k_ap, spt_fast::FG<Real> k_am,
                         spt_fast::FG<Real> k_bp, spt_fast::FG<Real> k_bm,
                         spt_fast::FG<Real> k_appm, spt_fast::FG<Real> k_bppm) -> Real
  {
    const auto k_ab = spt_fast::fg2_from_dots<Real>(aa, bb, ab);
    spt_fast::FG<Real> k_abp = {Real(0.0), Real(0.0)};
    if (cm_n2 > Real(0.0)) {
      spt_fast::combine_1n_fg(k_abp, aa, bp2, ab + ap, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abp, bb, ap2, ab + bp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abp, q2, cc,  ap + bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
    }
    spt_fast::FG<Real> k_abm = {Real(0.0), Real(0.0)};
    if (cp_n2 > Real(0.0)) {
      spt_fast::combine_1n_fg(k_abm, aa, bm2, ab - ap, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abm, bb, am2, ab - bp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abm, q2, cc, -ap - bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
    }
    const Real g4_00 = Real(3.0 / 11.0), g4_01 = Real(2.0 / 33.0);
    Real f4 = Real(0.0);
    f4 += spt_fast::combine_1n_f_only(aa, bb, ab, k_bppm, Real(0.5), g4_00, g4_01);
    f4 += spt_fast::combine_1n_f_only(bb, aa, ab, k_appm, Real(0.5), g4_00, g4_01);
    f4 += spt_fast::combine_1n_f_only(q2, cp_n2,  ap + bp - q2, k_abm, Real(0.5), g4_00, g4_01);
    f4 += spt_fast::combine_1n_f_only(q2, cm_n2, -ap - bp - q2, k_abp, Real(0.5), g4_00, g4_01);
    f4 += spt_fast::combine_f_only(ap2, bm2, ab - ap + bp - q2, k_ap, k_bm, Real(1.0 / 3.0), g4_00, g4_01);
    f4 += spt_fast::combine_f_only(am2, bp2, ab + ap - bp - q2, k_am, k_bp, Real(1.0 / 3.0), g4_00, g4_01);
    return f4;
  };

  const Real f4_23 = f4_from_pre(k2_2, k3_2, k2dk3, d2, d3, k1_2, p1, m1, p2, m2, p3, m3, k2p, k2m, k3p, k3m, g3_2, g3_3);
  const Real f4_13 = f4_from_pre(k1_2, k3_2, k1dk3, d1, d3, k2_2, p2, m2, p1, m1, p3, m3, k1p, k1m, k3p, k3m, g3_1, g3_3);
  const Real f4_12 = f4_from_pre(k1_2, k2_2, k1dk2, d1, d2, k3_2, p3, m3, p1, m1, p2, m2, k1p, k1m, k2p, k2m, g3_1, g3_2);

  acc += Real(24.0) * (P2P3 * f4_23 + P1P3 * f4_13 + P1P2 * f4_12);
  return acc;
}

__device__ __forceinline__ double eval_bispec_sym64(
    const LinearSpectrumPView64& spec, const BispecTriangle& t,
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

  const double P_q = spec.eval_P(u);
  const double Pm1 = (m1 > 0.0) ? spec.eval_P(0.5 * log(m1)) : 0.0;
  const double Pm2 = (m2 > 0.0) ? spec.eval_P(0.5 * log(m2)) : 0.0;
  const double Pm3 = (m3 > 0.0) ? spec.eval_P(0.5 * log(m3)) : 0.0;
  const double Pp1 = (p1 > 0.0) ? spec.eval_P(0.5 * log(p1)) : 0.0;
  const double Pp2 = (p2 > 0.0) ? spec.eval_P(0.5 * log(p2)) : 0.0;
  const double Pp3 = (p3 > 0.0) ? spec.eval_P(0.5 * log(p3)) : 0.0;

  double acc = eval_bispec_closed_t<double>(
      t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3,
      t.P1P2, t.P1P3, t.P2P3, t.B321_c1, t.B321_c2, t.B321_c3,
      q2, d1, d2, d3);
  acc += eval_bispec_open_sign_t<double>(
      t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1, t.P2, t.P3,
      q2,  d1,  d2,  d3, m1, m2, m3, p1, p2, Pm1, Pm2, Pm3, Pp1, Pp2);
  acc += eval_bispec_open_sign_t<double>(
      t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1, t.P2, t.P3,
      q2, -d1, -d2, -d3, p1, p2, p3, m1, m2, Pp1, Pp2, Pp3, Pm1, Pm2);

  return (L / (4.0 * M_PI * M_PI)) * (q2 * q) * P_q * acc;
}

// Deterministic FP32 bispectrum point mapper + is_hard + evaluator (ZERO double ops!)
// Called identically in Kernel 1 (fp32_compact) and Kernel 3 (mlmc_diff) -> 100% exact partition!
__device__ __forceinline__ bool eval_bispec_point32(
    const LinearSpectrumView32& spec32,
    const BispecTriangle32& t,
    const Lattice<3>& lat,
    const ImportanceGrid32<3>& grid32,
    float xl_f, float L_f,
    int r, uint64_t gidx,
    float& val_out)
{
  float x[3], gjac;
  map_lattice_point32<3>(lat, grid32, r, gidx, x, gjac);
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
    val_out = 0.0f;
    return true; // hard!
  }

  const float P_q = __expf(spec32.eval(u));
  const float Pm1 = (m1 > 0.0f) ? __expf(spec32.eval(t.lnk1 + 0.5f * __logf(m1))) * t.pscale : 0.0f;
  const float Pm2 = (m2 > 0.0f) ? __expf(spec32.eval(t.lnk1 + 0.5f * __logf(m2))) * t.pscale : 0.0f;
  const float Pm3 = (m3 > 0.0f) ? __expf(spec32.eval(t.lnk1 + 0.5f * __logf(m3))) * t.pscale : 0.0f;
  const float Pp1 = (p1 > 0.0f) ? __expf(spec32.eval(t.lnk1 + 0.5f * __logf(p1))) * t.pscale : 0.0f;
  const float Pp2 = (p2 > 0.0f) ? __expf(spec32.eval(t.lnk1 + 0.5f * __logf(p2))) * t.pscale : 0.0f;
  const float Pp3 = (p3 > 0.0f) ? __expf(spec32.eval(t.lnk1 + 0.5f * __logf(p3))) * t.pscale : 0.0f;

  float acc = eval_bispec_closed_t<float>(
      1.0f, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3,
      t.P1P2s, t.P1P3s, t.P2P3s, t.c1s, t.c2s, t.c3s,
      q2, d1, d2, d3);
  acc += eval_bispec_open_sign_t<float>(
      1.0f, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1s, t.P2s, t.P3s,
      q2,  d1,  d2,  d3, m1, m2, m3, p1, p2, Pm1, Pm2, Pm3, Pp1, Pp2);
  acc += eval_bispec_open_sign_t<float>(
      1.0f, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1s, t.P2s, t.P3s,
      q2, -d1, -d2, -d3, p1, p2, p3, m1, m2, Pp1, Pp2, Pp3, Pm1, Pm2);

  val_out = gjac * (L_f * static_cast<float>(1.0 / (4.0 * M_PI * M_PI))) * (q * q * q) * P_q * (acc * t.inv_pscale2);
  return false; // not hard
}

// Pure-FP64 batched 3D bispectrum QMC kernel (used on fast-FP64 GPUs AND for adaptation)
__global__ void qmc_bispec_fp64_kernel(
    LinearSpectrumPView64 spec,
    const BispecTriangle* __restrict__ tris,
    const ImportanceGrid<3>* __restrict__ grids,
    const int* __restrict__ active_ids,
    double xl, double L,
    Lattice<3> lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ double s_warp[NUM_WARPS];
  __shared__ double s_cells[3 * GRID_NCELLS];
  __shared__ ImportanceGrid<3> s_grid;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int at = blockIdx.y / NREP;
  const int r  = blockIdx.y % NREP;
  const int tri_id = active_ids[at];
  const BispecTriangle t = tris[tri_id];

  coop_load_struct(s_grid, &grids[tri_id], tx);
  if (do_adapt) {
    for (int idx = tx; idx < 3 * GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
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
    map_lattice_point<3>(lat, s_grid, r, gidx, x, cell, gjac);
    const double u = fma(L, x[0], xl);
    const double mu = x[1];
    const double cphi = cospi(x[2]);
    const double val = gjac * eval_bispec_sym64(spec, t, u, mu, cphi, L);
    acc_t += val;
    if (do_adapt && val != 0.0) {
      const double v2 = val * val;
      atomicAdd(&s_cells[0 * GRID_NCELLS + cell[0]], v2);
      atomicAdd(&s_cells[1 * GRID_NCELLS + cell[1]], v2);
      atomicAdd(&s_cells[2 * GRID_NCELLS + cell[2]], v2);
    }
  }

  double wsum = warp_sum(acc_t);
  if (lane == 0) s_warp[wid] = wsum;
  __syncthreads();
  if (tx == 0) {
    double tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
    if (tot != 0.0) atomicAdd(&d_sums[at * NREP + r], tot);
  }
  if (do_adapt) {
    double* dst = d_cells + at * (3 * GRID_NCELLS);
    for (int idx = tx; idx < 3 * GRID_NCELLS; idx += blockDim.x) {
      const double v = s_cells[idx];
      if (v != 0.0) atomicAdd(&dst[idx], v);
    }
  }
}

// Bispectrum Kernel 1 (RTX fast FP32 + hard compaction):
// Pure FP32, compact registers, warp-compacts the ~1.5% hard points into d_hard_buf!
__global__ __launch_bounds__(BLOCK_THREADS, 3)
void qmc_bispec_fp32_compact_kernel(
    LinearSpectrumView32 spec32,
    const BispecTriangle32* __restrict__ tris32,
    const ImportanceGrid32<3>* __restrict__ grids32,
    const int* __restrict__ active_ids,
    float xl_f, float L_f,
    Lattice<3> lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    uint64_t* __restrict__ d_hard_buf,
    unsigned int* __restrict__ d_hard_count)
{
  __shared__ double s_warp[NUM_WARPS];
  __shared__ ImportanceGrid32<3> s_grid32;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int slot = blockIdx.y;
  const int at = slot / NREP;
  const int r  = slot % NREP;
  const int tri_id = active_ids[at];
  const BispecTriangle32 t = tris32[tri_id];

  coop_load_struct(s_grid32, &grids32[tri_id], tx);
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
      is_hard = eval_bispec_point32(spec32, t, lat, s_grid32, xl_f, L_f, r, gidx, vf);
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
__global__ void qmc_bispec_hard_fp64_kernel(
    LinearSpectrumPView64 spec,
    const BispecTriangle* __restrict__ tris,
    const ImportanceGrid<3>* __restrict__ grids,
    const int* __restrict__ active_ids,
    double xl, double L,
    Lattice<3> lat,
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
    const int at = slot / NREP;
    const int r  = slot % NREP;
    const int tri_id = active_ids[at];
    const BispecTriangle t = tris[tri_id];

    // Direct L1-cached read of grids[tri_id] (99.9% of threads in warp read same tri_id!)
    const ImportanceGrid<3>& g = grids[tri_id];
    double x[3], gjac;
    int cell[3];
    map_lattice_point<3>(lat, g, r, gidx, x, cell, gjac);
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

// Bispectrum Kernel 3 (Dedicated strided 1-in-MLMC_STRIDE control variate):
// Launches ONLY n_corr = n_pts / 64 points -> 100% active warp lanes (64x fewer warps!)
__global__ void qmc_bispec_mlmc_diff_kernel(
    LinearSpectrumPView64 spec,
    LinearSpectrumView32 spec32,
    const BispecTriangle* __restrict__ tris,
    const BispecTriangle32* __restrict__ tris32,
    const ImportanceGrid<3>* __restrict__ grids,
    const ImportanceGrid32<3>* __restrict__ grids32,
    const int* __restrict__ active_ids,
    double xl, double L,
    Lattice<3> lat,
    uint64_t i_start,
    uint64_t n_corr,
    int spp,
    double* __restrict__ d_sums)
{
  __shared__ double s_warp[NUM_WARPS];
  __shared__ ImportanceGrid<3> s_grid;
  __shared__ ImportanceGrid32<3> s_grid32;

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int slot = blockIdx.y;
  const int at = slot / NREP;
  const int r  = slot % NREP;
  const int tri_id = active_ids[at];
  const BispecTriangle t64 = tris[tri_id];
  const BispecTriangle32 t32 = tris32[tri_id];

  coop_load_struct(s_grid, &grids[tri_id], tx);
  coop_load_struct(s_grid32, &grids32[tri_id], tx);
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_c = tid * static_cast<uint64_t>(spp);
  const float xl_f = static_cast<float>(xl);
  const float L_f  = static_cast<float>(L);

  double acc_t = 0.0;
  for (int s = 0; s < spp; s++) {
    const uint64_t coff = base_c + static_cast<uint64_t>(s);
    if (coff >= n_corr) break;
    const uint64_t gidx = i_start + coff * static_cast<uint64_t>(MLMC_STRIDE);

    float vf = 0.0f;
    const bool hard = eval_bispec_point32(spec32, t32, lat, s_grid32, xl_f, L_f, r, gidx, vf);
    if (!hard) {
      double x[3], gjac;
      int cell[3];
      map_lattice_point<3>(lat, s_grid, r, gidx, x, cell, gjac);
      const double u = fma(L, x[0], xl);
      const double mu = x[1];
      const double cphi = cospi(x[2]);
      const double v64 = gjac * eval_bispec_sym64(spec, t64, u, mu, cphi, L);
      const double v32 = isfinite(vf) ? static_cast<double>(vf) : 0.0;
      acc_t += static_cast<double>(MLMC_STRIDE) * (v64 - v32);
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
  BatchKDesc* d_bk = nullptr;
  ImportanceGrid<5>* d_grid64 = nullptr;
  ImportanceGrid32<5>* d_grid32 = nullptr;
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
    const size_t sums_bytes  = static_cast<size_t>(NREP) * MAX_BATCH_K * sizeof(double);
    const size_t cells_bytes = static_cast<size_t>(5) * GRID_NCELLS * sizeof(double);
    cudaMalloc(&d_sums, sums_bytes);
    cudaMalloc(&d_cells, cells_bytes);
    cudaMalloc(&d_hit, MAX_BATCH_K * sizeof(unsigned int));
    cudaMalloc(&d_bk, sizeof(BatchKDesc));
    cudaMalloc(&d_grid64, sizeof(ImportanceGrid<5>));
    cudaMalloc(&d_grid32, sizeof(ImportanceGrid32<5>));
    cudaMalloc(&d_hard_buf, static_cast<size_t>(MAX_HARD_CAP) * sizeof(uint64_t));
    cudaMalloc(&d_hard_count, sizeof(unsigned int));
    cudaMallocHost(&h_sums, sums_bytes);
    cudaMallocHost(&h_cells, cells_bytes);
    cudaMallocHost(&h_hit, MAX_BATCH_K * sizeof(unsigned int));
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
  BispecTriangle* d_tris = nullptr;
  BispecTriangle32* d_tris32 = nullptr;
  ImportanceGrid<3>* d_grids64 = nullptr;
  ImportanceGrid32<3>* d_grids32 = nullptr;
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
      cudaMalloc(&d_hard_buf, static_cast<size_t>(MAX_HARD_CAP) * sizeof(uint64_t));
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
    const size_t sums_bytes  = static_cast<size_t>(cap_tri) * NREP * sizeof(double);
    const size_t cells_bytes = static_cast<size_t>(cap_tri) * 3 * GRID_NCELLS * sizeof(double);
    cudaMalloc(&d_tris,    static_cast<size_t>(cap_tri) * sizeof(BispecTriangle));
    cudaMalloc(&d_tris32,  static_cast<size_t>(cap_tri) * sizeof(BispecTriangle32));
    cudaMalloc(&d_grids64, static_cast<size_t>(cap_tri) * sizeof(ImportanceGrid<3>));
    cudaMalloc(&d_grids32, static_cast<size_t>(cap_tri) * sizeof(ImportanceGrid32<3>));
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
// Host Drivers: Multi-k Bucketing + Adaptive QMC + Active Retirement + MLMC
// -----------------------------------------------------------------------------

static inline bool gpu_is_slow_double(int gpu_id) {
  static int cached_ratio[16] = {0};
  if (gpu_id >= 0 && gpu_id < 16 && cached_ratio[gpu_id] != 0) {
    return cached_ratio[gpu_id] >= 8;
  }
  int ratio = 0;
  if (cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, gpu_id) == cudaSuccess) {
    if (gpu_id >= 0 && gpu_id < 16) cached_ratio[gpu_id] = std::max(1, ratio);
    return ratio >= 8;
  }
  return false;
}

static inline void compute_rep_stats(
    const double* rep_sums, int n_active, int stride_k, uint64_t n_pts_per_rep,
    std::vector<double>& mean_out, std::vector<double>& err_out)
{
  const double inv_n = 1.0 / static_cast<double>(n_pts_per_rep);
  const double denom = static_cast<double>(NREP * (NREP - 1));
  for (int ak = 0; ak < n_active; ak++) {
    double mean = 0.0;
    for (int r = 0; r < NREP; r++) mean += rep_sums[r * stride_k + ak];
    mean /= static_cast<double>(NREP);
    double var = 0.0;
    for (int r = 0; r < NREP; r++) {
      const double d = rep_sums[r * stride_k + ak] - mean;
      var += d * d;
    }
    mean_out[ak] = mean * inv_n;
    err_out[ak]  = sqrt(var / denom) * inv_n;
  }
}

// Solve a single bucket of <= MAX_BATCH_K wavenumbers for term "1", "quad", or "2"
static inline void run_pmm_bucket(
    int gpu_id, PmmWorkerCache& wc,
    const LinearSpectrumPView64& spec64,
    const LinearSpectrumView32& spec32,
    const std::vector<double>& logk_b,
    const std::vector<double>& Pk_b,
    const std::vector<double>& epsabs_b,
    double lambda,
    const std::string& term,
    double epsrel,
    int n_calls,
    bool print_chi2,
    std::vector<double>& res_b)
{
  const int nk_all = static_cast<int>(logk_b.size());
  res_b.assign(nk_all, 0.0);
  if (nk_all == 0) return;

  const bool is_2loop = (term == "2");
  const bool is_quad  = (term == "quad");
  const bool slow_dbl = is_2loop && gpu_is_slow_double(gpu_id);

  const double log_qmin = cudeft_const::LOG_QMIN;
  const double log_cut  = log(lambda);
  cudaStream_t stream   = wc.stream;

  std::vector<int> active(nk_all);
  for (int i = 0; i < nk_all; i++) active[i] = i;

  auto fill_desc = [&](const std::vector<int>& act, const std::vector<double>* adapt_w_all) -> BatchKDesc {
    BatchKDesc bk{};
    bk.nk = static_cast<int>(act.size());
    double lk_min = logk_b[act[0]], lk_max = logk_b[act[0]];
    for (int a = 0; a < bk.nk; a++) {
      const int id = act[a];
      const double lk = logk_b[id];
      const double k = exp(lk);
      const double k3 = k * k * k;
      bk.logk[a]     = lk;
      bk.k3[a]       = k3;
      bk.k6[a]       = k3 * k3;
      bk.P_k[a]      = Pk_b[id];
      bk.adapt_w[a]  = adapt_w_all ? (*adapt_w_all)[id] : (1.0 / std::max(Pk_b[id] * Pk_b[id], 1e-30));
      bk.logk_f[a]   = static_cast<float>(lk);
      bk.log_Pk_f[a] = static_cast<float>(log(std::max(Pk_b[id], 1e-300)));
      lk_min = std::min(lk_min, lk);
      lk_max = std::max(lk_max, lk);
    }
    bk.log_qmin     = log_qmin;
    bk.log_cutoff   = log_cut;
    bk.lnr_lo       = log_qmin - lk_max;
    bk.lnr_hi       = log_cut  - lk_min;
    bk.L            = bk.lnr_hi - bk.lnr_lo;
    bk.lnr_lo_f     = static_cast<float>(bk.lnr_lo);
    bk.L_f          = static_cast<float>(bk.L);
    bk.log_qmin_f   = static_cast<float>(bk.log_qmin);
    bk.log_cutoff_f = static_cast<float>(bk.log_cutoff);
    return bk;
  };

  const size_t sums_bytes  = static_cast<size_t>(NREP) * nk_all * sizeof(double);
  const size_t cells_bytes = static_cast<size_t>(is_2loop ? 5 : 2) * GRID_NCELLS * sizeof(double);

  std::vector<double> total_sums(static_cast<size_t>(NREP) * nk_all, 0.0);
  std::vector<double> cur_val(nk_all, 0.0), cur_err(nk_all, 0.0);
  std::vector<double> adapt_w(nk_all, 1.0);
  for (int i = 0; i < nk_all; i++) {
    adapt_w[i] = 1.0 / std::max(Pk_b[i] * Pk_b[i], 1e-30);
  }

  const uint64_t seed = 20261224ULL;
  const dim3 blk(BLOCK_THREADS);

  if (!is_2loop) {
    // --- 2D (1-loop or quad): smooth mu_m + antithetic pairing ---
    ImportanceGrid<2> grid = make_uniform_grid<2>();
    BatchKDesc bk = fill_desc(active, &adapt_w);

    const uint64_t n_adapt = 2048ULL;
    const int spp_a = 4;
    const dim3 grd_a(static_cast<unsigned>((n_adapt + BLOCK_THREADS * spp_a - 1) / (BLOCK_THREADS * spp_a)), NREP);

    for (int ad = 0; ad < 3; ad++) {
      Lattice<2> lat = make_lattice<2>(seed, static_cast<uint64_t>(ad + 1));
      cudaMemcpyAsync(wc.d_bk, &bk, sizeof(BatchKDesc), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(wc.d_grid64, &grid, sizeof(ImportanceGrid<2>), cudaMemcpyHostToDevice, stream);
      cudaMemsetAsync(wc.d_sums, 0, sums_bytes, stream);
      cudaMemsetAsync(wc.d_cells, 0, cells_bytes, stream);
      if (is_quad) {
        qmc_1loop_batch_kernel<true><<<grd_a, blk, 0, stream>>>(
            spec64, wc.d_bk, reinterpret_cast<const ImportanceGrid<2>*>(wc.d_grid64),
            lat, 0ULL, n_adapt, spp_a, wc.d_sums, nullptr, wc.d_cells, true);
      } else {
        qmc_1loop_batch_kernel<false><<<grd_a, blk, 0, stream>>>(
            spec64, wc.d_bk, reinterpret_cast<const ImportanceGrid<2>*>(wc.d_grid64),
            lat, 0ULL, n_adapt, spp_a, wc.d_sums, nullptr, wc.d_cells, true);
      }
      cudaMemcpyAsync(wc.h_sums, wc.d_sums, sums_bytes, cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(wc.h_cells, wc.d_cells, cells_bytes, cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int d = 0; d < 2; d++) refine_axis(grid.edge[d], wc.h_cells + d * GRID_NCELLS);
      compute_rep_stats(wc.h_sums, nk_all, nk_all, n_adapt, cur_val, cur_err);
      for (int i = 0; i < nk_all; i++) {
        const double allow = std::max(epsrel * std::abs(cur_val[i]), epsabs_b[i]);
        adapt_w[i] = 1.0 / std::max(allow * allow, 1e-60);
      }
      bk = fill_desc(active, &adapt_w);
    }

    cudaMemcpyAsync(wc.d_grid64, &grid, sizeof(ImportanceGrid<2>), cudaMemcpyHostToDevice, stream);

    Lattice<2> lat0 = make_lattice<2>(seed, 0ULL);
    uint64_t done = 0;
    uint64_t goal = 4096ULL;
    // Allow generous cap on 2D (microseconds per launch!) so zero-crossing modes converge cleanly
    const uint64_t max_per_rep = std::max<uint64_t>(static_cast<uint64_t>(n_calls) * 64ULL / NREP, 1048576ULL);

    while (!active.empty() && done < max_per_rep) {
      const uint64_t n_new = goal - done;
      const int n_act = static_cast<int>(active.size());
      bk = fill_desc(active, nullptr);
      const int spp = (n_new >= 32768ULL) ? 16 : 4;
      const dim3 grd(static_cast<unsigned>((n_new + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), NREP);

      cudaMemcpyAsync(wc.d_bk, &bk, sizeof(BatchKDesc), cudaMemcpyHostToDevice, stream);
      cudaMemsetAsync(wc.d_sums, 0, static_cast<size_t>(NREP) * n_act * sizeof(double), stream);
      cudaMemsetAsync(wc.d_hit, 0, n_act * sizeof(unsigned int), stream);
      if (is_quad) {
        qmc_1loop_batch_kernel<true><<<grd, blk, 0, stream>>>(
            spec64, wc.d_bk, reinterpret_cast<const ImportanceGrid<2>*>(wc.d_grid64),
            lat0, done, n_new, spp, wc.d_sums, wc.d_hit, nullptr, false);
      } else {
        qmc_1loop_batch_kernel<false><<<grd, blk, 0, stream>>>(
            spec64, wc.d_bk, reinterpret_cast<const ImportanceGrid<2>*>(wc.d_grid64),
            lat0, done, n_new, spp, wc.d_sums, wc.d_hit, nullptr, false);
      }
      cudaMemcpyAsync(wc.h_sums, wc.d_sums, static_cast<size_t>(NREP) * n_act * sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(wc.h_hit, wc.d_hit, n_act * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int a = 0; a < n_act; a++) {
        const int id = active[a];
        for (int r = 0; r < NREP; r++) {
          total_sums[r * nk_all + id] += wc.h_sums[r * n_act + a];
        }
      }
      done = goal;

      double max_excess = 0.0;
      std::vector<int> next_active;
      next_active.reserve(active.size());
      for (int a = 0; a < n_act; a++) {
        const int id = active[a];
        double mean = 0.0;
        for (int r = 0; r < NREP; r++) mean += total_sums[r * nk_all + id];
        mean /= static_cast<double>(NREP);
        double var = 0.0;
        for (int r = 0; r < NREP; r++) {
          const double d = total_sums[r * nk_all + id] - mean;
          var += d * d;
        }
        const double val = mean / static_cast<double>(done);
        const double err = sqrt(var / static_cast<double>(NREP * (NREP - 1))) / static_cast<double>(done);
        res_b[id] = val;
        const double allow = std::max(epsrel * std::abs(val), epsabs_b[id]);
        const bool ok = (err <= allow) && (err > 0.0 || wc.h_hit[a] > 0u);
        if (!ok) {
          next_active.push_back(id);
          if (allow > 0.0) max_excess = std::max(max_excess, err / allow);
          else max_excess = std::max(max_excess, 8.0);
        } else if (print_chi2) {
          printf("Result = %f +/- %f (N=%llu)\n", val, err, static_cast<unsigned long long>(done * NREP));
        }
      }
      active.swap(next_active);
      if (active.empty()) break;
      const uint64_t mult = (max_excess > 4.0) ? 8ULL : ((max_excess > 2.0) ? 4ULL : 2ULL);
      goal = std::min(done * mult, max_per_rep);
    }
  } else {
    // --- 5D (2-loop): Symmetric Folded Square + 3-Kernel Compacted Unbiased MLMC ---
    ImportanceGrid<5> grid = make_uniform_grid<5>();
    BatchKDesc bk = fill_desc(active, &adapt_w);

    // 4 lightweight adaptation rounds in exact FP64 (2048 pts/rep = 32k total; radial axes combined -> 1024 pts/cell!)
    const uint64_t n_adapt = 2048ULL;
    const int spp_a = 4;
    const dim3 grd_a(static_cast<unsigned>((n_adapt + BLOCK_THREADS * spp_a - 1) / (BLOCK_THREADS * spp_a)), NREP);

    for (int ad = 0; ad < 4; ad++) {
      Lattice<5> lat = make_lattice<5>(seed, static_cast<uint64_t>(ad + 1));
      cudaMemcpyAsync(wc.d_bk, &bk, sizeof(BatchKDesc), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(wc.d_grid64, &grid, sizeof(ImportanceGrid<5>), cudaMemcpyHostToDevice, stream);
      cudaMemsetAsync(wc.d_sums, 0, sums_bytes, stream);
      cudaMemsetAsync(wc.d_cells, 0, cells_bytes, stream);
      qmc_2loop_batch_fp64_kernel<<<grd_a, blk, 0, stream>>>(
          spec64, wc.d_bk, wc.d_grid64, lat, 0ULL, n_adapt, spp_a, wc.d_sums, nullptr, wc.d_cells, true);
      cudaMemcpyAsync(wc.h_sums, wc.d_sums, sums_bytes, cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(wc.h_cells, wc.d_cells, cells_bytes, cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      // Combine symmetric radial axes 0 & 1 so g_r is shared identically across (ua, ub)!
      double c01[GRID_NCELLS];
      for (int c = 0; c < GRID_NCELLS; c++) {
        c01[c] = 0.5 * (wc.h_cells[c] + wc.h_cells[GRID_NCELLS + c]);
      }
      refine_axis(grid.edge[0], c01);
      for (int c = 0; c <= GRID_NCELLS; c++) grid.edge[1][c] = grid.edge[0][c];
      for (int d = 2; d < 5; d++) refine_axis(grid.edge[d], wc.h_cells + d * GRID_NCELLS);

      compute_rep_stats(wc.h_sums, nk_all, nk_all, n_adapt, cur_val, cur_err);
      for (int i = 0; i < nk_all; i++) {
        const double allow = std::max(epsrel * std::abs(cur_val[i]), epsabs_b[i]);
        adapt_w[i] = 1.0 / std::max(allow * allow, 1e-60);
      }
      bk = fill_desc(active, &adapt_w);
    }

    ImportanceGrid32<5> grid32 = to_grid32<5>(grid);
    cudaMemcpyAsync(wc.d_grid64, &grid, sizeof(ImportanceGrid<5>), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(wc.d_grid32, &grid32, sizeof(ImportanceGrid32<5>), cudaMemcpyHostToDevice, stream);

    Lattice<5> lat0 = make_lattice<5>(seed, 0ULL);
    uint64_t done = 0;
    uint64_t goal = 16384ULL; // 262k samples in round 1 (exact multiple of MLMC_STRIDE = 64!)
    const uint64_t max_per_rep = std::max<uint64_t>(static_cast<uint64_t>(n_calls) * 32ULL / NREP, 65536ULL);
    const uint64_t max_chunk_per_rep = (static_cast<uint64_t>(MAX_HARD_CAP) / NREP) & ~static_cast<uint64_t>(MLMC_MASK);
    // Deep-UV buckets (lambda / k_max > 250) have >80% r2>45 hard points; start in direct FP64 immediately!
    bool use_mlmc = slow_dbl && ((log_cut - logk_b.back()) <= 5.521460917862246);

    while (!active.empty() && done < max_per_rep) {
      if ((goal & MLMC_MASK) != 0ULL) goal = (goal + MLMC_STRIDE) & ~static_cast<uint64_t>(MLMC_MASK);
      if (goal > max_per_rep) goal = max_per_rep & ~static_cast<uint64_t>(MLMC_MASK);
      if (goal <= done) break;

      const uint64_t n_new = goal - done;
      const int n_act = static_cast<int>(active.size());
      bk = fill_desc(active, nullptr);
      cudaMemcpyAsync(wc.d_bk, &bk, sizeof(BatchKDesc), cudaMemcpyHostToDevice, stream);
      cudaMemsetAsync(wc.d_sums, 0, static_cast<size_t>(NREP) * n_act * sizeof(double), stream);
      cudaMemsetAsync(wc.d_hit, 0, n_act * sizeof(unsigned int), stream);

      if (use_mlmc) {
        // Chunk guarantees d_hard_buf NEVER overflows even if 100% of samples are hard!
        uint64_t c_start = done;
        uint64_t rem = n_new;
        uint64_t round_hard_tot = 0;
        while (rem > 0) {
          const uint64_t n_ch = std::min(rem, max_chunk_per_rep);
          const int spp = (n_ch >= 65536ULL) ? 16 : 4;
          const dim3 grd1(static_cast<unsigned>((n_ch + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), NREP);

          cudaMemsetAsync(wc.d_hard_count, 0, sizeof(unsigned int), stream);
          qmc_2loop_batch_fp32_compact_kernel<<<grd1, blk, 0, stream>>>(
              spec32, wc.d_bk, wc.d_grid32, lat0, c_start, n_ch, spp,
              wc.d_sums, wc.d_hit, wc.d_hard_buf, wc.d_hard_count);
          cudaMemcpyAsync(wc.h_hard_count, wc.d_hard_count, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);

          // Kernel 3 (1-in-64 strided MLMC diff): 100% active lanes, overlaps host wait nicely!
          const uint64_t n_corr = n_ch / MLMC_STRIDE;
          if (n_corr > 0) {
            const int spp_c = (n_corr >= 1024ULL) ? 4 : 1;
            const dim3 grd3(static_cast<unsigned>((n_corr + BLOCK_THREADS * spp_c - 1) / (BLOCK_THREADS * spp_c)), NREP);
            qmc_2loop_mlmc_diff_kernel<<<grd3, blk, 0, stream>>>(
                spec64, spec32, wc.d_bk, wc.d_grid64, wc.d_grid32, lat0, c_start, n_corr, spp_c, wc.d_sums);
          }

          cudaStreamSynchronize(stream);
          const unsigned int n_hard = *wc.h_hard_count;
          round_hard_tot += n_hard;
          if (n_hard > 0u) {
            const int spp_h = (n_hard >= 65536u) ? 8 : ((n_hard >= 8192u) ? 4 : 1);
            const dim3 grd2((n_hard + BLOCK_THREADS * spp_h - 1u) / (BLOCK_THREADS * spp_h));
            qmc_2loop_hard_fp64_kernel<<<grd2, blk, 0, stream>>>(
                spec64, wc.d_bk, wc.d_grid64, lat0, wc.d_hard_buf, n_hard, spp_h, wc.d_sums, wc.d_hit);
          }

          c_start += n_ch;
          rem -= n_ch;
        }
        // If >55% of points in this low-k/UV bucket require FP64 anyway, skip MLMC overhead on future rounds!
        if (done == 0 && round_hard_tot > (n_new * NREP * 55ULL) / 100ULL) {
          use_mlmc = false;
        }
      } else {
        const int spp = (n_new >= 65536ULL) ? 16 : 4;
        const dim3 grd(static_cast<unsigned>((n_new + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), NREP);
        qmc_2loop_batch_fp64_kernel<<<grd, blk, 0, stream>>>(
            spec64, wc.d_bk, wc.d_grid64, lat0, done, n_new, spp, wc.d_sums, wc.d_hit, nullptr, false);
      }

      cudaMemcpyAsync(wc.h_sums, wc.d_sums, static_cast<size_t>(NREP) * n_act * sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(wc.h_hit, wc.d_hit, n_act * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int a = 0; a < n_act; a++) {
        const int id = active[a];
        for (int r = 0; r < NREP; r++) {
          total_sums[r * nk_all + id] += wc.h_sums[r * n_act + a];
        }
      }
      done = goal;

      double max_excess = 0.0;
      std::vector<int> next_active;
      next_active.reserve(active.size());
      for (int a = 0; a < n_act; a++) {
        const int id = active[a];
        double mean = 0.0;
        for (int r = 0; r < NREP; r++) mean += total_sums[r * nk_all + id];
        mean /= static_cast<double>(NREP);
        double var = 0.0;
        for (int r = 0; r < NREP; r++) {
          const double d = total_sums[r * nk_all + id] - mean;
          var += d * d;
        }
        const double val = mean / static_cast<double>(done);
        const double err = sqrt(var / static_cast<double>(NREP * (NREP - 1))) / static_cast<double>(done);
        res_b[id] = val;
        const double allow = std::max(epsrel * std::abs(val), epsabs_b[id]);
        const bool ok = (err <= allow) && (err > 0.0 || wc.h_hit[a] > 0u);
        if (!ok) {
          next_active.push_back(id);
          if (allow > 0.0) max_excess = std::max(max_excess, err / allow);
          else max_excess = std::max(max_excess, 8.0);
        } else if (print_chi2) {
          printf("Result = %f +/- %f (N=%llu)\n", val, err, static_cast<unsigned long long>(done * NREP));
        }
      }
      active.swap(next_active);
      if (active.empty()) break;
      const uint64_t mult = (max_excess > 4.0) ? 8ULL : ((max_excess > 2.0) ? 4ULL : 2ULL);
      goal = std::min(done * mult, max_per_rep);
    }
  }
}

// Top-level batched p_mm driver: sorts k into tight ratio buckets (<= 4x, <= MAX_BATCH_K),
// uses persistent cached GPU workspaces (zero per-call cudaMalloc/cudaHostAlloc!),
// runs buckets across available GPUs / streams, and writes results in original order.
static inline void run_pmm_batched(
    const double* h_logk, const double* h_logp, int size,
    const double* h_logk_eval, int len_eval,
    double lambda, const std::string& term,
    double epsrel, double epsabs, bool epsabs_scale,
    int print_results, int n_calls,
    std::vector<double>& results)
{
  results.assign(len_eval, 0.0);
  if (len_eval <= 0) return;

  const double step = (h_logk[size - 1] - h_logk[0]) / (size - 1);
  const double inv_dk = 1.0 / step;
  const double logk0 = h_logk[0];
  std::vector<double2> ps64(size);
  std::vector<double2> ps64_P(size);
  std::vector<float2>  ps32(size);
  for (int i = 0; i < size - 1; i++) {
    const double slp = (h_logp[i + 1] - h_logp[i]) * inv_dk;
    ps64[i]   = make_double2(h_logp[i], slp);
    ps64_P[i] = make_double2(exp(h_logp[i]), slp);
    ps32[i]   = make_float2(static_cast<float>(h_logp[i]), static_cast<float>(slp));
  }
  const double last_slp = (size >= 2) ? ps64[size - 2].y : 0.0;
  ps64[size - 1]   = make_double2(h_logp[size - 1], last_slp);
  ps64_P[size - 1] = make_double2(exp(h_logp[size - 1]), last_slp);
  ps32[size - 1]   = make_float2(static_cast<float>(h_logp[size - 1]), static_cast<float>(last_slp));

  auto eval_host_P = [&](double lk) -> double {
    const double rel = lk - logk0;
    int idx = static_cast<int>(floor(rel * inv_dk));
    idx = std::max(0, std::min(idx, size - 2));
    return exp(fma(rel - static_cast<double>(idx) * step, ps64[idx].y, ps64[idx].x));
  };

  std::vector<int> order(len_eval);
  for (int i = 0; i < len_eval; i++) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return h_logk_eval[a] < h_logk_eval[b]; });

  constexpr double MAX_BUCKET_DLOGK = 1.3862943611198906; // log(4.0)
  struct Bucket {
    std::vector<int> orig_idx;
    std::vector<double> logk, Pk, epsabs_v;
  };
  std::vector<Bucket> buckets;
  for (int idx : order) {
    const double lk = h_logk_eval[idx];
    if (buckets.empty() ||
        static_cast<int>(buckets.back().orig_idx.size()) >= MAX_BATCH_K ||
        (lk - buckets.back().logk.front()) > MAX_BUCKET_DLOGK) {
      buckets.emplace_back();
    }
    auto& b = buckets.back();
    b.orig_idx.push_back(idx);
    b.logk.push_back(lk);
    const double pk = eval_host_P(lk);
    b.Pk.push_back(pk);
    b.epsabs_v.push_back(epsabs_scale ? (epsabs * pk) : epsabs);
  }

  int num_gpus = 0;
  cudaGetDeviceCount(&num_gpus);
  num_gpus = std::max(1, std::min(num_gpus, GlobalQmcCache::MAX_GPUS));

  GlobalQmcCache& cache = get_global_cache();
  std::lock_guard<std::mutex> lock(cache.mu);

  for (int g = 0; g < num_gpus; g++) {
    cache.spec[g].ensure(g, size);
    cudaMemcpy(cache.spec[g].d_ps64, ps64_P.data(), size * sizeof(double2), cudaMemcpyHostToDevice);
    cudaMemcpy(cache.spec[g].d_ps32, ps32.data(), size * sizeof(float2), cudaMemcpyHostToDevice);
  }

  const int n_buckets = static_cast<int>(buckets.size());
  const int n_workers = std::min(n_buckets, num_gpus * GlobalQmcCache::WORKERS_PER_GPU);
  const bool print_chi2 = (print_results >= 2);

  for (int w = 0; w < n_workers; w++) {
    cache.pmm[w].ensure(w % num_gpus);
  }

  #pragma omp parallel num_threads(n_workers)
  {
    const int tid = omp_get_thread_num();
    const int gpu_id = tid % num_gpus;
    cudaSetDevice(gpu_id);

    LinearSpectrumPView64 sv64{cache.spec[gpu_id].d_ps64, logk0, step, inv_dk, size - 2};
    LinearSpectrumView32 sv32{cache.spec[gpu_id].d_ps32, static_cast<float>(logk0), static_cast<float>(step), static_cast<float>(inv_dk), size - 2};
    PmmWorkerCache& wc = cache.pmm[tid];

    #pragma omp for schedule(dynamic)
    for (int bi = 0; bi < n_buckets; bi++) {
      std::vector<double> res_b;
      run_pmm_bucket(gpu_id, wc, sv64, sv32,
                     buckets[bi].logk, buckets[bi].Pk, buckets[bi].epsabs_v,
                     lambda, term, epsrel, n_calls, print_chi2, res_b);
      for (size_t j = 0; j < buckets[bi].orig_idx.size(); j++) {
        results[buckets[bi].orig_idx[j]] = res_b[j];
      }
    }
  }
}

// Helper: solve a batch of <= 512 triangles (keeps gridDim.y <= 8192 < 65535 and d_hard_buf overflow-proof!)
static inline void run_bispec_1loop_chunk(
    const double* h_logk, const double* h_logp, int size,
    const double* h_k1, const double* h_k2, const double* h_th, int n_tri,
    double lambda, double epsrel, double epsabs, bool epsabs_scale,
    int print_results, int n_calls,
    double* results_out)
{
  if (n_tri <= 0) return;

  const double step = (h_logk[size - 1] - h_logk[0]) / (size - 1);
  const double inv_dk = 1.0 / step;
  const double logk0 = h_logk[0];
  std::vector<double2> ps64(size);
  std::vector<double2> ps64_P(size);
  std::vector<float2>  ps32(size);
  for (int i = 0; i < size - 1; i++) {
    const double slp = (h_logp[i + 1] - h_logp[i]) * inv_dk;
    ps64[i]   = make_double2(h_logp[i], slp);
    ps64_P[i] = make_double2(exp(h_logp[i]), slp);
    ps32[i]   = make_float2(static_cast<float>(h_logp[i]), static_cast<float>(slp));
  }
  const double last_slp = (size >= 2) ? ps64[size - 2].y : 0.0;
  ps64[size - 1]   = make_double2(h_logp[size - 1], last_slp);
  ps64_P[size - 1] = make_double2(exp(h_logp[size - 1]), last_slp);
  ps32[size - 1]   = make_float2(static_cast<float>(h_logp[size - 1]), static_cast<float>(last_slp));

  LinearSpectrumView host_sv{ps64.data(), logk0, step, inv_dk, size - 2};
  std::vector<BispecTriangle> tris(n_tri);
  std::vector<BispecTriangle32> tris32(n_tri);
  std::vector<double> epsabs_v(n_tri);
  for (int i = 0; i < n_tri; i++) {
    tris[i] = make_bispec_triangle(host_sv, h_k1[i], h_k2[i], h_th[i]);
    tris32[i] = make_bispec_triangle32(tris[i]);
    const double b0 = 2.0 * (tris[i].F2_23 * tris[i].P2P3 + tris[i].F2_13 * tris[i].P1P3 + tris[i].F2_12 * tris[i].P1P2);
    epsabs_v[i] = epsabs_scale ? (epsabs * std::abs(b0)) : epsabs;
  }

  const int gpu_id = 0;
  GlobalQmcCache& cache = get_global_cache();
  std::lock_guard<std::mutex> lock(cache.mu);

  cache.spec[gpu_id].ensure(gpu_id, size);
  cache.bispec.ensure(gpu_id, n_tri);
  BispecGpuCache& bc = cache.bispec;
  cudaStream_t stream = bc.stream;
  const bool slow_dbl = gpu_is_slow_double(gpu_id);

  cudaMemcpyAsync(cache.spec[gpu_id].d_ps64, ps64_P.data(), size * sizeof(double2), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(cache.spec[gpu_id].d_ps32, ps32.data(), size * sizeof(float2), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(bc.d_tris, tris.data(), n_tri * sizeof(BispecTriangle), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(bc.d_tris32, tris32.data(), n_tri * sizeof(BispecTriangle32), cudaMemcpyHostToDevice, stream);

  LinearSpectrumPView64 sv64{cache.spec[gpu_id].d_ps64, logk0, step, inv_dk, size - 2};
  LinearSpectrumView32 sv32{cache.spec[gpu_id].d_ps32, static_cast<float>(logk0), static_cast<float>(step), static_cast<float>(inv_dk), size - 2};

  std::vector<ImportanceGrid<3>> grids(n_tri, make_uniform_grid<3>());
  std::vector<int> active(n_tri);
  for (int i = 0; i < n_tri; i++) active[i] = i;

  const double xl = cudeft_const::LOG_QMIN;
  const double L  = log(lambda) - xl;
  const float xl_f = static_cast<float>(xl);
  const float L_f  = static_cast<float>(L);
  const uint64_t seed = 20261225ULL;
  const dim3 blk(BLOCK_THREADS);

  const size_t sums_bytes  = static_cast<size_t>(n_tri) * NREP * sizeof(double);
  const size_t cells_bytes = static_cast<size_t>(n_tri) * 3 * GRID_NCELLS * sizeof(double);

  // 4 lightweight exact-FP64 adaptation rounds (2048 pts/rep = 32k total per triangle)
  const uint64_t n_adapt = 2048ULL;
  const int spp_a = 4;
  cudaMemcpyAsync(bc.d_active, active.data(), n_tri * sizeof(int), cudaMemcpyHostToDevice, stream);

  for (int ad = 0; ad < 4; ad++) {
    Lattice<3> lat = make_lattice<3>(seed, static_cast<uint64_t>(ad + 1));
    cudaMemcpyAsync(bc.d_grids64, grids.data(), n_tri * sizeof(ImportanceGrid<3>), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(bc.d_sums, 0, sums_bytes, stream);
    cudaMemsetAsync(bc.d_cells, 0, cells_bytes, stream);

    const dim3 grd(static_cast<unsigned>((n_adapt + BLOCK_THREADS * spp_a - 1) / (BLOCK_THREADS * spp_a)),
                   static_cast<unsigned>(n_tri * NREP));
    qmc_bispec_fp64_kernel<<<grd, blk, 0, stream>>>(
        sv64, bc.d_tris, bc.d_grids64, bc.d_active, xl, L, lat, 0ULL, n_adapt, spp_a, bc.d_sums, bc.d_cells, true);
    cudaMemcpyAsync(bc.h_cells, bc.d_cells, cells_bytes, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    for (int i = 0; i < n_tri; i++) {
      const double* ci = bc.h_cells + i * (3 * GRID_NCELLS);
      for (int d = 0; d < 3; d++) refine_axis(grids[i].edge[d], ci + d * GRID_NCELLS);
    }
  }

  std::vector<ImportanceGrid32<3>> grids32(n_tri);
  for (int i = 0; i < n_tri; i++) grids32[i] = to_grid32<3>(grids[i]);
  cudaMemcpyAsync(bc.d_grids64, grids.data(), n_tri * sizeof(ImportanceGrid<3>), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(bc.d_grids32, grids32.data(), n_tri * sizeof(ImportanceGrid32<3>), cudaMemcpyHostToDevice, stream);

  std::vector<double> total_sums(static_cast<size_t>(n_tri) * NREP, 0.0);
  Lattice<3> lat0 = make_lattice<3>(seed, 0ULL);
  uint64_t done = 0;
  uint64_t goal = 8192ULL;
  const uint64_t max_per_rep = std::max<uint64_t>(static_cast<uint64_t>(n_calls) * 64ULL / NREP, 2097152ULL);

  while (!active.empty() && done < max_per_rep) {
    if ((goal & MLMC_MASK) != 0ULL) goal = (goal + MLMC_STRIDE) & ~static_cast<uint64_t>(MLMC_MASK);
    if (goal > max_per_rep) goal = max_per_rep & ~static_cast<uint64_t>(MLMC_MASK);
    if (goal <= done) break;

    const uint64_t n_new = goal - done;
    const int n_act = static_cast<int>(active.size());
    const unsigned int n_slots = static_cast<unsigned int>(n_act * NREP);

    cudaMemcpyAsync(bc.d_active, active.data(), n_act * sizeof(int), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(bc.d_sums, 0, static_cast<size_t>(n_slots) * sizeof(double), stream);

    if (slow_dbl) {
      // Chunk guarantees d_hard_buf NEVER overflows even if 100% of samples are hard!
      uint64_t max_ch = (static_cast<uint64_t>(MAX_HARD_CAP) / n_slots) & ~static_cast<uint64_t>(MLMC_MASK);
      if (max_ch < static_cast<uint64_t>(MLMC_STRIDE)) max_ch = MLMC_STRIDE;

      uint64_t c_start = done;
      uint64_t rem = n_new;
      while (rem > 0) {
        const uint64_t n_ch = std::min(rem, max_ch);
        const int spp = (n_ch >= 65536ULL) ? 16 : 4;
        const dim3 grd1(static_cast<unsigned>((n_ch + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), n_slots);

        cudaMemsetAsync(bc.d_hard_count, 0, sizeof(unsigned int), stream);
        qmc_bispec_fp32_compact_kernel<<<grd1, blk, 0, stream>>>(
            sv32, bc.d_tris32, bc.d_grids32, bc.d_active, xl_f, L_f, lat0, c_start, n_ch, spp,
            bc.d_sums, bc.d_hard_buf, bc.d_hard_count);
        cudaMemcpyAsync(bc.h_hard_count, bc.d_hard_count, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);

        // Kernel 3 (1-in-64 strided MLMC diff): 100% active lanes!
        const uint64_t n_corr = n_ch / MLMC_STRIDE;
        if (n_corr > 0) {
          const int spp_c = (n_corr >= 1024ULL) ? 4 : 1;
          const dim3 grd3(static_cast<unsigned>((n_corr + BLOCK_THREADS * spp_c - 1) / (BLOCK_THREADS * spp_c)), n_slots);
          qmc_bispec_mlmc_diff_kernel<<<grd3, blk, 0, stream>>>(
              sv64, sv32, bc.d_tris, bc.d_tris32, bc.d_grids64, bc.d_grids32, bc.d_active,
              xl, L, lat0, c_start, n_corr, spp_c, bc.d_sums);
        }

        cudaStreamSynchronize(stream);
        const unsigned int n_hard = *bc.h_hard_count;
        if (n_hard > 0u) {
          const dim3 grd2((n_hard + BLOCK_THREADS - 1u) / BLOCK_THREADS);
          qmc_bispec_hard_fp64_kernel<<<grd2, blk, 0, stream>>>(
              sv64, bc.d_tris, bc.d_grids64, bc.d_active, xl, L, lat0, bc.d_hard_buf, n_hard, bc.d_sums);
        }

        c_start += n_ch;
        rem -= n_ch;
      }
    } else {
      const int spp = (n_new >= 65536ULL) ? 16 : 4;
      const dim3 grd(static_cast<unsigned>((n_new + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), n_slots);
      qmc_bispec_fp64_kernel<<<grd, blk, 0, stream>>>(
          sv64, bc.d_tris, bc.d_grids64, bc.d_active, xl, L, lat0, done, n_new, spp, bc.d_sums, nullptr, false);
    }

    cudaMemcpyAsync(bc.h_sums, bc.d_sums, static_cast<size_t>(n_slots) * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    for (int a = 0; a < n_act; a++) {
      const int id = active[a];
      for (int r = 0; r < NREP; r++) {
        total_sums[id * NREP + r] += bc.h_sums[a * NREP + r];
      }
    }
    done = goal;

    double max_excess = 0.0;
    std::vector<int> next_active;
    next_active.reserve(active.size());
    for (int a = 0; a < n_act; a++) {
      const int id = active[a];
      double mean = 0.0;
      for (int r = 0; r < NREP; r++) mean += total_sums[id * NREP + r];
      mean /= static_cast<double>(NREP);
      double var = 0.0;
      for (int r = 0; r < NREP; r++) {
        const double d = total_sums[id * NREP + r] - mean;
        var += d * d;
      }
      const double val = mean / static_cast<double>(done);
      const double err = sqrt(var / static_cast<double>(NREP * (NREP - 1))) / static_cast<double>(done);
      results_out[id] = val;
      const double allow = std::max(epsrel * std::abs(val), epsabs_v[id]);
      if (!(err <= allow)) {
        next_active.push_back(id);
        if (allow > 0.0) max_excess = std::max(max_excess, err / allow);
        else max_excess = std::max(max_excess, 8.0);
      } else if (print_results > 1) {
        printf("Bispec[%d] = %f +/- %f (N=%llu)\n", id, val, err, static_cast<unsigned long long>(done * NREP));
      }
    }
    active.swap(next_active);
    if (active.empty()) break;
    const uint64_t mult = (max_excess > 4.0) ? 8ULL : ((max_excess > 2.0) ? 4ULL : 2ULL);
    goal = std::min(done * mult, max_per_rep);
  }
}

// Top-level batched 1-loop bispectrum QMC driver: chunks into <= 512 triangles per GPU batch
// so gridDim.y (<= 8192) never hits CUDA's 65535 limit and d_hard_buf never overflows.
static inline void run_bispec_1loop_batched(
    const double* h_logk, const double* h_logp, int size,
    const double* h_k1, const double* h_k2, const double* h_th, int n_tri,
    double lambda, double epsrel, double epsabs, bool epsabs_scale,
    int print_results, int n_calls,
    std::vector<double>& results)
{
  results.assign(n_tri, 0.0);
  if (n_tri <= 0) return;
  constexpr int MAX_BISPEC_BATCH = 512;
  for (int b0 = 0; b0 < n_tri; b0 += MAX_BISPEC_BATCH) {
    const int nb = std::min(MAX_BISPEC_BATCH, n_tri - b0);
    run_bispec_1loop_chunk(
        h_logk, h_logp, size,
        h_k1 + b0, h_k2 + b0, h_th + b0, nb,
        lambda, epsrel, epsabs, epsabs_scale,
        print_results, n_calls, results.data() + b0);
  }
}

} // namespace cudeft_qmc
