#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>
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
static constexpr int MLMC_STRIDE   = 32;  // 1-in-32 exact FP64 control-variate sublattice
static constexpr int MLMC_MASK     = MLMC_STRIDE - 1;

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
static inline ImportanceGrid<NDIM> make_uniform_grid() {
  ImportanceGrid<NDIM> g{};
  for (int d = 0; d < NDIM; d++) {
    for (int c = 0; c <= GRID_NCELLS; c++) {
      g.edge[d][c] = static_cast<double>(c) / static_cast<double>(GRID_NCELLS);
    }
  }
  return g;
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

// Active-k descriptor for multi-k batched power spectrum kernels (passed by value -> cmem!)
struct BatchKDesc {
  int nk;
  double logk[MAX_BATCH_K];
  double k3[MAX_BATCH_K];
  double k6[MAX_BATCH_K];
  double P_k[MAX_BATCH_K];
  double adapt_w[MAX_BATCH_K]; // 1 / allowed_error^2 (or 1 / P_k^2) for grid adaptation
  double lnr_lo;
  double lnr_hi;
  double L;                    // lnr_hi - lnr_lo
  double log_qmin;
  double log_cutoff;
};

__device__ __forceinline__ double warp_sum(double v) {
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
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

// -----------------------------------------------------------------------------
// 1-LOOP & QUAD MULTI-K BATCHED QMC KERNELS (NDIM = 2)
// Exact angular symmetry: mu = cos(theta) in [0, 1] (factor 2, ZERO sin/cos!)
// Dimensionless r = q / k:
//   I(k) = (1 / (2*pi^2)) * L * k^3 * int_0^1 dt1 int_0^1 dmu r^3 * P(k*r) * [...]
// Check: (1 / (8*pi^3)) * 2*pi * (2 from mu in [0,1]) = 4*pi / (8*pi^3) = 1 / (2*pi^2).
// -----------------------------------------------------------------------------

template <bool IS_QUAD>
__global__ void qmc_1loop_batch_kernel(
    LinearSpectrumView spec,
    BatchKDesc bk,
    Lattice<2> lat,
    ImportanceGrid<2> grid,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,     // [NREP * bk.nk]
    unsigned int* __restrict__ d_hit,// [bk.nk]
    double* __restrict__ d_cells,    // [2 * GRID_NCELLS] or nullptr
    bool do_adapt)
{
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];
  __shared__ double s_cells[2 * GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;
  const int nk = bk.nk;

  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 2 * GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);

  constexpr double PREF_1L = 1.0 / (2.0 * M_PI * M_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);

    double lnr = 0.0, jac_r = 0.0;
    double k_f3 = 0.0, k_m = 0.0, k_p = 0.0;
    double ln_sm = 0.0, ln_sp = 0.0;
    bool has_m = false, has_p = false;
    int cell[2] = {0, 0};

    if (active) {
      double x[2], gjac;
      map_lattice_point<2>(lat, grid, r, i_start + off, x, cell, gjac);
      lnr = fma(bk.L, x[0], bk.lnr_lo);
      const double mu = x[1]; // in [0, 1]
      const double rv = exp(lnr);
      const double r2 = rv * rv;
      const double rd = rv * mu; // hat_k . r

      const double dm = 1.0 - 2.0 * rd;
      if (dm > 0.0) {
        has_m = true;
        const double sm2 = dm + r2;
        ln_sm = 0.5 * log(sm2);
        const double f2 = spt_fast::f2_from_dots(sm2, r2, rd - r2);
        k_m = IS_QUAD ? (2.0 * f2) : (2.0 * f2 * f2);
      }
      const double dp = 1.0 + 2.0 * rd; // always > 0 since mu >= 0!
      if (dp > 0.0) {
        has_p = true;
        const double sp2 = dp + r2;
        ln_sp = 0.5 * log(sp2);
        const double f2 = spt_fast::f2_from_dots(sp2, r2, -rd - r2);
        k_p = IS_QUAD ? (2.0 * f2) : (2.0 * f2 * f2);
      }
      if constexpr (!IS_QUAD) {
        k_f3 = 6.0 * spt_fast::f3_closed_from_dots(1.0, r2, rd);
      }
      jac_r = PREF_1L * bk.L * gjac * (r2 * rv);
    }

    double adapt_energy = 0.0;
    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (active) {
        const double lnq = bk.logk[ak] + lnr;
        if (lnq >= bk.log_qmin && lnq <= bk.log_cutoff) {
          const double P_q = exp(spec.eval(lnq));
          double inner = 0.0;
          if constexpr (!IS_QUAD) {
            inner = k_f3 * bk.P_k[ak];
          }
          if (has_m) inner += k_m * exp(spec.eval(bk.logk[ak] + ln_sm));
          if (has_p) inner += k_p * exp(spec.eval(bk.logk[ak] + ln_sp));
          val = jac_r * bk.k3[ak] * P_q * inner;
          if (do_adapt) {
            adapt_energy += val * val * bk.adapt_w[ak];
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
// Exact Duffy map (r1 <= r2, ZERO dead lanes!) + 4x angular symmetry:
//   t1, t2 -> lnr1 = lnr_lo + L*t1,  lnr2 = lnr1 + (lnr_hi - lnr1)*t2,  jac_r = L^2*(1-t1)
//   t3     -> mu1 = t3 in [0, 1]      (factor 2)
//   t4     -> mu2 = 2*t4 - 1 in [-1,1] (factor 2)
//   t5     -> phi2 = pi*t5 in [0, pi] (factor 2*pi)
// Total prefactor: (2*pi / (2*pi)^6) * (2 * 2 * 2*pi) = 1 / (4 * pi^4).
// -----------------------------------------------------------------------------

template <typename Real>
struct Loop2Kernels {
  Real k_closed;      // 60*F5 + 18*F3_1*F3_2
  Real k4[4];         // 24*F2*F4 for km1, kp1, km2, kp2
  Real ln_s4[4];      // 0.5*log(|hat_k ± r_i|^2)
  Real k3[4];         // 9*F3^2 for mm, pm, mp, pp
  Real ln_s3[4];      // 0.5*log(|hat_k ± r1 ± r2|^2)
  uint8_t mask4;      // bit i set if term i active
  uint8_t mask3;      // bit i set if term i active
};

// Deterministic check whether FP32 cancellation could be large at dimensionless (r1, r2, mu1, mu2, cphi).
__device__ __forceinline__ bool is_hard_2loop(
    double r1, double r2, double A, double B, double C)
{
  // Soft IR, hard UV, large hierarchy r2/r1, or near-collinear small denominators
  if (r1 < 0.04 || r2 > 25.0 || r2 > 25.0 * r1) return true;
  const double R1 = r1 * r1, R2 = r2 * r2;
  const double scale = fmax(1.0, R2) * 1e-3;
  if (1.0 + R1 - 2.0 * A < scale) return true;
  if (1.0 + R2 - 2.0 * B < scale) return true;
  if (1.0 + R2 + 2.0 * B < scale) return true;
  if (R1 + R2 - 2.0 * C < scale) return true;
  if (R1 + R2 + 2.0 * C < scale) return true;
  const double base = 1.0 + R1 + R2;
  if (base - 2.0 * A - 2.0 * B + 2.0 * C < scale) return true;
  if (base + 2.0 * A - 2.0 * B - 2.0 * C < scale) return true;
  if (base - 2.0 * A + 2.0 * B - 2.0 * C < scale) return true;
  if (base + 2.0 * A + 2.0 * B + 2.0 * C < scale) return true;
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
    const LinearSpectrumView& spec,
    const Loop2Kernels<double>& ker,
    double logk, double P_k, double lnr1, double lnr2)
{
  const double P12 = exp(spec.eval(logk + lnr1) + spec.eval(logk + lnr2));
  double inner = ker.k_closed * P_k;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask4 & (1u << j)) {
      inner += ker.k4[j] * exp(spec.eval(logk + ker.ln_s4[j]));
    }
  }
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask3 & (1u << j)) {
      inner += ker.k3[j] * exp(spec.eval(logk + ker.ln_s3[j]));
    }
  }
  return P12 * inner;
}

__device__ __forceinline__ double eval_2loop_k_from_kernels32_safe(
    const LinearSpectrumView32& spec32,
    const Loop2Kernels<float>& ker,
    float logk, float log_Pk, float log_pref, float lnr1, float lnr2)
{
  // Keep log-sum of P(q1)*P(q2)*P(x)*jac before exp so steep power laws never overflow float!
  const float log_base = log_pref + spec32.eval(logk + lnr1) + spec32.eval(logk + lnr2);
  double acc = static_cast<double>(ker.k_closed) * exp(static_cast<double>(log_base + log_Pk));
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask4 & (1u << j)) {
      acc += static_cast<double>(ker.k4[j]) * exp(static_cast<double>(log_base + spec32.eval(logk + ker.ln_s4[j])));
    }
  }
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    if (ker.mask3 & (1u << j)) {
      acc += static_cast<double>(ker.k3[j]) * exp(static_cast<double>(log_base + spec32.eval(logk + ker.ln_s3[j])));
    }
  }
  return acc;
}

// Pure-FP64 2-loop multi-k batched QMC kernel (used on fast-FP64 GPUs AND for adaptation)
__global__ void qmc_2loop_batch_fp64_kernel(
    LinearSpectrumView spec,
    BatchKDesc bk,
    Lattice<5> lat,
    ImportanceGrid<5> grid,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];
  __shared__ double s_cells[5 * GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;
  const int nk = bk.nk;

  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 5 * GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);
  constexpr double PREF_2L = 1.0 / (4.0 * M_PI * M_PI * M_PI * M_PI);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);

    double lnr1 = 0.0, lnr2 = 0.0, jac_r = 0.0;
    int cell[5] = {0, 0, 0, 0, 0};
    Loop2Kernels<double> ker{};

    if (active) {
      double x[5], gjac;
      map_lattice_point<5>(lat, grid, r, i_start + off, x, cell, gjac);
      const double t1 = x[0], t2 = x[1];
      lnr1 = fma(bk.L, t1, bk.lnr_lo);
      lnr2 = fma(bk.lnr_hi - lnr1, t2, lnr1);
      const double mu1 = x[2];                // [0, 1]
      const double mu2 = fma(2.0, x[3], -1.0);// [-1, 1]
      const double cphi = cos(M_PI * x[4]);   // phi in [0, pi]
      const double s1 = sqrt(fmax(0.0, 1.0 - mu1 * mu1));
      const double s2 = sqrt(fmax(0.0, 1.0 - mu2 * mu2));

      const double r1 = exp(lnr1);
      const double r2 = exp(lnr2);
      const double A = r1 * mu1;
      const double B = r2 * mu2;
      const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);

      eval_2loop_kernels_dimless<double>(r1, r2, A, B, C, ker);
      const double r1_3 = r1 * r1 * r1;
      const double r2_3 = r2 * r2 * r2;
      jac_r = PREF_2L * (bk.L * bk.L) * (1.0 - t1) * gjac * r1_3 * r2_3;
    }

    double adapt_e = 0.0;
    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (active) {
        const double lnq1 = bk.logk[ak] + lnr1;
        const double lnq2 = bk.logk[ak] + lnr2;
        if (lnq1 >= bk.log_qmin && lnq2 <= bk.log_cutoff) {
          val = jac_r * bk.k6[ak] * eval_2loop_k_from_kernels64(spec, ker, bk.logk[ak], bk.P_k[ak], lnr1, lnr2);
          if (do_adapt) adapt_e += val * val * bk.adapt_w[ak];
        }
      }
      const double wsum = warp_sum(val);
      if (lane == 0) s_acc[ak][wid] += wsum;
      if (r == 0 && d_hit != nullptr) {
        const unsigned hmask = __ballot_sync(0xffffffffu, val != 0.0);
        if (lane == 0 && hmask != 0u) atomicAdd(&d_hit[ak], __popc(hmask));
      }
    }
    if (do_adapt && active && adapt_e > 0.0) {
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

// Kernel A (RTX 3090 fast FP32 path): ZERO double SPT ops -> low registers, 35.6 TFLOPS!
// Evaluates !is_hard samples in pure FP32; skips hard samples (handled exactly in Kernel B).
__global__ void qmc_2loop_batch_fp32_kernel(
    LinearSpectrumView32 spec32,
    BatchKDesc bk,
    Lattice<5> lat,
    ImportanceGrid<5> grid,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit,
    double* __restrict__ d_cells,
    bool do_adapt)
{
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];
  __shared__ double s_cells[5 * GRID_NCELLS];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;
  const int nk = bk.nk;

  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  if (do_adapt) {
    for (int idx = tx; idx < 5 * GRID_NCELLS; idx += blockDim.x) s_cells[idx] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);
  constexpr float PREF_2L_F = static_cast<float>(1.0 / (4.0 * M_PI * M_PI * M_PI * M_PI));

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);

    float lnr1_f = 0.0f, lnr2_f = 0.0f, jac_f = 0.0f;
    bool eval_here = false;
    int cell[5] = {0, 0, 0, 0, 0};
    Loop2Kernels<float> ker{};

    if (active) {
      double x[5], gjac;
      map_lattice_point<5>(lat, grid, r, i_start + off, x, cell, gjac);
      const double t1 = x[0], t2 = x[1];
      const double lnr1 = fma(bk.L, t1, bk.lnr_lo);
      const double lnr2 = fma(bk.lnr_hi - lnr1, t2, lnr1);
      const double mu1 = x[2];
      const double mu2 = fma(2.0, x[3], -1.0);
      const double cphi = cos(M_PI * x[4]);
      const double s1 = sqrt(fmax(0.0, 1.0 - mu1 * mu1));
      const double s2 = sqrt(fmax(0.0, 1.0 - mu2 * mu2));
      const double r1 = exp(lnr1);
      const double r2 = exp(lnr2);
      const double A = r1 * mu1;
      const double B = r2 * mu2;
      const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);

      if (!is_hard_2loop(r1, r2, A, B, C)) {
        eval_here = true;
        lnr1_f = static_cast<float>(lnr1);
        lnr2_f = static_cast<float>(lnr2);
        const float r1f = static_cast<float>(r1);
        const float r2f = static_cast<float>(r2);
        eval_2loop_kernels_dimless<float>(r1f, r2f, static_cast<float>(A), static_cast<float>(B), static_cast<float>(C), ker);
        jac_f = static_cast<float>(log(static_cast<double>(PREF_2L_F) * bk.L * bk.L * (1.0 - t1) * gjac) + 3.0 * (lnr1 + lnr2));
      }
    }

    double adapt_e = 0.0;
    for (int ak = 0; ak < nk; ak++) {
      double val = 0.0;
      if (eval_here) {
        const float lk_f = static_cast<float>(bk.logk[ak]);
        const float lnq1 = lk_f + lnr1_f;
        const float lnq2 = lk_f + lnr2_f;
        if (lnq1 >= static_cast<float>(bk.log_qmin) && lnq2 <= static_cast<float>(bk.log_cutoff)) {
          const float log_pref = jac_f + 6.0f * lk_f;
          const float log_Pk = __logf(static_cast<float>(bk.P_k[ak]));
          const double vd = eval_2loop_k_from_kernels32_safe(spec32, ker, lk_f, log_Pk, log_pref, lnr1_f, lnr2_f);
          if (isfinite(vd)) {
            val = vd;
            if (do_adapt) adapt_e += val * val * bk.adapt_w[ak];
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
    if (do_adapt && eval_here && adapt_e > 0.0) {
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

// Kernel B (RTX 3090 exact FP64 promotion + 1-in-32 MLMC control variate):
// - If is_hard: adds exact f_fp64(x) (weight 1.0)
// - Else if (idx & MLMC_MASK) == 0: adds MLMC_STRIDE * (f_fp64(x) - f_fp32(x))
// - Else: early skip (~90%+ of threads do ZERO SPT work!)
__global__ void qmc_2loop_batch_mlmc_corr_kernel(
    LinearSpectrumView spec,
    LinearSpectrumView32 spec32,
    BatchKDesc bk,
    Lattice<5> lat,
    ImportanceGrid<5> grid,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,
    unsigned int* __restrict__ d_hit)
{
  __shared__ double s_acc[MAX_BATCH_K][NUM_WARPS];
  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int wid = tx >> 5;
  const int r = blockIdx.y;
  const int nk = bk.nk;

  for (int idx = tx; idx < nk * NUM_WARPS; idx += blockDim.x) {
    s_acc[idx / NUM_WARPS][idx % NUM_WARPS] = 0.0;
  }
  __syncthreads();

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tx;
  const uint64_t base_i = tid * static_cast<uint64_t>(spp);
  constexpr double PREF_2L = 1.0 / (4.0 * M_PI * M_PI * M_PI * M_PI);
  constexpr float PREF_2L_F = static_cast<float>(PREF_2L);

  for (int s = 0; s < spp; s++) {
    const uint64_t off = base_i + static_cast<uint64_t>(s);
    const bool active = (off < n_pts);
    const uint64_t gidx = i_start + off;
    const bool is_corr = ((gidx & MLMC_MASK) == 0ULL);

    bool do_hard = false;
    bool do_diff = false;
    double lnr1 = 0.0, lnr2 = 0.0, jac64 = 0.0;
    float lnr1_f = 0.0f, lnr2_f = 0.0f, jac32 = 0.0f;
    Loop2Kernels<double> ker64{};
    Loop2Kernels<float> ker32{};

    if (active) {
      double x[5], gjac;
      int cell[5];
      map_lattice_point<5>(lat, grid, r, gidx, x, cell, gjac);
      const double t1 = x[0], t2 = x[1];
      lnr1 = fma(bk.L, t1, bk.lnr_lo);
      lnr2 = fma(bk.lnr_hi - lnr1, t2, lnr1);
      const double mu1 = x[2];
      const double mu2 = fma(2.0, x[3], -1.0);
      const double cphi = cos(M_PI * x[4]);
      const double s1 = sqrt(fmax(0.0, 1.0 - mu1 * mu1));
      const double s2 = sqrt(fmax(0.0, 1.0 - mu2 * mu2));
      const double r1 = exp(lnr1);
      const double r2 = exp(lnr2);
      const double A = r1 * mu1;
      const double B = r2 * mu2;
      const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);

      const bool hard = is_hard_2loop(r1, r2, A, B, C);
      if (hard || is_corr) {
        eval_2loop_kernels_dimless<double>(r1, r2, A, B, C, ker64);
        jac64 = PREF_2L * (bk.L * bk.L) * (1.0 - t1) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);
        if (hard) {
          do_hard = true;
        } else {
          do_diff = true;
          lnr1_f = static_cast<float>(lnr1);
          lnr2_f = static_cast<float>(lnr2);
          const float r1f = static_cast<float>(r1);
          const float r2f = static_cast<float>(r2);
          eval_2loop_kernels_dimless<float>(r1f, r2f, static_cast<float>(A), static_cast<float>(B), static_cast<float>(C), ker32);
          jac32 = static_cast<float>(log(PREF_2L * bk.L * bk.L * (1.0 - t1) * gjac) + 3.0 * (lnr1 + lnr2));
        }
      }
    }

    // Only execute the ak loop if at least one lane in the warp has work!
    if (__any_sync(0xffffffffu, do_hard || do_diff)) {
      for (int ak = 0; ak < nk; ak++) {
        double val = 0.0;
        if (do_hard) {
          const double lnq1 = bk.logk[ak] + lnr1;
          const double lnq2 = bk.logk[ak] + lnr2;
          if (lnq1 >= bk.log_qmin && lnq2 <= bk.log_cutoff) {
            val = jac64 * bk.k6[ak] * eval_2loop_k_from_kernels64(spec, ker64, bk.logk[ak], bk.P_k[ak], lnr1, lnr2);
          }
        } else if (do_diff) {
          const double lnq1 = bk.logk[ak] + lnr1;
          const double lnq2 = bk.logk[ak] + lnr2;
          double v64 = 0.0;
          if (lnq1 >= bk.log_qmin && lnq2 <= bk.log_cutoff) {
            v64 = jac64 * bk.k6[ak] * eval_2loop_k_from_kernels64(spec, ker64, bk.logk[ak], bk.P_k[ak], lnr1, lnr2);
          }
          const float lk_f = static_cast<float>(bk.logk[ak]);
          const float lnq1_f = lk_f + lnr1_f;
          const float lnq2_f = lk_f + lnr2_f;
          double v32 = 0.0;
          if (lnq1_f >= static_cast<float>(bk.log_qmin) && lnq2_f <= static_cast<float>(bk.log_cutoff)) {
            const float log_pref = jac32 + 6.0f * lk_f;
            const float log_Pk = __logf(static_cast<float>(bk.P_k[ak]));
            const double vd = eval_2loop_k_from_kernels32_safe(spec32, ker32, lk_f, log_Pk, log_pref, lnr1_f, lnr2_f);
            if (isfinite(vd)) v32 = vd;
          }
          val = static_cast<double>(MLMC_STRIDE) * (v64 - v32);
        }
        const double wsum = warp_sum(val);
        if (lane == 0) s_acc[ak][wid] += wsum;
        if (r == 0 && d_hit != nullptr) {
          const unsigned hmask = __ballot_sync(0xffffffffu, do_hard && val != 0.0);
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

// -----------------------------------------------------------------------------
// BISPECTRUM 1-LOOP BATCHED 3D QMC KERNELS (NDIM = 3)
// Exact 4x symmetry: mu in [0, 1] (factor 2, ZERO sin(theta)!), phi in [0, pi] (factor 2!)
// Total prefactor: L / (4 * pi^2) * q^3 * P(q) * (closed + open(+q) + open(-q)).
// Batches all active triangles concurrently via gridDim.y = NREP * n_active_tri!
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

__device__ __forceinline__ bool is_hard_bispec(
    const BispecTriangle& t, double q, double q2,
    double m1, double m2, double m3, double p1, double p2, double p3)
{
  const double kmin = fmin(t.k1, fmin(t.k2, t.k3));
  const double kmax = fmax(t.k1, fmax(t.k2, t.k3));
  if (q < 0.04 * kmin || q > 20.0 * kmax) return true;
  const double sc = fmax(kmax * kmax, q2) * 1e-3;
  if (m1 < sc || m2 < sc || m3 < sc || p1 < sc || p2 < sc || p3 < sc) return true;
  return false;
}

__device__ __forceinline__ double eval_bispec_sym64(
    const LinearSpectrumView& spec, const BispecTriangle& t,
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

  const double P_q = exp(spec.eval(u));
  const double Pm1 = (m1 > 0.0) ? exp(spec.eval(0.5 * log(m1))) : 0.0;
  const double Pm2 = (m2 > 0.0) ? exp(spec.eval(0.5 * log(m2))) : 0.0;
  const double Pm3 = (m3 > 0.0) ? exp(spec.eval(0.5 * log(m3))) : 0.0;
  const double Pp1 = (p1 > 0.0) ? exp(spec.eval(0.5 * log(p1))) : 0.0;
  const double Pp2 = (p2 > 0.0) ? exp(spec.eval(0.5 * log(p2))) : 0.0;
  const double Pp3 = (p3 > 0.0) ? exp(spec.eval(0.5 * log(p3))) : 0.0;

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

// Note: rescale momenta by inv_k = 1 / k1 inside FP32 bispectrum so all k^2 are O(1)
// (avoids hitting the 1e-12 threshold in float when k ~ 0.05 -> k^2 ~ 2.5e-3, q ~ 1e-4!).
__device__ __forceinline__ float eval_bispec_sym32(
    const LinearSpectrumView32& spec32, const BispecTriangle& t,
    float u, float mu, float cphi, float L)
{
  const float inv_k = 1.0f / static_cast<float>(t.k1);
  const float inv_k2 = inv_k * inv_k;
  const float q = __expf(u);
  const float q_s = q * inv_k;
  const float q2 = q_s * q_s;
  const float st = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
  const float qx = q_s * st * cphi;
  const float qz = q_s * mu;

  const float k1_2 = 1.0f;
  const float k2x = static_cast<float>(t.k2x) * inv_k;
  const float k2z = static_cast<float>(t.k2z) * inv_k;
  const float k2_2 = static_cast<float>(t.k2_2) * inv_k2;
  const float k3_2 = static_cast<float>(t.k3_2) * inv_k2;
  const float k1dk2 = static_cast<float>(t.k1dk2) * inv_k2;
  const float k1dk3 = static_cast<float>(t.k1dk3) * inv_k2;
  const float k2dk3 = static_cast<float>(t.k2dk3) * inv_k2;

  const float d1 = qz;
  const float d2 = k2x * qx + k2z * qz;
  const float d3 = -d1 - d2;

  const float m1 = k1_2 + q2 - 2.0f * d1, p1 = k1_2 + q2 + 2.0f * d1;
  const float m2 = k2_2 + q2 - 2.0f * d2, p2 = k2_2 + q2 + 2.0f * d2;
  const float m3 = k3_2 + q2 - 2.0f * d3, p3 = k3_2 + q2 + 2.0f * d3;

  const float lnk1 = __logf(static_cast<float>(t.k1));
  const float P_q = __expf(spec32.eval(u));
  const float Pm1 = (m1 > 0.0f) ? __expf(spec32.eval(lnk1 + 0.5f * __logf(m1))) : 0.0f;
  const float Pm2 = (m2 > 0.0f) ? __expf(spec32.eval(lnk1 + 0.5f * __logf(m2))) : 0.0f;
  const float Pm3 = (m3 > 0.0f) ? __expf(spec32.eval(lnk1 + 0.5f * __logf(m3))) : 0.0f;
  const float Pp1 = (p1 > 0.0f) ? __expf(spec32.eval(lnk1 + 0.5f * __logf(p1))) : 0.0f;
  const float Pp2 = (p2 > 0.0f) ? __expf(spec32.eval(lnk1 + 0.5f * __logf(p2))) : 0.0f;
  const float Pp3 = (p3 > 0.0f) ? __expf(spec32.eval(lnk1 + 0.5f * __logf(p3))) : 0.0f;

  // Rescale P_i by 1 / P_scale so P_i * P_j stays well within float range even for huge P(k)
  const float pscale = 1.0f / fmaxf(1.0f, static_cast<float>(t.P1 + t.P2 + t.P3));
  const float P1s = static_cast<float>(t.P1) * pscale;
  const float P2s = static_cast<float>(t.P2) * pscale;
  const float P3s = static_cast<float>(t.P3) * pscale;
  const float pscale2 = pscale * pscale;

  float acc = eval_bispec_closed_t<float>(
      k1_2, k2_2, k3_2, k1dk2, k1dk3, k2dk3,
      static_cast<float>(t.P1P2) * pscale2,
      static_cast<float>(t.P1P3) * pscale2,
      static_cast<float>(t.P2P3) * pscale2,
      static_cast<float>(t.B321_c1) * pscale2,
      static_cast<float>(t.B321_c2) * pscale2,
      static_cast<float>(t.B321_c3) * pscale2,
      q2, d1, d2, d3);
  acc += eval_bispec_open_sign_t<float>(
      k1_2, k2_2, k3_2, k1dk2, k1dk3, k2dk3, P1s, P2s, P3s,
      q2,  d1,  d2,  d3, m1, m2, m3, p1, p2,
      Pm1 * pscale, Pm2 * pscale, Pm3 * pscale, Pp1 * pscale, Pp2 * pscale);
  acc += eval_bispec_open_sign_t<float>(
      k1_2, k2_2, k3_2, k1dk2, k1dk3, k2dk3, P1s, P2s, P3s,
      q2, -d1, -d2, -d3, p1, p2, p3, m1, m2,
      Pp1 * pscale, Pp2 * pscale, Pp3 * pscale, Pm1 * pscale, Pm2 * pscale);

  return (L / static_cast<float>(4.0 * M_PI * M_PI)) * (q * q * q) * P_q * (acc / pscale2);
}

// Batched 3D bispectrum QMC kernels: gridDim.y = NREP * n_active_tri
// Mode 0: pure FP64; Mode 1: fast FP32 (!hard); Mode 2: exact FP64 (hard + 1-in-32 MLMC diff)
template <int MODE>
__global__ void qmc_bispec_batch_kernel(
    LinearSpectrumView spec,
    LinearSpectrumView32 spec32,
    const BispecTriangle* __restrict__ tris,
    const ImportanceGrid<3>* __restrict__ grids,
    const int* __restrict__ active_ids,
    int n_active,
    double xl, double L,
    Lattice<3> lat,
    uint64_t i_start,
    uint64_t n_pts,
    int spp,
    double* __restrict__ d_sums,  // [n_active * NREP]
    double* __restrict__ d_cells, // [n_active * 3 * GRID_NCELLS] or nullptr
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

  // Cooperatively load the 1560-byte 3D grid into shared memory once per block (zero stack frame!)
  const double* src_g = reinterpret_cast<const double*>(&grids[tri_id]);
  double* dst_g = reinterpret_cast<double*>(&s_grid);
  for (int idx = tx; idx < 3 * (GRID_NCELLS + 1); idx += blockDim.x) {
    dst_g[idx] = src_g[idx];
  }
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
    const double cphi = cos(M_PI * x[2]);

    double val = 0.0;
    if constexpr (MODE == 0) {
      val = gjac * eval_bispec_sym64(spec, t, u, mu, cphi, L);
    } else {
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
      const bool hard = is_hard_bispec(t, q, q2, m1, m2, m3, p1, p2, p3);

      if constexpr (MODE == 1) {
        if (do_adapt || !hard) {
          const float vf = eval_bispec_sym32(spec32, t, static_cast<float>(u), static_cast<float>(mu), static_cast<float>(cphi), static_cast<float>(L));
          if (isfinite(vf)) val = gjac * static_cast<double>(vf);
        }
      } else { // MODE == 2: exact FP64 for hard + MLMC diff for 1-in-32 easy
        const bool is_corr = ((gidx & MLMC_MASK) == 0ULL);
        if (hard) {
          val = gjac * eval_bispec_sym64(spec, t, u, mu, cphi, L);
        } else if (is_corr) {
          const double v64 = gjac * eval_bispec_sym64(spec, t, u, mu, cphi, L);
          const float vf = eval_bispec_sym32(spec32, t, static_cast<float>(u), static_cast<float>(mu), static_cast<float>(cphi), static_cast<float>(L));
          const double v32 = isfinite(vf) ? (gjac * static_cast<double>(vf)) : 0.0;
          val = static_cast<double>(MLMC_STRIDE) * (v64 - v32);
        }
      }
    }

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

// -----------------------------------------------------------------------------
// Host Drivers: Multi-k Bucketing + Adaptive QMC + Active Retirement + MLMC
// -----------------------------------------------------------------------------

static inline bool gpu_is_slow_double(int gpu_id) {
  int ratio = 0;
  if (cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, gpu_id) == cudaSuccess) {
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
    int gpu_id, cudaStream_t stream,
    const LinearSpectrumView& spec64,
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

  // Active indices within this bucket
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
      bk.logk[a] = lk;
      bk.k3[a]   = k3;
      bk.k6[a]   = k3 * k3;
      bk.P_k[a]  = Pk_b[id];
      bk.adapt_w[a] = adapt_w_all ? (*adapt_w_all)[id] : (1.0 / std::max(Pk_b[id] * Pk_b[id], 1e-30));
      lk_min = std::min(lk_min, lk);
      lk_max = std::max(lk_max, lk);
    }
    bk.log_qmin   = log_qmin;
    bk.log_cutoff = log_cut;
    bk.lnr_lo     = log_qmin - lk_max;
    bk.lnr_hi     = log_cut  - lk_min;
    bk.L          = bk.lnr_hi - bk.lnr_lo;
    return bk;
  };

  // Allocate small reusable device + pinned host buffers
  double* d_sums = nullptr;
  double* d_cells = nullptr;
  unsigned int* d_hit = nullptr;
  double* h_sums = nullptr;
  double* h_cells = nullptr;
  unsigned int* h_hit = nullptr;

  const size_t sums_bytes  = static_cast<size_t>(NREP) * nk_all * sizeof(double);
  const size_t cells_bytes = static_cast<size_t>(is_2loop ? 5 : 2) * GRID_NCELLS * sizeof(double);
  cudaMalloc(&d_sums, sums_bytes);
  cudaMalloc(&d_cells, cells_bytes);
  cudaMalloc(&d_hit, nk_all * sizeof(unsigned int));
  cudaMallocHost(&h_sums, sums_bytes);
  cudaMallocHost(&h_cells, cells_bytes);
  cudaMallocHost(&h_hit, nk_all * sizeof(unsigned int));

  // Persistent per-replicate sums for ALL bucket modes (so we can retire converged modes cleanly!)
  std::vector<double> total_sums(static_cast<size_t>(NREP) * nk_all, 0.0);
  std::vector<double> cur_val(nk_all, 0.0), cur_err(nk_all, 0.0);
  std::vector<double> adapt_w(nk_all, 1.0);
  for (int i = 0; i < nk_all; i++) {
    adapt_w[i] = 1.0 / std::max(Pk_b[i] * Pk_b[i], 1e-30);
  }

  const uint64_t seed = 20261224ULL;

  if (!is_2loop) {
    // --- 2D (1-loop or quad) ---
    ImportanceGrid<2> grid = make_uniform_grid<2>();
    BatchKDesc bk = fill_desc(active, &adapt_w);

    // 3 lightweight adaptation rounds (4096 pts/rep = 65k total)
    const uint64_t n_adapt = 4096ULL;
    const int spp_a = 4;
    const dim3 blk(BLOCK_THREADS);
    const dim3 grd_a(static_cast<unsigned>((n_adapt + BLOCK_THREADS * spp_a - 1) / (BLOCK_THREADS * spp_a)), NREP);

    for (int ad = 0; ad < 3; ad++) {
      Lattice<2> lat = make_lattice<2>(seed, static_cast<uint64_t>(ad + 1));
      cudaMemsetAsync(d_sums, 0, sums_bytes, stream);
      cudaMemsetAsync(d_cells, 0, cells_bytes, stream);
      if (is_quad) {
        qmc_1loop_batch_kernel<true><<<grd_a, blk, 0, stream>>>(
            spec64, bk, lat, grid, 0ULL, n_adapt, spp_a, d_sums, nullptr, d_cells, true);
      } else {
        qmc_1loop_batch_kernel<false><<<grd_a, blk, 0, stream>>>(
            spec64, bk, lat, grid, 0ULL, n_adapt, spp_a, d_sums, nullptr, d_cells, true);
      }
      cudaMemcpyAsync(h_sums, d_sums, sums_bytes, cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(h_cells, d_cells, cells_bytes, cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int d = 0; d < 2; d++) refine_axis(grid.edge[d], h_cells + d * GRID_NCELLS);
      compute_rep_stats(h_sums, nk_all, nk_all, n_adapt, cur_val, cur_err);
      for (int i = 0; i < nk_all; i++) {
        const double allow = std::max(epsrel * std::abs(cur_val[i]), epsabs_b[i]);
        adapt_w[i] = 1.0 / std::max(allow * allow, 1e-60);
      }
      bk = fill_desc(active, &adapt_w);
    }

    // Measurement rounds on independent lattice (round = 0), continuing seamlessly!
    Lattice<2> lat0 = make_lattice<2>(seed, 0ULL);
    uint64_t done = 0;
    uint64_t goal = 4096ULL;
    const uint64_t max_per_rep = std::max<uint64_t>(static_cast<uint64_t>(n_calls) * 16ULL / NREP, 262144ULL);

    while (!active.empty() && done < max_per_rep) {
      const uint64_t n_new = goal - done;
      const int n_act = static_cast<int>(active.size());
      bk = fill_desc(active, nullptr);
      const int spp = (n_new >= 32768ULL) ? 16 : 4;
      const dim3 grd(static_cast<unsigned>((n_new + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), NREP);

      cudaMemsetAsync(d_sums, 0, static_cast<size_t>(NREP) * n_act * sizeof(double), stream);
      cudaMemsetAsync(d_hit, 0, n_act * sizeof(unsigned int), stream);
      if (is_quad) {
        qmc_1loop_batch_kernel<true><<<grd, blk, 0, stream>>>(
            spec64, bk, lat0, grid, done, n_new, spp, d_sums, d_hit, nullptr, false);
      } else {
        qmc_1loop_batch_kernel<false><<<grd, blk, 0, stream>>>(
            spec64, bk, lat0, grid, done, n_new, spp, d_sums, d_hit, nullptr, false);
      }
      cudaMemcpyAsync(h_sums, d_sums, static_cast<size_t>(NREP) * n_act * sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(h_hit, d_hit, n_act * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int a = 0; a < n_act; a++) {
        const int id = active[a];
        for (int r = 0; r < NREP; r++) {
          total_sums[r * nk_all + id] += h_sums[r * n_act + a];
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
        const bool ok = (err <= allow) && (err > 0.0 || h_hit[a] > 0u);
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
      const uint64_t mult = (max_excess > 8.0) ? 8ULL : ((max_excess > 4.0) ? 4ULL : 2ULL);
      goal = std::min(done * mult, max_per_rep);
    }
  } else {
    // --- 5D (2-loop) ---
    ImportanceGrid<5> grid = make_uniform_grid<5>();
    BatchKDesc bk = fill_desc(active, &adapt_w);

    // 4 lightweight adaptation rounds in exact FP64 (4096 pts/rep = 65k total, < 1ms/round!)
    // Exact FP64 adaptation prevents FP32 cancellation spikes at soft/UV corners from skewing the grid.
    const uint64_t n_adapt = 4096ULL;
    const int spp_a = 4;
    const dim3 blk(BLOCK_THREADS);
    const dim3 grd_a(static_cast<unsigned>((n_adapt + BLOCK_THREADS * spp_a - 1) / (BLOCK_THREADS * spp_a)), NREP);

    for (int ad = 0; ad < 4; ad++) {
      Lattice<5> lat = make_lattice<5>(seed, static_cast<uint64_t>(ad + 1));
      cudaMemsetAsync(d_sums, 0, sums_bytes, stream);
      cudaMemsetAsync(d_cells, 0, cells_bytes, stream);
      qmc_2loop_batch_fp64_kernel<<<grd_a, blk, 0, stream>>>(
          spec64, bk, lat, grid, 0ULL, n_adapt, spp_a, d_sums, nullptr, d_cells, true);
      cudaMemcpyAsync(h_sums, d_sums, sums_bytes, cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(h_cells, d_cells, cells_bytes, cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int d = 0; d < 5; d++) refine_axis(grid.edge[d], h_cells + d * GRID_NCELLS);
      compute_rep_stats(h_sums, nk_all, nk_all, n_adapt, cur_val, cur_err);
      for (int i = 0; i < nk_all; i++) {
        const double allow = std::max(epsrel * std::abs(cur_val[i]), epsabs_b[i]);
        adapt_w[i] = 1.0 / std::max(allow * allow, 1e-60);
      }
      bk = fill_desc(active, &adapt_w);
    }

    // Measurement rounds on independent lattice (round = 0)
    Lattice<5> lat0 = make_lattice<5>(seed, 0ULL);
    uint64_t done = 0;
    uint64_t goal = 8192ULL; // 131k samples in round 1 (multiple of MLMC_STRIDE = 32!)
    const uint64_t max_per_rep = std::max<uint64_t>(static_cast<uint64_t>(n_calls) * 16ULL / NREP, 262144ULL);

    while (!active.empty() && done < max_per_rep) {
      // Round goal up to multiple of MLMC_STRIDE so every round has exact 1/32 sublattice coverage
      if ((goal & MLMC_MASK) != 0ULL) goal = (goal + MLMC_STRIDE) & ~static_cast<uint64_t>(MLMC_MASK);
      if (goal > max_per_rep) goal = max_per_rep & ~static_cast<uint64_t>(MLMC_MASK);
      if (goal <= done) break;

      const uint64_t n_new = goal - done;
      const int n_act = static_cast<int>(active.size());
      bk = fill_desc(active, nullptr);
      const int spp = (n_new >= 65536ULL) ? 16 : 4;
      const dim3 grd(static_cast<unsigned>((n_new + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)), NREP);

      cudaMemsetAsync(d_sums, 0, static_cast<size_t>(NREP) * n_act * sizeof(double), stream);
      cudaMemsetAsync(d_hit, 0, n_act * sizeof(unsigned int), stream);

      if (slow_dbl) {
        // Two-kernel unbiased MLMC: fast FP32 + exact FP64 promotion & 1-in-32 control variate
        qmc_2loop_batch_fp32_kernel<<<grd, blk, 0, stream>>>(
            spec32, bk, lat0, grid, done, n_new, spp, d_sums, d_hit, nullptr, false);
        qmc_2loop_batch_mlmc_corr_kernel<<<grd, blk, 0, stream>>>(
            spec64, spec32, bk, lat0, grid, done, n_new, spp, d_sums, d_hit);
      } else {
        qmc_2loop_batch_fp64_kernel<<<grd, blk, 0, stream>>>(
            spec64, bk, lat0, grid, done, n_new, spp, d_sums, d_hit, nullptr, false);
      }

      cudaMemcpyAsync(h_sums, d_sums, static_cast<size_t>(NREP) * n_act * sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(h_hit, d_hit, n_act * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      for (int a = 0; a < n_act; a++) {
        const int id = active[a];
        for (int r = 0; r < NREP; r++) {
          total_sums[r * nk_all + id] += h_sums[r * n_act + a];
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
        const bool ok = (err <= allow) && (err > 0.0 || h_hit[a] > 0u);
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
      const uint64_t mult = (max_excess > 8.0) ? 8ULL : ((max_excess > 4.0) ? 4ULL : 2ULL);
      goal = std::min(done * mult, max_per_rep);
    }
  }

  cudaFree(d_sums);
  cudaFree(d_cells);
  cudaFree(d_hit);
  cudaFreeHost(h_sums);
  cudaFreeHost(h_cells);
  cudaFreeHost(h_hit);
}

// Top-level batched p_mm driver: sorts k into tight ratio buckets (<= 4x, <= MAX_BATCH_K),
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

  // Build host spectrum for P_L(k) + packed FP64 & FP32 tables
  const double step = (h_logk[size - 1] - h_logk[0]) / (size - 1);
  const double inv_dk = 1.0 / step;
  const double logk0 = h_logk[0];
  std::vector<double2> ps64(size);
  std::vector<float2>  ps32(size);
  for (int i = 0; i < size - 1; i++) {
    const double slp = (h_logp[i + 1] - h_logp[i]) * inv_dk;
    ps64[i] = make_double2(h_logp[i], slp);
    ps32[i] = make_float2(static_cast<float>(h_logp[i]), static_cast<float>(slp));
  }
  ps64[size - 1] = make_double2(h_logp[size - 1], (size >= 2) ? ps64[size - 2].y : 0.0);
  ps32[size - 1] = make_float2(static_cast<float>(h_logp[size - 1]), (size >= 2) ? ps32[size - 2].y : 0.0f);

  auto eval_host_P = [&](double lk) -> double {
    const double rel = lk - logk0;
    int idx = static_cast<int>(floor(rel * inv_dk));
    idx = std::max(0, std::min(idx, size - 2));
    return exp(fma(rel - static_cast<double>(idx) * step, ps64[idx].y, ps64[idx].x));
  };

  // Sort indices by logk_eval and group into tight buckets (max ratio <= 4.0 -> delta_logk <= ln(4))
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
  num_gpus = std::max(1, num_gpus);

  // Allocate read-only ps64 & ps32 once per GPU
  std::vector<double2*> d_ps64(num_gpus, nullptr);
  std::vector<float2*>  d_ps32(num_gpus, nullptr);
  for (int g = 0; g < num_gpus; g++) {
    cudaSetDevice(g);
    cudaMalloc(&d_ps64[g], size * sizeof(double2));
    cudaMalloc(&d_ps32[g], size * sizeof(float2));
    cudaMemcpy(d_ps64[g], ps64.data(), size * sizeof(double2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps32[g], ps32.data(), size * sizeof(float2), cudaMemcpyHostToDevice);
  }

  const int n_buckets = static_cast<int>(buckets.size());
  const int n_workers = std::min(n_buckets, num_gpus * 2);
  const bool print_chi2 = (print_results >= 2);

  #pragma omp parallel num_threads(n_workers)
  {
    const int tid = omp_get_thread_num();
    const int gpu_id = tid % num_gpus;
    cudaSetDevice(gpu_id);

    LinearSpectrumView sv64{d_ps64[gpu_id], logk0, step, inv_dk, size - 2};
    LinearSpectrumView32 sv32{d_ps32[gpu_id], static_cast<float>(logk0), static_cast<float>(step), static_cast<float>(inv_dk), size - 2};

    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    #pragma omp for schedule(dynamic)
    for (int bi = 0; bi < n_buckets; bi++) {
      std::vector<double> res_b;
      run_pmm_bucket(gpu_id, stream, sv64, sv32,
                     buckets[bi].logk, buckets[bi].Pk, buckets[bi].epsabs_v,
                     lambda, term, epsrel, n_calls, print_chi2, res_b);
      for (size_t j = 0; j < buckets[bi].orig_idx.size(); j++) {
        results[buckets[bi].orig_idx[j]] = res_b[j];
      }
    }

    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
  }

  for (int g = 0; g < num_gpus; g++) {
    cudaSetDevice(g);
    cudaFree(d_ps64[g]);
    cudaFree(d_ps32[g]);
  }
}

// Top-level batched 1-loop bispectrum QMC driver: runs all triangles concurrently!
static inline void run_bispec_1loop_batched(
    const double* h_logk, const double* h_logp, int size,
    const double* h_k1, const double* h_k2, const double* h_th, int n_tri,
    double lambda, double epsrel, double epsabs, bool epsabs_scale,
    int print_results, int n_calls,
    std::vector<double>& results)
{
  results.assign(n_tri, 0.0);
  if (n_tri <= 0) return;

  const double step = (h_logk[size - 1] - h_logk[0]) / (size - 1);
  const double inv_dk = 1.0 / step;
  const double logk0 = h_logk[0];
  std::vector<double2> ps64(size);
  std::vector<float2>  ps32(size);
  for (int i = 0; i < size - 1; i++) {
    const double slp = (h_logp[i + 1] - h_logp[i]) * inv_dk;
    ps64[i] = make_double2(h_logp[i], slp);
    ps32[i] = make_float2(static_cast<float>(h_logp[i]), static_cast<float>(slp));
  }
  ps64[size - 1] = make_double2(h_logp[size - 1], (size >= 2) ? ps64[size - 2].y : 0.0);
  ps32[size - 1] = make_float2(static_cast<float>(h_logp[size - 1]), (size >= 2) ? ps32[size - 2].y : 0.0f);

  LinearSpectrumView host_sv{ps64.data(), logk0, step, inv_dk, size - 2};
  std::vector<BispecTriangle> tris(n_tri);
  std::vector<double> epsabs_v(n_tri);
  for (int i = 0; i < n_tri; i++) {
    tris[i] = make_bispec_triangle(host_sv, h_k1[i], h_k2[i], h_th[i]);
    const double b0 = 2.0 * (tris[i].F2_23 * tris[i].P2P3 + tris[i].F2_13 * tris[i].P1P3 + tris[i].F2_12 * tris[i].P1P2);
    epsabs_v[i] = epsabs_scale ? (epsabs * std::abs(b0)) : epsabs;
  }

  const int gpu_id = 0;
  cudaSetDevice(gpu_id);
  const bool slow_dbl = gpu_is_slow_double(gpu_id);

  double2* d_ps64 = nullptr;
  float2*  d_ps32 = nullptr;
  BispecTriangle* d_tris = nullptr;
  ImportanceGrid<3>* d_grids = nullptr;
  int* d_active = nullptr;
  double* d_sums = nullptr;
  double* d_cells = nullptr;
  double* h_sums = nullptr;
  double* h_cells = nullptr;

  const size_t sums_bytes  = static_cast<size_t>(n_tri) * NREP * sizeof(double);
  const size_t cells_bytes = static_cast<size_t>(n_tri) * 3 * GRID_NCELLS * sizeof(double);

  cudaMalloc(&d_ps64, size * sizeof(double2));
  cudaMalloc(&d_ps32, size * sizeof(float2));
  cudaMalloc(&d_tris, n_tri * sizeof(BispecTriangle));
  cudaMalloc(&d_grids, n_tri * sizeof(ImportanceGrid<3>));
  cudaMalloc(&d_active, n_tri * sizeof(int));
  cudaMalloc(&d_sums, sums_bytes);
  cudaMalloc(&d_cells, cells_bytes);
  cudaMallocHost(&h_sums, sums_bytes);
  cudaMallocHost(&h_cells, cells_bytes);

  cudaMemcpy(d_ps64, ps64.data(), size * sizeof(double2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ps32, ps32.data(), size * sizeof(float2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_tris, tris.data(), n_tri * sizeof(BispecTriangle), cudaMemcpyHostToDevice);

  LinearSpectrumView sv64{d_ps64, logk0, step, inv_dk, size - 2};
  LinearSpectrumView32 sv32{d_ps32, static_cast<float>(logk0), static_cast<float>(step), static_cast<float>(inv_dk), size - 2};

  std::vector<ImportanceGrid<3>> grids(n_tri, make_uniform_grid<3>());
  std::vector<int> active(n_tri);
  for (int i = 0; i < n_tri; i++) active[i] = i;

  const double xl = cudeft_const::LOG_QMIN;
  const double L  = log(lambda) - xl;
  const uint64_t seed = 20261225ULL;
  const dim3 blk(BLOCK_THREADS);

  cudaStream_t stream;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

  // 4 lightweight adaptation rounds across all triangles simultaneously
  const uint64_t n_adapt = 4096ULL;
  const int spp_a = 4;
  cudaMemcpyAsync(d_active, active.data(), n_tri * sizeof(int), cudaMemcpyHostToDevice, stream);

  for (int ad = 0; ad < 4; ad++) {
    Lattice<3> lat = make_lattice<3>(seed, static_cast<uint64_t>(ad + 1));
    cudaMemcpyAsync(d_grids, grids.data(), n_tri * sizeof(ImportanceGrid<3>), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(d_sums, 0, sums_bytes, stream);
    cudaMemsetAsync(d_cells, 0, cells_bytes, stream);

    const dim3 grd(static_cast<unsigned>((n_adapt + BLOCK_THREADS * spp_a - 1) / (BLOCK_THREADS * spp_a)),
                   static_cast<unsigned>(n_tri * NREP));
    // Exact FP64 adaptation prevents FP32 cancellation spikes at soft/collinear corners
    qmc_bispec_batch_kernel<0><<<grd, blk, 0, stream>>>(
        sv64, sv32, d_tris, d_grids, d_active, n_tri, xl, L, lat, 0ULL, n_adapt, spp_a, d_sums, d_cells, true);
    cudaMemcpyAsync(h_cells, d_cells, cells_bytes, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    for (int i = 0; i < n_tri; i++) {
      const double* ci = h_cells + i * (3 * GRID_NCELLS);
      for (int d = 0; d < 3; d++) refine_axis(grids[i].edge[d], ci + d * GRID_NCELLS);
    }
  }
  cudaMemcpyAsync(d_grids, grids.data(), n_tri * sizeof(ImportanceGrid<3>), cudaMemcpyHostToDevice, stream);

  // Measurement rounds on independent lattice (round = 0) with per-triangle retirement
  std::vector<double> total_sums(static_cast<size_t>(n_tri) * NREP, 0.0);
  Lattice<3> lat0 = make_lattice<3>(seed, 0ULL);
  uint64_t done = 0;
  uint64_t goal = 4096ULL;
  const uint64_t max_per_rep = std::max<uint64_t>(static_cast<uint64_t>(n_calls) * 64ULL / NREP, 2097152ULL);

  while (!active.empty() && done < max_per_rep) {
    if ((goal & MLMC_MASK) != 0ULL) goal = (goal + MLMC_STRIDE) & ~static_cast<uint64_t>(MLMC_MASK);
    if (goal > max_per_rep) goal = max_per_rep & ~static_cast<uint64_t>(MLMC_MASK);
    if (goal <= done) break;

    const uint64_t n_new = goal - done;
    const int n_act = static_cast<int>(active.size());
    const int spp = (n_new >= 65536ULL) ? 16 : 4;
    const dim3 grd(static_cast<unsigned>((n_new + BLOCK_THREADS * spp - 1) / (BLOCK_THREADS * spp)),
                   static_cast<unsigned>(n_act * NREP));

    cudaMemcpyAsync(d_active, active.data(), n_act * sizeof(int), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(d_sums, 0, static_cast<size_t>(n_act) * NREP * sizeof(double), stream);

    if (slow_dbl) {
      qmc_bispec_batch_kernel<1><<<grd, blk, 0, stream>>>(
          sv64, sv32, d_tris, d_grids, d_active, n_act, xl, L, lat0, done, n_new, spp, d_sums, nullptr, false);
      qmc_bispec_batch_kernel<2><<<grd, blk, 0, stream>>>(
          sv64, sv32, d_tris, d_grids, d_active, n_act, xl, L, lat0, done, n_new, spp, d_sums, nullptr, false);
    } else {
      qmc_bispec_batch_kernel<0><<<grd, blk, 0, stream>>>(
          sv64, sv32, d_tris, d_grids, d_active, n_act, xl, L, lat0, done, n_new, spp, d_sums, nullptr, false);
    }
    cudaMemcpyAsync(h_sums, d_sums, static_cast<size_t>(n_act) * NREP * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    for (int a = 0; a < n_act; a++) {
      const int id = active[a];
      for (int r = 0; r < NREP; r++) {
        total_sums[id * NREP + r] += h_sums[a * NREP + r];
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
      results[id] = val;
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
    const uint64_t mult = (max_excess > 8.0) ? 8ULL : ((max_excess > 4.0) ? 4ULL : 2ULL);
    goal = std::min(done * mult, max_per_rep);
  }

  cudaStreamSynchronize(stream);
  cudaStreamDestroy(stream);
  cudaFree(d_ps64);
  cudaFree(d_ps32);
  cudaFree(d_tris);
  cudaFree(d_grids);
  cudaFree(d_active);
  cudaFree(d_sums);
  cudaFree(d_cells);
  cudaFreeHost(h_sums);
  cudaFreeHost(h_cells);
}

} // namespace cudeft_qmc
