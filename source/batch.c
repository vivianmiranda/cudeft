/* ---------------------------------------------------------------------------
 * batch.c: pure C99 + OpenMP numerical engine of cudeft
 *
 * Mirrors bias_2L/source/batch.c:
 *   - Multi-k scale-invariant bucketing (ratio <= 4x, <= 64 modes/bucket)
 *   - 16-replicate generalized golden-ratio R_d Kronecker lattice QMC
 *   - 64-cell damped VEGAS importance grid adaptation (Lepage alpha = 1.5)
 *   - Exact 8-FMA Horner P(k) lookup (< 3e-15 error)
 *   - Smooth mu_m remap + exact antithetic pairing for 1-loop and quad
 *   - Symmetric folded-square (min/max) radial map for 2-loop
 *   - Exact 4x angular symmetry for 1-loop bispectrum
 *   - Dispatches to source/cuda/cuda_batch.cu via batch_gpu.h when GPU enabled
 * --------------------------------------------------------------------------- */

#include "batch.h"
#include "batch_gpu.h"
#include "spt_fast.h"
#include "log.c/src/log.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define CUDEFT_NREP        16
#define CUDEFT_GRID_NCELLS 64
#define CUDEFT_MAX_BATCH_K 64

static const uint64_t ALPHA_2D[2] = {
  0xC13FA9A902A6328FULL, 0x91E10DA5C79E7B1DULL
};
static const uint64_t ALPHA_3D[3] = {
  0xD1B54A32D192ED03ULL, 0xABC98388FB8FAC03ULL, 0x8CB92BA72F3D8DD7ULL
};
static const uint64_t ALPHA_5D[5] = {
  0xE19B01AA9D42C633ULL, 0xC6D1D6C8ED0C9631ULL, 0xAF36D01EF7518DBBULL,
  0x9A69443F36F710E7ULL, 0x881403B9339BD42DULL
};

static inline uint64_t splitmix64(uint64_t *state)
{
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

typedef struct {
  int ndim;
  uint64_t alpha[5];
  uint64_t shift[CUDEFT_NREP][5];
} cudeft_lattice;

typedef struct {
  double edge[5][CUDEFT_GRID_NCELLS + 1];
} cudeft_grid;

static void make_lattice(cudeft_lattice *lat, int ndim, uint64_t seed, uint64_t round)
{
  lat->ndim = ndim;
  for (int d = 0; d < ndim; d++) {
    if (ndim == 2)      lat->alpha[d] = ALPHA_2D[d];
    else if (ndim == 3) lat->alpha[d] = ALPHA_3D[d];
    else                lat->alpha[d] = ALPHA_5D[d];
  }
  uint64_t st = seed * 0xD1342543DE82EF95ULL + round;
  for (int r = 0; r < CUDEFT_NREP; r++) {
    for (int d = 0; d < ndim; d++) {
      lat->shift[r][d] = splitmix64(&st);
    }
  }
}

static void make_uniform_grid(cudeft_grid *g, int ndim)
{
  for (int d = 0; d < ndim; d++) {
    for (int c = 0; c <= CUDEFT_GRID_NCELLS; c++) {
      g->edge[d][c] = (double)c / (double)CUDEFT_GRID_NCELLS;
    }
  }
}

static void refine_axis(double edge[CUDEFT_GRID_NCELLS + 1],
                        const double cells[CUDEFT_GRID_NCELLS])
{
  double smooth[CUDEFT_GRID_NCELLS];
  smooth[0] = 0.5 * (cells[0] + cells[1]);
  for (int i = 1; i < CUDEFT_GRID_NCELLS - 1; i++) {
    smooth[i] = (cells[i - 1] + cells[i] + cells[i + 1]) * (1.0 / 3.0);
  }
  smooth[CUDEFT_GRID_NCELLS - 1] =
      0.5 * (cells[CUDEFT_GRID_NCELLS - 2] + cells[CUDEFT_GRID_NCELLS - 1]);

  double total = 0.0;
  for (int i = 0; i < CUDEFT_GRID_NCELLS; i++) total += smooth[i];
  if (!(total > 0.0)) return;

  double r[CUDEFT_GRID_NCELLS];
  double r_sum = 0.0;
  const double inv_tot = 1.0 / total;
  for (int i = 0; i < CUDEFT_GRID_NCELLS; i++) {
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

  const double rc = r_sum / (double)CUDEFT_GRID_NCELLS;
  double new_edge[CUDEFT_GRID_NCELLS + 1];
  new_edge[0] = 0.0;
  new_edge[CUDEFT_GRID_NCELLS] = 1.0;

  int k = 0;
  double dr = 0.0;
  for (int i = 1; i < CUDEFT_GRID_NCELLS; i++) {
    while (rc > dr && k < CUDEFT_GRID_NCELLS) dr += r[k++];
    const double xo = edge[k - 1];
    const double xn = edge[k];
    dr -= rc;
    new_edge[i] = xn - (xn - xo) * (dr / r[k - 1]);
  }
  for (int i = 1; i < CUDEFT_GRID_NCELLS; i++) {
    if (new_edge[i] > new_edge[i - 1] && new_edge[i] < 1.0) {
      edge[i] = new_edge[i];
    }
  }
}

/* Exact-FP64 P(k) lookup via 8-FMA Horner polynomial (< 3e-15 error for |u| <= 0.10) */
static inline double eval_P_fast(const cudeft_spectrum *spec, double logk)
{
  const double rel = logk - spec->logk0;
  int idx = (int)floor(rel * spec->inv_dk);
  if (idx < 0) idx = 0;
  if (idx > spec->max_idx) idx = spec->max_idx;
  const double u = (rel - (double)idx * spec->dk) * spec->slope[idx];
  if (fabs(u) <= 0.10) {
    double e = fma(u, 1.0 / 40320.0, 1.0 / 5040.0);
    e = fma(u, e, 1.0 / 720.0);
    e = fma(u, e, 1.0 / 120.0);
    e = fma(u, e, 1.0 / 24.0);
    e = fma(u, e, 1.0 / 6.0);
    e = fma(u, e, 0.5);
    e = fma(u, e, 1.0);
    e = fma(u, e, 1.0);
    return spec->p_val[idx] * e;
  }
  return spec->p_val[idx] * exp(u);
}

static inline void map_lattice_point(
    const cudeft_lattice *lat, const cudeft_grid *grid, int ndim,
    int r, uint64_t idx, double *x, int *cell, double *grid_jac)
{
  double gj = 1.0;
  for (int d = 0; d < ndim; d++) {
    const uint64_t pos = lat->shift[r][d] + idx * lat->alpha[d];
    const double u = ((double)(pos >> 12) + 0.5) * (1.0 / 4503599627370496.0);
    const double s = u * (double)CUDEFT_GRID_NCELLS;
    int c = (int)s;
    if (c >= CUDEFT_GRID_NCELLS) c = CUDEFT_GRID_NCELLS - 1;
    const double e0 = grid->edge[d][c];
    const double width = grid->edge[d][c + 1] - e0;
    x[d] = fma(s - (double)c, width, e0);
    cell[d] = c;
    gj *= width * (double)CUDEFT_GRID_NCELLS;
  }
  *grid_jac = gj;
}

typedef struct {
  int nk;
  double logk[CUDEFT_MAX_BATCH_K];
  double k3[CUDEFT_MAX_BATCH_K];
  double k6[CUDEFT_MAX_BATCH_K];
  double P_k[CUDEFT_MAX_BATCH_K];
  double adapt_w[CUDEFT_MAX_BATCH_K];
  double lnr_lo;
  double lnr_hi;
  double L;
  double log_qmin;
  double log_cutoff;
} batch_k_desc;

typedef struct {
  double k_closed;
  double k4[4];
  double ln_s4[4];
  double k3[4];
  double ln_s3[4];
  uint8_t mask4;
  uint8_t mask3;
} loop2_kernels;

static inline void eval_2loop_kernels_dimless(
    double r1, double r2, double A, double B, double C, loop2_kernels *out)
{
  const double R1 = r1 * r1;
  const double R2 = r2 * r2;
  double f3_1 = 0.0, f3_2 = 0.0;
  const double f5 = cudeft_f5_closed_from_dots(1.0, R1, R2, A, B, C, &f3_1, &f3_2);
  out->k_closed = 60.0 * f5 + 18.0 * f3_1 * f3_2;
  out->mask4 = 0;
  out->mask3 = 0;

  const double dm1 = 1.0 - 2.0 * A;
  if (dm1 > 0.0) {
    const double s2 = dm1 + R1;
    double f2 = 0.0;
    const double f4 = cudeft_f4_pair_from_dots(R1, s2, R2, A - R1, C, B - C, &f2);
    out->k4[0] = 24.0 * f2 * f4;
    out->ln_s4[0] = 0.5 * log(s2);
    out->mask4 |= 1u;
  }
  const double dp1 = 1.0 + 2.0 * A;
  if (dp1 > 0.0) {
    const double s2 = dp1 + R1;
    double f2 = 0.0;
    const double f4 = cudeft_f4_pair_from_dots(R1, s2, R2, -A - R1, -C, B + C, &f2);
    out->k4[1] = 24.0 * f2 * f4;
    out->ln_s4[1] = 0.5 * log(s2);
    out->mask4 |= 2u;
  }
  const double dm2 = 1.0 - 2.0 * B;
  if (dm2 > 0.0) {
    const double s2 = dm2 + R2;
    double f2 = 0.0;
    const double f4 = cudeft_f4_pair_from_dots(R2, s2, R1, B - R2, C, A - C, &f2);
    out->k4[2] = 24.0 * f2 * f4;
    out->ln_s4[2] = 0.5 * log(s2);
    out->mask4 |= 4u;
  }
  const double dp2 = 1.0 + 2.0 * B;
  if (dp2 > 0.0) {
    const double s2 = dp2 + R2;
    double f2 = 0.0;
    const double f4 = cudeft_f4_pair_from_dots(R2, s2, R1, -B - R2, -C, A + C, &f2);
    out->k4[3] = 24.0 * f2 * f4;
    out->ln_s4[3] = 0.5 * log(s2);
    out->mask4 |= 8u;
  }

  const double base = 1.0 + R1;
  const double d_mm = base - 2.0 * A - 2.0 * B + 2.0 * C;
  if (d_mm > 0.0) {
    const double cc = d_mm + R2;
    const double f3 = cudeft_f3_from_dots(R1, R2, cc,  C,  A - R1 - C,  B - C - R2);
    out->k3[0] = 9.0 * f3 * f3;
    out->ln_s3[0] = 0.5 * log(cc);
    out->mask3 |= 1u;
  }
  const double d_pm = base + 2.0 * A - 2.0 * B - 2.0 * C;
  if (d_pm > 0.0) {
    const double cc = d_pm + R2;
    const double f3 = cudeft_f3_from_dots(R1, R2, cc, -C, -A - R1 + C,  B + C - R2);
    out->k3[1] = 9.0 * f3 * f3;
    out->ln_s3[1] = 0.5 * log(cc);
    out->mask3 |= 2u;
  }
  const double d_mp = base - 2.0 * A + 2.0 * B - 2.0 * C;
  if (d_mp > 0.0) {
    const double cc = d_mp + R2;
    const double f3 = cudeft_f3_from_dots(R1, R2, cc, -C,  A - R1 + C, -B + C - R2);
    out->k3[2] = 9.0 * f3 * f3;
    out->ln_s3[2] = 0.5 * log(cc);
    out->mask3 |= 4u;
  }
  const double d_pp = base + 2.0 * A + 2.0 * B + 2.0 * C;
  if (d_pp > 0.0) {
    const double cc = d_pp + R2;
    const double f3 = cudeft_f3_from_dots(R1, R2, cc,  C, -A - R1 - C, -B - C - R2);
    out->k3[3] = 9.0 * f3 * f3;
    out->ln_s3[3] = 0.5 * log(cc);
    out->mask3 |= 8u;
  }
}

static inline void eval_1loop_mu_point(
    int is_quad, double rv, double r2, double mu,
    double *k_f3, double *k_m, double *k_p,
    double *ln_sm, double *ln_sp)
{
  const double rd_p = rv * mu;
  const double sp2 = 1.0 + 2.0 * rd_p + r2;
  *ln_sp = 0.5 * log(sp2);
  const double f2p = cudeft_f2_from_dots(sp2, r2, -rd_p - r2);
  *k_p = is_quad ? (2.0 * f2p) : (2.0 * f2p * f2p);

  const double mu_max = (rv > 0.5) ? (0.5 / rv) : 1.0;
  const double mu_m = mu * mu_max;
  const double rd_m = rv * mu_m;
  const double sm2 = (1.0 - 2.0 * rd_m) + r2;
  *ln_sm = 0.5 * log(sm2);
  const double f2m = cudeft_f2_from_dots(sm2, r2, rd_m - r2);
  *k_m = mu_max * (is_quad ? (2.0 * f2m) : (2.0 * f2m * f2m));

  *k_f3 = is_quad ? 0.0 : (6.0 * cudeft_f3_closed_from_dots(1.0, r2, rd_p));
}

static void eval_1loop_batch_cpu(
    int is_quad,
    const cudeft_spectrum *spec,
    const batch_k_desc *bk,
    const cudeft_grid *grid,
    const cudeft_lattice *lat,
    uint64_t i_start, uint64_t n_pts,
    double *sums_out, unsigned int *hit_out, double *cells_out, int do_adapt)
{
  const int nk = bk->nk;
  memset(sums_out, 0, (size_t)(CUDEFT_NREP * nk) * sizeof(double));
  if (hit_out) memset(hit_out, 0, (size_t)nk * sizeof(unsigned int));
  if (do_adapt && cells_out) memset(cells_out, 0, (size_t)(2 * CUDEFT_GRID_NCELLS) * sizeof(double));

  const double half_pref_1l = 0.5 / (2.0 * CUDEFT_PI * CUDEFT_PI);
  const int64_t total = (int64_t)CUDEFT_NREP * (int64_t)n_pts;

  #pragma omp parallel
  {
    double loc_sums[CUDEFT_NREP * CUDEFT_MAX_BATCH_K];
    unsigned int loc_hit[CUDEFT_MAX_BATCH_K];
    double loc_cells[2 * CUDEFT_GRID_NCELLS];
    memset(loc_sums, 0, (size_t)(CUDEFT_NREP * nk) * sizeof(double));
    memset(loc_hit, 0, (size_t)nk * sizeof(unsigned int));
    if (do_adapt) memset(loc_cells, 0, sizeof(loc_cells));

    #pragma omp for schedule(static)
    for (int64_t flat = 0; flat < total; flat++) {
      const int r = (int)(flat / (int64_t)n_pts);
      const uint64_t off = (uint64_t)(flat % (int64_t)n_pts);
      const uint64_t gidx = i_start + off;

      const uint64_t pos0 = lat->shift[r][0] + gidx * lat->alpha[0];
      const double u0 = ((double)(pos0 >> 12) + 0.5) * (1.0 / 4503599627370496.0);
      const double s0 = u0 * (double)CUDEFT_GRID_NCELLS;
      int c0 = (int)s0;
      if (c0 >= CUDEFT_GRID_NCELLS) c0 = CUDEFT_GRID_NCELLS - 1;
      const double e0_0 = grid->edge[0][c0];
      const double w0 = grid->edge[0][c0 + 1] - e0_0;
      const double x0 = fma(s0 - (double)c0, w0, e0_0);

      const uint64_t pos1 = lat->shift[r][1] + gidx * lat->alpha[1];
      const double u1a = ((double)(pos1 >> 12) + 0.5) * (1.0 / 4503599627370496.0);
      const double s1a = u1a * (double)CUDEFT_GRID_NCELLS;
      int c1a = (int)s1a;
      if (c1a >= CUDEFT_GRID_NCELLS) c1a = CUDEFT_GRID_NCELLS - 1;
      const double e1a = grid->edge[1][c1a];
      const double w1a = grid->edge[1][c1a + 1] - e1a;
      const double mu_a = fma(s1a - (double)c1a, w1a, e1a);

      const double u1b = 1.0 - u1a;
      const double s1b = u1b * (double)CUDEFT_GRID_NCELLS;
      int c1b = (int)s1b;
      if (c1b >= CUDEFT_GRID_NCELLS) c1b = CUDEFT_GRID_NCELLS - 1;
      const double e1b = grid->edge[1][c1b];
      const double w1b = grid->edge[1][c1b + 1] - e1b;
      const double mu_b = fma(s1b - (double)c1b, w1b, e1b);

      const double lnr = fma(bk->L, x0, bk->lnr_lo);
      const double rv = exp(lnr);
      const double r2 = rv * rv;

      double kf3_a, km_a, kp_a, lsm_a, lsp_a;
      double kf3_b, km_b, kp_b, lsm_b, lsp_b;
      eval_1loop_mu_point(is_quad, rv, r2, mu_a, &kf3_a, &km_a, &kp_a, &lsm_a, &lsp_a);
      const double j1a = w1a * (double)CUDEFT_GRID_NCELLS;
      kf3_a *= j1a; km_a *= j1a; kp_a *= j1a;

      eval_1loop_mu_point(is_quad, rv, r2, mu_b, &kf3_b, &km_b, &kp_b, &lsm_b, &lsp_b);
      const double j1b = w1b * (double)CUDEFT_GRID_NCELLS;
      kf3_b *= j1b; km_b *= j1b; kp_b *= j1b;

      const double jac_r = half_pref_1l * bk->L * (w0 * (double)CUDEFT_GRID_NCELLS) * (r2 * rv);

      double adapt_e = 0.0;
      double *rsum = loc_sums + r * nk;
      for (int ak = 0; ak < nk; ak++) {
        const double lk = bk->logk[ak];
        const double lnq = lk + lnr;
        if (lnq >= bk->log_qmin && lnq <= bk->log_cutoff) {
          const double P_q = eval_P_fast(spec, lnq);
          double inner = is_quad ? 0.0 : ((kf3_a + kf3_b) * bk->P_k[ak]);
          inner += km_a * eval_P_fast(spec, lk + lsm_a) + kp_a * eval_P_fast(spec, lk + lsp_a);
          inner += km_b * eval_P_fast(spec, lk + lsm_b) + kp_b * eval_P_fast(spec, lk + lsp_b);
          const double val = jac_r * bk->k3[ak] * P_q * inner;
          rsum[ak] += val;
          if (r == 0 && val != 0.0) loc_hit[ak]++;
          if (do_adapt) adapt_e += val * val * bk->adapt_w[ak];
        }
      }
      if (do_adapt && adapt_e > 0.0) {
        loc_cells[c0] += adapt_e;
        loc_cells[CUDEFT_GRID_NCELLS + c1a] += adapt_e;
      }
    }

    #pragma omp critical
    {
      for (int i = 0; i < CUDEFT_NREP * nk; i++) sums_out[i] += loc_sums[i];
      if (hit_out) {
        for (int ak = 0; ak < nk; ak++) hit_out[ak] += loc_hit[ak];
      }
      if (do_adapt && cells_out) {
        for (int i = 0; i < 2 * CUDEFT_GRID_NCELLS; i++) cells_out[i] += loc_cells[i];
      }
    }
  }
}

static void eval_2loop_batch_cpu(
    const cudeft_spectrum *spec,
    const batch_k_desc *bk,
    const cudeft_grid *grid,
    const cudeft_lattice *lat,
    uint64_t i_start, uint64_t n_pts,
    double *sums_out, unsigned int *hit_out, double *cells_out, int do_adapt)
{
  const int nk = bk->nk;
  memset(sums_out, 0, (size_t)(CUDEFT_NREP * nk) * sizeof(double));
  if (hit_out) memset(hit_out, 0, (size_t)nk * sizeof(unsigned int));
  if (do_adapt && cells_out) memset(cells_out, 0, (size_t)(5 * CUDEFT_GRID_NCELLS) * sizeof(double));

  const double pref_2l_half = 0.5 / (4.0 * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI * CUDEFT_PI);
  const int64_t total = (int64_t)CUDEFT_NREP * (int64_t)n_pts;

  #pragma omp parallel
  {
    double loc_sums[CUDEFT_NREP * CUDEFT_MAX_BATCH_K];
    unsigned int loc_hit[CUDEFT_MAX_BATCH_K];
    double loc_cells[5 * CUDEFT_GRID_NCELLS];
    memset(loc_sums, 0, (size_t)(CUDEFT_NREP * nk) * sizeof(double));
    memset(loc_hit, 0, (size_t)nk * sizeof(unsigned int));
    if (do_adapt) memset(loc_cells, 0, sizeof(loc_cells));

    #pragma omp for schedule(static)
    for (int64_t flat = 0; flat < total; flat++) {
      const int r = (int)(flat / (int64_t)n_pts);
      const uint64_t off = (uint64_t)(flat % (int64_t)n_pts);

      double x[5], gjac;
      int cell[5];
      map_lattice_point(lat, grid, 5, r, i_start + off, x, cell, &gjac);
      const double ua = fma(bk->L, x[0], bk->lnr_lo);
      const double ub = fma(bk->L, x[1], bk->lnr_lo);
      const double lnr1 = (ua < ub) ? ua : ub;
      const double lnr2 = (ua < ub) ? ub : ua;
      if (bk->logk[nk - 1] + lnr1 < bk->log_qmin || bk->logk[0] + lnr2 > bk->log_cutoff) {
        continue;
      }

      const double mu1 = x[2];
      const double mu2 = fma(2.0, x[3], -1.0);
      const double cphi = cos(CUDEFT_PI * x[4]);
      const double s1sq = 1.0 - mu1 * mu1;
      const double s2sq = 1.0 - mu2 * mu2;
      const double s1 = sqrt(s1sq > 0.0 ? s1sq : 0.0);
      const double s2 = sqrt(s2sq > 0.0 ? s2sq : 0.0);
      const double r1 = exp(lnr1);
      const double r2 = exp(lnr2);
      const double A = r1 * mu1;
      const double B = r2 * mu2;
      const double C = r1 * r2 * fma(s1 * s2, cphi, mu1 * mu2);

      loop2_kernels ker;
      eval_2loop_kernels_dimless(r1, r2, A, B, C, &ker);
      const double jac_r = pref_2l_half * (bk->L * bk->L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);

      double adapt_e = 0.0;
      double *rsum = loc_sums + r * nk;
      for (int ak = 0; ak < nk; ak++) {
        const double lk = bk->logk[ak];
        const double lnq1 = lk + lnr1;
        const double lnq2 = lk + lnr2;
        if (lnq1 >= bk->log_qmin && lnq2 <= bk->log_cutoff) {
          const double P12 = eval_P_fast(spec, lnq1) * eval_P_fast(spec, lnq2);
          double inner = ker.k_closed * bk->P_k[ak];
          for (int j = 0; j < 4; j++) {
            if (ker.mask4 & (1u << j)) inner += ker.k4[j] * eval_P_fast(spec, lk + ker.ln_s4[j]);
          }
          for (int j = 0; j < 4; j++) {
            if (ker.mask3 & (1u << j)) inner += ker.k3[j] * eval_P_fast(spec, lk + ker.ln_s3[j]);
          }
          const double val = jac_r * bk->k6[ak] * P12 * inner;
          rsum[ak] += val;
          if (r == 0 && val != 0.0) loc_hit[ak]++;
          if (do_adapt) adapt_e += val * val * bk->adapt_w[ak];
        }
      }
      if (do_adapt && adapt_e > 0.0) {
        for (int d = 0; d < 5; d++) loc_cells[d * CUDEFT_GRID_NCELLS + cell[d]] += adapt_e;
      }
    }

    #pragma omp critical
    {
      for (int i = 0; i < CUDEFT_NREP * nk; i++) sums_out[i] += loc_sums[i];
      if (hit_out) {
        for (int ak = 0; ak < nk; ak++) hit_out[ak] += loc_hit[ak];
      }
      if (do_adapt && cells_out) {
        for (int i = 0; i < 5 * CUDEFT_GRID_NCELLS; i++) cells_out[i] += loc_cells[i];
      }
    }
  }
}

static inline double eval_bispec_open_sign_cpu(
    const cudeft_triangle *t,
    double q2, double d1, double d2, double d3,
    double m1, double m2, double m3, double p1, double p2,
    double Pm1, double Pm2, double Pm3, double Pp1, double Pp2)
{
  double acc = 0.0;
  if (m2 > q2) {
    const double f2 = cudeft_f2_from_dots(q2, m2, d2 - q2);
    const double f3_a = cudeft_f3_from_dots(t->k3_2, q2, m2, d3, t->k2dk3 - d3, d2 - q2);
    const double f3_b = cudeft_f3_from_dots(t->k1_2, q2, m2, d1, t->k1dk2 - d1, d2 - q2);
    acc += 12.0 * f2 * Pm2 * (f3_a * t->P3 + f3_b * t->P1);
  }
  if (m3 > q2) {
    const double f2 = cudeft_f2_from_dots(q2, m3, d3 - q2);
    const double f3_a = cudeft_f3_from_dots(t->k2_2, q2, m3, d2, t->k2dk3 - d2, d3 - q2);
    const double f3_b = cudeft_f3_from_dots(t->k1_2, q2, m3, d1, t->k1dk3 - d1, d3 - q2);
    acc += 12.0 * f2 * Pm3 * (f3_a * t->P2 + f3_b * t->P1);
  }
  if (m1 > q2) {
    const double f2 = cudeft_f2_from_dots(q2, m1, d1 - q2);
    const double f3_a = cudeft_f3_from_dots(t->k3_2, q2, m1, d3, t->k1dk3 - d3, d1 - q2);
    const double f3_b = cudeft_f3_from_dots(t->k2_2, q2, m1, d2, t->k1dk2 - d2, d1 - q2);
    acc += 12.0 * f2 * Pm1 * (f3_a * t->P3 + f3_b * t->P2);
  }

  const int k3mq_g_q = (m3 > q2);
  const int k2pq_g_q = (p2 > q2);
  const int q1_or_q4 = (k3mq_g_q && k2pq_g_q) || ((q2 > m3) && (q2 > p2));
  const int do_q2    = k3mq_g_q && (p1 > m3);
  const int do_q3    = k2pq_g_q && (m1 > p2);

  double f2_m3_q = 0.0;
  if (q1_or_q4 || do_q2) f2_m3_q = cudeft_f2_from_dots(m3, q2, d3 - q2);
  double f2_p2_mq = 0.0;
  if (q1_or_q4 || do_q3) f2_p2_mq = cudeft_f2_from_dots(p2, q2, -d2 - q2);

  if (q1_or_q4) {
    const double f2_3 = cudeft_f2_from_dots(m3, p2, t->k2dk3 + d3 - d2 - q2);
    acc += 8.0 * f2_m3_q * f2_p2_mq * f2_3 * Pm3 * Pp2;
  }
  if (do_q2) {
    const double f2_2 = cudeft_f2_from_dots(p1, m3, t->k1dk3 - d1 + d3 - q2);
    const double f2_3 = cudeft_f2_from_dots(p1, q2, -d1 - q2);
    acc += 8.0 * f2_m3_q * f2_2 * f2_3 * Pm3 * Pp1;
  }
  if (do_q3) {
    const double f2_1 = cudeft_f2_from_dots(m1, p2, t->k1dk2 + d1 - d2 - q2);
    const double f2_3 = cudeft_f2_from_dots(m1, q2, d1 - q2);
    acc += 8.0 * f2_1 * f2_p2_mq * f2_3 * Pm1 * Pp2;
  }
  return acc;
}

static inline double f4_from_pre_cpu(
    double q2,
    double aa, double bb, double ab, double ap, double bp,
    double cc, double cp_n2, double cm_n2,
    double ap2, double am2, double bp2, double bm2,
    cudeft_fg k_ap, cudeft_fg k_am,
    cudeft_fg k_bp, cudeft_fg k_bm,
    cudeft_fg k_appm, cudeft_fg k_bppm)
{
  const double g3_00 = 7.0 / 18.0, g3_01 = 1.0 / 9.0;
  const double g3_10 = 1.0 / 6.0,  g3_11 = 1.0 / 3.0;
  const double fac3  = 2.0 / 3.0;

  const cudeft_fg k_ab = cudeft_fg2_from_dots(aa, bb, ab);
  cudeft_fg k_abp = {0.0, 0.0};
  if (cm_n2 > 0.0) {
    cudeft_combine_1n_fg(&k_abp, aa, bp2, ab + ap, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abp, bb, ap2, ab + bp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abp, q2, cc,  ap + bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  cudeft_fg k_abm = {0.0, 0.0};
  if (cp_n2 > 0.0) {
    cudeft_combine_1n_fg(&k_abm, aa, bm2, ab - ap, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abm, bb, am2, ab - bp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abm, q2, cc, -ap - bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  const double g4_00 = 3.0 / 11.0, g4_01 = 2.0 / 33.0;
  double f4 = 0.0;
  f4 += cudeft_combine_1n_f_only(aa, bb, ab, k_bppm, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_1n_f_only(bb, aa, ab, k_appm, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_1n_f_only(q2, cp_n2,  ap + bp - q2, k_abm, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_1n_f_only(q2, cm_n2, -ap - bp - q2, k_abp, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_f_only(ap2, bm2, ab - ap + bp - q2, k_ap, k_bm, 1.0 / 3.0, g4_00, g4_01);
  f4 += cudeft_combine_f_only(am2, bp2, ab + ap - bp - q2, k_am, k_bp, 1.0 / 3.0, g4_00, g4_01);
  return f4;
}

static inline double eval_bispec_sym64_cpu(
    const cudeft_spectrum *spec, const cudeft_triangle *t,
    double u, double mu, double cphi, double L)
{
  const double q = exp(u);
  const double q2 = q * q;
  const double st2 = 1.0 - mu * mu;
  const double st = sqrt(st2 > 0.0 ? st2 : 0.0);
  const double qx = q * st * cphi;
  const double qz = q * mu;

  const double d1 = t->k1 * qz;
  const double d2 = t->k2x * qx + t->k2z * qz;
  const double d3 = -d1 - d2;

  const double m1 = t->k1_2 + q2 - 2.0 * d1, p1 = t->k1_2 + q2 + 2.0 * d1;
  const double m2 = t->k2_2 + q2 - 2.0 * d2, p2 = t->k2_2 + q2 + 2.0 * d2;
  const double m3 = t->k3_2 + q2 - 2.0 * d3, p3 = t->k3_2 + q2 + 2.0 * d3;

  const double P_q = eval_P_fast(spec, u);
  const double Pm1 = (m1 > 0.0) ? eval_P_fast(spec, 0.5 * log(m1)) : 0.0;
  const double Pm2 = (m2 > 0.0) ? eval_P_fast(spec, 0.5 * log(m2)) : 0.0;
  const double Pm3 = (m3 > 0.0) ? eval_P_fast(spec, 0.5 * log(m3)) : 0.0;
  const double Pp1 = (p1 > 0.0) ? eval_P_fast(spec, 0.5 * log(p1)) : 0.0;
  const double Pp2 = (p2 > 0.0) ? eval_P_fast(spec, 0.5 * log(p2)) : 0.0;
  const double Pp3 = (p3 > 0.0) ? eval_P_fast(spec, 0.5 * log(p3)) : 0.0;

  const cudeft_fg k1p = cudeft_fg2_from_dots(t->k1_2, q2,  d1);
  const cudeft_fg k1m = cudeft_fg2_from_dots(t->k1_2, q2, -d1);
  const cudeft_fg k2p = cudeft_fg2_from_dots(t->k2_2, q2,  d2);
  const cudeft_fg k2m = cudeft_fg2_from_dots(t->k2_2, q2, -d2);
  const cudeft_fg k3p = cudeft_fg2_from_dots(t->k3_2, q2,  d3);
  const cudeft_fg k3m = cudeft_fg2_from_dots(t->k3_2, q2, -d3);

  const double g3_00 = 7.0 / 18.0, g3_01 = 1.0 / 9.0;
  const double g3_10 = 1.0 / 6.0,  g3_11 = 1.0 / 3.0;
  const double fac3  = 2.0 / 3.0;

  cudeft_fg g3_1 = {0.0, 0.0};
  cudeft_combine_1n_fg(&g3_1, q2, m1,  d1 - q2, k1m, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&g3_1, q2, p1, -d1 - q2, k1p, fac3, g3_00, g3_01, g3_10, g3_11);

  cudeft_fg g3_2 = {0.0, 0.0};
  cudeft_combine_1n_fg(&g3_2, q2, m2,  d2 - q2, k2m, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&g3_2, q2, p2, -d2 - q2, k2p, fac3, g3_00, g3_01, g3_10, g3_11);

  cudeft_fg g3_3 = {0.0, 0.0};
  cudeft_combine_1n_fg(&g3_3, q2, m3,  d3 - q2, k3m, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&g3_3, q2, p3, -d3 - q2, k3p, fac3, g3_00, g3_01, g3_10, g3_11);

  double acc = t->B321_c1 * g3_1.f + t->B321_c2 * g3_2.f + t->B321_c3 * g3_3.f;

  const double f4_23 = f4_from_pre_cpu(q2, t->k2_2, t->k3_2, t->k2dk3, d2, d3, t->k1_2, p1, m1, p2, m2, p3, m3, k2p, k2m, k3p, k3m, g3_2, g3_3);
  const double f4_13 = f4_from_pre_cpu(q2, t->k1_2, t->k3_2, t->k1dk3, d1, d3, t->k2_2, p2, m2, p1, m1, p3, m3, k1p, k1m, k3p, k3m, g3_1, g3_3);
  const double f4_12 = f4_from_pre_cpu(q2, t->k1_2, t->k2_2, t->k1dk2, d1, d2, t->k3_2, p3, m3, p1, m1, p2, m2, k1p, k1m, k2p, k2m, g3_1, g3_2);

  acc += 24.0 * (t->P2P3 * f4_23 + t->P1P3 * f4_13 + t->P1P2 * f4_12);
  acc += eval_bispec_open_sign_cpu(t, q2,  d1,  d2,  d3, m1, m2, m3, p1, p2, Pm1, Pm2, Pm3, Pp1, Pp2);
  acc += eval_bispec_open_sign_cpu(t, q2, -d1, -d2, -d3, p1, p2, p3, m1, m2, Pp1, Pp2, Pp3, Pm1, Pm2);

  return (L / (4.0 * CUDEFT_PI * CUDEFT_PI)) * (q2 * q) * P_q * acc;
}

static void fill_desc(batch_k_desc *bk,
                      const double *logk_b, const double *Pk_b,
                      const int *active, int n_act,
                      const double *adapt_w_all,
                      double log_qmin, double log_cut)
{
  bk->nk = n_act;
  double lk_min = logk_b[active[0]];
  double lk_max = lk_min;
  for (int a = 0; a < n_act; a++) {
    const int id = active[a];
    const double lk = logk_b[id];
    const double k = exp(lk);
    const double k3 = k * k * k;
    bk->logk[a] = lk;
    bk->k3[a]   = k3;
    bk->k6[a]   = k3 * k3;
    bk->P_k[a]  = Pk_b[id];
    const double p2 = Pk_b[id] * Pk_b[id];
    bk->adapt_w[a] = adapt_w_all ? adapt_w_all[id] : (1.0 / (p2 > 1e-30 ? p2 : 1e-30));
    if (lk < lk_min) lk_min = lk;
    if (lk > lk_max) lk_max = lk;
  }
  bk->log_qmin   = log_qmin;
  bk->log_cutoff = log_cut;
  bk->lnr_lo     = log_qmin - lk_max;
  bk->lnr_hi     = log_cut  - lk_min;
  bk->L          = bk->lnr_hi - bk->lnr_lo;
}

static void run_pmm_bucket_cpu(
    const cudeft_spectrum *spec,
    const double *logk_b, const double *Pk_b, const double *epsabs_b, int nk_all,
    double lambda, int term, const cudeft_options *opt,
    double *res_b)
{
  const int is_2loop = (term == CUDEFT_PMM_2LOOP);
  const int is_quad  = (term == CUDEFT_PMM_QUAD);
  const double log_qmin = CUDEFT_LOG_QMIN;
  const double log_cut  = log(lambda);
  const double epsrel   = opt->epsrel;
  const int print_chi2  = (opt->print_results >= 2);
  const uint64_t seed   = 20261224ULL;

  int active[CUDEFT_MAX_BATCH_K];
  int next_active[CUDEFT_MAX_BATCH_K];
  double adapt_w[CUDEFT_MAX_BATCH_K];
  double total_sums[CUDEFT_NREP * CUDEFT_MAX_BATCH_K];
  double round_sums[CUDEFT_NREP * CUDEFT_MAX_BATCH_K];
  unsigned int hit[CUDEFT_MAX_BATCH_K];

  for (int i = 0; i < nk_all; i++) {
    active[i] = i;
    res_b[i] = 0.0;
    const double p2 = Pk_b[i] * Pk_b[i];
    adapt_w[i] = 1.0 / (p2 > 1e-30 ? p2 : 1e-30);
  }
  memset(total_sums, 0, sizeof(total_sums));

  const int ndim = is_2loop ? 5 : 2;
  cudeft_grid grid;
  make_uniform_grid(&grid, ndim);
  double cells[5 * CUDEFT_GRID_NCELLS];
  batch_k_desc bk;
  fill_desc(&bk, logk_b, Pk_b, active, nk_all, adapt_w, log_qmin, log_cut);

  const int n_ad_rounds = is_2loop ? 4 : 3;
  const uint64_t n_adapt = 2048ULL;
  for (int ad = 0; ad < n_ad_rounds; ad++) {
    cudeft_lattice lat;
    make_lattice(&lat, ndim, seed, (uint64_t)(ad + 1));
    if (is_2loop) {
      eval_2loop_batch_cpu(spec, &bk, &grid, &lat, 0ULL, n_adapt, round_sums, NULL, cells, 1);
      double c01[CUDEFT_GRID_NCELLS];
      for (int c = 0; c < CUDEFT_GRID_NCELLS; c++) {
        c01[c] = 0.5 * (cells[c] + cells[CUDEFT_GRID_NCELLS + c]);
      }
      refine_axis(grid.edge[0], c01);
      for (int c = 0; c <= CUDEFT_GRID_NCELLS; c++) grid.edge[1][c] = grid.edge[0][c];
      for (int d = 2; d < 5; d++) refine_axis(grid.edge[d], cells + d * CUDEFT_GRID_NCELLS);
    } else {
      eval_1loop_batch_cpu(is_quad, spec, &bk, &grid, &lat, 0ULL, n_adapt, round_sums, NULL, cells, 1);
      for (int d = 0; d < 2; d++) refine_axis(grid.edge[d], cells + d * CUDEFT_GRID_NCELLS);
    }

    const double inv_n = 1.0 / (double)n_adapt;
    for (int i = 0; i < nk_all; i++) {
      double mean = 0.0;
      for (int r = 0; r < CUDEFT_NREP; r++) mean += round_sums[r * nk_all + i];
      const double val = (mean / (double)CUDEFT_NREP) * inv_n;
      const double allow = (epsrel * fabs(val) > epsabs_b[i]) ? (epsrel * fabs(val)) : epsabs_b[i];
      const double a2 = allow * allow;
      adapt_w[i] = 1.0 / (a2 > 1e-60 ? a2 : 1e-60);
    }
    fill_desc(&bk, logk_b, Pk_b, active, nk_all, adapt_w, log_qmin, log_cut);
  }

  cudeft_lattice lat0;
  make_lattice(&lat0, ndim, seed, 0ULL);
  int n_act = nk_all;
  uint64_t done = 0;
  uint64_t goal = is_2loop ? 16384ULL : 4096ULL;
  uint64_t max_per_rep;
  if (is_2loop) {
    const uint64_t s = (uint64_t)opt->n_calls * 32ULL / CUDEFT_NREP;
    max_per_rep = (s > 65536ULL) ? s : 65536ULL;
  } else {
    const uint64_t s = (uint64_t)opt->n_calls * 64ULL / CUDEFT_NREP;
    max_per_rep = (s > 1048576ULL) ? s : 1048576ULL;
  }

  while (n_act > 0 && done < max_per_rep) {
    const uint64_t n_new = goal - done;
    fill_desc(&bk, logk_b, Pk_b, active, n_act, NULL, log_qmin, log_cut);
    if (is_2loop) {
      eval_2loop_batch_cpu(spec, &bk, &grid, &lat0, done, n_new, round_sums, hit, NULL, 0);
    } else {
      eval_1loop_batch_cpu(is_quad, spec, &bk, &grid, &lat0, done, n_new, round_sums, hit, NULL, 0);
    }

    for (int a = 0; a < n_act; a++) {
      const int id = active[a];
      for (int r = 0; r < CUDEFT_NREP; r++) {
        total_sums[r * nk_all + id] += round_sums[r * n_act + a];
      }
    }
    done = goal;

    double max_excess = 0.0;
    int n_next = 0;
    for (int a = 0; a < n_act; a++) {
      const int id = active[a];
      double mean = 0.0;
      for (int r = 0; r < CUDEFT_NREP; r++) mean += total_sums[r * nk_all + id];
      mean /= (double)CUDEFT_NREP;
      double var = 0.0;
      for (int r = 0; r < CUDEFT_NREP; r++) {
        const double d = total_sums[r * nk_all + id] - mean;
        var += d * d;
      }
      const double val = mean / (double)done;
      const double err = sqrt(var / (double)(CUDEFT_NREP * (CUDEFT_NREP - 1))) / (double)done;
      res_b[id] = val;
      const double allow = (epsrel * fabs(val) > epsabs_b[id]) ? (epsrel * fabs(val)) : epsabs_b[id];
      const int ok = (err <= allow) && (err > 0.0 || hit[a] > 0u);
      if (!ok) {
        next_active[n_next++] = id;
        const double ex = (allow > 0.0) ? (err / allow) : 8.0;
        if (ex > max_excess) max_excess = ex;
      } else if (print_chi2) {
        printf("Result = %f +/- %f (N=%llu)\n", val, err, (unsigned long long)(done * CUDEFT_NREP));
      }
    }
    memcpy(active, next_active, (size_t)n_next * sizeof(int));
    n_act = n_next;
    if (n_act == 0) break;
    const uint64_t mult = (max_excess > 4.0) ? 8ULL : ((max_excess > 2.0) ? 4ULL : 2ULL);
    goal = done * mult;
    if (goal > max_per_rep) goal = max_per_rep;
  }
}

typedef struct {
  int idx;
  double logk;
} sort_pair;

static int cmp_sort_pair(const void *pa, const void *pb)
{
  const double a = ((const sort_pair *)pa)->logk;
  const double b = ((const sort_pair *)pb)->logk;
  return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static int resolve_device(const char *device, int *use_gpu_out)
{
  if (!device || strcmp(device, "auto") == 0) {
    *use_gpu_out = cudeft_gpu_available() ? 1 : 0;
    return 0;
  }
  if (strcmp(device, "cpu") == 0) {
    *use_gpu_out = 0;
    return 0;
  }
  if (strcmp(device, "gpu") == 0) {
    if (!cudeft_gpu_available()) {
      log_error("cudeft: device='gpu' requested, but CUDA is unavailable or not compiled in");
      return -1;
    }
    *use_gpu_out = 1;
    return 0;
  }
  log_error("cudeft: device must be 'auto', 'cpu', or 'gpu' (got '%s')", device);
  return -1;
}

int cudeft_has_batch_gpu(void)
{
  return cudeft_gpu_available();
}

int cudeft_pmm_batch(const cudeft_pmm_request *req,
                     const cudeft_options *opt,
                     const char *device,
                     double *results_out)
{
  if (cudeft_check_pmm_request(req, opt) != 0) return -1;
  if (req->nk == 0) return 0;
  if (!results_out) {
    log_error("cudeft: null results_out pointer");
    return -1;
  }

  int use_gpu = 0;
  if (resolve_device(device, &use_gpu) != 0) return -1;

  if (opt->print_results >= 1) {
    for (int i = 0; i < req->nk; i++) {
      printf("k[%d] = %f\n", i, exp(req->logk_eval[i]));
    }
  }

  if (use_gpu) {
    return cudeft_gpu_pmm_batch(req, opt, results_out);
  }

  cudeft_spectrum spec;
  if (cudeft_spectrum_init(&spec, req->log_klin, req->log_plin, req->nrows) != 0) {
    return -1;
  }

  sort_pair *ord = (sort_pair *)malloc((size_t)req->nk * sizeof(sort_pair));
  if (!ord) {
    cudeft_spectrum_free(&spec);
    log_error("cudeft: out of memory sorting evaluation modes");
    return -1;
  }
  for (int i = 0; i < req->nk; i++) {
    ord[i].idx = i;
    ord[i].logk = req->logk_eval[i];
  }
  qsort(ord, (size_t)req->nk, sizeof(sort_pair), cmp_sort_pair);

  const double max_dlogk = 1.3862943611198906; /* log(4.0) */
  int pos = 0;
  while (pos < req->nk) {
    int orig_idx[CUDEFT_MAX_BATCH_K];
    double logk_b[CUDEFT_MAX_BATCH_K];
    double Pk_b[CUDEFT_MAX_BATCH_K];
    double epsabs_b[CUDEFT_MAX_BATCH_K];
    double res_b[CUDEFT_MAX_BATCH_K];

    int nb = 0;
    const double lk_first = ord[pos].logk;
    while (pos < req->nk && nb < CUDEFT_MAX_BATCH_K && (ord[pos].logk - lk_first) <= max_dlogk) {
      orig_idx[nb] = ord[pos].idx;
      logk_b[nb]   = ord[pos].logk;
      Pk_b[nb]     = eval_P_fast(&spec, ord[pos].logk);
      epsabs_b[nb] = opt->epsabs_scale ? (opt->epsabs * Pk_b[nb]) : opt->epsabs;
      nb++;
      pos++;
    }

    run_pmm_bucket_cpu(&spec, logk_b, Pk_b, epsabs_b, nb,
                       req->lambda, req->term, opt, res_b);
    for (int j = 0; j < nb; j++) {
      results_out[orig_idx[j]] = res_b[j];
    }
  }

  free(ord);
  cudeft_spectrum_free(&spec);
  return 0;
}

int cudeft_bispec_batch(const cudeft_bispec_request *req,
                        const cudeft_options *opt,
                        const char *device,
                        double *results_out)
{
  if (cudeft_check_bispec_request(req, opt) != 0) return -1;
  if (req->ntri == 0) return 0;
  if (!results_out) {
    log_error("cudeft: null results_out pointer");
    return -1;
  }

  if (opt->print_results >= 1) {
    for (int i = 0; i < req->ntri; i++) {
      printf("k1[%d] = %f, k2[%d] = %f, k2theta[%d] = %f\n",
             i, exp(req->logk1_eval[i]), i, exp(req->logk2_eval[i]), i, req->k2_theta_eval[i]);
    }
  }

  /* Tree-level and counterterm bispectrum terms are algebraic (host-direct) */
  if (req->term != CUDEFT_BISPEC_1LOOP) {
    cudeft_spectrum spec;
    if (cudeft_spectrum_init(&spec, req->log_klin, req->log_plin, req->nrows) != 0) {
      return -1;
    }
    for (int i = 0; i < req->ntri; i++) {
      const cudeft_triangle t = cudeft_make_triangle(
          &spec, req->logk1_eval[i], req->logk2_eval[i], req->k2_theta_eval[i]);
      results_out[i] = cudeft_eval_bispec_tree(&t, req->term);
    }
    cudeft_spectrum_free(&spec);
    return 0;
  }

  int use_gpu = 0;
  if (resolve_device(device, &use_gpu) != 0) return -1;

  if (use_gpu) {
    return cudeft_gpu_bispec_1loop_batch(req, opt, results_out);
  }

  cudeft_spectrum spec;
  if (cudeft_spectrum_init(&spec, req->log_klin, req->log_plin, req->nrows) != 0) {
    return -1;
  }

  const double xl = CUDEFT_LOG_QMIN;
  const double L  = log(req->lambda) - xl;
  const uint64_t seed = 20261225ULL;
  const uint64_t s_max = (uint64_t)opt->n_calls * 64ULL / CUDEFT_NREP;
  const uint64_t max_per_rep = (s_max > 2097152ULL) ? s_max : 2097152ULL;

  for (int ti = 0; ti < req->ntri; ti++) {
    const cudeft_triangle tr = cudeft_make_triangle(
        &spec, req->logk1_eval[ti], req->logk2_eval[ti], req->k2_theta_eval[ti]);
    const double b0 = cudeft_eval_bispec_tree(&tr, CUDEFT_BISPEC_0LOOP);
    const double epsabs_i = opt->epsabs_scale ? (opt->epsabs * fabs(b0)) : opt->epsabs;

    cudeft_grid grid;
    make_uniform_grid(&grid, 3);
    const uint64_t n_adapt = 2048ULL;

    for (int ad = 0; ad < 4; ad++) {
      cudeft_lattice lat;
      make_lattice(&lat, 3, seed, (uint64_t)(ad + 1));
      double cells[3 * CUDEFT_GRID_NCELLS];
      memset(cells, 0, sizeof(cells));
      const int64_t total = (int64_t)CUDEFT_NREP * (int64_t)n_adapt;

      #pragma omp parallel
      {
        double lc[3 * CUDEFT_GRID_NCELLS];
        memset(lc, 0, sizeof(lc));
        #pragma omp for schedule(static)
        for (int64_t flat = 0; flat < total; flat++) {
          const int r = (int)(flat / (int64_t)n_adapt);
          const uint64_t off = (uint64_t)(flat % (int64_t)n_adapt);
          double x[3], gjac;
          int cell[3];
          map_lattice_point(&lat, &grid, 3, r, off, x, cell, &gjac);
          const double val = gjac * eval_bispec_sym64_cpu(
              &spec, &tr, fma(L, x[0], xl), x[1], cos(CUDEFT_PI * x[2]), L);
          const double v2 = val * val;
          lc[cell[0]] += v2;
          lc[CUDEFT_GRID_NCELLS + cell[1]] += v2;
          lc[2 * CUDEFT_GRID_NCELLS + cell[2]] += v2;
        }
        #pragma omp critical
        {
          for (int i = 0; i < 3 * CUDEFT_GRID_NCELLS; i++) cells[i] += lc[i];
        }
      }
      for (int d = 0; d < 3; d++) refine_axis(grid.edge[d], cells + d * CUDEFT_GRID_NCELLS);
    }

    cudeft_lattice lat0;
    make_lattice(&lat0, 3, seed, 0ULL);
    double total_sums[CUDEFT_NREP];
    memset(total_sums, 0, sizeof(total_sums));
    uint64_t done = 0;
    uint64_t goal = 8192ULL;

    while (done < max_per_rep) {
      const uint64_t n_new = goal - done;
      double rsums[CUDEFT_NREP];
      memset(rsums, 0, sizeof(rsums));
      const int64_t total = (int64_t)CUDEFT_NREP * (int64_t)n_new;

      #pragma omp parallel
      {
        double ls[CUDEFT_NREP];
        memset(ls, 0, sizeof(ls));
        #pragma omp for schedule(static)
        for (int64_t flat = 0; flat < total; flat++) {
          const int r = (int)(flat / (int64_t)n_new);
          const uint64_t off = (uint64_t)(flat % (int64_t)n_new);
          double x[3], gjac;
          int cell[3];
          map_lattice_point(&lat0, &grid, 3, r, done + off, x, cell, &gjac);
          ls[r] += gjac * eval_bispec_sym64_cpu(
              &spec, &tr, fma(L, x[0], xl), x[1], cos(CUDEFT_PI * x[2]), L);
        }
        #pragma omp critical
        {
          for (int r = 0; r < CUDEFT_NREP; r++) rsums[r] += ls[r];
        }
      }
      for (int r = 0; r < CUDEFT_NREP; r++) total_sums[r] += rsums[r];
      done = goal;

      double mean = 0.0;
      for (int r = 0; r < CUDEFT_NREP; r++) mean += total_sums[r];
      mean /= (double)CUDEFT_NREP;
      double var = 0.0;
      for (int r = 0; r < CUDEFT_NREP; r++) {
        const double d = total_sums[r] - mean;
        var += d * d;
      }
      const double val = mean / (double)done;
      const double err = sqrt(var / (double)(CUDEFT_NREP * (CUDEFT_NREP - 1))) / (double)done;
      results_out[ti] = val;
      const double allow = (opt->epsrel * fabs(val) > epsabs_i) ? (opt->epsrel * fabs(val)) : epsabs_i;
      if (err <= allow) {
        if (opt->print_results > 1) {
          printf("Bispec[%d] = %f +/- %f (N=%llu)\n", ti, val, err, (unsigned long long)(done * CUDEFT_NREP));
        }
        break;
      }
      const double ex = (allow > 0.0) ? (err / allow) : 8.0;
      const uint64_t mult = (ex > 4.0) ? 8ULL : ((ex > 2.0) ? 4ULL : 2ULL);
      goal = done * mult;
      if (goal > max_per_rep) goal = max_per_rep;
    }
  }

  cudeft_spectrum_free(&spec);
  return 0;
}
