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
#include "log.c/src/log.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define REAL double
#define SPT(x) cudeft_##x
#define KERNEL static inline
#define LOG(x) log(x)
#include "spt_kernels.h"

#define CUDEFT_BUCKET_DLNK 1.3862943611198906  // ln 4: range of ln k in one bucket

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

void cudeft_make_lattice(cudeft_lattice *lat, int ndim, uint64_t seed, uint64_t round)
{
  memset(lat, 0, sizeof(*lat));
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

void cudeft_make_uniform_grid(cudeft_grid *g)
{
  for (int d = 0; d < CUDEFT_MAX_NDIM; d++) {
    for (int c = 0; c <= CUDEFT_GRID_NCELLS; c++) {
      g->edge[d][c] = (double)c / (double)CUDEFT_GRID_NCELLS;
    }
  }
}

void cudeft_refine_axis(double edge[CUDEFT_GRID_NCELLS + 1],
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

static void eval_1loop_batch_cpu(
    int is_quad,
    const cudeft_spectrum *spec,
    const cudeft_bucket *bk,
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

      cudeft_one_loop a = cudeft_kernels_one_loop(is_quad, rv, r2, mu_a);
      const double j1a = w1a * (double)CUDEFT_GRID_NCELLS;
      a.closed *= j1a;
      a.minus  *= j1a;
      a.plus   *= j1a;

      cudeft_one_loop b = cudeft_kernels_one_loop(is_quad, rv, r2, mu_b);
      const double j1b = w1b * (double)CUDEFT_GRID_NCELLS;
      b.closed *= j1b;
      b.minus  *= j1b;
      b.plus   *= j1b;

      const double jac_r = half_pref_1l * bk->L * (w0 * (double)CUDEFT_GRID_NCELLS) * (r2 * rv);

      double adapt_e = 0.0;
      double *rsum = loc_sums + r * nk;
      for (int ak = 0; ak < nk; ak++) {
        const double lk = bk->logk[ak];
        const double lnq = lk + lnr;
        if (lnq >= bk->log_qmin && lnq <= bk->log_cutoff) {
          const double P_q = eval_P_fast(spec, lnq);
          double inner = is_quad ? 0.0 : ((a.closed + b.closed) * bk->P_k[ak]);
          inner += a.minus * eval_P_fast(spec, lk + a.ln_minus) + a.plus * eval_P_fast(spec, lk + a.ln_plus);
          inner += b.minus * eval_P_fast(spec, lk + b.ln_minus) + b.plus * eval_P_fast(spec, lk + b.ln_plus);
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
    const cudeft_bucket *bk,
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

      const cudeft_two_loops ker = cudeft_kernels_two_loops(r1, r2, A, B, C);
      const double jac_r = pref_2l_half * (bk->L * bk->L) * gjac * (r1 * r1 * r1) * (r2 * r2 * r2);

      double adapt_e = 0.0;
      double *rsum = loc_sums + r * nk;
      for (int ak = 0; ak < nk; ak++) {
        const double lk = bk->logk[ak];
        const double lnq1 = lk + lnr1;
        const double lnq2 = lk + lnr2;
        if (lnq1 >= bk->log_qmin && lnq2 <= bk->log_cutoff) {
          const double P12 = eval_P_fast(spec, lnq1) * eval_P_fast(spec, lnq2);
          double inner = ker.closed * bk->P_k[ak];
          for (int j = 0; j < 4; j++) {
            if (ker.has_P42[j]) {
              inner += ker.P42[j] * eval_P_fast(spec, lk + ker.ln_P42[j]);
            }
          }
          for (int j = 0; j < 4; j++) {
            if (ker.has_P33[j]) {
              inner += ker.P33[j] * eval_P_fast(spec, lk + ker.ln_P33[j]);
            }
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

static double bispectrum_integrand(
    const cudeft_spectrum *spec, const cudeft_triangle *t, const cudeft_sides *sides,
    double u, double mu, double cphi, double L)
{
  const double q   = exp(u);
  const double q2  = q * q;
  const double st2 = 1.0 - mu * mu;
  const double st  = sqrt(st2 > 0.0 ? st2 : 0.0);
  const double qx  = q * st * cphi;
  const double qz  = q * mu;

  const double k2[3] = {t->k1_2, t->k2_2, t->k3_2};
  cudeft_loop_point x;
  x.q2     = q2;
  x.dot[0] = t->k1 * qz;
  x.dot[1] = t->k2x * qx + t->k2z * qz;
  x.dot[2] = -x.dot[0] - x.dot[1];
  for (int i = 0; i < 3; i++) {
    x.minus2[i]  = k2[i] + q2 - 2.0 * x.dot[i];
    x.plus2[i]   = k2[i] + q2 + 2.0 * x.dot[i];
    x.P_minus[i] = (x.minus2[i] > 0.0) ? eval_P_fast(spec, 0.5 * log(x.minus2[i])) : 0.0;
    x.P_plus[i]  = (x.plus2[i] > 0.0) ? eval_P_fast(spec, 0.5 * log(x.plus2[i])) : 0.0;
  }
  const cudeft_loop_point y = cudeft_opposite_point(&x);
  const double P_q = eval_P_fast(spec, u);

  double acc = cudeft_bispectrum_closed(sides, &x);
  acc += cudeft_bispectrum_open(sides, &x);
  acc += cudeft_bispectrum_open(sides, &y);
  return (L / (4.0 * CUDEFT_PI * CUDEFT_PI)) * (q2 * q) * P_q * acc;
}

static cudeft_sides triangle_sides(const cudeft_triangle *t)
{
  cudeft_sides s;
  s.k1_2  = t->k1_2;
  s.k2_2  = t->k2_2;
  s.k3_2  = t->k3_2;
  s.k1dk2 = t->k1dk2;
  s.k1dk3 = t->k1dk3;
  s.k2dk3 = t->k2dk3;
  s.P1    = t->P1;
  s.P2    = t->P2;
  s.P3    = t->P3;
  s.P1P2  = t->P1P2;
  s.P1P3  = t->P1P3;
  s.P2P3  = t->P2P3;
  s.c1    = t->B321_c1;
  s.c2    = t->B321_c2;
  s.c3    = t->B321_c3;
  return s;
}

void cudeft_fill_bucket(cudeft_bucket *bk,
                        const double *logk_b, const double *Pk_b,
                        const int *active, int n_act,
                        const double *adapt_w_all,
                        double log_qmin, double log_cut)
{
  memset(bk, 0, sizeof(*bk));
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

double cudeft_replicate_error(const double *sums, int stride, uint64_t npoints, double *value)
{
  double mean = 0.0;
  for (int r = 0; r < CUDEFT_NREP; r++) {
    mean += sums[r * stride];
  }
  mean /= (double)CUDEFT_NREP;
  double var = 0.0;
  for (int r = 0; r < CUDEFT_NREP; r++) {
    const double d = sums[r * stride] - mean;
    var += d * d;
  }
  *value = mean / (double)npoints;
  return sqrt(var / (double)(CUDEFT_NREP * (CUDEFT_NREP - 1))) / (double)npoints;
}

double cudeft_allowed_error(double value, double epsrel, double epsabs)
{
  const double relative = epsrel * fabs(value);
  return (relative > epsabs) ? relative : epsabs;
}

uint64_t cudeft_next_goal(uint64_t done, double max_excess, uint64_t max_points)
{
  uint64_t factor = 2ULL;
  if (max_excess > 4.0) {
    factor = 8ULL;
  } else if (max_excess > 2.0) {
    factor = 4ULL;
  }
  const uint64_t goal = done * factor;
  return (goal > max_points) ? max_points : goal;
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
  cudeft_make_uniform_grid(&grid);
  double cells[5 * CUDEFT_GRID_NCELLS];
  cudeft_bucket bk;
  cudeft_fill_bucket(&bk, logk_b, Pk_b, active, nk_all, adapt_w, log_qmin, log_cut);

  const int n_ad_rounds = is_2loop ? 4 : 3;
  const uint64_t n_adapt = 2048ULL;
  for (int ad = 0; ad < n_ad_rounds; ad++) {
    cudeft_lattice lat;
    cudeft_make_lattice(&lat, ndim, seed, (uint64_t)(ad + 1));
    if (is_2loop) {
      eval_2loop_batch_cpu(spec, &bk, &grid, &lat, 0ULL, n_adapt, round_sums, NULL, cells, 1);
      double c01[CUDEFT_GRID_NCELLS];
      for (int c = 0; c < CUDEFT_GRID_NCELLS; c++) {
        c01[c] = 0.5 * (cells[c] + cells[CUDEFT_GRID_NCELLS + c]);
      }
      cudeft_refine_axis(grid.edge[0], c01);
      for (int c = 0; c <= CUDEFT_GRID_NCELLS; c++) grid.edge[1][c] = grid.edge[0][c];
      for (int d = 2; d < 5; d++) cudeft_refine_axis(grid.edge[d], cells + d * CUDEFT_GRID_NCELLS);
    } else {
      eval_1loop_batch_cpu(is_quad, spec, &bk, &grid, &lat, 0ULL, n_adapt, round_sums, NULL, cells, 1);
      for (int d = 0; d < 2; d++) cudeft_refine_axis(grid.edge[d], cells + d * CUDEFT_GRID_NCELLS);
    }

    for (int i = 0; i < nk_all; i++) {
      double val = 0.0;
      cudeft_replicate_error(round_sums + i, nk_all, n_adapt, &val);
      const double allow = cudeft_allowed_error(val, epsrel, epsabs_b[i]);
      const double a2 = allow * allow;
      adapt_w[i] = 1.0 / (a2 > 1e-60 ? a2 : 1e-60);
    }
    cudeft_fill_bucket(&bk, logk_b, Pk_b, active, nk_all, adapt_w, log_qmin, log_cut);
  }

  cudeft_lattice lat0;
  cudeft_make_lattice(&lat0, ndim, seed, 0ULL);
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
    cudeft_fill_bucket(&bk, logk_b, Pk_b, active, n_act, NULL, log_qmin, log_cut);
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
      double val = 0.0;
      const double err = cudeft_replicate_error(total_sums + id, nk_all, done, &val);
      res_b[id] = val;
      const double allow = cudeft_allowed_error(val, epsrel, epsabs_b[id]);
      const int ok = (err <= allow) && (err > 0.0 || hit[a] > 0u);
      if (!ok) {
        next_active[n_next++] = id;
        const double ex = (allow > 0.0) ? (err / allow) : 8.0;
        if (ex > max_excess) max_excess = ex;
      }
    }
    memcpy(active, next_active, (size_t)n_next * sizeof(int));
    n_act = n_next;
    if (n_act == 0) break;
    goal = cudeft_next_goal(done, max_excess, max_per_rep);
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

int cudeft_make_buckets(const double *logk, int nk, int *order, int *first)
{
  sort_pair *sorted = (sort_pair *)malloc((size_t)nk * sizeof(sort_pair));
  if (NULL == sorted) {
    log_error("cudeft: out of memory sorting %d wavenumbers", nk);
    return -1;
  }
  for (int i = 0; i < nk; i++) {
    sorted[i].idx = i;
    sorted[i].logk = logk[i];
  }
  qsort(sorted, (size_t)nk, sizeof(sort_pair), cmp_sort_pair);

  int nbuckets = 0;
  for (int i = 0; i < nk; i++) {
    order[i] = sorted[i].idx;
    if (0 == nbuckets ||
        i - first[nbuckets - 1] >= CUDEFT_MAX_BATCH_K ||
        sorted[i].logk - sorted[first[nbuckets - 1]].logk > CUDEFT_BUCKET_DLNK) {
      first[nbuckets] = i;
      nbuckets++;
    }
  }
  first[nbuckets] = nk;
  free(sorted);
  return nbuckets;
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


  if (use_gpu) {
    return cudeft_gpu_pmm_batch(req, opt, results_out);
  }

  cudeft_spectrum spec;
  if (cudeft_spectrum_init(&spec, req->log_klin, req->log_plin, req->nrows) != 0) {
    return -1;
  }

  int *order = (int *)malloc((size_t)req->nk * sizeof(int));
  int *first = (int *)malloc(((size_t)req->nk + 1) * sizeof(int));
  int nbuckets = -1;
  if (NULL == order || NULL == first) {
    log_error("cudeft: out of memory for %d wavenumbers", req->nk);
  } else {
    nbuckets = cudeft_make_buckets(req->logk_eval, req->nk, order, first);
  }

  for (int b = 0; b < nbuckets; b++) {
    double logk_b[CUDEFT_MAX_BATCH_K];
    double Pk_b[CUDEFT_MAX_BATCH_K];
    double epsabs_b[CUDEFT_MAX_BATCH_K];
    double res_b[CUDEFT_MAX_BATCH_K];
    const int nb = first[b + 1] - first[b];
    for (int j = 0; j < nb; j++) {
      logk_b[j]   = req->logk_eval[order[first[b] + j]];
      Pk_b[j]     = eval_P_fast(&spec, logk_b[j]);
      epsabs_b[j] = opt->epsabs_scale ? (opt->epsabs * Pk_b[j]) : opt->epsabs;
    }
    run_pmm_bucket_cpu(&spec, logk_b, Pk_b, epsabs_b, nb,
                       req->lambda, req->term, opt, res_b);
    for (int j = 0; j < nb; j++) {
      results_out[order[first[b] + j]] = res_b[j];
    }
  }

  free(order);
  free(first);
  cudeft_spectrum_free(&spec);
  return (nbuckets < 0) ? -1 : 0;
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
    const cudeft_sides sides = triangle_sides(&tr);
    const double b0 = cudeft_eval_bispec_tree(&tr, CUDEFT_BISPEC_0LOOP);
    const double epsabs_i = opt->epsabs_scale ? (opt->epsabs * fabs(b0)) : opt->epsabs;

    cudeft_grid grid;
    cudeft_make_uniform_grid(&grid);
    const uint64_t n_adapt = 2048ULL;

    for (int ad = 0; ad < 4; ad++) {
      cudeft_lattice lat;
      cudeft_make_lattice(&lat, 3, seed, (uint64_t)(ad + 1));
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
          const double val = gjac * bispectrum_integrand(
              &spec, &tr, &sides, fma(L, x[0], xl), x[1], cos(CUDEFT_PI * x[2]), L);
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
      for (int d = 0; d < 3; d++) cudeft_refine_axis(grid.edge[d], cells + d * CUDEFT_GRID_NCELLS);
    }

    cudeft_lattice lat0;
    cudeft_make_lattice(&lat0, 3, seed, 0ULL);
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
          ls[r] += gjac * bispectrum_integrand(
              &spec, &tr, &sides, fma(L, x[0], xl), x[1], cos(CUDEFT_PI * x[2]), L);
        }
        #pragma omp critical
        {
          for (int r = 0; r < CUDEFT_NREP; r++) rsums[r] += ls[r];
        }
      }
      for (int r = 0; r < CUDEFT_NREP; r++) total_sums[r] += rsums[r];
      done = goal;

      double val = 0.0;
      const double err = cudeft_replicate_error(total_sums, 1, done, &val);
      results_out[ti] = val;
      const double allow = cudeft_allowed_error(val, opt->epsrel, epsabs_i);
      if (err <= allow) {
        break;
      }
      const double ex = (allow > 0.0) ? (err / allow) : 8.0;
      goal = cudeft_next_goal(done, ex, max_per_rep);
    }
  }

  cudeft_spectrum_free(&spec);
  return 0;
}
