#include "structs.h"
#include "log.c/src/log.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define REAL double
#define SPT(x) cudeft_##x
#define KERNEL static inline
#define LOG(x) log(x)
#include "spt_kernels.h"

double cudeft_spectrum_logp(const cudeft_spectrum *spec, double logk)
{
  const double rel = logk - spec->logk0;
  int idx = (int)floor(rel * spec->inv_dk);
  if (idx < 0) idx = 0;
  if (idx > spec->max_idx) idx = spec->max_idx;
  return fma(rel - (double)idx * spec->dk, spec->slope[idx], spec->logp[idx]);
}

int cudeft_parse_pmm_term(const char *term_str)
{
  if (term_str == NULL) return -1;
  if (strcmp(term_str, "1") == 0)    return CUDEFT_PMM_1LOOP;
  if (strcmp(term_str, "2") == 0)    return CUDEFT_PMM_2LOOP;
  if (strcmp(term_str, "quad") == 0) return CUDEFT_PMM_QUAD;
  return -1;
}

int cudeft_parse_bispec_term(const char *term_str)
{
  if (term_str == NULL) return -1;
  if (strcmp(term_str, "0") == 0)          return CUDEFT_BISPEC_0LOOP;
  if (strcmp(term_str, "1") == 0)          return CUDEFT_BISPEC_1LOOP;
  if (strcmp(term_str, "soundspeed") == 0) return CUDEFT_BISPEC_SOUNDSPEED;
  if (strcmp(term_str, "quad1") == 0)      return CUDEFT_BISPEC_QUAD1;
  if (strcmp(term_str, "quad2") == 0)      return CUDEFT_BISPEC_QUAD2;
  if (strcmp(term_str, "quad3") == 0)      return CUDEFT_BISPEC_QUAD3;
  return -1;
}

const char *cudeft_pmm_term_name(int term)
{
  switch (term) {
    case CUDEFT_PMM_1LOOP: return "1";
    case CUDEFT_PMM_2LOOP: return "2";
    case CUDEFT_PMM_QUAD:  return "quad";
    default:               return "";
  }
}

const char *cudeft_bispec_term_name(int term)
{
  switch (term) {
    case CUDEFT_BISPEC_0LOOP:      return "0";
    case CUDEFT_BISPEC_1LOOP:      return "1";
    case CUDEFT_BISPEC_SOUNDSPEED: return "soundspeed";
    case CUDEFT_BISPEC_QUAD1:      return "quad1";
    case CUDEFT_BISPEC_QUAD2:      return "quad2";
    case CUDEFT_BISPEC_QUAD3:      return "quad3";
    default:                       return "";
  }
}

int cudeft_spectrum_init(cudeft_spectrum *spec,
                         const double *log_klin,
                         const double *log_plin,
                         int nrows)
{
  memset(spec, 0, sizeof(*spec));
  if (nrows < 2 || log_klin == NULL || log_plin == NULL) {
    log_error("cudeft: linear spectrum table needs at least 2 rows (got %d)", nrows);
    return -1;
  }
  const double span = log_klin[nrows - 1] - log_klin[0];
  if (!(span > 0.0)) {
    log_error("cudeft: log_klin must be strictly increasing");
    return -1;
  }
  spec->logp  = (double *)malloc((size_t)nrows * sizeof(double));
  spec->p_val = (double *)malloc((size_t)nrows * sizeof(double));
  spec->slope = (double *)malloc((size_t)nrows * sizeof(double));
  if (!spec->logp || !spec->p_val || !spec->slope) {
    log_error("cudeft: failed to allocate spectrum table (%d rows)", nrows);
    cudeft_spectrum_free(spec);
    return -1;
  }
  spec->logk0   = log_klin[0];
  spec->dk      = span / (double)(nrows - 1);
  spec->inv_dk  = 1.0 / spec->dk;
  spec->max_idx = nrows - 2;
  for (int i = 0; i < nrows - 1; i++) {
    spec->logp[i]  = log_plin[i];
    spec->p_val[i] = exp(log_plin[i]);
    spec->slope[i] = (log_plin[i + 1] - log_plin[i]) * spec->inv_dk;
  }
  spec->logp[nrows - 1]  = log_plin[nrows - 1];
  spec->p_val[nrows - 1] = exp(log_plin[nrows - 1]);
  spec->slope[nrows - 1] = spec->slope[nrows - 2];
  return 0;
}

void cudeft_spectrum_free(cudeft_spectrum *spec)
{
  if (!spec) return;
  free(spec->logp);
  free(spec->p_val);
  free(spec->slope);
  memset(spec, 0, sizeof(*spec));
}

int cudeft_check_pmm_request(const cudeft_pmm_request *req,
                             const cudeft_options *opt)
{
  if (!req || !opt) {
    log_error("cudeft: null request or options pointer");
    return -1;
  }
  if (req->term != CUDEFT_PMM_1LOOP &&
      req->term != CUDEFT_PMM_2LOOP &&
      req->term != CUDEFT_PMM_QUAD) {
    log_error("cudeft: unknown p_mm term code %d (expected 1, 2, or quad)", req->term);
    return -1;
  }
  if (!(req->lambda > 1e-4)) {
    log_error("cudeft: lambda = %g must exceed 1e-4", req->lambda);
    return -1;
  }
  if (req->nrows < 2 || !req->log_klin || !req->log_plin) {
    log_error("cudeft: invalid linear spectrum table (nrows = %d)", req->nrows);
    return -1;
  }
  if (req->nk < 0 || (req->nk > 0 && !req->logk_eval)) {
    log_error("cudeft: invalid evaluation wavenumbers (nk = %d)", req->nk);
    return -1;
  }
  if (opt->epsrel < 0.0 || opt->epsabs < 0.0 || (opt->epsrel == 0.0 && opt->epsabs == 0.0)) {
    log_error("cudeft: tolerances epsrel=%g epsabs=%g must be non-negative and not both zero",
              opt->epsrel, opt->epsabs);
    return -1;
  }
  if (opt->n_calls < 1) {
    log_error("cudeft: n_calls = %d must be >= 1", opt->n_calls);
    return -1;
  }
  return 0;
}

int cudeft_check_bispec_request(const cudeft_bispec_request *req,
                                const cudeft_options *opt)
{
  if (!req || !opt) {
    log_error("cudeft: null request or options pointer");
    return -1;
  }
  if (req->term < CUDEFT_BISPEC_0LOOP || req->term > CUDEFT_BISPEC_QUAD3) {
    log_error("cudeft: unknown b_mmm term code %d", req->term);
    return -1;
  }
  if (!(req->lambda > 1e-4)) {
    log_error("cudeft: lambda = %g must exceed 1e-4", req->lambda);
    return -1;
  }
  if (req->nrows < 2 || !req->log_klin || !req->log_plin) {
    log_error("cudeft: invalid linear spectrum table (nrows = %d)", req->nrows);
    return -1;
  }
  if (req->ntri < 0 ||
      (req->ntri > 0 && (!req->logk1_eval || !req->logk2_eval || !req->k2_theta_eval))) {
    log_error("cudeft: invalid triangle arrays (ntri = %d)", req->ntri);
    return -1;
  }
  if (req->term == CUDEFT_BISPEC_1LOOP) {
    if (opt->epsrel < 0.0 || opt->epsabs < 0.0 || (opt->epsrel == 0.0 && opt->epsabs == 0.0)) {
      log_error("cudeft: tolerances epsrel=%g epsabs=%g must be non-negative and not both zero",
                opt->epsrel, opt->epsabs);
      return -1;
    }
    if (opt->n_calls < 1) {
      log_error("cudeft: n_calls = %d must be >= 1", opt->n_calls);
      return -1;
    }
  }
  return 0;
}

cudeft_triangle cudeft_make_triangle(const cudeft_spectrum *spec,
                                     double logk1, double logk2,
                                     double k2_theta)
{
  cudeft_triangle t;
  memset(&t, 0, sizeof(t));
  t.k1 = exp(logk1);
  t.k2 = exp(logk2);
  const double s2 = sin(k2_theta);
  const double c2 = cos(k2_theta);
  t.k2x = t.k2 * s2;
  t.k2z = t.k2 * c2;
  t.k3x = -t.k2x;
  t.k3z = -t.k2z - t.k1;
  t.k1_2 = t.k1 * t.k1;
  t.k2_2 = t.k2 * t.k2;
  t.k3_2 = t.k3x * t.k3x + t.k3z * t.k3z;
  t.k3 = sqrt(t.k3_2);

  t.k1dk2 = t.k1 * t.k2z;
  t.k1dk3 = t.k1 * t.k3z;
  t.k2dk3 = t.k2x * t.k3x + t.k2z * t.k3z;

  const double lp1 = cudeft_spectrum_logp(spec, logk1);
  const double lp2 = cudeft_spectrum_logp(spec, logk2);
  const double lp3 = cudeft_spectrum_logp(spec, 0.5 * log(t.k3_2));
  t.P1 = exp(lp1);
  t.P2 = exp(lp2);
  t.P3 = exp(lp3);
  t.P1P2 = exp(lp1 + lp2);
  t.P1P3 = exp(lp1 + lp3);
  t.P2P3 = exp(lp2 + lp3);

  t.F2_12 = cudeft_pair(t.k1_2, t.k2_2, t.k1dk2).f;
  t.F2_13 = cudeft_pair(t.k1_2, t.k3_2, t.k1dk3).f;
  t.F2_23 = cudeft_pair(t.k2_2, t.k3_2, t.k2dk3).f;

  const double w12 = t.F2_12 * t.P1P2;
  const double w13 = t.F2_13 * t.P1P3;
  const double w23 = t.F2_23 * t.P2P3;
  t.B321_c1 = 12.0 * (w13 + w12);
  t.B321_c2 = 12.0 * (w23 + w12);
  t.B321_c3 = 12.0 * (w23 + w13);
  return t;
}

double cudeft_eval_bispec_tree(const cudeft_triangle *t, int term)
{
  if (term == CUDEFT_BISPEC_0LOOP) {
    return 2.0 * (t->F2_23 * t->P2P3 + t->F2_13 * t->P1P3 + t->F2_12 * t->P1P2);
  }
  if (term == CUDEFT_BISPEC_SOUNDSPEED) {
    return (t->k1_2 + t->k2_2 + t->k3_2) *
           (t->F2_23 * t->P2P3 + t->F2_13 * t->P1P3 + t->F2_12 * t->P1P2);
  }
  if (term == CUDEFT_BISPEC_QUAD1) {
    return 2.0 * (t->k1_2 * t->P2P3 + t->k2_2 * t->P1P3 + t->k3_2 * t->P1P2);
  }
  if (term == CUDEFT_BISPEC_QUAD2) {
    const double e23 = 0.5 * (t->k2_2 + t->k3_2) + 2.0 * t->k2dk3 +
                       0.5 * (t->k2dk3 * t->k2dk3) * (1.0 / t->k2_2 + 1.0 / t->k3_2);
    const double e13 = 0.5 * (t->k1_2 + t->k3_2) + 2.0 * t->k1dk3 +
                       0.5 * (t->k1dk3 * t->k1dk3) * (1.0 / t->k1_2 + 1.0 / t->k3_2);
    const double e12 = 0.5 * (t->k1_2 + t->k2_2) + 2.0 * t->k1dk2 +
                       0.5 * (t->k1dk2 * t->k1dk2) * (1.0 / t->k1_2 + 1.0 / t->k2_2);
    return 2.0 * (e23 * t->P2P3 + e13 * t->P1P3 + e12 * t->P1P2);
  }
  if (term == CUDEFT_BISPEC_QUAD3) {
    const double e23 = (t->k2_2 + t->k2dk3) * (t->k3_2 + t->k2dk3) * t->k2dk3 / (t->k2_2 * t->k3_2);
    const double e13 = (t->k1_2 + t->k1dk3) * (t->k3_2 + t->k1dk3) * t->k1dk3 / (t->k1_2 * t->k3_2);
    const double e12 = (t->k1_2 + t->k1dk2) * (t->k2_2 + t->k1dk2) * t->k1dk2 / (t->k1_2 * t->k2_2);
    return 2.0 * (e23 * t->P2P3 + e13 * t->P1P3 + e12 * t->P1P2);
  }
  return 0.0;
}
