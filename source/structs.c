// ---------------------------------------------------------------------------
// structs.c: the linear spectrum, the checks of a request, and the bispectrum
// at tree level
// ---------------------------------------------------------------------------
#include "structs.h"
#include "log.c/src/log.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define REAL double
#define SPT(x) x##_double
#define RC(x) (x)
#define IF_LARGER(a, b, x, y) (((a) > (b)) ? (x) : (y))
#define LOG(x) log(x)
#define KERNEL static inline
#include "spt_kernels.h"

#define MIN_LAMBDA 1.0e-4  // the smallest loop momentum [h/Mpc]

// ============================================================================
// [SECTION] LINEAR SPECTRUM
// ============================================================================

int cudeft_spectrum_init(
    cudeft_spectrum* spec,
    const double* log_klin,
    const double* log_plin,
    const int nrows
  )
{
  memset(spec, 0, sizeof(*spec));
  if (nrows < 2 || NULL == log_klin || NULL == log_plin) {
    log_error("cudeft: the linear spectrum needs 2 rows or more, not %d",
              nrows);
    return CUDEFT_ERROR;
  }
  const double range = log_klin[nrows - 1] - log_klin[0];
  if (!(range > 0.0)) {
    log_error("cudeft: log_klin must increase");
    return CUDEFT_ERROR;
  }

  spec->logp  = (double*) malloc((size_t) nrows*sizeof(double));
  spec->p_val = (double*) malloc((size_t) nrows*sizeof(double));
  spec->slope = (double*) malloc((size_t) nrows*sizeof(double));
  if (NULL == spec->logp || NULL == spec->p_val || NULL == spec->slope) {
    log_error("cudeft: no memory for a linear spectrum of %d rows", nrows);
    cudeft_spectrum_free(spec);
    return CUDEFT_ERROR;
  }

  spec->logk0   = log_klin[0];
  spec->dk      = range/(double) (nrows - 1);
  spec->inv_dk  = 1.0/spec->dk;
  spec->max_idx = nrows - 2;
  for (int i=0; i<nrows; i++) {
    spec->logp[i]  = log_plin[i];
    spec->p_val[i] = exp(log_plin[i]);
  }
  for (int i=0; i<nrows-1; i++) {
    spec->slope[i] = (log_plin[i + 1] - log_plin[i])*spec->inv_dk;
  }
  spec->slope[nrows - 1] = spec->slope[nrows - 2];
  return CUDEFT_OK;
}

void cudeft_spectrum_free(cudeft_spectrum* spec)
{
  free(spec->logp);
  free(spec->p_val);
  free(spec->slope);
  memset(spec, 0, sizeof(*spec));
}

double cudeft_spectrum_logp(
    const cudeft_spectrum* spec,
    const double logk
  )
{
  const double x = logk - spec->logk0;
  int i = (int) floor(x*spec->inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec->max_idx) ? spec->max_idx : i;
  return fma(x - (double) i*spec->dk, spec->slope[i], spec->logp[i]);
}

// ============================================================================
// [SECTION] CHECKS OF A REQUEST
// ============================================================================

static int check_spectrum(
    const double lambda,
    const int nrows,
    const double* log_klin,
    const double* log_plin
  )
{
  if (!(lambda > MIN_LAMBDA)) {
    log_error("cudeft: lambda = %g must be larger than %g h/Mpc", lambda,
              MIN_LAMBDA);
    return CUDEFT_ERROR;
  }
  if (nrows < 2 || NULL == log_klin || NULL == log_plin) {
    log_error("cudeft: the linear spectrum needs 2 rows or more, not %d",
              nrows);
    return CUDEFT_ERROR;
  }
  return CUDEFT_OK;
}

static int check_options(const cudeft_options* options)
{
  if (options->epsrel < 0.0 ||
      options->epsabs < 0.0 ||
      (0.0 == options->epsrel && 0.0 == options->epsabs)) {
    log_error("cudeft: epsrel = %g and epsabs = %g must be 0 or larger, and "
              "not both 0", options->epsrel, options->epsabs);
    return CUDEFT_ERROR;
  }
  if (options->n_calls < 1) {
    log_error("cudeft: n_calls = %d must be 1 or larger", options->n_calls);
    return CUDEFT_ERROR;
  }
  return CUDEFT_OK;
}

int cudeft_check_pmm_request(
    const cudeft_pmm_request* request,
    const cudeft_options* options
  )
{
  if (CUDEFT_PMM_1LOOP != request->term &&
      CUDEFT_PMM_2LOOP != request->term &&
      CUDEFT_PMM_QUAD != request->term) {
    log_error("cudeft: unknown term %d of the power spectrum", request->term);
    return CUDEFT_ERROR;
  }
  if (request->nk < 0 || (request->nk > 0 && NULL == request->logk_eval)) {
    log_error("cudeft: %d wavenumbers", request->nk);
    return CUDEFT_ERROR;
  }
  if (CUDEFT_OK != check_spectrum(request->lambda, request->nrows,
                                  request->log_klin, request->log_plin)) {
    return CUDEFT_ERROR;
  }
  return check_options(options);
}

int cudeft_check_bispec_request(
    const cudeft_bispec_request* request,
    const cudeft_options* options
  )
{
  if (request->term < CUDEFT_BISPEC_0LOOP
      || request->term > CUDEFT_BISPEC_QUAD3) {
    log_error("cudeft: unknown term %d of the bispectrum", request->term);
    return CUDEFT_ERROR;
  }
  if (request->ntri < 0 ||
      (request->ntri > 0 && (NULL == request->logk1_eval ||
                             NULL == request->logk2_eval ||
                             NULL == request->k2_theta_eval))) {
    log_error("cudeft: %d triangles", request->ntri);
    return CUDEFT_ERROR;
  }
  if (CUDEFT_OK != check_spectrum(request->lambda, request->nrows,
                                  request->log_klin, request->log_plin)) {
    return CUDEFT_ERROR;
  }
  if (CUDEFT_BISPEC_1LOOP != request->term) {
    return CUDEFT_OK;  // the options are for the integral
  }
  return check_options(options);
}

// ============================================================================
// [SECTION] THE BISPECTRUM AT TREE LEVEL
// ============================================================================

cudeft_triangle cudeft_make_triangle(
    const cudeft_spectrum* spec,
    const double logk1,
    const double logk2,
    const double k2_theta
  )
{
  cudeft_triangle t;
  t.k1  = exp(logk1);
  t.k2  = exp(logk2);
  t.k2x = t.k2*sin(k2_theta);
  t.k2z = t.k2*cos(k2_theta);
  t.k3x = -t.k2x;
  t.k3z = -t.k2z - t.k1;

  t.k1_2  = t.k1*t.k1;
  t.k2_2  = t.k2*t.k2;
  t.k3_2  = t.k3x*t.k3x + t.k3z*t.k3z;
  t.k3    = sqrt(t.k3_2);
  t.k1dk2 = t.k1*t.k2z;
  t.k1dk3 = t.k1*t.k3z;
  t.k2dk3 = t.k2x*t.k3x + t.k2z*t.k3z;

  const double lnP1 = cudeft_spectrum_logp(spec, logk1);
  const double lnP2 = cudeft_spectrum_logp(spec, logk2);
  const double lnP3 = cudeft_spectrum_logp(spec, 0.5*log(t.k3_2));
  t.P1   = exp(lnP1);
  t.P2   = exp(lnP2);
  t.P3   = exp(lnP3);
  t.P1P2 = exp(lnP1 + lnP2);
  t.P1P3 = exp(lnP1 + lnP3);
  t.P2P3 = exp(lnP2 + lnP3);

  const group_double k1 = length_double(t.k1_2);
  const group_double k2 = length_double(t.k2_2);
  const group_double k3 = length_double(t.k3_2);
  t.F2_12 = pair_double(k3, k1, k2, t.k1dk2).f;
  t.F2_13 = pair_double(k2, k1, k3, t.k1dk3).f;
  t.F2_23 = pair_double(k1, k2, k3, t.k2dk3).f;

  const double w12 = t.F2_12*t.P1P2;
  const double w13 = t.F2_13*t.P1P3;
  const double w23 = t.F2_23*t.P2P3;
  t.B321_c1 = 12.0*(w13 + w12);
  t.B321_c2 = 12.0*(w23 + w12);
  t.B321_c3 = 12.0*(w23 + w13);
  return t;
}

// 2 (e23 P2 P3 + e13 P1 P3 + e12 P1 P2)
static double sum_of_pairs(
    const cudeft_triangle* t,
    const double e12,
    const double e13,
    const double e23
  )
{
  return 2.0*(e23*t->P2P3 + e13*t->P1P3 + e12*t->P1P2);
}

// Shapes of the counterterms quad2 and quad3 for the sides a and b
static double quad2_shape(
    const double a2,
    const double b2,
    const double ab
  )
{
  return 0.5*(a2 + b2) + 2.0*ab + 0.5*(ab*ab)*(1.0/a2 + 1.0/b2);
}

static double quad3_shape(
    const double a2,
    const double b2,
    const double ab
  )
{
  return (a2 + ab)*(b2 + ab)*ab/(a2*b2);
}

double cudeft_eval_bispec_tree(
    const cudeft_triangle* t,
    const int term
  )
{
  if (CUDEFT_BISPEC_0LOOP == term) {
    return sum_of_pairs(t, t->F2_12, t->F2_13, t->F2_23);
  }
  if (CUDEFT_BISPEC_SOUNDSPEED == term) {
    return (t->k1_2 + t->k2_2 + t->k3_2)
          *(t->F2_23*t->P2P3 + t->F2_13*t->P1P3 + t->F2_12*t->P1P2);
  }
  if (CUDEFT_BISPEC_QUAD1 == term) {
    return sum_of_pairs(t, t->k3_2, t->k2_2, t->k1_2);
  }
  if (CUDEFT_BISPEC_QUAD2 == term) {
    return sum_of_pairs(t, quad2_shape(t->k1_2, t->k2_2, t->k1dk2),
                           quad2_shape(t->k1_2, t->k3_2, t->k1dk3),
                           quad2_shape(t->k2_2, t->k3_2, t->k2dk3));
  }
  return sum_of_pairs(t, quad3_shape(t->k1_2, t->k2_2, t->k1dk2),
                         quad3_shape(t->k1_2, t->k3_2, t->k1dk3),
                         quad3_shape(t->k2_2, t->k3_2, t->k2dk3));
}
