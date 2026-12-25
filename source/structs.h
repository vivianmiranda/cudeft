#ifndef CUDEFT_STRUCTS_H
#define CUDEFT_STRUCTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * structs.h: plain C99 data structures for cudeft
 *
 * Mirrors bias_2L/source/structs.h: borrowed pointers and lengths from the
 * C++ Armadillo/CARMA wrapper, accuracy options, linear spectrum table, and
 * precomputed bispectrum triangle invariants.
 * --------------------------------------------------------------------------- */

#define CUDEFT_LOG_QMIN (-9.21034037197618273607) /* log(1e-4) */
#define CUDEFT_PI       3.14159265358979323846

#define CUDEFT_PMM_1LOOP 1
#define CUDEFT_PMM_2LOOP 2
#define CUDEFT_PMM_QUAD  3

#define CUDEFT_BISPEC_0LOOP      0
#define CUDEFT_BISPEC_1LOOP      1
#define CUDEFT_BISPEC_SOUNDSPEED 2
#define CUDEFT_BISPEC_QUAD1      3
#define CUDEFT_BISPEC_QUAD2      4
#define CUDEFT_BISPEC_QUAD3      5

typedef struct {
  int term;                /* CUDEFT_PMM_1LOOP, _2LOOP, or _QUAD */
  double lambda;           /* UV momentum cutoff [h/Mpc] */
  int nrows;               /* length of log_klin and log_plin */
  const double *log_klin;  /* uniform grid in ln(k) [nrows] */
  const double *log_plin;  /* ln(P_L(k)) on log_klin [nrows] */
  int nk;                  /* number of evaluation modes */
  const double *logk_eval; /* ln(k) evaluation points [nk] */
} cudeft_pmm_request;

typedef struct {
  int term;                    /* CUDEFT_BISPEC_* */
  double lambda;               /* UV momentum cutoff [h/Mpc] */
  int nrows;                   /* length of log_klin and log_plin */
  const double *log_klin;      /* uniform grid in ln(k) [nrows] */
  const double *log_plin;      /* ln(P_L(k)) on log_klin [nrows] */
  int ntri;                    /* number of triangles */
  const double *logk1_eval;    /* ln(k1) [ntri] */
  const double *logk2_eval;    /* ln(k2) [ntri] */
  const double *k2_theta_eval; /* angle between k1 and k2 [rad] [ntri] */
} cudeft_bispec_request;

typedef struct {
  double epsrel;       /* target relative error */
  double epsabs;       /* target absolute error */
  int epsabs_scale;    /* 1: scale epsabs by P_L(k) or |B_tree|; 0: raw */
  int print_results;   /* verbosity level (0, 1, 2) */
  int n_calls;         /* nominal sample count scaling maxeval */
} cudeft_options;

/* Uniform log-k linear spectrum table with precomputed exp(logP) and slopes */
typedef struct {
  double *logp;  /* ln(P_L[i]) [nrows] */
  double *p_val; /* exp(logP[i]) [nrows] */
  double *slope; /* d(ln P)/d(ln k) on interval i [nrows] */
  double logk0;
  double dk;
  double inv_dk;
  int max_idx;   /* nrows - 2 */
} cudeft_spectrum;

/* Precomputed scalar invariants for one bispectrum triangle (k1 + k2 + k3 = 0) */
typedef struct {
  double k1, k2, k3;
  double k1_2, k2_2, k3_2;
  double k2x, k2z, k3x, k3z;
  double k1dk2, k1dk3, k2dk3;
  double P1, P2, P3;
  double P1P2, P1P3, P2P3;
  double F2_12, F2_13, F2_23;
  double B321_c1, B321_c2, B321_c3;
} cudeft_triangle;

int cudeft_parse_pmm_term(const char *term_str);
int cudeft_parse_bispec_term(const char *term_str);
const char *cudeft_pmm_term_name(int term);
const char *cudeft_bispec_term_name(int term);

int cudeft_spectrum_init(cudeft_spectrum *spec,
                         const double *log_klin,
                         const double *log_plin,
                         int nrows);
void cudeft_spectrum_free(cudeft_spectrum *spec);

int cudeft_check_pmm_request(const cudeft_pmm_request *req,
                             const cudeft_options *opt);
int cudeft_check_bispec_request(const cudeft_bispec_request *req,
                                const cudeft_options *opt);

cudeft_triangle cudeft_make_triangle(const cudeft_spectrum *spec,
                                     double logk1, double logk2,
                                     double k2_theta);
double cudeft_eval_bispec_tree(const cudeft_triangle *t, int term);

#ifdef __cplusplus
}
#endif

#endif /* CUDEFT_STRUCTS_H */
