// ---------------------------------------------------------------------------
// structs.h: the structs and constants of the engine, in plain C99
// ---------------------------------------------------------------------------
#ifndef CUDEFT_STRUCTS_H
#define CUDEFT_STRUCTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUDEFT_OK    0
#define CUDEFT_ERROR 1

#define CUDEFT_PI       3.14159265358979323846
#define CUDEFT_LOG_QMIN (-9.21034037197618273607)  // ln of the smallest loop
                                                   // momentum, 1e-4 h/Mpc

#define CUDEFT_NREP        16  // randomly shifted copies of the lattice
#define CUDEFT_GRID_NCELLS 64  // cells of the importance grid on each axis
#define CUDEFT_MAX_BATCH_K 64  // largest number of wavenumbers in one bucket
#define CUDEFT_MAX_NDIM    5   // largest number of integration variables
#define CUDEFT_NO_ERROR_EXCESS 8.0  // error/allowed error if none is allowed

// Terms of the power spectrum. python/cudeft/__init__.py uses the numbers.
#define CUDEFT_PMM_1LOOP 1     // P22 + P13
#define CUDEFT_PMM_2LOOP 2     // P51 + P42 + P33a + P33b
#define CUDEFT_PMM_QUAD  3     // P22 with one F_2 replaced by 1

// Terms of the bispectrum
#define CUDEFT_BISPEC_0LOOP      0
#define CUDEFT_BISPEC_1LOOP      1
#define CUDEFT_BISPEC_SOUNDSPEED 2
#define CUDEFT_BISPEC_QUAD1      3
#define CUDEFT_BISPEC_QUAD2      4
#define CUDEFT_BISPEC_QUAD3      5

typedef struct
{
  int term;                 // CUDEFT_PMM_*
  double lambda;            // cutoff of the loop momenta [h/Mpc]
  int nrows;                // rows of the linear spectrum
  const double* log_klin;   // ln k, evenly spaced [nrows]
  const double* log_plin;   // ln P(k) [nrows]
  int nk;                   // number of wavenumbers
  const double* logk_eval;  // ln k of the results [nk]
} cudeft_pmm_request;

typedef struct
{
  int term;                     // CUDEFT_BISPEC_*
  double lambda;                // cutoff of the loop momentum [h/Mpc]
  int nrows;                    // rows of the linear spectrum
  const double* log_klin;       // ln k, evenly spaced [nrows]
  const double* log_plin;       // ln P(k) [nrows]
  int ntri;                     // number of triangles
  const double* logk1_eval;     // ln k1 [ntri]
  const double* logk2_eval;     // ln k2 [ntri]
  const double* k2_theta_eval;  // angle between k1 and k2 [rad] [ntri]
} cudeft_bispec_request;

typedef struct
{
  double epsrel;     // allowed relative error
  double epsabs;     // allowed absolute error
  int epsabs_scale;  // 1: epsabs is in units of P(k) or |B_tree|; 0: absolute
  int n_calls;       // scale of the largest number of samples, see
                     // cudeft_make_rounds
} cudeft_options;

typedef struct
{
  double* logp;   // ln P of each row [nrows]
  double* p_val;  // P of each row [nrows]
  double* slope;  // d ln P/d ln k after each row [nrows]
  double logk0;   // ln k of the first row
  double dk;      // spacing in ln k
  double inv_dk;  // 1/dk
  int max_idx;    // last interval, nrows - 2
} cudeft_spectrum;

typedef struct
{
  double k1;       // sides k_i, with k1 along z
  double k2;
  double k3;
  double k1_2;     // k_i^2
  double k2_2;
  double k3_2;
  double k2x;      // components of k2 and k3
  double k2z;
  double k3x;
  double k3z;
  double k1dk2;    // k_i.k_j
  double k1dk3;
  double k2dk3;
  double P1;       // P(k_i)
  double P2;
  double P3;
  double P1P2;     // P(k_i) P(k_j)
  double P1P3;
  double P2P3;
  double F2_12;    // F_2(k_i, k_j)
  double F2_13;
  double F2_23;
  double B321_c1;  // factor of F_3(k_i, q, -q) in the one-loop integrand
  double B321_c2;
  double B321_c3;
} cudeft_triangle;

typedef struct
{
  int ndim;                                       // number of variables
  uint64_t alpha[CUDEFT_MAX_NDIM];                // step, units of 2^-64
  uint64_t shift[CUDEFT_NREP][CUDEFT_MAX_NDIM];   // first point of each
                                                  // replicate, units of 2^-64
} cudeft_lattice;

typedef struct
{
  double edge[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS + 1];  // cell edges, 0 to 1
} cudeft_grid;

typedef struct
{
  int nk;                              // number of active wavenumbers
  double logk[CUDEFT_MAX_BATCH_K];     // ln k
  double k3[CUDEFT_MAX_BATCH_K];       // k^3
  double k6[CUDEFT_MAX_BATCH_K];       // k^6
  double P_k[CUDEFT_MAX_BATCH_K];      // P(k)
  double adapt_w[CUDEFT_MAX_BATCH_K];  // 1/(allowed error)^2
  double lnr_lo;                       // smallest ln r, r = q/k
  double lnr_hi;                       // largest ln r
  double L;                            // lnr_hi - lnr_lo
  double log_qmin;                     // smallest ln q
  double log_cutoff;                   // largest ln q
} cudeft_bucket;

typedef struct
{
  int nadapt;           // rounds that adapt the importance grid
  uint64_t npoints;     // points of a replicate in each of them
  uint64_t first_goal;  // points of a replicate after the first round
  uint64_t max_points;  // largest number of points of a replicate
  uint64_t seed;        // of the shifts of the lattice
} cudeft_rounds;

int cudeft_spectrum_init(     // CUDEFT_OK or CUDEFT_ERROR
    cudeft_spectrum* spec,    // output, freed with cudeft_spectrum_free
    const double* log_klin,   // [nrows]
    const double* log_plin,   // [nrows]
    int nrows
  );

void cudeft_spectrum_free(cudeft_spectrum* spec);

double cudeft_spectrum_logp(  // ln P(k)
    const cudeft_spectrum* spec,
    double logk
  );

int cudeft_check_pmm_request(
    const cudeft_pmm_request* request,
    const cudeft_options* options
  );

int cudeft_check_bispec_request(
    const cudeft_bispec_request* request,
    const cudeft_options* options
  );

cudeft_triangle cudeft_make_triangle(
    const cudeft_spectrum* spec,
    double logk1,
    double logk2,
    double k2_theta           // angle between k1 and k2 [rad]
  );

double cudeft_eval_bispec_tree(
    const cudeft_triangle* t,
    int term                  // CUDEFT_BISPEC_*, not the one-loop term
  );

#ifdef __cplusplus
}
#endif

#endif // CUDEFT_STRUCTS_H
