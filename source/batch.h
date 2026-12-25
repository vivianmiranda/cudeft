// ---------------------------------------------------------------------------
// batch.h: the calculation of cudeft, and the parts that the processor and
// the GPU share. Every int function returns CUDEFT_OK, or CUDEFT_ERROR after
// log_error wrote the reason.
// ---------------------------------------------------------------------------
#ifndef CUDEFT_BATCH_H
#define CUDEFT_BATCH_H

#include "structs.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- THE REQUESTS ---

int cudeft_has_batch_gpu(void);  // 1 if a GPU can be used, else 0

int cudeft_pmm_batch(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const char* device,             // "auto", "cpu" or "gpu"
    double* results                 // output [nk]
  );

int cudeft_bispec_batch(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    const char* device,             // "auto", "cpu" or "gpu"
    double* results                 // output [ntri]
  );

// --- SHARED WITH THE GPU ---

void cudeft_make_lattice(
    cudeft_lattice* lattice,        // output
    int ndim,                       // 2, 3 or 5
    uint64_t seed,
    uint64_t round                  // each number gives other shifts
  );

void cudeft_make_uniform_grid(cudeft_grid* grid);

void cudeft_refine_axis(
    double edge[CUDEFT_GRID_NCELLS + 1],         // input and output
    const double cells[CUDEFT_GRID_NCELLS]       // weight of each cell
  );

int cudeft_make_buckets(            // number of buckets, or -1
    const double* logk,             // [nk]
    int nk,
    int* order,                     // output: wavenumbers by size [nk]
    int* first                      // output: first of each bucket [nk + 1]
  );

void cudeft_fill_bucket(
    cudeft_bucket* bucket,          // output
    const double* logk,             // of all wavenumbers of the bucket
    const double* P_k,
    const int* active,              // numbers of the active ones [nactive]
    int nactive,
    const double* adapt_w,          // NULL for 1/P(k)^2
    double log_qmin,
    double log_cutoff
  );

cudeft_rounds cudeft_make_rounds(
    int ndim,                       // 2, 3 or 5
    int n_calls                     // see cudeft_options
  );

uint64_t cudeft_next_goal(
    uint64_t done,
    double max_excess,              // largest error/allowed error
    uint64_t max_points
  );

double cudeft_replicate_error(      // error of the mean
    const double* sums,             // sum of each replicate, stride apart
    int stride,
    uint64_t npoints,               // points of each replicate
    double* value                   // output: the mean
  );

double cudeft_allowed_error(
    double value,
    double epsrel,
    double epsabs
  );

double cudeft_adapt_weight(double allowed);

#ifdef __cplusplus
}
#endif

#endif // CUDEFT_BATCH_H
