#ifndef CUDEFT_BATCH_H
#define CUDEFT_BATCH_H

#include "structs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * batch.h: public C99 API of the cudeft numerical engine
 *
 * Mirrors bias_2L/source/batch.h: returns 0 on success and non-zero after
 * writing the reason to stderr via log.c.
 * --------------------------------------------------------------------------- */

int cudeft_has_batch_gpu(void);

int cudeft_pmm_batch(const cudeft_pmm_request *req,
                     const cudeft_options *opt,
                     const char *device,
                     double *results_out);

int cudeft_bispec_batch(const cudeft_bispec_request *req,
                        const cudeft_options *opt,
                        const char *device,
                        double *results_out);

/* Parts of the calculation that the processor and the GPU share */
void cudeft_make_lattice(cudeft_lattice *lattice, int ndim, uint64_t seed, uint64_t round);

void cudeft_make_uniform_grid(cudeft_grid *grid);

void cudeft_refine_axis(double edge[CUDEFT_GRID_NCELLS + 1],
                        const double cells[CUDEFT_GRID_NCELLS]);

int cudeft_make_buckets(const double *logk, int nk, int *order, int *first);

void cudeft_fill_bucket(cudeft_bucket *bucket,
                        const double *logk,
                        const double *P_k,
                        const int *active,
                        int nactive,
                        const double *adapt_w,
                        double log_qmin,
                        double log_cutoff);

double cudeft_replicate_error(const double *sums,
                              int stride,
                              uint64_t npoints,
                              double *value);

double cudeft_allowed_error(double value, double epsrel, double epsabs);

uint64_t cudeft_next_goal(uint64_t done, double max_excess, uint64_t max_points);

#ifdef __cplusplus
}
#endif

#endif /* CUDEFT_BATCH_H */
