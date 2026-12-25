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

#ifdef __cplusplus
}
#endif

#endif /* CUDEFT_BATCH_H */
