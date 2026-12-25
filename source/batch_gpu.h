#ifndef CUDEFT_BATCH_GPU_H
#define CUDEFT_BATCH_GPU_H

#include "structs.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CUDEFT_HAS_BATCH_GPU
#include "log.c/src/log.h"
#endif

/* ---------------------------------------------------------------------------
 * batch_gpu.h: GPU dispatch interface for batch.c (mirrors bias_2L/source/batch_gpu.h)
 *
 * When built with CUDEFT_GPU=ON (CUDEFT_HAS_BATCH_GPU defined), source/cuda/cuda_batch.cu
 * provides the CUDA implementation. Otherwise this header supplies inline stubs.
 * --------------------------------------------------------------------------- */

#ifdef CUDEFT_HAS_BATCH_GPU

int cudeft_gpu_available(void);

int cudeft_gpu_pmm_batch(const cudeft_pmm_request *req,
                         const cudeft_options *opt,
                         double *results_out);

int cudeft_gpu_bispec_1loop_batch(const cudeft_bispec_request *req,
                                  const cudeft_options *opt,
                                  double *results_out);

#else

static inline int cudeft_gpu_available(void)
{
  return 0;
}

static inline int cudeft_gpu_pmm_batch(const cudeft_pmm_request *req,
                                       const cudeft_options *opt,
                                       double *results_out)
{
  (void)req;
  (void)opt;
  (void)results_out;
  log_error("cudeft: device='gpu' requested, but this module was built without CUDA "
            "(reinstall with CUDEFT_GPU=ON pip install .)");
  return -1;
}

static inline int cudeft_gpu_bispec_1loop_batch(const cudeft_bispec_request *req,
                                                const cudeft_options *opt,
                                                double *results_out)
{
  (void)req;
  (void)opt;
  (void)results_out;
  log_error("cudeft: device='gpu' requested, but this module was built without CUDA "
            "(reinstall with CUDEFT_GPU=ON pip install .)");
  return -1;
}

#endif /* CUDEFT_HAS_BATCH_GPU */

#ifdef __cplusplus
}
#endif

#endif /* CUDEFT_BATCH_GPU_H */
