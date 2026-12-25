// ---------------------------------------------------------------------------
// batch_gpu.h: the loop integrals on a GPU, called by batch.c
//
// cuda/cuda_batch.cu defines the functions if the package is built with
// CUDEFT_GPU=ON, which defines CUDEFT_HAS_BATCH_GPU. Without it, this header
// gives functions that refuse the request.
// ---------------------------------------------------------------------------
#ifndef CUDEFT_BATCH_GPU_H
#define CUDEFT_BATCH_GPU_H

#include "structs.h"
#ifndef CUDEFT_HAS_BATCH_GPU
  #include "log.c/src/log.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifdef CUDEFT_HAS_BATCH_GPU

int cudeft_gpu_available(void);  // 1 if CUDA finds a GPU, else 0

int cudeft_gpu_pmm_batch(        // CUDEFT_OK or CUDEFT_ERROR
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    double* results              // output [nk]
  );

int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    double* results              // output [ntri]
  );

#else

static inline int cudeft_gpu_available(void)
{
  return 0;
}

static inline int cudeft_gpu_pmm_batch(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    double* results
  )
{
  (void) request;
  (void) options;
  (void) results;
  log_error("cudeft: this package has no GPU code. Install it with "
            "CUDEFT_GPU=ON python -m pip install .");
  return CUDEFT_ERROR;
}

static inline int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    double* results
  )
{
  (void) request;
  (void) options;
  (void) results;
  log_error("cudeft: this package has no GPU code. Install it with "
            "CUDEFT_GPU=ON python -m pip install .");
  return CUDEFT_ERROR;
}

#endif // CUDEFT_HAS_BATCH_GPU

#ifdef __cplusplus
}
#endif

#endif // CUDEFT_BATCH_GPU_H
