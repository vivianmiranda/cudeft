// ---------------------------------------------------------------------------
// batch_gpu.h: the loop integrals on a GPU, called by batch.c
//
// Two versions. cuda/cuda_batch.cu defines the functions if the package is
// built with CUDEFT_GPU=ON. CMake then defines the macro
// CUDEFT_HAS_BATCH_GPU for batch.c as well. Without it, this header gives
// versions of the functions that refuse every request, so that batch.c
// compiles and links in both builds.
//
// What the GPU shares with the processor. The GPU code calls the shared
// functions of batch.h: it takes the same buckets, lattice and rounds, and
// moves the importance grid with the same rules. source/cuda/README.md
// describes the calculation on the GPU.
//
// Bits. The GPU adds the samples with atomicAdd. atomicAdd lets many GPU
// threads add to one number without losing an addition, but the order of
// the additions follows the timing of the threads and changes from run to
// run. A GPU result therefore changes from run to run, by more than
// rounding, because the sums also move the importance grid, but by much less
// than the requested error. The processor gives the same bits every time
// (source/README.md, section How the bits stay reproducible).
//
// Streams. A stream is the queue in which the GPU executes copies and
// stages, in their order (cuda/cuda_batch.cu, section CUDA FOR A READER WHO
// HAS NEVER USED IT).
//
// The callers. cudeft_pmm_batch and cudeft_bispec_batch of batch.c check the
// request, return early for an empty list, and choose the device. The
// functions below assume a checked request with at least one wavenumber or
// triangle.
//
// Threads. The library keeps no global state, and each call has its own
// memory and its own streams on the GPU. So several threads of the caller
// may call these functions at the same time; calls on one GPU share its
// time and its memory. cudeft_gpu_pmm_batch starts its own OpenMP threads
// (the workers): do not call it from inside an OpenMP parallel region, where
// it would run on one thread.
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

// ---------------------------------------------------------------------------
// 1 if the CUDA runtime finds at least one GPU, else 0. An error of CUDA
// counts as no GPU.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters: none
//
// Returns:
//   1 or 0
// ---------------------------------------------------------------------------
int cudeft_gpu_available(void);  // 1 if CUDA finds a GPU, else 0

// ---------------------------------------------------------------------------
// One term of the power spectrum at every wavenumber of a request, on the
// GPU: the same term, buckets and rules as cudeft_pmm_batch on the
// processor. The buckets are divided among all GPUs.
//
// Side effects: writes results. The GPU memory and streams exist only
// during the call, and nothing is kept between calls. GPU 0 is the current
// GPU of the calling thread afterwards (cudaSetDevice of worker 0).
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no memory. It starts its own OpenMP threads,
// two for each GPU and at most one for each bucket (WORKERS_PER_GPU of
// cuda/structs_cuda.h): do not call it from inside an OpenMP parallel
// region, where it would run on one thread.
//
// Parameters:
//   request - what to compute, already checked, with nk >= 1; only read
//   options - the accuracy and the number of samples; only read
//   results - output: results[i] is the term at logk_eval[i]
//             [(Mpc/h)^3] [nk]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr if CUDA fails or
//   there is no memory
// ---------------------------------------------------------------------------
int cudeft_gpu_pmm_batch(        // CUDEFT_OK or CUDEFT_ERROR
    const cudeft_pmm_request* request,  // what to compute, checked
    const cudeft_options* options,      // accuracy and samples
    double* results                     // output [nk]
  );

// ---------------------------------------------------------------------------
// The one-loop term of the bispectrum for every triangle of a request, on
// the GPU: the same integral and rules as on the processor. The terms
// without an integral never come here.
//
// Side effects: writes results. The GPU memory and stream exist only during
// the call, and nothing is kept between calls. GPU 0 is the current GPU of
// the calling thread afterwards (cudaSetDevice).
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no memory. The call runs on the first GPU
// (number 0) from the thread that calls it, and starts no OpenMP threads.
//
// Parameters:
//   request - what to compute, already checked, with ntri >= 1 and the
//             one-loop term; only read
//   options - the accuracy and the number of samples; only read
//   results - output: results[i] is the term of triangle i
//             [(Mpc/h)^6] [ntri]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr if CUDA fails or
//   there is no memory
// ---------------------------------------------------------------------------
int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,  // what to compute, checked
    const cudeft_options* options,         // accuracy and samples
    double* results                        // output [ntri]
  );

#else

// ---------------------------------------------------------------------------
// The versions of a build without the GPU code.
//
// No GPU. cudeft_gpu_available returns 0, so that the device "auto" of
// batch.c always takes the processor, and the device "gpu" is refused
// before the other two functions are called.
//
// Refused requests. cudeft_gpu_pmm_batch and cudeft_gpu_bispec_1loop_batch
// write a message that says how to install the GPU code, and return
// CUDEFT_ERROR. They do not touch results. (void) x marks an argument that
// is not used, so that the compiler does not warn about it.
//
// static inline. Each file that includes this header gets its own copy of
// the functions, so no two files define the same name.
//
// Side effects: a message on stderr from the two refusing functions.
// Thread safety: any number of threads.
//
// Parameters:
//   request - not used
//   options - not used
//   results - not used
//
// Returns:
//   0 from cudeft_gpu_available, CUDEFT_ERROR from the other two
// ---------------------------------------------------------------------------
static inline int cudeft_gpu_available(void)
{
  return 0;
}

// Refuses the power spectrum: the family block above.
static inline int cudeft_gpu_pmm_batch(
    const cudeft_pmm_request* request,  // not used
    const cudeft_options* options,      // not used
    double* results                     // not used
  )
{
  (void) request;
  (void) options;
  (void) results;
  log_error("cudeft: this package has no GPU code. Install it with "
            "CUDEFT_GPU=ON python -m pip install .");
  return CUDEFT_ERROR;
}

// Refuses the bispectrum: the family block above.
static inline int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,  // not used
    const cudeft_options* options,         // not used
    double* results                        // not used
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
