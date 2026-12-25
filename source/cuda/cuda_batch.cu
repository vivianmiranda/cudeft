/* ---------------------------------------------------------------------------
 * cuda_batch.cu: NVIDIA CUDA implementation of batch_gpu.h
 *
 * Bridges the pure-C99 API of batch_gpu.h to the batched multi-k / multi-triangle
 * CUDA QMC engine in qmc_batched.cuh (Pass 3: 3-kernel compacted unbiased MLMC,
 * symmetric folded square, smooth antithetic 1-loop/quad, 8-FMA eval_P, cospi).
 * --------------------------------------------------------------------------- */

#include "batch_gpu.h"
#include "qmc_batched.cuh"

extern "C" {
#include "log.c/src/log.h"
}

#include <cuda_runtime.h>
#include <string>
#include <vector>

extern "C" {

int cudeft_gpu_available(void)
{
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return (n > 0) ? 1 : 0;
}

int cudeft_gpu_pmm_batch(const cudeft_pmm_request *req,
                         const cudeft_options *opt,
                         double *results_out)
{
  const char *term_c = cudeft_pmm_term_name(req->term);
  if (!term_c || term_c[0] == '\0') {
    log_error("cudeft (cuda): invalid p_mm term code %d", req->term);
    return -1;
  }
  std::vector<double> results;
  const int status = cudeft_qmc::run_pmm_batched(
      req->log_klin, req->log_plin, req->nrows,
      req->logk_eval, req->nk,
      req->lambda, std::string(term_c),
      opt->epsrel, opt->epsabs, opt->epsabs_scale != 0,
      opt->print_results, opt->n_calls, results);
  if (0 != status) return -1;

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    log_error("cudeft (cuda): CUDA error in p_mm: %s", cudaGetErrorString(err));
    return -1;
  }
  for (int i = 0; i < req->nk; i++) results_out[i] = results[i];
  return 0;
}

int cudeft_gpu_bispec_1loop_batch(const cudeft_bispec_request *req,
                                  const cudeft_options *opt,
                                  double *results_out)
{
  std::vector<double> results;
  const int status = cudeft_qmc::run_bispec_1loop_batched(
      req->log_klin, req->log_plin, req->nrows,
      req->logk1_eval, req->logk2_eval, req->k2_theta_eval, req->ntri,
      req->lambda, opt->epsrel, opt->epsabs, opt->epsabs_scale != 0,
      opt->print_results, opt->n_calls, results);
  if (0 != status) return -1;

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    log_error("cudeft (cuda): CUDA error in b_mmm: %s", cudaGetErrorString(err));
    return -1;
  }
  for (int i = 0; i < req->ntri; i++) results_out[i] = results[i];
  return 0;
}

} /* extern "C" */
