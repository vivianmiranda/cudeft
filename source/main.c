/* Standalone pure-C99 CLI driver for 2-loop matter power spectrum */
#define _POSIX_C_SOURCE 199309L

#include "batch.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(int argc, char **argv)
{
  const char *device = "auto";
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--cpu") == 0) device = "cpu";
    else if (strcmp(argv[i], "--gpu") == 0) device = "gpu";
  }

  const int evalsize = 10;
  double logk_eval[10];
  {
    const double step = (log(1e1) - log(1e-2)) / (double)evalsize;
    for (int i = 0; i < evalsize; i++) {
      logk_eval[i] = log(1e-2) + (double)i * step;
    }
  }

  const int size = 100;
  double h_logk[100], h_logp[100];
  {
    const double step = (log(1e4) - log(1e-5)) / (double)size;
    for (int i = 0; i < size; i++) {
      h_logk[i] = log(1e-5) + (double)i * step;
      h_logp[i] = -2.2 * h_logk[i];
    }
  }

  cudeft_pmm_request req;
  req.term      = CUDEFT_PMM_2LOOP;
  req.lambda    = 50.0;
  req.nrows     = size;
  req.log_klin  = h_logk;
  req.log_plin  = h_logp;
  req.nk        = evalsize;
  req.logk_eval = logk_eval;

  cudeft_options opt;
  opt.epsrel        = 1.0e-3;
  opt.epsabs        = 1.0e-3;
  opt.epsabs_scale  = 0;
  opt.print_results = 2;
  opt.n_calls       = 100000;

  double results[10];
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);

  const int status = cudeft_pmm_batch(&req, &opt, device, results);

  clock_gettime(CLOCK_MONOTONIC, &t1);
  if (status != 0) {
    fprintf(stderr, "cudeft failed with status %d\n", status);
    return 1;
  }

  const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 +
                    (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
  printf("runtime:%.0f\n", ms);
  printf("Spectrum results:\n");
  for (int i = 0; i < evalsize; i++) {
    printf("(logk, P_2L) = (%f, %f)\n", logk_eval[i], results[i]);
  }
  return 0;
}
