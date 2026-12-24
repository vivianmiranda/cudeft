/* Standalone CLI driver for 2-loop matter power spectrum */

#include <cstdio>
#include <iostream>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <omp.h>

#include "matter.cuh"
#include "spt.cuh"
#include "integrate.cuh"

int main() {
  const int evalsize = 10;
  double logk_eval[evalsize];
  {
    const double step_size = (log(1e1) - log(1e-2)) / evalsize;
    for (int i = 0; i < evalsize; i++) {
      logk_eval[i] = log(1e-2) + i * step_size;
    }
  }

  const double lambda = 50.0;
  const int size = 100;
  const double step_size = (log(1e4) - log(1e-5)) / size;
  std::vector<double> h_logk(size), h_logp(size);
  for (int i = 0; i < size; i++) {
    h_logk[i] = log(1e-5) + i * step_size;
    h_logp[i] = -2.2 * h_logk[i];
  }

  int_data shared_idata = int_init(h_logk.data(), h_logp.data(), size, lambda);
  double results[evalsize];

  auto StartTime = std::chrono::system_clock::now();

  const int n_workers = std::min(4, omp_get_max_threads());
  #pragma omp parallel num_threads(n_workers)
  {
    int_data local_idata = shared_idata;
    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    VegasWorkspace ws;

    #pragma omp for schedule(dynamic)
    for (int j = 0; j < evalsize; j++) {
      local_idata.logk1_eval = logk_eval[j];
      results[j] = integrate_2loop(&local_idata, 1.0e-3, 1.0e-3, 100000, stream, true, 10000, 20, &ws);
    }

    cudaStreamSynchronize(stream);
    ws.release();
    cudaStreamDestroy(stream);
  }

  int_free(shared_idata);

  auto StopTime = std::chrono::system_clock::now();
  std::cout << "runtime:" << float(std::chrono::duration_cast<std::chrono::milliseconds>(StopTime - StartTime).count()) << std::endl;

  printf("Spectrum results:\n");
  for (int i = 0; i < evalsize; i++) {
    printf("(logk, P_2L) = (%f, %f)\n", logk_eval[i], results[i]);
  }
  return 0;
}
