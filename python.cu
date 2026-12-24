/* python bindings */

#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <omp.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
namespace py = pybind11;

#include "interpolator.cuh"
#include "integrate.cuh"
#include "matter.cuh"

//------------------------------------------------------------------------------

#define cudaCheckError()                                                       \
{                                                                              \
  cudaError_t e = cudaGetLastError();                                          \
  if (e != cudaSuccess) {                                                      \
    printf("Cuda failure %s:%d: '%s'\n",                                       \
           __FILE__,                                                           \
           __LINE__,                                                           \
           cudaGetErrorString(e));                                             \
    exit(EXIT_FAILURE);                                                        \
  }                                                                            \
}

static int choose_worker_count(int num_gpus, int n_tasks) {
  int max_omp = omp_get_max_threads();
  // Cap per-GPU worker streams so many-core hosts (64-256 threads) do not
  // oversubscribe a single GPU with redundant contexts/streams.
  int cap = std::max(1, num_gpus * 4);
  return std::max(1, std::min({max_omp, cap, std::max(1, n_tasks)}));
}

//------------------------------------------------------------------------------

py::array_t<double> p_mm(
py::array_t<double>& logk_eval, const int len_logk_eval,
py::array_t<double>& log_plin, py::array_t<double>& log_klin, const int size,
double lambda, std::string term, double epsrel, double epsabs, bool epsabs_scale,
int print_results, int n_calls) {

  std::vector<double> results(len_logk_eval, 0.0);
  if (len_logk_eval <= 0) {
    return py::array_t<double>(0);
  }

  int num_gpus = 0;
  cudaGetDeviceCount(&num_gpus);

  auto buf_log_klin  = log_klin.unchecked<1>();
  auto buf_log_plin  = log_plin.unchecked<1>();
  auto buf_logk_eval = logk_eval.unchecked<1>();

  std::vector<double> h_logk(size);
  std::vector<double> h_logp(size);
  std::vector<double> h_logk_eval(len_logk_eval);
  for (int i = 0; i < size; i++) {
    h_logk[i] = buf_log_klin(i);
    h_logp[i] = buf_log_plin(i);
  }
  for (int i = 0; i < len_logk_eval; i++) {
    h_logk_eval[i] = buf_logk_eval(i);
  }

  // Host spectrum for fast O(1) P_lin(k) lookup (fixes baseline /size bug -> /(size-1))
  int_data host_spec = int_init_host(h_logk.data(), h_logp.data(), size, lambda);

  {
    py::gil_scoped_release release;

    // Allocate one shared read-only GPU spectrum table per GPU (not per thread!)
    std::vector<int_data> gpu_idata(num_gpus);
    for (int g = 0; g < num_gpus; g++) {
      cudaSetDevice(g);
      gpu_idata[g] = int_init(h_logk.data(), h_logp.data(), size, lambda);
    }

    const bool print_chi2 = (print_results >= 2);
    const int n_workers = choose_worker_count(num_gpus, len_logk_eval);

    #pragma omp parallel num_threads(n_workers)
    {
      const int thread_id = omp_get_thread_num();
      const int gpu_id = thread_id % num_gpus;
      cudaSetDevice(gpu_id);

      int_data local_idata = gpu_idata[gpu_id];
      cudaStream_t stream;
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

      VegasWorkspace ws;

      #pragma omp for schedule(dynamic)
      for (int i = 0; i < len_logk_eval; i++) {
        local_idata.logk1_eval = h_logk_eval[i];

        if (print_results >= 1) {
          printf("k[%d] = %f\n", i, exp(h_logk_eval[i]));
        }

        double _epsabs = epsabs;
        if (epsabs_scale) {
          _epsabs = epsabs * exp(lin_interp(&host_spec, h_logk_eval[i]));
          if (print_results >= 2) { printf("epsabs = %f\n", _epsabs); }
        }

        if ("1" == term) {
          results[i] = integrate_1loop(&local_idata, epsrel, _epsabs, n_calls, stream, print_chi2, 5000, 5, &ws);
        } else if ("2" == term) {
          results[i] = integrate_2loop(&local_idata, epsrel, _epsabs, n_calls, stream, print_chi2, 10000, 20, &ws);
        } else if ("quad" == term) {
          results[i] = integrate_quad(&local_idata, epsrel, _epsabs, n_calls, stream, print_chi2, 5000, 5, &ws);
        } else {
          printf("Term not allowed\n");
        }
      }

      cudaStreamSynchronize(stream);
      ws.release();
      cudaStreamDestroy(stream);
    }

    for (int g = 0; g < num_gpus; g++) {
      cudaSetDevice(g);
      int_free(gpu_idata[g]);
    }
  }

  int_free_host(host_spec);
  return py::array_t<double>(len_logk_eval, results.data());
}

//------------------------------------------------------------------------------

py::array_t<double> b_mmm(
py::array_t<double>& logk1_eval, py::array_t<double>& logk2_eval,
py::array_t<double>& k2_theta_eval,
const int len_logk_eval,
py::array_t<double>& log_plin, py::array_t<double>& log_klin, const int size,
double lambda, std::string term, double epsrel, double epsabs, bool epsabs_scale,
int print_results, int n_calls) {

  std::vector<double> results(len_logk_eval, 0.0);
  if (len_logk_eval <= 0) {
    return py::array_t<double>(0);
  }

  auto buf_log_klin      = log_klin.unchecked<1>();
  auto buf_log_plin      = log_plin.unchecked<1>();
  auto buf_logk1_eval    = logk1_eval.unchecked<1>();
  auto buf_logk2_eval    = logk2_eval.unchecked<1>();
  auto buf_k2_theta_eval = k2_theta_eval.unchecked<1>();

  std::vector<double> h_logk(size);
  std::vector<double> h_logp(size);
  std::vector<double> h_k1(len_logk_eval), h_k2(len_logk_eval), h_th(len_logk_eval);
  for (int i = 0; i < size; i++) {
    h_logk[i] = buf_log_klin(i);
    h_logp[i] = buf_log_plin(i);
  }
  for (int i = 0; i < len_logk_eval; i++) {
    h_k1[i] = buf_logk1_eval(i);
    h_k2[i] = buf_logk2_eval(i);
    h_th[i] = buf_k2_theta_eval(i);
  }

  int_data host_spec = int_init_host(h_logk.data(), h_logp.data(), size, lambda);

  // Fast host-only path for all 0-loop tree / counterterm bispectrum evaluations!
  if (term != "1") {
    {
      py::gil_scoped_release release;
      for (int i = 0; i < len_logk_eval; i++) {
        host_spec.logk1_eval = h_k1[i];
        host_spec.logk2_eval = h_k2[i];
        host_spec.k2_theta   = h_th[i];
        if (print_results >= 1) {
          printf("k1[%d] = %f, k2[%d] = %f, k2theta[%d] = %f\n",
                 i, exp(h_k1[i]), i, exp(h_k2[i]), i, h_th[i]);
        }
        if ("0" == term)               results[i] = bispectrum_0loop(&host_spec);
        else if ("soundspeed" == term) results[i] = bispectrum_soundspeed_0loop(&host_spec);
        else if ("quad1" == term)      results[i] = bispectrum_quadratic1_0loop(&host_spec);
        else if ("quad2" == term)      results[i] = bispectrum_quadratic2_0loop(&host_spec);
        else if ("quad3" == term)      results[i] = bispectrum_quadratic3_0loop(&host_spec);
      }
    }
    int_free_host(host_spec);
    return py::array_t<double>(len_logk_eval, results.data());
  }

  int num_gpus = 0;
  cudaGetDeviceCount(&num_gpus);

  {
    py::gil_scoped_release release;

    std::vector<int_data> gpu_idata(num_gpus);
    for (int g = 0; g < num_gpus; g++) {
      cudaSetDevice(g);
      gpu_idata[g] = int_init(h_logk.data(), h_logp.data(), size, lambda);
    }

    const bool print_chi2 = (print_results > 1);
    const int n_workers = choose_worker_count(num_gpus, len_logk_eval);

    #pragma omp parallel num_threads(n_workers)
    {
      const int thread_id = omp_get_thread_num();
      const int gpu_id = thread_id % num_gpus;
      cudaSetDevice(gpu_id);

      int_data local_idata = gpu_idata[gpu_id];
      int_data local_host  = host_spec;
      cudaStream_t stream;
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

      VegasWorkspace ws;

      #pragma omp for schedule(dynamic)
      for (int i = 0; i < len_logk_eval; i++) {
        local_idata.logk1_eval = h_k1[i];
        local_idata.logk2_eval = h_k2[i];
        local_idata.k2_theta   = h_th[i];

        if (print_results >= 1) {
          printf("k1[%d] = %f, k2[%d] = %f, k2theta[%d] = %f\n",
                 i, exp(h_k1[i]), i, exp(h_k2[i]), i, h_th[i]);
        }

        double _epsabs = epsabs;
        if (epsabs_scale) {
          local_host.logk1_eval = h_k1[i];
          local_host.logk2_eval = h_k2[i];
          local_host.k2_theta   = h_th[i];
          _epsabs = epsabs * std::abs(bispectrum_0loop(&local_host));
          if (print_results >= 2) { printf("epsabs = %f\n", _epsabs); }
        }

        results[i] = integrate_bispectrum_1loop(&local_idata, epsrel, _epsabs, n_calls, stream, print_chi2, 100000, 5, &ws);
      }

      cudaStreamSynchronize(stream);
      ws.release();
      cudaStreamDestroy(stream);
    }

    for (int g = 0; g < num_gpus; g++) {
      cudaSetDevice(g);
      int_free(gpu_idata[g]);
    }
  }

  int_free_host(host_spec);
  return py::array_t<double>(len_logk_eval, results.data());
}

PYBIND11_MODULE(pycudeft, m) {
  m.def("p_mm", &p_mm, "Computes matter-matter power spectrum",
        py::arg("logk_eval"), py::arg("len_logk_eval"),
        py::arg("log_plin"), py::arg("log_klin"), py::arg("size"),
        py::arg("lambda"), py::arg("term"),
        py::arg("epsrel") = 1e-3, py::arg("epsabs") = 1e-12,
        py::arg("epsabs_scale") = true, py::arg("print_results") = 0,
        py::arg("n_calls") = 100000,
        py::return_value_policy::move);
  m.def("b_mmm", &b_mmm, "Computes matter-matter-matter bispectrum",
        py::arg("logk1_eval"), py::arg("logk2_eval"), py::arg("k2_theta_eval"),
        py::arg("len_logk_eval"),
        py::arg("log_plin"), py::arg("log_klin"), py::arg("size"),
        py::arg("lambda"), py::arg("term"),
        py::arg("epsrel") = 1e-3, py::arg("epsabs") = 1e-12,
        py::arg("epsabs_scale") = true, py::arg("print_results") = 0,
        py::arg("n_calls") = 100000,
        py::return_value_policy::move);
}
