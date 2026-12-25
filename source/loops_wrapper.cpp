// ---------------------------------------------------------------------------
// loops_wrapper.cpp: puts the pointers of the arrays into the structs of
// structs.h and calls batch.c. There is no calculation here.
// ---------------------------------------------------------------------------
#include "loops_wrapper.hpp"
#include "batch.h"

#include <pybind11/pybind11.h>
#include <spdlog/spdlog.h>

#include <stdexcept>
#include <string_view>

using vector = arma::Col<double>;
using spdlog::debug;

namespace cudeft_interface
{
static cudeft_options make_options(
    const double epsrel,
    const double epsabs,
    const bool epsabs_scale,
    const int n_calls
  )
{
  cudeft_options options;
  options.epsrel       = epsrel;
  options.epsabs       = epsabs;
  options.epsabs_scale = epsabs_scale ? 1 : 0;
  options.n_calls      = n_calls;
  return options;
}

static void check_status(const int status)
{
  if (CUDEFT_OK != status) {
    throw std::invalid_argument("cudeft: the calculation stopped. The line "
                                "\"ERROR\" above, on stderr, gives the reason");
  }
}

vector p_mm_cpp(
    const vector& logk_eval,
    const vector& log_plin,
    const vector& log_klin,
    const double lambda,
    const int term,
    const double epsrel,
    const double epsabs,
    const bool epsabs_scale,
    const int n_calls,
    const std::string& device
  )
{
  static constexpr std::string_view fname = "p_mm_cpp";
  debug("{}: begins", fname);

  cudeft_pmm_request request;
  request.term      = term;
  request.lambda    = lambda;
  request.nrows     = static_cast<int>(log_klin.n_elem);
  request.log_klin  = log_klin.memptr();
  request.log_plin  = log_plin.memptr();
  request.nk        = static_cast<int>(logk_eval.n_elem);
  request.logk_eval = logk_eval.memptr();
  const cudeft_options options = make_options(epsrel, epsabs, epsabs_scale,
                                              n_calls);

  vector results(logk_eval.n_elem, arma::fill::zeros);
  int status;
  {
    const pybind11::gil_scoped_release other_threads_can_run;
    status = cudeft_pmm_batch(&request, &options, device.c_str(),
                              results.memptr());
  }
  check_status(status);
  debug("{}: ends", fname);
  return results;
}

vector b_mmm_cpp(
    const vector& logk1_eval,
    const vector& logk2_eval,
    const vector& k2_theta_eval,
    const vector& log_plin,
    const vector& log_klin,
    const double lambda,
    const int term,
    const double epsrel,
    const double epsabs,
    const bool epsabs_scale,
    const int n_calls,
    const std::string& device
  )
{
  static constexpr std::string_view fname = "b_mmm_cpp";
  debug("{}: begins", fname);

  cudeft_bispec_request request;
  request.term          = term;
  request.lambda        = lambda;
  request.nrows         = static_cast<int>(log_klin.n_elem);
  request.log_klin      = log_klin.memptr();
  request.log_plin      = log_plin.memptr();
  request.ntri          = static_cast<int>(logk1_eval.n_elem);
  request.logk1_eval    = logk1_eval.memptr();
  request.logk2_eval    = logk2_eval.memptr();
  request.k2_theta_eval = k2_theta_eval.memptr();
  const cudeft_options options = make_options(epsrel, epsabs, epsabs_scale,
                                              n_calls);

  vector results(logk1_eval.n_elem, arma::fill::zeros);
  int status;
  {
    const pybind11::gil_scoped_release other_threads_can_run;
    status = cudeft_bispec_batch(&request, &options, device.c_str(),
                              results.memptr());
  }
  check_status(status);
  debug("{}: ends", fname);
  return results;
}

} // namespace cudeft_interface
