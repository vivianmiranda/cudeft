// ---------------------------------------------------------------------------
// loops_wrapper.cpp: bridges Armadillo/CARMA objects to the C99 engine (batch.h)
//
// Mirrors bias_2L/source/loops_wrapper.cpp:
//   1. Populate C99 request and options structs with borrowed .memptr() pointers.
//   2. Allocate output arma::Col<double> filled with zeros.
//   3. Release Python's GIL and invoke C99 cudeft_pmm_batch / cudeft_bispec_batch.
//   4. Throw std::invalid_argument on non-zero status (details logged on stderr
//      via log.c), or move the result vector directly back to NumPy via CARMA.
// ---------------------------------------------------------------------------

#include "loops_wrapper.hpp"
#include "batch.h"

#include <pybind11/pybind11.h>
#include <spdlog/spdlog.h>

#include <stdexcept>
#include <string_view>
#include <utility>

using vector = arma::Col<double>;
using spdlog::debug;

namespace cudeft_interface {

vector p_mm_cpp(
    const vector& logk_eval,
    const vector& log_plin,
    const vector& log_klin,
    const double lambda,
    const std::string& term,
    const double epsrel,
    const double epsabs,
    const bool epsabs_scale,
    const int print_results,
    const int n_calls,
    const std::string& device)
{
  static constexpr std::string_view fname = "p_mm_cpp";
  debug("{}: begins (nk={}, term={}, device={})", fname, logk_eval.n_elem, term, device);

  const int term_code = cudeft_parse_pmm_term(term.c_str());
  if (term_code < 0) {
    throw std::invalid_argument("cudeft: unknown p_mm term '" + term +
                                "' (expected '1', '2', or 'quad')");
  }
  if (log_klin.n_elem != log_plin.n_elem) {
    throw std::invalid_argument("cudeft: log_klin and log_plin must have equal length");
  }

  cudeft_pmm_request req;
  req.term      = term_code;
  req.lambda    = lambda;
  req.nrows     = static_cast<int>(log_klin.n_elem);
  req.log_klin  = log_klin.memptr();
  req.log_plin  = log_plin.memptr();
  req.nk        = static_cast<int>(logk_eval.n_elem);
  req.logk_eval = logk_eval.memptr();

  cudeft_options opt;
  opt.epsrel        = epsrel;
  opt.epsabs        = epsabs;
  opt.epsabs_scale  = epsabs_scale ? 1 : 0;
  opt.print_results = print_results;
  opt.n_calls       = n_calls;

  vector results(logk_eval.n_elem, arma::fill::zeros);

  int status = 0;
  {
    const pybind11::gil_scoped_release other_threads_can_run;
    status = cudeft_pmm_batch(&req, &opt, device.c_str(), results.memptr());
  }

  if (0 != status) {
    throw std::invalid_argument(
        "cudeft: the calculation stopped. The line \"ERROR\" above, on stderr, gives the reason");
  }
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
    const std::string& term,
    const double epsrel,
    const double epsabs,
    const bool epsabs_scale,
    const int print_results,
    const int n_calls,
    const std::string& device)
{
  static constexpr std::string_view fname = "b_mmm_cpp";
  debug("{}: begins (ntri={}, term={}, device={})", fname, logk1_eval.n_elem, term, device);

  const int term_code = cudeft_parse_bispec_term(term.c_str());
  if (term_code < 0) {
    throw std::invalid_argument(
        "cudeft: unknown b_mmm term '" + term +
        "' (expected '0', '1', 'soundspeed', 'quad1', 'quad2', or 'quad3')");
  }
  if (log_klin.n_elem != log_plin.n_elem) {
    throw std::invalid_argument("cudeft: log_klin and log_plin must have equal length");
  }
  if (logk1_eval.n_elem != logk2_eval.n_elem || logk1_eval.n_elem != k2_theta_eval.n_elem) {
    throw std::invalid_argument(
        "cudeft: logk1_eval, logk2_eval, and k2_theta_eval must have equal length");
  }

  cudeft_bispec_request req;
  req.term          = term_code;
  req.lambda        = lambda;
  req.nrows         = static_cast<int>(log_klin.n_elem);
  req.log_klin      = log_klin.memptr();
  req.log_plin      = log_plin.memptr();
  req.ntri          = static_cast<int>(logk1_eval.n_elem);
  req.logk1_eval    = logk1_eval.memptr();
  req.logk2_eval    = logk2_eval.memptr();
  req.k2_theta_eval = k2_theta_eval.memptr();

  cudeft_options opt;
  opt.epsrel        = epsrel;
  opt.epsabs        = epsabs;
  opt.epsabs_scale  = epsabs_scale ? 1 : 0;
  opt.print_results = print_results;
  opt.n_calls       = n_calls;

  vector results(logk1_eval.n_elem, arma::fill::zeros);

  int status = 0;
  {
    const pybind11::gil_scoped_release other_threads_can_run;
    status = cudeft_bispec_batch(&req, &opt, device.c_str(), results.memptr());
  }

  if (0 != status) {
    throw std::invalid_argument(
        "cudeft: the calculation stopped. The line \"ERROR\" above, on stderr, gives the reason");
  }
  debug("{}: ends", fname);
  return results;
}

} // namespace cudeft_interface
