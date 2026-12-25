#ifndef CUDEFT_LOOPS_WRAPPER_HPP
#define CUDEFT_LOOPS_WRAPPER_HPP

// ---------------------------------------------------------------------------
// loops_wrapper.hpp: C++ Armadillo/CARMA wrapper over C99 batch.h
//
// Mirrors bias_2L/source/loops_wrapper.hpp:
//   - carma.h is included before <armadillo> so Armadillo uses NumPy's
//     allocator for zero-copy array exchange with Python.
//   - Input vectors borrow NumPy memory via .memptr(); output vectors transfer
//     ownership back to NumPy without copies via std::move.
// ---------------------------------------------------------------------------

#include <carma.h>
#include <armadillo>
#include <string>

namespace cudeft_interface {

arma::Col<double> p_mm_cpp(
    const arma::Col<double>& logk_eval,
    const arma::Col<double>& log_plin,
    const arma::Col<double>& log_klin,
    double lambda,
    const std::string& term,
    double epsrel,
    double epsabs,
    bool epsabs_scale,
    int print_results,
    int n_calls,
    const std::string& device);

arma::Col<double> b_mmm_cpp(
    const arma::Col<double>& logk1_eval,
    const arma::Col<double>& logk2_eval,
    const arma::Col<double>& k2_theta_eval,
    const arma::Col<double>& log_plin,
    const arma::Col<double>& log_klin,
    double lambda,
    const std::string& term,
    double epsrel,
    double epsabs,
    bool epsabs_scale,
    int print_results,
    int n_calls,
    const std::string& device);

} // namespace cudeft_interface

#endif // CUDEFT_LOOPS_WRAPPER_HPP
