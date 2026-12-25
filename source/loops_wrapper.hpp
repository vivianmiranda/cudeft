// ---------------------------------------------------------------------------
// loops_wrapper.hpp: the calls of batch.h with Armadillo arrays. CARMA turns
// NumPy arrays into them without a copy (carma.h comes before armadillo).
// ---------------------------------------------------------------------------
#ifndef CUDEFT_LOOPS_WRAPPER_HPP
#define CUDEFT_LOOPS_WRAPPER_HPP

#include <carma.h>
#include <armadillo>
#include <string>

namespace cudeft_interface
{
arma::Col<double> p_mm_cpp(
    const arma::Col<double>& logk_eval,  // ln k of the results [nk]
    const arma::Col<double>& log_plin,   // ln P(k) [nrows]
    const arma::Col<double>& log_klin,   // ln k, evenly spaced [nrows]
    const double lambda,                 // cutoff [h/Mpc]
    const int term,                      // CUDEFT_PMM_*
    const double epsrel,                 // allowed relative error
    const double epsabs,                 // allowed absolute error
    const bool epsabs_scale,             // true: epsabs in units of P(k)
    const int n_calls,                   // scale of the number of samples
    const std::string& device            // "auto", "cpu" or "gpu"
  );

arma::Col<double> b_mmm_cpp(
    const arma::Col<double>& logk1_eval,     // ln k1 [ntri]
    const arma::Col<double>& logk2_eval,     // ln k2 [ntri]
    const arma::Col<double>& k2_theta_eval,  // angle of k1 and k2 [rad] [ntri]
    const arma::Col<double>& log_plin,       // ln P(k) [nrows]
    const arma::Col<double>& log_klin,       // ln k, evenly spaced [nrows]
    const double lambda,                     // cutoff [h/Mpc]
    const int term,                          // CUDEFT_BISPEC_*
    const double epsrel,                     // allowed relative error
    const double epsabs,                     // allowed absolute error
    const bool epsabs_scale,                 // true: in units of |B_tree|
    const int n_calls,                       // scale of the number of samples
    const std::string& device                // "auto", "cpu" or "gpu"
  );

} // namespace cudeft_interface
#endif // CUDEFT_LOOPS_WRAPPER_HPP
