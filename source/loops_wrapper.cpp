// ---------------------------------------------------------------------------
// loops_wrapper.cpp: from Armadillo vectors to the request structs of
// structs.h
//
// p_mm_cpp and b_mmm_cpp first check the lengths of the vectors
// (check_length), then do four things each:
//
//   1. describe the request in a cudeft_pmm_request or a
//      cudeft_bispec_request, and the accuracy in a cudeft_options
//      (structs.h, make_options), with pointers to the memory of the
//      Armadillo vectors;
//   2. allocate the vector of the results, which the C code fills;
//   3. call cudeft_pmm_batch or cudeft_bispec_batch (batch.c) without the
//      Python interpreter lock;
//   4. turn a failure into a C++ exception (check_status), or return the
//      results.
//
// No copies in this layer. The structs point to the memory of the
// Armadillo vectors, and the vector of the results becomes a NumPy array
// (loops_wrapper.hpp). Vectors of at most 16 numbers are the exception:
// Armadillo keeps them inside the object, so the moves of CARMA copy such
// an input and such a result. python/cudeft/__init__.py copies the inputs
// before the call and the result after it (source/README.md, FAQ Which
// arrays does a call copy?).
// ---------------------------------------------------------------------------
#include "loops_wrapper.hpp"
// batch.h declares its functions inside extern "C". A C++ compiler adds the
// types of the parameters to the name of a function in the compiled file; a
// C compiler does not. extern "C" makes this file use the plain C names, so
// the linker finds the functions of batch.c.
#include "batch.h"                // cudeft_pmm_batch, cudeft_bispec_batch

#include <pybind11/pybind11.h>    // pybind11::gil_scoped_release
#include <spdlog/spdlog.h>        // spdlog::debug

#include <stdexcept>              // std::invalid_argument
#include <string_view>            // std::string_view

// A short name for the Armadillo type of this file: a column vector of
// 64-bit numbers. debug writes a message of the level debug with the default
// logger of spdlog. The two using lines let the code below write vector and
// debug(...) in place of arma::Col<double> and spdlog::debug(...).
using vector = arma::Col<double>;
using spdlog::debug;

namespace cudeft_interface
{
// ---------------------------------------------------------------------------
// The accuracy settings of one call, in a cudeft_options (structs.h). The
// values pass unchanged. cudeft_check_pmm_request and
// cudeft_check_bispec_request (structs.c) refuse tolerances that are
// negative or not a number, two tolerances of 0 and n_calls below 1. Of the
// bispectrum terms, only the one-loop term checks them, because the others
// have no integral.
//
// The struct stores epsabs_scale as an int, so the C++ bool becomes 1 or 0.
// static gives the function internal linkage: no other file sees its name.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   epsrel       - allowed relative error
//   epsabs       - allowed absolute error
//   epsabs_scale - true: epsabs in units of P(k) or |B_tree|
//   n_calls      - scale of the largest number of samples
//
// Returns:
//   the options, ready for cudeft_pmm_batch or cudeft_bispec_batch
// ---------------------------------------------------------------------------
static cudeft_options make_options(
    const double epsrel,      // allowed relative error
    const double epsabs,      // allowed absolute error
    const bool epsabs_scale,  // true: epsabs in units of P(k) or |B_tree|
    const int n_calls         // scale of the largest number of samples
  )
{
  cudeft_options options;
  options.epsrel       = epsrel;
  options.epsabs       = epsabs;
  options.epsabs_scale = epsabs_scale ? 1 : 0;
  options.n_calls      = n_calls;
  return options;
}

// ---------------------------------------------------------------------------
// Turns the status of the C code into a C++ exception. pybind11 catches the
// exception at the end of the call and raises a Python ValueError with its
// text.
//
// The reason is on stderr, in the line that log_error (log.c) wrote: the
// date and the time, the word "error" in lower case, the file and the line
// where the error occurred (structs.c, batch.c, batch_gpu.h or
// cuda/cuda_batch.cu), and the reason, such as
// "cudeft: n_calls = 0 must be 1 or larger".
//
// Side effects: none if status is CUDEFT_OK; else it throws
// std::invalid_argument.
// Thread safety: any number of threads may call it.
//
// Parameters:
//   status - CUDEFT_OK or CUDEFT_ERROR, as the C code returned it
// ---------------------------------------------------------------------------
static void check_status(const int status)
{
  if (CUDEFT_OK != status) {
    throw std::invalid_argument("cudeft: the calculation stopped. The line "
                                "\"error\" above, on stderr, gives the reason");
  }
}

// ---------------------------------------------------------------------------
// Refuses a vector whose length differs from that of the vector that sets
// the length of the request.
//
// The C code takes one length for each group of arrays (the rows of the
// table, the triangles) and reads every array of the group as far. A shorter
// array would be read past its end.
//
// The message of the exception names the vector and the two lengths, and
// becomes the text of the Python ValueError. std::to_string writes a number
// as text, and + joins two texts.
//
// Side effects: none if the lengths agree; else it throws
// std::invalid_argument.
// Thread safety: any number of threads may call it.
//
// Parameters:
//   name     - name of the vector in the message
//   length   - its number of elements
//   expected - the number of elements of its group
// ---------------------------------------------------------------------------
static void check_length(
    const std::string& name,    // the vector in the message
    const arma::uword length,   // its number of elements
    const arma::uword expected  // the number of elements of its group
  )
{
  if (length != expected) {
    throw std::invalid_argument("cudeft: " + name + " has "
                                + std::to_string(length) + " elements, not "
                                + std::to_string(expected));
  }
}

// ---------------------------------------------------------------------------
// One term of the matter power spectrum at every wavenumber.
// loops_wrapper.hpp explains the arguments, the result and the errors. This
// header says where each argument goes.
//
// Checks. log_plin must be as long as log_klin (check_length).
// cudeft_check_pmm_request (structs.c) checks the numbers.
//
// Side effects: debug messages with spdlog, shown only after
// set_log_level_debug (interface.cpp). On stderr, the line of the C code
// for an error, and one warning line if integrals are above their allowed
// error (cudeft_warn_missed). On the GPU, GPU 0 is the current GPU of the
// calling thread afterwards (cudaSetDevice; batch_gpu.h).
// Thread safety: releases the Python interpreter lock during the
// calculation, so other Python threads run meanwhile.
//
// Parameters:
//   logk_eval    - lent to request.logk_eval; its length is request.nk
//   log_plin     - lent to request.log_plin
//   log_klin     - lent to request.log_klin; its length is request.nrows
//   lambda       - request.lambda [h/Mpc]
//   term         - request.term
//   epsrel       - options.epsrel
//   epsabs       - options.epsabs
//   epsabs_scale - options.epsabs_scale, as 1 or 0
//   n_calls      - options.n_calls
//   device       - passed to cudeft_pmm_batch as a C string: c_str()
//                  points to the characters of device, which live for the
//                  whole call
//
// Returns:
//   the term at each k of logk_eval [(Mpc/h)^3] [nk]
// ---------------------------------------------------------------------------
vector p_mm_cpp(
    const vector& logk_eval,   // ln k of the results [nk]
    const vector& log_plin,    // ln P(k) [nrows]
    const vector& log_klin,    // ln k, evenly spaced [nrows]
    const double lambda,       // cutoff [h/Mpc]
    const int term,            // CUDEFT_PMM_*
    const double epsrel,       // allowed relative error
    const double epsabs,       // allowed absolute error
    const bool epsabs_scale,   // true: epsabs in units of P(k)
    const int n_calls,         // scale of the number of samples
    const std::string& device  // "auto", "cpu" or "gpu"
  )
{
  // The name of this function in the debug messages. A string_view refers to
  // the text of the literal and copies nothing. static constexpr makes it
  // one constant, fixed at compilation, for all calls. In "{}: begins",
  // spdlog writes fname in place of {}.
  static constexpr std::string_view fname = "p_mm_cpp";
  debug("{}: begins", fname);
  check_length("log_plin", log_plin.n_elem, log_klin.n_elem);

  // --- 1. THE REQUEST ---
  // Borrowed memory. cudeft_pmm_request holds lengths and pointers. The
  // pointers refer to the memory of the Armadillo vectors: the memory of the
  // NumPy arrays, or a copy inside the vector for at most 16 numbers
  // (loops_wrapper.hpp). pybind11 keeps these objects alive until the
  // call returns, and the request is a local variable of the call, so every
  // pointer stays valid while it is used. The members are pointers to const:
  // the C code only reads the arrays.
  //
  // Lengths. n_elem is the number of elements of a vector. The structs count
  // with int. The code assumes that every vector has fewer elements than the
  // largest int, 2^31 - 1: the casts do not check this, and a longer vector
  // would give a wrong length.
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

  // --- 2. THE RESULTS ---
  // One number for each wavenumber, in the order of logk_eval. fill::zeros
  // sets every element to 0, so every element is a defined number also if
  // the C code stops early. After a failure, check_status throws below, and
  // the vector is not returned. An empty logk_eval gives an empty vector:
  // the C code still checks the table, the cutoff, the options and the
  // device string, and then returns without a calculation (batch.h, the
  // paragraph An empty list).
  vector results(logk_eval.n_elem, arma::fill::zeros);

  // --- 3. THE CALCULATION ---
  // The Python interpreter lock, also called the GIL (global interpreter
  // lock), lets only one thread run Python code at a time. A thread that
  // holds it for the whole calculation would stop every other Python thread
  // of the process for as long.
  //
  // gil_scoped_release gives the lock up when it is created, and takes it
  // back when it is destroyed at the closing brace. Between the braces the
  // code must not touch any Python object. cudeft_pmm_batch only reads and
  // writes plain C memory, so this holds. status is declared before the
  // braces, so that it outlives them.
  int status;
  {
    const pybind11::gil_scoped_release other_threads_can_run;
    status = cudeft_pmm_batch(&request, &options, device.c_str(),
                              results.memptr());
  }

  // --- 4. THE ANSWER ---
  // The lock is held again here. check_status throws on a failure. return
  // moves the vector out of the function without a copy, and CARMA gives
  // its memory to a NumPy array (loops_wrapper.hpp).
  check_status(status);
  debug("{}: ends", fname);
  return results;
}

// ---------------------------------------------------------------------------
// One term of the matter bispectrum of every triangle. loops_wrapper.hpp
// explains the arguments, the result and the errors. This header says where
// each argument goes. The four steps are those of p_mm_cpp.
//
// Checks. logk2_eval and k2_theta_eval must be as long as logk1_eval, and
// log_plin as long as log_klin (check_length). cudeft_check_bispec_request
// (structs.c) checks the numbers.
//
// Side effects: debug messages with spdlog, shown only after
// set_log_level_debug (interface.cpp). On stderr, the line of the C code
// for an error, and one warning line if integrals are above their allowed
// error (cudeft_warn_missed). On the GPU (the one-loop term only), GPU 0 is
// the current GPU of the calling thread afterwards (cudaSetDevice;
// batch_gpu.h).
// Thread safety: releases the Python interpreter lock during the
// calculation, so other Python threads run meanwhile.
//
// Parameters:
//   logk1_eval    - lent to request.logk1_eval; its length is request.ntri
//   logk2_eval    - lent to request.logk2_eval
//   k2_theta_eval - lent to request.k2_theta_eval [rad]
//   log_plin      - lent to request.log_plin
//   log_klin      - lent to request.log_klin; its length is request.nrows
//   lambda        - request.lambda [h/Mpc]
//   term          - request.term
//   epsrel        - options.epsrel
//   epsabs        - options.epsabs
//   epsabs_scale  - options.epsabs_scale, as 1 or 0
//   n_calls       - options.n_calls
//   device        - passed to cudeft_bispec_batch as a C string, as in
//                   p_mm_cpp
//
// Returns:
//   the term of each triangle [(Mpc/h)^6; the shapes (Mpc/h)^4] [ntri]
// ---------------------------------------------------------------------------
vector b_mmm_cpp(
    const vector& logk1_eval,     // ln k1 [ntri]
    const vector& logk2_eval,     // ln k2 [ntri]
    const vector& k2_theta_eval,  // angle between k1 and k2 [rad] [ntri]
    const vector& log_plin,       // ln P(k) [nrows]
    const vector& log_klin,       // ln k, evenly spaced [nrows]
    const double lambda,          // cutoff [h/Mpc]
    const int term,               // CUDEFT_BISPEC_*
    const double epsrel,          // allowed relative error
    const double epsabs,          // allowed absolute error
    const bool epsabs_scale,      // true: epsabs in units of |B_tree|
    const int n_calls,            // scale of the number of samples
    const std::string& device     // "auto", "cpu" or "gpu"
  )
{
  // The name in the debug messages, as in p_mm_cpp
  static constexpr std::string_view fname = "b_mmm_cpp";
  debug("{}: begins", fname);
  check_length("log_plin", log_plin.n_elem, log_klin.n_elem);
  check_length("logk2_eval", logk2_eval.n_elem, logk1_eval.n_elem);
  check_length("k2_theta_eval", k2_theta_eval.n_elem, logk1_eval.n_elem);

  // --- 1. THE REQUEST ---
  // As in p_mm_cpp: lengths and pointers to the borrowed memory of the
  // vectors.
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

  // --- 2. THE RESULTS ---
  // One number for each triangle, set to 0 before the call.
  vector results(logk1_eval.n_elem, arma::fill::zeros);

  // --- 3. THE CALCULATION ---
  // Without the Python interpreter lock, as in p_mm_cpp.
  int status;
  {
    const pybind11::gil_scoped_release other_threads_can_run;
    status = cudeft_bispec_batch(&request, &options, device.c_str(),
                              results.memptr());
  }

  // --- 4. THE ANSWER ---
  check_status(status);
  debug("{}: ends", fname);
  return results;
}

} // namespace cudeft_interface
