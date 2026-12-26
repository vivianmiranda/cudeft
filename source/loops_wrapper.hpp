// ---------------------------------------------------------------------------
// loops_wrapper.hpp: the C++ functions behind cudeft.p_mm and cudeft.b_mmm
//
// The gap it closes. The functions cudeft_pmm_batch and cudeft_bispec_batch
// of batch.h take structs of pointers and lengths. Python has NumPy arrays.
// This header declares the two C++ functions that connect the two.
// interface.cpp gives them the Python names p_mm_batch and b_mmm_batch.
//
// ARMADILLO AND CARMA
// Armadillo is a C++ library of vectors (arma::Col) and matrices. Here it
// only holds numbers: no linear algebra is done with it. memptr() gives the
// address of the first number, which is what the C code needs.
//
// CARMA is a C++ library that converts between NumPy arrays and Armadillo
// objects, for the calls of pybind11 (interface.cpp):
//   - an argument: CARMA first makes the Python object an array of 64-bit
//     numbers, which copies a list or an array of another type. It then
//     lends the memory of this array to the Armadillo vector, without a
//     copy, if the array is aligned and contiguous. CARMA tests the Fortran
//     order, which for one axis is the same as the C order. CARMA 0.7.0
//     copies another array only if the array owns its memory and can be
//     written, and then puts the copy into that array object, which is the
//     array of the caller if it held 64-bit numbers already. It refuses any
//     other array, such as the strided view x[::2], with a RuntimeError
//     (swap_copy_array of CARMA);
//   - a result: CARMA moves the Armadillo vector to a new vector on the
//     heap, and makes a NumPy array of the shape [n, 1], a column, that
//     shows the memory of this vector without a copy. Armadillo keeps a
//     vector of at most 16 numbers inside the object itself, so the move
//     copies such a small vector.
//
// python/cudeft/__init__.py passes fresh 64-bit copies (_as_1d_f64), which
// are contiguous, aligned and own their memory. CARMA therefore lends every
// argument of more than 16 numbers, and never refuses or changes one. A
// shorter argument is copied into the vector itself: CARMA moves the vector
// that it made into the argument of the call, and Armadillo copies a vector
// of at most 16 numbers when it moves it.
//
// One allocator for both. carma.h tells Armadillo to allocate and free its
// memory with the functions of NumPy (cnalloc.h of CARMA), so that an
// Armadillo object can also free memory that NumPy allocated. It must
// therefore come before the first #include <armadillo> of a file. CARMA
// stops the compilation with an error if the order is wrong.
//
// Who frees a result. The NumPy array of a result does not own its memory.
// It holds a capsule: a small Python object with the address of the
// Armadillo vector and a function that deletes it. When the array is
// freed, the capsule deletes the vector, and Armadillo frees the memory
// with the free function of NumPy.
//
// Results at the exit of Python. While Python exits, the NumPy functions
// that free this memory are no longer there. A result of more than 16
// numbers that is still alive at that moment crashes the exit. p_mm and
// b_mmm therefore copy each result into a plain NumPy array at once, and the
// array of CARMA is freed before they return.
// ---------------------------------------------------------------------------
#ifndef CUDEFT_LOOPS_WRAPPER_HPP
#define CUDEFT_LOOPS_WRAPPER_HPP

// carma.h must come before armadillo (see "One allocator for both" above).
#include <carma.h>
#include <armadillo>  // arma::Col
#include <string>     // std::string of the device

// The namespace cudeft_interface holds the two functions. Their full names
// are cudeft_interface::p_mm_cpp and cudeft_interface::b_mmm_cpp, so they
// cannot clash with a name of another library in the same program.
namespace cudeft_interface
{
// ---------------------------------------------------------------------------
// p_mm_cpp and b_mmm_cpp: the rules for both
//
// No calculation. Each function puts the lengths of the Armadillo vectors
// and the addresses of their numbers into a request struct of structs.h,
// calls the C function of batch.h, and returns the vector of the results.
// The C code checks the numbers (cudeft_check_pmm_request and
// cudeft_check_bispec_request of structs.c). These functions check that the
// vectors that belong together have equal lengths. Python checks the same
// lengths before, and also the names of the terms and the shapes of the
// arrays (python/cudeft/__init__.py).
//
// Borrowed inputs. The vectors borrow the memory of the NumPy arrays of
// p_mm and b_mmm, which are fresh copies of the arrays of the user. A
// vector of at most 16 numbers holds its own copy instead. The C code only
// reads them.
//
// Each vector arrives as a const reference, const arma::Col<double>&. The
// function reads the vector that pybind11 made for the call, without a
// copy, and cannot change it.
//
// The linear spectrum. log_klin and log_plin hold ln k and ln P(k) at nrows
// rows, with k in h/Mpc and P in (Mpc/h)^3:
//   - the rows must be evenly spaced in ln k. The C code refuses a table
//     with other steps (check_spectrum of structs.c);
//   - between two rows the code interpolates a straight line of ln P against
//     ln k. Beyond the first and the last row it continues the first and the
//     last line (source/README.md, section The linear spectrum as a table).
//
// Results. One number for each wavenumber or triangle, in the order of the
// input, with every factor of the integral included. The vector is set to 0
// before the call. The C code returns no error estimate. One line on stderr
// counts the integrals that missed their allowed error (cudeft_warn_missed
// of batch.h).
//
// Errors. Each function throws std::invalid_argument, and pybind11 turns it
// into a Python ValueError, in two cases:
//   - two vectors of one group have different lengths. The message of the
//     exception names the vector and the two lengths (check_length of
//     loops_wrapper.cpp);
//   - the C code refuses the request or fails. It has then written the
//     reason to stderr, in one line (check_status of loops_wrapper.cpp).
// Each function can also throw std::bad_alloc if Armadillo has no memory
// for the vector of the results; pybind11 raises it as a MemoryError.
//
// Thread safety: each function releases the Python interpreter lock during
// the calculation (loops_wrapper.cpp), so other Python threads can run
// meanwhile. The engine keeps no global state.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// One term of the matter power spectrum at every wavenumber:
// cudeft_pmm_batch of batch.h, with Armadillo vectors in place of pointers
// and lengths.
//
// The terms (structs.h; source/README.md, sections The power spectrum at one
// loop and The power spectrum at two loops):
//   - CUDEFT_PMM_1LOOP (1): P22 + P13;
//   - CUDEFT_PMM_2LOOP (2): P15 + P24 + P33a + P33b, which the code names
//     P51, P42, P33a and P33b;
//   - CUDEFT_PMM_QUAD (3): P22 with one F_2 replaced by 1. Times k^2 and a
//     free coefficient, it is a counterterm of two loops.
//
// Side effects: debug messages with spdlog, shown only after
// set_log_level_debug (interface.cpp). On stderr, the line of the C code
// for an error, and one warning line if integrals are above their allowed
// error (cudeft_warn_missed). On the GPU, GPU 0 is the current GPU of the
// calling thread afterwards (cudaSetDevice; batch_gpu.h).
// Thread safety: see the block above.
//
// Parameters:
//   logk_eval    - ln k of the results, k in h/Mpc, in any order [nk]
//   log_plin     - ln P of the linear spectrum, P in (Mpc/h)^3 [nrows]
//   log_klin     - ln k of its rows, evenly spaced, k in h/Mpc [nrows]
//   lambda       - cutoff: the largest loop momentum [h/Mpc], above 1e-4
//   term         - CUDEFT_PMM_1LOOP, CUDEFT_PMM_2LOOP or CUDEFT_PMM_QUAD
//   epsrel       - allowed relative error of every integral
//   epsabs       - allowed absolute error, in the units that epsabs_scale
//                  gives
//   epsabs_scale - true: epsabs in units of P(k) at each k; false: in
//                  (Mpc/h)^3
//   n_calls      - scale of the largest number of samples
//                  (cudeft_make_rounds of batch.c)
//   device       - "auto", "cpu" or "gpu"
//
// Returns:
//   the term at each k of logk_eval [(Mpc/h)^3] [nk]
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// One term of the matter bispectrum of every triangle: cudeft_bispec_batch
// of batch.h, with Armadillo vectors in place of pointers and lengths.
//
// The triangle. k1 lies along the z axis, k2 makes the angle k2_theta with
// k1, and k3 = -k1 - k2 closes the triangle. k2_theta is the angle between
// the two vectors, not the inner angle of the triangle: an equilateral
// triangle has k2_theta = 2 pi/3.
//
// The terms (structs.h; source/README.md, sections The bispectrum and
// Counterterm shapes of the bispectrum):
//   - CUDEFT_BISPEC_1LOOP (1): the one-loop bispectrum, an integral over one
//     loop momentum q. The options apply to this term only;
//   - CUDEFT_BISPEC_0LOOP (0), the tree level, and the counterterm shapes
//     CUDEFT_BISPEC_SOUNDSPEED (2) and CUDEFT_BISPEC_QUAD1 to QUAD3 (3 to 5):
//     formulas without an integral (cudeft_eval_bispec_tree of structs.c).
//     They ignore epsrel, epsabs, epsabs_scale and n_calls, and the C code
//     does not check these four. device must be a valid name.
//
// Side effects: debug messages with spdlog, shown only after
// set_log_level_debug (interface.cpp). On stderr, the line of the C code
// for an error, and one warning line if integrals are above their allowed
// error (cudeft_warn_missed). On the GPU (the one-loop term only), GPU 0 is
// the current GPU of the calling thread afterwards (cudaSetDevice;
// batch_gpu.h).
// Thread safety: see the block above.
//
// Parameters:
//   logk1_eval    - ln k1 of each triangle, k1 in h/Mpc [ntri]
//   logk2_eval    - ln k2 of each triangle, k2 in h/Mpc [ntri]
//   k2_theta_eval - angle between the vectors k1 and k2 [rad] [ntri]
//   log_plin      - ln P of the linear spectrum, P in (Mpc/h)^3 [nrows]
//   log_klin      - ln k of its rows, evenly spaced, k in h/Mpc [nrows]
//   lambda        - cutoff: the largest loop momentum [h/Mpc], above 1e-4
//   term          - one of CUDEFT_BISPEC_0LOOP ... CUDEFT_BISPEC_QUAD3
//   epsrel        - allowed relative error of every integral
//   epsabs        - allowed absolute error, in the units that epsabs_scale
//                   gives
//   epsabs_scale  - true: epsabs in units of |B_tree| of each triangle;
//                   false: in (Mpc/h)^6
//   n_calls       - scale of the largest number of samples
//                   (cudeft_make_rounds of batch.c)
//   device        - "auto", "cpu" or "gpu"
//
// Returns:
//   the term of each triangle [(Mpc/h)^6; the shapes (Mpc/h)^4] [ntri]
// ---------------------------------------------------------------------------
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
