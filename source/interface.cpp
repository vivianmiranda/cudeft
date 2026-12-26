// ---------------------------------------------------------------------------
// interface.cpp: the Python module _cudeft
//
// No calculation. This file gives Python names to C and C++ functions. The
// calculation is in batch.c and structs.c on the processor, and in
// cuda/cuda_batch.cu on a GPU. python/cudeft/__init__.py checks the
// arguments before it calls this module.
//
// THE PATH OF A CALL
// A call of cudeft.p_mm in Python passes four layers:
//
//   python/cudeft/__init__.py   checks the arguments, copies the arrays
//     -> this module            converts Python objects to C++ objects
//     -> loops_wrapper.cpp      fills the request structs of structs.h
//     -> cudeft_pmm_batch       the calculation (batch.c)
//
// cudeft.b_mmm takes the same path to cudeft_bispec_batch. The results return
// the same way, as NumPy arrays (source/README.md, section The path of one
// call).
//
// PYBIND11
// pybind11 is a C++ library that builds Python modules. PYBIND11_MODULE below
// defines the function that Python runs once, when it imports the module.
// Each m.def in that function adds one Python function to the module:
//   - the first argument is the Python name;
//   - the second is the C or C++ function that the call runs: its address,
//     &name, or a lambda written in place (the banner THE MESSAGES below);
//   - the text is the docstring, which help() shows in Python;
//   - py::arg names the arguments, so that Python can pass them by name.
//
// pybind11 converts the arguments and the result of each call:
//   - a Python int becomes a C int, a Python float or int a C double, and a
//     Python bool a C++ bool. An argument that pybind11 cannot convert, such
//     as an int beyond the range of a C int, gives a TypeError before any C
//     code runs;
//   - a Python str becomes a std::string;
//   - a NumPy array becomes an Armadillo vector, and the reverse, through
//     CARMA (loops_wrapper.hpp explains both libraries).
//
// ERRORS
// The wrapper throws std::invalid_argument, a C++ exception, and pybind11
// turns it into a Python ValueError with the same text. Two cases
// (loops_wrapper.hpp): two vectors of one group have different lengths,
// and the message names them (check_length); or the C code refuses the
// request after it wrote the reason to stderr (check_status).
// ---------------------------------------------------------------------------

// loops_wrapper.hpp comes first: it includes carma.h before Armadillo, as
// CARMA requires. carma.h also teaches pybind11 to convert a NumPy array to
// an arma::Col<double> and back (a type caster), which the two m.def calls
// of the calculations need.
#include "loops_wrapper.hpp"
#include "batch.h"               // cudeft_has_batch_gpu

#include <pybind11/pybind11.h>   // PYBIND11_MODULE, py::arg, py::kw_only
#include <spdlog/spdlog.h>       // spdlog::set_level

// A second, short name of the namespace pybind11: py::arg is pybind11::arg.
namespace py = pybind11;

// ---------------------------------------------------------------------------
// The function that Python runs when it imports the module. It registers the
// four Python functions of the module, one m.def each:
//
//   p_mm_batch, b_mmm_batch   the calculations, through loops_wrapper.cpp;
//   has_batch_gpu             the C function cudeft_has_batch_gpu of batch.h;
//   set_log_level_debug       a lambda that shows the debug messages.
//
// Side effects: none at import, apart from the module object. Each Python
// function has the side effects of the C or C++ function that it runs.
// Thread safety: Python imports a module once, with its interpreter lock.
//
// Parameters:
//   _cudeft - the name of the module. It must be the name of the file that
//             Python imports, the target _cudeft of CMakeLists.txt
//   m       - the module object that the import creates
// ---------------------------------------------------------------------------
PYBIND11_MODULE(_cudeft, m)
{
  // The docstring of the module, which help(cudeft._cudeft) shows.
  m.doc() = "Compiled part of cudeft";

  // --- 1. THE POWER SPECTRUM ---
  // p_mm in python/cudeft/__init__.py calls this function. Its arguments
  // fill the members of cudeft_pmm_request and cudeft_options (structs.h),
  // and name the device. The lengths nrows and nk come from the vectors.
  // loops_wrapper.hpp gives the units and the lengths of every argument.
  //
  // Keyword-only arguments. py::kw_only() makes every argument after it
  // keyword-only: Python must name each one, as in
  // p_mm_batch(logk_eval=..., log_plin=..., ...). A missing or misspelled
  // name gives a TypeError, and two arguments of the same type, such as
  // epsrel and epsabs, can never be swapped by accident.
  //
  // The name lambda_. lambda is a word of the Python language, so a Python
  // argument cannot have this name. The C++ parameter is called lambda.
  m.def("p_mm_batch",
      &cudeft_interface::p_mm_cpp,
      "One loop term of the matter power spectrum at every wavenumber",
      py::kw_only(),
      py::arg("logk_eval"),     // ln k of the results
      py::arg("log_plin"),      // ln P(k) of the linear spectrum
      py::arg("log_klin"),      // ln k of the linear spectrum, evenly spaced
      py::arg("lambda_"),       // cutoff [h/Mpc]
      py::arg("term"),          // CUDEFT_PMM_* of structs.h
      py::arg("epsrel"),        // allowed relative error
      py::arg("epsabs"),        // allowed absolute error
      py::arg("epsabs_scale"),  // True: epsabs in units of P(k)
      py::arg("n_calls"),       // scale of the number of samples
      py::arg("device")         // "auto", "cpu" or "gpu"
    );

  // --- 2. THE BISPECTRUM ---
  // b_mmm in python/cudeft/__init__.py calls this function, with the rules of
  // p_mm_batch. Its arguments fill the members of cudeft_bispec_request and
  // cudeft_options (structs.h), and name the device. The lengths nrows and
  // ntri come from the vectors.
  m.def("b_mmm_batch",
      &cudeft_interface::b_mmm_cpp,
      "One term of the matter bispectrum of every triangle",
      py::kw_only(),
      py::arg("logk1_eval"),     // ln k1 of the triangles
      py::arg("logk2_eval"),     // ln k2
      py::arg("k2_theta_eval"),  // angle between k1 and k2 [rad]
      py::arg("log_plin"),       // ln P(k) of the linear spectrum
      py::arg("log_klin"),       // ln k of the linear spectrum, evenly spaced
      py::arg("lambda_"),        // cutoff [h/Mpc]
      py::arg("term"),           // CUDEFT_BISPEC_* of structs.h
      py::arg("epsrel"),         // allowed relative error
      py::arg("epsabs"),         // allowed absolute error
      py::arg("epsabs_scale"),   // True: epsabs in units of |B_tree|
      py::arg("n_calls"),        // scale of the number of samples
      py::arg("device")          // "auto", "cpu" or "gpu"
    );

  // --- 3. THE INSTALLATION ---
  // The C function itself: it takes no argument and returns a plain int, so
  // pybind11 needs no wrapper. It returns 1 if CMake compiled the GPU code
  // into the module (CUDEFT_GPU=ON) and CUDA counts at least one GPU, else
  // 0. The count comes from cudaGetDeviceCount, so CUDA_VISIBLE_DEVICES
  // changes the answer if it is set before the first CUDA call of the
  // process. device="auto" uses the GPU in the same case.
  m.def("has_batch_gpu", &cudeft_has_batch_gpu,
      "1 if the module contains GPU code and a GPU is present, else 0");

  // --- 4. THE MESSAGES ---
  // More messages. spdlog is the library of the messages of the C++ layer. It
  // shows messages of the level info and higher. After this call it also
  // shows the debug messages, which mark the start of every p_mm_cpp and
  // b_mmm_cpp call and the end of a successful one. The default logger of
  // spdlog writes them to stdout. The messages of the C code (log.c) go to
  // stderr and do not change. The setting holds for the rest of the process.
  //
  // The function is a lambda, a function without a name that is written in
  // place. It takes no argument and returns nothing. The empty brackets []
  // say that it uses no variable of the code around it.
  m.def("set_log_level_debug", []() {
      spdlog::set_level(spdlog::level::debug);
    }, "Show the debug messages of the C++ layer for the rest of the process");
}
