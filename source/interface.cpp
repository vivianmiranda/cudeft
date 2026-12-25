// ---------------------------------------------------------------------------
// interface.cpp: the Python module _cudeft. There is no calculation here.
// ---------------------------------------------------------------------------
#include "loops_wrapper.hpp"
#include "batch.h"

#include <pybind11/pybind11.h>
#include <spdlog/spdlog.h>

namespace py = pybind11;

PYBIND11_MODULE(_cudeft, m)
{
  m.doc() = "Compiled part of cudeft";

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

  m.def("has_batch_gpu", &cudeft_has_batch_gpu,
      "1 if the module contains GPU code and a GPU is present, else 0");

  m.def("set_log_level_debug", []() {
      spdlog::set_level(spdlog::level::debug);
    });
}
