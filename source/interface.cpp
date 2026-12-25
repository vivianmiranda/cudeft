// ---------------------------------------------------------------------------
// interface.cpp: thin pybind11 Python module for cudeft
//
// Mirrors bias_2L/source/interface.cpp: performs no calculation; exposes the
// Armadillo/CARMA C++ wrappers (loops_wrapper.hpp) and C99 metadata functions
// (batch.h) to python/cudeft/__init__.py.
// ---------------------------------------------------------------------------

#include "loops_wrapper.hpp"
#include "batch.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <spdlog/spdlog.h>

namespace py = pybind11;

PYBIND11_MODULE(_cudeft, m)
{
  m.doc() = "Compiled C99 + Armadillo/CARMA engine of cudeft";

  m.def("p_mm_batch",
        &cudeft_interface::p_mm_cpp,
        "Compute 1-loop, quadratic, or 2-loop matter power spectrum.",
        py::kw_only(),
        py::arg("logk_eval"),
        py::arg("log_plin"),
        py::arg("log_klin"),
        py::arg("lambda_"),
        py::arg("term"),
        py::arg("epsrel"),
        py::arg("epsabs"),
        py::arg("epsabs_scale"),
        py::arg("print_results"),
        py::arg("n_calls"),
        py::arg("device"));

  m.def("b_mmm_batch",
        &cudeft_interface::b_mmm_cpp,
        "Compute tree, counterterm, or 1-loop matter bispectrum.",
        py::kw_only(),
        py::arg("logk1_eval"),
        py::arg("logk2_eval"),
        py::arg("k2_theta_eval"),
        py::arg("log_plin"),
        py::arg("log_klin"),
        py::arg("lambda_"),
        py::arg("term"),
        py::arg("epsrel"),
        py::arg("epsabs"),
        py::arg("epsabs_scale"),
        py::arg("print_results"),
        py::arg("n_calls"),
        py::arg("device"));

  m.def("has_batch_gpu",
        &cudeft_has_batch_gpu,
        "1 if compiled with CUDA and a CUDA GPU is available, else 0");

  m.def("set_log_level_debug", []() {
    spdlog::set_level(spdlog::level::debug);
  });
}
