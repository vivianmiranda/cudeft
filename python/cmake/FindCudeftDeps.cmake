# Find the libraries that cudeft needs (mirrors bias_2L/python/cmake/FindBias2LDeps.cmake).
#
#   Armadillo, CARMA   zero-copy NumPy <-> C++ arrays (loops_wrapper.hpp)
#   spdlog             C++ layer debug/info logging (interface.cpp, loops_wrapper.cpp)
#   SIMDe              vector instructions of the C code (kernel_types.h)
#   OpenMP             multi-core CPU parallelism (batch.c)
#   pybind11           Python extension bindings (interface.cpp)

if(IS_DIRECTORY "$ENV{CONDA_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
if(IS_DIRECTORY "$ENV{ROOTDIR}/.local")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROOTDIR}/.local")
endif()

find_package(Python 3.10...<3.13 REQUIRED
  COMPONENTS Interpreter Development.Module NumPy)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_package(spdlog CONFIG REQUIRED)
find_path(ARMADILLO_INCLUDE_DIR armadillo REQUIRED)
find_path(CARMA_INCLUDE_DIR carma.h)
find_path(SIMDE_INCLUDE_DIR simde/x86/avx2.h
  HINTS "$ENV{ROOTDIR}/external_modules/code/simde")

# The headers of CARMA and SIMDe are downloaded if they are missing. An absent
# SOURCE_SUBDIR makes CMake download a project without building it.
if(CUDEFT_ALLOW_FETCHCONTENT)
  include(FetchContent)
  if(NOT CARMA_INCLUDE_DIR)
    FetchContent_Declare(carma_headers GIT_TAG v0.7.0 SOURCE_SUBDIR absent
      GIT_REPOSITORY https://github.com/RUrlus/carma.git)
    FetchContent_MakeAvailable(carma_headers)
    configure_file("${carma_headers_SOURCE_DIR}/include/carma"
      "${CMAKE_CURRENT_BINARY_DIR}/carma/carma.h" COPYONLY)
    set(CARMA_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/carma"
      "${carma_headers_SOURCE_DIR}/include")
  endif()
  if(NOT SIMDE_INCLUDE_DIR)
    # The revision of version 0.8.2
    FetchContent_Declare(simde_headers SOURCE_SUBDIR absent
      GIT_TAG 71fd833d9666141edcd1d3c109a80e228303d8d7
      GIT_REPOSITORY https://github.com/simd-everywhere/simde.git)
    FetchContent_MakeAvailable(simde_headers)
    set(SIMDE_INCLUDE_DIR "${simde_headers_SOURCE_DIR}")
  endif()
endif()
if(NOT CARMA_INCLUDE_DIR OR NOT SIMDE_INCLUDE_DIR)
  message(FATAL_ERROR "The headers of CARMA (carma.h) or SIMDe (simde/x86/avx2.h) "
    "were not found. Add their folder to the environment variable "
    "CMAKE_PREFIX_PATH, or let the build download them: remove "
    "-Ccmake.define.CUDEFT_ALLOW_FETCHCONTENT=OFF")
endif()

add_library(cudeft_dependencies INTERFACE)
target_include_directories(cudeft_dependencies SYSTEM INTERFACE
  "${CARMA_INCLUDE_DIR}" "${ARMADILLO_INCLUDE_DIR}" "${SIMDE_INCLUDE_DIR}")
target_compile_definitions(cudeft_dependencies INTERFACE
  ARMA_DONT_USE_WRAPPER ARMA_DONT_USE_BLAS ARMA_DONT_USE_LAPACK)
target_link_libraries(cudeft_dependencies INTERFACE
  OpenMP::OpenMP_C OpenMP::OpenMP_CXX Python::NumPy spdlog::spdlog m)
