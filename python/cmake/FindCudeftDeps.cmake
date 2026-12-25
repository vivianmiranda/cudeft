# Find the libraries that cudeft needs (mirrors bias_2L/python/cmake/FindBias2LDeps.cmake).
#
#   Armadillo, CARMA   zero-copy NumPy <-> C++ arrays (loops_wrapper.hpp)
#   spdlog             C++ layer debug/info logging (interface.cpp, loops_wrapper.cpp)
#   OpenMP             multi-core CPU parallelism (batch.c)
#   pybind11           Python extension bindings (interface.cpp)

if(IS_DIRECTORY "$ENV{CONDA_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
if(IS_DIRECTORY "$ENV{ROOTDIR}/.local")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROOTDIR}/.local")
endif()

# Help CMake locate Homebrew libomp / armadillo / spdlog on macOS
if(APPLE)
  foreach(_brew_root /opt/homebrew /usr/local)
    if(IS_DIRECTORY "${_brew_root}")
      list(APPEND CMAKE_PREFIX_PATH "${_brew_root}")
    endif()
    if(IS_DIRECTORY "${_brew_root}/opt/libomp" AND NOT OpenMP_C_FLAGS)
      list(APPEND CMAKE_PREFIX_PATH "${_brew_root}/opt/libomp")
      set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${_brew_root}/opt/libomp/include")
      set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_brew_root}/opt/libomp/include")
      set(OpenMP_C_LIB_NAMES "omp")
      set(OpenMP_CXX_LIB_NAMES "omp")
      set(OpenMP_omp_LIBRARY "${_brew_root}/opt/libomp/lib/libomp.dylib")
    endif()
  endforeach()
endif()

find_package(Python 3.10 REQUIRED
  COMPONENTS Interpreter Development.Module NumPy)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_package(spdlog CONFIG REQUIRED)
find_path(ARMADILLO_INCLUDE_DIR armadillo REQUIRED)
find_path(CARMA_INCLUDE_DIR carma.h)

# Optional FetchContent download of CARMA headers if not already installed
if(CUDEFT_ALLOW_FETCHCONTENT AND NOT CARMA_INCLUDE_DIR)
  include(FetchContent)
  FetchContent_Declare(carma_headers
    GIT_REPOSITORY https://github.com/RUrlus/carma.git
    GIT_TAG v0.7.0
    SOURCE_SUBDIR absent)
  FetchContent_MakeAvailable(carma_headers)
  configure_file("${carma_headers_SOURCE_DIR}/include/carma"
    "${CMAKE_CURRENT_BINARY_DIR}/carma/carma.h" COPYONLY)
  set(CARMA_INCLUDE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/carma"
    "${carma_headers_SOURCE_DIR}/include")
endif()

if(NOT CARMA_INCLUDE_DIR)
  message(FATAL_ERROR "CARMA header (carma.h) not found. Add its folder to "
    "CMAKE_PREFIX_PATH, or enable CUDEFT_ALLOW_FETCHCONTENT=ON.")
endif()

add_library(cudeft_dependencies INTERFACE)
target_include_directories(cudeft_dependencies SYSTEM INTERFACE
  "${CARMA_INCLUDE_DIR}" "${ARMADILLO_INCLUDE_DIR}")
target_compile_definitions(cudeft_dependencies INTERFACE
  ARMA_DONT_USE_WRAPPER ARMA_DONT_USE_BLAS ARMA_DONT_USE_LAPACK)
target_link_libraries(cudeft_dependencies INTERFACE
  OpenMP::OpenMP_C OpenMP::OpenMP_CXX Python::NumPy spdlog::spdlog m)
