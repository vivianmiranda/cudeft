# Find the libraries that cudeft needs. The target cudeft_dependencies
# collects them. CMakeLists.txt includes this file in its step 0.
#
#   Armadillo, CARMA   vectors of the C++ layer, and their NumPy form
#                      (headers, source/loops_wrapper.hpp)
#   spdlog             messages of the C++ layer (interface.cpp,
#                      loops_wrapper.cpp)
#   SIMDe              vector instructions of the C code (headers,
#                      source/kernel_types.h)
#   OpenMP             threads (batch.c)
#   pybind11           the Python module (interface.cpp)
#
# Where CMake looks, in this order:
#   1. the folders of the CMake variable CMAKE_PREFIX_PATH, such as those of
#      -Ccmake.define.CMAKE_PREFIX_PATH=..., then the active conda
#      environment and ROOTDIR/.local, which step 1 below appends to it;
#   2. the folders of the environment variable CMAKE_PREFIX_PATH;
#   3. the folders of a HINTS argument (SIMDe), then those of the system.
# CMake searches a CMake variable before the environment variable of the same
# name. So a library in the active conda environment wins over a copy in a
# folder that only the environment variable CMAKE_PREFIX_PATH names.
#
# The order holds for find_path. find_package(NAME CONFIG) looks first at
# NAME_DIR and NAME_ROOT, if they are set, such as spdlog_DIR. The search
# modules of Python and OpenMP have their own rules: scikit-build-core
# names the Python of the build, and FindOpenMP tests which flags of the
# compiler build an OpenMP program.
#
# WHAT THE LIBRARIES DO
#   - Armadillo is a C++ library of vectors and matrices. The C++ layer uses
#     it only to hold the arrays that pass to and from Python.
#   - CARMA converts NumPy arrays to Armadillo objects and back, mostly
#     without a copy.
#   - spdlog writes the debug messages of the C++ layer.
#   - SIMDe ("SIMD everywhere") lets the C code use the vector instructions
#     of x86 processors (AVX2), and translates them to the vector instructions
#     of other processors, such as NEON on ARM. A vector instruction applies
#     one operation to several numbers at once: four 64-bit numbers for AVX2.
#   - OpenMP divides the loops of the C code among the cores of the processor.
#   - pybind11 builds the Python module, and the parts Development.Module and
#     NumPy of Python give the headers of Python and of NumPy.
# A header library has no compiled part: the compiler only needs the folder
# of its headers.
#
# HOW CMAKE FINDS A LIBRARY
#   - find_package(NAME CONFIG) reads the file NAMEConfig.cmake that the
#     library installed. The file defines targets, such as spdlog::spdlog,
#     that carry the folders of the headers and the flags of the library.
#   - find_package(NAME) without CONFIG uses the search module of CMake for
#     the library, as for Python and OpenMP.
#   - find_path(VARIABLE file) looks for a header and stores its folder. It
#     sets VARIABLE to VARIABLE-NOTFOUND, which counts as false, if the file is
#     missing.
# REQUIRED stops the configuration with an error if the library is missing.
# find_path and find_package(NAME CONFIG) search the folders of
# CMAKE_PREFIX_PATH before those of the system.

# --- 1. THE FOLDERS TO SEARCH ---
# CONDA_PREFIX is the folder of the active conda environment. ROOTDIR is the
# folder of a larger installation that keeps its compiled libraries in
# ROOTDIR/.local, if the environment defines it. Each folder is added only if
# it exists.
if(IS_DIRECTORY "$ENV{CONDA_PREFIX}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
if(IS_DIRECTORY "$ENV{ROOTDIR}/.local")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{ROOTDIR}/.local")
endif()

# --- 2. THE LIBRARIES ---
# Python 3.10...<3.13 accepts the versions 3.10, 3.11 and 3.12, as
# requires-python of pyproject.toml. Interpreter is the program python,
# Development.Module the headers for a module, and NumPy the headers of the
# NumPy C interface, which CARMA includes.
#
# SIMDe is looked for also in ROOTDIR/external_modules/code/simde (HINTS),
# where such an installation keeps it.
find_package(Python 3.10...<3.13 REQUIRED
  COMPONENTS Interpreter Development.Module NumPy)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_package(spdlog CONFIG REQUIRED)
find_path(ARMADILLO_INCLUDE_DIR armadillo REQUIRED)
find_path(CARMA_INCLUDE_DIR carma.h)
find_path(SIMDE_INCLUDE_DIR simde/x86/avx2.h
  HINTS "$ENV{ROOTDIR}/external_modules/code/simde")

# --- 3. OPTIONAL DOWNLOAD ---
# The headers of CARMA and SIMDe are downloaded if they are missing.
#
# FetchContent downloads a git repository during the configuration, into the
# build folder. FetchContent_Declare names the repository and the version;
# GIT_TAG fixes the version, so every build gets the same headers.
# FetchContent_MakeAvailable downloads it and sets <name>_SOURCE_DIR to its
# folder. It would also build the project if the folder SOURCE_SUBDIR had a
# CMakeLists.txt; the folder "absent" does not exist, so nothing is built.
#
# The download needs internet access. It runs only for headers that were not
# found, and not at all with CUDEFT_ALLOW_FETCHCONTENT=OFF.
if(CUDEFT_ALLOW_FETCHCONTENT)
  include(FetchContent)
  if(NOT CARMA_INCLUDE_DIR)
    FetchContent_Declare(carma_headers GIT_TAG v0.7.0 SOURCE_SUBDIR absent
      GIT_REPOSITORY https://github.com/RUrlus/carma.git)
    FetchContent_MakeAvailable(carma_headers)
    # The main header is called carma in the download, and the C++ files
    # include carma.h. configure_file with COPYONLY copies the file under the
    # name carma.h into the build folder. carma.h is then found in the first
    # folder below, and the other headers of CARMA, which it includes, in the
    # second.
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

# --- 4. ONE TARGET FOR ALL ---
# An INTERFACE library compiles nothing. It only carries settings: every
# target that links it receives its folders of headers, its definitions and
# its libraries. CMakeLists.txt links it into the module.
#
# SYSTEM marks the folders as external, so the compiler shows no warnings
# from their headers.
add_library(cudeft_dependencies INTERFACE)
target_include_directories(cudeft_dependencies SYSTEM INTERFACE
  "${CARMA_INCLUDE_DIR}" "${ARMADILLO_INCLUDE_DIR}" "${SIMDE_INCLUDE_DIR}")
# Armadillo only stores arrays here, so it needs no linear algebra library.
# ARMA_DONT_USE_WRAPPER uses Armadillo as headers only, without its compiled
# library, and the other two turn off BLAS and LAPACK, the libraries of
# linear algebra that Armadillo calls for products and decompositions.
target_compile_definitions(cudeft_dependencies INTERFACE
  ARMA_DONT_USE_WRAPPER ARMA_DONT_USE_BLAS ARMA_DONT_USE_LAPACK)
# OpenMP::OpenMP_C and OpenMP::OpenMP_CXX add the flag of OpenMP to the
# compilation and its runtime library to the link. Python::NumPy gives the
# folder of the NumPy headers. m is the C library of mathematical functions.
target_link_libraries(cudeft_dependencies INTERFACE
  OpenMP::OpenMP_C OpenMP::OpenMP_CXX Python::NumPy spdlog::spdlog m)
