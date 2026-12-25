# Build the compiled part of the Python package cudeft (mirrors bias_2L/CMakeLists.txt):
#
#   pip install .                  for the processor (C99 + OpenMP)
#   CUDEFT_GPU=ON pip install .    adds the NVIDIA CUDA GPU backend
cmake_minimum_required(VERSION 3.20)
project(cudeft LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CUDEFT_GPU "Add the NVIDIA CUDA GPU backend" "$ENV{CUDEFT_GPU}")
option(CUDEFT_ALLOW_FETCHCONTENT "Download CARMA and SIMDe if missing" ON)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

include(python/cmake/FindCudeftDeps.cmake)

# Strict IEEE-754 arithmetic with FMA contraction (matches bias_2L)
set(arithmetic -fno-fast-math -fno-associative-math -ffp-contract=on)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
  list(APPEND arithmetic -march=x86-64-v3)
endif()
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:${arithmetic}>")

# --- 1. OPTIONAL CUDA GPU BACKEND ---
if(CUDEFT_GPU)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDEFT_GPU=ON needs the NVIDIA CUDA toolkit (nvcc not found). "
      "Install CUDA or set CUDACXX to the full path of nvcc.")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    if(CMAKE_VERSION VERSION_LESS 3.24)
      message(FATAL_ERROR "CMake ${CMAKE_VERSION} cannot detect the GPU. "
        "Set CUDAARCHS or use CMake 3.24+.")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)

  add_library(cudeft_cuda STATIC source/cuda/cuda_batch.cu)
  target_include_directories(cudeft_cuda PRIVATE source source/cuda)
  target_compile_options(cudeft_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_compile_definitions(cudeft_cuda PUBLIC CUDEFT_HAS_BATCH_GPU)
  target_link_libraries(cudeft_cuda PRIVATE OpenMP::OpenMP_CXX)
endif()

# --- 2. THE PYTHON MODULE (_cudeft) ---
pybind11_add_module(_cudeft MODULE NO_EXTRAS
  source/batch.c
  source/structs.c
  source/log.c/src/log.c
  source/loops_wrapper.cpp
  source/interface.cpp)
target_include_directories(_cudeft PRIVATE source)
target_link_libraries(_cudeft PRIVATE cudeft_dependencies)
if(CUDEFT_GPU)
  target_link_libraries(_cudeft PRIVATE cudeft_cuda)
endif()
set_target_properties(_cudeft PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS _cudeft LIBRARY DESTINATION cudeft)
