# Build the compiled part of the Python package cudeft. pip runs this file:
#
#   python -m pip install .                  for the processor (C99 and
#                                            OpenMP)
#   CUDEFT_GPU=ON python -m pip install .    adds the code for NVIDIA GPUs
#                                            (CUDA)
#
# The result is one Python module, _cudeft. It contains the C code of source/
# (batch.c, structs.c and the logging code log.c) and the C++ layer
# (loops_wrapper.cpp and interface.cpp). With CUDEFT_GPU=ON it also contains
# the CUDA code of source/cuda/.
#
# WHAT CMAKE IS
# CMake is a program that reads this file and writes the instructions of the
# build for the compilers of this computer. It works in two steps:
#
#   configure   CMake runs this file from top to bottom once. It finds the
#               compilers and libraries, and writes the list of files to
#               compile and the commands that compile them.
#   build       a second program (here Ninja) runs these commands. Only the
#               commands whose inputs changed run again.
#
# pip runs CMake through scikit-build-core, the build backend that
# pyproject.toml names. scikit-build-core runs the configuration, the build
# and the installation into the wheel, the file that pip then installs. The
# environment variable CMAKE_BUILD_PARALLEL_LEVEL sets the number of files
# that the build compiles at the same time.
#
# A command of this file has the form name(arguments). Arguments are separated
# by spaces, and ${name} is the value of the variable name. A target is one
# product of the build, such as a library, with its files and settings.
#
# OPTIONS
# The options below are cache variables: values that the user can set from
# the command line, and that CMake remembers between runs.
#
#   CUDEFT_GPU                 ON adds the CUDA code. Its default is the
#                              environment variable of the same name, read
#                              at the first configuration of a build
#                              folder. pip builds in a new folder each
#                              time, so CUDEFT_GPU=ON pip install . turns
#                              it on.
#   CUDEFT_ALLOW_FETCHCONTENT  ON (the default) lets the build download the
#                              headers of CARMA and SIMDe if they are missing.
#                              OFF forbids every download.
#
# pip can also pass -Ccmake.define.NAME=VALUE, which CMake reads as
# -DNAME=VALUE and which wins over the environment.
#
# THE STEPS OF THIS FILE
#   0. options, language standards and compiler flags for all files;
#   1. the CUDA code, if CUDEFT_GPU=ON: the tools and a static library;
#   2. the Python module, and its place in the wheel.

# The oldest CMake that this file supports (pyproject.toml asks for the same),
# and the name of the project with the languages of its files. CUDA is turned
# on in step 1, and only with CUDEFT_GPU=ON.
cmake_minimum_required(VERSION 3.20)
project(cudeft LANGUAGES C CXX)

# --- 0. OPTIONS, STANDARDS AND FLAGS ---
# The build type Release compiles with -O3 and with NDEBUG, which turns off
# the assert checks of C. pip sets it already (cmake.build-type in
# pyproject.toml). This block gives the same default to a plain cmake run
# that names no build type. FORCE writes the value into the cache.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# option() defines a switch, ON or OFF. Its last argument is the default.
# $ENV{CUDEFT_GPU} is the value of the environment variable, or an empty text,
# which counts as OFF, if it is not set.
option(CUDEFT_GPU "Add the NVIDIA CUDA GPU backend" "$ENV{CUDEFT_GPU}")
option(CUDEFT_ALLOW_FETCHCONTENT "Download CARMA and SIMDe if missing" ON)

# The C files follow the C99 standard, the C++ files the C++23 standard.
# CMake passes them with its default, the GNU extensions: -std=gnu99 and
# -std=gnu++23, or -std=gnu++2b on compilers that know C++23 by its draft
# name. CMAKE_CXX_STANDARD_REQUIRED stops the configuration if the C++
# compiler does not know C++23, instead of using an older standard.
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# A Python module is a shared library: the operating system loads it at some
# free address of the memory when Python imports it. Its machine code must
# therefore work at any address ("position-independent code", the flag -fPIC).
# This setting applies it to every file, also to the static CUDA library of
# step 1, which is linked into the module.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Hidden names. A shared library normally exports the names of all its
# functions, and the dynamic loader may then resolve a call to a function of
# the same name in another library of the process. Other Python modules can
# contain functions of the same names, such as those of log.c. With hidden
# names, the module exports only the function that Python calls at the import
# (PYBIND11_MODULE marks it), and every call inside the module reaches its own
# functions.
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Find the libraries and define the target cudeft_dependencies, which carries
# their folders and flags to the module (python/cmake/FindCudeftDeps.cmake).
include(python/cmake/FindCudeftDeps.cmake)

# The arithmetic. IEEE 754 is the standard that fixes how a computer rounds
# every operation. Compilers may break it for speed only if asked, and the
# flags below forbid it:
#   -fno-fast-math         no shortcuts that ignore rounding, infinities or
#                          numbers that are not a number. fast-math is off by
#                          default; the flag keeps it off also if CFLAGS asks
#                          for it, because these flags come later on the
#                          command line, and the last one counts;
#   -fno-associative-math  sums are added in the order of the code. (a + b) + c
#                          and a + (b + c) round differently;
#   -ffp-contract=off      the compiler never turns a*b + c into a fused
#                          multiply-add (FMA), which rounds once instead of
#                          twice. The code writes its fused multiply-adds with
#                          fma and with madd_v4d and madd_v8f of
#                          source/kernel_types.h. So every compiler makes the
#                          same operations. The other settings of the flag do
#                          not give this: GCC 13, for example, fuses nothing
#                          with -ffp-contract=on, and Clang does.
#
# Why no fast-math. The kernels F_n subtract large numbers that nearly cancel,
# and the infrared parts of the open terms cancel sample by sample
# (source/README.md, section Open momenta and their regions). A reordered sum
# can lose these digits. The reproducible bits also need the order of every
# sum fixed (source/README.md, section How the bits stay reproducible).
#
# -march=x86-64-v3 lets the compiler use the vector instructions AVX2 and FMA
# of x86 processors, such as Intel Haswell and AMD Zen and their successors.
# SIMDe translates the vector code of the C files to these instructions;
# without them it would emulate them slowly. A module built with this flag
# stops with "illegal instruction" on a processor without AVX2. On 64-bit ARM
# processors, such as the Apple processors of a Mac, SIMDe uses the NEON
# instructions, which every such processor has.
set(arithmetic -fno-fast-math -fno-associative-math -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
  list(APPEND arithmetic -march=x86-64-v3)
endif()
# $<$<COMPILE_LANGUAGE:C,CXX>:...> is a generator expression: CMake evaluates
# it for each file when it writes the build commands. The flags reach C and C++
# files only. The CUDA compiler nvcc does not accept them, so cuda_batch.cu,
# its GPU code and its processor code, keeps the default arithmetic of nvcc
# and of the host compiler (source/cuda/README.md).
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:${arithmetic}>")
# Pass -fno-fast-math on the link line too so an inherited CXXFLAGS=-ffast-math
# cannot link crtfastmath.o (which enables flush-to-zero process-wide on GCC).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  add_link_options(-fno-fast-math)
endif()

# --- 1. OPTIONAL CUDA GPU BACKEND ---
# CheckLanguage tests whether a compiler of a language exists, without
# stopping if it is missing. enable_language then turns the language on, so
# that CMake can compile its files. A missing compiler stops the
# configuration with a message that says how to install it.
if(CUDEFT_GPU)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDEFT_GPU=ON needs the NVIDIA CUDA toolkit (nvcc not found). "
      "Install CUDA or set CUDACXX to the full path of nvcc.")
  endif()
  # nvcc compiles for a list of GPU generations, the CUDA architectures, such
  # as 80 for an A100, 86 for an RTX 3090 and 90 for an H100. Code for one
  # generation does not run on an older one.
  #
  # native is the GPU of the machine that compiles. On a machine without one,
  # set the environment variable CUDAARCHS, for example to 80 for an A100.
  # CMake detects native GPUs from version 3.24 on.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    if(CMAKE_VERSION VERSION_LESS 3.24)
      message(FATAL_ERROR "CMake ${CMAKE_VERSION} cannot detect the GPU. "
        "Set CUDAARCHS or use CMake 3.24+.")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  # cuda_batch.cu is compiled as C++17, not as C++23 like the other C++
  # files: nvcc, the CUDA compiler, knows fewer C++ standards than the C++
  # compiler of the system, and the file uses nothing newer than C++17.
  set(CMAKE_CUDA_STANDARD 17)

  # A STATIC library is an archive of compiled files that the module links.
  # nvcc compiles the GPU functions of cuda_batch.cu itself and passes the
  # code for the processor to the C++ compiler of the system, the host
  # compiler.
  #
  # PUBLIC passes the definition CUDEFT_HAS_BATCH_GPU to the library itself
  # and to every target that links it, here the module. cuda_batch.cu needs
  # it: without it, batch_gpu.h would define the stand-in functions of a
  # build without the GPU code, under the names that cuda_batch.cu defines.
  # batch.c then calls the GPU functions that batch_gpu.h declares.
  add_library(cudeft_cuda STATIC source/cuda/cuda_batch.cu)
  target_compile_definitions(cudeft_cuda PUBLIC CUDEFT_HAS_BATCH_GPU)
endif()

# --- 2. THE PYTHON MODULE (_cudeft) ---
# pybind11_add_module makes a Python module from C and C++ files: a shared
# library with the file name that this Python expects, such as
# _cudeft.cpython-311-x86_64-linux-gnu.so. MODULE means a library that is
# loaded at run time, not linked into other programs.
#
# NO_EXTRAS turns off two additions of pybind11 for release builds:
# link-time optimization, which optimizes the whole module again when it is
# linked, and the removal of the symbol names from the file.
#
# The name _cudeft must be the name of PYBIND11_MODULE in interface.cpp.
pybind11_add_module(_cudeft MODULE NO_EXTRAS
  source/batch.c
  source/structs.c
  source/log.c/src/log.c
  source/loops_wrapper.cpp
  source/interface.cpp)
# The files include the headers of source/ by their names, such as
# "batch.h". PRIVATE: the setting is needed to build this module, and no
# other target inherits it.
target_include_directories(_cudeft PRIVATE source)
target_link_libraries(_cudeft PRIVATE cudeft_dependencies)
if(CUDEFT_GPU)
  target_link_libraries(_cudeft PRIVATE cudeft_cuda)
endif()
# The installed module records the folders of the shared libraries that it
# was linked with, such as those of spdlog and OpenMP. The operating system
# then finds them when Python imports the module, without LD_LIBRARY_PATH or
# DYLD_LIBRARY_PATH.
set_target_properties(_cudeft PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
# The module goes into the folder cudeft of the wheel, next to the Python file
# python/cudeft/__init__.py (wheel.packages in pyproject.toml), which imports
# it as cudeft._cudeft, by the relative name "._cudeft"
# (_load_compiled_module).
install(TARGETS _cudeft LIBRARY DESTINATION cudeft)
