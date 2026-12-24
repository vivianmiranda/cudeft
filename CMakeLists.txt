cmake_minimum_required(VERSION 3.18)

project(cudeft LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Disable separable compilation so all SPT/interpolator/integrand device functions
# inline cleanly into the VEGAS kernels with zero ABI call/stack spill overhead.
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/externals/gpuintegration/cuda ${CMAKE_CURRENT_SOURCE_DIR}/externals/gpuintegration)

set(CMAKE_CUDA_ARCHITECTURES native)

find_package(OpenMP REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -fPIC")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

# create exe
add_executable(cudeft main.cu matter.cu interpolator.cu integrate.cu spt.cu)
target_compile_options(cudeft PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
target_link_libraries(cudeft PRIVATE OpenMP::OpenMP_CXX)

# create python bindings
execute_process(
	COMMAND python -m pybind11 --cmakedir
	OUTPUT_VARIABLE pybind11_DIR
	OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 REQUIRED CONFIG)

pybind11_add_module(pycudeft python.cu matter.cu interpolator.cu integrate.cu spt.cu)

target_compile_options(pycudeft PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
target_link_libraries(pycudeft PRIVATE OpenMP::OpenMP_CXX)
