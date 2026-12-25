#ifndef VEGAS_UTILS_CUH
#define VEGAS_UTILS_CUH

#include "cuda/mcubes/seqCodesDefs.hh"

#define BLOCK_DIM_X 128

// Macro for checking cuda errors following a cuda launch or api call
#define cudaCheckError()                                                       \
  {                                                                            \
    cudaError_t e = cudaGetLastError();                                        \
    if (e != cudaSuccess) {                                                    \
      printf("Cuda failure %s:%d: '%s'\n",                                     \
             __FILE__,                                                         \
             __LINE__,                                                         \
             cudaGetErrorString(e));                                           \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  }

#include <cmath>
#include <curand_kernel.h>

class Custom_generator {
  const uint32_t a = 1103515245;
  const uint32_t c = 12345;
  const uint32_t one = 1;
  const uint32_t expi = 31;
  uint32_t p = one << expi;
  uint32_t custom_seed = 0;
  uint64_t temp = 0;

public:
  __device__ Custom_generator(uint32_t seed) : custom_seed(seed){};

  __device__ double
  operator()()
  {
    temp = a * custom_seed + c;
    custom_seed = temp & (p - 1);
    return static_cast<double>(custom_seed) / static_cast<double>(p);
  }

  __device__ void
  SetSeed(uint32_t seed)
  {
    custom_seed = seed;
  }
};

// Counter-based Philox4_32_10 RNG:
// - O(1) initialization (vs O(threadIdx.x) skip-ahead in XORWOW)
// - Uncorrelated streams per global thread ID (fixes baseline blockIdx.x / threadIdx.x bug)
// - Generates 2 doubles per Philox step via curand_uniform2_double
class Curand_generator {
  curandStatePhilox4_32_10_t localState;
  double cached;
  bool has_cached;

public:
  __device__ __forceinline__
  Curand_generator() : cached(0.0), has_cached(false)
  {
    const unsigned long long gid =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    curand_init(0ULL, gid, 0ULL, &localState);
  }

  __device__ __forceinline__
  Curand_generator(unsigned int seed) : cached(0.0), has_cached(false)
  {
    const unsigned long long gid =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    curand_init(static_cast<unsigned long long>(seed), gid, 0ULL, &localState);
  }

  __device__ __forceinline__ double
  operator()()
  {
    if (has_cached) {
      has_cached = false;
      return cached;
    }
    const double2 pair = curand_uniform2_double(&localState);
    cached = pair.y;
    has_cached = true;
    return pair.x;
  }
};

template <typename Generator>
class Random_num_generator {
  Generator generator;

public:
  __device__ __forceinline__
  Random_num_generator(unsigned int seed)
    : generator(seed)
  {}
  __device__ __forceinline__ double
  operator()()
  {
    return generator();
  }

  __device__ __forceinline__ void
  SetSeed(uint32_t seed)
  {
    generator.SetSeed(seed);
  }
};

namespace mcubes {

  template <typename T, typename U>
  __device__ __inline__ constexpr bool
  is_same()
  {
    return false;
  }

  template <typename Custom_generator>
  __device__ __inline__ constexpr bool
  is_same<Custom_generator, Custom_generator>()
  {
    return true;
  }

  template <typename T, typename U>
  struct TypeChecker {
    __device__ static constexpr bool
    is_custom_generator()
    {
      return false;
    }
  };

  template <typename Custom_generator>
  struct TypeChecker<Custom_generator, Custom_generator> {
    __device__ static constexpr bool
    is_custom_generator()
    {
      return true;
    }
  };
}

class Internal_Vegas_Params {
  static constexpr int ndmx = 500;
  static constexpr int mxdim = 20;
  static constexpr double alph = 1.5;
  static constexpr double tiny = 1.0e-30;

public:
  __host__ __device__ static constexpr int get_NDMX() { return ndmx; }
  __host__ __device__ static constexpr double get_TINY() { return tiny; }
  __host__ __device__ static constexpr int get_NDMX_p1() { return ndmx + 1; }
  __host__ __device__ static constexpr double get_ALPH() { return alph; }
  __host__ __device__ static constexpr int get_MXDIM() { return mxdim; }
  constexpr __host__ __device__ static int get_MXDIM_p1() { return mxdim + 1; }
};

__inline__ double
ComputeNcubes(double ncall, int ndim)
{
  double ncubes = 1.;
  double intervals_per_dim = (int)pow(ncall / 2.0 + 0.25, 1.0 / ndim);
  for (int dim = 1; dim <= ndim; dim++) {
    ncubes *= intervals_per_dim;
  }
  return ncubes;
}

__inline__ int
Compute_samples_per_cube(double ncall, double ncubes)
{
  int npg = IMAX(ncall / ncubes, 2);
  return npg;
}

struct Kernel_Params {
  double ncubes = 0.;
  int npg = 0;
  uint32_t nBlocks = 0;
  uint32_t nThreads = 0;
  uint32_t totalNumThreads = 0;
  uint32_t totalCubes = 0;
  int extra = 0;
  int LastChunk = 0;

  Kernel_Params(double ncall, int chunkSize, int ndim)
  {
    ncubes = ComputeNcubes(ncall, ndim);
    npg = Compute_samples_per_cube(ncall, ncubes);

    totalNumThreads = (uint32_t)((ncubes) / chunkSize);
    if (totalNumThreads == 0) totalNumThreads = 1;
    totalCubes = totalNumThreads * chunkSize;
    extra = (int)ncubes - (int)totalCubes;
    LastChunk = chunkSize + extra;
    nBlocks = (totalNumThreads + BLOCK_DIM_X - 1) / BLOCK_DIM_X;
    nThreads = BLOCK_DIM_X;
  }
};

__inline__ bool
PrecisionAchieved(double estimate,
                  double errorest,
                  double epsrel,
                  double epsabs)
{
  if (std::abs(errorest / estimate) <= epsrel || errorest <= epsabs) {
    return true;
  } else
    return false;
}

__inline__ int
GetStatus(double estimate,
          double errorest,
          int iteration,
          double epsrel,
          double epsabs)
{
  if (PrecisionAchieved(estimate, errorest, epsrel, epsabs) && iteration >= 5) {
    return 0;
  } else
    return 1;
}

// Tuned chunkSize to saturate modern 82–132 SM GPUs even at ncall = 1e6.
__inline__ int
GetChunkSize(const double ncall)
{
  if (ncall <= 2.e6)
    return 4;
  if (ncall <= 2.e7)
    return 32;
  if (ncall <= 1.e9)
    return 512;
  return 2048;
}

__inline__ bool
CanAdjustNcallOrIters(double ncall, int totalIters)
{
  return !(ncall >= 8.e9 && totalIters >= 100);
}

__inline__ bool
AdjustParams(double& ncall, int& totalIters)
{
  if (ncall >= 8.e9 && totalIters >= 100) {
    return false;
  } else if (ncall >= 8.e9) {
    totalIters += 10;
    return true;
  } else if (ncall >= 1.e9) {
    ncall += 1.e9;
    return true;
  } else {
    ncall *= 10.;
    return true;
  }
}

#endif
