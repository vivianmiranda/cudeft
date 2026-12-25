#ifndef VEGAS_VEGAS_T_CUH
#define VEGAS_VEGAS_T_CUH

#define OUTFILEVAR 0

#include "common/cuda/cudaMemoryUtil.h"
#include "cuda/pagani/quad/quad.h"
#include "common/cuda/Volume.cuh"
#include "common/cuda/cudaApply.cuh"
#include "common/cuda/cudaArray.cuh"
#include "cuda/mcubes/seqCodesDefs.hh"
#include "cuda/mcubes/util/vegas_utils.cuh"
#include "cuda/mcubes/util/verbose_utils.cuh"
#include "integrate.cuh"
#include <assert.h>
#include <chrono>
#include <ctime>
#include <curand_kernel.h>
#include <fstream>
#include <inttypes.h>
#include <iostream>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <cuda_profiler_api.h>

#include "common/integration_result.hh"

#define WARP_SIZE 32
#define BLOCK_DIM_X 128

namespace cuda_mcubes {

  template <int ndim>
  struct VegasBounds {
    double regn[ndim + 1];
    double dx[ndim + 1];
  };

  __inline__ __device__ double
  warpReduceSum(double val)
  {
    val += __shfl_down_sync(0xffffffff, val, 16, WARP_SIZE);
    val += __shfl_down_sync(0xffffffff, val, 8, WARP_SIZE);
    val += __shfl_down_sync(0xffffffff, val, 4, WARP_SIZE);
    val += __shfl_down_sync(0xffffffff, val, 2, WARP_SIZE);
    val += __shfl_down_sync(0xffffffff, val, 1, WARP_SIZE);
    return val;
  }

  __inline__ __device__ double
  blockReduceSum(double val)
  {
    __shared__ double shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    val = warpReduceSum(val);

    if (lane == 0)
      shared[wid] = val;

    __syncthreads();

    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0;

    if (wid == 0) {
      val = warpReduceSum(val);
    }
    __syncthreads();
    return val;
  }

  template <int ndim>
  __inline__ __device__ __host__ void
  get_indx(uint32_t ms, uint32_t* da, int NINTV)
  {
    uint32_t dp[ndim];
    uint32_t m = ms;
    dp[0] = 1;
    if constexpr (ndim > 1) {
      dp[1] = NINTV;
    }
    #pragma unroll
    for (int j = 0; j < ndim - 2; j++) {
      dp[j + 2] = dp[j + 1] * NINTV;
    }
    #pragma unroll
    for (int j = 0; j < ndim; j++) {
      const uint32_t t0 = dp[ndim - j - 1];
      const uint32_t t1 = m / t0;
      da[j] = 1 + t1;
      m -= t1 * t0;
    }
  }

  template <typename IntegT,
            int ndim,
            bool DEBUG_MCUBES = false,
            typename GeneratorType = Curand_generator>
  __global__ void
  vegas_kernel(IntegT integrand,
               int ng,
               int npg,
               double xjac,
               double dxg,
               double* __restrict__ result_dev,
               double xnd,
               const double* __restrict__ xi,
               double* __restrict__ d,
               VegasBounds<ndim> bounds,
               int chunkSize,
               uint32_t totalNumThreads,
               int LastChunk,
               unsigned int seed_init)
  {
    constexpr int ndmx = Internal_Vegas_Params::get_NDMX();
    constexpr int ndmx1 = Internal_Vegas_Params::get_NDMX_p1();
    constexpr int total_bins = ndim * ndmx;

    // Block-level shared histogram eliminates per-sample global FP64 atomic contention!
    // 5D -> 20 KB, 3D -> 12 KB, 2D -> 8 KB.
    __shared__ double s_d[total_bins];

    const uint32_t tx = threadIdx.x;
    for (int idx = static_cast<int>(tx); idx < total_bins; idx += blockDim.x) {
      s_d[idx] = 0.0;
    }
    __syncthreads();

    const uint32_t m = blockIdx.x * blockDim.x + tx;
    double fbg = 0.0, f2bg = 0.0;

    if (m < totalNumThreads) {
      uint32_t kg[ndim + 1];
      int ia[ndim + 1];
      gpu::cudaArray<double, ndim> xx;

      const size_t cube_id_offset = static_cast<size_t>(m) * chunkSize;
      if (m == totalNumThreads - 1)
        chunkSize = LastChunk;

      Random_num_generator<GeneratorType> rand_num_generator(seed_init);
      get_indx<ndim>(static_cast<uint32_t>(cube_id_offset), &kg[1], ng);

      for (int t = 0; t < chunkSize; t++) {
        double fb = 0.0, f2b = 0.0;

        if constexpr (mcubes::TypeChecker<GeneratorType, Custom_generator>::
                        is_custom_generator()) {
          rand_num_generator.SetSeed(static_cast<uint32_t>(cube_id_offset + t));
        }

        for (int k = 1; k <= npg; k++) {
          double wgt = xjac;

          #pragma unroll
          for (int j = 1; j <= ndim; j++) {
            const double ran00 = rand_num_generator();
            const double xn = (kg[j] - ran00) * dxg + 1.0;
            const int iaj = IMAX(IMIN(static_cast<int>(xn), ndmx), 1);
            ia[j] = iaj;

            double xo, rc;
            const int xi_idx = j * ndmx1 + iaj;
            if (iaj > 1) {
              const double binA = __ldg(&xi[xi_idx]);
              const double binB = __ldg(&xi[xi_idx - 1]);
              xo = binA - binB;
              rc = fma(xn - iaj, xo, binB);
            } else {
              xo = __ldg(&xi[xi_idx]);
              rc = (xn - iaj) * xo;
            }

            xx[j - 1] = fma(rc, bounds.dx[j], bounds.regn[j]);
            wgt *= xo * xnd;
          }

          const double tmp = gpu::apply(integrand, xx);
          const double f = wgt * tmp;
          const double f2 = f * f;
          fb += f;
          f2b += f2;

          if (f2 != 0.0) {
            #pragma unroll
            for (int j = 1; j <= ndim; j++) {
              atomicAdd(&s_d[(j - 1) * ndmx + (ia[j] - 1)], f2);
            }
          }
        }

        f2b = sqrt(f2b * npg);
        f2b = (f2b - fb) * (f2b + fb);
        if (f2b <= 0.0) {
          f2b = TINY;
        }

        fbg += fb;
        f2bg += f2b;

        #pragma unroll
        for (int j = ndim; j >= 1; j--) {
          kg[j] %= ng;
          if (++kg[j] != 1)
            break;
        }
      }
    }

    __syncthreads();

    // Flush non-zero block histogram bins once to global memory (d is [ndim+1][ndmx+1])
    for (int idx = static_cast<int>(tx); idx < total_bins; idx += blockDim.x) {
      const double v = s_d[idx];
      if (v != 0.0) {
        const int j = (idx / ndmx) + 1;
        const int bin = (idx % ndmx) + 1;
        atomicAdd(&d[j * ndmx1 + bin], v);
      }
    }

    fbg = blockReduceSum(fbg);
    f2bg = blockReduceSum(f2bg);

    if (tx == 0) {
      atomicAdd(&result_dev[0], fbg);
      atomicAdd(&result_dev[1], f2bg);
    }
  }

  template <typename IntegT,
            int ndim,
            typename GeneratorType = Curand_generator>
  __global__ void
  vegas_kernelF(IntegT integrand,
                int ng,
                int npg,
                double xjac,
                double dxg,
                double* __restrict__ result_dev,
                double xnd,
                const double* __restrict__ xi,
                VegasBounds<ndim> bounds,
                int chunkSize,
                uint32_t totalNumThreads,
                int LastChunk,
                unsigned int seed_init)
  {
    constexpr int ndmx = Internal_Vegas_Params::get_NDMX();
    constexpr int ndmx1 = Internal_Vegas_Params::get_NDMX_p1();

    const uint32_t tx = threadIdx.x;
    const uint32_t m = blockIdx.x * blockDim.x + tx;
    double fbg = 0.0, f2bg = 0.0;

    if (m < totalNumThreads) {
      uint32_t kg[ndim + 1];
      gpu::cudaArray<double, ndim> xx;

      const size_t cube_id_offset = static_cast<size_t>(m) * chunkSize;
      if (m == totalNumThreads - 1)
        chunkSize = LastChunk;

      Random_num_generator<GeneratorType> rand_num_generator(seed_init);
      get_indx<ndim>(static_cast<uint32_t>(cube_id_offset), &kg[1], ng);

      for (int t = 0; t < chunkSize; t++) {
        double fb = 0.0, f2b = 0.0;

        if constexpr (mcubes::TypeChecker<GeneratorType, Custom_generator>::
                        is_custom_generator()) {
          rand_num_generator.SetSeed(static_cast<uint32_t>(cube_id_offset + t));
        }

        for (int k = 1; k <= npg; k++) {
          double wgt = xjac;
          #pragma unroll
          for (int j = 1; j <= ndim; j++) {
            const double ran00 = rand_num_generator();
            const double xn = (kg[j] - ran00) * dxg + 1.0;
            const int iaj = IMAX(IMIN(static_cast<int>(xn), ndmx), 1);

            double xo, rc;
            const int xi_idx = j * ndmx1 + iaj;
            if (iaj > 1) {
              const double binA = __ldg(&xi[xi_idx]);
              const double binB = __ldg(&xi[xi_idx - 1]);
              xo = binA - binB;
              rc = fma(xn - iaj, xo, binB);
            } else {
              xo = __ldg(&xi[xi_idx]);
              rc = (xn - iaj) * xo;
            }

            xx[j - 1] = fma(rc, bounds.dx[j], bounds.regn[j]);
            wgt *= xo * xnd;
          }

          const double tmp = gpu::apply(integrand, xx);
          const double f = wgt * tmp;
          fb += f;
          f2b += f * f;
        }

        f2b = sqrt(f2b * npg);
        f2b = (f2b - fb) * (f2b + fb);
        if (f2b <= 0.0)
          f2b = TINY;

        fbg += fb;
        f2bg += f2b;

        #pragma unroll
        for (int j = ndim; j >= 1; j--) {
          kg[j] %= ng;
          if (++kg[j] != 1)
            break;
        }
      }
    }

    fbg = blockReduceSum(fbg);
    f2bg = blockReduceSum(f2bg);

    if (tx == 0) {
      atomicAdd(&result_dev[0], fbg);
      atomicAdd(&result_dev[1], f2bg);
    }
  }

  __inline__ void
  rebin(double rc, int nd, double r[], double xin[], double xi[])
  {
    int i, k = 0;
    double dr = 0.0, xn = 0.0, xo = 0.0;

    for (i = 1; i < nd; i++) {
      while (rc > dr) {
        dr += r[++k];
      }
      if (k > 1)
        xo = xi[k - 1];
      xn = xi[k];
      dr -= rc;

      xin[i] = xn - (xn - xo) * dr / r[k];
    }

    for (i = 1; i < nd; i++)
      xi[i] = xin[i];
    xi[nd] = 1.0;
  }

  template <typename IntegT,
            int ndim,
            bool DEBUG_MCUBES = false,
            typename GeneratorType = typename ::Curand_generator>
  void
  vegas(IntegT const& integrand,
        double epsrel,
        double epsabs,
        double ncall,
        double* tgral,
        double* sd,
        double* chi2a,
        int* status,
        size_t* iters,
        int titer,
        int itmax,
        int skip,
        quad::Volume<double, ndim> const* vol,
        cudaStream_t stream = 0,
        VegasWorkspace* ws = nullptr)
  {
    constexpr int ndmx = Internal_Vegas_Params::get_NDMX();
    constexpr int ndmx_p1 = Internal_Vegas_Params::get_NDMX_p1();
    constexpr size_t grid_elems = static_cast<size_t>(ndim + 1) * ndmx_p1;
    constexpr size_t grid_bytes = grid_elems * sizeof(double);

    VegasWorkspace local_ws;
    VegasWorkspace* w = ws ? ws : &local_ws;
    w->ensure(ndim, stream);

    VegasBounds<ndim> bounds;
    for (int j = 1; j <= ndim; j++) {
      bounds.regn[j] = vol->lows[j - 1];
      bounds.dx[j] = vol->highs[j - 1] - vol->lows[j - 1];
    }

    double* d = w->h_d;
    double* dt = w->h_dt;
    double* r = w->h_r;
    double* xi = w->h_xi;
    double* xin = w->h_xin;
    double* result = w->h_result;

    double* result_dev = w->d_result;
    double* d_dev = w->d_d;
    double* xi_dev = w->d_xi;

    int ndo = 1;
    for (int j = 1; j <= ndim; j++) {
      xi[j * ndmx_p1 + 0] = 0.0;
      xi[j * ndmx_p1 + 1] = 1.0;
    }

    double si = 0.0, swgt = 0.0, schi = 0.0;
    const int nd = ndmx;
    const size_t ng = static_cast<size_t>(pow(ncall / 2.0 + 0.25, 1.0 / ndim));
    double k_cubes = 1.0;
    for (int i = 1; i <= ndim; i++) {
      k_cubes *= ng;
    }
    const int npg = IMAX(static_cast<int>(ncall / k_cubes), 2);
    const double calls = static_cast<double>(npg) * k_cubes;
    double dxg = 1.0 / static_cast<double>(ng);

    double dv2g = 1.0;
    for (int i = 1; i <= ndim; i++)
      dv2g *= dxg;
    dv2g = (calls * dv2g * calls * dv2g) / npg / npg / (npg - 1.0);
    const double xnd = nd;
    dxg *= xnd;
    double xjac = 1.0 / calls;
    for (int j = 1; j <= ndim; j++) {
      xjac *= bounds.dx[j];
    }

    for (int i = 1; i <= IMAX(nd, ndo); i++)
      r[i] = 1.0;
    for (int j = 1; j <= ndim; j++) {
      rebin(ndo / xnd, nd, r, xin, &xi[j * ndmx_p1]);
    }
    ndo = nd;

    const int chunkSize = GetChunkSize(ncall);
    Kernel_Params params(ncall, chunkSize, ndim);
    const uint32_t totalNumThreads = params.totalNumThreads;
    const int LastChunk = params.LastChunk;

    int it;
    for (it = 1; it <= itmax && (*status) == 1; (*iters)++, it++) {
      cudaMemcpyAsync(xi_dev, xi, grid_bytes, cudaMemcpyHostToDevice, stream);
      cudaMemsetAsync(d_dev, 0, grid_bytes, stream);
      cudaMemsetAsync(result_dev, 0, 2 * sizeof(double), stream);

      const unsigned int seed = 2166136261u ^ (16777619u * static_cast<unsigned int>(it));

      vegas_kernel<IntegT, ndim, DEBUG_MCUBES, GeneratorType>
        <<<params.nBlocks, params.nThreads, 0, stream>>>(
            integrand,
            static_cast<int>(ng),
            npg,
            xjac,
            dxg,
            result_dev,
            xnd,
            xi_dev,
            d_dev,
            bounds,
            chunkSize,
            totalNumThreads,
            LastChunk,
            seed);

      // Note: xi is never modified on GPU, so no D2H copy of xi!
      cudaMemcpyAsync(d, d_dev, grid_bytes, cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(result, result_dev, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      const double ti = result[0];
      double tsi = result[1] * dv2g;

      if (it > skip) {
        const double wgt = 1.0 / tsi;
        si += wgt * ti;
        schi += wgt * ti * ti;
        swgt += wgt;
        *tgral = si / swgt;
        *chi2a = (schi - si * (*tgral)) / (static_cast<double>(it) - 0.9999);
        if (*chi2a < 0.0)
          *chi2a = 0.0;
        *sd = sqrt(1.0 / swgt);
        tsi = sqrt(tsi);
        *status = GetStatus(*tgral, *sd, it, epsrel, epsabs);
      }

      // Smooth and rebin contiguous d[j * ndmx_p1 + 1..nd]
      for (int j = 1; j <= ndim; j++) {
        double* dj = &d[j * ndmx_p1];
        double xo = dj[1];
        double xn = dj[2];
        dj[1] = 0.5 * (xo + xn);
        dt[j] = dj[1];

        for (int i = 2; i < nd; i++) {
          const double rc = xo + xn;
          xo = xn;
          xn = dj[i + 1];
          dj[i] = (rc + xn) * (1.0 / 3.0);
          dt[j] += dj[i];
        }
        dj[nd] = 0.5 * (xo + xn);
        dt[j] += dj[nd];
      }

      for (int j = 1; j <= ndim; j++) {
        if (dt[j] > 0.0) {
          const double* dj = &d[j * ndmx_p1];
          const double inv_dt = 1.0 / dt[j];
          double rc = 0.0;
          for (int i = 1; i <= nd; i++) {
            const double ratio = dj[i] * inv_dt;
            if (ratio > 0.0 && ratio < 1.0) {
              r[i] = pow((1.0 - ratio) / (-log(ratio)), Internal_Vegas_Params::get_ALPH());
            } else if (ratio >= 1.0) {
              r[i] = 1.0;
            } else {
              r[i] = 0.0;
            }
            rc += r[i];
          }
          if (rc > 0.0) {
            rebin(rc / xnd, nd, r, xin, &xi[j * ndmx_p1]);
          }
        }
      }
    }

    // Iterations without grid adjustment (only if itmax < titer and not converged)
    if (it <= titer && (*status)) {
      cudaMemcpyAsync(xi_dev, xi, grid_bytes, cudaMemcpyHostToDevice, stream);
      for (; it <= titer && (*status); (*iters)++, it++) {
        cudaMemsetAsync(result_dev, 0, 2 * sizeof(double), stream);
        const unsigned int seed = 2166136261u ^ (16777619u * static_cast<unsigned int>(it));

        vegas_kernelF<IntegT, ndim, GeneratorType>
          <<<params.nBlocks, params.nThreads, 0, stream>>>(
              integrand,
              static_cast<int>(ng),
              npg,
              xjac,
              dxg,
              result_dev,
              xnd,
              xi_dev,
              bounds,
              chunkSize,
              totalNumThreads,
              LastChunk,
              seed);

        cudaMemcpyAsync(result, result_dev, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        const double ti = result[0];
        double tsi = result[1] * dv2g;
        const double wgt = 1.0 / tsi;
        si += wgt * ti;
        schi += wgt * ti * ti;
        swgt += wgt;
        *tgral = si / swgt;
        *chi2a = (schi - si * (*tgral)) / (static_cast<double>(it) - 0.9999);
        if (*chi2a < 0.0)
          *chi2a = 0.0;
        *sd = sqrt(1.0 / swgt);
        tsi = sqrt(tsi);
        *status = GetStatus(*tgral, *sd, it, epsrel, epsabs);
      }
    }
  }

  template <typename IntegT,
            int ndim,
            bool DEBUG_MCUBES = false,
            typename GeneratorType = typename ::Curand_generator>
  numint::integration_result
  integrate(IntegT const& ig,
            double epsrel,
            double epsabs,
            double ncall,
            quad::Volume<double, ndim> const* volume,
            int totalIters = 15,
            int adjustIters = 15,
            int skipIters = 5,
            cudaStream_t stream = 0,
            VegasWorkspace* ws = nullptr)
  {
    numint::integration_result result;
    result.status = 1;
    result.iters = 0;
    result.neval = 0;
    vegas<IntegT, ndim, DEBUG_MCUBES, GeneratorType>(
        ig,
        epsrel,
        epsabs,
        ncall,
        &result.estimate,
        &result.errorest,
        &result.chi_sq,
        &result.status,
        &result.iters,
        totalIters,
        adjustIters,
        skipIters,
        volume,
        stream,
        ws);
    return result;
  }

  template <typename IntegT,
            int ndim,
            bool DEBUG_MCUBES = false,
            typename GeneratorType = typename ::Curand_generator>
  numint::integration_result
  integrate(IntegT const& ig,
            double epsrel,
            double epsabs,
            double ncall,
            quad::Volume<double, ndim> const* volume,
            int totalIters,
            int adjustIters,
            int skipIters,
            double& duration,
            cudaStream_t stream = 0,
            VegasWorkspace* ws = nullptr)
  {
    auto t0 = std::chrono::high_resolution_clock::now();
    auto res = integrate<IntegT, ndim, DEBUG_MCUBES, GeneratorType>(
        ig, epsrel, epsabs, ncall, volume, totalIters, adjustIters, skipIters, stream, ws);
    auto t1 = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration<double>(t1 - t0).count();
    return res;
  }

}

#endif
