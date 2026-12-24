#pragma once

#include <cuda_runtime.h>
#include "spt.cuh"

// struct holding static integration data (e.g P_linear, SPT permutations, etc.) -------------------
struct int_data {
  double* logk;
  double* logp0;
  double* slopes;
  double2* ps;        // packed {logp0[i], slopes[i]} for single 128-bit coalesced load
  spt_data* kernel_data;
  double logk1_eval;
  double logk2_eval;  // only used in bispectrum
  double k2_theta;    // only used in bispectrum
  double cutoff;
  double dk;
  double inv_dk;
  double logk0;
  int length;
};

// Reusable per-worker VEGAS pinned-host + device workspace (avoids per-k cudaMallocAsync/free)
struct VegasWorkspace {
  int max_ndim = 0;
  double* h_d = nullptr;
  double* h_xi = nullptr;
  double* h_result = nullptr;
  double* h_dt = nullptr;
  double* h_dx = nullptr;
  double* h_r = nullptr;
  double* h_xin = nullptr;

  double* d_result = nullptr;
  double* d_d = nullptr;
  double* d_xi = nullptr;
  double* d_dx = nullptr;
  double* d_regn = nullptr;

  void ensure(int ndim, cudaStream_t stream = 0);
  void release();
  ~VegasWorkspace() { release(); }
};

// Integration routines ----------------------------------------------------------------------------

__host__ double integrate_1loop(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream=0, bool print_result=false, int max_iter=5000, int skip=5,
  VegasWorkspace* ws=nullptr);

__host__ double integrate_2loop(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream=0, bool print_result=false, int max_iter=10000, int skip=20,
  VegasWorkspace* ws=nullptr);

__host__ double integrate_quad(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream=0, bool print_result=false, int max_iter=5000, int skip=5,
  VegasWorkspace* ws=nullptr);

__host__ double evaluate_bispectrum_0loop(int_data* idata, bool print_result=false);

__host__ double integrate_bispectrum_1loop(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream=0, bool print_result=false, int max_iter=100000, int skip=5,
  VegasWorkspace* ws=nullptr);

__host__ double evaluate_bispectrum_soundspeed_0loop(int_data* idata, bool print_result=false);
__host__ double evaluate_bispectrum_quad1_0loop(int_data* idata, bool print_result=false);
__host__ double evaluate_bispectrum_quad2_0loop(int_data* idata, bool print_result=false);
__host__ double evaluate_bispectrum_quad3_0loop(int_data* idata, bool print_result=false);

// Helper functions --------------------------------------------------------------------------------
void int_free(int_data h_idata);
int_data int_init(double logk[], double logp[], const int size, const double lambda);
int_data int_init_host(const double logk[], const double logp[], const int size, const double lambda);
void int_free_host(int_data h_idata);
