/* Holds all of the integration functions */

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "integrate.cuh"
#include "matter.cuh"

#include "cuda/mcubes/vegasT.cuh"

// -----------------------------------------------------------------------------
// VegasWorkspace: reusable pinned host + device buffers per worker/stream
// -----------------------------------------------------------------------------

void VegasWorkspace::ensure(int ndim, cudaStream_t /*stream*/) {
  if (ndim <= max_ndim && h_d != nullptr) return;
  release();
  max_ndim = ndim;
  constexpr int ndmx_p1 = Internal_Vegas_Params::get_NDMX_p1();
  const size_t grid_elems = static_cast<size_t>(ndim + 1) * ndmx_p1;
  const size_t grid_bytes = grid_elems * sizeof(double);

  cudaMallocHost(reinterpret_cast<void**>(&h_d), grid_bytes);
  cudaMallocHost(reinterpret_cast<void**>(&h_xi), grid_bytes);
  cudaMallocHost(reinterpret_cast<void**>(&h_result), 2 * sizeof(double));
  h_dt = static_cast<double*>(malloc((ndim + 1) * sizeof(double)));
  h_dx = static_cast<double*>(malloc((ndim + 1) * sizeof(double)));
  h_r = static_cast<double*>(malloc(ndmx_p1 * sizeof(double)));
  h_xin = static_cast<double*>(malloc(ndmx_p1 * sizeof(double)));

  cudaMalloc(reinterpret_cast<void**>(&d_result), 2 * sizeof(double));
  cudaMalloc(reinterpret_cast<void**>(&d_d), grid_bytes);
  cudaMalloc(reinterpret_cast<void**>(&d_xi), grid_bytes);
  d_dx = nullptr;
  d_regn = nullptr;
}

void VegasWorkspace::release() {
  if (h_d) { cudaFreeHost(h_d); h_d = nullptr; }
  if (h_xi) { cudaFreeHost(h_xi); h_xi = nullptr; }
  if (h_result) { cudaFreeHost(h_result); h_result = nullptr; }
  if (h_dt) { free(h_dt); h_dt = nullptr; }
  if (h_dx) { free(h_dx); h_dx = nullptr; }
  if (h_r) { free(h_r); h_r = nullptr; }
  if (h_xin) { free(h_xin); h_xin = nullptr; }
  if (d_result) { cudaFree(d_result); d_result = nullptr; }
  if (d_d) { cudaFree(d_d); d_d = nullptr; }
  if (d_xi) { cudaFree(d_xi); d_xi = nullptr; }
  if (d_dx) { cudaFree(d_dx); d_dx = nullptr; }
  if (d_regn) { cudaFree(d_regn); d_regn = nullptr; }
  max_ndim = 0;
}

// Helper: safely read host-or-device int_data and evaluate P_L(logk) on host
static double eval_logp_from_int_data(const int_data* idata, double logk_val) {
  // Copy just the single double2 entry needed (or direct read if host pointer)
  const double rel = logk_val - idata->logk0;
  int idx = static_cast<int>(floor(rel * idata->inv_dk));
  const int max_idx = idata->length - 2;
  idx = (idx < 0) ? 0 : ((idx > max_idx) ? max_idx : idx);

  double2 ab;
  cudaPointerAttributes attr;
  if (idata->ps != nullptr &&
      cudaPointerGetAttributes(&attr, idata->ps) == cudaSuccess &&
      attr.type == cudaMemoryTypeDevice) {
    cudaMemcpy(&ab, &idata->ps[idx], sizeof(double2), cudaMemcpyDeviceToHost);
  } else if (idata->ps != nullptr) {
    ab = idata->ps[idx];
  } else {
    // Fallback if caller manually constructed int_data
    double lp0, slp, lk0;
    if (cudaPointerGetAttributes(&attr, idata->logp0) == cudaSuccess &&
        attr.type == cudaMemoryTypeDevice) {
      cudaMemcpy(&lp0, &idata->logp0[idx], sizeof(double), cudaMemcpyDeviceToHost);
      cudaMemcpy(&slp, &idata->slopes[idx], sizeof(double), cudaMemcpyDeviceToHost);
      cudaMemcpy(&lk0, &idata->logk[idx], sizeof(double), cudaMemcpyDeviceToHost);
    } else {
      lp0 = idata->logp0[idx];
      slp = idata->slopes[idx];
      lk0 = idata->logk[idx];
    }
    return lp0 + (logk_val - lk0) * slp;
  }
  return fma(rel - static_cast<double>(idx) * idata->dk, ab.y, ab.x);
}

static int_data read_int_data_host(const int_data* idata) {
  int_data h;
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, idata) == cudaSuccess &&
      attr.type == cudaMemoryTypeDevice) {
    cudaMemcpy(&h, idata, sizeof(int_data), cudaMemcpyDeviceToHost);
  } else {
    h = *idata;
  }
  return h;
}

// -----------------------------------------------------------------------------
// Integration routines
// -----------------------------------------------------------------------------

__host__ double integrate_1loop(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream, bool print_result, int max_iter, int skip,
  VegasWorkspace* ws)
{
  const int_data h = read_int_data_host(idata);
  const double P_k = exp(eval_logp_from_int_data(&h, h.logk1_eval));
  fcn_1loop fcn(&h, P_k);
  constexpr int ndim = 2;
  quad::Volume<double, ndim> vol;

  auto result = cuda_mcubes::integrate<fcn_1loop, ndim, 0>(
      fcn, epsrel, epsabs, ncall, &vol, max_iter, max_iter, skip, stream, ws);

  if (print_result) {
    printf("Result = %f +/- %f\n", result.estimate, result.errorest);
    printf("\t neval = %zd\n", result.neval);
    printf("\t status = %d\n", result.status);
    printf("\t chisq = %f\n", result.chi_sq);
    printf("\t iters = %zd\n", result.iters);
  }
  return result.estimate;
}

__host__ double integrate_2loop(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream, bool print_result, int max_iter, int skip,
  VegasWorkspace* ws)
{
  const int_data h = read_int_data_host(idata);
  const double P_k = exp(eval_logp_from_int_data(&h, h.logk1_eval));
  fcn_2loop fcn(&h, P_k);
  constexpr int ndim = 5;
  quad::Volume<double, ndim> vol;

  auto result = cuda_mcubes::integrate<fcn_2loop, ndim, 0>(
      fcn, epsrel, epsabs, ncall, &vol, max_iter, max_iter, skip, stream, ws);

  if (print_result) {
    printf("Result = %f +/- %f\n", result.estimate, result.errorest);
    printf("\t neval = %zd\n", result.neval);
    printf("\t status = %d\n", result.status);
    printf("\t chisq = %f\n", result.chi_sq);
    printf("\t iters = %zd\n", result.iters);
  }
  return result.estimate;
}

__host__ double integrate_quad(int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream, bool print_result, int max_iter, int skip,
  VegasWorkspace* ws)
{
  const int_data h = read_int_data_host(idata);
  fcn_quad fcn(&h);
  constexpr int ndim = 2;
  quad::Volume<double, ndim> vol;

  auto result = cuda_mcubes::integrate<fcn_quad, ndim, 0>(
      fcn, epsrel, epsabs, ncall, &vol, max_iter, max_iter, skip, stream, ws);

  if (print_result) {
    printf("Result = %f +/- %f\n", result.estimate, result.errorest);
    printf("\t neval = %zd\n", result.neval);
    printf("\t status = %d\n", result.status);
    printf("\t chisq = %f\n", result.chi_sq);
    printf("\t iters = %zd\n", result.iters);
  }
  return result.estimate;
}

// -----------------------------------------------------------------------------
// Bispectrum: 0-loop terms evaluated directly on host (zero GPU launch overhead!)
// -----------------------------------------------------------------------------

static BispecTriangle build_triangle_from_int_data(const int_data& h) {
  BispecTriangle t;
  t.k1 = exp(h.logk1_eval);
  t.k2 = exp(h.logk2_eval);
  const double s2 = sin(h.k2_theta);
  const double c2 = cos(h.k2_theta);
  t.k2x = t.k2 * s2;
  t.k2z = t.k2 * c2;
  t.k3x = -t.k2x;
  t.k3z = -t.k2z - t.k1;
  t.k1_2 = t.k1 * t.k1;
  t.k2_2 = t.k2 * t.k2;
  t.k3_2 = t.k3x * t.k3x + t.k3z * t.k3z;
  t.k3 = sqrt(t.k3_2);

  t.k1dk2 = t.k1 * t.k2z;
  t.k1dk3 = t.k1 * t.k3z;
  t.k2dk3 = t.k2x * t.k3x + t.k2z * t.k3z;

  const double lp1 = eval_logp_from_int_data(&h, h.logk1_eval);
  const double lp2 = eval_logp_from_int_data(&h, h.logk2_eval);
  const double lp3 = eval_logp_from_int_data(&h, 0.5 * log(t.k3_2));
  t.P1 = exp(lp1);
  t.P2 = exp(lp2);
  t.P3 = exp(lp3);
  t.P1P2 = exp(lp1 + lp2);
  t.P1P3 = exp(lp1 + lp3);
  t.P2P3 = exp(lp2 + lp3);

  t.F2_12 = spt_fast::f2_from_dots(t.k1_2, t.k2_2, t.k1dk2);
  t.F2_13 = spt_fast::f2_from_dots(t.k1_2, t.k3_2, t.k1dk3);
  t.F2_23 = spt_fast::f2_from_dots(t.k2_2, t.k3_2, t.k2dk3);

  const double w12 = t.F2_12 * t.P1P2;
  const double w13 = t.F2_13 * t.P1P3;
  const double w23 = t.F2_23 * t.P2P3;
  t.B321_c1 = 12.0 * (w13 + w12);
  t.B321_c2 = 12.0 * (w23 + w12);
  t.B321_c3 = 12.0 * (w23 + w13);
  return t;
}

__host__ double evaluate_bispectrum_0loop(int_data* idata, bool print_result) {
  const int_data h = read_int_data_host(idata);
  const BispecTriangle t = build_triangle_from_int_data(h);
  const double res = 2.0 * (t.F2_23 * t.P2P3 + t.F2_13 * t.P1P3 + t.F2_12 * t.P1P2);
  if (print_result) { printf("Result = %f\n", res); }
  return res;
}

__host__ double integrate_bispectrum_1loop(
  int_data* idata, double epsrel, double epsabs,
  double ncall, cudaStream_t stream, bool print_result, int max_iter, int skip,
  VegasWorkspace* ws)
{
  const int_data h = read_int_data_host(idata);
  const BispecTriangle t = build_triangle_from_int_data(h);
  fcn_bispectrum_1loop fcn(&h, t);
  constexpr int ndim = 3;
  quad::Volume<double, ndim> vol;

  auto result = cuda_mcubes::integrate<fcn_bispectrum_1loop, ndim, 0>(
      fcn, epsrel, epsabs, ncall, &vol, max_iter, max_iter, skip, stream, ws);

  if (print_result) {
    printf("Result = %f +/- %f\n", result.estimate, result.errorest);
    printf("\t neval = %zd\n", result.neval);
    printf("\t status = %d\n", result.status);
    printf("\t chisq = %f\n", result.chi_sq);
    printf("\t iters = %zd\n", result.iters);
  }
  return result.estimate;
}

__host__ double evaluate_bispectrum_soundspeed_0loop(int_data* idata, bool print_result) {
  const int_data h = read_int_data_host(idata);
  const BispecTriangle t = build_triangle_from_int_data(h);
  const double res = (t.k1_2 + t.k2_2 + t.k3_2) *
                     (t.F2_23 * t.P2P3 + t.F2_13 * t.P1P3 + t.F2_12 * t.P1P2);
  if (print_result) { printf("Result = %f\n", res); }
  return res;
}

__host__ double evaluate_bispectrum_quad1_0loop(int_data* idata, bool print_result) {
  const int_data h = read_int_data_host(idata);
  const BispecTriangle t = build_triangle_from_int_data(h);
  const double res = 2.0 * (t.k1_2 * t.P2P3 + t.k2_2 * t.P1P3 + t.k3_2 * t.P1P2);
  if (print_result) { printf("Result = %f\n", res); }
  return res;
}

__host__ double evaluate_bispectrum_quad2_0loop(int_data* idata, bool print_result) {
  const int_data h = read_int_data_host(idata);
  const BispecTriangle t = build_triangle_from_int_data(h);
  auto e22 = [](double q1sq, double q2sq, double q1dq2) {
    return 0.5 * (q1sq + q2sq) + 2.0 * q1dq2 + 0.5 * (q1dq2 * q1dq2) * (1.0 / q1sq + 1.0 / q2sq);
  };
  const double res = 2.0 * (
      e22(t.k2_2, t.k3_2, t.k2dk3) * t.P2P3 +
      e22(t.k1_2, t.k3_2, t.k1dk3) * t.P1P3 +
      e22(t.k1_2, t.k2_2, t.k1dk2) * t.P1P2);
  if (print_result) { printf("Result = %f\n", res); }
  return res;
}

__host__ double evaluate_bispectrum_quad3_0loop(int_data* idata, bool print_result) {
  const int_data h = read_int_data_host(idata);
  const BispecTriangle t = build_triangle_from_int_data(h);
  auto e23 = [](double q1sq, double q2sq, double q1dq2) {
    return (q1sq + q1dq2) * (q2sq + q1dq2) * q1dq2 / (q1sq * q2sq);
  };
  const double res = 2.0 * (
      e23(t.k2_2, t.k3_2, t.k2dk3) * t.P2P3 +
      e23(t.k1_2, t.k3_2, t.k1dk3) * t.P1P3 +
      e23(t.k1_2, t.k2_2, t.k1dk2) * t.P1P2);
  if (print_result) { printf("Result = %f\n", res); }
  return res;
}

/*------------------------------------------------------------------------------
--------------------------------------------------------------------------------
--- Data setup and teardown --------------------------------------------------*/

int_data int_init(double logk[], double logp[], const int size, const double lambda)
{
  const double step_size = (logk[size - 1] - logk[0]) / (size - 1);

  std::vector<double> slopes(size, 0.0);
  std::vector<double2> ps(size);
  for (int i = 0; i < size - 1; i++) {
    slopes[i] = (logp[i + 1] - logp[i]) / step_size;
    ps[i] = make_double2(logp[i], slopes[i]);
  }
  slopes[size - 1] = (size >= 2) ? slopes[size - 2] : 0.0;
  ps[size - 1] = make_double2(logp[size - 1], slopes[size - 1]);

  double* d_logk = nullptr;
  double* d_logp = nullptr;
  double* d_slopes = nullptr;
  double2* d_ps = nullptr;

  cudaMalloc(&d_logk,   size * sizeof(double));
  cudaMalloc(&d_logp,   size * sizeof(double));
  cudaMalloc(&d_slopes, size * sizeof(double));
  cudaMalloc(&d_ps,     size * sizeof(double2));

  cudaMemcpy(d_logk,   logk,          size * sizeof(double),  cudaMemcpyHostToDevice);
  cudaMemcpy(d_logp,   logp,          size * sizeof(double),  cudaMemcpyHostToDevice);
  cudaMemcpy(d_slopes, slopes.data(), size * sizeof(double),  cudaMemcpyHostToDevice);
  cudaMemcpy(d_ps,     ps.data(),     size * sizeof(double2), cudaMemcpyHostToDevice);

  int_data h_idata;
  h_idata.logk        = d_logk;
  h_idata.logp0       = d_logp;
  h_idata.slopes      = d_slopes;
  h_idata.ps          = d_ps;
  h_idata.kernel_data = nullptr;
  h_idata.cutoff      = lambda;
  h_idata.dk          = step_size;
  h_idata.inv_dk      = 1.0 / step_size;
  h_idata.logk0       = logk[0];
  h_idata.logk1_eval  = 0.0;
  h_idata.logk2_eval  = 0.0;
  h_idata.k2_theta    = 0.0;
  h_idata.length      = size;
  return h_idata;
}

void int_free(int_data h_idata)
{
  if (h_idata.kernel_data) spt_free(h_idata.kernel_data);
  if (h_idata.logk)   cudaFree(h_idata.logk);
  if (h_idata.logp0)  cudaFree(h_idata.logp0);
  if (h_idata.slopes) cudaFree(h_idata.slopes);
  if (h_idata.ps)     cudaFree(h_idata.ps);
}

int_data int_init_host(const double logk[], const double logp[], const int size, const double lambda)
{
  const double step_size = (logk[size - 1] - logk[0]) / (size - 1);
  double2* h_ps = static_cast<double2*>(malloc(size * sizeof(double2)));
  for (int i = 0; i < size - 1; i++) {
    const double slp = (logp[i + 1] - logp[i]) / step_size;
    h_ps[i] = make_double2(logp[i], slp);
  }
  h_ps[size - 1] = make_double2(logp[size - 1], (size >= 2) ? h_ps[size - 2].y : 0.0);

  int_data h_idata;
  h_idata.logk        = nullptr;
  h_idata.logp0       = nullptr;
  h_idata.slopes      = nullptr;
  h_idata.ps          = h_ps;
  h_idata.kernel_data = nullptr;
  h_idata.cutoff      = lambda;
  h_idata.dk          = step_size;
  h_idata.inv_dk      = 1.0 / step_size;
  h_idata.logk0       = logk[0];
  h_idata.logk1_eval  = 0.0;
  h_idata.logk2_eval  = 0.0;
  h_idata.k2_theta    = 0.0;
  h_idata.length      = size;
  return h_idata;
}

void int_free_host(int_data h_idata)
{
  if (h_idata.ps) free(h_idata.ps);
}
