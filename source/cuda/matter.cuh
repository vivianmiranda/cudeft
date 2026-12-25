#pragma once

#include <cmath>
#include <cuda_runtime.h>
#include <vector_types.h>
#include "spt.cuh"
#include "spt_fast.cuh"
#include "integrate.cuh"
#include "interpolator.cuh"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace cudeft_const {
  static constexpr double INV_TWO_PI_3 = 1.0 / (8.0 * M_PI * M_PI * M_PI);
  static constexpr double INV_TWO_PI_6 = INV_TWO_PI_3 * INV_TWO_PI_3;
  static constexpr double LOG_QMIN     = -9.21034037197618273607; // log(1e-4)
}

// Legacy callable prototypes (inlined below for zero ABI overhead)
__host__ __device__ __forceinline__ double integrand_1loop(double integration_vars[], size_t dim, void * userdata);
__host__ __device__ __forceinline__ double integrand_2loop(double integration_vars[], size_t dim, void * userdata);
__host__ __device__ __forceinline__ double integrand_quad(double integration_vars[], size_t dim, void * userdata);
__host__ __device__ __forceinline__ double bispectrum_0loop(int_data* data);
__host__ __device__ __forceinline__ double bispectrum_1loop(double integration_vars[], size_t dim, void * userdata);
__host__ __device__ __forceinline__ double bispectrum_soundspeed_0loop(int_data* data);
__host__ __device__ __forceinline__ double bispectrum_quadratic1_0loop(int_data* data);
__host__ __device__ __forceinline__ double bispectrum_quadratic2_0loop(int_data* data);
__host__ __device__ __forceinline__ double bispectrum_quadratic3_0loop(int_data* data);

// -----------------------------------------------------------------------------
// Fast inline core evaluators (scalar-invariant algebra, zero recursion, zero sqrt)
// -----------------------------------------------------------------------------

__host__ __device__ __forceinline__ double eval_1loop_core(
    const LinearSpectrumView& spec,
    double k, double k2, double P_k,
    double u, double qtheta1)
{
  const double q = exp(u);
  const double q2 = q * q;
  double sq, cq;
#ifdef __CUDA_ARCH__
  sincos(qtheta1, &sq, &cq);
#else
  sq = sin(qtheta1);
  cq = cos(qtheta1);
#endif
  const double kdq = k * q * cq;
  const double P_q = exp(spec.eval(u));

  double acc = 0.0;
  // kmq > q  <=>  k^2 - 2*k*q*cos(theta) > 0
  const double kmq_diff = k2 - 2.0 * kdq;
  if (kmq_diff > 0.0) {
    const double kmq2 = kmq_diff + q2;
    // Q2_1 = (k - q, q): d11 = kmq2, d22 = q2, d12 = kdq - q2
    const double f2 = spt_fast::f2_from_dots(kmq2, q2, kdq - q2);
    const double P_kmq = exp(spec.eval(0.5 * log(kmq2)));
    acc += 2.0 * f2 * f2 * P_kmq;
  }
  // kpq > q  <=>  k^2 + 2*k*q*cos(theta) > 0
  const double kpq_diff = k2 + 2.0 * kdq;
  if (kpq_diff > 0.0) {
    const double kpq2 = kpq_diff + q2;
    // Q2_2 = (k + q, -q): d11 = kpq2, d22 = q2, d12 = -kdq - q2
    const double f2 = spt_fast::f2_from_dots(kpq2, q2, -kdq - q2);
    const double P_kpq = exp(spec.eval(0.5 * log(kpq2)));
    acc += 2.0 * f2 * f2 * P_kpq;
  }

  const double f3 = spt_fast::f3_closed_from_dots(k2, q2, kdq);
  acc += 6.0 * f3 * P_k;

  // fourier_factor * 2*pi * q^3 * sin(theta) * P_q = (1 / (4*pi^2)) * q^3 * sin(theta) * P_q
  return (cudeft_const::INV_TWO_PI_3 * 2.0 * M_PI) * (q2 * q * sq) * P_q * acc;
}

__host__ __device__ __forceinline__ double eval_quad_core(
    const LinearSpectrumView& spec,
    double k, double k2,
    double u, double qtheta1)
{
  const double q = exp(u);
  const double q2 = q * q;
  double sq, cq;
#ifdef __CUDA_ARCH__
  sincos(qtheta1, &sq, &cq);
#else
  sq = sin(qtheta1);
  cq = cos(qtheta1);
#endif
  const double kdq = k * q * cq;
  const double P_q = exp(spec.eval(u));

  double acc = 0.0;
  const double kmq_diff = k2 - 2.0 * kdq;
  if (kmq_diff > 0.0) {
    const double kmq2 = kmq_diff + q2;
    const double f2 = spt_fast::f2_from_dots(kmq2, q2, kdq - q2);
    const double P_kmq = exp(spec.eval(0.5 * log(kmq2)));
    acc += 2.0 * f2 * P_kmq;
  }
  const double kpq_diff = k2 + 2.0 * kdq;
  if (kpq_diff > 0.0) {
    const double kpq2 = kpq_diff + q2;
    const double f2 = spt_fast::f2_from_dots(kpq2, q2, -kdq - q2);
    const double P_kpq = exp(spec.eval(0.5 * log(kpq2)));
    acc += 2.0 * f2 * P_kpq;
  }

  return (cudeft_const::INV_TWO_PI_3 * 2.0 * M_PI) * (q2 * q * sq) * P_q * acc;
}

__host__ __device__ __forceinline__ double eval_2loop_core(
    const LinearSpectrumView& spec,
    double k, double k2, double P_k,
    double u1, double qtheta1, double u2, double qtheta2, double qphi2)
{
  if (!(u2 > u1)) return 0.0;

  const double q1 = exp(u1);
  const double q2 = exp(u2);
  const double Q1 = q1 * q1;
  const double Q2 = q2 * q2;

  double st1, ct1, st2, ct2, sp2, cp2;
#ifdef __CUDA_ARCH__
  sincos(qtheta1, &st1, &ct1);
  sincos(qtheta2, &st2, &ct2);
  sincos(qphi2,   &sp2, &cp2);
#else
  st1 = sin(qtheta1); ct1 = cos(qtheta1);
  st2 = sin(qtheta2); ct2 = cos(qtheta2);
  sp2 = sin(qphi2);   cp2 = cos(qphi2);
#endif

  // Fundamental scalar invariants: K = k^2, Q1 = q1^2, Q2 = q2^2, A = k.q1, B = k.q2, C = q1.q2
  const double A = k * q1 * ct1;
  const double B = k * q2 * ct2;
  const double C = q1 * q2 * (st1 * st2 * cp2 + ct1 * ct2);

  // 1) F5 + F3_1 * F3_2 (simultaneous bottom-up evaluation, zero recursion!)
  double f3_1, f3_2;
  const double f5 = spt_fast::f5_closed_from_dots(k2, Q1, Q2, A, B, C, f3_1, f3_2);

  const double P_q1q2 = exp(spec.eval(u1) + spec.eval(u2));
  double res = (60.0 * f5 + 18.0 * f3_1 * f3_2) * P_k;

  // 2) F2 * F4 terms (4 sign permutations, exact F2 returned as byproduct of F4!)
  // (a) kmq1 > q1 <=> k^2 - 2*A > 0: a = +q1, b = k - q1, p = q2
  //     aa = Q1, bb = kmq1^2, pp = Q2, ab = A - Q1, ap = C, bp = B - C
  const double kmq1_diff = k2 - 2.0 * A;
  if (kmq1_diff > 0.0) {
    const double kmq1_sq = kmq1_diff + Q1;
    double f2;
    const double f4 = spt_fast::f4_pair_from_dots(Q1, kmq1_sq, Q2, A - Q1, C, B - C, &f2);
    res += 24.0 * f2 * f4 * exp(spec.eval(0.5 * log(kmq1_sq)));
  }

  // (b) kpq1 > q1 <=> k^2 + 2*A > 0: a = -q1, b = k + q1, p = q2
  //     aa = Q1, bb = kpq1^2, pp = Q2, ab = -A - Q1, ap = -C, bp = B + C
  const double kpq1_diff = k2 + 2.0 * A;
  if (kpq1_diff > 0.0) {
    const double kpq1_sq = kpq1_diff + Q1;
    double f2;
    const double f4 = spt_fast::f4_pair_from_dots(Q1, kpq1_sq, Q2, -A - Q1, -C, B + C, &f2);
    res += 24.0 * f2 * f4 * exp(spec.eval(0.5 * log(kpq1_sq)));
  }

  // (c) kmq2 > q2 <=> k^2 - 2*B > 0: a = +q2, b = k - q2, p = q1
  //     aa = Q2, bb = kmq2^2, pp = Q1, ab = B - Q2, ap = C, bp = A - C
  const double kmq2_diff = k2 - 2.0 * B;
  if (kmq2_diff > 0.0) {
    const double kmq2_sq = kmq2_diff + Q2;
    double f2;
    const double f4 = spt_fast::f4_pair_from_dots(Q2, kmq2_sq, Q1, B - Q2, C, A - C, &f2);
    res += 24.0 * f2 * f4 * exp(spec.eval(0.5 * log(kmq2_sq)));
  }

  // (d) kpq2 > q2 <=> k^2 + 2*B > 0: a = -q2, b = k + q2, p = q1
  //     aa = Q2, bb = kpq2^2, pp = Q1, ab = -B - Q2, ap = -C, bp = A + C
  const double kpq2_diff = k2 + 2.0 * B;
  if (kpq2_diff > 0.0) {
    const double kpq2_sq = kpq2_diff + Q2;
    double f2;
    const double f4 = spt_fast::f4_pair_from_dots(Q2, kpq2_sq, Q1, -B - Q2, -C, A + C, &f2);
    res += 24.0 * f2 * f4 * exp(spec.eval(0.5 * log(kpq2_sq)));
  }

  // 3) F3^2 terms (4 sign permutations of (±q1, ±q2, k ∓ q1 ∓ q2))
  // Note: |k - s1*q1 - s2*q2|^2 > Q2 <=> k^2 + Q1 - 2*s1*A - 2*s2*B + 2*s1*s2*C > 0
  // For a = s1*q1, b = s2*q2, c = k - s1*q1 - s2*q2:
  //   aa = Q1, bb = Q2, cc = |c|^2, ab = s1*s2*C, ac = s1*A - Q1 - s1*s2*C, bc = s2*B - s1*s2*C - Q2
  const double base_kq1 = k2 + Q1;

  // (s1=+1, s2=+1): c = k - q1 - q2
  const double d_mm = base_kq1 - 2.0 * A - 2.0 * B + 2.0 * C;
  if (d_mm > 0.0) {
    const double cc = d_mm + Q2;
    const double f3 = spt_fast::f3_from_dots(Q1, Q2, cc,  C,  A - Q1 - C,  B - C - Q2);
    res += 9.0 * f3 * f3 * exp(spec.eval(0.5 * log(cc)));
  }

  // (s1=-1, s2=+1): c = k + q1 - q2
  const double d_pm = base_kq1 + 2.0 * A - 2.0 * B - 2.0 * C;
  if (d_pm > 0.0) {
    const double cc = d_pm + Q2;
    const double f3 = spt_fast::f3_from_dots(Q1, Q2, cc, -C, -A - Q1 + C,  B + C - Q2);
    res += 9.0 * f3 * f3 * exp(spec.eval(0.5 * log(cc)));
  }

  // (s1=+1, s2=-1): c = k - q1 + q2
  const double d_mp = base_kq1 - 2.0 * A + 2.0 * B - 2.0 * C;
  if (d_mp > 0.0) {
    const double cc = d_mp + Q2;
    const double f3 = spt_fast::f3_from_dots(Q1, Q2, cc, -C,  A - Q1 + C, -B + C - Q2);
    res += 9.0 * f3 * f3 * exp(spec.eval(0.5 * log(cc)));
  }

  // (s1=-1, s2=-1): c = k + q1 + q2
  const double d_pp = base_kq1 + 2.0 * A + 2.0 * B + 2.0 * C;
  if (d_pp > 0.0) {
    const double cc = d_pp + Q2;
    const double f3 = spt_fast::f3_from_dots(Q1, Q2, cc,  C, -A - Q1 - C, -B - C - Q2);
    res += 9.0 * f3 * f3 * exp(spec.eval(0.5 * log(cc)));
  }

  const double jac = (cudeft_const::INV_TWO_PI_6 * 2.0 * M_PI) * (Q1 * q1 * st1) * (Q2 * q2 * st2);
  return jac * P_q1q2 * res;
}

// -----------------------------------------------------------------------------
// Bispectrum precomputed triangle geometry + fast inline 1-loop evaluator
// -----------------------------------------------------------------------------

struct BispecTriangle {
  double k1, k2, k3;
  double k1_2, k2_2, k3_2;
  double k2x, k2z, k3x, k3z;
  double k1dk2, k1dk3, k2dk3;
  double P1, P2, P3;
  double P1P2, P1P3, P2P3;
  double F2_12, F2_13, F2_23;
  double B321_c1, B321_c2, B321_c3; // precomputed coefficients for F3(k_a, q, -q)
};

__host__ __device__ __forceinline__ BispecTriangle make_bispec_triangle(
    const LinearSpectrumView& spec,
    double logk1, double logk2, double k2_theta)
{
  BispecTriangle t;
  t.k1 = exp(logk1);
  t.k2 = exp(logk2);
  const double s2 = sin(k2_theta);
  const double c2 = cos(k2_theta);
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

  const double lp1 = spec.eval(logk1);
  const double lp2 = spec.eval(logk2);
  const double lp3 = spec.eval(0.5 * log(t.k3_2));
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

// Helper for B_321_1 + B_222 for one sign of q (passed via dots d1=k1.q, d2=k2.q, d3=k3.q
// and squared norms m1=|k1-q|^2, m2=|k2-q|^2, m3=|k3-q|^2, p1=|k1+q|^2, p2=|k2+q|^2, p3=|k3+q|^2,
// plus pre-evaluated P_m1..P_p3).
__host__ __device__ __forceinline__ double eval_bispec_open_sign(
    const BispecTriangle& t,
    double q2, double d1, double d2, double d3,
    double m1, double m2, double m3, double p1, double p2,
    double Pm1, double Pm2, double Pm3, double Pp1, double Pp2)
{
  double acc = 0.0;

  // --- B_321_1 (deduplicated: each F2(q, k_a - q) computed once instead of twice!) ---
  if (m2 > q2) {
    // a = k_other, b = q, c = k2 - q
    const double f2 = spt_fast::f2_from_dots(q2, m2, d2 - q2);
    // perm 1: k3, q, k2-q
    const double f3_a = spt_fast::f3_from_dots(t.k3_2, q2, m2, d3, t.k2dk3 - d3, d2 - q2);
    // perm 5: k1, q, k2-q
    const double f3_b = spt_fast::f3_from_dots(t.k1_2, q2, m2, d1, t.k1dk2 - d1, d2 - q2);
    acc += 12.0 * f2 * Pm2 * (f3_a * t.P3 + f3_b * t.P1);
  }
  if (m3 > q2) {
    const double f2 = spt_fast::f2_from_dots(q2, m3, d3 - q2);
    // perm 2: k2, q, k3-q
    const double f3_a = spt_fast::f3_from_dots(t.k2_2, q2, m3, d2, t.k2dk3 - d2, d3 - q2);
    // perm 4: k1, q, k3-q
    const double f3_b = spt_fast::f3_from_dots(t.k1_2, q2, m3, d1, t.k1dk3 - d1, d3 - q2);
    acc += 12.0 * f2 * Pm3 * (f3_a * t.P2 + f3_b * t.P1);
  }
  if (m1 > q2) {
    const double f2 = spt_fast::f2_from_dots(q2, m1, d1 - q2);
    // perm 3: k3, q, k1-q
    const double f3_a = spt_fast::f3_from_dots(t.k3_2, q2, m1, d3, t.k1dk3 - d3, d1 - q2);
    // perm 6: k2, q, k1-q
    const double f3_b = spt_fast::f3_from_dots(t.k2_2, q2, m1, d2, t.k1dk2 - d2, d1 - q2);
    acc += 12.0 * f2 * Pm1 * (f3_a * t.P3 + f3_b * t.P2);
  }

  // --- B_222 (deduplicated: Q1/Q4 merged, shared F2(k3-q,q) and F2(k2+q,-q)) ---
  const bool k3mq_g_q = (m3 > q2);
  const bool k2pq_g_q = (p2 > q2);
  const bool q1_or_q4 = (k3mq_g_q && k2pq_g_q) || ((q2 > m3) && (q2 > p2));
  const bool do_q2    = k3mq_g_q && (p1 > m3);
  const bool do_q3    = k2pq_g_q && (m1 > p2);

  double f2_m3_q = 0.0;
  if (q1_or_q4 || do_q2) {
    f2_m3_q = spt_fast::f2_from_dots(m3, q2, d3 - q2); // F2(k3-q, q)
  }
  double f2_p2_mq = 0.0;
  if (q1_or_q4 || do_q3) {
    f2_p2_mq = spt_fast::f2_from_dots(p2, q2, -d2 - q2); // F2(k2+q, -q)
  }

  if (q1_or_q4) {
    // F2(k3-q, k2+q): (k3-q).(k2+q) = k2.k3 + d3 - d2 - q2
    const double f2_3 = spt_fast::f2_from_dots(m3, p2, t.k2dk3 + d3 - d2 - q2);
    acc += 8.0 * f2_m3_q * f2_p2_mq * f2_3 * Pm3 * Pp2;
  }
  if (do_q2) {
    // F2(k1+q, k3-q) * F2(k1+q, -q): (k1+q).(k3-q) = k1.k3 - d1 + d3 - q2
    const double f2_2 = spt_fast::f2_from_dots(p1, m3, t.k1dk3 - d1 + d3 - q2);
    const double f2_3 = spt_fast::f2_from_dots(p1, q2, -d1 - q2);
    acc += 8.0 * f2_m3_q * f2_2 * f2_3 * Pm3 * Pp1;
  }
  if (do_q3) {
    // F2(k1-q, k2+q) * F2(k1-q, q): (k1-q).(k2+q) = k1.k2 + d1 - d2 - q2
    const double f2_1 = spt_fast::f2_from_dots(m1, p2, t.k1dk2 + d1 - d2 - q2);
    const double f2_3 = spt_fast::f2_from_dots(m1, q2, d1 - q2);
    acc += 8.0 * f2_1 * f2_p2_mq * f2_3 * Pm1 * Pp2;
  }

  return acc;
}

// Compute B_411 + B_321_2 sharing FG2(k_i, ±q) and FG3(k_i, q, -q) across all 3 permutations!
__host__ __device__ __forceinline__ double eval_bispec_closed(
    const BispecTriangle& t,
    double q2, double d1, double d2, double d3)
{
  // Shared FG2(k_i, ±q) and FG3(k_i, q, -q) computed ONCE for all 3 legs!
  const double m1 = t.k1_2 + q2 - 2.0 * d1, p1 = t.k1_2 + q2 + 2.0 * d1;
  const double m2 = t.k2_2 + q2 - 2.0 * d2, p2 = t.k2_2 + q2 + 2.0 * d2;
  const double m3 = t.k3_2 + q2 - 2.0 * d3, p3 = t.k3_2 + q2 + 2.0 * d3;

  const auto k1p = spt_fast::fg2_from_dots(t.k1_2, q2,  d1);
  const auto k1m = spt_fast::fg2_from_dots(t.k1_2, q2, -d1);
  const auto k2p = spt_fast::fg2_from_dots(t.k2_2, q2,  d2);
  const auto k2m = spt_fast::fg2_from_dots(t.k2_2, q2, -d2);
  const auto k3p = spt_fast::fg2_from_dots(t.k3_2, q2,  d3);
  const auto k3m = spt_fast::fg2_from_dots(t.k3_2, q2, -d3);

  const double g3_00 = 7.0 / 18.0, g3_01 = 1.0 / 9.0, g3_10 = 1.0 / 6.0, g3_11 = 1.0 / 3.0;
  const double fac3 = 2.0 / 3.0;

  spt_fast::FG<double> g3_1 = {0.0, 0.0};
  spt_fast::combine_1n_fg(g3_1, q2, m1,  d1 - q2, k1m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_1, q2, p1, -d1 - q2, k1p, fac3, g3_00, g3_01, g3_10, g3_11);

  spt_fast::FG<double> g3_2 = {0.0, 0.0};
  spt_fast::combine_1n_fg(g3_2, q2, m2,  d2 - q2, k2m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_2, q2, p2, -d2 - q2, k2p, fac3, g3_00, g3_01, g3_10, g3_11);

  spt_fast::FG<double> g3_3 = {0.0, 0.0};
  spt_fast::combine_1n_fg(g3_3, q2, m3,  d3 - q2, k3m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_3, q2, p3, -d3 - q2, k3p, fac3, g3_00, g3_01, g3_10, g3_11);

  // 2 * B_321_2 (reuses g3_1.f, g3_2.f, g3_3.f directly!)
  double acc = t.B321_c1 * g3_1.f + t.B321_c2 * g3_2.f + t.B321_c3 * g3_3.f;

  // Helper lambda for F4(a, b, q, -q) reusing precomputed FG2(a,±q), FG2(b,±q), FG3(a,q,-q), FG3(b,q,-q)
  // Note: for triangle k1+k2+k3 = 0, a+b = -c, so |a+b|^2 = c^2, (a+b).q = -c.q, |a+b±q|^2 = |c∓q|^2!
  auto f4_from_pre = [&](double aa, double bb, double ab, double ap, double bp,
                         double cc, double cp_norm2, double cm_norm2,
                         double ap2, double am2, double bp2, double bm2,
                         spt_fast::FG<double> k_ap, spt_fast::FG<double> k_am,
                         spt_fast::FG<double> k_bp, spt_fast::FG<double> k_bm,
                         spt_fast::FG<double> k_appm, spt_fast::FG<double> k_bppm) -> double
  {
    const auto k_ab = spt_fast::fg2_from_dots(aa, bb, ab);
    // {a, b, +q}: sum = a+b+q = -c+q -> norm2 = |c-q|^2 = cm_norm2
    spt_fast::FG<double> k_abp = {0.0, 0.0};
    if (cm_norm2 > 0.0) {
      spt_fast::combine_1n_fg(k_abp, aa, bp2, ab + ap, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abp, bb, ap2, ab + bp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abp, q2, cc,  ap + bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
    }
    // {a, b, -q}: sum = a+b-q = -c-q -> norm2 = |c+q|^2 = cp_norm2
    spt_fast::FG<double> k_abm = {0.0, 0.0};
    if (cp_norm2 > 0.0) {
      spt_fast::combine_1n_fg(k_abm, aa, bm2, ab - ap, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abm, bb, am2, ab - bp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
      spt_fast::combine_1n_fg(k_abm, q2, cc, -ap - bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
    }

    const double g4_00 = 3.0 / 11.0, g4_01 = 2.0 / 33.0;
    double f4 = 0.0;
    f4 += spt_fast::combine_1n_f_only(aa, bb, ab, k_bppm, 0.5, g4_00, g4_01);
    f4 += spt_fast::combine_1n_f_only(bb, aa, ab, k_appm, 0.5, g4_00, g4_01);
    f4 += spt_fast::combine_1n_f_only(q2, cp_norm2,  ap + bp - q2, k_abm, 0.5, g4_00, g4_01);
    f4 += spt_fast::combine_1n_f_only(q2, cm_norm2, -ap - bp - q2, k_abp, 0.5, g4_00, g4_01);
    f4 += spt_fast::combine_f_only(ap2, bm2, ab - ap + bp - q2, k_ap, k_bm, 1.0 / 3.0, g4_00, g4_01);
    f4 += spt_fast::combine_f_only(am2, bp2, ab + ap - bp - q2, k_am, k_bp, 1.0 / 3.0, g4_00, g4_01);
    return f4;
  };

  // 2 * B_411:
  const double f4_23 = f4_from_pre(t.k2_2, t.k3_2, t.k2dk3, d2, d3, t.k1_2, p1, m1, p2, m2, p3, m3, k2p, k2m, k3p, k3m, g3_2, g3_3);
  const double f4_13 = f4_from_pre(t.k1_2, t.k3_2, t.k1dk3, d1, d3, t.k2_2, p2, m2, p1, m1, p3, m3, k1p, k1m, k3p, k3m, g3_1, g3_3);
  const double f4_12 = f4_from_pre(t.k1_2, t.k2_2, t.k1dk2, d1, d2, t.k3_2, p3, m3, p1, m1, p2, m2, k1p, k1m, k2p, k2m, g3_1, g3_2);

  acc += 24.0 * (t.P2P3 * f4_23 + t.P1P3 * f4_13 + t.P1P2 * f4_12);
  return acc;
}

__host__ __device__ __forceinline__ double eval_bispec_1loop_core(
    const LinearSpectrumView& spec,
    const BispecTriangle& t,
    double u, double phi, double theta)
{
  const double q = exp(u);
  const double q2 = q * q;
  double sp, cp, st, ct;
#ifdef __CUDA_ARCH__
  sincos(phi,   &sp, &cp);
  sincos(theta, &st, &ct);
#else
  sp = sin(phi);   cp = cos(phi);
  st = sin(theta); ct = cos(theta);
#endif
  const double qx = q * st * cp;
  const double qz = q * ct;

  const double d1 = t.k1 * qz;
  const double d2 = t.k2x * qx + t.k2z * qz;
  const double d3 = -d1 - d2; // exact: k3 = -k1 - k2

  const double m1 = t.k1_2 + q2 - 2.0 * d1;
  const double m2 = t.k2_2 + q2 - 2.0 * d2;
  const double m3 = t.k3_2 + q2 - 2.0 * d3;
  const double p1 = t.k1_2 + q2 + 2.0 * d1;
  const double p2 = t.k2_2 + q2 + 2.0 * d2;
  const double p3 = t.k3_2 + q2 + 2.0 * d3;

  const double P_q = exp(spec.eval(u));

  // Evaluate each of the 6 P(|k_i ± q|) AT MOST ONCE across B_321_1(±q) and B_222(±q)!
  const double Pm1 = (m1 > 0.0) ? exp(spec.eval(0.5 * log(m1))) : 0.0;
  const double Pm2 = (m2 > 0.0) ? exp(spec.eval(0.5 * log(m2))) : 0.0;
  const double Pm3 = (m3 > 0.0) ? exp(spec.eval(0.5 * log(m3))) : 0.0;
  const double Pp1 = (p1 > 0.0) ? exp(spec.eval(0.5 * log(p1))) : 0.0;
  const double Pp2 = (p2 > 0.0) ? exp(spec.eval(0.5 * log(p2))) : 0.0;
  const double Pp3 = (p3 > 0.0) ? exp(spec.eval(0.5 * log(p3))) : 0.0;

  double acc = eval_bispec_closed(t, q2, d1, d2, d3);
  // +q pass: m_i = |k_i - q|^2, p_i = |k_i + q|^2
  acc += eval_bispec_open_sign(t, q2,  d1,  d2,  d3, m1, m2, m3, p1, p2, Pm1, Pm2, Pm3, Pp1, Pp2);
  // -q pass: d_i -> -d_i, m_i <-> p_i
  acc += eval_bispec_open_sign(t, q2, -d1, -d2, -d3, p1, p2, p3, m1, m2, Pp1, Pp2, Pp3, Pm1, Pm2);

  return (0.5 * cudeft_const::INV_TWO_PI_3) * (q2 * q * st) * P_q * acc;
}

// -----------------------------------------------------------------------------
// Legacy entry-point functions (exact match to original signatures)
// -----------------------------------------------------------------------------

__host__ __device__ __forceinline__ double integrand_1loop(
    double integration_vars[], size_t /*dim*/, void * userdata)
{
  const int_data* data = static_cast<const int_data*>(userdata);
  const LinearSpectrumView spec = make_spectrum_view(data);
  const double k = exp(data->logk1_eval);
  const double P_k = exp(spec.eval(data->logk1_eval));
  return eval_1loop_core(spec, k, k * k, P_k, integration_vars[0], integration_vars[1]);
}

__host__ __device__ __forceinline__ double integrand_2loop(
    double integration_vars[], size_t /*dim*/, void * userdata)
{
  const int_data* data = static_cast<const int_data*>(userdata);
  const LinearSpectrumView spec = make_spectrum_view(data);
  const double k = exp(data->logk1_eval);
  const double P_k = exp(spec.eval(data->logk1_eval));
  return eval_2loop_core(spec, k, k * k, P_k,
      integration_vars[0], integration_vars[1],
      integration_vars[2], integration_vars[3], integration_vars[4]);
}

__host__ __device__ __forceinline__ double integrand_quad(
    double integration_vars[], size_t /*dim*/, void * userdata)
{
  const int_data* data = static_cast<const int_data*>(userdata);
  const LinearSpectrumView spec = make_spectrum_view(data);
  const double k = exp(data->logk1_eval);
  return eval_quad_core(spec, k, k * k, integration_vars[0], integration_vars[1]);
}

__host__ __device__ __forceinline__ double bispectrum_0loop(int_data* data) {
  const LinearSpectrumView spec = make_spectrum_view(data);
  const BispecTriangle t = make_bispec_triangle(spec, data->logk1_eval, data->logk2_eval, data->k2_theta);
  return 2.0 * (t.F2_23 * t.P2P3 + t.F2_13 * t.P1P3 + t.F2_12 * t.P1P2);
}

__host__ __device__ __forceinline__ double bispectrum_1loop(
    double integration_vars[], size_t /*dim*/, void * userdata)
{
  const int_data* data = static_cast<const int_data*>(userdata);
  const LinearSpectrumView spec = make_spectrum_view(data);
  const BispecTriangle t = make_bispec_triangle(spec, data->logk1_eval, data->logk2_eval, data->k2_theta);
  return eval_bispec_1loop_core(spec, t, integration_vars[0], integration_vars[1], integration_vars[2]);
}

__host__ __device__ __forceinline__ double bispectrum_soundspeed_0loop(int_data* data) {
  const LinearSpectrumView spec = make_spectrum_view(data);
  const BispecTriangle t = make_bispec_triangle(spec, data->logk1_eval, data->logk2_eval, data->k2_theta);
  return (t.k1_2 + t.k2_2 + t.k3_2) * (t.F2_23 * t.P2P3 + t.F2_13 * t.P1P3 + t.F2_12 * t.P1P2);
}

__host__ __device__ __forceinline__ double bispectrum_quadratic1_0loop(int_data* data) {
  const LinearSpectrumView spec = make_spectrum_view(data);
  const BispecTriangle t = make_bispec_triangle(spec, data->logk1_eval, data->logk2_eval, data->k2_theta);
  // (k2+k3)^2 = k1^2, (k1+k3)^2 = k2^2, (k1+k2)^2 = k3^2 since k1+k2+k3=0!
  return 2.0 * (t.k1_2 * t.P2P3 + t.k2_2 * t.P1P3 + t.k3_2 * t.P1P2);
}

__host__ __device__ __forceinline__ double bispectrum_quadratic2_0loop(int_data* data) {
  const LinearSpectrumView spec = make_spectrum_view(data);
  const BispecTriangle t = make_bispec_triangle(spec, data->logk1_eval, data->logk2_eval, data->k2_theta);
  auto e22 = [](double q1sq, double q2sq, double q1dq2) {
    return 0.5 * (q1sq + q2sq) + 2.0 * q1dq2 + 0.5 * (q1dq2 * q1dq2) * (1.0 / q1sq + 1.0 / q2sq);
  };
  return 2.0 * (
      e22(t.k2_2, t.k3_2, t.k2dk3) * t.P2P3 +
      e22(t.k1_2, t.k3_2, t.k1dk3) * t.P1P3 +
      e22(t.k1_2, t.k2_2, t.k1dk2) * t.P1P2);
}

__host__ __device__ __forceinline__ double bispectrum_quadratic3_0loop(int_data* data) {
  const LinearSpectrumView spec = make_spectrum_view(data);
  const BispecTriangle t = make_bispec_triangle(spec, data->logk1_eval, data->logk2_eval, data->k2_theta);
  auto e23 = [](double q1sq, double q2sq, double q1dq2) {
    return (q1sq + q1dq2) * (q2sq + q1dq2) * q1dq2 / (q1sq * q2sq);
  };
  return 2.0 * (
      e23(t.k2_2, t.k3_2, t.k2dk3) * t.P2P3 +
      e23(t.k1_2, t.k3_2, t.k1dk3) * t.P1P3 +
      e23(t.k1_2, t.k2_2, t.k1dk2) * t.P1P2);
}

// -----------------------------------------------------------------------------
// By-value GPU functors: all host-invariant constants precomputed ONCE on host!
// -----------------------------------------------------------------------------

struct fcn_1loop {
  LinearSpectrumView spec;
  double k, k2, P_k;
  double xl, dx;
  double vol_scale;

  fcn_1loop(const int_data* d, double P_k_host)
      : spec(make_spectrum_view(d)),
        k(exp(d->logk1_eval)),
        k2(k * k),
        P_k(P_k_host),
        xl(cudeft_const::LOG_QMIN),
        dx(log(d->cutoff) - cudeft_const::LOG_QMIN),
        vol_scale(dx * M_PI) {}

  __device__ __forceinline__ double operator()(double x1, double x2) const {
    return vol_scale * eval_1loop_core(spec, k, k2, P_k, fma(dx, x1, xl), M_PI * x2);
  }
};

struct fcn_2loop {
  LinearSpectrumView spec;
  double k, k2, P_k;
  double xl, dx;
  double vol_scale;

  fcn_2loop(const int_data* d, double P_k_host)
      : spec(make_spectrum_view(d)),
        k(exp(d->logk1_eval)),
        k2(k * k),
        P_k(P_k_host),
        xl(cudeft_const::LOG_QMIN),
        dx(log(d->cutoff) - cudeft_const::LOG_QMIN),
        vol_scale(dx * dx * 2.0 * M_PI * M_PI * M_PI) {}

  __device__ __forceinline__ double operator()(
      double x1, double x2, double x3, double x4, double x5) const
  {
    return vol_scale * eval_2loop_core(
        spec, k, k2, P_k,
        fma(dx, x1, xl), M_PI * x2,
        fma(dx, x3, xl), M_PI * x4, 2.0 * M_PI * x5);
  }
};

struct fcn_quad {
  LinearSpectrumView spec;
  double k, k2;
  double xl, dx;
  double vol_scale;

  fcn_quad(const int_data* d)
      : spec(make_spectrum_view(d)),
        k(exp(d->logk1_eval)),
        k2(k * k),
        xl(cudeft_const::LOG_QMIN),
        dx(log(d->cutoff) - cudeft_const::LOG_QMIN),
        vol_scale(dx * M_PI) {}

  __device__ __forceinline__ double operator()(double x1, double x2) const {
    return vol_scale * eval_quad_core(spec, k, k2, fma(dx, x1, xl), M_PI * x2);
  }
};

struct fcn_bispectrum_1loop {
  LinearSpectrumView spec;
  BispecTriangle tri;
  double xl, dx;
  double vol_scale;

  fcn_bispectrum_1loop(const int_data* d, const BispecTriangle& t_host)
      : spec(make_spectrum_view(d)),
        tri(t_host),
        xl(cudeft_const::LOG_QMIN),
        dx(log(d->cutoff) - cudeft_const::LOG_QMIN),
        vol_scale(dx * 2.0 * M_PI * M_PI) {}

  __device__ __forceinline__ double operator()(double x1, double x2, double x3) const {
    return vol_scale * eval_bispec_1loop_core(
        spec, tri, fma(dx, x1, xl), 2.0 * M_PI * x2, M_PI * x3);
  }
};
