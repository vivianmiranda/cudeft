#ifndef CUDEFT_SPT_FAST_H
#define CUDEFT_SPT_FAST_H

/* ---------------------------------------------------------------------------
 * spt_fast.h: exact non-recursive scalar-invariant SPT kernels (pure C99)
 *
 * Computes F2, G2, F3, G3, F4, and F5 directly from dot products without
 * recursion or heap allocation, matching source/cuda/spt_fast.cuh identically.
 * --------------------------------------------------------------------------- */

typedef struct {
  double f;
  double g;
} cudeft_fg;

static inline void cudeft_combine_fg(
    cudeft_fg *acc,
    double d11, double d22, double d12,
    cudeft_fg k1, cudeft_fg k2,
    double fac, double g00, double g01, double g10, double g11)
{
  if (d11 > 1e-12 && d22 > 1e-12) {
    const double inv = 1.0 / (d11 * d22);
    const double a1 = 0.5 * (1.0 + d12 * (d22 * inv));
    const double a2 = 0.5 * (1.0 + d12 * (d11 * inv));
    const double beta = 0.5 * d12 * (d11 + d22 + 2.0 * d12) * inv;
    const double term_a = k1.g * a1 * k2.f + k1.f * a2 * k2.g;
    const double term_b = k1.g * beta * k2.g;
    acc->f += fac * (g00 * term_a + g01 * term_b);
    acc->g += fac * (g10 * term_a + g11 * term_b);
  }
}

static inline double cudeft_combine_f_only(
    double d11, double d22, double d12,
    cudeft_fg k1, cudeft_fg k2,
    double fac, double g00, double g01)
{
  if (d11 > 1e-12 && d22 > 1e-12) {
    const double inv = 1.0 / (d11 * d22);
    const double a1 = 0.5 * (1.0 + d12 * (d22 * inv));
    const double a2 = 0.5 * (1.0 + d12 * (d11 * inv));
    const double beta = 0.5 * d12 * (d11 + d22 + 2.0 * d12) * inv;
    const double term_a = k1.g * a1 * k2.f + k1.f * a2 * k2.g;
    const double term_b = k1.g * beta * k2.g;
    return fac * (g00 * term_a + g01 * term_b);
  }
  return 0.0;
}

static inline void cudeft_combine_1n_fg(
    cudeft_fg *acc,
    double d11, double d22, double d12,
    cudeft_fg k2,
    double fac, double g00, double g01, double g10, double g11)
{
  if (d11 > 1e-12 && d22 > 1e-12) {
    const double inv = 1.0 / (d11 * d22);
    const double a1 = 0.5 * (1.0 + d12 * (d22 * inv));
    const double a2 = 0.5 * (1.0 + d12 * (d11 * inv));
    const double beta = 0.5 * d12 * (d11 + d22 + 2.0 * d12) * inv;
    const double term_a = a1 * k2.f + a2 * k2.g;
    const double term_b = beta * k2.g;
    acc->f += fac * (g00 * term_a + g01 * term_b);
    acc->g += fac * (g10 * term_a + g11 * term_b);
  }
}

static inline double cudeft_combine_1n_f_only(
    double d11, double d22, double d12,
    cudeft_fg k2,
    double fac, double g00, double g01)
{
  if (d11 > 1e-12 && d22 > 1e-12) {
    const double inv = 1.0 / (d11 * d22);
    const double a1 = 0.5 * (1.0 + d12 * (d22 * inv));
    const double a2 = 0.5 * (1.0 + d12 * (d11 * inv));
    const double beta = 0.5 * d12 * (d11 + d22 + 2.0 * d12) * inv;
    return fac * (g00 * (a1 * k2.f + a2 * k2.g) + g01 * (beta * k2.g));
  }
  return 0.0;
}

static inline cudeft_fg cudeft_fg2_from_dots(double d11, double d22, double d12)
{
  cudeft_fg out = {0.0, 0.0};
  if (d11 > 1e-12 && d22 > 1e-12) {
    const double inv = 1.0 / (d11 * d22);
    const double s = 0.5 * d12 * (d11 + d22) * inv;
    const double c2 = (d12 * d12) * inv;
    out.f = (5.0 / 7.0) + s + (2.0 / 7.0) * c2;
    out.g = (3.0 / 7.0) + s + (4.0 / 7.0) * c2;
  }
  return out;
}

static inline double cudeft_f2_from_dots(double d11, double d22, double d12)
{
  if (d11 > 1e-12 && d22 > 1e-12) {
    const double inv = 1.0 / (d11 * d22);
    const double s = 0.5 * d12 * (d11 + d22) * inv;
    const double c2 = (d12 * d12) * inv;
    return (5.0 / 7.0) + s + (2.0 / 7.0) * c2;
  }
  return 0.0;
}

static inline cudeft_fg cudeft_fg3_closed_from_dots(double k2, double q2, double kdq)
{
  cudeft_fg acc = {0.0, 0.0};
  if (k2 == 0.0) return acc;
  const double g00 = 7.0 / 18.0, g01 = 1.0 / 9.0;
  const double g10 = 1.0 / 6.0,  g11 = 1.0 / 3.0;
  const double fac = 2.0 / 3.0;

  const double d_kmq = k2 + q2 - 2.0 * kdq;
  const cudeft_fg k_kmq = cudeft_fg2_from_dots(k2, q2, -kdq);
  cudeft_combine_1n_fg(&acc, q2, d_kmq, kdq - q2, k_kmq, fac, g00, g01, g10, g11);

  const double d_kpq = k2 + q2 + 2.0 * kdq;
  const cudeft_fg k_kpq = cudeft_fg2_from_dots(k2, q2, kdq);
  cudeft_combine_1n_fg(&acc, q2, d_kpq, -kdq - q2, k_kpq, fac, g00, g01, g10, g11);
  return acc;
}

static inline double cudeft_f3_closed_from_dots(double k2, double q2, double kdq)
{
  if (k2 == 0.0) return 0.0;
  const double g00 = 7.0 / 18.0, g01 = 1.0 / 9.0;
  const double fac = 2.0 / 3.0;

  const double d_kmq = k2 + q2 - 2.0 * kdq;
  const cudeft_fg k_kmq = cudeft_fg2_from_dots(k2, q2, -kdq);
  double res = cudeft_combine_1n_f_only(q2, d_kmq, kdq - q2, k_kmq, fac, g00, g01);

  const double d_kpq = k2 + q2 + 2.0 * kdq;
  const cudeft_fg k_kpq = cudeft_fg2_from_dots(k2, q2, kdq);
  res += cudeft_combine_1n_f_only(q2, d_kpq, -kdq - q2, k_kpq, fac, g00, g01);
  return res;
}

static inline double cudeft_f3_from_dots(
    double aa, double bb, double cc, double ab, double ac, double bc)
{
  const double g00 = 7.0 / 18.0, g01 = 1.0 / 9.0;
  const double fac = 2.0 / 3.0;

  const double bc2 = bb + cc + 2.0 * bc;
  double res = cudeft_combine_1n_f_only(aa, bc2, ab + ac, cudeft_fg2_from_dots(bb, cc, bc), fac, g00, g01);
  const double ac2 = aa + cc + 2.0 * ac;
  res += cudeft_combine_1n_f_only(bb, ac2, ab + bc, cudeft_fg2_from_dots(aa, cc, ac), fac, g00, g01);
  const double ab2 = aa + bb + 2.0 * ab;
  res += cudeft_combine_1n_f_only(cc, ab2, ac + bc, cudeft_fg2_from_dots(aa, bb, ab), fac, g00, g01);
  return res;
}

static inline double cudeft_f4_pair_from_dots(
    double aa, double bb, double pp, double ab, double ap, double bp,
    double *f2_ab_out)
{
  const double s_ab = aa + bb + 2.0 * ab;
  if (s_ab == 0.0) {
    if (f2_ab_out) *f2_ab_out = 0.0;
    return 0.0;
  }

  const cudeft_fg k_ab = cudeft_fg2_from_dots(aa, bb, ab);
  if (f2_ab_out) *f2_ab_out = k_ab.f;
  const cudeft_fg k_ap = cudeft_fg2_from_dots(aa, pp,  ap);
  const cudeft_fg k_am = cudeft_fg2_from_dots(aa, pp, -ap);
  const cudeft_fg k_bp = cudeft_fg2_from_dots(bb, pp,  bp);
  const cudeft_fg k_bm = cudeft_fg2_from_dots(bb, pp, -bp);

  const double ap2 = aa + pp + 2.0 * ap;
  const double am2 = aa + pp - 2.0 * ap;
  const double bp2 = bb + pp + 2.0 * bp;
  const double bm2 = bb + pp - 2.0 * bp;
  const double abp2 = s_ab + pp + 2.0 * (ap + bp);
  const double abm2 = s_ab + pp - 2.0 * (ap + bp);

  const double g3_00 = 7.0 / 18.0, g3_01 = 1.0 / 9.0;
  const double g3_10 = 1.0 / 6.0,  g3_11 = 1.0 / 3.0;
  const double fac3 = 2.0 / 3.0;

  cudeft_fg k_appm = {0.0, 0.0};
  cudeft_combine_1n_fg(&k_appm, pp, am2,  ap - pp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&k_appm, pp, ap2, -ap - pp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);

  cudeft_fg k_bppm = {0.0, 0.0};
  cudeft_combine_1n_fg(&k_bppm, pp, bm2,  bp - pp, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&k_bppm, pp, bp2, -bp - pp, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);

  cudeft_fg k_abp = {0.0, 0.0};
  if (abp2 > 0.0) {
    cudeft_combine_1n_fg(&k_abp, aa, bp2, ab + ap, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abp, bb, ap2, ab + bp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abp, pp, s_ab, ap + bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  cudeft_fg k_abm = {0.0, 0.0};
  if (abm2 > 0.0) {
    cudeft_combine_1n_fg(&k_abm, aa, bm2, ab - ap, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abm, bb, am2, ab - bp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_abm, pp, s_ab, -ap - bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  const double g4_00 = 3.0 / 11.0, g4_01 = 2.0 / 33.0;
  double f4 = 0.0;
  f4 += cudeft_combine_1n_f_only(aa, bb, ab, k_bppm, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_1n_f_only(bb, aa, ab, k_appm, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_1n_f_only(pp, abm2,  ap + bp - pp, k_abm, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_1n_f_only(pp, abp2, -ap - bp - pp, k_abp, 0.5, g4_00, g4_01);
  f4 += cudeft_combine_f_only(ap2, bm2, ab - ap + bp - pp, k_ap, k_bm, 1.0 / 3.0, g4_00, g4_01);
  f4 += cudeft_combine_f_only(am2, bp2, ab + ap - bp - pp, k_am, k_bp, 1.0 / 3.0, g4_00, g4_01);
  return f4;
}

static inline double cudeft_f5_closed_from_dots(
    double K, double Q1, double Q2, double A, double B, double C,
    double *f3_1_out, double *f3_2_out)
{
  const double s_k_p1 = K + Q1 + 2.0 * A;
  const double s_k_m1 = K + Q1 - 2.0 * A;
  const double s_k_p2 = K + Q2 + 2.0 * B;
  const double s_k_m2 = K + Q2 - 2.0 * B;
  const double s_1p2  = Q1 + Q2 + 2.0 * C;
  const double s_1m2  = Q1 + Q2 - 2.0 * C;

  const cudeft_fg k_k_p1 = cudeft_fg2_from_dots(K, Q1,  A);
  const cudeft_fg k_k_m1 = cudeft_fg2_from_dots(K, Q1, -A);
  const cudeft_fg k_k_p2 = cudeft_fg2_from_dots(K, Q2,  B);
  const cudeft_fg k_k_m2 = cudeft_fg2_from_dots(K, Q2, -B);
  const cudeft_fg k_1p2  = cudeft_fg2_from_dots(Q1, Q2,  C);
  const cudeft_fg k_1m2  = cudeft_fg2_from_dots(Q1, Q2, -C);

  const double g3_00 = 7.0 / 18.0, g3_01 = 1.0 / 9.0;
  const double g3_10 = 1.0 / 6.0,  g3_11 = 1.0 / 3.0;
  const double fac3 = 2.0 / 3.0;

  const double s_k_pp = K + Q1 + Q2 + 2.0 * (A + B + C);
  const double s_k_pm = K + Q1 + Q2 + 2.0 * (A - B - C);
  const double s_k_mp = K + Q1 + Q2 + 2.0 * (-A + B - C);
  const double s_k_mm = K + Q1 + Q2 + 2.0 * (-A - B + C);

  cudeft_fg k_k_11 = {0.0, 0.0};
  cudeft_combine_1n_fg(&k_k_11, Q1, s_k_m1,  A - Q1, k_k_m1, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&k_k_11, Q1, s_k_p1, -A - Q1, k_k_p1, fac3, g3_00, g3_01, g3_10, g3_11);
  *f3_1_out = k_k_11.f;

  cudeft_fg k_k_22 = {0.0, 0.0};
  cudeft_combine_1n_fg(&k_k_22, Q2, s_k_m2,  B - Q2, k_k_m2, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&k_k_22, Q2, s_k_p2, -B - Q2, k_k_p2, fac3, g3_00, g3_01, g3_10, g3_11);
  *f3_2_out = k_k_22.f;

  cudeft_fg k_p1_22 = {0.0, 0.0};
  cudeft_combine_1n_fg(&k_p1_22, Q2, s_1m2,  C - Q2, k_1m2, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&k_p1_22, Q2, s_1p2, -C - Q2, k_1p2, fac3, g3_00, g3_01, g3_10, g3_11);

  cudeft_fg k_p2_11 = {0.0, 0.0};
  cudeft_combine_1n_fg(&k_p2_11, Q1, s_1m2,  C - Q1, k_1m2, fac3, g3_00, g3_01, g3_10, g3_11);
  cudeft_combine_1n_fg(&k_p2_11, Q1, s_1p2, -C - Q1, k_1p2, fac3, g3_00, g3_01, g3_10, g3_11);

  cudeft_fg k_k_pp = {0.0, 0.0};
  if (s_k_pp > 0.0) {
    cudeft_combine_1n_fg(&k_k_pp, K,  s_1p2,  A + B, k_1p2,  fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_pp, Q1, s_k_p2, A + C, k_k_p2, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_pp, Q2, s_k_p1, B + C, k_k_p1, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  cudeft_fg k_k_pm = {0.0, 0.0};
  if (s_k_pm > 0.0) {
    cudeft_combine_1n_fg(&k_k_pm, K,  s_1m2,   A - B, k_1m2,  fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_pm, Q1, s_k_m2,  A - C, k_k_m2, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_pm, Q2, s_k_p1, -B - C, k_k_p1, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  cudeft_fg k_k_mp = {0.0, 0.0};
  if (s_k_mp > 0.0) {
    cudeft_combine_1n_fg(&k_k_mp, K,  s_1m2,  -A + B, k_1m2,  fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_mp, Q1, s_k_p2, -A - C, k_k_p2, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_mp, Q2, s_k_m1,  B - C, k_k_m1, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  cudeft_fg k_k_mm = {0.0, 0.0};
  if (s_k_mm > 0.0) {
    cudeft_combine_1n_fg(&k_k_mm, K,  s_1p2,  -A - B, k_1p2,  fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_mm, Q1, s_k_m2, -A + C, k_k_m2, fac3, g3_00, g3_01, g3_10, g3_11);
    cudeft_combine_1n_fg(&k_k_mm, Q2, s_k_m1, -B + C, k_k_m1, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  const double g4_00 = 3.0 / 11.0, g4_01 = 2.0 / 33.0;
  const double g4_10 = 1.0 / 11.0, g4_11 = 8.0 / 33.0;

  cudeft_fg k4_kp1 = {0.0, 0.0};
  if (s_k_p1 > 0.0) {
    cudeft_combine_1n_fg(&k4_kp1, K,  Q1, A, k_p1_22, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_kp1, Q1, K,  A, k_k_22,  0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_kp1, Q2, s_k_pm,  B + C - Q2, k_k_pm, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_kp1, Q2, s_k_pp, -B - C - Q2, k_k_pp, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_kp1, s_k_p2, s_1m2, A - B + C - Q2, k_k_p2, k_1m2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_kp1, s_k_m2, s_1p2, A + B - C - Q2, k_k_m2, k_1p2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
  }

  cudeft_fg k4_km1 = {0.0, 0.0};
  if (s_k_m1 > 0.0) {
    cudeft_combine_1n_fg(&k4_km1, K,  Q1, -A, k_p1_22, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_km1, Q1, K,  -A, k_k_22,  0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_km1, Q2, s_k_mm,  B - C - Q2, k_k_mm, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_km1, Q2, s_k_mp, -B + C - Q2, k_k_mp, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_km1, s_k_p2, s_1p2, -A - B - C - Q2, k_k_p2, k_1p2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_km1, s_k_m2, s_1m2, -A + B + C - Q2, k_k_m2, k_1m2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
  }

  cudeft_fg k4_kp2 = {0.0, 0.0};
  if (s_k_p2 > 0.0) {
    cudeft_combine_1n_fg(&k4_kp2, K,  Q2, B, k_p2_11, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_kp2, Q2, K,  B, k_k_11,  0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_kp2, Q1, s_k_mp,  A + C - Q1, k_k_mp, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_kp2, Q1, s_k_pp, -A - C - Q1, k_k_pp, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_kp2, s_k_p1, s_1m2, B - A + C - Q1, k_k_p1, k_1m2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_kp2, s_k_m1, s_1p2, B + A - C - Q1, k_k_m1, k_1p2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
  }

  cudeft_fg k4_km2 = {0.0, 0.0};
  if (s_k_m2 > 0.0) {
    cudeft_combine_1n_fg(&k4_km2, K,  Q2, -B, k_p2_11, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_km2, Q2, K,  -B, k_k_11,  0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_km2, Q1, s_k_mm,  A - C - Q1, k_k_mm, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_1n_fg(&k4_km2, Q1, s_k_pm, -A + C - Q1, k_k_pm, 0.5, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_km2, s_k_p1, s_1p2, -B - A - C - Q1, k_k_p1, k_1p2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
    cudeft_combine_fg(&k4_km2, s_k_m1, s_1m2, -B + A + C - Q1, k_k_m1, k_1m2, 1.0 / 3.0, g4_00, g4_01, g4_10, g4_11);
  }

  const double g5_00 = 11.0 / 52.0, g5_01 = 1.0 / 26.0;
  double f5 = 0.0;
  f5 += cudeft_combine_1n_f_only(Q1, s_k_m1,  A - Q1, k4_km1, 0.4, g5_00, g5_01);
  f5 += cudeft_combine_1n_f_only(Q1, s_k_p1, -A - Q1, k4_kp1, 0.4, g5_00, g5_01);
  f5 += cudeft_combine_1n_f_only(Q2, s_k_m2,  B - Q2, k4_km2, 0.4, g5_00, g5_01);
  f5 += cudeft_combine_1n_f_only(Q2, s_k_p2, -B - Q2, k4_kp2, 0.4, g5_00, g5_01);

  f5 += cudeft_combine_f_only(s_k_p1, Q1, -A - Q1, k_k_p1, k_p1_22, 0.2, g5_00, g5_01);
  f5 += cudeft_combine_f_only(s_k_m1, Q1,  A - Q1, k_k_m1, k_p1_22, 0.2, g5_00, g5_01);
  f5 += cudeft_combine_f_only(s_k_p2, Q2, -B - Q2, k_k_p2, k_p2_11, 0.2, g5_00, g5_01);
  f5 += cudeft_combine_f_only(s_k_m2, Q2,  B - Q2, k_k_m2, k_p2_11, 0.2, g5_00, g5_01);

  f5 += cudeft_combine_f_only(s_1p2, s_k_mm,  A + B - Q1 - Q2 - 2.0 * C, k_1p2, k_k_mm, 0.2, g5_00, g5_01);
  f5 += cudeft_combine_f_only(s_1p2, s_k_pp, -A - B - Q1 - Q2 - 2.0 * C, k_1p2, k_k_pp, 0.2, g5_00, g5_01);
  f5 += cudeft_combine_f_only(s_1m2, s_k_mp,  A - B - Q1 - Q2 + 2.0 * C, k_1m2, k_k_mp, 0.2, g5_00, g5_01);
  f5 += cudeft_combine_f_only(s_1m2, s_k_pm, -A + B - Q1 - Q2 + 2.0 * C, k_1m2, k_k_pm, 0.2, g5_00, g5_01);

  return f5;
}

#endif /* CUDEFT_SPT_FAST_H */
