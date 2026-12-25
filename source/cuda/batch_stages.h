// ---------------------------------------------------------------------------
// batch_stages.h: the functions of cuda_batch.cu that exist in 32-bit and in
// 64-bit precision
//
// cuda_batch.cu includes this file twice. Before each inclusion it defines
//
//   REAL       double or float
//   STAGE(x)   the name of x in this precision, x_double or x_float
//   MATH(x)    the function x in this precision: x, or the fast __xf
// ---------------------------------------------------------------------------

typedef struct
{
  REAL closed;
  REAL P42[4];
  REAL ln_P42[4];
  REAL P33[4];
  REAL ln_P33[4];
  uint8_t has_P42;
  uint8_t has_P33;
} STAGE(two_loops);

static __device__ __forceinline__ void STAGE(kernels_two_loops)(
    REAL r1, REAL r2, REAL A, REAL B, REAL C,
    STAGE(two_loops)* out)
{
  const REAL R1 = r1 * r1;
  const REAL R2 = r2 * r2;

  REAL f3_1, f3_2;
  const REAL f5 = spt_fast::f5_closed_from_dots<REAL>(REAL(1.0), R1, R2, A, B, C, f3_1, f3_2);
  out->closed = REAL(60.0) * f5 + REAL(18.0) * f3_1 * f3_2;

  out->has_P42 = 0;
  out->has_P33 = 0;

  // F2 * F4 (4 sign permutations)
  const REAL dm1 = REAL(1.0) - REAL(2.0) * A;
  if (dm1 > REAL(0.0)) {
    const REAL s2 = dm1 + R1;
    REAL f2;
    const REAL f4 = spt_fast::f4_pair_from_dots<REAL>(R1, s2, R2, A - R1, C, B - C, &f2);
    out->P42[0] = REAL(24.0) * f2 * f4;
    out->ln_P42[0] = REAL(0.5) * MATH(log)(s2);
    out->has_P42 |= 1u;
  }
  const REAL dp1 = REAL(1.0) + REAL(2.0) * A;
  if (dp1 > REAL(0.0)) {
    const REAL s2 = dp1 + R1;
    REAL f2;
    const REAL f4 = spt_fast::f4_pair_from_dots<REAL>(R1, s2, R2, -A - R1, -C, B + C, &f2);
    out->P42[1] = REAL(24.0) * f2 * f4;
    out->ln_P42[1] = REAL(0.5) * MATH(log)(s2);
    out->has_P42 |= 2u;
  }
  const REAL dm2 = REAL(1.0) - REAL(2.0) * B;
  if (dm2 > REAL(0.0)) {
    const REAL s2 = dm2 + R2;
    REAL f2;
    const REAL f4 = spt_fast::f4_pair_from_dots<REAL>(R2, s2, R1, B - R2, C, A - C, &f2);
    out->P42[2] = REAL(24.0) * f2 * f4;
    out->ln_P42[2] = REAL(0.5) * MATH(log)(s2);
    out->has_P42 |= 4u;
  }
  const REAL dp2 = REAL(1.0) + REAL(2.0) * B;
  if (dp2 > REAL(0.0)) {
    const REAL s2 = dp2 + R2;
    REAL f2;
    const REAL f4 = spt_fast::f4_pair_from_dots<REAL>(R2, s2, R1, -B - R2, -C, A + C, &f2);
    out->P42[3] = REAL(24.0) * f2 * f4;
    out->ln_P42[3] = REAL(0.5) * MATH(log)(s2);
    out->has_P42 |= 8u;
  }

  // F3^2 (4 sign permutations)
  const REAL base = REAL(1.0) + R1;
  const REAL d_mm = base - REAL(2.0) * A - REAL(2.0) * B + REAL(2.0) * C;
  if (d_mm > REAL(0.0)) {
    const REAL cc = d_mm + R2;
    const REAL f3 = spt_fast::f3_from_dots<REAL>(R1, R2, cc,  C,  A - R1 - C,  B - C - R2);
    out->P33[0] = REAL(9.0) * f3 * f3;
    out->ln_P33[0] = REAL(0.5) * MATH(log)(cc);
    out->has_P33 |= 1u;
  }
  const REAL d_pm = base + REAL(2.0) * A - REAL(2.0) * B - REAL(2.0) * C;
  if (d_pm > REAL(0.0)) {
    const REAL cc = d_pm + R2;
    const REAL f3 = spt_fast::f3_from_dots<REAL>(R1, R2, cc, -C, -A - R1 + C,  B + C - R2);
    out->P33[1] = REAL(9.0) * f3 * f3;
    out->ln_P33[1] = REAL(0.5) * MATH(log)(cc);
    out->has_P33 |= 2u;
  }
  const REAL d_mp = base - REAL(2.0) * A + REAL(2.0) * B - REAL(2.0) * C;
  if (d_mp > REAL(0.0)) {
    const REAL cc = d_mp + R2;
    const REAL f3 = spt_fast::f3_from_dots<REAL>(R1, R2, cc, -C,  A - R1 + C, -B + C - R2);
    out->P33[2] = REAL(9.0) * f3 * f3;
    out->ln_P33[2] = REAL(0.5) * MATH(log)(cc);
    out->has_P33 |= 4u;
  }
  const REAL d_pp = base + REAL(2.0) * A + REAL(2.0) * B + REAL(2.0) * C;
  if (d_pp > REAL(0.0)) {
    const REAL cc = d_pp + R2;
    const REAL f3 = spt_fast::f3_from_dots<REAL>(R1, R2, cc,  C, -A - R1 - C, -B - C - R2);
    out->P33[3] = REAL(9.0) * f3 * f3;
    out->ln_P33[3] = REAL(0.5) * MATH(log)(cc);
    out->has_P33 |= 8u;
  }
}

static __device__ __forceinline__ REAL STAGE(bispectrum_open)(
    REAL k1_2, REAL k2_2, REAL k3_2,
    REAL k1dk2, REAL k1dk3, REAL k2dk3,
    REAL P1, REAL P2, REAL P3,
    REAL q2, REAL d1, REAL d2, REAL d3,
    REAL m1, REAL m2, REAL m3, REAL p1, REAL p2,
    REAL Pm1, REAL Pm2, REAL Pm3, REAL Pp1, REAL Pp2)
{
  REAL acc = REAL(0.0);
  if (m2 > q2) {
    const REAL f2 = spt_fast::f2_from_dots<REAL>(q2, m2, d2 - q2);
    const REAL f3_a = spt_fast::f3_from_dots<REAL>(k3_2, q2, m2, d3, k2dk3 - d3, d2 - q2);
    const REAL f3_b = spt_fast::f3_from_dots<REAL>(k1_2, q2, m2, d1, k1dk2 - d1, d2 - q2);
    acc += REAL(12.0) * f2 * Pm2 * (f3_a * P3 + f3_b * P1);
  }
  if (m3 > q2) {
    const REAL f2 = spt_fast::f2_from_dots<REAL>(q2, m3, d3 - q2);
    const REAL f3_a = spt_fast::f3_from_dots<REAL>(k2_2, q2, m3, d2, k2dk3 - d2, d3 - q2);
    const REAL f3_b = spt_fast::f3_from_dots<REAL>(k1_2, q2, m3, d1, k1dk3 - d1, d3 - q2);
    acc += REAL(12.0) * f2 * Pm3 * (f3_a * P2 + f3_b * P1);
  }
  if (m1 > q2) {
    const REAL f2 = spt_fast::f2_from_dots<REAL>(q2, m1, d1 - q2);
    const REAL f3_a = spt_fast::f3_from_dots<REAL>(k3_2, q2, m1, d3, k1dk3 - d3, d1 - q2);
    const REAL f3_b = spt_fast::f3_from_dots<REAL>(k2_2, q2, m1, d2, k1dk2 - d2, d1 - q2);
    acc += REAL(12.0) * f2 * Pm1 * (f3_a * P3 + f3_b * P2);
  }

  const bool k3mq_g_q = (m3 > q2);
  const bool k2pq_g_q = (p2 > q2);
  const bool q1_or_q4 = (k3mq_g_q && k2pq_g_q) || ((q2 > m3) && (q2 > p2));
  const bool do_q2    = k3mq_g_q && (p1 > m3);
  const bool do_q3    = k2pq_g_q && (m1 > p2);

  REAL f2_m3_q = REAL(0.0);
  if (q1_or_q4 || do_q2) f2_m3_q = spt_fast::f2_from_dots<REAL>(m3, q2, d3 - q2);
  REAL f2_p2_mq = REAL(0.0);
  if (q1_or_q4 || do_q3) f2_p2_mq = spt_fast::f2_from_dots<REAL>(p2, q2, -d2 - q2);

  if (q1_or_q4) {
    const REAL f2_3 = spt_fast::f2_from_dots<REAL>(m3, p2, k2dk3 + d3 - d2 - q2);
    acc += REAL(8.0) * f2_m3_q * f2_p2_mq * f2_3 * Pm3 * Pp2;
  }
  if (do_q2) {
    const REAL f2_2 = spt_fast::f2_from_dots<REAL>(p1, m3, k1dk3 - d1 + d3 - q2);
    const REAL f2_3 = spt_fast::f2_from_dots<REAL>(p1, q2, -d1 - q2);
    acc += REAL(8.0) * f2_m3_q * f2_2 * f2_3 * Pm3 * Pp1;
  }
  if (do_q3) {
    const REAL f2_1 = spt_fast::f2_from_dots<REAL>(m1, p2, k1dk2 + d1 - d2 - q2);
    const REAL f2_3 = spt_fast::f2_from_dots<REAL>(m1, q2, d1 - q2);
    acc += REAL(8.0) * f2_1 * f2_p2_mq * f2_3 * Pm1 * Pp2;
  }
  return acc;
}

static __device__ __forceinline__ REAL STAGE(bispectrum_F4)(
    REAL q2,
    REAL aa, REAL bb, REAL ab, REAL ap, REAL bp,
    REAL cc, REAL cp_n2, REAL cm_n2,
    REAL ap2, REAL am2, REAL bp2, REAL bm2,
    spt_fast::FG<REAL> k_ap, spt_fast::FG<REAL> k_am,
    spt_fast::FG<REAL> k_bp, spt_fast::FG<REAL> k_bm,
    spt_fast::FG<REAL> k_appm, spt_fast::FG<REAL> k_bppm)
{
  const REAL g3_00 = REAL(7.0 / 18.0), g3_01 = REAL(1.0 / 9.0);
  const REAL g3_10 = REAL(1.0 / 6.0),  g3_11 = REAL(1.0 / 3.0);
  const REAL fac3 = REAL(2.0 / 3.0);

  const spt_fast::FG<REAL> k_ab = spt_fast::fg2_from_dots<REAL>(aa, bb, ab);
  spt_fast::FG<REAL> k_abp = {REAL(0.0), REAL(0.0)};
  if (cm_n2 > REAL(0.0)) {
    spt_fast::combine_1n_fg(k_abp, aa, bp2, ab + ap, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
    spt_fast::combine_1n_fg(k_abp, bb, ap2, ab + bp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
    spt_fast::combine_1n_fg(k_abp, q2, cc,  ap + bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  spt_fast::FG<REAL> k_abm = {REAL(0.0), REAL(0.0)};
  if (cp_n2 > REAL(0.0)) {
    spt_fast::combine_1n_fg(k_abm, aa, bm2, ab - ap, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
    spt_fast::combine_1n_fg(k_abm, bb, am2, ab - bp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
    spt_fast::combine_1n_fg(k_abm, q2, cc, -ap - bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }
  const REAL g4_00 = REAL(3.0 / 11.0), g4_01 = REAL(2.0 / 33.0);
  REAL f4 = REAL(0.0);
  f4 += spt_fast::combine_1n_f_only(aa, bb, ab, k_bppm, REAL(0.5), g4_00, g4_01);
  f4 += spt_fast::combine_1n_f_only(bb, aa, ab, k_appm, REAL(0.5), g4_00, g4_01);
  f4 += spt_fast::combine_1n_f_only(q2, cp_n2,  ap + bp - q2, k_abm, REAL(0.5), g4_00, g4_01);
  f4 += spt_fast::combine_1n_f_only(q2, cm_n2, -ap - bp - q2, k_abp, REAL(0.5), g4_00, g4_01);
  f4 += spt_fast::combine_f_only(ap2, bm2, ab - ap + bp - q2, k_ap, k_bm, REAL(1.0 / 3.0), g4_00, g4_01);
  f4 += spt_fast::combine_f_only(am2, bp2, ab + ap - bp - q2, k_am, k_bp, REAL(1.0 / 3.0), g4_00, g4_01);
  return f4;
}

static __device__ __forceinline__ REAL STAGE(bispectrum_closed)(
    REAL k1_2, REAL k2_2, REAL k3_2,
    REAL k1dk2, REAL k1dk3, REAL k2dk3,
    REAL P1P2, REAL P1P3, REAL P2P3,
    REAL c1, REAL c2, REAL c3,
    REAL q2, REAL d1, REAL d2, REAL d3)
{
  const REAL m1 = k1_2 + q2 - REAL(2.0) * d1, p1 = k1_2 + q2 + REAL(2.0) * d1;
  const REAL m2 = k2_2 + q2 - REAL(2.0) * d2, p2 = k2_2 + q2 + REAL(2.0) * d2;
  const REAL m3 = k3_2 + q2 - REAL(2.0) * d3, p3 = k3_2 + q2 + REAL(2.0) * d3;

  const spt_fast::FG<REAL> k1p = spt_fast::fg2_from_dots<REAL>(k1_2, q2,  d1);
  const spt_fast::FG<REAL> k1m = spt_fast::fg2_from_dots<REAL>(k1_2, q2, -d1);
  const spt_fast::FG<REAL> k2p = spt_fast::fg2_from_dots<REAL>(k2_2, q2,  d2);
  const spt_fast::FG<REAL> k2m = spt_fast::fg2_from_dots<REAL>(k2_2, q2, -d2);
  const spt_fast::FG<REAL> k3p = spt_fast::fg2_from_dots<REAL>(k3_2, q2,  d3);
  const spt_fast::FG<REAL> k3m = spt_fast::fg2_from_dots<REAL>(k3_2, q2, -d3);

  const REAL g3_00 = REAL(7.0 / 18.0), g3_01 = REAL(1.0 / 9.0);
  const REAL g3_10 = REAL(1.0 / 6.0),  g3_11 = REAL(1.0 / 3.0);
  const REAL fac3 = REAL(2.0 / 3.0);

  spt_fast::FG<REAL> g3_1 = {REAL(0.0), REAL(0.0)};
  spt_fast::combine_1n_fg(g3_1, q2, m1,  d1 - q2, k1m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_1, q2, p1, -d1 - q2, k1p, fac3, g3_00, g3_01, g3_10, g3_11);

  spt_fast::FG<REAL> g3_2 = {REAL(0.0), REAL(0.0)};
  spt_fast::combine_1n_fg(g3_2, q2, m2,  d2 - q2, k2m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_2, q2, p2, -d2 - q2, k2p, fac3, g3_00, g3_01, g3_10, g3_11);

  spt_fast::FG<REAL> g3_3 = {REAL(0.0), REAL(0.0)};
  spt_fast::combine_1n_fg(g3_3, q2, m3,  d3 - q2, k3m, fac3, g3_00, g3_01, g3_10, g3_11);
  spt_fast::combine_1n_fg(g3_3, q2, p3, -d3 - q2, k3p, fac3, g3_00, g3_01, g3_10, g3_11);

  REAL acc = c1 * g3_1.f + c2 * g3_2.f + c3 * g3_3.f;


  const REAL f4_23 = STAGE(bispectrum_F4)(q2, k2_2, k3_2, k2dk3, d2, d3, k1_2, p1, m1, p2, m2, p3, m3, k2p, k2m, k3p, k3m, g3_2, g3_3);
  const REAL f4_13 = STAGE(bispectrum_F4)(q2, k1_2, k3_2, k1dk3, d1, d3, k2_2, p2, m2, p1, m1, p3, m3, k1p, k1m, k3p, k3m, g3_1, g3_3);
  const REAL f4_12 = STAGE(bispectrum_F4)(q2, k1_2, k2_2, k1dk2, d1, d2, k3_2, p3, m3, p1, m1, p2, m2, k1p, k1m, k2p, k2m, g3_1, g3_2);

  acc += REAL(24.0) * (P2P3 * f4_23 + P1P3 * f4_13 + P1P2 * f4_12);
  return acc;
}
