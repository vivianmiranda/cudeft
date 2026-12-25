#pragma once

#include <cuda_runtime.h>
#include <cmath>

namespace spt_fast {

// Exact rational Green's function constants matching spt.cu:100-105:
//   g00(n) = (2n+1) / ((n-1)(2n+3))
//   g01(n) = 2      / ((n-1)(2n+3))
//   g10(n) = 3      / ((n-1)(2n+3))
//   g11(n) = 2n     / ((n-1)(2n+3))
template <typename Real>
struct FG {
  Real f;
  Real g;
};

template <typename Real>
struct Vec3 {
  Real x, y, z;
};

template <typename Real>
__host__ __device__ __forceinline__ Vec3<Real> vadd(Vec3<Real> a, Vec3<Real> b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

template <typename Real>
__host__ __device__ __forceinline__ Vec3<Real> vsub(Vec3<Real> a, Vec3<Real> b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

template <typename Real>
__host__ __device__ __forceinline__ Real vdot(Vec3<Real> a, Vec3<Real> b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename Real>
__host__ __device__ __forceinline__ Real vnorm2(Vec3<Real> a) {
  return a.x * a.x + a.y * a.y + a.z * a.z;
}

// Single combine step for order n with combinatorial multiplier `fac`:
//   K.f += fac * (K1.g * (g00 * alpha1 * K2.f + g01 * beta * K2.g) + K1.f * g00 * alpha2 * K2.g)
//   K.g += fac * (K1.g * (g10 * alpha1 * K2.f + g11 * beta * K2.g) + K1.f * g10 * alpha2 * K2.g)
// where alpha1 = 0.5*(1 + d12/d11), alpha2 = 0.5*(1 + d12/d22),
//       beta   = d12*(d11 + d22 + 2*d12) / (2*d11*d22).
// Note: d11 > 1e-12 && d22 > 1e-12 guard matches spt.cu:317 exactly.
template <typename Real>
__host__ __device__ __forceinline__ void combine_fg(
    FG<Real>& acc,
    Real d11, Real d22, Real d12,
    FG<Real> k1, FG<Real> k2,
    Real fac, Real g00, Real g01, Real g10, Real g11)
{
  if (d11 > Real(1e-12) && d22 > Real(1e-12)) {
    const Real inv = Real(1.0) / (d11 * d22);
    const Real inv1 = d22 * inv;
    const Real inv2 = d11 * inv;
    const Real a1 = Real(0.5) * (Real(1.0) + d12 * inv1);
    const Real a2 = Real(0.5) * (Real(1.0) + d12 * inv2);
    const Real beta = Real(0.5) * d12 * (d11 + d22 + Real(2.0) * d12) * inv;
    const Real term_a = k1.g * a1 * k2.f + k1.f * a2 * k2.g;
    const Real term_b = k1.g * beta * k2.g;
    acc.f += fac * (g00 * term_a + g01 * term_b);
    acc.g += fac * (g10 * term_a + g11 * term_b);
  }
}

// Same combine when only F (K.x) is needed (top-level F3, F4, F5).
template <typename Real>
__host__ __device__ __forceinline__ Real combine_f_only(
    Real d11, Real d22, Real d12,
    FG<Real> k1, FG<Real> k2,
    Real fac, Real g00, Real g01)
{
  if (d11 > Real(1e-12) && d22 > Real(1e-12)) {
    const Real inv = Real(1.0) / (d11 * d22);
    const Real inv1 = d22 * inv;
    const Real inv2 = d11 * inv;
    const Real a1 = Real(0.5) * (Real(1.0) + d12 * inv1);
    const Real a2 = Real(0.5) * (Real(1.0) + d12 * inv2);
    const Real beta = Real(0.5) * d12 * (d11 + d22 + Real(2.0) * d12) * inv;
    const Real term_a = k1.g * a1 * k2.f + k1.f * a2 * k2.g;
    const Real term_b = k1.g * beta * k2.g;
    return fac * (g00 * term_a + g01 * term_b);
  }
  return Real(0.0);
}

// Specialized combine when k1 is order-1 (k1.f = k1.g = 1):
//   term_a = a1 * k2.f + a2 * k2.g,  term_b = beta * k2.g
template <typename Real>
__host__ __device__ __forceinline__ void combine_1n_fg(
    FG<Real>& acc,
    Real d11, Real d22, Real d12,
    FG<Real> k2,
    Real fac, Real g00, Real g01, Real g10, Real g11)
{
  if (d11 > Real(1e-12) && d22 > Real(1e-12)) {
    const Real inv = Real(1.0) / (d11 * d22);
    const Real a1 = Real(0.5) * (Real(1.0) + d12 * (d22 * inv));
    const Real a2 = Real(0.5) * (Real(1.0) + d12 * (d11 * inv));
    const Real beta = Real(0.5) * d12 * (d11 + d22 + Real(2.0) * d12) * inv;
    const Real term_a = a1 * k2.f + a2 * k2.g;
    const Real term_b = beta * k2.g;
    acc.f += fac * (g00 * term_a + g01 * term_b);
    acc.g += fac * (g10 * term_a + g11 * term_b);
  }
}

template <typename Real>
__host__ __device__ __forceinline__ Real combine_1n_f_only(
    Real d11, Real d22, Real d12,
    FG<Real> k2,
    Real fac, Real g00, Real g01)
{
  if (d11 > Real(1e-12) && d22 > Real(1e-12)) {
    const Real inv = Real(1.0) / (d11 * d22);
    const Real a1 = Real(0.5) * (Real(1.0) + d12 * (d22 * inv));
    const Real a2 = Real(0.5) * (Real(1.0) + d12 * (d11 * inv));
    const Real beta = Real(0.5) * d12 * (d11 + d22 + Real(2.0) * d12) * inv;
    return fac * (g00 * (a1 * k2.f + a2 * k2.g) + g01 * (beta * k2.g));
  }
  return Real(0.0);
}

// -----------------------------------------------------------------------------
// Order 2: F2 and G2 from scalar invariants (d11, d22, d12)
// Note: tadpole check (v1+v2 == 0) <=> d11 + d22 + 2*d12 == 0 (when v1+v2==0,
// alpha1 = alpha2 = beta = 0 so the formula naturally gives 0!).
// -----------------------------------------------------------------------------
template <typename Real>
__host__ __device__ __forceinline__ FG<Real> fg2_from_dots(Real d11, Real d22, Real d12) {
  if (d11 > Real(1e-12) && d22 > Real(1e-12)) {
    const Real inv = Real(1.0) / (d11 * d22);
    const Real s = Real(0.5) * d12 * (d11 + d22) * inv;
    const Real c2 = (d12 * d12) * inv;
    return {
      Real(5.0 / 7.0) + s + Real(2.0 / 7.0) * c2,
      Real(3.0 / 7.0) + s + Real(4.0 / 7.0) * c2
    };
  }
  return {Real(0.0), Real(0.0)};
}

template <typename Real>
__host__ __device__ __forceinline__ Real f2_from_dots(Real d11, Real d22, Real d12) {
  if (d11 > Real(1e-12) && d22 > Real(1e-12)) {
    const Real inv = Real(1.0) / (d11 * d22);
    const Real s = Real(0.5) * d12 * (d11 + d22) * inv;
    const Real c2 = (d12 * d12) * inv;
    return Real(5.0 / 7.0) + s + Real(2.0 / 7.0) * c2;
  }
  return Real(0.0);
}

template <typename Real>
__host__ __device__ __forceinline__ Real f2_vecs(Vec3<Real> a, Vec3<Real> b) {
  const Vec3<Real> s = vadd(a, b);
  if (s.x == Real(0.0) && s.y == Real(0.0) && s.z == Real(0.0)) return Real(0.0);
  return f2_from_dots(vnorm2(a), vnorm2(b), vdot(a, b));
}

// -----------------------------------------------------------------------------
// Order 3: Closed loop F3(k, q, -q) and (F3, G3) from scalar invariants (k2, q2, kdq)
// Only 2 non-tadpole splits: {+q}|{k,-q} and {-q}|{k,+q}, factor = 2/3.
// g00(3)=7/18, g01(3)=1/9, g10(3)=1/6, g11(3)=1/3.
// -----------------------------------------------------------------------------
template <typename Real>
__host__ __device__ __forceinline__ FG<Real> fg3_closed_from_dots(Real k2, Real q2, Real kdq) {
  if (k2 == Real(0.0)) return {Real(0.0), Real(0.0)};
  const Real g00 = Real(7.0 / 18.0), g01 = Real(1.0 / 9.0);
  const Real g10 = Real(1.0 / 6.0),  g11 = Real(1.0 / 3.0);
  const Real fac = Real(2.0 / 3.0);

  FG<Real> acc = {Real(0.0), Real(0.0)};
  // Split 1: {+q} | {k, -q}: sum2 = k-q, d11 = q2, d22 = k2+q2-2*kdq, d12 = kdq - q2
  const Real d_kmq = k2 + q2 - Real(2.0) * kdq;
  const FG<Real> k_kmq = fg2_from_dots(k2, q2, -kdq);
  combine_1n_fg(acc, q2, d_kmq, kdq - q2, k_kmq, fac, g00, g01, g10, g11);

  // Split 2: {-q} | {k, +q}: sum2 = k+q, d11 = q2, d22 = k2+q2+2*kdq, d12 = -kdq - q2
  const Real d_kpq = k2 + q2 + Real(2.0) * kdq;
  const FG<Real> k_kpq = fg2_from_dots(k2, q2, kdq);
  combine_1n_fg(acc, q2, d_kpq, -kdq - q2, k_kpq, fac, g00, g01, g10, g11);

  return acc;
}

template <typename Real>
__host__ __device__ __forceinline__ Real f3_closed_from_dots(Real k2, Real q2, Real kdq) {
  if (k2 == Real(0.0)) return Real(0.0);
  const Real g00 = Real(7.0 / 18.0), g01 = Real(1.0 / 9.0);
  const Real fac = Real(2.0 / 3.0);

  const Real d_kmq = k2 + q2 - Real(2.0) * kdq;
  const FG<Real> k_kmq = fg2_from_dots(k2, q2, -kdq);
  Real res = combine_1n_f_only(q2, d_kmq, kdq - q2, k_kmq, fac, g00, g01);

  const Real d_kpq = k2 + q2 + Real(2.0) * kdq;
  const FG<Real> k_kpq = fg2_from_dots(k2, q2, kdq);
  res += combine_1n_f_only(q2, d_kpq, -kdq - q2, k_kpq, fac, g00, g01);

  return res;
}

// -----------------------------------------------------------------------------
// Order 3: General F3(a, b, c) from scalar dot products (aa, bb, cc, ab, ac, bc)
// Note: exact tadpole check on a+b+c != 0 is done by caller or via norm2(a+b+c).
// -----------------------------------------------------------------------------
template <typename Real>
__host__ __device__ __forceinline__ FG<Real> fg3_from_dots(
    Real aa, Real bb, Real cc, Real ab, Real ac, Real bc)
{
  const Real g00 = Real(7.0 / 18.0), g01 = Real(1.0 / 9.0);
  const Real g10 = Real(1.0 / 6.0),  g11 = Real(1.0 / 3.0);
  const Real fac = Real(2.0 / 3.0);

  FG<Real> acc = {Real(0.0), Real(0.0)};
  // {a} | {b, c}
  const Real bc2 = bb + cc + Real(2.0) * bc;
  combine_1n_fg(acc, aa, bc2, ab + ac, fg2_from_dots(bb, cc, bc), fac, g00, g01, g10, g11);
  // {b} | {a, c}
  const Real ac2 = aa + cc + Real(2.0) * ac;
  combine_1n_fg(acc, bb, ac2, ab + bc, fg2_from_dots(aa, cc, ac), fac, g00, g01, g10, g11);
  // {c} | {a, b}
  const Real ab2 = aa + bb + Real(2.0) * ab;
  combine_1n_fg(acc, cc, ab2, ac + bc, fg2_from_dots(aa, bb, ab), fac, g00, g01, g10, g11);
  return acc;
}

template <typename Real>
__host__ __device__ __forceinline__ Real f3_from_dots(
    Real aa, Real bb, Real cc, Real ab, Real ac, Real bc)
{
  const Real g00 = Real(7.0 / 18.0), g01 = Real(1.0 / 9.0);
  const Real fac = Real(2.0 / 3.0);

  const Real bc2 = bb + cc + Real(2.0) * bc;
  Real res = combine_1n_f_only(aa, bc2, ab + ac, fg2_from_dots(bb, cc, bc), fac, g00, g01);
  const Real ac2 = aa + cc + Real(2.0) * ac;
  res += combine_1n_f_only(bb, ac2, ab + bc, fg2_from_dots(aa, cc, ac), fac, g00, g01);
  const Real ab2 = aa + bb + Real(2.0) * ab;
  res += combine_1n_f_only(cc, ab2, ac + bc, fg2_from_dots(aa, bb, ab), fac, g00, g01);
  return res;
}

template <typename Real>
__host__ __device__ __forceinline__ Real f3_vecs(Vec3<Real> a, Vec3<Real> b, Vec3<Real> c) {
  const Vec3<Real> s = {a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z};
  if (s.x == Real(0.0) && s.y == Real(0.0) && s.z == Real(0.0)) return Real(0.0);
  return f3_from_dots(vnorm2(a), vnorm2(b), vnorm2(c), vdot(a, b), vdot(a, c), vdot(b, c));
}

// -----------------------------------------------------------------------------
// Order 4: F4(a, b, p, -p) and optionally F2(a, b) from 6 scalar invariants:
//   aa = |a|^2, bb = |b|^2, pp = |p|^2, ab = a.b, ap = a.p, bp = b.p.
// Assumes a + b != 0 (caller guarantees non-tadpole; checked via |a+b|^2 == 0).
// Exploits exact cancellation of {p, -p} tadpole:
//   - Size 2: 5 pairs: {a,b}, {a,+p}, {a,-p}, {b,+p}, {b,-p}
//   - Size 3: 4 triples: {a,b,+p}, {a,b,-p}, {a,+p,-p}, {b,+p,-p}
//   - Size 4: 4 (1,3) splits (fac = 2/4 = 1/2) + 2 (2,2) splits (fac = 1/3)
// g00(4) = 3/11, g01(4) = 2/33.
// -----------------------------------------------------------------------------
template <typename Real>
__host__ __device__ __forceinline__ Real f4_pair_from_dots(
    Real aa, Real bb, Real pp, Real ab, Real ap, Real bp,
    Real* f2_ab_out = nullptr)
{
  const Real ab2 = aa + bb + Real(2.0) * ab;
  if (ab2 <= Real(0.0)) {
    if (f2_ab_out) *f2_ab_out = Real(0.0);
    return Real(0.0);
  }

  // Size 2 (5 non-tadpole pairs)
  const FG<Real> k_ab = fg2_from_dots(aa, bb, ab);
  if (f2_ab_out) *f2_ab_out = k_ab.f;
  const FG<Real> k_ap = fg2_from_dots(aa, pp,  ap);
  const FG<Real> k_am = fg2_from_dots(aa, pp, -ap);
  const FG<Real> k_bp = fg2_from_dots(bb, pp,  bp);
  const FG<Real> k_bm = fg2_from_dots(bb, pp, -bp);

  const Real ap2 = aa + pp + Real(2.0) * ap;
  const Real am2 = aa + pp - Real(2.0) * ap;
  const Real bp2 = bb + pp + Real(2.0) * bp;
  const Real bm2 = bb + pp - Real(2.0) * bp;

  // Size 3 (4 triples, reusing the 5 FG2 values directly!)
  const Real g3_00 = Real(7.0 / 18.0), g3_01 = Real(1.0 / 9.0);
  const Real g3_10 = Real(1.0 / 6.0),  g3_11 = Real(1.0 / 3.0);
  const Real fac3 = Real(2.0 / 3.0);

  // {a, p, -p} (sum = a, norm2 = aa)
  FG<Real> k_appm = {Real(0.0), Real(0.0)};
  if (aa > Real(0.0)) {
    combine_1n_fg(k_appm, pp, am2,  ap - pp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(k_appm, pp, ap2, -ap - pp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // {b, p, -p} (sum = b, norm2 = bb)
  FG<Real> k_bppm = {Real(0.0), Real(0.0)};
  if (bb > Real(0.0)) {
    combine_1n_fg(k_bppm, pp, bm2,  bp - pp, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(k_bppm, pp, bp2, -bp - pp, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // {a, b, +p} (sum = a+b+p)
  const Real abp2 = ab2 + pp + Real(2.0) * (ap + bp);
  FG<Real> k_abp = {Real(0.0), Real(0.0)};
  if (abp2 > Real(0.0)) {
    combine_1n_fg(k_abp, aa, bp2, ab + ap, k_bp, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(k_abp, bb, ap2, ab + bp, k_ap, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(k_abp, pp, ab2, ap + bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // {a, b, -p} (sum = a+b-p)
  const Real abm2 = ab2 + pp - Real(2.0) * (ap + bp);
  FG<Real> k_abm = {Real(0.0), Real(0.0)};
  if (abm2 > Real(0.0)) {
    combine_1n_fg(k_abm, aa, bm2, ab - ap, k_bm, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(k_abm, bb, am2, ab - bp, k_am, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(k_abm, pp, ab2, -ap - bp, k_ab, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // Top-level F4 only (no G4 needed!)
  const Real g4_00 = Real(3.0 / 11.0), g4_01 = Real(2.0 / 33.0);
  const Real fac13 = Real(0.5);
  const Real fac22 = Real(1.0 / 3.0);

  Real f4 = Real(0.0);
  // (1, 3) splits:
  // {a} | {b, p, -p}  (sum2 = b)
  f4 += combine_1n_f_only(aa, bb, ab, k_bppm, fac13, g4_00, g4_01);
  // {b} | {a, p, -p}  (sum2 = a)
  f4 += combine_1n_f_only(bb, aa, ab, k_appm, fac13, g4_00, g4_01);
  // {+p} | {a, b, -p} (sum2 = a+b-p, p.(a+b-p) = ap+bp-pp)
  f4 += combine_1n_f_only(pp, abm2, ap + bp - pp, k_abm, fac13, g4_00, g4_01);
  // {-p} | {a, b, +p} (sum2 = a+b+p, (-p).(a+b+p) = -ap-bp-pp)
  f4 += combine_1n_f_only(pp, abp2, -ap - bp - pp, k_abp, fac13, g4_00, g4_01);

  // (2, 2) splits (excluding tadpole {a,b}|{p,-p}):
  // {a, +p} | {b, -p}: (a+p).(b-p) = ab - ap + bp - pp
  f4 += combine_f_only(ap2, bm2, ab - ap + bp - pp, k_ap, k_bm, fac22, g4_00, g4_01);
  // {a, -p} | {b, +p}: (a-p).(b+p) = ab + ap - bp - pp
  f4 += combine_f_only(am2, bp2, ab + ap - bp - pp, k_am, k_bp, fac22, g4_00, g4_01);

  return f4;
}

// -----------------------------------------------------------------------------
// Order 5: Closed 2-loop F5(k, q1, -q1, q2, -q2) AND F3(k, q1, -q1), F3(k, q2, -q2)
// Pure scalar algebra on the 6 invariants:
//   K = k^2, Q1 = q1^2, Q2 = q2^2, A = k.q1, B = k.q2, C = q1.q2.
// Exploits exact tadpole elimination + parity symmetry FG(-u,-v) = FG(u,v).
// Zero recursion, zero stack arrays, zero global memory loads!
// -----------------------------------------------------------------------------
template <typename Real>
__host__ __device__ __forceinline__ Real f5_closed_from_dots(
    Real K, Real Q1, Real Q2, Real A, Real B, Real C,
    Real& f3_1_out, Real& f3_2_out)
{
  if (K <= Real(0.0)) {
    f3_1_out = Real(0.0);
    f3_2_out = Real(0.0);
    return Real(0.0);
  }

  // Squared norms of all size-2 non-tadpole vector sums
  const Real n_kp1 = K + Q1 + Real(2.0) * A;   // |k + q1|^2
  const Real n_km1 = K + Q1 - Real(2.0) * A;   // |k - q1|^2
  const Real n_kp2 = K + Q2 + Real(2.0) * B;   // |k + q2|^2
  const Real n_km2 = K + Q2 - Real(2.0) * B;   // |k - q2|^2
  const Real n_1p2 = Q1 + Q2 + Real(2.0) * C;  // |q1 + q2|^2 = |-q1 - q2|^2
  const Real n_1m2 = Q1 + Q2 - Real(2.0) * C;  // |q1 - q2|^2 = |-q1 + q2|^2

  // Size 2: ONLY 6 unique FG2 values! (parity: {-1,-2} == {+1,+2}, {-1,+2} == {+1,-2})
  const FG<Real> g2_kp1 = fg2_from_dots(K, Q1,  A);
  const FG<Real> g2_km1 = fg2_from_dots(K, Q1, -A);
  const FG<Real> g2_kp2 = fg2_from_dots(K, Q2,  B);
  const FG<Real> g2_km2 = fg2_from_dots(K, Q2, -B);
  const FG<Real> g2_1p2 = fg2_from_dots(Q1, Q2,  C);
  const FG<Real> g2_1m2 = fg2_from_dots(Q1, Q2, -C);

  // Size 3 constants
  const Real g3_00 = Real(7.0 / 18.0), g3_01 = Real(1.0 / 9.0);
  const Real g3_10 = Real(1.0 / 6.0),  g3_11 = Real(1.0 / 3.0);
  const Real fac3 = Real(2.0 / 3.0);

  // 1) {k, +1, -1} (sum = k) -> ALSO gives F3_1!
  FG<Real> g3_k1m1 = {Real(0.0), Real(0.0)};
  combine_1n_fg(g3_k1m1, Q1, n_km1,  A - Q1, g2_km1, fac3, g3_00, g3_01, g3_10, g3_11);
  combine_1n_fg(g3_k1m1, Q1, n_kp1, -A - Q1, g2_kp1, fac3, g3_00, g3_01, g3_10, g3_11);
  f3_1_out = g3_k1m1.f;

  // 2) {k, +2, -2} (sum = k) -> ALSO gives F3_2!
  FG<Real> g3_k2m2 = {Real(0.0), Real(0.0)};
  combine_1n_fg(g3_k2m2, Q2, n_km2,  B - Q2, g2_km2, fac3, g3_00, g3_01, g3_10, g3_11);
  combine_1n_fg(g3_k2m2, Q2, n_kp2, -B - Q2, g2_kp2, fac3, g3_00, g3_01, g3_10, g3_11);
  f3_2_out = g3_k2m2.f;

  // 3) {+1, -1, +2} == {+1, -1, -2} by parity (sum = ±q2, norm2 = Q2)
  FG<Real> g3_1m1_2 = {Real(0.0), Real(0.0)};
  if (Q2 > Real(0.0)) {
    // {+1} | {-1, +2} (sum2 = q2-q1, dot = C - Q1)
    combine_1n_fg(g3_1m1_2, Q1, n_1m2,  C - Q1, g2_1m2, fac3, g3_00, g3_01, g3_10, g3_11);
    // {-1} | {+1, +2} (sum2 = q1+q2, dot = -Q1 - C)
    combine_1n_fg(g3_1m1_2, Q1, n_1p2, -C - Q1, g2_1p2, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // 4) {+2, -2, +1} == {+2, -2, -1} by parity (sum = ±q1, norm2 = Q1)
  FG<Real> g3_2m2_1 = {Real(0.0), Real(0.0)};
  if (Q1 > Real(0.0)) {
    // {+2} | {-2, +1} (sum2 = q1-q2, dot = C - Q2)
    combine_1n_fg(g3_2m2_1, Q2, n_1m2,  C - Q2, g2_1m2, fac3, g3_00, g3_01, g3_10, g3_11);
    // {-2} | {+2, +1} (sum2 = q1+q2, dot = -Q2 - C)
    combine_1n_fg(g3_2m2_1, Q2, n_1p2, -C - Q2, g2_1p2, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // Squared norms of {k ± q1 ± q2}
  const Real n_kpp = K + Q1 + Q2 + Real(2.0) * (A + B + C); // k + q1 + q2
  const Real n_kpm = K + Q1 + Q2 + Real(2.0) * (A - B - C); // k + q1 - q2
  const Real n_kmp = K + Q1 + Q2 + Real(2.0) * (-A + B - C);// k - q1 + q2
  const Real n_kmm = K + Q1 + Q2 + Real(2.0) * (-A - B + C);// k - q1 - q2

  // 5) {k, +1, +2} (sum = k + q1 + q2)
  FG<Real> g3_kpp = {Real(0.0), Real(0.0)};
  if (n_kpp > Real(0.0)) {
    combine_1n_fg(g3_kpp, K,  n_1p2, A + B, g2_1p2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kpp, Q1, n_kp2, A + C, g2_kp2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kpp, Q2, n_kp1, B + C, g2_kp1, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // 6) {k, +1, -2} (sum = k + q1 - q2)
  FG<Real> g3_kpm = {Real(0.0), Real(0.0)};
  if (n_kpm > Real(0.0)) {
    combine_1n_fg(g3_kpm, K,  n_1m2,  A - B, g2_1m2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kpm, Q1, n_km2,  A - C, g2_km2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kpm, Q2, n_kp1, -B - C, g2_kp1, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // 7) {k, -1, +2} (sum = k - q1 + q2)
  FG<Real> g3_kmp = {Real(0.0), Real(0.0)};
  if (n_kmp > Real(0.0)) {
    combine_1n_fg(g3_kmp, K,  n_1m2, -A + B, g2_1m2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kmp, Q1, n_kp2, -A - C, g2_kp2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kmp, Q2, n_km1,  B - C, g2_km1, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // 8) {k, -1, -2} (sum = k - q1 - q2)
  FG<Real> g3_kmm = {Real(0.0), Real(0.0)};
  if (n_kmm > Real(0.0)) {
    combine_1n_fg(g3_kmm, K,  n_1p2, -A - B, g2_1p2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kmm, Q1, n_km2, -A + C, g2_km2, fac3, g3_00, g3_01, g3_10, g3_11);
    combine_1n_fg(g3_kmm, Q2, n_km1, -B + C, g2_km1, fac3, g3_00, g3_01, g3_10, g3_11);
  }

  // Size 4 constants
  const Real g4_00 = Real(3.0 / 11.0), g4_01 = Real(2.0 / 33.0);
  const Real g4_10 = Real(1.0 / 11.0), g4_11 = Real(8.0 / 33.0);
  const Real fac4_13 = Real(0.5);
  const Real fac4_22 = Real(1.0 / 3.0);

  // Size 4 subsets (4 non-tadpole subsets) + immediately fold into F5!
  const Real g5_00 = Real(11.0 / 52.0), g5_01 = Real(1.0 / 26.0);
  const Real fac5_14 = Real(0.4); // 2/5
  const Real fac5_23 = Real(0.2); // 2/10

  Real f5 = Real(0.0);

  // 4A) {k, +1, -1, +2} (sum = k + q2, norm2 = n_kp2), paired with {-2} in F5
  if (n_kp2 > Real(0.0)) {
    FG<Real> g4 = {Real(0.0), Real(0.0)};
    // (1,3):
    // {k}  | {+1,-1,+2} (sum2 = +q2)
    combine_1n_fg(g4, K,  Q2,    B,             g3_1m1_2, fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {+2} | {k,+1,-1}  (sum2 = k)
    combine_1n_fg(g4, Q2, K,     B,             g3_k1m1,  fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {+1} | {k,-1,+2}  (sum2 = k-q1+q2, q1.(k-q1+q2) = A - Q1 + C)
    combine_1n_fg(g4, Q1, n_kmp, A - Q1 + C,    g3_kmp,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {-1} | {k,+1,+2}  (sum2 = k+q1+q2, (-q1).(k+q1+q2) = -A - Q1 - C)
    combine_1n_fg(g4, Q1, n_kpp, -A - Q1 - C,   g3_kpp,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // (2,2): excluding {k,+2}|{1,-1}
    // {k,+1} | {-1,+2}: (k+q1).(-q1+q2) = -A + B - Q1 + C
    combine_fg(g4, n_kp1, n_1m2, -A + B - Q1 + C, g2_kp1, g2_1m2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // {k,-1} | {+1,+2}: (k-q1).(q1+q2)  =  A + B - Q1 - C
    combine_fg(g4, n_km1, n_1p2,  A + B - Q1 - C, g2_km1, g2_1p2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // F5 (1,4): {-2} | {k,+1,-1,+2}: (-q2).(k+q2) = -B - Q2
    f5 += combine_1n_f_only(Q2, n_kp2, -B - Q2, g4, fac5_14, g5_00, g5_01);
  }

  // 4B) {k, +1, -1, -2} (sum = k - q2, norm2 = n_km2), paired with {+2} in F5
  if (n_km2 > Real(0.0)) {
    FG<Real> g4 = {Real(0.0), Real(0.0)};
    // {k}  | {+1,-1,-2} (sum2 = -q2, k.(-q2) = -B)
    combine_1n_fg(g4, K,  Q2,    -B,            g3_1m1_2, fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {-2} | {k,+1,-1}  (sum2 = k, (-q2).k = -B)
    combine_1n_fg(g4, Q2, K,     -B,            g3_k1m1,  fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {+1} | {k,-1,-2}  (sum2 = k-q1-q2, q1.(k-q1-q2) = A - Q1 - C)
    combine_1n_fg(g4, Q1, n_kmm, A - Q1 - C,    g3_kmm,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {-1} | {k,+1,-2}  (sum2 = k+q1-q2, (-q1).(k+q1-q2) = -A - Q1 + C)
    combine_1n_fg(g4, Q1, n_kpm, -A - Q1 + C,   g3_kpm,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {k,+1} | {-1,-2}: (k+q1).(-q1-q2) = -A - B - Q1 - C
    combine_fg(g4, n_kp1, n_1p2, -A - B - Q1 - C, g2_kp1, g2_1p2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // {k,-1} | {+1,-2}: (k-q1).(q1-q2)  =  A - B - Q1 + C
    combine_fg(g4, n_km1, n_1m2,  A - B - Q1 + C, g2_km1, g2_1m2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // F5 (1,4): {+2} | {k,+1,-1,-2}: q2.(k-q2) = B - Q2
    f5 += combine_1n_f_only(Q2, n_km2, B - Q2, g4, fac5_14, g5_00, g5_01);
  }

  // 4C) {k, +2, -2, +1} (sum = k + q1, norm2 = n_kp1), paired with {-1} in F5
  if (n_kp1 > Real(0.0)) {
    FG<Real> g4 = {Real(0.0), Real(0.0)};
    // {k}  | {+2,-2,+1} (sum2 = +q1)
    combine_1n_fg(g4, K,  Q1,    A,             g3_2m2_1, fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {+1} | {k,+2,-2}  (sum2 = k)
    combine_1n_fg(g4, Q1, K,     A,             g3_k2m2,  fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {+2} | {k,+1,-2}  (sum2 = k+q1-q2, q2.(k+q1-q2) = B + C - Q2)
    combine_1n_fg(g4, Q2, n_kpm, B + C - Q2,    g3_kpm,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {-2} | {k,+1,+2}  (sum2 = k+q1+q2, (-q2).(k+q1+q2) = -B - C - Q2)
    combine_1n_fg(g4, Q2, n_kpp, -B - C - Q2,   g3_kpp,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {k,+2} | {+1,-2}: (k+q2).(q1-q2)  =  A - B + C - Q2
    combine_fg(g4, n_kp2, n_1m2,  A - B + C - Q2, g2_kp2, g2_1m2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // {k,-2} | {+1,+2}: (k-q2).(q1+q2)  =  A + B - C - Q2
    combine_fg(g4, n_km2, n_1p2,  A + B - C - Q2, g2_km2, g2_1p2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // F5 (1,4): {-1} | {k,+2,-2,+1}: (-q1).(k+q1) = -A - Q1
    f5 += combine_1n_f_only(Q1, n_kp1, -A - Q1, g4, fac5_14, g5_00, g5_01);
  }

  // 4D) {k, +2, -2, -1} (sum = k - q1, norm2 = n_km1), paired with {+1} in F5
  if (n_km1 > Real(0.0)) {
    FG<Real> g4 = {Real(0.0), Real(0.0)};
    // {k}  | {+2,-2,-1} (sum2 = -q1)
    combine_1n_fg(g4, K,  Q1,    -A,            g3_2m2_1, fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {-1} | {k,+2,-2}  (sum2 = k)
    combine_1n_fg(g4, Q1, K,     -A,            g3_k2m2,  fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {+2} | {k,-1,-2}  (sum2 = k-q1-q2, q2.(k-q1-q2) = B - C - Q2)
    combine_1n_fg(g4, Q2, n_kmm, B - C - Q2,    g3_kmm,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {-2} | {k,-1,+2}  (sum2 = k-q1+q2, (-q2).(k-q1+q2) = -B + C - Q2)
    combine_1n_fg(g4, Q2, n_kmp, -B + C - Q2,   g3_kmp,   fac4_13, g4_00, g4_01, g4_10, g4_11);
    // {k,+2} | {-1,-2}: (k+q2).(-q1-q2) = -A - B - C - Q2
    combine_fg(g4, n_kp2, n_1p2, -A - B - C - Q2, g2_kp2, g2_1p2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // {k,-2} | {-1,+2}: (k-q2).(-q1+q2) = -A + B + C - Q2
    combine_fg(g4, n_km2, n_1m2, -A + B + C - Q2, g2_km2, g2_1m2, fac4_22, g4_00, g4_01, g4_10, g4_11);
    // F5 (1,4): {+1} | {k,+2,-2,-1}: q1.(k-q1) = A - Q1
    f5 += combine_1n_f_only(Q1, n_km1, A - Q1, g4, fac5_14, g5_00, g5_01);
  }

  // F5 (2,3) splits (8 non-tadpole splits, fac = 2/10 = 0.2):
  // {k,+1} | {-1,+2,-2}: sum2 = -q1, (k+q1).(-q1) = -A - Q1
  f5 += combine_f_only(n_kp1, Q1, -A - Q1, g2_kp1, g3_2m2_1, fac5_23, g5_00, g5_01);
  // {k,-1} | {+1,+2,-2}: sum2 = +q1, (k-q1).(+q1) =  A - Q1
  f5 += combine_f_only(n_km1, Q1,  A - Q1, g2_km1, g3_2m2_1, fac5_23, g5_00, g5_01);
  // {k,+2} | {+1,-1,-2}: sum2 = -q2, (k+q2).(-q2) = -B - Q2
  f5 += combine_f_only(n_kp2, Q2, -B - Q2, g2_kp2, g3_1m1_2, fac5_23, g5_00, g5_01);
  // {k,-2} | {+1,-1,+2}: sum2 = +q2, (k-q2).(+q2) =  B - Q2
  f5 += combine_f_only(n_km2, Q2,  B - Q2, g2_km2, g3_1m1_2, fac5_23, g5_00, g5_01);

  // {+1,+2} | {k,-1,-2}: (q1+q2).(k-q1-q2) = A + B - Q1 - Q2 - 2*C = A + B - n_1p2
  f5 += combine_f_only(n_1p2, n_kmm,  A + B - n_1p2, g2_1p2, g3_kmm, fac5_23, g5_00, g5_01);
  // {-1,-2} | {k,+1,+2}: (-q1-q2).(k+q1+q2) = -A - B - n_1p2
  f5 += combine_f_only(n_1p2, n_kpp, -A - B - n_1p2, g2_1p2, g3_kpp, fac5_23, g5_00, g5_01);
  // {+1,-2} | {k,-1,+2}: (q1-q2).(k-q1+q2) = A - B - Q1 - Q2 + 2*C = A - B - n_1m2
  f5 += combine_f_only(n_1m2, n_kmp,  A - B - n_1m2, g2_1m2, g3_kmp, fac5_23, g5_00, g5_01);
  // {-1,+2} | {k,+1,-2}: (-q1+q2).(k+q1-q2) = -A + B - n_1m2
  f5 += combine_f_only(n_1m2, n_kpm, -A + B - n_1m2, g2_1m2, g3_kpm, fac5_23, g5_00, g5_01);

  return f5;
}

} // namespace spt_fast
