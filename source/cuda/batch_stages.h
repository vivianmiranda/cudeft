// ---------------------------------------------------------------------------
// batch_stages.h: the functions of cuda_batch.cu that exist in 32-bit and in
// 64-bit precision, and the kernels of ../spt_kernels.h in both
//
// One text, two precisions. cuda_batch.cu includes this file twice. Before
// each inclusion it defines
//
//   REAL       double or float
//   STAGE(x)   the name of x in this precision, x_double or x_float
//   MATH(x)    the function x of math.h in this precision, x or xf
//   FAST(x)    the same, but the faster and less exact __xf in 32 bits
//
// The preprocessor operator ## glues two words into one, so STAGE(momenta)
// becomes momenta_double in the first inclusion and momenta_float in the
// second. MATH(sqrt) becomes sqrt or sqrtf. FAST(exp) becomes exp or
// __expf.
//
// __expf, __logf and __cosf are intrinsics of CUDA: functions that the
// compiler turns into a few instructions of the GPU hardware, with no call.
// They are faster and slightly less exact than expf, logf and cosf.
//
// The file has no include guard, because it must be read twice.
// source/cuda/README.md, FAQ: How does one file give the functions in two
// precisions?, shows the two inclusions.
//
// What the file holds:
//   - every kernel of ../spt_kernels.h, as functions of the GPU;
//   - place_momenta: the loop momenta of a sample of two loops;
//   - make_sides, place_loop_point and sum_diagrams: the integrand of the
//     one-loop bispectrum at one loop momentum q.
//
// The stages themselves, the functions that the processor starts on the
// GPU, are in cuda_batch.cu. Each one has a single precision.
// ---------------------------------------------------------------------------

// THE KERNELS OF ../spt_kernels.h
// ../spt_kernels.h needs these macros (its header lists them):
//   - SPT(x) is STAGE(x), so the kernels are named group_double, ...,
//     kernels_two_loops_float;
//   - KERNEL is static __device__ __forceinline__. __device__ makes a
//     function of the GPU, which a thread calls. __forceinline__ makes the
//     compiler copy the function into every caller, so there is no call,
//     and its structs can stay in registers;
//   - RC(x) turns the constant x into a REAL. In 32 bits, 7.0/54.0 is then a
//     float, and no operation of a kernel turns into a 64-bit one;
//   - IF_LARGER(a, b, x, y) is a plain ?:. On the processor the lanes of a
//     vector need a blend, but on the GPU each thread computes one sample;
//   - LOG(x) is FAST(log): log in 64 bits, __logf in 32 bits;
//   - MADD(a, b, c) is MATH(fma): fma in 64 bits, fmaf in 32 bits, one
//     instruction for a*b + c.
// The macros are removed after the inclusion, so that the second inclusion
// can define them again for the other REAL.
#define SPT(x) STAGE(x)
#define KERNEL static __device__ __forceinline__
#define RC(x) ((REAL) (x))
#define IF_LARGER(a, b, x, y) (((a) > (b)) ? (x) : (y))
#define LOG(x) FAST(log)(x)
#define MADD(a, b, c) MATH(fma)(a, b, c)
#include "../spt_kernels.h"
#undef SPT
#undef KERNEL
#undef RC
#undef IF_LARGER
#undef LOG
#undef MADD

// ---------------------------------------------------------------------------
// The loop momenta of a sample of two loops, in units of k: r1 <= r2
//
// The frame. k lies along z and has the length 1. r1 lies in the x-z plane
// at the cosine mu1 with k, and r2 at the cosine mu2 and at the angle phi
// around k. The kernels need only the lengths and the three dot products,
// so the struct holds no components.
// ---------------------------------------------------------------------------
typedef struct
{
  REAL lnr1;  // ln r1
  REAL lnr2;  // ln r2
  REAL r1;    // the shorter loop momentum, q1/k
  REAL r2;    // the longer one, q2/k
  REAL A;     // k.r1 = r1 mu1
  REAL B;     // k.r2 = r2 mu2
  REAL C;     // r1.r2
} STAGE(momenta);

// ---------------------------------------------------------------------------
// The loop momenta of a sample of two loops, from its point x after the
// importance grid (source/README.md, section The two-loop samples)
//
// The five variables, each in [0, 1]:
//   - x[0], x[1]: ln r_a and ln r_b, each lnr_lo + lnr_range x on the range
//     of ln r of the bucket;
//   - x[2]: mu1 = x[2], the cosine of r1 with k, in [0, 1];
//   - x[3]: mu2 = 2 x[3] - 1, the cosine of r2 with k, in [-1, 1];
//   - x[4]: the angle phi = pi x[4] in [0, pi] between r1 and r2 around k.
//     The caller computes cphi = cos(phi) in its own precision.
//
// Sorted momenta. r1 is the shorter of r_a and r_b, and r2 the longer one.
// The two variables sample the same range, so each pair of lengths appears
// twice, once in each order. The factor 0.5 of front in make_sample_double
// and make_sample_float counts the half r1 <= r2 once.
//
// In return, every kernel carries twice the factor that it has on all
// momenta, so the product is the integral over all momenta
// (source/README.md, section The two-loop samples, Table 2). The sort
// exchanges only the lengths: x[2] always gives the cosine mu1 of the
// shorter momentum r1, whichever of r_a and r_b it is.
//
// Half ranges. The integrand does not change if both cosines change their
// sign, or if phi changes its sign. mu1 in [0, 1] and phi in [0, pi]
// therefore cover the integral, and front takes the factors of the halves
// (source/README.md, section The two-loop samples).
//
// Example. x = {0.25, 0.75, 0.5, 0.5} with lnr_lo = -2 and lnr_range = 4
// gives ln r_a = -1 and ln r_b = 1, so r1 = 0.37 and r2 = 2.72; mu1 = 0.5,
// mu2 = 0. With cphi = 0, A = 0.18, B = 0 and C = 0.
//
// fma(a, b, c) computes a b + c with one rounding. MATH(fma) is fma in 64
// bits and fmaf in 32 bits; FAST(exp) is exp in 64 bits and __expf in 32.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   lnr_lo    - smallest ln r of the bucket
//   lnr_range - range of ln r, L of the bucket
//   x         - the first four variables of the point [4]
//   cphi      - cos(phi), the cosine of the angle between r1 and r2 around k
//
// Returns:
//   the lengths, their logarithms and the three dot products
// ---------------------------------------------------------------------------
static __device__ __forceinline__ STAGE(momenta) STAGE(place_momenta)(
    const REAL lnr_lo,         // smallest ln r
    const REAL lnr_range,      // range of ln r
    const REAL* x,             // ln r of both, their cosines with k [4]
    const REAL cphi            // cosine of the angle between them around k
  )
{
  const REAL lnr_a = MATH(fma)(lnr_range, x[0], lnr_lo);
  const REAL lnr_b = MATH(fma)(lnr_range, x[1], lnr_lo);
  const REAL mu1   = x[2];
  const REAL mu2   = MATH(fma)((REAL) 2.0, x[3], (REAL) -1.0);
  // The sines sqrt(1 - mu^2). fmax keeps a 1 - mu^2 that rounds below zero
  // at zero, where sqrt would give NaN (not a number).
  const REAL s1    = MATH(sqrt)(MATH(fmax)((REAL) 0.0, (REAL) 1.0 - mu1*mu1));
  const REAL s2    = MATH(sqrt)(MATH(fmax)((REAL) 0.0, (REAL) 1.0 - mu2*mu2));
  STAGE(momenta) p;
  p.lnr1 = MATH(fmin)(lnr_a, lnr_b);
  p.lnr2 = MATH(fmax)(lnr_a, lnr_b);
  p.r1   = FAST(exp)(p.lnr1);
  p.r2   = FAST(exp)(p.lnr2);
  p.A    = p.r1*mu1;
  p.B    = p.r2*mu2;
  // r1.r2 of r1 = r1 (s1, 0, mu1) and r2 = r2 (s2 cphi, s2 sin(phi), mu2)
  p.C    = p.r1*p.r2*MATH(fma)(s1*s2, cphi, mu1*mu2);
  return p;
}

// ---------------------------------------------------------------------------
// The sides of a triangle in the form that the kernels of the bispectrum in
// ../spt_kernels.h read (the struct sides): squared lengths, dot products,
// spectra and the factors of F_3(k_i, q, -q). The values keep the units of
// the triangle: h/Mpc in 64 bits, units of k1 and the factor scale in 32
// bits (triangle_float of structs_cuda.h).
//
// The & of the parameter makes t a reference (C++): the function reads the
// struct of the caller, without a copy.
//
// The braces fill the members of STAGE(sides) in the order in which
// ../spt_kernels.h declares them: k1_2 first, and B321_c1 ... B321_c3 go to
// c1 ... c3. A change of that order must change this list as well.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   t - the triangle
//
// Returns:
//   the sides of the triangle
// ---------------------------------------------------------------------------
static __device__ __forceinline__ STAGE(sides) STAGE(make_sides)(
    const STAGE(triangle)& t
  )
{
  const STAGE(sides) sides = {
    t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1, t.P2, t.P3,
    t.P1P2, t.P1P3, t.P2P3, t.B321_c1, t.B321_c2, t.B321_c3
  };
  return sides;
}

// ---------------------------------------------------------------------------
// The loop momentum q against the three sides of the triangle, without the
// spectra
//
// The frame. k1 lies along z, and k2 in the x-z plane (cudeft_make_triangle
// of ../structs.c). q has the component qz along k1 and qx in the plane of
// the triangle. Its component out of the plane enters only through q2. Then
//
//   k1.q = k1 qz,   k2.q = k2x qx + k2z qz,   k3.q = -k1.q - k2.q,
//
// because k3 = -k1 - k2. The squared lengths follow from the dot products:
// |k_i - q|^2 = k_i^2 + q^2 - 2 k_i.q, and |k_i + q|^2 with the sign +.
//
// The spectra P(|k_i - q|) and P(|k_i + q|) start at zero, and the caller
// fills them. The 64-bit and the 32-bit callers compute them in different
// ways (bispectrum_value_double and bispectrum_value_float).
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   t     - the triangle, for k1, k2x and k2z
//   sides - its sides, for the squared lengths k_i^2
//   q2    - q^2
//   qx    - component of q in the plane of the triangle, normal to k1
//   qz    - component of q along k1
//
// Returns:
//   q^2, the dot products k_i.q and the squared lengths |k_i - q|^2 and
//   |k_i + q|^2, with zero spectra
// ---------------------------------------------------------------------------
static __device__ __forceinline__ STAGE(loop_point) STAGE(place_loop_point)(
    const STAGE(triangle)& t,   // the triangle: k1, k2x, k2z
    const STAGE(sides)& sides,  // its squared sides k_i^2
    const REAL q2,              // q^2
    const REAL qx,              // q in the plane, normal to k1
    const REAL qz               // q along k1
  )
{
  const REAL side2[3] = {sides.k1_2, sides.k2_2, sides.k3_2};
  STAGE(loop_point) point;
  point.q2     = q2;
  point.dot[0] = t.k1*qz;
  point.dot[1] = t.k2x*qx + t.k2z*qz;
  point.dot[2] = -point.dot[0] - point.dot[1];
  // One iteration: side i. #pragma unroll asks the compiler to write the
  // body once for each i. The indices are then constants, and the arrays
  // stay in registers, the fastest memory of a thread.
  #pragma unroll
  for (int i=0; i<3; i++) {
    point.minus2[i]  = side2[i] + q2 - (REAL) 2.0*point.dot[i];
    point.plus2[i]   = side2[i] + q2 + (REAL) 2.0*point.dot[i];
    point.P_minus[i] = (REAL) 0.0;
    point.P_plus[i]  = (REAL) 0.0;
  }
  return point;
}

// ---------------------------------------------------------------------------
// The integrand of the one-loop bispectrum at one point, without P(q) and
// the volume: the closed terms once, and the open terms at q and at -q.
// Each term is one diagram of perturbation theory, hence the name.
//
// Open and closed. A closed term has the pair q, -q inside one kernel:
// B321b with F_3(k_i, q, -q) and B411 with F_4(k_i, k_j, q, -q). An open
// term has the momentum k_i - q as the argument of a spectrum: B222 and
// B321a (source/README.md, sections Open momenta and their regions, which
// defines the words, and The bispectrum, which gives the terms).
//
// Why q and -q. The variables cover mu in [0, 1] and the angle phi of q
// around k1 in [0, pi]: a quarter of the sphere. The reflection through
// the plane of the triangle, phi -> -phi, changes no dot product, so front
// counts [0, pi] twice. The point -q has the cosine -mu, so q and -q
// together cover mu in [-1, 1].
//
// The closed terms are the same at q and at -q, so bispectrum_closed
// evaluates them once, with factors twice those of source/README.md,
// section The bispectrum (12 for the 6 of B321b, 24 for the 12 of B411).
//
// The volume. front = (ln lambda - ln q_min)/(4 pi^2) of the callers then
// gives the integral over all directions (source/README.md, section The
// bispectrum samples).
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   sides - the sides of the triangle
//   point - the loop momentum q, with the spectra at |k_i -+ q| filled in
//
// Returns:
//   the sum of the terms at q and -q
// ---------------------------------------------------------------------------
static __device__ __forceinline__ REAL STAGE(sum_diagrams)(
    const STAGE(sides)& sides,      // the sides of the triangle
    const STAGE(loop_point)& point  // q, with its spectra filled in
  )
{
  const STAGE(loop_point) opposite = STAGE(opposite_point)(&point);
  REAL sum = STAGE(bispectrum_closed)(&sides, &point);
  sum += STAGE(bispectrum_open)(&sides, &point);
  sum += STAGE(bispectrum_open)(&sides, &opposite);
  return sum;
}
