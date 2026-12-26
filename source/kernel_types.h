// ---------------------------------------------------------------------------
// kernel_types.h: vectors of four 64-bit or eight 32-bit numbers for the
// processor, and the macros that make spt_kernels.h and batch_samples.h into
// code for them
//
// Vectors and lanes. SIMD instructions ("single instruction, multiple data")
// apply one operation to several numbers at once. A v4d holds four doubles,
// and a v8f eight floats: 256 bits each. Each position in a vector is a lane.
//
// What a lane holds. The operators +, -, * and / act lane by lane, as on
// numbers side by side, so lane l of a result depends only on lane l of the
// inputs. A lane holds one wavenumber of a bucket in add_block of
// batch_samples.h, and one sample everywhere else, such as in the kernels of
// spt_kernels.h (source/README.md, section Vectors of four and eight numbers).
//
// SIMDe. The library SIMDe (headers only) defines the AVX2 and FMA functions
// of x86 processors, simde_mm256_* for 256 bits and simde_mm_* for 128 bits,
// for every processor. It turns them into AVX2 instructions on x86, and into
// NEON instructions on ARM processors such as Apple Silicon. Each function
// is explained where this file uses it first.
//
// Two parts. The part between #ifndef CUDEFT_KERNEL_TYPES_H and its #endif
// is compiled once: the types, the constants and the functions. Most
// functions have two versions, _v4d and _v8f. exp_v4d and cos_pi_v4d have
// only the v4d one, because only the placement of the samples in batch.c,
// in 64 bits, calls them.
//
// The part after the #endif is read again at every inclusion. It removes the
// macros of the last inclusion and defines them for one type, which the
// includer chooses before the #include:
//
//   #define KERNEL_V4D   REAL is v4d, four doubles
//   #define KERNEL_V8F   REAL is v8f, eight floats
//
// Then it removes KERNEL_V4D and KERNEL_V8F, so that the next inclusion
// starts clean. The file tests only KERNEL_V8F: without it the type is v4d,
// and KERNEL_V4D names that choice for the reader. batch.c includes this
// file twice, each time followed by spt_kernels.h and batch_samples.h, which
// therefore exist in both versions.
//
// The macros of one inclusion:
//   - for spt_kernels.h: REAL (the number type), SPT(x) (the name of x for
//     this type: x_v4d or x_v8f), RC(x) (the constant x in every lane),
//     IF_LARGER(a, b, x, y) (x in the lanes where a > b, else y), LOG(x)
//     (the natural logarithm of each lane), MADD(a, b, c) (a b + c with one
//     rounding) and KERNEL (how the kernel functions are declared);
//   - for batch_samples.h: LANE (double or float), LANES (4 or 8), LOAD
//     and STORE (between LANES numbers in memory and a REAL), MIN, MAX and
//     FLOOR (of each lane), ANY_LARGER(a, b) (1 if a > b in at least one
//     lane, else 0) and STORE_INT(i, x) (the lanes of x as int, truncated
//     toward zero).
//
// Example: after #define KERNEL_V8F and #include "kernel_types.h",
// SPT(length) is length_v8f, RC(0.5) is a v8f with 0.5f in all eight lanes,
// and LOAD(p) reads p[0] ... p[7].
// ---------------------------------------------------------------------------
#ifndef CUDEFT_KERNEL_TYPES_H
#define CUDEFT_KERNEL_TYPES_H

#include <math.h>
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

// With GCC and Clang these are vector types of the compiler, on which +, -,
// * and / act lane by lane, also with a plain number (0.5*m).
typedef simde__m256d v4d;  // four doubles, lanes 0 to 3
typedef simde__m256 v8f;   // eight floats, lanes 0 to 7

// Two neighboring floats of a table, read as one 8-byte double by
// read_pairs_v8f. may_alias allows this read of float memory through
// another type: without it the compiler may assume that a double and a float
// never share memory, and move the reads. aligned(4) says that the address
// need only be a multiple of 4 bytes, as for a float.
typedef double pair_of_floats __attribute__((may_alias, aligned(4)));

#define NLANES 4      // lanes of a v4d
#define NLANES_F32 8  // lanes of a v8f

// ln 2, sqrt(2) and pi, to more digits than a double holds
#define LN2 0.693147180559945309417  // ln 2, in log_v4d, log_v8f, exp_v4d
#define SQRT2 1.41421356237309504880  // sqrt(2), largest m of log_v4d, log_v8f
#define PI 3.14159265358979323846  // pi, in cos_pi_v4d

// ln 2 = LN2_HIGH + LN2_LOW. LN2_HIGH holds the first 32 bits (exp_v4d).
#define LN2_HIGH 0.693147180369123816490  // ln 2 to 32 significant bits
#define LN2_LOW 1.90821492927058770002e-10  // ln 2 - LN2_HIGH

// The largest exponent |u| for which exp_small (e^u) is accurate. Here u is
// a local name of this exponent. batch.c and source/README.md also use u for
// the lattice coordinate, the position of a sample point on one axis of the
// unit cube (source/README.md, section The variables of the samples); the
// two are not related.
//
// table_init of batch.c spaces the rows of the linear spectrum so that ln P
// changes by less than this from one row to the next. A lookup inside the
// table then needs only exp_small (source/README.md, section The linear
// spectrum as a table).
#define MAX_SMALL_EXPONENT 0.10  // range of exp_small

// ---------------------------------------------------------------------------
// if_larger_v4d and if_larger_v8f: the choice "a > b ? x : y", lane by lane
//
// Why no if. The lanes of a vector can need different branches. So the code
// computes both alternatives, and this function keeps one of them in each
// lane. The macro IF_LARGER (defined at the end of this file, used by
// spt_kernels.h) calls this function.
//
// The two steps, for v4d:
//   - simde_mm256_cmp_pd(a, b, SIMDE_CMP_GT_OQ) compares lane by lane. A lane
//     where a > b gets all its 64 bits set to 1, the other lanes all bits
//     0: a mask. GT_OQ means "greater than, ordered, quiet": a lane with a
//     NaN gets 0, and the comparison raises no floating-point exception.
//   - simde_mm256_blendv_pd(y, x, mask) takes x in the lanes where the
//     highest bit of the mask is 1, and y in the others.
// The _ps functions do the same for the eight floats of a v8f.
//
// Example: a = (1, 5, 2, 7) and b = (3, 3, 3, 3) give the mask (0, 1, 0, 1)
// and the result (y0, x1, y2, x3).
//
// Side effects: none. Thread safety: any number of threads may call them.
//
// Parameters:
//   a - the numbers to compare
//   b - the numbers to compare with
//   x - the result in the lanes where a > b
//   y - the result in the other lanes
//
// Returns:
//   x where a > b, y elsewhere (also where a or b is NaN)
// ---------------------------------------------------------------------------
static inline v4d if_larger_v4d(
    const v4d a,  // compared
    const v4d b,  // compared with
    const v4d x,  // where a > b
    const v4d y   // elsewhere
  )
{
  return simde_mm256_blendv_pd(y, x, simde_mm256_cmp_pd(a, b, SIMDE_CMP_GT_OQ));
}

// The v8f version: see the block of if_larger_v4d and if_larger_v8f above.
static inline v8f if_larger_v8f(
    const v8f a,  // compared
    const v8f b,  // compared with
    const v8f x,  // where a > b
    const v8f y   // elsewhere
  )
{
  return simde_mm256_blendv_ps(y, x, simde_mm256_cmp_ps(a, b, SIMDE_CMP_GT_OQ));
}

// ---------------------------------------------------------------------------
// madd_v4d and madd_v8f: a b + c in each lane, with one rounding (a fused
// multiply-add)
//
// Why a function. A product and a sum round twice, and a fused multiply-add
// rounds only the sum. It is also one instruction instead of two. The build
// does not let the compiler fuse on its own (-ffp-contract=off in
// CMakeLists.txt), because compilers read that permission differently. So the
// code says where it fuses, and every compiler makes the same operations.
//
// Two forms. On x86 processors with the instructions FMA, SIMDe turns
// simde_mm256_fmadd_pd into one instruction. On ARM processors, a vector of
// 256 bits is a pair of registers, and SIMDe multiplies and then adds. There
// the function takes the two halves apart, and simde_mm_fmadd_pd fuses each
// half:
//   - simde_mm256_castpd256_pd128(a) is the low half of a, and
//     simde_mm256_extractf128_pd(a, 1) the high half;
//   - simde_mm256_set_m128d(high, low) joins two halves.
// The _ps functions do the same for the eight floats of a v8f, in halves of
// four. simde__m128d holds two doubles and simde__m128 four floats (128
// bits); simde__m256i holds 256 bits read as integers (log_v4d).
//
// SIMDE_X86_FMA_NATIVE is a macro of SIMDe: it is defined if the compiler
// may use the instructions FMA, as with -march=x86-64-v3, which
// CMakeLists.txt adds on x86.
//
// In spt_kernels.h and batch_samples.h, the macro MADD names the version of
// the type.
//
// Side effects: none. Thread safety: any number of threads may call them.
//
// Parameters:
//   a - the first factor
//   b - the second factor
//   c - the number to add
//
// Returns:
//   a b + c in each lane
// ---------------------------------------------------------------------------
static inline v4d madd_v4d(
    const v4d a,  // first factor
    const v4d b,  // second factor
    const v4d c   // addend
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  return simde_mm256_fmadd_pd(a, b, c);
#else
  const simde__m128d low = simde_mm_fmadd_pd(simde_mm256_castpd256_pd128(a),
    simde_mm256_castpd256_pd128(b), simde_mm256_castpd256_pd128(c));
  const simde__m128d high = simde_mm_fmadd_pd(simde_mm256_extractf128_pd(a, 1),
    simde_mm256_extractf128_pd(b, 1), simde_mm256_extractf128_pd(c, 1));
  return simde_mm256_set_m128d(high, low);
#endif
}

// The v8f version: see the block of madd_v4d and madd_v8f above.
static inline v8f madd_v8f(
    const v8f a,  // first factor
    const v8f b,  // second factor
    const v8f c   // addend
  )
{
#ifdef SIMDE_X86_FMA_NATIVE
  return simde_mm256_fmadd_ps(a, b, c);
#else
  const simde__m128 low = simde_mm_fmadd_ps(simde_mm256_castps256_ps128(a),
    simde_mm256_castps256_ps128(b), simde_mm256_castps256_ps128(c));
  const simde__m128 high = simde_mm_fmadd_ps(simde_mm256_extractf128_ps(a, 1),
    simde_mm256_extractf128_ps(b, 1), simde_mm256_extractf128_ps(c, 1));
  return simde_mm256_set_m128(high, low);
#endif
}

// ---------------------------------------------------------------------------
// log_v4d and log_v8f: the natural logarithm of each lane, for normal
// positive numbers
//
// The idea. A floating-point number is x = m 2^e, with a mantissa m in
// [1, 2) and an integer exponent e, which its bits store in separate fields.
// Then ln x = e ln 2 + ln m, and only ln m needs a series. The code moves m
// into [1/sqrt(2), sqrt(2)] and uses
//
//   ln m = 2 atanh(f) = 2 (f + f^3/3 + f^5/5 + ...),  f = (m - 1)/(m + 1).
//
// The series converges fast, because |f| <= 3 - 2 sqrt(2) = 0.172, so
// f^2 <= 0.030.
//
// The bits. A double has 1 sign bit, then 11 bits that hold e + 1023, then
// 52 bits that hold the fraction m - 1. A float has 1, 8 bits for e + 127,
// and 23 bits for m - 1.
//
// The steps, on all lanes at once:
//   1. m: keep the fraction bits (AND with a mask), and give them the
//      exponent field of 1.0 (OR with the bits of 1.0). The result is the
//      number m in [1, 2).
//   2. e: shift the bits to the right past the fraction, which leaves
//      e + 1023 (or e + 127) as an integer, and convert it to a number.
//   3. If m > sqrt(2): m -> m/2 and e -> e + 1.
//   4. The series in Horner form, sum = 1 + f^2 (1/3 + f^2 (1/5 + ...)),
//      and ln x = e ln 2 + 2 f sum. v4d stops at f^20/21 (11 terms), v8f at
//      f^8/9 (5 terms).
//
// Worked example, x = 12 = 1.5 x 2^3, bits 0x4028000000000000:
//   - the fraction bits are 0x0008000000000000. OR with the bits of 1.0,
//     0x3FF0000000000000, gives 0x3FF8000000000000, the double m = 1.5;
//   - bits >> 52 = 0x402 = 1026, so e = 1026 - 1023 = 3;
//   - 1.5 > sqrt(2), so m = 0.75 and e = 4;
//   - f = -0.25/1.75 = -1/7, and 2 f sum = -0.287682 = ln 0.75;
//   - ln 12 = 4 x 0.693147 - 0.287682 = 2.484907.
//
// Accuracy. The first term left out of sum is f^22/23 (v4d), below 1e-18,
// and f^10/11 (v8f), below 3e-9. Both are far below the rounding of their
// type (1.1e-16 and 6e-8).
//
// Limits. Zero, negative numbers, subnormal numbers (below 2.2e-308 for a
// double, 1.2e-38 for a float), infinity and NaN give wrong results, and no
// message. The callers pass squared lengths that are positive, or 1 in
// their place.
//
// Side effects: none. Thread safety: any number of threads may call them.
//
// Parameters:
//   x - the numbers, normal and positive in every lane
//
// Returns:
//   ln x in each lane
// ---------------------------------------------------------------------------
static inline v4d log_v4d(const v4d x)
{
  // Step 1. simde_mm256_castpd_si256 reads the 256 bits of x as four 64-bit
  // integers: no conversion, no instruction. simde_mm256_set1_epi64x(n)
  // puts the integer n into all four lanes, simde_mm256_set1_pd(x) the
  // double x. simde_mm256_and_si256 and simde_mm256_or_si256 are the AND and
  // the OR of all 256 bits, and simde_mm256_castsi256_pd reads the bits as
  // doubles again. In one lane: m = 1 + (fraction bits)/2^52.
  const simde__m256i bits = simde_mm256_castpd_si256(x);
  const simde__m256i low  = simde_mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
  const simde__m256i one  = simde_mm256_castpd_si256(simde_mm256_set1_pd(1.0));
  v4d m = simde_mm256_castsi256_pd(
    simde_mm256_or_si256(simde_mm256_and_si256(bits, low), one));

  // Step 2: the exponent as a double. simde_mm256_srli_epi64(bits, 52)
  // shifts each 64-bit lane to the right by 52 bits and fills with zeros:
  // the integer e + 1023 is left (the sign bit is 0). AVX2 has no
  // instruction that converts a 64-bit integer to a double. So the code
  // writes the integer into the fraction bits of the double 2^52 (OR).
  // Doubles between 2^52 and 2^53 are 1 apart, so this double is exactly
  // 2^52 + e + 1023, and subtracting 2^52 + 1023 leaves e.
  const v4d two52 = simde_mm256_set1_pd(4503599627370496.0);
  v4d e = simde_mm256_castsi256_pd(simde_mm256_or_si256(
    simde_mm256_srli_epi64(bits, 52), simde_mm256_castpd_si256(two52)));
  e = e - (two52 + 1023.0);

  // Step 3: m in [1/sqrt(2), sqrt(2)]
  const v4d root = simde_mm256_set1_pd(SQRT2);
  e = if_larger_v4d(m, root, e + 1.0, e);
  m = if_larger_v4d(m, root, 0.5*m, m);

  // Step 4. madd_v4d(a, b, c) is a b + c in each lane, with one
  // rounding (a fused multiply-add). The series starts from its innermost
  // term, 1/21, and the last line adds e ln 2.
  const v4d f  = (m - 1.0)/(m + 1.0);
  const v4d f2 = f*f;
  v4d sum = simde_mm256_set1_pd(1.0/21.0);
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/19.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/17.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/15.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/13.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/11.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/9.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/7.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/5.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0/3.0));
  sum = madd_v4d(sum, f2, simde_mm256_set1_pd(1.0));
  return madd_v4d(e, simde_mm256_set1_pd(LN2), 2.0*f*sum);
}

// The v8f version: see the block of log_v4d and log_v8f above.
static inline v8f log_v8f(const v8f x)
{
  // Steps 1 and 2 for eight floats: 23 fraction bits (mask 0x007FFFFF) and
  // the exponent e + 127 above them. simde_mm256_srli_epi32 shifts each
  // 32-bit lane, and AVX2 can convert 32-bit integers to floats directly:
  // simde_mm256_cvtepi32_ps. The other functions are the 32-bit forms of
  // those of log_v4d (_ps for floats, _epi32 for 32-bit integers).
  const simde__m256i bits = simde_mm256_castps_si256(x);
  const simde__m256i low  = simde_mm256_set1_epi32(0x007FFFFF);
  const simde__m256i one  = simde_mm256_castps_si256(simde_mm256_set1_ps(1.0f));
  v8f m = simde_mm256_castsi256_ps(
    simde_mm256_or_si256(simde_mm256_and_si256(bits, low), one));
  v8f e = simde_mm256_cvtepi32_ps(simde_mm256_srli_epi32(bits, 23)) - 127.0f;

  // Step 3
  const v8f root = simde_mm256_set1_ps((float) SQRT2);
  e = if_larger_v8f(m, root, e + 1.0f, e);
  m = if_larger_v8f(m, root, 0.5f*m, m);

  // Step 4, up to f^8/9
  const v8f f  = (m - 1.0f)/(m + 1.0f);
  const v8f f2 = f*f;
  v8f sum = simde_mm256_set1_ps(1.0f/9.0f);
  sum = madd_v8f(sum, f2, simde_mm256_set1_ps(1.0f/7.0f));
  sum = madd_v8f(sum, f2, simde_mm256_set1_ps(1.0f/5.0f));
  sum = madd_v8f(sum, f2, simde_mm256_set1_ps(1.0f/3.0f));
  sum = madd_v8f(sum, f2, simde_mm256_set1_ps(1.0f));
  return madd_v8f(e, simde_mm256_set1_ps((float) LN2), 2.0f*f*sum);
}

// ---------------------------------------------------------------------------
// exp_small_v4d and exp_small_v8f: e^u for |u| <= MAX_SMALL_EXPONENT, by its
// Taylor series
//
// Why. linear_spectrum of batch_samples.h computes P between two rows of the
// table as P_row e^u, where |u| < MAX_SMALL_EXPONENT = 0.1 inside the table.
// For so small a |u| a short series is accurate enough. It is much cheaper
// than exp of math.h, which also takes one number at a time.
//
// The name u. It is a local name of this exponent, the change of ln P from
// the row, not the lattice coordinate (see MAX_SMALL_EXPONENT).
//
// The series in Horner form, from the innermost term:
//
//   e^u = 1 + u (1 + u (1/2 + u (1/6 + ... + u/8!)))
//
// with the terms up to u^8/8! for v4d, and up to u^4/4! for v8f. Each line is
// one fused multiply-add, u e + c (madd_v4d or madd_v8f).
//
// The error bound for |u| <= 0.1, from the series and the roundings:
//   - v4d: the first term left out is u^9/9! = 2.8e-15, so the relative error
//     is below 3.1e-15, roundings included (the most at u = -0.1, where
//     e^u = 0.905);
//   - v8f: the first term left out is u^5/5! = 8.3e-8. The series is off by
//     at most 9.1e-8 relative (at u = -0.1), and the roundings of the floats
//     add up to about 6e-8 more. Together the relative error stays below
//     1.4e-7: the most is 1.36e-7, near u = 0.1, where the series is off by
//     7.7e-8 and the last rounding is up to 5.4e-8.
// For a larger |u| the error grows as |u|^9 (v4d) or |u|^5 (v8f), so the
// callers take exp of math.h there.
//
// Side effects: none. Thread safety: any number of threads may call them.
//
// Parameters:
//   u - the exponent of each lane, |u| <= MAX_SMALL_EXPONENT
//
// Returns:
//   e^u in each lane
// ---------------------------------------------------------------------------
static inline v4d exp_small_v4d(const v4d u)
{
  v4d e = simde_mm256_set1_pd(1.0/40320.0);
  e = madd_v4d(u, e, simde_mm256_set1_pd(1.0/5040.0));
  e = madd_v4d(u, e, simde_mm256_set1_pd(1.0/720.0));
  e = madd_v4d(u, e, simde_mm256_set1_pd(1.0/120.0));
  e = madd_v4d(u, e, simde_mm256_set1_pd(1.0/24.0));
  e = madd_v4d(u, e, simde_mm256_set1_pd(1.0/6.0));
  e = madd_v4d(u, e, simde_mm256_set1_pd(0.5));
  e = madd_v4d(u, e, simde_mm256_set1_pd(1.0));
  return madd_v4d(u, e, simde_mm256_set1_pd(1.0));
}

// The v8f version, up to u^4/4!: see the block of exp_small_v4d and
// exp_small_v8f above.
static inline v8f exp_small_v8f(const v8f u)
{
  v8f e = simde_mm256_set1_ps(1.0f/24.0f);
  e = madd_v8f(u, e, simde_mm256_set1_ps(1.0f/6.0f));
  e = madd_v8f(u, e, simde_mm256_set1_ps(0.5f));
  e = madd_v8f(u, e, simde_mm256_set1_ps(1.0f));
  return madd_v8f(u, e, simde_mm256_set1_ps(1.0f));
}

// ---------------------------------------------------------------------------
// exp_v4d: e^x in each lane, for |x| <= 700
//
// The placement of the samples needs r = exp(ln r) for every loop momentum
// (batch.c). exp of math.h takes one number at a time; this function takes
// four.
//
// The steps, in one lane:
//   1. x = n ln 2 + u, with n the integer nearest to x/ln 2. So |u| is at most
//      ln 2/2 = 0.347. ln 2 is the sum LN2_HIGH + LN2_LOW. LN2_HIGH has only 32
//      significant bits, so n LN2_HIGH is exact, and the difference
//      large = x - n LN2_HIGH loses nothing. small = -n LN2_LOW is the
//      rest, and u = large + small.
//   2. e^u by its Taylor series up to u^14/14!. The terms from u^2 on are
//      u^2 (even(u^2) + u odd(u^2)), with
//        even = 1/2! + u^2/4! + ... + u^12/14!,
//        odd  = 1/3! + u^2/5! + ... + u^10/13!.
//      The two sums do not need each other, so the processor computes them at
//      the same time. small is added to the small terms first, and 1 last,
//      which keeps the most digits.
//   3. e^x = 2^n e^u. The bits of the double 2^n are (n + 1023) << 52, with 0
//      in the fraction (log_v4d explains the bits). The double
//      2^52 + n + 1023 holds n + 1023 in its lowest bits.
//      simde_mm256_slli_epi64 shifts each 64-bit lane left by 52: the sign
//      and exponent bits of 2^52 leave the lane, and n + 1023 moves into the
//      exponent field, with zeros below it.
//
// Worked example, x = 2: x/ln 2 = 2.885, so n = 3 and u = 2 - 3 ln 2 =
// -0.0794. e^u = 0.92363, and 2^3 e^u = 7.38906 = e^2.
//
// Accuracy. The first term left out is u^15/15! < 1e-19, far below the
// rounding of a double (1.1e-16). The error of the result is close to that
// of exp of math.h, about one rounding.
//
// Limits. The bits of 2^n need 1 <= n + 1023 <= 2046, so the method holds
// for x from about -708.7 to 709.4; the bound 700 leaves a margin. Beyond
// the edge the result is wrong, without a message. The callers pass
// |x| < 110: ln k and ln lambda are at most 50 in size (structs.c).
//
// simde_mm256_round_pd with SIMDE_MM_FROUND_TO_NEAREST_INT rounds each lane
// to the nearest integer (a tie to the even one). SIMDE_MM_FROUND_NO_EXC
// asks it to raise no floating-point exception.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   x - the exponent of each lane, |x| <= 700
//
// Returns:
//   e^x in each lane
// ---------------------------------------------------------------------------
static inline v4d exp_v4d(const v4d x)
{
  // Step 1
  const v4d n = simde_mm256_round_pd(x*(1.0/LN2),
    SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);
  const v4d large = x - n*LN2_HIGH;
  const v4d small = -n*LN2_LOW;
  const v4d u     = large + small;
  const v4d u2    = u*u;

  // Step 2, from the last term of each sum
  v4d even = simde_mm256_set1_pd(1.0/87178291200.0);
  even = madd_v4d(even, u2, simde_mm256_set1_pd(1.0/479001600.0));
  even = madd_v4d(even, u2, simde_mm256_set1_pd(1.0/3628800.0));
  even = madd_v4d(even, u2, simde_mm256_set1_pd(1.0/40320.0));
  even = madd_v4d(even, u2, simde_mm256_set1_pd(1.0/720.0));
  even = madd_v4d(even, u2, simde_mm256_set1_pd(1.0/24.0));
  even = madd_v4d(even, u2, simde_mm256_set1_pd(1.0/2.0));
  v4d odd = simde_mm256_set1_pd(1.0/6227020800.0);
  odd = madd_v4d(odd, u2, simde_mm256_set1_pd(1.0/39916800.0));
  odd = madd_v4d(odd, u2, simde_mm256_set1_pd(1.0/362880.0));
  odd = madd_v4d(odd, u2, simde_mm256_set1_pd(1.0/5040.0));
  odd = madd_v4d(odd, u2, simde_mm256_set1_pd(1.0/120.0));
  odd = madd_v4d(odd, u2, simde_mm256_set1_pd(1.0/6.0));
  const v4d rest = madd_v4d(madd_v4d(odd, u, even), u2, small);
  const v4d e    = 1.0 + (large + rest);

  // Step 3
  const v4d two52 = simde_mm256_set1_pd(4503599627370496.0);
  const simde__m256i bits = simde_mm256_castpd_si256(n + (two52 + 1023.0));
  return e*simde_mm256_castsi256_pd(simde_mm256_slli_epi64(bits, 52));
}

// ---------------------------------------------------------------------------
// cos_pi_v4d: cos(pi x) in each lane, for x in [0, 1]
//
// The angle of a sample is phi = pi x, with x its variable in [0, 1]
// (place_two_loops and add_bispectrum of batch.c), and only cos(phi) enters.
//
// The method. cos(pi x) = sin(y) with y = pi (1/2 - x), and |y| <= pi/2. The
// Taylor series of the sine,
//
//   sin(y) = y + y^3 (-1/3! + y^2/5! - y^4/7! + ... + y^18/21!),
//
// is split into two sums in y^4 that do not need each other, as in exp_v4d:
// odd holds the negative terms -1/3!, -1/7!, ... and even the positive ones
// 1/5!, 1/9!, ...
//
// Example: x = 1/3 gives y = pi/6 = 0.5236 and sin(y) = 0.5 = cos(pi/3).
//
// Accuracy. The first term left out is y^23/23! < 2e-18. The absolute error
// is at most about 3e-16, as that of cos(pi x) with cos of math.h, where the
// product pi x rounds as well.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   x - the variable of each lane, in [0, 1]
//
// Returns:
//   cos(pi x) in each lane
// ---------------------------------------------------------------------------
static inline v4d cos_pi_v4d(const v4d x)
{
  const v4d y  = PI*(0.5 - x);
  const v4d y2 = y*y;
  const v4d y4 = y2*y2;
  v4d even = simde_mm256_set1_pd(1.0/51090942171709440000.0);
  even = madd_v4d(even, y4, simde_mm256_set1_pd(1.0/355687428096000.0));
  even = madd_v4d(even, y4, simde_mm256_set1_pd(1.0/6227020800.0));
  even = madd_v4d(even, y4, simde_mm256_set1_pd(1.0/362880.0));
  even = madd_v4d(even, y4, simde_mm256_set1_pd(1.0/120.0));
  v4d odd = simde_mm256_set1_pd(-1.0/121645100408832000.0);
  odd = madd_v4d(odd, y4, simde_mm256_set1_pd(-1.0/1307674368000.0));
  odd = madd_v4d(odd, y4, simde_mm256_set1_pd(-1.0/39916800.0));
  odd = madd_v4d(odd, y4, simde_mm256_set1_pd(-1.0/5040.0));
  odd = madd_v4d(odd, y4, simde_mm256_set1_pd(-1.0/6.0));
  const v4d sum = madd_v4d(even, y2, odd);  // of the terms after the first
  return madd_v4d(y*y2, sum, y);
}

// ---------------------------------------------------------------------------
// read_pairs_v4d and read_pairs_v8f: one row of a table of pairs for each
// lane, split into a vector of the first numbers and one of the second
//
// The table. A spectrum_table of batch.c stores row i as the pair (P_i, the
// change of ln P up to the next row) at table[2i] and table[2i + 1]. Lane l
// asks for the row i[l]. The scalar calculation is
//
//   first[l]  = table[2 i[l]]
//   second[l] = table[2 i[l] + 1]
//
// for every lane l. The rows of the lanes differ, so the code reads the
// pairs one by one, and then sorts their numbers into the two vectors.
//
// v4d. simde_mm_loadu_pd reads one pair into a vector of two doubles (128
// bits). simde_mm256_castpd128_pd256 makes it the low half of a v4d, and
// simde_mm256_insertf128_pd(v, w, 1) puts the pair w into the high half.
//
// simde_mm256_unpacklo_pd(ab, cd) takes the first number of each half of ab
// and of cd, and simde_mm256_unpackhi_pd the second. Both work inside each
// half of 128 bits, which is why ab holds the pairs of the lanes 0 and 2,
// and cd those of 1 and 3. With s_l the second number of lane l:
//
//   ab = (P0, s0 | P2, s2)     cd = (P1, s1 | P3, s3)
//   first  = (P0, P1 | P2, P3)
//   second = (s0, s1 | s2, s3)
//
// v8f. A pair of floats takes 8 bytes, as a double, so one read of a
// pair_of_floats gets a whole pair. simde_mm256_set_pd(d3, d2, d1, d0) puts
// d0 into lane 0: the arguments start from the highest lane.
//
// simde_mm256_castpd_ps reads the four doubles as eight floats, without a
// conversion. Each double is then two floats, its first number in the lower
// lane, because x86 and ARM store the low bytes first.
//
// simde_mm256_shuffle_ps(a, b, imm) builds each half of 128 bits from two
// floats of a and two of b of the same half, chosen by the 2-bit fields of
// imm: 0x88 takes the floats 0 and 2 of each four, 0xDD the floats 1 and 3.
// 0x88 is binary 10 00 10 00. Read from the right in fields of 2 bits, it
// gives 0, 2, 0, 2: floats 0 and 2 of a, then floats 0 and 2 of b.
// 0xDD = 11 01 11 01 gives 1, 3, 1, 3:
//
//   ab = (P0, s0, P1, s1 | P4, s4, P5, s5)
//   cd = (P2, s2, P3, s3 | P6, s6, P7, s7)
//   first  = shuffle 0x88 = (P0, P1, P2, P3 | P4, P5, P6, P7)
//   second = shuffle 0xDD = (s0, s1, s2, s3 | s4, s5, s6, s7)
//
// Side effects: writes *first and *second. Thread safety: any number of
// threads may call them.
//
// Parameters:
//   table  - the pairs [number of rows][2]
//   i      - the row of each lane [NLANES] or [NLANES_F32]
//   first  - output: table[2 i[l]] in lane l
//   second - output: table[2 i[l] + 1] in lane l
// ---------------------------------------------------------------------------
static inline void read_pairs_v4d(
    const double* table,   // [2*number of pairs]
    const int i[NLANES],   // row of each lane
    v4d* first,            // output
    v4d* second            // output
  )
{
  // ab holds the pairs of the lanes 0 and 2, cd those of the lanes 1 and 3.
  const v4d ab = simde_mm256_insertf128_pd(simde_mm256_castpd128_pd256(
    simde_mm_loadu_pd(table + 2*i[0])), simde_mm_loadu_pd(table + 2*i[2]), 1);
  const v4d cd = simde_mm256_insertf128_pd(simde_mm256_castpd128_pd256(
    simde_mm_loadu_pd(table + 2*i[1])), simde_mm_loadu_pd(table + 2*i[3]), 1);
  *first  = simde_mm256_unpacklo_pd(ab, cd);
  *second = simde_mm256_unpackhi_pd(ab, cd);
}

// The v8f version: see the block of read_pairs_v4d and read_pairs_v8f above.
static inline void read_pairs_v8f(
    const float* table,    // [2*number of pairs]
    const int i[NLANES_F32],  // row of each lane
    v8f* first,            // output
    v8f* second            // output
  )
{
  // A pair of floats is read as one double: ab gets the pairs of the lanes
  // 0, 1, 4 and 5, cd those of 2, 3, 6 and 7.
  const v4d ab = simde_mm256_set_pd(
    *(const pair_of_floats*) (table + 2*i[5]),
    *(const pair_of_floats*) (table + 2*i[4]),
    *(const pair_of_floats*) (table + 2*i[1]),
    *(const pair_of_floats*) (table + 2*i[0]));
  const v4d cd = simde_mm256_set_pd(
    *(const pair_of_floats*) (table + 2*i[7]),
    *(const pair_of_floats*) (table + 2*i[6]),
    *(const pair_of_floats*) (table + 2*i[3]),
    *(const pair_of_floats*) (table + 2*i[2]));
  *first  = simde_mm256_shuffle_ps(simde_mm256_castpd_ps(ab),
                                   simde_mm256_castpd_ps(cd), 0x88);
  *second = simde_mm256_shuffle_ps(simde_mm256_castpd_ps(ab),
                                   simde_mm256_castpd_ps(cd), 0xDD);
}

// ---------------------------------------------------------------------------
// add_values_v4d and add_values_v8f: add one sample to the sums of LANES
// integrals, and return its weight for the importance grid
//
// Lane l holds the wavenumber j + l of a bucket (add_block of
// batch_samples.h). The scalar calculation, with value_l = x_l front
// volume_l:
//
//   sum[l] += value_l
//   return the sum over l of weight[l] value_l^2   (0 if weight is NULL)
//
// The factors. front is J unit: the volume J of the sample, without k^3 or
// k^6, times the unit of the spectra, the same for all lanes. It is not the
// front of batch.c, which is the constant part of J. volume_l is k^3 or k^6
// of the wavenumber of the lane, so value_l is the contribution of the
// sample at that wavenumber.
//
// The weights. weight[l] = 1/(allowed error)^2, so the return value is the
// sum of (value_l/allowed error)^2, which the adaptation rounds add to the
// cells of the sample. In the first adaptation round no error is known yet,
// and cudeft_fill_bucket of batch.c puts 1/P(k)^2 in its place (with the
// floor MIN_WEIGHT_P2 under P(k)^2).
//
// Load and store. simde_mm256_loadu_pd(p) copies p[0] ... p[3] into the lanes
// 0 ... 3, and simde_mm256_storeu_pd(p, v) copies them back. The u stands for
// unaligned: p need not be a multiple of 32 bytes.
//
// 64-bit sums. The sums are doubles in both versions. add_values_v8f takes
// the low four lanes of x (simde_mm256_castps256_ps128, the low half with no
// instruction) and the high four (simde_mm256_extractf128_ps(x, 1)), converts
// each half to four doubles (simde_mm256_cvtps_pd, which is exact) and adds
// it with add_values_v4d.
//
// Fixed order. The weights of the lanes 0, 1, 2, 3 are added in this order.
// For v8f each half gives one number, and their sum is one addition, which
// rounds the same in either order. C does not fix which of the two calls
// runs first, but they write different elements of sum. So the result does
// not depend on the threads or on the compiler.
//
// Side effects: adds to sum. Thread safety: any number of threads may call
// them, each with its own sum.
//
// Parameters:
//   x      - the integrand of each lane, without front and volume
//   front  - J unit, the factor of all lanes (not the front of batch.c)
//   volume - the factor of each lane [LANES]
//   weight - 1/(allowed error)^2 of each lane [LANES], or NULL
//   sum    - input and output: the sum of each lane [LANES]
//
// Returns:
//   the sum over the lanes of weight (x front volume)^2, or 0 if weight is
//   NULL
// ---------------------------------------------------------------------------
static inline double add_values_v4d(
    const v4d x,           // the integrand of each lane
    const double front,    // J unit, the same in all lanes
    const double* volume,  // [NLANES]
    const double* weight,  // [NLANES] or NULL
    double* sum            // input and output [NLANES]
  )
{
  const v4d value = x*(front*simde_mm256_loadu_pd(volume));
  simde_mm256_storeu_pd(sum, simde_mm256_loadu_pd(sum) + value);
  if (NULL == weight) {
    return 0.0;
  }
  double lane[NLANES];
  simde_mm256_storeu_pd(lane, value*value*simde_mm256_loadu_pd(weight));
  return lane[0] + lane[1] + lane[2] + lane[3];
}

// The v8f version: see the block of add_values_v4d and add_values_v8f above.
static inline double add_values_v8f(
    const v8f x,           // the integrand of each lane
    const double front,    // J unit, the same in all lanes
    const double* volume,  // [NLANES_F32]
    const double* weight,  // [NLANES_F32] or NULL
    double* sum            // input and output [NLANES_F32]
  )
{
  const double* weight_high = (NULL == weight) ? NULL : weight + NLANES;
  const v4d low  = simde_mm256_cvtps_pd(simde_mm256_castps256_ps128(x));
  const v4d high = simde_mm256_cvtps_pd(simde_mm256_extractf128_ps(x, 1));
  return add_values_v4d(low, front, volume, weight, sum)
         + add_values_v4d(high, front, volume + NLANES, weight_high,
                          sum + NLANES);
}

#endif // CUDEFT_KERNEL_TYPES_H

// ---------------------------------------------------------------------------
// THE MACROS OF ONE INCLUSION
//
// The lines below are read at every inclusion. They remove the macros of the
// last inclusion (#undef of a name that is not defined does nothing), and
// define them for v8f if KERNEL_V8F is defined, else for v4d.
//
// KERNEL. always_inline asks the compiler to insert the body of each kernel
// function where it is called. The kernels pass structs of vectors by value,
// and inserted bodies keep these structs in registers.
//
// The functions of the macros, for v4d (the _ps versions do the same for
// the eight floats of a v8f):
//   - simde_mm256_min_pd and simde_mm256_max_pd: the smaller and the larger
//     of two numbers, lane by lane (MIN, MAX);
//   - simde_mm256_floor_pd: the largest whole number not above each lane
//     (FLOOR);
//   - simde_mm256_movemask_pd(mask): the highest bits of the four lanes of a
//     mask as the bits 0 ... 3 of an int. The int is not 0 if one lane or
//     more passed the comparison (ANY_LARGER);
//   - simde_mm256_cvttpd_epi32(x): the four lanes as 32-bit integers,
//     truncated toward zero, in a vector of 128 bits, which
//     simde_mm_storeu_si128 writes to i[0] ... i[3] (STORE_INT). For v8f,
//     simde_mm256_cvttps_epi32 gives eight integers, and
//     simde_mm256_storeu_si256 writes them to i[0] ... i[7].
// ---------------------------------------------------------------------------
#undef REAL
#undef SPT
#undef RC
#undef IF_LARGER
#undef LOG
#undef MADD
#undef KERNEL
#undef LANE
#undef LANES
#undef LOAD
#undef STORE
#undef MIN
#undef MAX
#undef FLOOR
#undef ANY_LARGER
#undef STORE_INT
#define KERNEL static inline __attribute__((always_inline))
#ifdef KERNEL_V8F
  #define REAL v8f
  #define SPT(x) x##_v8f
  #define RC(x) simde_mm256_set1_ps((float) (x))
  #define IF_LARGER(a, b, x, y) if_larger_v8f(a, b, x, y)
  #define LOG(x) log_v8f(x)
  #define MADD(a, b, c) madd_v8f(a, b, c)
  #define LANE float
  #define LANES NLANES_F32
  #define LOAD(p) simde_mm256_loadu_ps(p)
  #define STORE(p, x) simde_mm256_storeu_ps(p, x)
  #define MIN(a, b) simde_mm256_min_ps(a, b)
  #define MAX(a, b) simde_mm256_max_ps(a, b)
  #define FLOOR(x) simde_mm256_floor_ps(x)
  #define ANY_LARGER(a, b) \
    (0 != simde_mm256_movemask_ps(simde_mm256_cmp_ps(a, b, SIMDE_CMP_GT_OQ)))
  #define STORE_INT(i, x) \
    simde_mm256_storeu_si256((simde__m256i*) (i), simde_mm256_cvttps_epi32(x))
#else
  #define REAL v4d
  #define SPT(x) x##_v4d
  #define RC(x) simde_mm256_set1_pd(x)
  #define IF_LARGER(a, b, x, y) if_larger_v4d(a, b, x, y)
  #define LOG(x) log_v4d(x)
  #define MADD(a, b, c) madd_v4d(a, b, c)
  #define LANE double
  #define LANES NLANES
  #define LOAD(p) simde_mm256_loadu_pd(p)
  #define STORE(p, x) simde_mm256_storeu_pd(p, x)
  #define MIN(a, b) simde_mm256_min_pd(a, b)
  #define MAX(a, b) simde_mm256_max_pd(a, b)
  #define FLOOR(x) simde_mm256_floor_pd(x)
  #define ANY_LARGER(a, b) \
    (0 != simde_mm256_movemask_pd(simde_mm256_cmp_pd(a, b, SIMDE_CMP_GT_OQ)))
  #define STORE_INT(i, x) \
    simde_mm_storeu_si128((simde__m128i*) (i), simde_mm256_cvttpd_epi32(x))
#endif
#undef KERNEL_V4D
#undef KERNEL_V8F
