// ---------------------------------------------------------------------------
// kernel_types.h: vectors of four 64-bit or eight 32-bit numbers (lanes) for
// the processor, and the macros that write spt_kernels.h for them
//
// The file is included once for each type, after one of
//
//   #define KERNEL_V4D   REAL is v4d, four doubles
//   #define KERNEL_V8F   REAL is v8f, eight floats
//
// and defines REAL, SPT(x), RC(x), IF_LARGER(a, b, x, y), LOG(x) and KERNEL.
// ---------------------------------------------------------------------------
#ifndef CUDEFT_KERNEL_TYPES_H
#define CUDEFT_KERNEL_TYPES_H

#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

typedef simde__m256d v4d;
typedef simde__m256 v8f;

#define NLANES 4      // lanes of a v4d
#define NLANES_F32 8  // lanes of a v8f

#define LN2 0.693147180559945309417
#define SQRT2 1.41421356237309504880

// x in the lanes where a > b, and y in the others
static inline v4d if_larger_v4d(
    const v4d a,
    const v4d b,
    const v4d x,
    const v4d y
  )
{
  return simde_mm256_blendv_pd(y, x, simde_mm256_cmp_pd(a, b, SIMDE_CMP_GT_OQ));
}

static inline v8f if_larger_v8f(
    const v8f a,
    const v8f b,
    const v8f x,
    const v8f y
  )
{
  return simde_mm256_blendv_ps(y, x, simde_mm256_cmp_ps(a, b, SIMDE_CMP_GT_OQ));
}

// ln x = e ln 2 + 2 atanh(f) with x = m 2^e, m between 1/sqrt(2) and sqrt(2),
// and f = (m - 1)/(m + 1). For normal positive numbers.
static inline v4d log_v4d(const v4d x)
{
  const simde__m256i bits = simde_mm256_castpd_si256(x);
  const simde__m256i low  = simde_mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
  const simde__m256i one  = simde_mm256_castpd_si256(simde_mm256_set1_pd(1.0));
  v4d m = simde_mm256_castsi256_pd(
    simde_mm256_or_si256(simde_mm256_and_si256(bits, low), one));

  // The exponent as a double: its bits under those of 2^52, minus 2^52
  const v4d two52 = simde_mm256_set1_pd(4503599627370496.0);
  v4d e = simde_mm256_castsi256_pd(simde_mm256_or_si256(
    simde_mm256_srli_epi64(bits, 52), simde_mm256_castpd_si256(two52)));
  e = e - (two52 + 1023.0);

  const v4d root = simde_mm256_set1_pd(SQRT2);
  e = if_larger_v4d(m, root, e + 1.0, e);
  m = if_larger_v4d(m, root, 0.5*m, m);

  const v4d f  = (m - 1.0)/(m + 1.0);
  const v4d f2 = f*f;
  v4d sum = simde_mm256_set1_pd(1.0/21.0);
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/19.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/17.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/15.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/13.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/11.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/9.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/7.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/5.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0/3.0));
  sum = simde_mm256_fmadd_pd(sum, f2, simde_mm256_set1_pd(1.0));
  return simde_mm256_fmadd_pd(e, simde_mm256_set1_pd(LN2), 2.0*f*sum);
}

static inline v8f log_v8f(const v8f x)
{
  const simde__m256i bits = simde_mm256_castps_si256(x);
  const simde__m256i low  = simde_mm256_set1_epi32(0x007FFFFF);
  const simde__m256i one  = simde_mm256_castps_si256(simde_mm256_set1_ps(1.0f));
  v8f m = simde_mm256_castsi256_ps(
    simde_mm256_or_si256(simde_mm256_and_si256(bits, low), one));
  v8f e = simde_mm256_cvtepi32_ps(simde_mm256_srli_epi32(bits, 23)) - 127.0f;

  const v8f root = simde_mm256_set1_ps((float) SQRT2);
  e = if_larger_v8f(m, root, e + 1.0f, e);
  m = if_larger_v8f(m, root, 0.5f*m, m);

  const v8f f  = (m - 1.0f)/(m + 1.0f);
  const v8f f2 = f*f;
  v8f sum = simde_mm256_set1_ps(1.0f/9.0f);
  sum = simde_mm256_fmadd_ps(sum, f2, simde_mm256_set1_ps(1.0f/7.0f));
  sum = simde_mm256_fmadd_ps(sum, f2, simde_mm256_set1_ps(1.0f/5.0f));
  sum = simde_mm256_fmadd_ps(sum, f2, simde_mm256_set1_ps(1.0f/3.0f));
  sum = simde_mm256_fmadd_ps(sum, f2, simde_mm256_set1_ps(1.0f));
  return simde_mm256_fmadd_ps(e, simde_mm256_set1_ps((float) LN2), 2.0f*f*sum);
}

#endif // CUDEFT_KERNEL_TYPES_H

#undef REAL
#undef SPT
#undef RC
#undef IF_LARGER
#undef LOG
#undef KERNEL
#define KERNEL static inline __attribute__((always_inline))
#ifdef KERNEL_V8F
  #define REAL v8f
  #define SPT(x) x##_v8f
  #define RC(x) simde_mm256_set1_ps((float) (x))
  #define IF_LARGER(a, b, x, y) if_larger_v8f(a, b, x, y)
  #define LOG(x) log_v8f(x)
#else
  #define REAL v4d
  #define SPT(x) x##_v4d
  #define RC(x) simde_mm256_set1_pd(x)
  #define IF_LARGER(a, b, x, y) if_larger_v4d(a, b, x, y)
  #define LOG(x) log_v4d(x)
#endif
#undef KERNEL_V4D
#undef KERNEL_V8F
