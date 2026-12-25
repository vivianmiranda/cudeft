// ---------------------------------------------------------------------------
// kernel_types.h: vectors of four 64-bit or eight 32-bit numbers (lanes) for
// the processor, and the macros that write spt_kernels.h for them
//
// The file is included once for each type, after one of
//
//   #define KERNEL_V4D   REAL is v4d, four doubles
//   #define KERNEL_V8F   REAL is v8f, eight floats
//
// and defines the macros of spt_kernels.h, and for batch_samples.h
//
//   LANE, LANES        the type of a lane, and their number
//   LOAD, STORE        between LANES numbers in memory and a REAL
//   MIN, MAX, FLOOR    of each lane
//   ANY_LARGER(a, b)   1 if a > b in one of the lanes, else 0
//   STORE_INT(i, x)    the lanes of x as int
// ---------------------------------------------------------------------------
#ifndef CUDEFT_KERNEL_TYPES_H
#define CUDEFT_KERNEL_TYPES_H

#include <math.h>
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>

typedef simde__m256d v4d;
typedef simde__m256 v8f;
typedef double pair_of_floats __attribute__((may_alias, aligned(4)));

#define NLANES 4      // lanes of a v4d
#define NLANES_F32 8  // lanes of a v8f

#define LN2 0.693147180559945309417
#define SQRT2 1.41421356237309504880
#define MAX_SMALL_EXPONENT 0.10  // range of exp_small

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

// exp(u) for |u| up to MAX_SMALL_EXPONENT: its Taylor series
static inline v4d exp_small_v4d(const v4d u)
{
  v4d e = simde_mm256_set1_pd(1.0/40320.0);
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0/5040.0));
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0/720.0));
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0/120.0));
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0/24.0));
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0/6.0));
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(0.5));
  e = simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0));
  return simde_mm256_fmadd_pd(u, e, simde_mm256_set1_pd(1.0));
}

static inline v8f exp_small_v8f(const v8f u)
{
  v8f e = simde_mm256_set1_ps(1.0f/24.0f);
  e = simde_mm256_fmadd_ps(u, e, simde_mm256_set1_ps(1.0f/6.0f));
  e = simde_mm256_fmadd_ps(u, e, simde_mm256_set1_ps(0.5f));
  e = simde_mm256_fmadd_ps(u, e, simde_mm256_set1_ps(1.0f));
  return simde_mm256_fmadd_ps(u, e, simde_mm256_set1_ps(1.0f));
}

// The pairs of numbers i[l] of a table of pairs, first[l] and second[l]
static inline void read_pairs_v4d(
    const double* table,   // [2*number of pairs]
    const int i[NLANES],
    v4d* first,
    v4d* second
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

static inline void read_pairs_v8f(
    const float* table,    // [2*number of pairs]
    const int i[NLANES_F32],
    v8f* first,
    v8f* second
  )
{
  // A pair of floats is read as one double.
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

// sum += x*front*volume for four integrals. Returns the sum of
// weight*(x*front*volume)^2, or 0 if weight is NULL.
static inline double add_values_v4d(
    const v4d x,
    const double front,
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

static inline double add_values_v8f(
    const v8f x,
    const double front,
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

#undef REAL
#undef SPT
#undef RC
#undef IF_LARGER
#undef LOG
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
