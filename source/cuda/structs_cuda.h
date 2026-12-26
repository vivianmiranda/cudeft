// ---------------------------------------------------------------------------
// structs_cuda.h: the constants and structs of the CUDA code
//
// What the file holds. It completes ../structs.h for cuda_batch.cu and
// batch_stages.h:
//   - the sizes of a launch, and the number of samples that one thread adds;
//   - the rules of the mixed 32-bit and 64-bit calculation, and the limits
//     of the hard samples;
//   - the structs that carry a request to the GPU, and back.
//
// The words of GPU programming (thread, block, warp, stream, shared memory)
// are explained in the section "CUDA FOR A READER WHO HAS NEVER USED IT" of
// cuda_batch.cu, and in source/cuda/README.md. That page explains the
// numbers of this file in its sections Which GPU is slow in 64 bits, The
// hard samples and their list, The blocks of a launch and The memory of a
// call.
//
// Two copies of the input. A GPU that is slow in 64 bits computes most
// samples in 32 bits. Its 32-bit stages read 32-bit copies of the bucket,
// the triangle, the grid and the spectrum (gpu_bucket, triangle_float,
// grid_float, spectrum_float). The processor makes these copies
// (complete_bucket, make_triangle_float, make_grid_float, and
// make_spectrum_rows with open_state for the spectrum), so no thread of the
// GPU converts an input number.
//
// THE STRUCTS
//
//   spectrum_double,   the linear spectrum on the GPU, in 64 and 32 bits
//   spectrum_float
//   grid_float         the importance grid in 32 bits
//   gpu_bucket         a bucket of wavenumbers, with its 32-bit fields
//   triangle_float     a triangle of the bispectrum in 32 bits
//   bucket_arrays      the GPU memory of one bucket
//   triangle_arrays,   the GPU memory of a group of triangles
//   bispectrum_arrays
//   integral_set       the active integrals and their sums (processor)
//   bispectrum_host    the processor copy of a group of triangles
//   gpu_state          what one call holds: its stream and its GPU memory
// ---------------------------------------------------------------------------
#ifndef CUDEFT_STRUCTS_CUDA_H
#define CUDEFT_STRUCTS_CUDA_H

// cuda_runtime.h brings in the types and functions of the CUDA runtime,
// such as cudaStream_t and the pairs double2 and float2.
#include <cuda_runtime.h>
#include "../structs.h"

// --- SIZES ---
// Threads, blocks and warps. A stage is a function that the processor
// starts on the GPU, in many copies at once: a thread is one copy. The
// threads come in blocks: a block runs on one streaming multiprocessor of
// the GPU and shares a small fast memory, its shared memory. A warp is 32
// threads of a block that execute each instruction together.
//
// A block of THREADS_PER_BLOCK = 128 threads is WARPS_PER_BLOCK = 4 warps of
// WARP = 32 threads. Every launch of this folder uses blocks of this size.
// add_block of cuda_batch.cu adds the 4 sums of the warps of a block as
// warp[0] + warp[1] + warp[2] + warp[3], so THREADS_PER_BLOCK must stay 128.
//
// A mask has one bit for each lane: bit l stands for lane l, the thread l of
// a warp. On the GPU a lane is a thread of a warp, numbered 0 ... 31; on the
// processor (structs.h) it is one number of a vector. The functions of
// CUDA that end in _sync, such as __shfl_down_sync, exchange or combine
// numbers among the lanes of their mask, and every lane of the mask must
// call them.
// WHOLE_WARP names all 32 lanes.
#define THREADS_PER_BLOCK 128          // threads of every block
#define WARP 32                        // threads of a warp, which execute one
                                       // instruction together
#define WARPS_PER_BLOCK (THREADS_PER_BLOCK/WARP)  // 4
#define WHOLE_WARP 0xffffffffu         // mask of all threads of a warp

// Bucket kernels load one wavenumber per thread of the first CUDEFT_MAX_BATCH_K
// threads of a block, so CUDEFT_MAX_BATCH_K must not exceed THREADS_PER_BLOCK.
#ifdef __cplusplus
static_assert(CUDEFT_MAX_BATCH_K <= THREADS_PER_BLOCK,
              "CUDEFT_MAX_BATCH_K must not exceed THREADS_PER_BLOCK");
#else
_Static_assert(CUDEFT_MAX_BATCH_K <= THREADS_PER_BLOCK,
               "CUDEFT_MAX_BATCH_K must not exceed THREADS_PER_BLOCK");
#endif

// Triangles of one launch. A launch of the bispectrum has one row of blocks
// for each slot: an active triangle and one of its CUDEFT_NREP = 16
// replicates. CUDA allows at most 65535 blocks on this axis (blockIdx.y),
// and 512 triangles give 512 x 16 = 8192 rows.
//
// The same number sizes the arrays of a group of triangles (triangle_arrays,
// integral_set). It also leaves each chunk of add_bispectrum_mixed (the
// pieces of a round that fit the list, MAX_LISTED below) at least
// CORRECTION_STEP points of each slot: MAX_LISTED/(512 x 16) = 256, a
// multiple of CORRECTION_STEP.
#define MAX_TRIANGLES 512              // triangles in one launch, which has a
                                       // row of blocks for each slot

// The list of samples for 64 bits. The 32-bit stages append one item of 64
// bits to the list listed for each sample that needs a 64-bit value:
//   - a hard sample, whose 32-bit value loses too many digits;
//   - a correction point, an easy sample (one that is not hard) whose
//     number is a multiple of CORRECTION_STEP.
//
// The list holds every sample of a chunk, even if all of them are hard.
// add_two_loops_mixed and add_bispectrum_mixed therefore cut a round into
// chunks of at most MAX_LISTED/(number of replicates or slots) points,
// rounded down to a multiple of CORRECTION_STEP. Example: at two loops, a
// chunk has at most 2^21/16 = 131072 points of each replicate.
//
// The list takes 2^21 x 8 = 16,777,216 bytes of GPU memory: 16.8 MB with
// 1 MB = 10^6 bytes, or exactly 16 MiB with 1 MiB = 2^20 bytes.
#define MAX_LISTED 2097152u            // length of the list, 2^21

// --- SAMPLES IN ONE THREAD ---
// Each thread of a sum stage adds several samples, one after the other. The
// number depends on the size of the round:
//   - many samples for each thread give fewer blocks. Each block copies the
//     bucket and the grid into its shared memory once and adds its sums to
//     the GPU memory once, so fewer blocks do less of both;
//   - few samples for each thread give more blocks, so that a small round
//     still gives work to every core of the GPU.
//
// Example: at two loops, a round of 16384 points of each replicate with
// FEW_SAMPLES = 4 has 16384/(128 x 4) = 32 blocks for each replicate, 512
// blocks in all. From MANY_POINTS = 65536 points on, MANY_SAMPLES = 16 give
// 65536/(128 x 16) = 32 blocks for each replicate again. One loop switches
// earlier, at MANY_POINTS_ONE_LOOP = 32768 points: 32768/(128 x 16) = 16
// blocks for each replicate (start_sum of cuda_batch.cu).
#define FEW_SAMPLES 4                  // samples of a thread in a small round
#define MANY_SAMPLES 16                // samples of a thread in a large round
#define MANY_POINTS_ONE_LOOP 32768ULL  // points of a replicate from which a
                                       // thread adds MANY_SAMPLES, one loop
#define MANY_POINTS 65536ULL           // the same, two loops and bispectrum

// --- 32 BITS OR 64 BITS ---
// Slow in 64 bits. open_state of cuda_batch.cu asks CUDA for the attribute
// cudaDevAttrSingleToDoublePrecisionPerfRatio: the number of 32-bit
// operations that the GPU does in the time of one 64-bit operation. A GPU
// with a ratio of SLOW_DOUBLE_RATIO = 8 or more is slow in 64 bits.
//
// Such a GPU computes the main rounds of two loops and of the bispectrum in
// the mixed calculation: most samples in 32 bits, the hard samples and a
// correction in 64 bits. A GPU with a smaller ratio uses 64 bits everywhere.
//
// The correction. An easy point whose number is a multiple of
// CORRECTION_STEP is computed in both precisions. Besides its 32-bit value,
// it adds CORRECTION_STEP times its 64-bit minus its 32-bit value. A hard
// point is listed with its 64-bit value only. This removes the bias of the
// 32-bit sum (source/README.md, section The mixed 32-bit and 64-bit
// calculation).
//
// The header of cuda_batch.cu (PRECISION) says why the 32-bit sum has a
// bias, and which stage adds which part.
//
// When the mixed sum does not pay. A bucket of two loops uses it only if
// ln(lambda/k_max) <= MAX_LN_CUTOFF_MIXED = ln 250, with lambda the cutoff
// and k_max the largest k of the bucket. A larger cutoff gives more samples
// with a loop momentum beyond HARD_MAX_R2 k, which are hard.
//
// A bucket also returns to 64 bits for its later rounds if more than
// MAX_LISTED_PERCENT = 55 percent of the samples of its first main round are
// on the list (integrate_bucket). The bispectrum has neither test: a GPU
// that is slow in 64 bits mixes in every main round (integrate_triangles).
#define SLOW_DOUBLE_RATIO 8            // a GPU with at least this ratio of
                                       // 32-bit to 64-bit speed mixes them
#define CORRECTION_STEP 64             // one sample in 64 corrects the 32-bit
                                       // sums
#define MAX_LN_CUTOFF_MIXED 5.521460917862246  // ln 250: largest ln(cutoff/k)
                                               // of a bucket for the mixed sum
#define MAX_LISTED_PERCENT 55ULL       // largest percentage of listed samples
                                       // in the first round for the mixed sum

// The types of a sample in 32 bits. make_sample_float returns all three,
// bispectrum_value_float only SAMPLE_HARD and SAMPLE_EASY. A thread past the
// points of the round keeps SAMPLE_OUTSIDE (sum_two_loops_32bit and
// sum_bispectrum_32bit).
#define SAMPLE_OUTSIDE 0               // no sample: out of range, or no point
#define SAMPLE_HARD 1                  // it needs 64 bits
#define SAMPLE_EASY 2                  // 32 bits are enough

// An item of the list of samples for 64 bits. The lower bits hold the number
// idx of the point on the lattice, and the upper bits say whose point it is:
//   - two loops: the replicate r, from bit ITEM_R_SHIFT = 56 on;
//   - bispectrum: the slot, from bit ITEM_SLOT_SHIFT = 40 on. Slot
//     a*CUDEFT_NREP + r is replicate r of active triangle a.
// The highest bit, IS_CORRECTION, is 1 for a correction point, whose 64-bit
// value counts CORRECTION_STEP times, and 0 for a hard sample.
//
// Example: point idx = 1000 of replicate 3 at two loops is the item
// (3 << 56) | 1000 = 0x03000000000003E8. Slot 37 = 2 x 16 + 5, replicate 5
// of active triangle 2 (the triangle active[2]), gives (37 << 40) | 1000. A
// point number must stay below 2^56 or 2^40, and a slot below 2^23:
// MAX_TRIANGLES x 16 = 8192 slots take 13 bits.
#define ITEM_R_SHIFT 56                // first bit of the replicate, two loops
#define ITEM_SLOT_SHIFT 40             // first bit of the slot, bispectrum
#define IS_CORRECTION (1ULL << 63)     // the bit of a correction point

// Hard samples of two loops, r1 <= r2 in units of k (is_hard of cuda_batch.cu)
//
// The kernels of two loops are sums of large terms that cancel. A 32-bit
// number keeps about 7 digits (2^-24 = 6e-8), so a large cancellation can
// leave none. A sample is hard if:
//   - r1 < HARD_MIN_R1 = 0.012 or r2 > HARD_MAX_R2 = 45: a loop momentum far
//     below or far above k, where the terms of the kernels cancel the most;
//   - r2 > HARD_MAX_RATIO r1 = 100 r1: two very different loop momenta;
//   - a squared sum of momenta, such as |k - r1|^2 or |k - r1 - r2|^2, is
//     below HARD_MIN_NORM2 max(1, r2^2) = 3e-5 max(1, r2^2).
//
// The last rule, for scale. A squared sum comes from a difference such as
// 1 + r1^2 - 2 k.r1, whose 32-bit rounding error is near 6e-8 max(1, r2^2).
// Below the limit, its relative error is above about 6e-8/3e-5 = 2e-3, and
// the kernels divide by it.
#define HARD_MIN_R1 0.012f             // shorter r1
#define HARD_MAX_R2 45.0f              // longer r2
#define HARD_MAX_RATIO 100.0f          // larger r2/r1
#define HARD_MIN_NORM2 3e-5f           // a smaller squared sum of momenta, in
                                       // units of max(1, r2^2)

// Hard samples of the bispectrum (bispectrum_value_float of cuda_batch.cu).
// The same rules, with the loop momentum q against the sides k_i of the
// triangle. A sample is hard if:
//   - q is below 0.015 times the shortest side, or above 45 times the
//     longest one;
//   - q is above 200 times the shortest side;
//   - a squared length |k_i - q|^2 or |k_i + q|^2 is below
//     5e-5 max(q^2, longest side^2).
//
// Why the shortest side has a limit of its own. Each side k_i has its own
// terms, such as F_3(k_i, q, -q): a sum of terms of order 1 that cancel to
// order (k_i/q)^2. At q = 200 k_i that is 2.5e-5, and a 32-bit number, exact
// to 6e-8, keeps 2 to 3 digits of it. The terms of a short side are small
// next to those of the other sides, so this is enough.
//
// Without this limit, a triangle with a very short side has samples without
// any correct digit in these terms, and its error falls very slowly.
#define HARD_MIN_Q 0.015f              // smaller q/(shortest side)
#define HARD_MAX_Q 45.0f               // larger q/(longest side)
#define HARD_MAX_Q_SHORT 200.0f        // larger q/(shortest side)
#define HARD_MIN_SIDE2 5e-5f           // a smaller |k_i +- q|^2, in units of
                                       // max(q^2, longest side^2)

// Three of the rules between these numbers that the stages rely on.
// static_assert stops the compiler if a change breaks one of them. The rule
// CUDEFT_MAX_BATCH_K <= THREADS_PER_BLOCK of add_block (structs.h) has no
// static_assert here.
static_assert(4 == WARPS_PER_BLOCK, "add_block adds the sums of 4 warps");
static_assert(MAX_TRIANGLES*CUDEFT_NREP <= 65535,
              "a launch has at most 65535 rows of blocks");
static_assert(MAX_LISTED/(MAX_TRIANGLES*CUDEFT_NREP) >= CORRECTION_STEP,
              "a chunk of the bispectrum has a multiple of CORRECTION_STEP "
              "points of each slot, and at least one");

// --- NUMBERS ---
// The polynomial of exp. linear_spectrum_double of cuda_batch.cu computes
// exp(u), with u the change of ln P from a row (not the lattice
// coordinate), as a polynomial of order 8 for |u| <= MAX_HORNER = 0.1, and
// calls exp beyond. The first term left out is u^9/9!, at most
// 0.1^9/362880 = 2.8e-15.
//
// MAX_HORNER and MAX_SMALL_EXPONENT. The processor uses the same bound 0.1
// under the name MAX_SMALL_EXPONENT (kernel_types.h). There it also sets the
// spacing of the finer rows of the table (table_init of batch.c). Here the
// rows are those of the input, and the bound only chooses between the
// polynomial and exp. So the two constants need not be equal.
//
// The margin of the range. make_sample_float drops a sample of two loops
// only if q1 at the largest k of the bucket lies below q_min, or q2 at the
// smallest k above lambda, by more than RANGE_MARGIN = 1e-4 in ln q. A
// dropped sample enters neither the 32-bit sum, nor the list, nor the
// correction. So the 32-bit test must not drop a sample that the 64-bit
// test of make_sample_double keeps.
//
// In exact numbers neither test fires. The bucket has
// lnr_lo = ln q_min - ln k_max and lnr_lo + L = ln lambda - ln k_min
// (cudeft_fill_bucket), and x lies in [0, 1]. Only rounding can make a test
// fire, at x near 0 or 1. The 64-bit test, which has no margin, can fire
// there; the 32-bit test cannot, as follows.
//
// In 32 bits. map_point_float keeps x in [0, 1], and rounding is monotonic:
// a larger exact result never rounds to a smaller float. So the 32-bit ln q1
// of a point is never below the 32-bit ln q1 at x = 0, and its ln q2 never
// above the 32-bit ln q2 at x = 1.
//
// At these ends at most seven roundings enter: ln k, lnr_lo, L, fmaf, the
// sum, ln q_min or ln lambda, and the margin (at x = 0, L and fmaf drop out).
// Each is at most 2^-24 = 6e-8 of a number of size at most 100, because the
// checks bound |ln k| and ln lambda by 50: 4.2e-5 in all, below the margin
// for every request that the checks accept.
//
// Why the ends. At an inner point the 32-bit and the 64-bit ln q differ by
// about 3.8e-6 L (u by up to 2^-24, stretched by dx/du <= 64 and by L): up
// to 2.3e-4 for the largest L, 60.6, more than the margin. This difference
// matters only for the test at each k of sample_value_float, which has no
// margin.
#define PI_FLOAT 3.14159265358979323846f  // pi as a float
#define MAX_HORNER 0.10                // |u| up to which exp(u) is a polynomial
#define RANGE_MARGIN 1e-4f             // margin of ln q in 32 bits
#define MIN_SPECTRUM 1e-300            // floor of P(k) in ln P(k), so that
                                       // ln P(k) stays finite where P(k) = 0

// ---------------------------------------------------------------------------
// The importance grid in 32 bits: a copy of cudeft_grid (../structs.h),
// rounded by make_grid_float of cuda_batch.cu. Only the 32-bit stages read
// it, through map_point_float.
// ---------------------------------------------------------------------------
typedef struct
{
  float edge[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS + 1];  // edges of the 64
                                                        // cells of each axis,
                                                        // 0 to 1 [axis][edge]
} grid_float;

// ---------------------------------------------------------------------------
// The linear spectrum on the GPU, in 64 and in 32 bits
//
// The rows are those of the input table (cudeft_spectrum of ../structs.h):
// ln k is evenly spaced, and ln P is a straight line in ln k between two
// rows. linear_spectrum_double and ln_spectrum_float of cuda_batch.cu find
// the row of a ln k by arithmetic, without a search:
//
//   i = floor((ln k - logk0)/dk), clamped to 0 ... max_idx
//
// Below the first row and above the last one, the first and the last line
// continue.
//
// One pair of numbers in each row. A double2 or float2 is a struct of two
// numbers x and y that the GPU reads in one access:
//   - 64 bits: x = P of the row [(Mpc/h)^3], y = d ln P/d ln k up to the next
//     row, so that P(k) = x exp(y (ln k - ln k_i));
//   - 32 bits: x = ln P of the row, y the same slope, so that ln P(k) =
//     x + y (ln k - ln k_i) needs no exp.
//
// row points into the memory of the GPU (open_state of cuda_batch.cu). The
// other members are copies of those of cudeft_spectrum, rounded to float in
// spectrum_float.
// ---------------------------------------------------------------------------
typedef struct
{
  const double2* row;  // P of each row, and d ln P/d ln k after it [nrows]
  double logk0;        // ln k of the first row, k in h/Mpc
  double dk;           // spacing in ln k
  double inv_dk;       // 1/dk
  int max_idx;         // last interval, nrows - 2
} spectrum_double;

typedef struct
{
  const float2* row;   // ln P of each row, and d ln P/d ln k after it [nrows]
  float logk0;         // ln k of the first row, k in h/Mpc
  float dk;            // spacing in ln k
  float inv_dk;        // 1/dk
  int max_idx;         // last interval, nrows - 2
} spectrum_float;

// ---------------------------------------------------------------------------
// A bucket of wavenumbers, with a copy of what the 32-bit stages read
//
// A bucket is a group of up to CUDEFT_MAX_BATCH_K = 64 wavenumbers whose
// samples are shared: one sample of the loop momenta, in units of k, serves
// every k of the bucket (source/README.md, section Buckets of wavenumbers).
// b is the bucket of ../structs.h, filled by cudeft_fill_bucket.
// complete_bucket of cuda_batch.cu fills the 32-bit fields from it.
//
// The arrays have one element for each active wavenumber: element a is the
// a-th integral that still needs samples, in the order of the bucket.
// ---------------------------------------------------------------------------
typedef struct
{
  cudeft_bucket b;                   // the bucket in 64 bits
  float logk[CUDEFT_MAX_BATCH_K];    // ln k, k in h/Mpc [nk]
  float log_Pk[CUDEFT_MAX_BATCH_K];  // ln P(k), with P(k) at least
                                     // MIN_SPECTRUM [nk]
  float lnr_lo;                      // smallest ln r, r = q/k
  float L;                           // range of ln r, b.lnr_hi - b.lnr_lo
  float log_qmin;                    // smallest ln q, q in h/Mpc
  float log_cutoff;                  // largest ln q, ln lambda
} gpu_bucket;

typedef cudeft_triangle triangle_double;  // its name in batch_stages.h, where
                                          // STAGE(triangle) gives
                                          // triangle_double or triangle_float

// ---------------------------------------------------------------------------
// The triangle in 32 bits: lengths in units of k1, and spectra times scale
//
// Lengths in units of k1. The kernels F_n do not change if every momentum is
// multiplied by one number. The 32-bit stages therefore measure all
// momenta in units of the side k1, so that k1 = 1 and the squares stay near
// 1. Only the spectra and the volume need the momenta in h/Mpc: inv_k1
// converts q to q/k1, and lnk1 converts the logarithm of an open momentum
// in units of k1 back to h/Mpc.
//
// Spectra times scale. Each term of the integrand has two spectra besides
// P(q): two sides (P_i P_j in B321b and B411), an open momentum and a side
// (P(|k_i - q|) P_j in B321a, with j another side), or two open momenta
// (such as P(|k3 - q|) P(|k2 + q|) in B222).
//
// Their products can leave the range of a float, which ends near 3.4e38.
// The 32-bit stages therefore multiply each of these spectra by
// scale = 1/max(1, P1 + P2 + P3), and the sum of the terms by
// inv_scale2 = 1/scale^2 at the end.
//
// make_triangle_float of cuda_batch.cu fills the struct from a
// cudeft_triangle. The members with the names of cudeft_triangle have its
// meaning, in these units.
// ---------------------------------------------------------------------------
typedef struct
{
  float k2x;          // x component of k2, in units of k1 (k1 along z)
  float k2z;          // z component of k2, in units of k1
  float k1_2;         // k1^2 in units of k1^2: 1
  float k2_2;         // k2^2 in units of k1^2
  float k3_2;         // k3^2 in units of k1^2
  float k1dk2;        // k1.k2 in units of k1^2
  float k1dk3;        // k1.k3 in units of k1^2
  float k2dk3;        // k2.k3 in units of k1^2
  float P1;           // P(k1) times scale
  float P2;           // P(k2) times scale
  float P3;           // P(k3) times scale
  float P1P2;         // P(k1) P(k2) times scale^2
  float P1P3;         // P(k1) P(k3) times scale^2
  float P2P3;         // P(k2) P(k3) times scale^2
  float B321_c1;      // factor of F_3(k1, q, -q), times scale^2
  float B321_c2;      // the same for F_3(k2, q, -q)
  float B321_c3;      // the same for F_3(k3, q, -q)
  float k1;           // k1 in units of k1: 1
  float inv_k1;       // 1/k1 [Mpc/h]
  float lnk1;         // ln k1, k1 in h/Mpc
  float scale;        // 1/max(1, P1 + P2 + P3)
  float inv_scale2;   // 1/scale^2
  float k_min;        // shortest side, in units of k1 (at most 1)
  float k_max;        // longest side, in units of k1 (at least 1)
  float k_max2;       // k_max^2
} triangle_float;

// ---------------------------------------------------------------------------
// The GPU memory of one bucket of wavenumbers
//
// A call allocates the struct once (open_state), and every bucket of the call
// uses it again. The struct lies in the memory of the GPU: the processor
// never reads its members, it only computes their addresses, such as
// &g->sums, for its copies.
//
// The list of samples for 64 bits is the last member. One loop and quad need
// no list, so their allocation ends at offsetof(bucket_arrays, listed), and
// the 16.8 MB of the list are not allocated (integrate_buckets).
// offsetof(s, m) of stddef.h is the distance in bytes of the member m from
// the start of the struct s.
// ---------------------------------------------------------------------------
typedef struct
{
  gpu_bucket bucket;                                  // the active wavenumbers
  cudeft_grid grid;                                   // importance grid
  grid_float grid_32bit;                              // the same in 32 bits
  double sums[CUDEFT_NREP*CUDEFT_MAX_BATCH_K];        // sum of each replicate
                                                      // in this round
                                                      // [CUDEFT_NREP][nk]
  double cells[CUDEFT_MAX_NDIM*CUDEFT_GRID_NCELLS];   // weight of each cell
                                                      // [ndim][cells]
  unsigned int hits[CUDEFT_MAX_BATCH_K];              // nonzero values of
                                                      // replicate 0 in this
                                                      // round; a correction
                                                      // point counts twice
                                                      // [nk]
  unsigned int nlisted;                               // length of listed
  uint64_t listed[MAX_LISTED];                        // samples for 64 bits,
                                                      // two loops only
                                                      // [nlisted]
} bucket_arrays;

// ---------------------------------------------------------------------------
// The input of a group of at most MAX_TRIANGLES triangles, on the GPU
// (bispectrum_arrays) and as its processor copy (bispectrum_host). Index i
// is the number of the triangle in the group: triangle first + i of the
// request (integrate_triangles of cuda_batch.cu).
// ---------------------------------------------------------------------------
typedef struct
{
  cudeft_triangle triangle[MAX_TRIANGLES];        // the triangles [n]
  triangle_float triangle_32bit[MAX_TRIANGLES];   // the same in 32 bits [n]
  cudeft_grid grid[MAX_TRIANGLES];                // one grid each [n]
  grid_float grid_32bit[MAX_TRIANGLES];           // the same in 32 bits [n]
} triangle_arrays;

// ---------------------------------------------------------------------------
// The GPU memory of a group of triangles
//
// Each triangle is one integral with its own grid. active lists the
// triangles that still need samples. A stage finds its triangle through it:
// the row blockIdx.y of a launch is the slot a*CUDEFT_NREP + r, replicate r
// of triangle active[a].
// ---------------------------------------------------------------------------
typedef struct
{
  triangle_arrays in;                                 // the input
  int active[MAX_TRIANGLES];                          // active triangles
                                                      // [nactive]
  double sums[MAX_TRIANGLES*CUDEFT_NREP];             // sum of each slot in
                                                      // this round
                                                      // [nactive][CUDEFT_NREP]
  double cells[MAX_TRIANGLES*3*CUDEFT_GRID_NCELLS];   // weight of each cell
                                                      // [n][3][cells]
  unsigned int nlisted;                               // length of listed
  uint64_t listed[MAX_LISTED];                        // samples for 64 bits
                                                      // [nlisted]
} bispectrum_arrays;

// ---------------------------------------------------------------------------
// The integrals of a bucket or of a group of triangles, on the processor
//
// Integral i is wavenumber i of the bucket, or triangle i of the group. The
// arrays are indexed by i and keep their places while integrals leave the
// active list. finish_round of cuda_batch.cu adds the sums of each round to
// total, and computes result and the error from total.
// ---------------------------------------------------------------------------
typedef struct
{
  int nactive;                               // integrals that need samples
  int active[MAX_TRIANGLES];                 // their numbers [nactive]
  double total[MAX_TRIANGLES][CUDEFT_NREP];  // sum of each replicate over all
                                             // rounds [integral][replicate]
  double epsabs[MAX_TRIANGLES];              // allowed absolute error, in the
                                             // units of the integral
  double result[MAX_TRIANGLES];              // the mean of the replicates,
                                             // the value of the integral
  int nmissed;                               // active integrals above their
                                             // allowed error after the last
                                             // round (cudeft_warn_missed)
} integral_set;

// ---------------------------------------------------------------------------
// The arrays of a group of triangles on the processor. 3,078,160 bytes,
// about 3.1 MB, so cudeft_gpu_bispec_1loop_batch allocates the struct with
// malloc, not on the stack.
// ---------------------------------------------------------------------------
typedef struct
{
  triangle_arrays in;                                 // the input
  integral_set set;                                   // the integrals
  double sums[MAX_TRIANGLES*CUDEFT_NREP];             // copy of the sums of
                                                      // the GPU
                                                      // [nactive][CUDEFT_NREP]
  double cells[MAX_TRIANGLES*3*CUDEFT_GRID_NCELLS];   // copy of the cells
                                                      // [n][3][cells]
} bispectrum_host;

// ---------------------------------------------------------------------------
// What one call holds on the GPU
//
// A call owns a stream, the queue in which the GPU executes its copies and
// stages in order, and one allocation of GPU memory. open_state fills the
// struct and close_state releases it.
//
// One allocation. memory starts with bucket_arrays (power spectrum) or
// bispectrum_arrays (bispectrum). The rows of the spectrum follow at the
// next multiple of 256 bytes: nrows double2, then nrows float2. spec.row and
// spec_float.row point there.
// ---------------------------------------------------------------------------
typedef struct
{
  cudaStream_t stream;        // the queue of its stages and copies
  void* memory;               // bucket_arrays or bispectrum_arrays, and the
                              // rows of the spectrum after them
  int slow_double;            // 1 for a GPU that is slow in 64 bits
  spectrum_double spec;       // the spectrum for the 64-bit stages
  spectrum_float spec_float;  // the spectrum for the 32-bit stages
} gpu_state;

#endif // CUDEFT_STRUCTS_CUDA_H
