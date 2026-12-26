// ---------------------------------------------------------------------------
// batch.c: the loop integrals on the processor, and the parts of the
// calculation that the GPU shares (batch.h)
//
// This file is the whole calculation on the processor. The GPU code in
// cuda/ takes over the sums over the samples, and calls the functions of
// batch.h for the rest: the lattice, the importance grid, the buckets, the
// rounds and the errors.
//
// source/README.md derives the equations. The comments of this file cite its
// sections by their titles, such as "(source/README.md, section The lattice
// rule)". structs.h defines the structs and the words of this file, such as
// term, sample, replicate, round, bucket, entry, lane and hard sample.
//
// THE INTEGRALS
// The engine computes loop terms of the matter power spectrum and of the
// matter bispectrum in standard perturbation theory. With
// int_q = int d^3q/(2 pi)^3, the linear spectrum P and the kernels F_n, the
// two terms of one loop are
//
//   P22 = 2 int_q F_2(q, k-q)^2 P(q) P(|k-q|),
//   P13 = 6 P(k) int_q F_3(k, q, -q) P(q).
//
// The term "1" is P22 + P13, and "quad" is P22 with one F_2 replaced by 1.
// The term "2" is P51 + P42 + P33a + P33b, integrals over two loop momenta
// (source/README.md, section The power spectrum at two loops). The one-loop
// bispectrum is B222 + B321a + B321b + B411 (section The bispectrum). The
// digits of a name are the orders of its kernels.
//
// Every loop momentum q lies between q_min = 1e-4 h/Mpc (CUDEFT_LOG_QMIN is
// ln q_min) and the cutoff lambda. The results contain every factor, the
// volume k^3 or k^6 of the momenta in units of k included.
//
// OPEN AND CLOSED MOMENTA
// A closed pair q, -q sits inside one kernel, as in P13, P51, P33a, B321b
// and B411. An open momentum, such as s = k - q of P22, is the argument of a
// linear spectrum that is not a loop momentum. The code computes each open
// term only in a region where the open momentum is the longer one, and
// multiplies it by the number of regions that the symmetry of the integrand
// maps onto this one:
//   - 2 for P22 and quad (q <-> k - q), P42 (q1 <-> k - q1) and B321a
//     (q <-> k_i - q);
//   - 3 for P33b (the open momentum is the longest of three momenta);
//   - B222 uses three images instead (source/README.md, section The images
//     of B222).
// In this form the infrared parts of the terms cancel sample by sample: the
// infrared-safe integrand of arXiv:1304.4946 ("The 2-loop matter power
// spectrum and the IR-safe integrand"), which arXiv:1310.0464 uses at two
// loops (source/README.md, section Open momenta and their regions).
//
// THE IDEA
// The kernels depend on the loop momenta in units of the wavenumber k,
// r = q/k, and on nothing else. The code therefore samples r, not q.
//
// One evaluation of the kernels then serves every wavenumber of a bucket:
// up to 64 wavenumbers whose ln k differ by at most ln 4
// (cudeft_make_buckets). add_block of batch_samples.h adds each sample at
// every k of the bucket, with the linear spectra P(k r) and P(k s) of that
// k (source/README.md, sections Momenta in units of k and Buckets of
// wavenumbers).
//
// Example: 31 wavenumbers, 15 per decade from 0.005 to 0.5 h/Mpc, form four
// buckets of 10, 10, 10 and 1 wavenumbers. One evaluation of the kernels
// then serves up to 10 integrals.
//
// The cost of a bucket. Its range of ln r covers every k in it. A sample can
// therefore be out of range at one k, and count 0 there. The ratio 4 keeps
// this part small (BUCKET_DLNK).
//
// The bispectrum has no buckets. Each triangle is one integral, over the
// loop momentum q itself.
//
// STEPS AND THE FUNCTIONS THAT DO THEM
// The entry points are at the end of the file. To follow one call, read the
// file from the bottom to the top (source/README.md, section The path of one
// call).
//
//   1. Check the request, and choose    cudeft_check_pmm_request (structs.c),
//      the device.                      check_device, choose_device
//   2. The linear spectrum.             cudeft_spectrum_init (structs.c), and
//                                       its finer rows table_init
//   3. Buckets of wavenumbers.          cudeft_make_buckets, pmm_buckets
//   4. The integrals of one bucket.     integrate:
//        a. adapt the grid              add_round, cudeft_refine_axis,
//                                       cudeft_adapt_weight
//        b. rounds of samples           add_round, add_samples
//        c. the kernels of one block    fill_one_loop, or place_two_loops
//           of samples                  and fill_two_loops_v4d/_v8f
//                                       (batch_samples.h)
//        d. every k of the bucket       add_block_v4d, add_block_v8f, and
//                                       add_last_v4d, add_last_v8f for the
//                                       last few k (batch_samples.h)
//        e. errors and the next round   cudeft_replicate_error,
//                                       cudeft_allowed_error,
//                                       cudeft_next_goal
//   5. The results in the order of the  pmm_buckets
//      request.
//
// The bispectrum (cudeft_bispec_batch) takes the same path with one integral
// for each triangle: cudeft_make_triangle (structs.c), bispectrum_one_loop,
// integrate, and add_bispectrum for the steps 4c and 4d. Its terms without
// an integral need only cudeft_make_triangle and cudeft_eval_bispec_tree.
//
// SAMPLES, GRID AND ERRORS IN PLAIN WORDS
// - A point is a number i of the lattice, and a sample is point i of one
//   replicate. It has one coordinate for each integration variable: on
//   axis d, frac(shift_d + i alpha_d). Such points fill the cube more
//   evenly than random numbers (cudeft_make_lattice, lattice_points;
//   source/README.md, section The lattice rule).
// - Importance sampling puts more samples where the integrand is large. The
//   importance grid does this with cells of different widths on every axis
//   (map_axis, cudeft_refine_axis; section The importance grid).
// - The coordinates become the variables of the integral: ln r and the
//   variable mu of the cosine at one loop; ln r1, ln r2, mu1, mu2 and the
//   angle phi at two loops; ln q, mu and phi for the bispectrum (section The
//   variables of the samples).
// - A replicate is one of 16 copies of the lattice, each moved by its own
//   random shift. The scatter of their 16 results gives the error of their
//   mean (cudeft_replicate_error; section Replicates and errors).
// - A round adds the same points to every replicate: N points give 16 N
//   samples. The rounds continue until every error is allowed, or the
//   number of points reaches its limit (integrate; section Rounds).
//
// VECTORS OF FOUR AND EIGHT NUMBERS
// SIMD instructions ("single instruction, multiple data") apply one
// operation to several numbers at once. The library SIMDe turns the calls
// simde_mm256_* into the instructions of the processor: AVX2 on x86, NEON on
// ARM. kernel_types.h defines two types:
//   - v4d holds four doubles. Each position in it is called a lane.
//   - v8f holds eight floats.
// With GCC and Clang, a v4d is a vector type of the compiler: +, - and * act
// on it lane by lane, and a double next to a v4d acts in every lane.
//
// The calls that recur in this file:
//   - simde_mm256_loadu_pd(a) copies a[0], a[1], a[2], a[3] into the lanes
//     0 to 3, and simde_mm256_storeu_pd(a, v) copies them back. The u stands
//     for unaligned: the address a need not be a multiple of 32 bytes.
//   - simde_mm256_set1_pd(x) puts x in all four lanes, and
//     simde_mm256_setzero_pd() puts 0 in all four.
//   - simde_mm256_sqrt_pd(v) gives the square root in each lane, and
//     simde_mm256_max_pd(a, b) and simde_mm256_min_pd(a, b) the larger and
//     the smaller of a and b, lane by lane.
//   - madd_v4d(a, b, c) of kernel_types.h gives a b + c in each lane with
//     one rounding (a fused multiply-add). The build forbids the compiler to
//     fuse on its own, so the code writes each fusion.
// The comments explain each other call where the file first uses it.
//
// What a lane holds depends on the place: a wavenumber in add_block, and a
// sample everywhere else (fill_one_loop, place_two_loops, add_bispectrum, and
// add_last). A comment at each loop says which, and shows the calculation for
// a single number.
//
// The precision. The one-loop terms and the bispectrum use v4d only. In the
// main rounds of two loops most samples use v8f, and the hard samples v4d.
//
// Each point whose number is a multiple of 64 is computed in both, unless
// it is hard, and the difference corrects the 32-bit sum (place_two_loops;
// source/README.md, section The mixed 32-bit and 64-bit calculation). The
// adaptation rounds, and every round of a bucket with lambda/k_max > 250,
// compute every sample in v4d.
//
// REPRODUCIBLE SUMS
// The sum of floating-point numbers depends on their order, because every
// addition is rounded. add_round therefore divides the samples of each
// replicate into 16 or 64 parts, fixed by the numbers of the samples, and
// adds the parts in a fixed order. The same request gives the same bits
// on any number of threads (source/README.md, section How the bits stay
// reproducible).
//
// THREADS
// OpenMP is a standard of compiler directives and a run-time library. The
// library starts threads: several paths through one program that run at the
// same time on different cores and share its memory. A line that starts with
// #pragma omp asks the compiler to divide the next loop among them. This
// file has one such loop, in add_round. A compiler without OpenMP ignores
// the line, and the loop runs on one thread with the same result.
//
// SIDE EFFECTS, THREADS AND ERRORS
// Every function writes its results only to its outputs and to the
// workspace that it receives. This file has no static or global data, apart
// from constant tables (ALPHA_* and the tables of cudeft_make_rounds). So
// several threads of the caller may call any function at the same time,
// each with its own outputs.
//
// Three effects reach beyond the outputs, and the headers name them:
//   - messages on stderr (log_error and log_warn of log.c);
//   - in a build with the GPU code, CUDA starts in the process
//     (cudeft_has_batch_gpu), and a call on the GPU leaves GPU 0 as the
//     current GPU of its thread (batch_gpu.h);
//   - the process keeps the OpenMP threads of add_round (batch.h).
// log.c takes no lock and calls localtime of time.h, which shares one
// buffer, so two messages at the same time can mix on stderr. The results
// do not depend on it.
//
// add_round and the functions that reach it (integrate, pmm_buckets,
// bispectrum_one_loop, cudeft_pmm_batch, cudeft_bispec_batch) start their
// own OpenMP threads. Do not call them from inside an OpenMP parallel
// region: with the default settings of OpenMP (no nested parallelism), they
// then run on one thread, with the same result.
//
// A function that returns a status gives CUDEFT_OK, or CUDEFT_ERROR after a
// message on stderr (log_error of log.c). batch.h documents the public
// functions for their callers.
//
// UNITS AND SHORT NAMES
// - k, q, lambda and the ln k of the table rows: h/Mpc. ln k is the natural
//   logarithm of k in these units.
// - r = q/k: a loop momentum in units of k, so that q = k r.
// - P: (Mpc/h)^3. The results: (Mpc/h)^3 for the power spectrum, (Mpc/h)^6
//   for the bispectrum, and (Mpc/h)^4 for its counterterm shapes.
// - J: the volume of a sample, the factor that turns the integrand at the
//   sample into its share of the integral. For the power spectrum the
//   array J of a block leaves out k^3 or k^6, and add_block multiplies it
//   in for each k: there J f stands for J k^3 f or J k^6 f. front: a
//   constant factor of J.
// - f: the value of the integrand at a sample, so that J f is the share of
//   the sample in the integral. The pointers to the struct integrand are
//   also named f; the comments say which one they mean.
// - L = lnr_hi - lnr_lo: the length of the range of ln r of a bucket.
// - In the functions that place samples, the name r is taken by the number
//   of a replicate. fill_one_loop therefore keeps r = q/k in the vector r1
//   and in the array q, and place_two_loops names the two momenta r1 and r2.
//   add_bispectrum has no units of k: its q is the loop momentum in h/Mpc.
// ---------------------------------------------------------------------------
#include "batch.h"
#include "batch_gpu.h"
#include "log.c/src/log.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Samples that add_samples handles together, one block in each iteration
// of its loop. The samples of a block go through the kernels together
// (fill_one_loop, fill_two_loops_*), and then through the sums over the
// wavenumbers (add_block_*). The arrays of a block (batch_samples.h) have
// this length and live on the stack of the thread, about 150 KB in all.
//
// A multiple of NLANES_F32 = 8, so that the 32-bit arrays of a full block
// fill whole vectors of eight lanes.
#define LOOP_BLOCK 256                    // samples of one block, a multiple
                                          // of NLANES_F32

// The entries of a sample, the open momenta s_e of batch_samples.h. One
// loop has 4: the branches minus (open momentum k - r) and plus (k + r), at
// the point and at its mirror point. Two loops have 8: 4 of P42 and 4 of
// P33b.
#define MAX_ENTRIES 8                     // most open momenta of a sample

// Points of a replicate in one adaptation round: 16 x 2048 = 32,768 samples
// measure the integrand for the grid (cudeft_make_rounds).
#define NADAPT_POINTS 2048ULL             // points of a replicate in one
                                          // adaptation round

// The largest distance in ln k of two wavenumbers of a bucket: ln 4
// (cudeft_make_buckets).
//
// Why ln 4. A bucket samples ln r over a range that covers all its k. This
// range is longer than that of one k by ln(k_max/k_min), and a sample out
// of range at one k counts 0 there. With lambda = 10 h/Mpc, the range of one
// k, ln(lambda/q_min) = 11.5, grows by at most ln 4 = 1.4, or 12%. In
// return, every sample serves all wavenumbers of the bucket.
#define BUCKET_DLNK 1.3862943611198906    // ln 4: range of ln k in one bucket

// Floors of the denominators of the weights of the adaptation, P(k)^2 and
// (allowed error)^2 [(Mpc/h)^6] (cudeft_fill_bucket, cudeft_adapt_weight).
// A spectrum or an allowed error of 0 then gives a large finite weight
// instead of an infinite one.
#define MIN_WEIGHT_P2 1.0e-30             // floor of P(k)^2
#define MIN_WEIGHT_ERROR2 1.0e-60         // floor of (allowed error)^2

// The parts of a replicate in a round (add_round). Each part has its own
// sums, and one thread computes it. The number depends on nothing else, so
// the order of the additions, and the bits of the result, do not depend on
// the number of threads.
//
// Two loops take almost all the time of a request, and a thread that
// finishes its last part waits for the others. With 16 parts, a round has
// 256 pieces of work, and 64 threads get only 4 each. So the main rounds of
// two loops have 64 parts. The other rounds are short, and more parts would
// only add sums.
#define NPARTS 16                         // parts of a replicate in a round
#define NPARTS_2LOOP 64                   // the same in the main rounds of
                                          // two loops

// The largest number of rows of the table of the samples (table_init). A row
// takes 24 bytes, so this is 96 MB. An ordinary spectrum needs a few
// thousand rows.
#define MAX_TABLE_ROWS 4.0e6              // most rows of a spectrum_table

// The two-loop kernels in 32 bits. A sample needs 64 bits if a momentum is
// very small or large in units of k, if one momentum is more than 100 times
// the other, or if a sum of momenta nearly cancels.
// Each point whose number is a multiple of CORRECTION_STEP is computed in
// both precisions, unless it is hard, and the average difference corrects
// the rest.
//
// Why a correction. The rounding error of a 32-bit value is a fixed
// function of the sample: the same sample always gives the same error. Its
// average over the samples is in general not 0, so the 32-bit sum tends to a
// slightly wrong value, a bias, that more samples do not remove. The points
// in both precisions measure this bias.
//
// Why some samples need 64 bits. A float holds about 7 significant digits.
// The kernels subtract terms that grow with the ratios of the momenta, and
// the squared length of a sum that nearly cancels has few digits left.
// which_need_64_bits applies these bounds to each sample (source/README.md,
// section The mixed 32-bit and 64-bit calculation).
//
// The cutoff. The 32-bit path pays only if most samples are not hard.
// Every sample with r2 > 12 is hard, and the range of r of a bucket reaches
// lambda over its smallest k. So the part of the range of ln r above
// r = 12 grows with lambda/k. A bucket with lambda/k_max above 250, k_max
// its largest k, uses 64 bits for all samples (integrate).
#define CORRECTION_STEP 64    // a point whose number is a multiple of 64 is
                              // computed in both precisions, unless hard
#define MIN_R1_F32 0.012      // smallest q1/k
#define MAX_R2_F32 12.0       // largest q2/k
#define MAX_RATIO_F32 100.0   // largest q2/q1
#define MIN_SUM2_F32 3.0e-5   // smallest squared sum of momenta, in units of
                              // max(k^2, q2^2)
#define MAX_CUTOFF_F32 250.0  // largest lambda/k_max of a bucket that uses
                              // 32 bits

// Steps of the lattice in units of 2^-64: 1/g, 1/g^2, ... with g the
// generalized golden ratio of each dimension
//
// The generalized golden ratio of d variables is the positive root of
// x^(d+1) = x + 1 (source/README.md, section The lattice rule):
//   - d = 2: g = 1.32472, steps 0.75488, 0.56984;
//   - d = 3: g = 1.22074, steps 0.81917, 0.67104, 0.54970;
//   - d = 5: g = 1.13472, steps 0.88127, 0.77664, 0.68443, 0.60317, 0.53156.
// The powers of 1/g are far from fractions with small denominators, so the
// points fill the cube evenly for any number of points, with no fixed total.
// Each step is an odd integer, so the first 2^64 positions i alpha (modulo
// 2^64) of an axis are all different.
static const uint64_t ALPHA_2D[2] = {
  0xC13FA9A902A6328FULL,  // 1/g   = 0.75488, axis 0
  0x91E10DA5C79E7B1DULL   // 1/g^2 = 0.56984, axis 1
};
static const uint64_t ALPHA_3D[3] = {
  0xD1B54A32D192ED03ULL,  // 1/g   = 0.81917, axis 0
  0xABC98388FB8FAC03ULL,  // 1/g^2 = 0.67104, axis 1
  0x8CB92BA72F3D8DD7ULL   // 1/g^3 = 0.54970, axis 2
};
static const uint64_t ALPHA_5D[5] = {
  0xE19B01AA9D42C633ULL,  // 1/g   = 0.88127, axis 0
  0xC6D1D6C8ED0C9631ULL,  // 1/g^2 = 0.77664, axis 1
  0xAF36D01EF7518DBBULL,  // 1/g^3 = 0.68443, axis 2
  0x9A69443F36F710E7ULL,  // 1/g^4 = 0.60317, axis 3
  0x881403B9339BD42DULL   // 1/g^5 = 0.53156, axis 4
};

// ---------------------------------------------------------------------------
// The linear spectrum for the vectors: evenly spaced rows of ln k, so close
// that exp_small gives P between two rows, up to the largest open momentum
// (source/README.md, section The linear spectrum as a table).
//
// Finer rows. The rows are evenly spaced in ln k: parts rows in each
// interval of the input table. This parts counts rows, and is not the parts
// of a round (add_round). table_init chooses parts so that ln P changes by
// less than MAX_SMALL_EXPONENT = 0.1 from one row to the next.
//
// Between two rows, P = P_row exp(u) with u the change of ln P from the
// row, and exp_small, a short Taylor series of exp (kernel_types.h), gives
// exp(u). Here and in exp_small, u is a local name of this exponent, not
// the lattice coordinate. The values are those of the straight lines of
// cudeft_spectrum.
//
// The range. The rows start at or below the smallest loop momentum and end
// at or past the largest momentum that a lane reads. A position outside
// them is clamped to the first or the last row. There u grows with the
// distance, and exp of math.h takes over once |u| > 0.1
// (linear_spectrum_v4d).
//
// Layout. Row i holds two numbers: rows[2 i] = P, and rows[2 i + 1] = the
// change of ln P up to row i + 1. The position of ln k is (ln k - logk0)
// density, in rows. read_pairs of kernel_types.h reads both numbers of a
// row with one load.
//
// Example. Input rows at ln k = -3, -2, -1, 0 with ln P = 1, 1.25, 1.1, 0.9
// change ln P by at most 0.25 in an interval, so parts = 3 and density = 3
// rows for one unit of ln k. The power spectrum reads down to q_min/4 =
// 2.5e-5 h/Mpc (pmm_buckets), at ln k = -10.6. This is 7.6 below the input,
// or 22.8 rows, so 23 rows come before it and logk0 = -10.67. Row 23 is then
// the first input row, row 24 has ln P = 1 + 0.25/3, and row 32 is the last
// input row.
//
// rows_f32. The 32-bit copy holds P/unit_f32, at most 1, so that the
// products of three spectra stay inside the range of a float.
//
// Owns rows and rows_f32 (table_init allocates them, table_free releases
// them).
// ---------------------------------------------------------------------------
typedef struct
{
  double logk0;     // ln k of the first row
  double density;   // rows for one unit of ln k
  int last;         // number of the last row: the table has last + 1 rows
  double unit_f32;  // largest P of all rows, the unit of rows_f32
  double* rows;     // P, and the change of ln P up to the next row [last+1][2]
  float* rows_f32;  // P/unit_f32, and the change of ln P [last+1][2]
} spectrum_table;

// ---------------------------------------------------------------------------
// What add_samples adds up: the integrals of one bucket of wavenumbers, or
// the bispectrum of one triangle.
//
// Who sets what. Both callers first set every member to 0 with memset.
//   - pmm_buckets sets term, ndim, n and table.
//   - bispectrum_one_loop sets ndim, n, table, triangle, lnq_lo and
//     lnq_range. term stays 0.
//   - integrate points lattice, grid and bucket to its own structs, sets
//     use_32_bits, and lowers n to the number of active integrals during
//     the main rounds. The bispectrum never fills the bucket and never
//     reads it.
// ---------------------------------------------------------------------------
typedef struct
{
  int term;                        // CUDEFT_PMM_*, or 0 for the bispectrum
  int ndim;                        // number of integration variables
  int n;                           // number of integrals: active k, or 1
  const spectrum_table* table;     // the linear spectrum for the vectors
  const cudeft_lattice* lattice;   // the points of the current round
  const cudeft_grid* grid;         // the importance grid
  const cudeft_bucket* bucket;     // power spectrum only
  const cudeft_triangle* triangle; // bispectrum only
  double lnq_lo;                   // bispectrum: smallest ln q
  double lnq_range;                // bispectrum: range of ln q
  int use_32_bits;                 // two loops: 1 for the mixed calculation
} integrand;

// ---------------------------------------------------------------------------
// The sums of one part of a round (add_round): the sum of the contributions
// J f of its samples for each integral, and in an adaptation round the
// weight of each cell of the grid.
//
// 3 KB. add_round keeps one on the stack of each thread, and copies it to
// the place of its part.
// ---------------------------------------------------------------------------
typedef struct
{
  double sum[CUDEFT_MAX_BATCH_K];  // sum of J f of each integral of the
                                   // round, in the order of the active ones
                                   // [f->n]
  double cells[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS];  // weight of cell c on
                                                      // axis d [d][c]
} sample_sums;

// The kernels and the blocks, twice. spt_kernels.h and batch_samples.h are
// written once for any type of vector, with the macros REAL, SPT(x) and the
// others of kernel_types.h. kernel_types.h defines these macros anew at
// each inclusion; its own functions, such as madd_v4d and madd_v8f, come
// from the first inclusion only. Each inclusion below makes one version of
// the functions of spt_kernels.h and batch_samples.h:
//   - KERNEL_V4D: REAL is v4d, and every name ends in _v4d, such as
//     kernels_one_loop_v4d and add_block_v4d;
//   - KERNEL_V8F: REAL is v8f, and the names end in _v8f.
// ROWS names the rows of spectrum_table for the version (rows or rows_f32),
// and P_UNIT(table) the unit of P in them (1 or unit_f32). They are
// undefined after the first inclusion, so that the second one can define
// them again.
#define KERNEL_V4D                 // a label for the reader: kernel_types.h
                                   // tests only KERNEL_V8F, so v4d follows
#define ROWS rows                  // the 64-bit rows of spectrum_table
#define P_UNIT(table) 1.0          // the rows hold P itself [(Mpc/h)^3]
#include "kernel_types.h"
#include "spt_kernels.h"
#include "batch_samples.h"
#undef ROWS
#undef P_UNIT

#define KERNEL_V8F                 // the next inclusion makes the v8f version
#define ROWS rows_f32              // the 32-bit rows of spectrum_table
#define P_UNIT(table) ((table)->unit_f32)  // the rows hold P/unit_f32
#include "kernel_types.h"
#include "spt_kernels.h"
#include "batch_samples.h"

// ============================================================================
// [SECTION] LATTICE AND IMPORTANCE GRID
// ============================================================================

// ---------------------------------------------------------------------------
// The next number of the random generator splitmix64. The state is a
// counter that grows by the odd number 0x9E3779B97F4A7C15 (2^64 divided by
// the golden ratio (1 + sqrt 5)/2 = 1.618, rounded down) at each call. The
// result mixes its bits with shifts (>>), exclusive ors (^) and products,
// so that nearby counters give unrelated numbers. All arithmetic is modulo
// 2^64.
//
// Side effects: advances *state. Thread safety: any number of threads, each
// with its own state.
//
// Parameters:
//   state - input and output: the counter
//
// Returns:
//   a random 64-bit number
// ---------------------------------------------------------------------------
static uint64_t splitmix64(uint64_t* state)
{
  *state += 0x9E3779B97F4A7C15ULL;
  uint64_t z = *state;
  z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27))*0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// The lattice of one round (batch.h documents the arguments for the
// callers).
//
// Steps.
//   1. The steps alpha of the dimension: ALPHA_2D, ALPHA_3D, or ALPHA_5D
//      for any other number.
//   2. Zero the struct. memset sets every byte to 0, so the steps of the
//      axes from ndim on are 0.
//   3. The shifts. The counter of splitmix64 starts at seed x
//      0xD1342543DE82EF95 + round. The seeds of cudeft_make_rounds,
//      20261224 (one and two loops) and 20261225 (bispectrum), differ by 1,
//      so their counters differ by this odd factor, far more than the round
//      numbers 0 ... 4 add. So every pair of seed and round starts at its
//      own counter, and the mix of splitmix64 makes their shifts unrelated.
//
//      The shifts are the next CUDEFT_NREP x ndim numbers, in the order
//      replicate 0 axis 0, replicate 0 axis 1, and so on.
//
// Side effects: writes lattice. Thread safety: any number of threads, each
// with its own lattice.
//
// Parameters:
//   lattice - output: the lattice
//   ndim    - number of variables: 2, 3 or 5
//   seed    - selects the shifts
//   round   - the round number: 0 for the main rounds, 1 ... nadapt for the
//             adaptation
// ---------------------------------------------------------------------------
void cudeft_make_lattice(
    cudeft_lattice* lattice,    // output
    const int ndim,             // 2, 3 or 5
    const uint64_t seed,        // of the shifts
    const uint64_t round        // each number gives other shifts
  )
{
  const uint64_t* alpha = ALPHA_5D;
  if (2 == ndim) {
    alpha = ALPHA_2D;
  } else if (3 == ndim) {
    alpha = ALPHA_3D;
  }

  memset(lattice, 0, sizeof(*lattice));
  lattice->ndim = ndim;
  for (int d=0; d<ndim; d++) {
    lattice->alpha[d] = alpha[d];
  }

  uint64_t state = seed*0xD1342543DE82EF95ULL + round;
  for (int r=0; r<CUDEFT_NREP; r++) {
    for (int d=0; d<ndim; d++) {
      lattice->shift[r][d] = splitmix64(&state);
    }
  }
}

// ---------------------------------------------------------------------------
// A grid of equal cells: edge c of every axis is c/64. Each coordinate then
// maps to itself, with the volume 1. All CUDEFT_MAX_NDIM axes are set, the
// unused ones included.
//
// Side effects: writes grid. Thread safety: any number of threads, each
// with its own grid.
//
// Parameters:
//   grid - output: the grid
// ---------------------------------------------------------------------------
void cudeft_make_uniform_grid(cudeft_grid* grid)
{
  for (int d=0; d<CUDEFT_MAX_NDIM; d++) {
    for (int c=0; c<=CUDEFT_GRID_NCELLS; c++) {
      grid->edge[d][c] = (double) c/(double) CUDEFT_GRID_NCELLS;
    }
  }
}

// ---------------------------------------------------------------------------
// Move the edges of one axis so that each cell gets an equal share of the
// measured weights, as in the VEGAS algorithm (J. Comput. Phys. 27, 192;
// source/README.md, section The importance grid). batch.h documents the
// arguments for the callers.
//
// Why equal shares. The weight of a cell is the sum, over its samples and
// over the wavenumbers of the bucket, of (J f)^2 adapt_w: its share of the
// variance. J f is the contribution of one sample at one wavenumber
// (batch.h). Cells with equal shares are narrow where the integrand is
// large, and there the samples are dense.
//
// adapt_w is 1/(allowed error)^2 of the wavenumber. In the first
// adaptation round no error is known yet, and adapt_w is 1/P(k)^2
// (cudeft_fill_bucket). The bispectrum has one integral and takes (J f)^2.
//
// Three stages:
//   1. Smooth: each weight becomes the mean of itself and its neighbors.
//   2. Damp: the share eta of a cell (fraction in the code) becomes
//      ((1 - eta)/(-ln eta))^1.5.
//   3. Move the edges, so that every cell gets the same damped weight.
//
// Nothing changes if all weights are 0, or if one of them is infinite or
// NaN.
//
// Side effects: writes edge. Thread safety: any number of threads, each
// with its own edge.
//
// Parameters:
//   edge  - input and output: the edges of the axis, 0 to 1
//           [CUDEFT_GRID_NCELLS + 1]
//   cells - the weight of each cell [CUDEFT_GRID_NCELLS]
// ---------------------------------------------------------------------------
void cudeft_refine_axis(
    double edge[CUDEFT_GRID_NCELLS + 1],    // input and output
    const double cells[CUDEFT_GRID_NCELLS]  // weight of each cell
  )
{
  const int n = CUDEFT_GRID_NCELLS;

  // --- 1. SMOOTH THE WEIGHTS ---
  // The mean of a cell and its two neighbors removes much of the noise of
  // single cells. The two end cells have one neighbor, so they take the mean
  // of two. Then total is the sum of all; the form !(total > 0) also stops
  // for a NaN.
  double smooth[CUDEFT_GRID_NCELLS];
  smooth[0] = 0.5*(cells[0] + cells[1]);
  for (int i=1; i<n-1; i++) {
    smooth[i] = (cells[i - 1] + cells[i] + cells[i + 1])*(1.0/3.0);
  }
  smooth[n - 1] = 0.5*(cells[n - 2] + cells[n - 1]);

  double total = 0.0;
  for (int i=0; i<n; i++) {
    total += smooth[i];
  }
  if (!(total > 0.0)) {
    return;
  }

  // --- 2. DAMP THEM ---
  // The share eta = fraction of a cell becomes ((1 - eta)/(-ln eta))^1.5.
  // The damping compresses the range of the weights, so the grid moves only
  // part of the way, and the noise of one round cannot squeeze it into a few
  // cells.
  //
  // Example. eta = 0.5 gives 0.61, eta = 0.01 gives 0.10, and eta = 1e-10
  // gives 0.009: two cells with the ratio 5e9 end up with the ratio 68.
  // eta = 1 (all the weight in one cell) gives 1, and eta = 0 gives 0.
  // pow(x, 1.5) of math.h is x^1.5, and log the natural logarithm.
  double damped[CUDEFT_GRID_NCELLS];
  double damped_total = 0.0;
  const double inverse = 1.0/total;
  for (int i=0; i<n; i++) {
    const double fraction = smooth[i]*inverse;
    damped[i] = 0.0;
    if (fraction >= 1.0) {
      damped[i] = 1.0;
    } else if (fraction > 0.0) {
      damped[i] = pow((1.0 - fraction)/(-log(fraction)), 1.5);
    }
    damped_total += damped[i];
  }
  if (!(damped_total > 0.0)) {
    return;
  }

  // --- 3. MOVE THE EDGES TO EQUAL SHARES ---
  // A walk through the input cells, those of edge. k, an index here and not
  // a wavenumber, is the next input cell to take, and rest the weight that
  // the walk has taken but not yet given to the cells of new_edge.
  //
  // For the new edge i, the walk takes input cells until rest reaches one
  // share. The edge then lies inside the last input cell taken, k - 1:
  // rest - share of its weight lies above the edge, and the weight is taken
  // as even within the input cell.
  //
  // Example with 4 cells (the code has 64). Input edges 0, 0.25, 0.5, 0.75,
  // 1 with the damped weights 3, 1, 0, 0 give share = 1. The new edges 1, 2
  // and 3 lie at 1/3, 2/3 and 3/3 of the input cell 0: 0.083, 0.167 and
  // 0.25. The last new cell, from 0.25 to 1, gets the weight 1 of the input
  // cells 1 to 3.
  //
  // The guard. An edge moves only to a place above the new place of the
  // edge before it and below 1; otherwise it keeps its place in edge. So the
  // guard refuses a new place that is out of order, at or above 1, or NaN.
  const double share = damped_total/(double) n;
  double new_edge[CUDEFT_GRID_NCELLS + 1];
  new_edge[0] = 0.0;
  new_edge[n] = 1.0;

  int k = 0;          // the next input cell to take
  double rest = 0.0;  // weight taken but not yet given to new cells
  for (int i=1; i<n; i++) {
    while (share > rest && k < n) {
      rest += damped[k];
      k++;
    }
    const double low  = edge[k - 1];
    const double high = edge[k];
    rest -= share;
    new_edge[i] = high - (high - low)*(rest/damped[k - 1]);
  }
  // The guard. Accept the refined edges as a whole only when every interior
  // edge is strictly increasing in (0, 1) (and finite); otherwise keep the
  // existing edge array intact so rounding can never invert edge order.
  int all_valid = 1;
  for (int i=1; i<n; i++) {
    if (!(new_edge[i] > new_edge[i - 1] && new_edge[i] < 1.0)) {
      all_valid = 0;
    }
  }
  if (all_valid) {
    for (int i=1; i<n; i++) {
      edge[i] = new_edge[i];
    }
  }
}

// ============================================================================
// [SECTION] BUCKETS OF WAVENUMBERS, ROUNDS AND ERRORS
// ============================================================================

// A wavenumber with its position in the request, for qsort
typedef struct
{
  int index;    // position in the request
  double logk;  // ln k
} sort_pair;

// ---------------------------------------------------------------------------
// The comparison of qsort: smaller ln k first.
//
// qsort of stdlib.h sorts an array with a comparison function, which returns
// a negative number, 0 or a positive number for a < b, a = b and a > b.
// (x > y) - (x < y) gives -1, 0 or 1. The difference x - y would have to
// be turned into an int, and a small difference would become 0.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   a - the first sort_pair
//   b - the second sort_pair
//
// Returns:
//   -1, 0 or 1
// ---------------------------------------------------------------------------
static int compare_logk(
    const void* a,              // the first sort_pair
    const void* b               // the second sort_pair
  )
{
  const double x = ((const sort_pair*) a)->logk;
  const double y = ((const sort_pair*) b)->logk;
  return (x > y) - (x < y);
}

// ---------------------------------------------------------------------------
// Sort the wavenumbers and divide them into buckets (batch.h documents the
// arguments for the callers, with an example).
//
// Steps.
//   1. Pair each ln k with its position in the request, and sort the pairs
//      by ln k with qsort. malloc of stdlib.h reserves the memory of the
//      pairs, and free returns it at the end.
//   2. Walk through the sorted list. Wavenumber i starts a new bucket if it
//      is the first one, if the bucket is full (CUDEFT_MAX_BATCH_K), or if
//      its ln k is more than BUCKET_DLNK above the first ln k of the
//      bucket.
//   3. first[nbuckets] = nk closes the last bucket.
//
// Equal wavenumbers. qsort is not stable: equal ln k can come in any order.
// Equal ln k in one bucket get the same bits if k lies inside the rows of
// the table (add_last of batch_samples.h), so their order there does not
// matter. A full bucket (CUDEFT_MAX_BATCH_K) can put equal ln k into
// two buckets, and then their results differ by about their error. qsort of
// one C library orders a given input in the same way in every call, so the
// buckets and the bits do not change from call to call.
//
// Side effects: writes order and first. A message on stderr if there is no
// memory.
// Thread safety: any number of threads, each with its own outputs.
//
// Parameters:
//   logk  - ln k of the wavenumbers [nk]
//   nk    - number of wavenumbers, at least 1
//   order - output: the positions in logk, by size [nk]
//   first - output: the first sorted position of each bucket, and nk at the
//           end [number of buckets + 1, at most nk + 1]
//
// Returns:
//   the number of buckets, or -1 if there is no memory
// ---------------------------------------------------------------------------
int cudeft_make_buckets(
    const double* logk,         // [nk]
    const int nk,               // number of wavenumbers
    int* order,                 // output: wavenumbers by size [nk]
    int* first                  // output: first of each bucket [nk + 1]
  )
{
  sort_pair* sorted = (sort_pair*) malloc((size_t) nk*sizeof(sort_pair));
  if (NULL == sorted) {
    log_error("cudeft: no memory to sort %d wavenumbers", nk);
    return -1;
  }
  for (int i=0; i<nk; i++) {
    sorted[i].index = i;
    sorted[i].logk  = logk[i];
  }
  qsort(sorted, (size_t) nk, sizeof(sort_pair), compare_logk);

  // One iteration places the sorted wavenumber i: it joins the open bucket,
  // or opens a new one. The test reads first[nbuckets - 1] only after
  // 0 == nbuckets is false, because || stops at the first true condition.
  int nbuckets = 0;
  for (int i=0; i<nk; i++) {
    order[i] = sorted[i].index;
    if (0 == nbuckets ||
        i - first[nbuckets - 1] >= CUDEFT_MAX_BATCH_K ||
        sorted[i].logk - sorted[first[nbuckets - 1]].logk > BUCKET_DLNK) {
      first[nbuckets] = i;
      nbuckets++;
    }
  }
  first[nbuckets] = nk;
  free(sorted);
  return nbuckets;
}

// ---------------------------------------------------------------------------
// Fill a bucket with its active wavenumbers (batch.h documents the
// arguments for the callers; cudeft_bucket in structs.h explains the range
// of ln r).
//
// Steps.
//   1. Zero the bucket, so that the places after the last active k hold 0.
//   2. For each active k: ln k, k^3, k^6, P(k), and the weight of the
//      adaptation. Without measured weights, 1/P(k)^2, with the floor
//      MIN_WEIGHT_P2 for a P(k) near 0.
//   3. The range of ln r, from the smallest and the largest active ln k.
//
// Side effects: writes bucket. Thread safety: any number of threads, each
// with its own bucket.
//
// Parameters:
//   bucket     - output: the bucket
//   logk       - ln k of all wavenumbers of the bucket, active or not
//   P_k        - P(k) of the same wavenumbers [(Mpc/h)^3]
//   active     - the positions of the active wavenumbers in logk [nactive]
//   nactive    - number of active wavenumbers, 1 to CUDEFT_MAX_BATCH_K
//   adapt_w    - 1/(allowed error)^2 of the same wavenumbers as logk, or
//                NULL for 1/P(k)^2
//   log_qmin   - ln q_min
//   log_cutoff - ln lambda
// ---------------------------------------------------------------------------
void cudeft_fill_bucket(
    cudeft_bucket* bucket,      // output
    const double* logk,         // of all wavenumbers of the bucket
    const double* P_k,          // of the same wavenumbers [(Mpc/h)^3]
    const int* active,          // positions of the active ones [nactive]
    const int nactive,          // number of active wavenumbers
    const double* adapt_w,      // NULL for 1/P(k)^2
    const double log_qmin,      // ln q_min
    const double log_cutoff     // ln lambda
  )
{
  memset(bucket, 0, sizeof(*bucket));
  bucket->nk = nactive;
  double lnk_min = logk[active[0]];
  double lnk_max = lnk_min;
  // One iteration copies the active wavenumber a to the place a.
  for (int a=0; a<nactive; a++) {
    const int i     = active[a];
    const double k  = exp(logk[i]);
    const double k3 = k*k*k;
    const double P2 = P_k[i]*P_k[i];
    bucket->logk[a] = logk[i];
    bucket->k3[a]   = k3;
    bucket->k6[a]   = k3*k3;
    bucket->P_k[a]  = P_k[i];
    if (NULL != adapt_w) {
      bucket->adapt_w[a] = adapt_w[i];
    } else {
      bucket->adapt_w[a] = 1.0/((P2 > MIN_WEIGHT_P2) ? P2 : MIN_WEIGHT_P2);
    }
    lnk_min = (logk[i] < lnk_min) ? logk[i] : lnk_min;
    lnk_max = (logk[i] > lnk_max) ? logk[i] : lnk_max;
  }
  bucket->log_qmin   = log_qmin;
  bucket->log_cutoff = log_cutoff;
  bucket->lnr_lo     = log_qmin - lnk_max;
  bucket->lnr_hi     = log_cutoff - lnk_min;
  bucket->L          = bucket->lnr_hi - bucket->lnr_lo;
}

// ---------------------------------------------------------------------------
// The numbers of points of the rounds (batch.h lists the values).
//
// The tables below have one column for each kind of integral: 2 variables
// (one loop), 3 (bispectrum) and 5 (two loops). static const keeps one
// read-only copy of each table for the whole program.
//
// The largest number of points. max_points = n_calls x factor/16 points of
// a replicate, at least least_cap. Example at one loop: n_calls = 100000
// gives 400,000, below the least cap, so max_points = 1048576.
//
// The member n_calls of the result. Where the least cap applies, it is
// least_cap x 16/factor, 262,144 at one loop; else it is the n_calls of the
// argument. Only a larger n_calls raises max_points, and cudeft_warn_missed
// names this number.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   ndim    - 2, 3 or 5; any other number takes the column of 2
//   n_calls - the scale of the largest number of points
//
// Returns:
//   the numbers of points and the seed
// ---------------------------------------------------------------------------
cudeft_rounds cudeft_make_rounds(
    const int ndim,             // number of variables: 2, 3 or 5
    const int n_calls           // scales the largest number of points
  )
{
  // One column for each kind of integral, [2, 3, 5 variables]: one loop,
  // bispectrum, two loops.
  //   - nadapt: the adaptation rounds;
  //   - first_goal: the points of a replicate after the first main round;
  //   - factor: max_points = n_calls factor/16;
  //   - least_cap: the smallest max_points;
  //   - seed: the seed of the shifts of the lattice (cudeft_make_lattice).
  static const int nadapt[3] = {3, 4, 4};
  static const uint64_t first_goal[3] = {4096ULL, 8192ULL, 16384ULL};
  static const uint64_t factor[3] = {64ULL, 64ULL, 32ULL};
  static const uint64_t least_cap[3] = {1048576ULL, 2097152ULL, 65536ULL};
  static const uint64_t seed[3] = {20261224ULL, 20261225ULL, 20261224ULL};
  int i = 0;  // the column
  if (3 == ndim) {
    i = 1;
  } else if (5 == ndim) {
    i = 2;
  }

  cudeft_rounds rounds;
  rounds.nadapt     = nadapt[i];
  rounds.npoints    = NADAPT_POINTS;
  rounds.first_goal = first_goal[i];
  rounds.seed       = seed[i];
  rounds.max_points = (uint64_t) n_calls*factor[i]/CUDEFT_NREP;
  rounds.n_calls    = n_calls;
  if (rounds.max_points < least_cap[i]) {
    rounds.max_points = least_cap[i];
    rounds.n_calls    = (int) (least_cap[i]*CUDEFT_NREP/factor[i]);
  }
  return rounds;
}

// ---------------------------------------------------------------------------
// The points of a replicate after the next round (batch.h documents the
// arguments for the callers, with an example).
//
// The factor. An integral with the error 4 times its allowed error needs
// at most about 16 times the points, because its error falls about as
// fast as 1/sqrt(points) or faster. The factor 8 for a large excess
// reaches the allowed error in fewer rounds, and the factor 2 for a small
// excess does not take many more points than needed.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   done       - points of a replicate so far, at least 1
//   max_excess - the largest error/allowed error of the active integrals
//   max_points - the largest number of points of a replicate
//
// Returns:
//   done x 2, 4 or 8, at most max_points
// ---------------------------------------------------------------------------
uint64_t cudeft_next_goal(
    const uint64_t done,        // points of a replicate so far
    const double max_excess,    // largest error/allowed error
    const uint64_t max_points   // limit of the points of a replicate
  )
{
  uint64_t factor = 2ULL;
  if (max_excess > 4.0) {
    factor = 8ULL;
  } else if (max_excess > 2.0) {
    factor = 4ULL;
  }
  const uint64_t goal = done*factor;
  return (goal > max_points) ? max_points : goal;
}

// ---------------------------------------------------------------------------
// The mean and its error from the sums of the replicates (batch.h documents
// the arguments for the callers).
//
// Two passes. The first pass adds the sums for the mean. The second adds
// the squares of the differences from the mean. A single pass with
// sum(S^2) - 16 mean^2 would subtract two large numbers that nearly cancel,
// and lose the digits of the variance.
//
// Sums, not means. The mean and the error are computed from the sums S_r
// and divided by npoints only at the end: the value is mean(S_r)/N and the
// error sqrt(sum_r (S_r - mean)^2/(16 x 15))/N, with N = npoints and mean
// the mean of the S_r.
//
// Side effects: writes *value. Thread safety: any number of threads.
//
// Parameters:
//   sums    - the sum of each replicate, stride apart [CUDEFT_NREP*stride]
//   stride  - distance of two replicates in sums
//   npoints - points of each replicate, at least 1
//   value   - output: the mean
//
// Returns:
//   the error of the mean
// ---------------------------------------------------------------------------
double cudeft_replicate_error(
    const double* sums,         // sum of each replicate, stride apart
    const int stride,           // distance of two replicates
    const uint64_t npoints,     // points of each replicate
    double* value               // output: the mean
  )
{
  double mean = 0.0;
  for (int r=0; r<CUDEFT_NREP; r++) {
    mean += sums[r*stride];
  }
  mean /= (double) CUDEFT_NREP;

  double variance = 0.0;
  for (int r=0; r<CUDEFT_NREP; r++) {
    const double difference = sums[r*stride] - mean;
    variance += difference*difference;
  }
  const double npairs = (double) (CUDEFT_NREP*(CUDEFT_NREP - 1));  // 16 x 15
  *value = mean/(double) npoints;
  return sqrt(variance/npairs)/(double) npoints;
}

// ---------------------------------------------------------------------------
// The allowed error, max(epsrel |value|, epsabs) (batch.h documents the
// arguments for the callers).
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   value  - the value of the integral
//   epsrel - allowed relative error
//   epsabs - allowed absolute error, in the units of value
//
// Returns:
//   the allowed error
// ---------------------------------------------------------------------------
double cudeft_allowed_error(
    const double value,         // value of the integral
    const double epsrel,        // allowed relative error
    const double epsabs         // allowed absolute error
  )
{
  const double relative = epsrel*fabs(value);
  return (relative > epsabs) ? relative : epsabs;
}

// ---------------------------------------------------------------------------
// The weight of an integral in the adaptation, 1/max(allowed^2,
// MIN_WEIGHT_ERROR2) (batch.h documents the arguments for the callers).
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   allowed - the allowed error of the integral
//
// Returns:
//   the weight
// ---------------------------------------------------------------------------
double cudeft_adapt_weight(const double allowed)
{
  const double allowed2 = allowed*allowed;
  return 1.0/((allowed2 > MIN_WEIGHT_ERROR2) ? allowed2 : MIN_WEIGHT_ERROR2);
}

// ============================================================================
// [SECTION] SAMPLES
// ============================================================================

// ---------------------------------------------------------------------------
// Release the rows of a table. free(NULL) does nothing, so a table whose
// allocation failed halfway can be released as well.
//
// Side effects: frees table->rows and table->rows_f32; the pointers keep
// their values.
// Thread safety: one thread for each table, after every use of it.
//
// Parameters:
//   table - the table
// ---------------------------------------------------------------------------
static void table_free(spectrum_table* table)
{
  free(table->rows);
  free(table->rows_f32);
}

// ---------------------------------------------------------------------------
// Build the rows of the table for the vectors from the input spectrum
// (spectrum_table above explains the layout, with an example).
//
// Two stages:
//   1. The spacing: parts rows in each input interval, enough rows before
//      the input to reach k_min, and the last row at or past k_max and the
//      last input row.
//   2. The rows: P and the change of ln P of each row, then the 32-bit copy
//      in units of the largest P.
//
// The size. One steep interval of the input sets parts for all intervals. A
// table that would need more than MAX_TABLE_ROWS rows is refused.
//
// Side effects: allocates table->rows and table->rows_f32.
// Thread safety: any number of threads, each with its own table.
//
// Parameters:
//   table - output: the table; release it with table_free
//   spec  - the input spectrum
//   k_max - the largest momentum that a lane reads [h/Mpc]
//   k_min - the smallest loop momentum that a lane reads [h/Mpc]; smaller
//           momenta continue the first line of the table
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr if the table is too
//   large or there is no memory; the table then owns nothing
// ---------------------------------------------------------------------------
static int table_init(
    spectrum_table* table,        // output, freed with table_free
    const cudeft_spectrum* spec,  // the rows of the input
    const double k_max,           // largest momentum a lane reads [h/Mpc]
    const double k_min            // smallest loop momentum a lane reads
                                  // [h/Mpc]
  )
{
  // --- 1. THE SPACING ---
  // Each interval of the input gets parts rows, evenly spaced (rows of the
  // table, not the parts of a round).
  //
  // steepest is the largest change of ln P in one input interval. parts =
  // 1 + floor(steepest/0.1) makes the change in one row steepest/parts,
  // below MAX_SMALL_EXPONENT. before counts the rows of this table below the
  // first input row, just enough to reach k_min; it is 0 if the input starts
  // at or below k_min. last is the larger of the row that reaches k_max and
  // the last input row. fmax of math.h gives the larger of two numbers, and
  // ceil the smallest whole number at or above its argument.
  //
  // Why just enough. check_continuation of structs.c tests the first and
  // the last line of the input only over the momenta that the calculation
  // reads, a range that contains k_min and k_max of this table. A whole
  // input interval further out, a line could climb past ln P = 709, where
  // exp gives infinity.
  double steepest = 0.0;
  for (int i=0; i<=spec->max_idx; i++) {
    steepest = fmax(steepest, fabs(spec->slope[i]*spec->dk));
  }
  const double gap = fmax((spec->logk0 - log(k_min))*spec->inv_dk, 0.0);
  // The number of rows, first in doubles: a steep or very fine input can ask
  // for more rows than an int counts. gap and reach are lengths in intervals
  // of the input, below and above its first row.
  const double reach = ceil((log(k_max) - spec->logk0)*spec->inv_dk);
  const double nrows = (1.0 + steepest/MAX_SMALL_EXPONENT)
                       *(gap + fmax(reach, spec->max_idx + 1.0));
  if (!(nrows <= MAX_TABLE_ROWS)) {
    log_error("cudeft: ln P changes by up to %g between two rows of the "
              "linear spectrum, and its table would need %g rows, more than "
              "%g. Cut the table where P is negligible, or give fewer rows",
              steepest, nrows, MAX_TABLE_ROWS);
    return CUDEFT_ERROR;
  }
  const int parts = 1 + (int) (steepest/MAX_SMALL_EXPONENT);
  table->density  = parts*spec->inv_dk;
  const int before = (int) ceil(gap*parts);  // rows before the input
  table->logk0     = spec->logk0 - before/table->density;
  const double end = ceil((log(k_max) - table->logk0)*table->density);
  table->last     = (int) fmax(end, before + (spec->max_idx + 1)*parts);
  table->unit_f32 = 0.0;

  // --- 2. THE ROWS ---
  // One iteration fills row i. Row i lies in the input interval
  // (i - before)/parts, which starts at the row from = before + interval
  // parts. Its ln P is that of the straight line of the interval,
  // logp + (i - from) step, with step the change of ln P in one row.
  //
  // The rows before the input use interval 0, and the rows after it the
  // last interval, so that the first and the last line continue, as in
  // cudeft_spectrum_logp.
  const size_t n  = 2*((size_t) table->last + 1);
  table->rows     = (double*) malloc(n*sizeof(double));
  table->rows_f32 = (float*) malloc(n*sizeof(float));
  if (NULL == table->rows || NULL == table->rows_f32) {
    log_error("cudeft: no memory for a spectrum of %d rows", table->last + 1);
    table_free(table);
    return CUDEFT_ERROR;
  }
  for (int i=0; i<=table->last; i++) {
    // The first and the last interval continue outside the input.
    int interval = (i < before) ? 0 : (i - before)/parts;
    interval     = (interval > spec->max_idx) ? spec->max_idx : interval;
    const double step = spec->slope[interval]*spec->dk/parts;
    const int from    = before + interval*parts;
    table->rows[2*i]     = exp(spec->logp[interval] + (i - from)*step);
    table->rows[2*i + 1] = step;
    table->unit_f32      = fmax(table->unit_f32, table->rows[2*i]);
  }
  // The 32-bit copy needs the largest P of all rows, so it follows in a
  // second loop.
  for (int i=0; i<=table->last; i++) {
    table->rows_f32[2*i]     = (float) (table->rows[2*i]/table->unit_f32);
    table->rows_f32[2*i + 1] = (float) table->rows[2*i + 1];
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// Coordinate d of the four points i ... i + 3 of replicate r, in (0, 1), one in
// each lane.
//
// The bits. position = shift + i alpha (modulo 2^64) is the fraction in
// units of 2^-64 (cudeft_lattice in structs.h). A double has 52 bits after
// its leading 1, so the top 52 bits of position, position >> 12, become an
// integer m from 0 to 2^52 - 1 that a double holds exactly. The point is
// (m + 1/2) 2^-52, the middle of its step of 2^-52.
//
// Never 0 or 1. The half step keeps the point between 2^-53 and 1 - 2^-53,
// so 1 - u, a logarithm or the cell floor(64 u) of a point never meets an
// end of the interval.
//
// Example. position = 0xC000000000000000 stands for 3/4. Its top 52 bits
// are m = 0xC000000000000 = 3 x 2^50, and the point is 3/4 + 2^-53.
//
// The integer as a double. AVX2 has no instruction that converts a 64-bit
// integer to a double. As in log_v4d of kernel_types.h, the code writes m
// into the fraction bits of the double 2^52 (OR), which gives the double
// 2^52 + m, and subtracts 2^52. Both steps are exact.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   lattice - the lattice of the round
//   r       - the replicate, 0 ... CUDEFT_NREP - 1
//   i       - the number of the first point
//   d       - the axis, 0 ... ndim - 1
//
// Returns:
//   the coordinates, in (0, 1); lane l holds point i + l
// ---------------------------------------------------------------------------
static inline v4d lattice_points(
    const cudeft_lattice* lattice,  // the lattice of the round
    const int r,                    // replicate
    const uint64_t i,               // number of the first point
    const int d                     // axis
  )
{
  const uint64_t alpha = lattice->alpha[d];
  const uint64_t first = lattice->shift[r][d] + i*alpha;

  // simde__m256i is a vector of 256 bits that holds integers, here four
  // 64-bit ones. simde_mm256_set_epi64x puts four 64-bit integers into the
  // lanes, and its first argument goes to the last lane, 3. It takes signed
  // integers; the casts to int64_t keep the bits of the unsigned positions.
  const simde__m256i position = simde_mm256_set_epi64x(
    (int64_t) (first + 3*alpha), (int64_t) (first + 2*alpha),
    (int64_t) (first + alpha), (int64_t) first);

  // simde_mm256_srli_epi64(position, 12) is position >> 12 in each lane.
  // simde_mm256_castpd_si256 reads the bits of four doubles (here 2^52) as
  // four 64-bit integers, simde_mm256_or_si256 is the OR of all 256 bits,
  // and simde_mm256_castsi256_pd reads the bits as doubles again. The casts
  // convert nothing and cost no instruction.
  const v4d two52 = simde_mm256_set1_pd(4503599627370496.0);
  const v4d sum   = simde_mm256_castsi256_pd(simde_mm256_or_si256(
    simde_mm256_srli_epi64(position, 12), simde_mm256_castpd_si256(two52)));
  return ((sum - two52) + 0.5)*(1.0/4503599627370496.0);
}

// ---------------------------------------------------------------------------
// The variables of four points u through the importance grid of one axis
//
// The map, in one lane. s = 64 u falls in the cell c = floor(s), and its
// part s - c inside the cell maps linearly into [edge[c], edge[c+1]]. Here
// s is a local name, not an open momentum, and c is a cell, not a cosine.
//
// The Jacobian of the map is 64 (edge[c+1] - edge[c]): a narrow cell gets
// as many points as a wide one, so each of its points stands for a smaller
// volume. The clamp of c to 63 is a guard: lattice_points never gives
// u = 1, and the mirror point 1 - u of fill_one_loop is never 1 either.
//
// Example. u = 0.51 gives s = 32.64 and c = 32. With edge[32] = 0.4 and
// edge[33] = 0.41, the variable is 0.4 + 0.64 x 0.01 = 0.4064, with the
// Jacobian 64 x 0.01 = 0.64.
//
// The cell as an integer. simde_mm256_floor_pd gives floor(s) in each lane.
// simde_mm256_cvttpd_epi32 turns the four lanes into 32-bit integers,
// truncated toward zero (exact here, because c is a whole number), in a
// vector of 128 bits, and simde_mm_storeu_si128 writes them to cell[0] ...
// cell[3]. The cast (simde__m128i*) cell lets the store write the four ints
// of cell as one vector of 128 bits.
//
// The two edges of a cell are neighbors in memory. simde_mm_loadu_pd reads
// both with one load of 128 bits. simde_mm256_castpd128_pd256 makes such a
// pair the low half of a v4d, and simde_mm256_insertf128_pd(v, w, 1) puts
// the pair w into its high half. So the loads of the lanes 0 and 2 form the
// vector ab, and those of the lanes 1 and 3 the vector cd.
//
// simde_mm256_unpacklo_pd(ab, cd) and simde_mm256_unpackhi_pd(ab, cd) then
// collect the lower and the upper edges of all lanes, as in read_pairs_v4d
// of kernel_types.h. With low_l = edge[c_l] and high_l = edge[c_l + 1] the
// edges of the cell c_l of lane l:
//
//   ab = (low0, high0 | low2, high2)    cd = (low1, high1 | low3, high3)
//   unpacklo = (low0, low1 | low2, low3)
//   unpackhi = (high0, high1 | high2, high3)
//
// Side effects: writes cell and *jacobian. Thread safety: any number of
// threads.
//
// Parameters:
//   edge     - the edges of the axis [CUDEFT_GRID_NCELLS + 1]
//   u        - the coordinate of each lane, in (0, 1)
//   cell     - output: the cell c of each lane [NLANES]
//   jacobian - output: the Jacobian of the map in each lane
//
// Returns:
//   the variables, in [0, 1]
// ---------------------------------------------------------------------------
static inline v4d map_axis(
    const double edge[CUDEFT_GRID_NCELLS + 1],  // edges of the axis
    const v4d u,                                // coordinates, in (0, 1)
    int cell[NLANES],                           // output: the cells
    v4d* jacobian                               // output: the Jacobians
  )
{
  const v4d last = simde_mm256_set1_pd((double) (CUDEFT_GRID_NCELLS - 1));
  const v4d s    = u*(double) CUDEFT_GRID_NCELLS;
  const v4d c    = simde_mm256_min_pd(simde_mm256_floor_pd(s), last);
  simde_mm_storeu_si128((simde__m128i*) cell, simde_mm256_cvttpd_epi32(c));

  const v4d ab = simde_mm256_insertf128_pd(simde_mm256_castpd128_pd256(
    simde_mm_loadu_pd(edge + cell[0])), simde_mm_loadu_pd(edge + cell[2]), 1);
  const v4d cd = simde_mm256_insertf128_pd(simde_mm256_castpd128_pd256(
    simde_mm_loadu_pd(edge + cell[1])), simde_mm_loadu_pd(edge + cell[3]), 1);
  const v4d low   = simde_mm256_unpacklo_pd(ab, cd);
  const v4d width = simde_mm256_unpackhi_pd(ab, cd) - low;
  *jacobian = width*(double) CUDEFT_GRID_NCELLS;
  return madd_v4d(s - c, width, low);
}

// ---------------------------------------------------------------------------
// All ndim variables of the four points i ... i + 3 of replicate r through the
// grid, and the product of the Jacobians of the axes.
//
// Points after the last one of a block are valid points of the lattice too.
// The callers leave their lanes out of the sums.
//
// Side effects: writes x and cell. Thread safety: any number of threads.
//
// Parameters:
//   f    - the integrand: its lattice, grid and ndim
//   r    - the replicate
//   i    - the number of the first point
//   x    - output: the variables, in [0, 1] [ndim]; lane l holds point i + l
//   cell - output: the cells [ndim][NLANES]
//
// Returns:
//   the Jacobian of each point, the product over the axes
// ---------------------------------------------------------------------------
static inline v4d map_points(
    const integrand* f,                 // lattice, grid and ndim
    const int r,                        // replicate
    const uint64_t i,                   // number of the first point
    v4d x[CUDEFT_MAX_NDIM],             // output: the variables
    int cell[CUDEFT_MAX_NDIM][NLANES]   // output: the cells on each axis
  )
{
  v4d jacobian = simde_mm256_set1_pd(1.0);
  for (int d=0; d<f->ndim; d++) {
    v4d factor;  // the Jacobian of axis d
    x[d] = map_axis(f->grid->edge[d], lattice_points(f->lattice, r, i, d),
                    cell[d], &factor);
    jacobian = jacobian*factor;
  }
  return jacobian;
}

// ---------------------------------------------------------------------------
// Add the weight of a sample to its cell on each axis: the measurement of
// an adaptation round (cudeft_refine_axis).
//
// Side effects: adds to out->cells. Thread safety: any number of threads,
// each with its own out.
//
// Parameters:
//   f      - the struct integrand, for ndim (not the value f in J f)
//   cell   - the cell of the sample on each axis [ndim]
//   weight - the weight of the sample: the sum over the wavenumbers of
//            (J f)^2 adapt_w (cudeft_refine_axis), or (J f)^2 for the
//            bispectrum
//   out    - input and output: the sums of the part
// ---------------------------------------------------------------------------
static inline void add_cells(
    const integrand* f,             // for ndim
    const int cell[CUDEFT_MAX_NDIM],  // the cell on each axis
    const double weight,            // weight of the sample
    sample_sums* out                // input and output
  )
{
  for (int d=0; d<f->ndim; d++) {
    out->cells[d][cell[d]] += weight;
  }
}

// ---------------------------------------------------------------------------
// P22, P13 and quad: variables ln r and mu, each point with its mirror point
//
// The block of the samples begin ... begin + n - 1 of replicate r: their
// volumes, their kernels and the logarithms of their open momenta, for
// add_block_v4d (source/README.md, sections The power spectrum at one loop
// and Open momenta and their regions).
//
// The variables. The grid maps u_0 to x_0, and x_0 gives
// ln r = lnr_lo + L x_0. The coordinate u of axis 1 maps to the variable mu
// in [0, 1], and the mirror point 1 - u to a second value of mu. mu is not
// in general the cosine c of q with k: the branches below map it to c, and
// the closed term, which is even in c, takes c = mu. On a uniform grid the
// second value is 1 - mu; on an adapted grid it is the map of 1 - u.
//
// Both values estimate the same integral over mu. Where the integrand rises
// or falls along mu, one value of the pair lies above the mean and the
// other below, so the pair scatters less than two independent samples.
//
// The two branches. kernels_one_loop_v4d (spt_kernels.h) returns, for each
// variable mu:
//   - the branch minus (a.minus): the cosines c from 0 to min(1, 1/(2 r)),
//     where |k - q| > q, mapped onto mu in [0, 1]. Its open momentum is
//     |k - q|;
//   - the branch plus (a.plus): the loop momentum at the cosine c = -mu.
//     Its open momentum is |k + r|, with r at the cosine mu, and it is
//     longer than r for every mu in [0, 1];
//   - the closed term 6 F_3(k, r, -r) of P13, which is even in c.
// The four entries of a sample are therefore the two branches at the point
// (entries 0, 1) and at its mirror point (2, 3).
//
// The measure. With q = k r, the cosine c of q with k, and the angle around
// k integrated (2 pi),
//
//   int_q = k^3/(4 pi^2) int r^3 d(ln r) int_{-1}^{1} dc.
//
// The factors of front. front = 0.5/(2 pi^2) = 1/(4 pi^2), read as three
// factors (source/README.md, section The variables of the samples):
//   - 1/(4 pi^2), the measure above;
//   - 2, because mu in [0, 1] stands for all cosines: the closed term is
//     even in the cosine, and the two branches of the open terms cover the
//     region |k - q| > q, which counts twice;
//   - 1/2 for the mirror pair, whose sum counts twice.
// k^3 comes in add_block (bucket->k3).
//
// The volume of a sample. J = front L J_r r^3, with L J_r from the map of
// ln r. The Jacobians J_mu of the two values of mu multiply the kernels,
// because each value has its own.
//
// The names. Here r is the replicate. In stage 1 the vectors lnr1 and r1
// hold ln r and r = q/k of four samples, and J takes r^3 as r1*r1*r1. The
// array q keeps r of every sample of the block for stage 2.
//
// Side effects: writes cell and block. Thread safety: any number of
// threads, each with its own outputs.
//
// Parameters:
//   f     - the integrand: term, lattice, grid and bucket
//   r     - the replicate
//   begin - the number of the first sample
//   n     - the number of samples, 1 to LOOP_BLOCK
//   cell  - output: the cell of each sample on each axis [n][ndim]; the
//           mirror point keeps the cell of the point
//   block - output: the samples with their kernels
// ---------------------------------------------------------------------------
static void fill_one_loop(
    const integrand* f,                     // term, lattice, grid, bucket
    const int r,                            // replicate
    const uint64_t begin,                   // first sample
    const int n,                            // number of samples
    int cell[LOOP_BLOCK][CUDEFT_MAX_NDIM],  // output
    sample_block_v4d* block                 // output
  )
{
  const int is_quad  = (CUDEFT_PMM_QUAD == f->term);
  const double front = 0.5/(2.0*CUDEFT_PI*CUDEFT_PI);
  double q[LOOP_BLOCK];        // r = q/k of each sample (the name r is
                               // taken by the replicate here)
  double mu[2][LOOP_BLOCK];    // mu of the point and of the mirror point
  double J_mu[2][LOOP_BLOCK];  // their Jacobians

  // --- 1. THE VARIABLES OF EACH SAMPLE ---
  // One iteration maps the samples i ... i + 3, one in each lane: ln r and
  // its volume, and the two values of mu. LOOP_BLOCK is a multiple of
  // NLANES, so the lanes after the last sample stay inside the arrays. In
  // one lane,
  //
  //   ln r = lnr_lo + L x_0,   r = e^(ln r),   J = front L J_r r^3,
  //
  // with x_0 and J_r from the grid, and the two values of mu with their own
  // Jacobians. exp_v4d of kernel_types.h gives e^x in each lane.
  //
  // block->lnr2 gets ln r too: one loop has one momentum, and the mask of
  // add_block tests q1 >= q_min and q2 <= lambda on the same r.
  const v4d L  = simde_mm256_set1_pd(f->bucket->L);
  const v4d lo = simde_mm256_set1_pd(f->bucket->lnr_lo);
  for (int i=0; i<n; i+=NLANES) {
    const uint64_t first = begin + (uint64_t) i;
    int cells[2][NLANES];      // of ln r and of mu
    int mirror_cells[NLANES];  // not used: the weight goes to the cell of u
    v4d J_r;                   // Jacobian of the map of ln r
    v4d J_point;               // Jacobian of mu at the point
    v4d J_mirror;              // Jacobian of mu at the mirror point
    const v4d u0        = lattice_points(f->lattice, r, first, 0);
    const v4d u         = lattice_points(f->lattice, r, first, 1);
    const v4d x         = map_axis(f->grid->edge[0], u0, cells[0], &J_r);
    const v4d mu_point  = map_axis(f->grid->edge[1], u, cells[1], &J_point);
    const v4d mu_mirror = map_axis(f->grid->edge[1], 1.0 - u, mirror_cells,
                                   &J_mirror);
    const v4d lnr1 = madd_v4d(L, x, lo);
    const v4d r1   = exp_v4d(lnr1);
    const v4d J    = front*f->bucket->L*J_r*(r1*r1*r1);
    simde_mm256_storeu_pd(mu[0] + i, mu_point);
    simde_mm256_storeu_pd(mu[1] + i, mu_mirror);
    simde_mm256_storeu_pd(J_mu[0] + i, J_point);
    simde_mm256_storeu_pd(J_mu[1] + i, J_mirror);
    simde_mm256_storeu_pd(q + i, r1);
    simde_mm256_storeu_pd(block->lnr1 + i, lnr1);
    simde_mm256_storeu_pd(block->lnr2 + i, lnr1);
    simde_mm256_storeu_pd(block->J + i, J);
    for (int l=0; l<NLANES; l++) {
      cell[i + l][0] = cells[0][l];
      cell[i + l][1] = cells[1][l];
    }
  }
  // The lanes after the last sample. The kernels are computed four samples
  // at a time, so q, mu and J_mu continue to a multiple of NLANES with a
  // harmless sample: r = 1, mu = 1/2, and the Jacobians 0. block->lnr1,
  // lnr2 and J keep the next points of the lattice there. add_block reads
  // only the first n samples.
  for (int i=n; 0 != i % NLANES; i++) {
    q[i]       = 1.0;
    mu[0][i]   = 0.5;
    mu[1][i]   = 0.5;
    J_mu[0][i] = 0.0;
    J_mu[1][i] = 0.0;
  }

  // --- 2. THE KERNELS, FOUR SAMPLES AT A TIME ---
  // One iteration computes the samples i ... i + 3, one in each lane. For
  // one sample and each value m of mu (0 at the point, 1 at the mirror
  // point), the scalar calculation is
  //
  //   a = kernels_one_loop(is_quad, r, r^2, mu[m]),
  //   closed      += J_mu[m] a.closed,
  //   kernel[2m]   = J_mu[m] a.minus,    ln_s[2m]   = ln |k - r|,
  //   kernel[2m+1] = J_mu[m] a.plus,     ln_s[2m+1] = ln |k + r|.
  //
  // The lengths are in units of k.
  block->n        = n;
  block->nloops   = 1;
  block->nentries = 4;
  for (int i=0; i<n; i+=NLANES) {
    const v4d r1 = simde_mm256_loadu_pd(q + i);  // r of four samples
    v4d closed   = simde_mm256_setzero_pd();
    for (int m=0; m<2; m++) {
      const v4d J = simde_mm256_loadu_pd(J_mu[m] + i);  // J_mu, not the volume
      const one_loop_v4d a = kernels_one_loop_v4d(is_quad, r1, r1*r1,
                               simde_mm256_loadu_pd(mu[m] + i));
      closed = closed + J*a.closed;
      simde_mm256_storeu_pd(block->kernel[2*m] + i, J*a.minus);
      simde_mm256_storeu_pd(block->kernel[2*m + 1] + i, J*a.plus);
      simde_mm256_storeu_pd(block->ln_s[2*m] + i, a.ln_minus);
      simde_mm256_storeu_pd(block->ln_s[2*m + 1] + i, a.ln_plus);
    }
    simde_mm256_storeu_pd(block->closed + i, closed);
  }
}

// ---------------------------------------------------------------------------
// Which of four two-loop samples need 64 bits, because the 32-bit kernels lose
// too many digits
//
// A two-loop sample is hard if one of these holds:
//   - a momentum is far from k: r1 < MIN_R1_F32 or r2 > MAX_R2_F32;
//   - the momenta are far apart: r2 > MAX_RATIO_F32 r1;
//   - a sum of momenta nearly cancels: one of the ten squared lengths that
//     the kernels form, |k +- r1|^2, |k +- r2|^2, |r1 +- r2|^2 and
//     |k +- r1 +- r2|^2, is below MIN_SUM2_F32 max(1, r2^2).
// All lengths are in units of k, so max(1, r2^2) stands for max(k^2, q2^2).
//
// The ten lengths. pair takes the shorter of each pair of signs: |k - r1|^2
// and |k + r1|^2 are 1 + r1^2 -+ 2 A, so the shorter is 1 + r1^2 - 2 |A|.
// triple takes the shortest of the four signs of |k +- r1 +- r2|^2. |A| is the
// larger one of A and -A.
//
// The answer as bits. simde_mm256_cmp_pd(a, b, SIMDE_CMP_GT_OQ) compares
// lane by lane and gives a mask: all 64 bits of a lane 1 where a > b, and 0
// elsewhere, also where a or b is NaN (if_larger_v4d of kernel_types.h).
// simde_mm256_or_pd joins the masks, and simde_mm256_movemask_pd takes the
// highest bit of each lane: bit l of the result is 1 if the sample in lane l
// is hard. Example: hard samples in the lanes 0 and 2 give 0b0101 = 5.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   r1 - the shorter momentum of each sample, q1/k
//   r2 - the longer momentum, q2/k
//   A  - k.r1 = r1 mu1, with k of length 1
//   B  - k.r2
//   C  - r1.r2
//
// Returns:
//   a number from 0 to 15: bit l is 1 for a hard sample in lane l
// ---------------------------------------------------------------------------
static inline int which_need_64_bits(
    const v4d r1,  // q1/k, the shorter momentum
    const v4d r2,  // q2/k, the longer momentum
    const v4d A,   // k.r1
    const v4d B,   // k.r2
    const v4d C    // r1.r2
  )
{
  const v4d R1    = r1*r1;
  const v4d R2    = r2*r2;
  const v4d all   = 1.0 + R1 + R2;
  const v4d least = MIN_SUM2_F32
                    *simde_mm256_max_pd(simde_mm256_set1_pd(1.0), R2);

  // The shortest squared length of the ten
  const v4d pair_A = 1.0 + R1 - 2.0*simde_mm256_max_pd(A, -A);
  const v4d pair_B = 1.0 + R2 - 2.0*simde_mm256_max_pd(B, -B);
  const v4d pair_C = R1 + R2 - 2.0*simde_mm256_max_pd(C, -C);
  const v4d pair   = simde_mm256_min_pd(pair_A,
                                        simde_mm256_min_pd(pair_B, pair_C));
  const v4d triple = simde_mm256_min_pd(
    simde_mm256_min_pd(all - 2.0*A - 2.0*B + 2.0*C,
                       all + 2.0*A - 2.0*B - 2.0*C),
    simde_mm256_min_pd(all - 2.0*A + 2.0*B - 2.0*C,
                       all + 2.0*A + 2.0*B + 2.0*C));
  const v4d shortest = simde_mm256_min_pd(pair, triple);

  // The four conditions, as masks
  const v4d is_short  = simde_mm256_cmp_pd(simde_mm256_set1_pd(MIN_R1_F32), r1,
                                           SIMDE_CMP_GT_OQ);
  const v4d is_long   = simde_mm256_cmp_pd(r2, simde_mm256_set1_pd(MAX_R2_F32),
                                           SIMDE_CMP_GT_OQ);
  const v4d is_apart  = simde_mm256_cmp_pd(r2, MAX_RATIO_F32*r1,
                                           SIMDE_CMP_GT_OQ);
  const v4d is_cancel = simde_mm256_cmp_pd(least, shortest, SIMDE_CMP_GT_OQ);
  return simde_mm256_movemask_pd(simde_mm256_or_pd(
    simde_mm256_or_pd(is_short, is_long),
    simde_mm256_or_pd(is_apart, is_cancel)));
}

// ---------------------------------------------------------------------------
// P51, P42, P33a and P33b: variables ln r of both momenta, their cosines
// with k, and the angle phi between them around k. A sample goes to m, or in
// the mixed calculation to m_f32: those that need 64 bits go to m, and a
// correction sample goes to both, with the volumes N J in m and (1 - N) J in
// m_f32, N = CORRECTION_STEP.
//
// The variables (source/README.md, section The two-loop samples):
//   - x0 and x1 map to ln r_a and ln r_b over the range of the bucket. They
//     are sorted: r1 is the shorter momentum and r2 the longer one. The two
//     axes play the same role, so they share one grid (integrate).
//   - x2 is the cosine mu1 of r1 with k, in [0, 1].
//   - x3 maps to the cosine mu2 = 2 x3 - 1 of r2 with k, in [-1, 1].
//   - x4 maps to the angle phi = pi x4 between the planes (k, r1) and
//     (k, r2), in [0, pi].
// Then A = k.r1 = r1 mu1, B = k.r2 = r2 mu2, and
// C = r1.r2 = r1 r2 (sin1 sin2 cos phi + mu1 mu2), with sin1 and sin2 the
// sines of the two angles with k.
//
// The measure. With q_i = k r_i, d^3q1 d^3q2/(2 pi)^6 brings k^6 r1^3 r2^3
// d(ln r1) d(ln r2) and the angles. The integrand of a sample, its closed
// term and its 8 entries together, depends on the angles through mu1, mu2
// and phi only. It is even in phi, and in the joint sign of mu1 and mu2.
//
// The factors of the angles: 2 pi for the angle of q1 around k, 2 for phi
// in [0, pi], 2 for mu1 in [0, 1], and 2 (mu2 = 2 x3 - 1) and pi
// (phi = pi x4) from the variables of the cube. Together 16 pi^2, and
// 16 pi^2/(2 pi)^6 = 1/(4 pi^4).
//
// The sorted pair. Sorting puts every sample into the half r1 <= r2, and
// each point of this half comes from two points of the square (x0, x1). The
// measure above counts both.
//
// The integrand of a sample is symmetric in the two loop momenta: the
// closed terms by themselves, and the open terms because their entries put
// each momentum in each role. So the two points give the same value, and
// the measure above gives the integral over all momenta. Sorting also makes
// r1 the shorter momentum, which the regions and the choice of the
// precision use.
//
// The 0.5 of front. The code counts the half r1 <= r2 once: front has the
// factor 0.5. In return, every kernel carries twice the factor that it has
// on all momenta. The two changes cancel, 0.5 x 2 = 1, so the sum is still
// the integral over all momenta. The factor 2 of the half then sits in the
// kernel factors, next to the factors of the regions (spt_kernels.h;
// source/README.md, section The two-loop samples, Table 2):
//   - 60 = 2 x 30 for P51, and 18 = 2 x 9 for P33a;
//   - P42: 24 for each of the 4 entries, 96 in all, which is twice
//     2 x 24 = 48: the 24 of P42 (P24 in source/README.md, section The
//     power spectrum at two loops) times the 2 of the region |k - q1| > q1;
//   - P33b: 9 for each of the 4 entries, 36 in all, which is twice the
//     3 x 6 = 18 on the region where the open momentum is the longest.
//
// The precision of a sample (source/README.md, section The mixed 32-bit
// and 64-bit calculation):
//   - 64 bits only (J in m) if the mixed calculation is off or the sample
//     is hard (which_need_64_bits);
//   - 32 bits only (J in m_f32) for the other samples;
//   - both for the samples whose number is a multiple of N = 64 and that
//     are not hard: N J in m and (1 - N) J in m_f32.
// A correction sample therefore adds J f32 + N J (f64 - f32). Over the
// round, the correction samples are 1 in N, so the sum of N (f64 - f32)
// estimates the difference of all samples, and corrects the bias of the
// 32-bit sum (CORRECTION_STEP explains the bias).
//
// The range test. A sample whose q1 is below q_min at the largest k of the
// bucket, or whose q2 is above lambda at the smallest k, would count 0 at
// every k, and goes to neither list. No sample fails this test, apart from
// rounding: x lies in [0, 1], so ln r lies between lnr_lo = ln q_min -
// ln k_max and lnr_lo + L = ln lambda - ln k_min (cudeft_fill_bucket).
//
// A sample can still count 0 at one k of the bucket. The mask inside of
// add_block gives it 0 there (source/README.md, section Buckets of
// wavenumbers).
//
// Four samples at a time. The lattice points, the maps, the square roots, the
// exponentials and the cosine are computed for four samples at once, one in
// each lane: exp_v4d gives e^x, and cos_pi_v4d gives cos(pi x), in each lane
// (kernel_types.h). Then a loop over the lanes appends each sample to its
// list (append_v4d and append_v8f of batch_samples.h).
//
// The names. Here r is the replicate, and r1, r2 (with lnr1, lnr2) are the
// loop momenta in units of k.
//
// Side effects: writes cell, m and m_f32. Thread safety: any number of
// threads, each with its own outputs.
//
// Parameters:
//   f     - the integrand: lattice, grid, bucket and use_32_bits
//   r     - the replicate
//   begin - the number of the first sample
//   n     - the number of samples, 1 to LOOP_BLOCK
//   cell  - output: the cells of the samples of m [m->n][ndim]
//   m     - output: the samples in 64 bits
//   m_f32 - output: the samples in 32 bits
// ---------------------------------------------------------------------------
static void place_two_loops(
    const integrand* f,                     // lattice, grid, bucket
    const int r,                            // replicate
    const uint64_t begin,                   // first sample
    const int n,                            // number of samples
    int cell[LOOP_BLOCK][CUDEFT_MAX_NDIM],  // output: cells of m
    momenta_v4d* m,                         // output
    momenta_v8f* m_f32                      // output
  )
{
  const cudeft_bucket* bucket = f->bucket;
  const double front = 0.5/(4.0*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI);
  const double step  = (double) CORRECTION_STEP;  // N = CORRECTION_STEP
  const double J_front = front*(bucket->L*bucket->L);  // constant part of J
  const v4d L        = simde_mm256_set1_pd(bucket->L);
  const v4d lnr_lo   = simde_mm256_set1_pd(bucket->lnr_lo);
  const v4d log_qmin = simde_mm256_set1_pd(bucket->log_qmin);
  const v4d zero     = simde_mm256_setzero_pd();
  const v4d two      = simde_mm256_set1_pd(2.0);
  const v4d minus1   = simde_mm256_set1_pd(-1.0);
  m->n     = 0;
  m_f32->n = 0;

  // One iteration: the samples i ... i + 3.
  for (int i=0; i<n; i+=NLANES) {
    // --- 1. THE LOOP MOMENTA ---
    // The variables, and ln r of both momenta, sorted
    const uint64_t first = begin + (uint64_t) i;
    v4d x[CUDEFT_MAX_NDIM];
    int cells[CUDEFT_MAX_NDIM][NLANES];
    const v4d jacobian = map_points(f, r, first, x, cells);
    const v4d lnr_a    = madd_v4d(L, x[0], lnr_lo);
    const v4d lnr_b    = madd_v4d(L, x[1], lnr_lo);
    const v4d lnr1     = simde_mm256_min_pd(lnr_a, lnr_b);
    const v4d lnr2     = simde_mm256_max_pd(lnr_a, lnr_b);

    // is_out: bit l is 1 if the sample in lane l fails the range test of the
    // header, which only rounding can cause (movemask: which_need_64_bits).
    // 15 = 0b1111 means all four.
    const v4d is_low  = simde_mm256_cmp_pd(log_qmin,
      bucket->logk[bucket->nk - 1] + lnr1, SIMDE_CMP_GT_OQ);
    const v4d is_high = simde_mm256_cmp_pd(bucket->logk[0] + lnr2,
      simde_mm256_set1_pd(bucket->log_cutoff), SIMDE_CMP_GT_OQ);
    const int is_out  = simde_mm256_movemask_pd(
                          simde_mm256_or_pd(is_low, is_high));
    if (15 == is_out) {
      continue;
    }

    // The angles, the dot products and the volume J, as in the header
    const v4d mu1  = x[2];
    const v4d mu2  = madd_v4d(two, x[3], minus1);
    const v4d cphi = cos_pi_v4d(x[4]);
    const v4d sin1 = simde_mm256_sqrt_pd(
                       simde_mm256_max_pd(1.0 - mu1*mu1, zero));
    const v4d sin2 = simde_mm256_sqrt_pd(
                       simde_mm256_max_pd(1.0 - mu2*mu2, zero));
    const v4d r1   = exp_v4d(lnr1);
    const v4d r2   = exp_v4d(lnr2);
    const v4d A    = r1*mu1;
    const v4d B    = r2*mu2;
    const v4d C    = r1*r2*madd_v4d(sin1*sin2, cphi, mu1*mu2);
    const v4d J    = J_front*jacobian*(r1*r1*r1)*(r2*r2*r2);

    // --- 2. THE LISTS ---
    // is_hard: bit l is 1 if the sample in lane l needs 64 bits. Without the
    // mixed calculation, all of them do. The numbers of each lane then go to
    // arrays, one after the other.
    const int is_hard = f->use_32_bits ? which_need_64_bits(r1, r2, A, B, C)
                                       : 15;
    double J_l[NLANES];
    double lnr1_l[NLANES];
    double lnr2_l[NLANES];
    double r1_l[NLANES];
    double r2_l[NLANES];
    double A_l[NLANES];
    double B_l[NLANES];
    double C_l[NLANES];
    simde_mm256_storeu_pd(J_l, J);
    simde_mm256_storeu_pd(lnr1_l, lnr1);
    simde_mm256_storeu_pd(lnr2_l, lnr2);
    simde_mm256_storeu_pd(r1_l, r1);
    simde_mm256_storeu_pd(r2_l, r2);
    simde_mm256_storeu_pd(A_l, A);
    simde_mm256_storeu_pd(B_l, B);
    simde_mm256_storeu_pd(C_l, C);

    // One iteration: the sample i + l. The lanes after the last sample of the
    // block, and the samples that fail the range test, go to no list.
    for (int l=0; l<NLANES && i + l<n; l++) {
      if ((is_out >> l) & 1) {
        continue;
      }
      double J_64 = 0.0;  // volumes of the sample in 64 and in 32 bits
      double J_32 = J_l[l];
      if ((is_hard >> l) & 1) {
        J_64 = J_l[l];
        J_32 = 0.0;
      } else if (0 == (first + (uint64_t) l) % CORRECTION_STEP) {
        J_64 = step*J_l[l];
        J_32 = (1.0 - step)*J_l[l];
      }
      if (0.0 != J_64) {
        for (int d=0; d<f->ndim; d++) {
          cell[m->n][d] = cells[d][l];
        }
        append_v4d(m, J_64, lnr1_l[l], lnr2_l[l], r1_l[l], r2_l[l], A_l[l],
                   B_l[l], C_l[l]);
      }
      if (0.0 != J_32) {
        append_v8f(m_f32, J_32, lnr1_l[l], lnr2_l[l], r1_l[l], r2_l[l], A_l[l],
                   B_l[l], C_l[l]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The one-loop bispectrum: variables ln q, the cosine of q with k1, and the
// angle of q around k1. Four samples at a time, each with q and -q.
//
// The samples begin ... begin + n - 1 of replicate r of one triangle, added
// to out->sum[0] (source/README.md, sections The bispectrum and The
// bispectrum samples).
//
// The variables. x0 maps to ln q = lnq_lo + lnq_range x0, between ln q_min
// and ln lambda: the bispectrum uses q itself, not q/k. x1 is the cosine mu
// of q with k1, in [0, 1], and x2 maps to the angle phi = pi x2 of q around
// k1, in [0, pi].
//
// The measure. int d^3q/(2 pi)^3 = 1/(8 pi^3) int q^3 d(ln q) d mu d phi.
// The triangle lies in the x-z plane, so the integrand is even in phi:
// phi in [0, pi] gives a factor 2, and phi = pi x2 a factor pi. The open
// terms are evaluated at q and at -q, which covers the cosines from -1 to
// 1. front = lnq_range/(4 pi^2) collects these factors.
//
// The closed terms, B321b and B411, are even in q -> -q and are evaluated
// at q only, on half of the cosines. Their factors 12 and 24 are therefore
// twice the 6 of B321b and the 12 of B411 (source/README.md, section The
// bispectrum; cudeft_make_triangle, spt_kernels.h).
//
// The contribution of a sample (the local value) is J P(q) inner, with
// inner the sum of the closed terms at q and the open terms at q and at
// -q. The volume of the sample is J = jacobian front q^3, with jacobian
// the Jacobian of the importance grid (map_points).
//
// Side effects: adds to out. Thread safety: any number of threads, each
// with its own out.
//
// Parameters:
//   f        - the integrand: triangle, table, lattice, grid, lnq_lo and
//              lnq_range
//   r        - the replicate
//   begin    - the number of the first sample
//   n        - the number of samples, 1 to LOOP_BLOCK
//   do_adapt - 1 to add the square of the contribution of each sample to
//              its cells
//   out      - input and output: the sums of the part
// ---------------------------------------------------------------------------
static void add_bispectrum(
    const integrand* f,         // triangle, table, lattice, grid
    const int r,                // replicate
    const uint64_t begin,       // first sample
    const int n,                // number of samples
    const int do_adapt,         // 1 to add value^2 to the cells (value:
                                // the contribution of a sample)
    sample_sums* out            // input and output
  )
{
  // --- 1. THE TRIANGLE IN ALL FOUR LANES ---
  // simde_mm256_set1_pd puts each number of the triangle in every lane, so
  // that the four samples of a vector see the same triangle.
  const cudeft_triangle* t = f->triangle;
  const double front = f->lnq_range/(4.0*CUDEFT_PI*CUDEFT_PI);
  const spectrum_table* table = f->table;
  const v4d zero      = simde_mm256_setzero_pd();
  const v4d one       = simde_mm256_set1_pd(1.0);
  const v4d min_norm2 = simde_mm256_set1_pd(SPT_MIN_NORM2);
  const v4d k2[3]    = {             // the squared sides k_j^2
    simde_mm256_set1_pd(t->k1_2),
    simde_mm256_set1_pd(t->k2_2),
    simde_mm256_set1_pd(t->k3_2)
  };
  sides_v4d sides;
  sides.k1_2  = k2[0];
  sides.k2_2  = k2[1];
  sides.k3_2  = k2[2];
  sides.k1dk2 = simde_mm256_set1_pd(t->k1dk2);
  sides.k1dk3 = simde_mm256_set1_pd(t->k1dk3);
  sides.k2dk3 = simde_mm256_set1_pd(t->k2dk3);
  sides.P1    = simde_mm256_set1_pd(t->P1);
  sides.P2    = simde_mm256_set1_pd(t->P2);
  sides.P3    = simde_mm256_set1_pd(t->P3);
  sides.P1P2  = simde_mm256_set1_pd(t->P1P2);
  sides.P1P3  = simde_mm256_set1_pd(t->P1P3);
  sides.P2P3  = simde_mm256_set1_pd(t->P2P3);
  sides.c1    = simde_mm256_set1_pd(t->B321_c1);
  sides.c2    = simde_mm256_set1_pd(t->B321_c2);
  sides.c3    = simde_mm256_set1_pd(t->B321_c3);

  // --- 2. FOUR SAMPLES AT A TIME ---
  // One iteration computes the samples start ... start + 3, one in each
  // lane, and adds their values to out->sum[0] in the order of the lanes.
  for (int start=0; start<n; start+=NLANES) {
    // The variables of each lane. A lane after the last sample holds the next
    // point of the lattice. The loop at the end does not read it.
    v4d x[CUDEFT_MAX_NDIM];
    int cells[CUDEFT_MAX_NDIM][NLANES];
    const v4d jacobian = map_points(f, r, begin + (uint64_t) start, x, cells);
    const v4d lnq  = madd_v4d(simde_mm256_set1_pd(f->lnq_range), x[0],
                              simde_mm256_set1_pd(f->lnq_lo));
    const v4d vq   = exp_v4d(lnq);
    const v4d vmu  = x[1];
    const v4d cphi = cos_pi_v4d(x[2]);

    // The vector q of each lane, in the frame of the triangle: k1 along z,
    // the sides in the x-z plane. q has the components qx = q s cos(phi)
    // and qz = q mu, with s = sqrt(1 - mu^2) the sine of the angle of q
    // with k1 (here s is this sine, not an open momentum). Its y component
    // enters no dot product, because every side has y = 0.
    const v4d q2  = vq*vq;
    const v4d s   = simde_mm256_sqrt_pd(
      simde_mm256_max_pd(one - vmu*vmu, zero));
    const v4d qx  = vq*s*cphi;
    const v4d qz  = vq*vmu;

    // The point q: k_j.q, |k_j - q|^2, |k_j + q|^2 and their spectra. The
    // three sides sum to 0, so k3.q = -k1.q - k2.q.
    loop_point_v4d plus;
    plus.q2     = q2;
    plus.dot[0] = t->k1*qz;
    plus.dot[1] = madd_v4d(simde_mm256_set1_pd(t->k2x), qx, t->k2z*qz);
    plus.dot[2] = -plus.dot[0] - plus.dot[1];
    // One iteration handles side j. if_larger_v4d(a, b, x, y) of
    // kernel_types.h gives x in the lanes where a > b, else y; log_v4d is
    // the natural logarithm of each lane. A length p has the position
    // (ln p - logk0) density in the table, with ln p = ln(p^2)/2, and
    // linear_spectrum_v4d of batch_samples.h gives P at that position.
    for (int j=0; j<3; j++) {
      const v4d minus2 = k2[j] + q2 - 2.0*plus.dot[j];
      const v4d plus2  = k2[j] + q2 + 2.0*plus.dot[j];
      // A squared length at or below SPT_MIN_NORM2 counts as 0 in the
      // kernels (SPT(length) of spt_kernels.h sets every F_2 with this leg
      // to 0). Clamping the read at SPT_MIN_NORM2 keeps every spectrum
      // lookup inside the range verified by cudeft_check_bispec_request,
      // avoiding both reads below sqrt(SPT_MIN_NORM2) and a 1 h/Mpc read.
      const v4d a2 = if_larger_v4d(minus2, min_norm2, minus2, min_norm2);
      const v4d b2 = if_larger_v4d(plus2, min_norm2, plus2, min_norm2);
      plus.minus2[j]  = minus2;
      plus.plus2[j]   = plus2;
      plus.P_minus[j] = linear_spectrum_v4d(table,
                          (0.5*log_v4d(a2) - table->logk0)*table->density);
      plus.P_plus[j]  = linear_spectrum_v4d(table,
                          (0.5*log_v4d(b2) - table->logk0)*table->density);
    }
    // The point -q exchanges k_j - q and k_j + q, so it needs no new
    // spectrum (opposite_point_v4d of spt_kernels.h). P(q) is the same for
    // both.
    const loop_point_v4d minus = opposite_point_v4d(&plus);
    const v4d P_q = linear_spectrum_v4d(table,
      (lnq - table->logk0)*table->density);

    // The integrand: the closed terms at q, and the open terms at q and -q
    // (bispectrum_closed_v4d and bispectrum_open_v4d of spt_kernels.h).
    v4d inner = bispectrum_closed_v4d(&sides, &plus);
    inner += bispectrum_open_v4d(&sides, &plus);
    inner += bispectrum_open_v4d(&sides, &minus);

    // value = J P(q) inner = jacobian front q^3 P(q) inner for each lane,
    // then added lane by lane in a fixed order, up to the last sample of the
    // block. In an adaptation round, value^2 goes to the cells.
    double value[NLANES];
    simde_mm256_storeu_pd(value, jacobian*(front*(q2*vq)*P_q*inner));
    for (int l=0; l<NLANES && start + l<n; l++) {
      out->sum[0] += value[l];
      if (do_adapt) {
        int cell[CUDEFT_MAX_NDIM];
        for (int d=0; d<f->ndim; d++) {
          cell[d] = cells[d][l];
        }
        add_cells(f, cell, value[l]*value[l], out);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Add the samples begin ... end - 1 of replicate r to out, one block of up
// to LOOP_BLOCK samples at a time.
//
// One block, by kind of integral:
//   - bispectrum: add_bispectrum computes and adds the whole block;
//   - two loops: place_two_loops sorts the samples into the 64-bit list m
//     and the 32-bit list m_f32, fill_two_loops_v4d and _v8f compute their
//     kernels (batch_samples.h), add_block_v8f adds the 32-bit list, and
//     add_block_v4d the 64-bit one;
//   - one loop and quad: fill_one_loop, then add_block_v4d.
//
// Adaptation. With do_adapt, add_block_v4d writes the weight of each
// sample into weight: the sum over the wavenumbers of (J f)^2 adapt_w,
// with adapt_w = 1/(allowed error)^2, or 1/P(k)^2 in the first adaptation
// round. add_cells then adds it to the cells of the sample. The adaptation
// rounds use 64 bits only, so the 32-bit list is empty there and never
// needs weights.
//
// Side effects: adds to out. Thread safety: any number of threads, each
// with its own out. Each call uses about 150 KB of the stack of its thread.
//
// Parameters:
//   f        - the integrand
//   r        - the replicate
//   begin    - the number of the first sample
//   end      - one after the number of the last sample
//   do_adapt - 1 to fill out->cells
//   out      - input and output: the sums of the part
// ---------------------------------------------------------------------------
static void add_samples(
    const integrand* f,     // the integrand
    const int r,            // replicate
    const uint64_t begin,   // first sample
    const uint64_t end,     // one after the last sample
    const int do_adapt,     // 1 to fill out->cells, in 64 bits only
    sample_sums* out        // input and output
  )
{
  int cell[LOOP_BLOCK][CUDEFT_MAX_NDIM];  // the cell of each sample on each
                                          // axis
  double weight[LOOP_BLOCK];  // (J f)^2 adapt_w of each sample, summed
                              // over the wavenumbers
  sample_block_v4d block;     // the samples of the block in 64 bits
  // One iteration is one block: the samples start ... start + n - 1.
  for (uint64_t start=begin; start<end; start+=LOOP_BLOCK) {
    const uint64_t left = end - start;
    const int n         = (left < LOOP_BLOCK) ? (int) left : LOOP_BLOCK;
    if (NULL != f->triangle) {
      add_bispectrum(f, r, start, n, do_adapt, out);
      continue;
    }
    if (CUDEFT_PMM_2LOOP == f->term) {
      momenta_v4d m;
      momenta_v8f m_f32;
      place_two_loops(f, r, start, n, cell, &m, &m_f32);
      fill_two_loops_v4d(&m, &block);
      if (m_f32.n > 0) {
        sample_block_v8f block_f32;
        fill_two_loops_v8f(&m_f32, &block_f32);
        add_block_v8f(f->table, f->bucket, &block_f32, NULL, out->sum);
      }
    } else {
      fill_one_loop(f, r, start, n, cell, &block);
    }
    add_block_v4d(f->table, f->bucket, &block, do_adapt ? weight : NULL,
                  out->sum);
    // In an adaptation round, one iteration adds the weight of the 64-bit
    // sample i to its cell on every axis. cell has the order of block.
    for (int i=0; i<block.n && do_adapt; i++) {
      add_cells(f, cell[i], weight[i], out);
    }
  }
}

// ============================================================================
// [SECTION] THE INTEGRATION
// ============================================================================

// ---------------------------------------------------------------------------
// Add the samples first ... last - 1 of every replicate. The threads share the
// parts, and the parts are added in a fixed order: the result does not depend
// on the number of threads.
//
// Parts. Each replicate is divided into nparts parts of nearly equal length,
// 64 in the main rounds of two loops and 16 in the others (NPARTS_2LOOP and
// NPARTS). The numbers of the samples fix them: part p of a round of N
// points holds the samples first + floor(N p/nparts) ... first +
// floor(N (p+1)/nparts) - 1. The threads share the parts of all 16
// replicates, 1024 or 256.
//
// The next free thread. #pragma omp parallel for starts the OpenMP threads
// and divides the next loop among them. collapse(2) makes one list of all
// pairs (r, p) out of the two loops. schedule(dynamic,1) gives the next
// pair to the first thread that is free. The parts differ in cost: hard
// samples cost more, and add_block skips the table reads of a sample at the
// wavenumbers where it lies out of range and for its entries with the
// kernel 0. So a fixed division among the threads would leave some of them
// idle.
//
// No locks. Each part has its own sums, first in part on the stack of its
// thread and then at parts[r*nparts + p]. No two threads write to the same
// place, so they need no lock and no atomic operation. The threads wait for
// each other only at the end of the loop, where OpenMP joins them before
// stage 2 begins.
//
// Fixed order. After the loop, one thread adds the parts of each replicate
// in the order p = 0, 1, ..., and the cells of all parts in the order of r
// and p. The bits therefore depend neither on the number of threads nor on
// which thread took which part (source/README.md, section How the bits stay
// reproducible).
//
// Example. A round of one loop from first = 4096 to last = 16384 has 12288
// points per replicate: 16 parts of 768 samples, three blocks each. On 8
// threads, each thread takes a part, and the first one that finishes takes
// the next. On 1 thread the 256 parts run one after the other. Both add the
// same parts in the same order, so they give the same bits.
//
// Short rounds. The last main round ends at max_points and can be short:
// with n_calls = 262145 at one loop, max_points = 1048580, and a round that
// starts at 1048576 has 4 points. A round of 100 points gives parts of 6 or
// 7 samples, and a round with fewer points than parts (16, or 64 in the
// main rounds of two loops) has empty parts, which add nothing.
//
// Side effects: writes parts, sums and all. The OpenMP runtime keeps its
// threads in the process after the loop (batch.h).
// Thread safety: several threads may call it at the same time, each with
// its own arguments. It starts its own OpenMP threads: do not call it from
// inside an OpenMP parallel region, where, with the default settings of
// OpenMP, it would run on one thread.
//
// Parameters:
//   f        - the integrand: n integrals of the current round
//   first    - the number of the first new sample of each replicate
//   last     - one after the number of the last new sample
//   do_adapt - 1 in an adaptation round: fill all->cells
//   parts    - workspace: the sums of every part, CUDEFT_NREP times 16 or 64
//   sums     - output: the sum of each replicate for each integral
//              [CUDEFT_NREP][f->n]
//   all      - output: the weights of the cells, summed over all parts;
//              its sums are 0
// ---------------------------------------------------------------------------
static void add_round(
    const integrand* f,          // the integrand of the round
    const uint64_t first,        // first new sample of each replicate
    const uint64_t last,         // one after the last new sample
    const int do_adapt,          // 1 in an adaptation round
    sample_sums* parts,          // workspace, one for each part
    double* sums,                // output [CUDEFT_NREP][f->n]
    sample_sums* all             // output: sums of all replicates
  )
{
  const int is_long = (CUDEFT_PMM_2LOOP == f->term && !do_adapt);
  const int nparts  = is_long ? NPARTS_2LOOP : NPARTS;  // of a replicate

  // --- 1. THE SUMS OF EVERY PART, ON ALL THREADS ---
  // One iteration computes part p of replicate r, from zero, and stores it
  // at its own place.
  #pragma omp parallel for collapse(2) schedule(dynamic,1)
  for (int r=0; r<CUDEFT_NREP; r++) {
    for (int p=0; p<nparts; p++) {
      const uint64_t begin = first + (last - first)*(uint64_t) p/nparts;
      const uint64_t end   = first + (last - first)*(uint64_t) (p + 1)/nparts;
      sample_sums part;
      memset(&part, 0, sizeof(part));
      add_samples(f, r, begin, end, do_adapt, &part);
      parts[r*nparts + p] = part;
    }
  }

  // --- 2. THE PARTS IN A FIXED ORDER, ON ONE THREAD ---
  // One iteration of the outer loop adds the parts of replicate r into
  // its row of sums; in an adaptation round it also adds their cells to
  // all.
  memset(all, 0, sizeof(*all));
  for (int r=0; r<CUDEFT_NREP; r++) {
    double* sum = sums + r*f->n;
    for (int j=0; j<f->n; j++) {
      sum[j] = 0.0;
    }
    for (int p=0; p<nparts; p++) {
      const sample_sums* part = &parts[r*nparts + p];
      for (int j=0; j<f->n; j++) {
        sum[j] += part->sum[j];
      }
      if (do_adapt) {
        for (int d=0; d<f->ndim; d++) {
          for (int c=0; c<CUDEFT_GRID_NCELLS; c++) {
            all->cells[d][c] += part->cells[d][c];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// All integrals of f to the requested error. logk and P_k are those of a
// bucket, or NULL for the bispectrum.
//
// What it owns. The lattice, the grid and the bucket of the calculation
// live on the stack of this function, and f points to them. The sums of the
// parts of a round come from malloc, 3 KB for each part: 3 MB for two loops,
// 768 KB for the other integrals.
//
// Two stages:
//   1. The adaptation rounds move the importance grid. Their samples do not
//      enter the results.
//   2. The main rounds add samples on the lattice of round 0 until every
//      error is allowed or the points reach max_points.
//
// The layouts. sums holds the sums of one round, [CUDEFT_NREP][nactive],
// with the active integrals in their order. total holds the sums of all
// main rounds, [CUDEFT_NREP][n], with the integrals at their places in the
// bucket. result and epsabs have the places of the bucket as well.
//
// Side effects:
//   - writes result, and adds to *nmissed;
//   - allocates the sums of the parts, and frees them before it returns;
//   - sets f->use_32_bits for the main rounds;
//   - changes f->n during the rounds, and sets it back to n at the end;
//   - leaves the members grid, lattice and bucket of f pointing to locals
//     of this function, so f must not be used again without new pointers.
// Thread safety: several threads may call it at the same time, each with
// its own arguments. It starts its own OpenMP threads (add_round): do not
// call it from inside an OpenMP parallel region, where, with the default
// settings of OpenMP, it would run on one thread.
//
// Parameters:
//   f          - the integrand, with term, ndim, n and table set, and for the
//                bispectrum also triangle, lnq_lo and lnq_range
//   rounds     - the numbers of points of the rounds, and the seed
//   logk       - ln k of the bucket, increasing [f->n], or NULL for the
//                bispectrum
//   P_k        - P(k) of the bucket [(Mpc/h)^3] [f->n], or NULL
//   log_cutoff - ln lambda; not used for the bispectrum
//   epsrel     - allowed relative error
//   epsabs     - allowed absolute error of each integral, in its units
//                [f->n]
//   result     - output: the value of each integral [f->n]
//   nmissed    - input and output: grows by the number of integrals whose
//                error is above the allowed error at max_points
//                (cudeft_warn_missed)
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr if there is no
//   memory
// ---------------------------------------------------------------------------
static int integrate(
    integrand* f,                // the integrand; n changes with the rounds
    const cudeft_rounds* rounds, // the numbers of points
    const double* logk,          // [f->n]
    const double* P_k,           // [f->n]
    const double log_cutoff,     // ln lambda
    const double epsrel,         // allowed relative error
    const double* epsabs,        // [f->n]
    double* result,              // output [f->n]
    int* nmissed                 // input and output: count of the missed
  )
{
  // --- 0. THE STRUCTS OF THE CALCULATION ---
  // All integrals start active, with the value 0. The first bucket has the
  // weights 1/P(k)^2, because no allowed error is known yet.
  const int n = f->n;
  int active[CUDEFT_MAX_BATCH_K];  // places of the active integrals, in order
  double weight[CUDEFT_MAX_BATCH_K];  // 1/(allowed error)^2 of each integral
  double sums[CUDEFT_NREP*CUDEFT_MAX_BATCH_K];  // of one round
                                                // [CUDEFT_NREP][nactive]
  double total[CUDEFT_NREP*CUDEFT_MAX_BATCH_K] = {0.0};  // of all main rounds
                                                         // [CUDEFT_NREP][n]
  sample_sums all;             // the weights of the cells of a round
  cudeft_bucket bucket;        // the active wavenumbers (power spectrum)
  cudeft_grid grid;            // the importance grid, moved by stage 1
  cudeft_lattice lattice;      // the points of the current round
  // The main rounds of two loops have the most parts.
  const size_t nparts = CUDEFT_NREP*((CUDEFT_PMM_2LOOP == f->term)
                                     ? NPARTS_2LOOP : NPARTS);
  sample_sums* parts  = (sample_sums*) malloc(nparts*sizeof(sample_sums));
  if (NULL == parts) {
    log_error("cudeft: no memory for the sums of %zu parts", nparts);
    return CUDEFT_ERROR;
  }

  cudeft_make_uniform_grid(&grid);
  f->grid    = &grid;
  f->lattice = &lattice;
  f->bucket  = &bucket;
  for (int i=0; i<n; i++) {
    active[i] = i;
    result[i] = 0.0;
  }
  if (NULL != logk) {
    cudeft_fill_bucket(&bucket, logk, P_k, active, n, NULL,
                         CUDEFT_LOG_QMIN, log_cutoff);
  }

  // --- 1. ADAPT THE IMPORTANCE GRID ---
  // One iteration is one adaptation round a, on the lattice of round number
  // a + 1:
  //   - add_round measures the weight of every cell on every axis;
  //   - cudeft_refine_axis moves the edges of each axis;
  //   - power spectrum only: the values of this round give the allowed
  //     error of each integral, and with it the weight 1/(allowed error)^2
  //     of each wavenumber in the next round. The bispectrum weighs each
  //     sample by (J f)^2 (add_bispectrum).
  for (int a=0; a<rounds->nadapt; a++) {
    cudeft_make_lattice(&lattice, f->ndim, rounds->seed, (uint64_t) (a + 1));
    add_round(f, 0ULL, rounds->npoints, 1, parts, sums, &all);

    int d = 0;  // the first axis that the loop below moves
    if (CUDEFT_PMM_2LOOP == f->term) {
      // The two radial variables are alike and share one axis of the grid:
      // axis 0 gets the mean of the weights of both, and its edges move.
      // memcpy of string.h copies the bytes of one array into another: here
      // the edges of axis 0 into axis 1.
      for (int c=0; c<CUDEFT_GRID_NCELLS; c++) {
        all.cells[0][c] = 0.5*(all.cells[0][c] + all.cells[1][c]);
      }
      cudeft_refine_axis(grid.edge[0], all.cells[0]);
      memcpy(grid.edge[1], grid.edge[0], sizeof(grid.edge[0]));
      d = 2;
    }
    for (; d<f->ndim; d++) {
      cudeft_refine_axis(grid.edge[d], all.cells[d]);
    }

    if (NULL != logk) {
      for (int i=0; i<n; i++) {
        double value = 0.0;  // the value of this round
        cudeft_replicate_error(sums + i, n, rounds->npoints, &value);
        const double allowed = cudeft_allowed_error(value, epsrel, epsabs[i]);
        weight[i] = cudeft_adapt_weight(allowed);
      }
      cudeft_fill_bucket(&bucket, logk, P_k, active, n, weight,
                         CUDEFT_LOG_QMIN, log_cutoff);
    }
  }

  // --- 2. ADD SAMPLES UNTIL EVERY ERROR IS ALLOWED ---
  // 32 bits pay only if most samples do not need 64 bits.
  //
  // The mixed calculation needs lambda/k <= MAX_CUTOFF_F32 at the largest k
  // of the bucket, logk[n - 1]. The bispectrum has term 0, so the test
  // stops before it reads logk.
  //
  // One iteration of the while loop is one main round:
  //   - the bucket gets the active wavenumbers only, and f->n their number;
  //   - add_round adds the points done ... goal - 1 of every replicate;
  //   - each active integral adds the round to total, and gets its value,
  //     its error and its allowed error. It finishes if its error is
  //     allowed, unless its error and its value are both 0: then the sums
  //     of all 16 replicates are 0, in practice because no sample so far
  //     added to it, and it stays active;
  //   - the others stay in the list, in their order, and the largest
  //     error/allowed error among them sets the points of the next round.
  // The loop ends when no integral is active, or the points reach
  // max_points. An integral still active then keeps its last value, and
  // missed counts those whose error is above the allowed error.
  f->use_32_bits = (CUDEFT_PMM_2LOOP == f->term &&
                    log_cutoff - logk[n - 1] <= log(MAX_CUTOFF_F32));
  cudeft_make_lattice(&lattice, f->ndim, rounds->seed, 0ULL);
  int nactive   = n;
  uint64_t done = 0;                     // points of a replicate so far
  uint64_t goal = rounds->first_goal;    // points after the next round
  int missed    = 0;   // active integrals above their allowed error
  while (nactive > 0 && done < rounds->max_points) {
    missed = 0;
    f->n   = nactive;
    if (NULL != logk) {
      cudeft_fill_bucket(&bucket, logk, P_k, active, nactive, NULL,
                         CUDEFT_LOG_QMIN, log_cutoff);
    }
    add_round(f, done, goal, 0, parts, sums, &all);
    done = goal;

    double max_excess = 0.0;  // largest error/allowed error of the
                              // integrals that stay active
    int nnext = 0;            // number of integrals that stay active
    // One iteration is the active integral a, at the place i of the bucket:
    // its sums of this round (column a of sums) go to column i of total.
    // The integrals that stay active move to the front of active, in order.
    for (int a=0; a<nactive; a++) {
      const int i = active[a];
      for (int r=0; r<CUDEFT_NREP; r++) {
        total[r*n + i] += sums[r*nactive + a];
      }
      const double error   = cudeft_replicate_error(total + i, n, done,
                                                    &result[i]);
      const double allowed = cudeft_allowed_error(result[i], epsrel, epsabs[i]);
      if (error <= allowed && (error > 0.0 || 0.0 != result[i])) {
        continue;
      }
      missed += (error <= allowed) ? 0 : 1;
      const double excess = (allowed > 0.0) ? error/allowed
                                            : CUDEFT_NO_ERROR_EXCESS;
      max_excess    = (excess > max_excess) ? excess : max_excess;
      active[nnext] = i;
      nnext++;
    }
    nactive = nnext;
    goal    = cudeft_next_goal(done, max_excess, rounds->max_points);
  }
  *nmissed += missed;
  f->n      = n;
  free(parts);
  return CUDEFT_OK;
}

// ============================================================================
// [SECTION] THE REQUESTS
// ============================================================================

// ---------------------------------------------------------------------------
// 1 if the GPU can be used (batch.h). Without the GPU code,
// cudeft_gpu_available of batch_gpu.h returns 0.
//
// Side effects: in a build with the GPU code, the first call starts CUDA
// in the process (cudaGetDeviceCount in cudeft_gpu_available of
// cuda/cuda_batch.cu), so a copy of the process made later with fork
// cannot use the GPU (source/cuda/README.md, section Limits). Without the
// GPU code, none.
// Thread safety: any number of threads.
//
// Parameters: none
//
// Returns:
//   1 or 0
// ---------------------------------------------------------------------------
int cudeft_has_batch_gpu(void)
{
  return cudeft_gpu_available();
}

// ---------------------------------------------------------------------------
// Warn that integrals of a request are above their allowed error (batch.h).
//
// The values are still the best ones that the largest number of points
// gives, so the request does not fail. log_warn writes one line to stderr.
//
// Side effects: a line on stderr if nmissed > 0.
// Thread safety: any number of threads.
//
// Parameters:
//   nmissed - integrals of the request above their allowed error
//   n       - integrals of the request
//   ndim    - number of variables of the integrals: 2, 3 or 5
//   options - the accuracy and the number of samples
// ---------------------------------------------------------------------------
void cudeft_warn_missed(
    const int nmissed,             // integrals above their allowed error
    const int n,                   // integrals of the request
    const int ndim,                // number of variables: 2, 3 or 5
    const cudeft_options* options  // the accuracy and n_calls
  )
{
  if (nmissed > 0) {
    log_warn("cudeft: %d of %d integrals reached the largest number of "
             "samples with an error above the allowed one. Raise n_calls "
             "above %d, or allow a larger error: epsrel, or epsabs for a "
             "value near zero", nmissed, n,
             cudeft_make_rounds(ndim, options->n_calls).n_calls);
  }
}

// ---------------------------------------------------------------------------
// Refuse a device string other than those of choose_device. strcmp of
// string.h returns 0 for two equal strings.
//
// The public functions call it before anything else reads the string, so an
// unknown name fails also for an empty list and for the terms without an
// integral, which use no device.
//
// Side effects: a message on stderr for an unknown string.
// Thread safety: any number of threads.
//
// Parameters:
//   device - "auto", "cpu", "gpu" or NULL
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR for an unknown string
// ---------------------------------------------------------------------------
static int check_device(const char* device)
{
  if (NULL == device ||
      0 == strcmp(device, "auto") ||
      0 == strcmp(device, "cpu") ||
      0 == strcmp(device, "gpu")) {
    return CUDEFT_OK;
  }
  log_error("cudeft: device = '%s' is not 'auto', 'cpu' or 'gpu'", device);
  return CUDEFT_ERROR;
}

// ---------------------------------------------------------------------------
// The device of a call, from the string of the caller.
//
//   NULL or "auto"  the GPU if there is one, else the processor
//   "cpu"           the processor
//   "gpu"           the GPU; an error if there is none
//
// Side effects: writes *use_gpu; a message on stderr for an error. For any
// string but "cpu" it asks cudeft_gpu_available, which in a build with the
// GPU code starts CUDA in the process (cudeft_has_batch_gpu).
// Thread safety: any number of threads.
//
// Parameters:
//   device  - "auto", "cpu", "gpu" or NULL (check_device)
//   use_gpu - output: 1 for the GPU, 0 for the processor
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR for a missing GPU
// ---------------------------------------------------------------------------
static int choose_device(
    const char* device,            // "auto", "cpu", "gpu" or NULL
    int* use_gpu                   // output: 1 for the GPU
  )
{
  *use_gpu = 0;
  if (NULL != device && 0 == strcmp(device, "cpu")) {
    return CUDEFT_OK;
  }
  *use_gpu = cudeft_gpu_available();
  if (NULL != device && 0 == strcmp(device, "gpu") && 0 == *use_gpu) {
    log_error("cudeft: device = 'gpu', but there is no GPU, or the package "
              "was installed without CUDEFT_GPU=ON");
    return CUDEFT_ERROR;
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// All buckets of a power spectrum on the processor, one after the other.
//
// The table. One table for the vectors serves every bucket. Below, k_lo
// and k_hi are the smallest and the largest k of one bucket, with
// k_hi <= 4 k_lo (BUCKET_DLNK). The arguments k_min and k_max of
// table_init are other numbers: the ends of the table.
//   - the largest momentum. A bucket samples r up to lambda/k_lo, so at
//     k_hi the loop momenta reach 4 lambda and the open momenta
//     k_hi + 8 lambda, at most 4 (k_last + 2 lambda), with k_last the
//     largest k of the request. Those samples count 0 there, but add_block
//     still reads their spectrum.
//   - the smallest loop momentum. A bucket samples r from q_min/k_hi, so
//     at k_lo the lanes read loop momenta down to q_min/4.
//
// One bucket. The wavenumbers of bucket b are order[first[b]] ...
// order[first[b+1] - 1], in increasing k. Each gets P(k) from the straight
// lines of the input table, and the absolute error epsabs P(k) or epsabs.
// integrate computes them, and the results go back to their places in the
// request.
//
// Side effects: writes results. It allocates the table of the spectrum and
// frees it before it returns. A warning on stderr if integrals are above
// their allowed error (cudeft_warn_missed).
// Thread safety: several threads may call it at the same time, each with
// its own arguments. It starts its own OpenMP threads (add_round): do not
// call it from inside an OpenMP parallel region, where, with the default
// settings of OpenMP, it would run on one thread.
//
// Parameters:
//   request  - the request
//   options  - the accuracy and the number of samples
//   spec     - the input spectrum
//   order    - the wavenumbers by size [nk]
//   first    - the first of each bucket [nbuckets + 1]
//   nbuckets - number of buckets
//   results  - output: the term at each wavenumber [nk]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr if the table of the
//   spectrum would be too large (table_init) or there is no memory
// ---------------------------------------------------------------------------
static int pmm_buckets(
    const cudeft_pmm_request* request,  // the request
    const cudeft_options* options,      // accuracy and samples
    const cudeft_spectrum* spec,        // the input spectrum
    const int* order,                   // wavenumbers by size [nk]
    const int* first,                   // first of each bucket
    const int nbuckets,                 // number of buckets
    double* results                     // output [nk]
  )
{
  const int ndim = (CUDEFT_PMM_2LOOP == request->term) ? 5 : 2;
  cudeft_rounds rounds = cudeft_make_rounds(ndim, options->n_calls);
  if (CUDEFT_PMM_2LOOP == request->term) {
    // The correction of the mixed sum uses the points whose number is a
    // multiple of CORRECTION_STEP, and its argument needs a multiple of
    // CORRECTION_STEP points in every round. The goals of the rounds are
    // such multiples, so the cap is rounded down to one as well
    // (source/README.md, section The mixed 32-bit and 64-bit calculation).
    rounds.max_points -= rounds.max_points % CORRECTION_STEP;
  }
  // An open momentum is at most k + 2 lambda. The lanes of a vector go up to
  // 4 times further, because the wavenumbers of a bucket differ by up to 4.
  // k_last is the largest k of the request, and k_max the largest momentum
  // of the table [h/Mpc].
  const double k_last = exp(request->logk_eval[order[request->nk - 1]]);
  const double k_max  = 4.0*(k_last + 2.0*request->lambda);
  spectrum_table table;
  if (CUDEFT_OK != table_init(&table, spec, k_max, 0.25*exp(CUDEFT_LOG_QMIN))) {
    return CUDEFT_ERROR;
  }
  int status  = CUDEFT_OK;
  int nmissed = 0;  // integrals above their allowed error, of all buckets
  // One iteration is bucket b. The loop stops after an error.
  for (int b=0; b<nbuckets && CUDEFT_OK == status; b++) {
    double logk[CUDEFT_MAX_BATCH_K];    // ln k of the bucket, increasing
    double P_k[CUDEFT_MAX_BATCH_K];     // P(k) [(Mpc/h)^3]
    double epsabs[CUDEFT_MAX_BATCH_K];  // allowed absolute error of each
    double result[CUDEFT_MAX_BATCH_K];  // the term at each k of the bucket
    integrand f;
    memset(&f, 0, sizeof(f));
    f.term = request->term;
    f.ndim = ndim;
    f.n    = first[b + 1] - first[b];
    f.table = &table;
    // One iteration fills the wavenumber j of the bucket, in increasing k:
    // ln k, P(k) from the lines of the input, and its allowed absolute error.
    for (int j=0; j<f.n; j++) {
      logk[j]   = request->logk_eval[order[first[b] + j]];
      P_k[j]    = exp(cudeft_spectrum_logp(spec, logk[j]));
      epsabs[j] = options->epsabs_scale ? options->epsabs*P_k[j]
                                        : options->epsabs;
    }
    status = integrate(&f, &rounds, logk, P_k, log(request->lambda),
                       options->epsrel, epsabs, result, &nmissed);
    // Each result goes back to the position of its wavenumber in the
    // request only when integrate succeeded.
    if (CUDEFT_OK == status) {
      for (int j=0; j<f.n; j++) {
        results[order[first[b] + j]] = result[j];
      }
    }
  }
  table_free(&table);
  cudeft_warn_missed(nmissed, request->nk, ndim, options);
  return status;
}

// ---------------------------------------------------------------------------
// One term of the power spectrum at every wavenumber (batch.h documents the
// arguments for the callers).
//
// Steps.
//   1. Check the request and the device string. An empty list is done.
//   2. Choose the device. The GPU takes the whole request
//      (cudeft_gpu_pmm_batch).
//   3. On the processor: the input spectrum, the buckets, and the
//      integrals of all buckets (pmm_buckets).
//   4. Release the spectrum and the lists.
//
// status starts as CUDEFT_ERROR, and only a complete calculation sets it to
// CUDEFT_OK. Every failure on the way therefore returns an error, and
// free(NULL) makes the release safe after a failed allocation.
//
// Side effects: writes results, and messages on stderr: an error, or a
// warning if integrals miss their allowed error. It allocates the lists of
// the buckets and the input spectrum, and frees them before it returns. The
// library keeps nothing between calls, but the process keeps:
//   - the OpenMP threads of add_round, after a call on the processor;
//   - in a build with the GPU code, CUDA, which choose_device starts for a
//     list that is not empty and a device other than "cpu". After a call
//     on the GPU, GPU 0 is the current GPU of the calling thread
//     (batch_gpu.h).
// A copy of the process made later with fork can then hang, or cannot use
// the GPU (batch.h).
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no memory. It starts its own OpenMP threads
// (add_round): do not call it from inside an OpenMP parallel region, where,
// with the default settings of OpenMP, it would run on one thread.
//
// Parameters:
//   request - what to compute
//   options - the accuracy and the number of samples
//   device  - "auto", "cpu", "gpu" or NULL
//   results - output: the term at each wavenumber [(Mpc/h)^3] [nk]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
int cudeft_pmm_batch(
    const cudeft_pmm_request* request,  // what to compute
    const cudeft_options* options,      // accuracy and samples
    const char* device,                 // "auto", "cpu", "gpu" or NULL
    double* results                     // output [nk]
  )
{
  if (CUDEFT_OK != cudeft_check_pmm_request(request, options) ||
      CUDEFT_OK != check_device(device)) {
    return CUDEFT_ERROR;
  }
  if (0 == request->nk) {
    return CUDEFT_OK;
  }
  int use_gpu = 0;
  if (CUDEFT_OK != choose_device(device, &use_gpu)) {
    return CUDEFT_ERROR;
  }
  if (use_gpu) {
    return cudeft_gpu_pmm_batch(request, options, results);
  }

  int status = CUDEFT_ERROR;
  cudeft_spectrum spec;
  int* order = (int*) malloc((size_t) request->nk*sizeof(int));
  int* first = (int*) malloc(((size_t) request->nk + 1)*sizeof(int));
  if (NULL == order || NULL == first) {
    log_error("cudeft: no memory for %d wavenumbers", request->nk);
  } else if (CUDEFT_OK == cudeft_spectrum_init(&spec, request->log_klin,
                                               request->log_plin,
                                               request->nrows)) {
    const int nbuckets = cudeft_make_buckets(request->logk_eval, request->nk,
                                             order, first);
    if (nbuckets > 0) {
      status = pmm_buckets(request, options, &spec, order, first, nbuckets,
                           results);
    }
    cudeft_spectrum_free(&spec);
  }
  free(order);
  free(first);
  return status;
}

// ---------------------------------------------------------------------------
// The one-loop bispectrum of every triangle on the processor, one triangle
// after the other. Each triangle is one integral, with no bucket.
//
// The table. q runs from q_min to lambda, so an open momentum |k_i +- q| is
// at most the longest side plus lambda. The longest side is at most
// k1 + k2, so the table reaches the largest k1 + k2 of the request plus
// lambda, and starts at q_min. Where q nearly meets a side, an open momentum
// can be far shorter than q_min. Its read continues the first line of the
// table (linear_spectrum_v4d).
//
// One triangle. cudeft_make_triangle computes its fixed numbers, and the
// tree level B_tree gives the absolute error epsabs |B_tree| or epsabs.
// integrate computes the integral of 3 variables, ln q from ln q_min to
// ln lambda.
//
// Side effects: writes results. It allocates the table of the spectrum and
// frees it before it returns. A warning on stderr if integrals are above
// their allowed error (cudeft_warn_missed).
// Thread safety: several threads may call it at the same time, each with
// its own arguments. It starts its own OpenMP threads (add_round): do not
// call it from inside an OpenMP parallel region, where, with the default
// settings of OpenMP, it would run on one thread.
//
// Parameters:
//   request - the request, with the one-loop term
//   options - the accuracy and the number of samples
//   spec    - the input spectrum
//   results - output: the one-loop term of each triangle [(Mpc/h)^6]
//             [ntri]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr if the table of the
//   spectrum would be too large (table_init) or there is no memory
// ---------------------------------------------------------------------------
static int bispectrum_one_loop(
    const cudeft_bispec_request* request,  // the request
    const cudeft_options* options,         // accuracy and samples
    const cudeft_spectrum* spec,           // the input spectrum
    double* results                        // output [ntri]
  )
{
  const cudeft_rounds rounds = cudeft_make_rounds(3, options->n_calls);
  // An open momentum is at most k_i + lambda.
  double k_last = 0.0;  // the largest k1 + k2 of the request
  for (int i=0; i<request->ntri; i++) {
    k_last = fmax(k_last, exp(request->logk1_eval[i])
                          + exp(request->logk2_eval[i]));
  }
  spectrum_table table;
  if (CUDEFT_OK != table_init(&table, spec, k_last + request->lambda,
                              exp(CUDEFT_LOG_QMIN))) {
    return CUDEFT_ERROR;
  }
  int status  = CUDEFT_OK;
  int nmissed = 0;  // triangles above their allowed error
  // One iteration is triangle i. The loop stops after an error.
  for (int i=0; i<request->ntri && CUDEFT_OK == status; i++) {
    const cudeft_triangle t = cudeft_make_triangle(spec, request->logk1_eval[i],
        request->logk2_eval[i], request->k2_theta_eval[i]);
    const double tree   = cudeft_eval_bispec_tree(&t, CUDEFT_BISPEC_0LOOP);
    const double epsabs = options->epsabs_scale ? options->epsabs*fabs(tree)
                                                : options->epsabs;
    integrand f;
    memset(&f, 0, sizeof(f));
    f.ndim      = 3;
    f.n         = 1;
    f.table     = &table;
    f.triangle  = &t;
    f.lnq_lo    = CUDEFT_LOG_QMIN;
    f.lnq_range = log(request->lambda) - CUDEFT_LOG_QMIN;
    status = integrate(&f, &rounds, NULL, NULL, 0.0, options->epsrel, &epsabs,
                       &results[i], &nmissed);
  }
  table_free(&table);
  cudeft_warn_missed(nmissed, request->ntri, 3, options);
  return status;
}

// ---------------------------------------------------------------------------
// One term of the bispectrum for every triangle (batch.h documents the
// arguments for the callers).
//
// Steps.
//   1. Check the request and the device string. An empty list is done.
//   2. The one-loop term only: choose the device. The GPU takes the whole
//      request (cudeft_gpu_bispec_1loop_batch). The other terms need no
//      integral, so they always run here, on the processor.
//   3. On the processor: the input spectrum, then the integral of each
//      triangle (bispectrum_one_loop), or for the other terms the tree
//      level or a counterterm shape of each triangle (cudeft_make_triangle,
//      cudeft_eval_bispec_tree).
//   4. Release the spectrum.
//
// Side effects: writes results, and messages on stderr as cudeft_pmm_batch.
// The library keeps nothing between calls. The one-loop term leaves the
// same state in the process as cudeft_pmm_batch: the OpenMP threads after a
// call on the processor, and in a build with the GPU code CUDA, with GPU 0
// as the current GPU of the calling thread after a call on the GPU. The
// terms without an integral start neither.
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no memory. On the processor the one-loop
// term starts its own OpenMP threads (add_round): do not call it from
// inside an OpenMP parallel region, where, with the default settings of
// OpenMP, it would run on one thread.
//
// Parameters:
//   request - what to compute
//   options - the accuracy and the number of samples
//   device  - "auto", "cpu", "gpu" or NULL; used for the one-loop term only
//   results - output: the term of each triangle [(Mpc/h)^6; (Mpc/h)^4
//             for the counterterm shapes] [ntri]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
int cudeft_bispec_batch(
    const cudeft_bispec_request* request,  // what to compute
    const cudeft_options* options,         // accuracy and samples
    const char* device,                    // "auto", "cpu", "gpu" or NULL
    double* results                        // output [ntri]
  )
{
  if (CUDEFT_OK != cudeft_check_bispec_request(request, options) ||
      CUDEFT_OK != check_device(device)) {
    return CUDEFT_ERROR;
  }
  if (0 == request->ntri) {
    return CUDEFT_OK;
  }
  int use_gpu = 0;  // the terms without an integral use no GPU
  if (CUDEFT_BISPEC_1LOOP == request->term &&
      CUDEFT_OK != choose_device(device, &use_gpu)) {
    return CUDEFT_ERROR;
  }
  if (use_gpu) {
    return cudeft_gpu_bispec_1loop_batch(request, options, results);
  }

  cudeft_spectrum spec;
  if (CUDEFT_OK != cudeft_spectrum_init(&spec, request->log_klin,
                                        request->log_plin, request->nrows)) {
    return CUDEFT_ERROR;
  }
  int status = CUDEFT_OK;
  if (CUDEFT_BISPEC_1LOOP == request->term) {
    status = bispectrum_one_loop(request, options, &spec, results);
  } else {
    // One iteration is triangle i: its tree level or counterterm shape,
    // with no samples.
    for (int i=0; i<request->ntri; i++) {
      const cudeft_triangle t = cudeft_make_triangle(&spec,
        request->logk1_eval[i], request->logk2_eval[i],
        request->k2_theta_eval[i]);
      results[i] = cudeft_eval_bispec_tree(&t, request->term);
    }
  }
  cudeft_spectrum_free(&spec);
  return status;
}
