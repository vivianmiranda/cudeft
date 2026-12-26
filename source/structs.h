// ---------------------------------------------------------------------------
// structs.h: the structs and constants of the engine, in plain C99
//
// How to read this file. Start here when you read the C code. The structs
// below carry the request, the settings and the intermediate results from
// one function to the next. Each member has its meaning, its unit and the
// shape of its array.
//
// source/README.md derives the equations that the structs serve. Its
// section The path of one call follows a call through the functions, and
// its section The words of the code (Table 5) has the words of the block
// Words below.
//
// The structs follow the calculation of batch.c:
//
//   cudeft_pmm_request     what to compute for the power spectrum
//   cudeft_bispec_request  what to compute for the bispectrum
//   cudeft_options         how accurately, and with how many samples
//   cudeft_spectrum        the linear spectrum of the request, as a table
//   cudeft_triangle        the fixed numbers of one triangle
//   cudeft_lattice         the points of the samples
//   cudeft_grid            where the samples are dense
//   cudeft_bucket          the wavenumbers that share their samples
//   cudeft_rounds          how many samples, round by round
//
// The GPU code uses the same structs, and cuda/structs_cuda.h adds its own.
// batch.c (spectrum_table, integrand, sample_sums, sort_pair) and
// batch_samples.h (momenta, sample_block) define the structs that only the
// processor uses.
//
// No global state. Every function receives the structs that it needs as
// arguments. The library has no global variables, apart from constant
// tables and the settings of log.c. Two calculations can therefore run in
// one process, and a result never depends on the calls before it.
//
// Threads. Several threads of the caller may call the public functions at
// the same time. OpenMP, a standard of compiler directives (#pragma omp) and
// a run-time library, divides a loop among threads of its own. The
// functions that start OpenMP threads (add_round of batch.c and the
// functions above it) must not be called from inside an OpenMP parallel
// region, where they would run on one thread (batch.h).
//
// Symbols.
//   k          a wavenumber of a result: the argument of a loop term P(k),
//              or one side k1, k2, k3 of a triangle of the bispectrum
//   q, q1, q2  the loop momenta, over which the loop integrals run
//   r, r1, r2  the loop momenta in units of k: r = q/k. At two loops r1 is
//              the shorter one and r2 the longer one.
//   mu         the cosine of the angle between a loop momentum and k (for
//              the bispectrum, between q and k1). At one loop, mu in [0, 1]
//              is the variable that the two branches map to the cosine.
//   phi        at two loops, the angle between the planes (k, q1) and
//              (k, q2); for the bispectrum, the angle of q around k1,
//              measured from the plane of the triangle
//   s          an open momentum (see the words below), such as s = k - q
//   u          the coordinate of a lattice point on one axis, in (0, 1)
//              (the 32-bit u of the GPU can round to 1: map_point_float)
//   x          the variable of a sample: u after the importance grid
//              (source/README.md, section The variables of the samples)
//   P(q)       the linear power spectrum of the request at q
//   lambda     the cutoff: every loop momentum is shorter
//   F_n, G_n   the kernels of order n of perturbation theory, for the
//              density and for the divergence of the velocity
//
// Two kinds of local variables have the name u but are not the lattice
// coordinate. One is the change of ln P from a row of a table, the exponent
// of exp_small or of the polynomial of exp where the code reads the
// spectrum (kernel_types.h, batch_samples.h, batch.c, cuda/cuda_batch.cu,
// cuda/structs_cuda.h). The other is the open momentum of P33b in
// entry_P33 (spt_kernels.h). Their comments say so.
//
// Words. All C files use these words with one meaning each.
//
//   term         one quantity that a call computes, such as "1" (P22 + P13)
//                of the power spectrum (CUDEFT_PMM_* and CUDEFT_BISPEC_*).
//                Each integral of such a sum, such as P22 or B411, is also
//                a term, closed or open (the two words below).
//   replicate    one of CUDEFT_NREP copies of the lattice, each moved by its
//                own random shift. Each replicate gives its own estimate of
//                every integral, and the scatter of the estimates is the
//                error.
//   point        a number i of the lattice. Point i gives CUDEFT_NREP
//                samples, one in each replicate. The numbers of points in
//                cudeft_rounds count the points of one replicate.
//   sample       point i of one replicate, mapped through the importance
//                grid: one choice of the integration variables
//   round        the points that the code adds before it checks the errors
//                again. A main round continues the lattice where the last
//                one ended; each adaptation round uses its own shifts
//                (cudeft_rounds).
//   part         one of the fixed pieces of the points of a replicate in
//                one round: 64 in the main rounds of two loops, else 16
//                (add_round in batch.c)
//   bucket       up to CUDEFT_MAX_BATCH_K wavenumbers that share every
//                sample (cudeft_bucket)
//   closed pair  two loop momenta q and -q inside one kernel, such as
//                F_3(k, q, -q) of P13. A term whose loop momenta all enter
//                as closed pairs is a closed term: P13, P51, P33a, B321b and
//                B411. The code computes it at every sample, with no region.
//   open         an open momentum connects two kernels and brings its own
//                linear spectrum, such as s = k - q of P22. It is neither a
//                loop momentum nor an external wavenumber: P(k) of P13 and
//                P1 P2 of B411 are spectra of external wavenumbers. A term
//                with an open momentum is an open term, even if it has a
//                closed pair too: P22, quad, P42 (closed pair q2, -q2 in
//                F_4, open momentum k - q1), P33b, B222 and B321a.
//                The code computes each open term only in a region: where
//                the open momentum is longer than its loop momentum (P22
//                and quad, P42, B321a) or the longest of the three momenta
//                (P33b). It multiplies the term by the number of regions
//                that the symmetry of the integrand maps onto it. B222 uses
//                three images instead (source/README.md, sections Open
//                momenta and their regions and The images of B222).
//   branch       at one loop, one of the two maps "plus" and "minus" of the
//                cosine that together cover the region of an open term
//                (kernels_one_loop in spt_kernels.h)
//   mirror point at one loop, the point 1 - u of the lattice coordinate u
//                on the axis of the cosine (fill_one_loop in batch.c)
//   entry        one open momentum s_e of a sample, with the factor of its
//                spectrum P(s_e). A sample has 4 entries at one loop (the
//                two branches of the point and of its mirror point) and 8 at
//                two loops (batch_samples.h).
//   group        a sum of momenta, with its squared length and its kernels F
//                and G (spt_kernels.h)
//   split        a way to divide a group into two smaller groups. The
//                kernels of a group are a sum over its splits.
//   lane         one of the numbers that a vector holds side by side: a v4d
//                holds 4 doubles, a v8f 8 floats (kernel_types.h)
//   block        LOOP_BLOCK = 256 samples that the processor computes
//                together (batch.c, batch_samples.h)
//   hard sample  a sample whose kernels lose too many digits in 32 bits, so
//                that it needs 64 bits: at two loops on the processor
//                (which_need_64_bits in batch.c), at two loops and for the
//                bispectrum on the GPU (is_hard and bispectrum_value_float
//                in cuda/cuda_batch.cu)
//   active       an integral whose error is still above its allowed error,
//                or that no sample has reached yet: on the processor, its
//                value and error are both 0 (integrate in batch.c); on the
//                GPU, for the power spectrum, its error is 0 and no sample
//                of replicate 0 was nonzero in the round (finish_round in
//                cuda/cuda_batch.cu). The GPU bispectrum has no such test.
//
// The GPU files (cuda/) use two of these words, lane and block, and also the
// word grid, in their GPU sense. A GPU thread is one of the many copies of a
// GPU function that run at the same time, and a warp is a group of 32 GPU
// threads that run each instruction together.
//
// Then a lane is one thread of a warp, numbered 0 ... 31; a block is a group
// of threads, 128 in this code (THREADS_PER_BLOCK); and grid also names all
// blocks of one launch, besides the importance grid (cuda/cuda_batch.cu,
// section CUDA FOR A READER WHO HAS NEVER USED IT).
//
// Units.
//   - wavenumbers, loop momenta and the cutoff: h/Mpc. A logarithm such as
//     ln k is the natural logarithm of the number in these units;
//   - P(k) of the table and the power spectra of the results: (Mpc/h)^3;
//   - the bispectra of the results: (Mpc/h)^6;
//   - angles: radians.
//
// Array shapes. A shape is written as [n1][n2], with the last index the
// fastest one in memory, as in C. Element [i][j] of an array [n1][n2] that is
// stored in one block is at the position i*n2 + j.
// ---------------------------------------------------------------------------
#ifndef CUDEFT_STRUCTS_H
#define CUDEFT_STRUCTS_H

#include <stdint.h>

// C and C++. interface.cpp, loops_wrapper.cpp and cuda/cuda_batch.cu are C++
// files that include this header. extern "C" tells the C++ compiler that the
// functions below have plain C names, so that the linker finds the functions
// of structs.c. batch.h and batch_gpu.h do the same for theirs.
#ifdef __cplusplus
extern "C" {
#endif

// Status codes of every function that can fail. A function that returns
// CUDEFT_ERROR has written the reason with log_error (log.c) to stderr.
// loops_wrapper.cpp turns CUDEFT_ERROR into a Python ValueError.
#define CUDEFT_OK    0  // the function did its work
#define CUDEFT_ERROR 1  // the function refused, and log_error wrote why

// pi to 21 digits. C99 does not define M_PI (POSIX does), so the engine has
// its own constant.
#define CUDEFT_PI       3.14159265358979323846  // pi

// ln q_min, with q_min = 1e-4 h/Mpc the smallest loop momentum.
//
// Why a smallest momentum. A loop momentum q enters with the volume
// q^3 d(ln q), and the linear spectrum P(q) falls towards q = 0 as well, so
// the momenta below q_min add almost nothing. Every range of loop momenta
// starts there. At each k of a bucket, the mask inside of add_block drops a
// sample with ln r < ln q_min - ln k, and cudeft_fill_bucket starts the
// range of ln r at ln q_min - ln k_max. The bispectrum has ln q >= ln q_min.
// The cutoff must be larger (MIN_LAMBDA in structs.c).
//
// A table that starts above q_min. Then ln P continues as the straight line
// of the first interval (cudeft_spectrum_logp).
#define CUDEFT_LOG_QMIN (-9.21034037197618273607)  // ln of the smallest loop
                                                   // momentum, 1e-4 h/Mpc

// Replicates: copies of the lattice, each moved by its own random shift
// (cudeft_make_lattice). The scatter of their 16 estimates gives the error
// of the result (cudeft_replicate_error).
//
// The error has an uncertainty of its own. For estimates with a normal
// distribution, a standard deviation from R numbers scatters by about
// 1/sqrt(2 (R - 1)) of its value: 18% for R = 16.
#define CUDEFT_NREP        16  // randomly shifted copies of the lattice

// Cells of the importance grid on each axis (cudeft_grid). map_axis in
// batch.c multiplies a coordinate u of the unit interval by this number, and
// the integer part of 64 u is the cell, 0 ... 63.
#define CUDEFT_GRID_NCELLS 64  // cells of the importance grid on each axis

// The largest number of wavenumbers in one bucket (cudeft_make_buckets).
//
// Fixed arrays. The arrays of a bucket (cudeft_bucket) and the sums of one
// part of a round (sample_sums in batch.c) have this length, so their size
// is known when the code is compiled. A bucket lives on the stack of the
// calling thread (and on the GPU also in GPU memory). The sums of a part
// start on the stack of an OpenMP thread, and go to a workspace that
// integrate of batch.c allocates.
//
// Whole vectors. add_block (batch_samples.h) reads the wavenumbers 8 at a
// time in 32 bits, so the length is a multiple of 8. The places after the
// last wavenumber hold zeros (cudeft_bucket explains when add_block reads
// them). On the GPU, add_block of cuda/cuda_batch.cu gives each wavenumber
// one thread of a block, so the length must stay at most
// THREADS_PER_BLOCK = 128.
#define CUDEFT_MAX_BATCH_K 64  // largest number of wavenumbers in one bucket

// The largest number of integration variables: 2 at one loop, 3 for the
// bispectrum and 5 at two loops (source/README.md, sections The variables of
// the samples, The two-loop samples and The bispectrum samples).
#define CUDEFT_MAX_NDIM    5   // largest number of integration variables

// The ratio error/allowed error that an active integral counts with if no
// error is allowed. The allowed error max(epsrel |value|, epsabs) is 0 if
// the value is 0 so far and the absolute tolerance is 0. Any number above 4
// makes cudeft_next_goal multiply the points by 8, its largest factor.
// batch.c and the GPU code share it.
#define CUDEFT_NO_ERROR_EXCESS 8.0  // error/allowed error if none is allowed

// Terms of the power spectrum. python/cudeft/__init__.py uses the numbers.
// P51 and P42 are called P15 and P24 in the literature: the digits are the
// orders of the two kernels (source/README.md, sections The power spectrum
// at one loop and The power spectrum at two loops).
#define CUDEFT_PMM_1LOOP 1     // P22 + P13
#define CUDEFT_PMM_2LOOP 2     // P51 + P42 + P33a + P33b
#define CUDEFT_PMM_QUAD  3     // P22 with one F_2 replaced by 1

// Terms of the bispectrum. python/cudeft/__init__.py uses the numbers.
// Only the one-loop term is an integral: B222 + B321a + B321b + B411
// (source/README.md, section The bispectrum). The other terms are algebraic
// shapes of the triangle (cudeft_eval_bispec_tree):
//   - 0LOOP: the tree level, 2 [F_2(k1, k2) P1 P2 + 2 permutations];
//   - SOUNDSPEED: (k1^2 + k2^2 + k3^2) times half the tree level;
//   - QUAD1, QUAD2, QUAD3: the tree level with F_2 of each pair of sides
//     replaced by a shape that is quadratic in the sides (quad2_shape and
//     quad3_shape in structs.c).
#define CUDEFT_BISPEC_0LOOP      0  // tree level B_tree [(Mpc/h)^6]
#define CUDEFT_BISPEC_1LOOP      1  // B222 + B321a + B321b + B411, an integral
#define CUDEFT_BISPEC_SOUNDSPEED 2  // (k1^2 + k2^2 + k3^2) B_tree/2
#define CUDEFT_BISPEC_QUAD1      3  // shape |k_i + k_j|^2 of each pair
#define CUDEFT_BISPEC_QUAD2      4  // shape quad2_shape of each pair
#define CUDEFT_BISPEC_QUAD3      5  // shape quad3_shape of each pair

// ---------------------------------------------------------------------------
// The power spectrum: one term at every wavenumber of a list.
//
// The linear spectrum. The table holds ln P at nrows values of ln k, evenly
// spaced and increasing. Between the rows, ln P is a straight line in ln k,
// and outside the table the first and the last line continue
// (cudeft_spectrum_logp). The code takes the spacing from the first and the
// last row, and refuses a table whose other rows do not have it.
//
// The cutoff. Every loop momentum q is at most lambda. The open momenta,
// such as k - q, are not cut.
//
// The wavenumbers. logk_eval may come in any order, and values may repeat.
// The result i of cudeft_pmm_batch belongs to logk_eval[i].
//
// Ownership. The arrays belong to the caller, and the functions only read
// them. loops_wrapper.cpp points them to the arrays that hold the input from
// Python.
//
// Checks. cudeft_check_pmm_request refuses, among others, an unknown term,
// nk < 0, a NULL logk_eval for a list that is not empty (nk > 0), a NULL
// table (log_klin or log_plin), nrows < 2 and lambda <= 1e-4 h/Mpc. The
// block of the checks below lists all of them.
// ---------------------------------------------------------------------------
typedef struct
{
  int term;                 // CUDEFT_PMM_*
  double lambda;            // cutoff of the loop momenta [h/Mpc]
  int nrows;                // rows of the linear spectrum, at least 2
  const double* log_klin;   // ln k, evenly spaced and increasing [nrows]
  const double* log_plin;   // ln P(k), P in (Mpc/h)^3 [nrows]
  int nk;                   // number of wavenumbers, 0 or more
  const double* logk_eval;  // ln k of the results, in any order [nk]
} cudeft_pmm_request;

// ---------------------------------------------------------------------------
// The bispectrum: one term for every triangle of a list.
//
// The triangles. Triangle i has the side k1 = exp(logk1_eval[i]) along the
// z axis, and the side k2 = exp(logk2_eval[i]) at the angle
// k2_theta_eval[i] from k1, in the x-z plane. The third side closes the
// triangle: k3 = -k1 - k2 (cudeft_triangle). The angle 0 gives the longest
// third side, k3 = k1 + k2, and the angle pi the shortest one, |k1 - k2|.
//
// The linear spectrum, the cutoff and the ownership are those of
// cudeft_pmm_request. The result i of cudeft_bispec_batch belongs to
// triangle i.
//
// Checks. cudeft_check_bispec_request refuses, among others, an unknown
// term, ntri < 0, a NULL array of the triangles for a list that is not
// empty (ntri > 0), a NULL table (log_klin or log_plin), nrows < 2 and
// lambda <= 1e-4 h/Mpc. The block of the checks below lists all of them.
// ---------------------------------------------------------------------------
typedef struct
{
  int term;                     // CUDEFT_BISPEC_*
  double lambda;                // cutoff of the loop momentum [h/Mpc]
  int nrows;                    // rows of the linear spectrum, at least 2
  const double* log_klin;       // ln k, evenly spaced and increasing [nrows]
  const double* log_plin;       // ln P(k), P in (Mpc/h)^3 [nrows]
  int ntri;                     // number of triangles, 0 or more
  const double* logk1_eval;     // ln k1 [ntri]
  const double* logk2_eval;     // ln k2 [ntri]
  const double* k2_theta_eval;  // angle between k1 and k2 [rad] [ntri]
} cudeft_bispec_request;

// ---------------------------------------------------------------------------
// The accuracy, and the number of samples.
//
// When an integral is finished. Its error must be at most
//
//   allowed = max(epsrel |value|, epsabs'),
//
// with epsabs' = epsabs P(k) for the power spectrum, or epsabs |B_tree| for
// the bispectrum, if epsabs_scale is not 0, and epsabs' = epsabs if it is 0
// (cudeft_allowed_error; source/README.md, section Replicates and errors).
// B_tree is the tree-level bispectrum of the triangle.
//
// The number of samples. n_calls sets the largest number of points of a
// replicate, max(n_calls f/16, c) (cudeft_make_rounds), with
//   - f = 64 and c = 1,048,576 at one loop;
//   - f = 64 and c = 2,097,152 for the bispectrum;
//   - f = 32 and c = 65,536 at two loops.
// The least cap c is large: n_calls raises the limit only above 262,144 at
// one loop, 524,288 for the bispectrum and 32,768 at two loops.
//
// An integral that has not reached its allowed error at this limit returns
// the value that it has. One line on stderr then counts such integrals of
// the request (cudeft_warn_missed of batch.h).
//
// Checks. cudeft_check_pmm_request and cudeft_check_bispec_request refuse a
// tolerance that is negative or not a number, epsrel and epsabs both 0, and
// n_calls < 1. The terms of the bispectrum without an integral ignore the
// options.
// ---------------------------------------------------------------------------
typedef struct
{
  double epsrel;     // allowed relative error
  double epsabs;     // allowed absolute error [(Mpc/h)^3 or (Mpc/h)^6], or
                     // in units of P(k) or |B_tree| (epsabs_scale)
  int epsabs_scale;  // 1: epsabs is in units of P(k) or |B_tree|; 0:
                     // absolute; any other number counts as 1
  int n_calls;       // scale of the largest number of samples, see
                     // cudeft_make_rounds
} cudeft_options;

// ---------------------------------------------------------------------------
// The linear spectrum of a request: the rows of the input table, with the
// slope of each interval (source/README.md, section The linear spectrum as
// a table).
//
// Straight lines in ln P. Between the rows i and i+1,
//
//   ln P(k) = logp[i] + (ln k - ln k_i) slope[i],   ln k_i = logk0 + i dk.
//
// A k outside the table continues the first or the last line.
// cudeft_spectrum_logp evaluates the line.
//
// No search. The rows are evenly spaced, so the interval of ln k is
// floor((ln k - logk0)/dk), clamped to 0 ... max_idx.
//
// Example. Rows at ln k = -9, -8, ..., 2 give nrows = 12, logk0 = -9, dk = 1
// and max_idx = 10. ln k = -3.4 falls in the interval floor(5.6) = 5,
// between the rows at ln k = -4 and -3.
//
// The last row. It starts no interval, and slope[nrows - 1] repeats the
// slope of the interval before it, so that every row has a slope.
//
// Owns logp, p_val and slope: cudeft_spectrum_init allocates them, and
// cudeft_spectrum_free releases them. The GPU code copies p_val and slope
// into its 64-bit rows, and logp and slope into its 32-bit rows
// (make_spectrum_rows in cuda/cuda_batch.cu).
// ---------------------------------------------------------------------------
typedef struct
{
  double* logp;   // ln P of each row, P in (Mpc/h)^3 [nrows]
  double* p_val;  // P of each row [(Mpc/h)^3] [nrows]
  double* slope;  // d ln P/d ln k from each row to the next [nrows]
  double logk0;   // ln k of the first row
  double dk;      // spacing of the rows in ln k
  double inv_dk;  // 1/dk
  int max_idx;    // the last interval, nrows - 2
} cudeft_spectrum;

// ---------------------------------------------------------------------------
// The fixed numbers of one triangle of the bispectrum, which
// cudeft_make_triangle computes once: the sides, their dot products, the
// linear spectra of the sides, and the tree-level kernels (source/README.md,
// section The bispectrum).
//
// Coordinates. k1 points along z, and k2 lies in the x-z plane at the angle
// k2_theta from k1. k3 = -k1 - k2 closes the triangle, so its y component is
// 0 as well:
//
//   k1 = (0, 0, k1),   k2 = (k2x, 0, k2z),   k3 = (-k2x, 0, -k2z - k1).
//
// Example. k1 = k2 = 0.1 h/Mpc at the angle 2 pi/3 give the equilateral
// triangle: k2x = 0.0866, k2z = -0.05, k3x = -0.0866, k3z = -0.05, and
// k3 = 0.1 h/Mpc.
//
// The factors B321_c. The one-loop term B321b closes a pair q, -q on one
// side k_i: F_3(k_i, q, -q) P(q), times the tree-level factor
// 6 F_2(k_i, k_j) P_i P_j of side i with each other side j. Side 1 collects
// its two pairs:
//
//   B321_c1 = 12 P1 [F_2(k1, k2) P2 + F_2(k1, k3) P3],
//
// and B321_c2, B321_c3 follow by exchanging the sides. 12 is twice the 6
// of B321b in source/README.md, section The bispectrum. The samples cover
// only the cosines mu in [0, 1] of q with k1; the open terms take the other
// half at -q, and the closed terms, which are the same at q and at -q, are
// evaluated once with twice their factor (add_bispectrum in batch.c).
// ---------------------------------------------------------------------------
typedef struct
{
  double k1;       // side k1 [h/Mpc], along z
  double k2;       // side k2 [h/Mpc]
  double k3;       // side k3 = |k1 + k2| [h/Mpc]
  double k1_2;     // k1^2 [(h/Mpc)^2]
  double k2_2;     // k2^2 [(h/Mpc)^2]
  double k3_2;     // k3^2 [(h/Mpc)^2]
  double k2x;      // x component of k2 [h/Mpc]
  double k2z;      // z component of k2 [h/Mpc]
  double k3x;      // x component of k3, -k2x [h/Mpc]
  double k3z;      // z component of k3, -k2z - k1 [h/Mpc]
  double k1dk2;    // k1.k2 [(h/Mpc)^2]
  double k1dk3;    // k1.k3 [(h/Mpc)^2]
  double k2dk3;    // k2.k3 [(h/Mpc)^2]
  double P1;       // P(k1) [(Mpc/h)^3]
  double P2;       // P(k2) [(Mpc/h)^3]
  double P3;       // P(k3) [(Mpc/h)^3]
  double P1P2;     // P(k1) P(k2) [(Mpc/h)^6]
  double P1P3;     // P(k1) P(k3) [(Mpc/h)^6]
  double P2P3;     // P(k2) P(k3) [(Mpc/h)^6]
  double F2_12;    // F_2(k1, k2), no unit
  double F2_13;    // F_2(k1, k3)
  double F2_23;    // F_2(k2, k3)
  double B321_c1;  // factor of F_3(k1, q, -q) P(q) in the one-loop
                   // integrand, see above [(Mpc/h)^6]
  double B321_c2;  // the same for F_3(k2, q, -q)
  double B321_c3;  // the same for F_3(k3, q, -q)
} cudeft_triangle;

// ---------------------------------------------------------------------------
// The points of the samples: a Kronecker sequence, moved by a random shift
// for each replicate (source/README.md, section The lattice rule).
//
// Fixed-point numbers. A uint64_t x stands for the number x/2^64 in [0, 1).
// The sum of two such numbers passes 2^64 exactly where the sum of the
// numbers passes 1, and the overflow drops the 2^64. The overflow is
// therefore the operation "modulo 1". Point i of replicate r on axis d is
//
//   position = shift[r][d] + i alpha[d]   (modulo 2^64),
//
// which stands for frac(shift + i alpha). lattice_points in batch.c turns it
// into a double.
//
// Example. shift = 0x8000000000000000 stands for 1/2, and the first step of
// two variables, 0xC13FA9A902A6328F, for 0.7549. Point 1 is 1/2 + 0.7549 =
// 1.2549, modulo 1 the number 0.2549: the sum 0x1413FA9A902A6328F loses its
// leading 1 and is 0x413FA9A902A6328F.
//
// cudeft_make_lattice fills the struct. batch.c and the GPU code read it.
// ---------------------------------------------------------------------------
typedef struct
{
  int ndim;                                       // number of variables
  uint64_t alpha[CUDEFT_MAX_NDIM];                // step, units of 2^-64;
                                                  // 0 from ndim on
  uint64_t shift[CUDEFT_NREP][CUDEFT_MAX_NDIM];   // first point of each
                                                  // replicate, units of 2^-64
} cudeft_lattice;

// ---------------------------------------------------------------------------
// The importance grid: on each axis of the unit cube, 64 cells of
// different widths (source/README.md, section The importance grid).
//
// A coordinate u of the lattice falls in the cell c = floor(64 u), and maps
// linearly into [edge[d][c], edge[d][c+1]]. A narrow cell therefore gets
// many samples per unit length. Each sample carries the Jacobian of this
// map, dx/du = 64 (edge[d][c+1] - edge[d][c]), as a factor: the width of
// its cell divided by 1/64, the width of a cell of the uniform grid
// (map_axis in batch.c). On the uniform grid the factor is 1.
//
// Edges. edge[d][0] = 0 and edge[d][64] = 1 on every axis.
// cudeft_make_uniform_grid starts with equal cells, and cudeft_refine_axis
// moves the edges between. The axes from ndim to CUDEFT_MAX_NDIM - 1 stay
// uniform and unused.
// ---------------------------------------------------------------------------
typedef struct
{
  double edge[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS + 1];  // cell edges, 0 to 1
} cudeft_grid;

// ---------------------------------------------------------------------------
// One bucket: up to CUDEFT_MAX_BATCH_K wavenumbers that share their samples
// (source/README.md, section Buckets of wavenumbers).
//
// Why a bucket. The kernels depend on the loop momenta in units of k only,
// r = q/k. One sample of r, and one evaluation of the kernels, therefore
// serves every k of the bucket. add_block (batch_samples.h) adds the sample
// at each k, with the spectra P(k r) and P(k s) of that k.
//
// The range of ln r. It covers every k of the bucket:
//
//   lnr_lo = ln q_min - ln k_max,   lnr_hi = ln lambda - ln k_min,
//
// with k_min and k_max the smallest and the largest active k. The
// coordinate x of a sample maps to ln r = lnr_lo + L x. A sample whose loop
// momentum k r lies outside [q_min, lambda] at one k counts 0 at that k
// (inside, in add_block).
//
// Example. k from 0.05 to 0.15 h/Mpc, with q_min = 1e-4 and lambda = 10
// h/Mpc, give r from 6.7e-4 to 200. At k = 0.05, the samples with r below
// 2e-3 have q below q_min, and count 0 there.
//
// The active wavenumbers. cudeft_fill_bucket copies the active ones in the
// order of its list. batch.c and the GPU code keep them sorted, so logk[0]
// is the smallest and logk[nk - 1] the largest. The range of ln r shrinks
// when wavenumbers finish.
//
// The places after the last wavenumber. The places from nk to
// CUDEFT_MAX_BATCH_K - 1 hold zeros. In an adaptation round, the last vector
// of add_block can reach them. It reads only their k^3, k^6 and adapt_w, which
// are 0. For the table reads it repeats the last wavenumber, so these lanes
// add 0 and stay inside the table. The other rounds do not read these places.
// ---------------------------------------------------------------------------
typedef struct
{
  int nk;                              // number of active wavenumbers
  double logk[CUDEFT_MAX_BATCH_K];     // ln k, increasing
  double k3[CUDEFT_MAX_BATCH_K];       // k^3 [(h/Mpc)^3]: d^3q = k^3 d^3r
                                       // at one loop
  double k6[CUDEFT_MAX_BATCH_K];       // k^6 [(h/Mpc)^6], the same at two
                                       // loops
  double P_k[CUDEFT_MAX_BATCH_K];      // P(k) [(Mpc/h)^3]
  double adapt_w[CUDEFT_MAX_BATCH_K];  // weight of k in the adaptation of
                                       // the grid [1/(Mpc/h)^6]:
                                       // 1/(allowed error)^2, or
                                       // 1/max(P(k)^2, 1e-30) when
                                       // cudeft_fill_bucket gets NULL (the
                                       // first adaptation round, and the
                                       // main rounds, which do not use it)
  double lnr_lo;                       // smallest ln r, r = q/k
  double lnr_hi;                       // largest ln r
  double L;                            // lnr_hi - lnr_lo
  double log_qmin;                     // smallest ln q, ln q_min
  double log_cutoff;                   // largest ln q, ln lambda
} cudeft_bucket;

// ---------------------------------------------------------------------------
// The numbers of points, round by round (cudeft_make_rounds;
// source/README.md, section Rounds). Every number counts the points of one
// replicate: a round with N points per replicate takes 16 N samples.
//
//   - nadapt rounds of npoints points adapt the grid. Each one uses its own
//     shifts of the lattice (the round numbers 1 ... nadapt), and their
//     samples do not enter the results.
//   - The main rounds use the lattice of round number 0. The first one ends
//     at first_goal points, and each further one multiplies the points done
//     by 2, 4 or 8 (cudeft_next_goal), up to max_points.
// ---------------------------------------------------------------------------
typedef struct
{
  int nadapt;           // rounds that adapt the importance grid
  uint64_t npoints;     // points of a replicate in each of them
  uint64_t first_goal;  // points of a replicate after the first main round
  uint64_t max_points;  // largest number of points of a replicate
  int n_calls;          // n_calls of the options, or the n_calls of the
                        // least cap if that is larger: a larger n_calls
                        // raises max_points (cudeft_warn_missed names it)
  uint64_t seed;        // of the random shifts of the lattice
} cudeft_rounds;

// ---------------------------------------------------------------------------
// Fill a cudeft_spectrum from the table of a request: ln P and P of each
// row, and the slope of each interval.
//
// The spacing. dk is the distance of the first and the last ln k, divided by
// nrows - 1. The rows between are not read here: the checks of a request
// (cudeft_check_pmm_request) refuse a table that is not evenly spaced.
//
// Side effects: allocates the three arrays of spec. After an error, spec
// owns nothing and all its members are zero.
// Thread safety: any number of threads, each with its own spec.
//
// Parameters:
//   spec     - output: the spectrum; release it with cudeft_spectrum_free
//   log_klin - ln k of the rows, evenly spaced and increasing [nrows]
//   log_plin - ln P of the rows, P in (Mpc/h)^3 [nrows]
//   nrows    - number of rows, at least 2
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR for fewer than 2 rows, a NULL array, a last
//   ln k that is not above the first one, or no memory
// ---------------------------------------------------------------------------
int cudeft_spectrum_init(     // CUDEFT_OK or CUDEFT_ERROR
    cudeft_spectrum* spec,    // output, freed with cudeft_spectrum_free
    const double* log_klin,   // [nrows]
    const double* log_plin,   // [nrows]
    int nrows                 // at least 2
  );

// ---------------------------------------------------------------------------
// Release the arrays of a spectrum, and set all its members to zero.
//
// A spectrum whose pointers are NULL can be released as well, because
// free(NULL) does nothing. A second call on the same struct is therefore
// harmless.
//
// Side effects: frees the arrays of spec, and sets its members to zero.
// Thread safety: one thread for each spec, after every use of it.
//
// Parameters:
//   spec - the spectrum; all members zero on return
// ---------------------------------------------------------------------------
void cudeft_spectrum_free(cudeft_spectrum* spec);

// ---------------------------------------------------------------------------
// ln P(k) of the table: the straight line of the interval that holds ln k.
// Outside the table, the first or the last line continues.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   spec - the spectrum, from cudeft_spectrum_init
//   logk - ln k
//
// Returns:
//   ln P(k), P in (Mpc/h)^3
// ---------------------------------------------------------------------------
double cudeft_spectrum_logp(  // ln P(k)
    const cudeft_spectrum* spec,  // the spectrum
    double logk                   // ln k
  );

// ---------------------------------------------------------------------------
// The checks of a request: cudeft_check_pmm_request for the power spectrum,
// cudeft_check_bispec_request for the bispectrum.
//
// What they refuse.
//   - an unknown term;
//   - a negative number of wavenumbers or triangles, or a NULL array for a
//     list that is not empty;
//   - a table of fewer than 2 rows or with a NULL array, and a cutoff
//     lambda <= 1e-4 h/Mpc (the smallest loop momentum);
//   - a NaN or an infinite number, and a number of absolute value above 50 in
//     ln k, ln lambda and the angles, or above 50 in ln P;
//   - a table whose ln k does not increase in equal steps (within 1e-3 of a
//     step);
//   - a table whose first or last straight line continues above ln P = 50
//     inside the range of momenta that the test takes. structs.c gives the
//     range of each check; the bispectrum also reads some momenta below it
//     (cudeft_check_bispec_request in structs.c);
//   - an epsrel or epsabs that is negative or NaN, both of them 0, and
//     n_calls < 1.
//
// The terms of the bispectrum without an integral skip the last check,
// because they do not use the options.
//
// Side effects: a message with log_error for a refused request.
// Thread safety: any number of threads.
//
// Parameters:
//   request - the request (cudeft_pmm_request or cudeft_bispec_request)
//   options - the accuracy and the number of samples
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR for a refused request
// ---------------------------------------------------------------------------
int cudeft_check_pmm_request(
    const cudeft_pmm_request* request,  // what to compute
    const cudeft_options* options       // accuracy and samples
  );

// The checks of a bispectrum request: the family block above.
int cudeft_check_bispec_request(
    const cudeft_bispec_request* request,  // what to compute
    const cudeft_options* options          // accuracy and samples
  );

// ---------------------------------------------------------------------------
// The fixed numbers of one triangle (cudeft_triangle): its sides and their
// dot products, the linear spectra at the sides, F_2 of each pair of sides,
// and the factors B321_c of the one-loop integrand.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   spec     - the linear spectrum, from cudeft_spectrum_init
//   logk1    - ln k1
//   logk2    - ln k2
//   k2_theta - the angle between k1 and k2 [rad]
//
// Returns:
//   the triangle, with every member set
// ---------------------------------------------------------------------------
cudeft_triangle cudeft_make_triangle(
    const cudeft_spectrum* spec,  // linear spectrum
    double logk1,                 // ln k1
    double logk2,                 // ln k2
    double k2_theta               // angle between k1 and k2 [rad]
  );

// ---------------------------------------------------------------------------
// One term of the bispectrum that has no integral: the tree level, the
// sound-speed term, or one of the three quadratic shapes (CUDEFT_BISPEC_*
// above). Each is a sum over the three pairs of sides of a shape of the
// pair times P_i P_j.
//
// The one-loop term. It is an integral, and this function does not compute
// it: the number CUDEFT_BISPEC_1LOOP, as every number that is not one of the
// five terms, gives the shape of QUAD3.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   t    - the triangle, from cudeft_make_triangle
//   term - CUDEFT_BISPEC_0LOOP, SOUNDSPEED, QUAD1, QUAD2 or QUAD3
//
// Returns:
//   the term of the triangle [(Mpc/h)^6 for 0LOOP; (Mpc/h)^4 for the
//   shapes, which carry two more powers of a wavenumber]
// ---------------------------------------------------------------------------
double cudeft_eval_bispec_tree(
    const cudeft_triangle* t,  // the triangle
    int term                   // CUDEFT_BISPEC_*, not the one-loop term
  );

#ifdef __cplusplus
}
#endif

#endif // CUDEFT_STRUCTS_H
