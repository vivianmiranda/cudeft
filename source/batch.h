// ---------------------------------------------------------------------------
// batch.h: the functions of batch.c that other files call
//
//   cudeft_pmm_batch      the power spectrum, for Python (loops_wrapper.cpp)
//   cudeft_bispec_batch   the bispectrum, for Python (loops_wrapper.cpp)
//   cudeft_has_batch_gpu  1 if the GPU can be used
//
// The other functions are the parts of the calculation that the GPU code
// (cuda/cuda_batch.cu) shares with the processor: the lattice, the
// importance grid, the buckets, the numbers of points of the rounds, the
// errors, and the warning about missed errors. Both devices therefore take
// the same lattice and follow the same rules:
//
//   cudeft_make_lattice, cudeft_make_uniform_grid, cudeft_refine_axis,
//   cudeft_make_buckets, cudeft_fill_bucket, cudeft_make_rounds,
//   cudeft_next_goal, cudeft_replicate_error, cudeft_allowed_error,
//   cudeft_adapt_weight and cudeft_warn_missed.
//
// structs.h defines the structs and the words, and source/README.md explains
// the method with equations. Its section The path of one call follows a
// call through these functions, and its section The calculation on a GPU
// says which parts the GPU takes.
//
// Return values. Every function that can fail returns CUDEFT_OK, or
// CUDEFT_ERROR after log_error wrote the reason. cudeft_make_buckets returns
// a count, or -1 after an error, and cudeft_has_batch_gpu returns 1 or 0.
//
// Threads. The library keeps no global state, and each call has its own
// memory (on the GPU also its own stream). So several threads of the caller
// may call the functions of this header at the same time, each with its own
// outputs. cudeft_pmm_batch and cudeft_bispec_batch start their own OpenMP
// threads (add_round in batch.c): do not call them from inside an OpenMP
// parallel region, where they would run on one thread.
// ---------------------------------------------------------------------------
#ifndef CUDEFT_BATCH_H
#define CUDEFT_BATCH_H

#include "structs.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- THE REQUESTS ---

// ---------------------------------------------------------------------------
// 1 if this build has the GPU code and CUDA finds a GPU, else 0.
// interface.cpp gives it to Python as has_batch_gpu.
//
// Side effects: in a build with the GPU code, the first call starts CUDA in
// the process, so a copy made later with fork cannot use the GPU
// (batch_gpu.h). Thread safety: any number of threads.
//
// Parameters: none
//
// Returns:
//   1 or 0
// ---------------------------------------------------------------------------
int cudeft_has_batch_gpu(void);  // 1 if a GPU can be used, else 0

// ---------------------------------------------------------------------------
// One term of the matter power spectrum at every wavenumber of a request.
//
// What it computes. The term "1" (P22 + P13), "quad" (P22 with one F_2
// replaced by 1) or "2" (P51 + P42 + P33a + P33b) of standard perturbation
// theory, with every loop momentum between q_min = 1e-4 h/Mpc and lambda
// (source/README.md, sections The power spectrum at one loop and The power
// spectrum at two loops). The results contain every factor, the volume k^3
// or k^6 included.
//
// The device. "cpu" computes on the processor, with all OpenMP threads.
// "gpu" computes on the GPU, and fails if there is none. "auto" or NULL
// takes the GPU if there is one. The processor gives the same bits on any
// number of threads; the GPU does not (batch_gpu.h).
//
// The accuracy. Each result stops when its error is allowed, or at the
// largest number of points (cudeft_options). The function does not return
// the error estimates. One line on stderr counts the results that did not
// reach their allowed error (cudeft_warn_missed).
//
// An empty list. nk = 0 returns CUDEFT_OK after the checks of the request
// and of the device string, and results is not touched.
//
// Side effects: writes results, and one line on stderr if results missed
// their allowed error (cudeft_warn_missed). The library keeps nothing
// between calls. The process keeps the OpenMP threads. In a build with the
// GPU code, a device other than "cpu" starts the CUDA runtime (with nk > 0),
// and a GPU call leaves GPU 0 as the current GPU of the calling thread. A
// copy of the process made later with fork can then hang, or cannot use
// the GPU (README.md, FAQ: What are the known limits?).
//
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no buffers. It starts its own OpenMP threads
// (add_round in batch.c): do not call it from inside an OpenMP parallel
// region, where it would run on one thread.
//
// Parameters:
//   request - what to compute (cudeft_pmm_request); only read
//   options - the accuracy and the number of samples; only read
//   device  - "auto", "cpu" or "gpu"; NULL counts as "auto"
//   results - output: results[i] is the term at logk_eval[i]
//             [(Mpc/h)^3] [nk]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr for a refused
//   request, a missing GPU, a failed CUDA call, no memory, or a table of
//   the spectrum that would need more than 4e6 rows (processor)
// ---------------------------------------------------------------------------
int cudeft_pmm_batch(
    const cudeft_pmm_request* request,  // what to compute
    const cudeft_options* options,      // accuracy and samples
    const char* device,                 // "auto", "cpu" or "gpu"
    double* results                     // output [nk]
  );

// ---------------------------------------------------------------------------
// One term of the matter bispectrum for every triangle of a request.
//
// What it computes. The one-loop term "1" (B222 + B321a + B321b + B411) is
// an integral over one loop momentum q, with q between q_min and lambda
// (source/README.md, section The bispectrum). The other terms ("0",
// "soundspeed", "quad1", "quad2", "quad3") are algebraic shapes of the
// triangle, computed on the processor with no samples
// (cudeft_eval_bispec_tree).
//
// The device, the accuracy and an empty list as in cudeft_pmm_batch. The
// terms without an integral accept every valid device string and run on the
// processor.
//
// Side effects: as cudeft_pmm_batch: results, the line of
// cudeft_warn_missed, and the threads and the CUDA runtime that the
// process keeps. Only the one-loop term chooses a device, so only it can
// start the CUDA runtime.
// Thread safety: as cudeft_pmm_batch. On the GPU the one-loop term runs on
// the calling thread and starts no OpenMP threads.
//
// Parameters:
//   request - what to compute (cudeft_bispec_request); only read
//   options - the accuracy and the number of samples; only read
//   device  - "auto", "cpu" or "gpu"; NULL counts as "auto"
//   results - output: results[i] is the term of triangle i
//             [(Mpc/h)^6; the shapes (Mpc/h)^4] [ntri]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr for a refused
//   request, a missing GPU, a failed CUDA call, no memory, or a table of
//   the spectrum that would need more than 4e6 rows (processor)
// ---------------------------------------------------------------------------
int cudeft_bispec_batch(
    const cudeft_bispec_request* request,  // what to compute
    const cudeft_options* options,         // accuracy and samples
    const char* device,                    // "auto", "cpu" or "gpu"
    double* results                        // output [ntri]
  );

// --- SHARED WITH THE GPU ---

// ---------------------------------------------------------------------------
// The lattice of one round: the steps of the dimension, and a random shift
// for each replicate (cudeft_lattice in structs.h; source/README.md, section
// The lattice rule).
//
// The shifts. The counter of splitmix64 (batch.c) starts at a number made
// from seed and round, and the shifts are its first CUDEFT_NREP x ndim
// outputs. The same seed and round give the same shifts on the processor
// and on the GPU. The adaptation rounds use the round numbers 1 ... nadapt,
// and the main rounds 0.
//
// Side effects: writes lattice. Thread safety: any number of threads, each
// with its own lattice.
//
// Parameters:
//   lattice - output: the lattice
//   ndim    - number of variables: 2, 3 or 5, at most CUDEFT_MAX_NDIM. A
//             number other than 2 and 3 takes the steps of 5.
//   seed    - selects the shifts (cudeft_rounds)
//   round   - the round number: each number gives other shifts
// ---------------------------------------------------------------------------
void cudeft_make_lattice(
    cudeft_lattice* lattice,        // output
    int ndim,                       // 2, 3 or 5
    uint64_t seed,                  // of the shifts
    uint64_t round                  // each number gives other shifts
  );

// ---------------------------------------------------------------------------
// An importance grid of equal cells on every axis: edge c of every axis is
// c/64, so each coordinate maps to itself, with the Jacobian dx/du = 1.
//
// Side effects: writes grid. Thread safety: any number of threads, each
// with its own grid.
//
// Parameters:
//   grid - output: the grid
// ---------------------------------------------------------------------------
void cudeft_make_uniform_grid(cudeft_grid* grid);

// ---------------------------------------------------------------------------
// Move the edges of one axis of the importance grid, so that each cell gets
// an equal share of the measured weights (source/README.md, section The
// importance grid).
//
// The weight of a cell. It is the sum over its samples, and over the
// wavenumbers of the bucket, of (J f/allowed error)^2, measured in an
// adaptation round. J f is the contribution of one sample: its volume J
// times the integrand f. The bispectrum has one integral, and its weight is
// (J f)^2.
//
// The weights are smoothed over neighboring cells and damped first, as in
// the VEGAS algorithm (J. Comput. Phys. 27, 192). batch.c explains the
// steps.
//
// Side effects: writes edge. Nothing happens if all weights are 0, or if
// one of them is NaN or infinite.
// Thread safety: any number of threads, each with its own edge.
//
// Parameters:
//   edge  - input and output: the edges of the axis, 0 to 1
//           [CUDEFT_GRID_NCELLS + 1]
//   cells - the weight of each cell [CUDEFT_GRID_NCELLS]
// ---------------------------------------------------------------------------
void cudeft_refine_axis(
    double edge[CUDEFT_GRID_NCELLS + 1],         // input and output
    const double cells[CUDEFT_GRID_NCELLS]       // weight of each cell
  );

// ---------------------------------------------------------------------------
// Sort the wavenumbers, and divide them into buckets that share their
// samples (source/README.md, section Buckets of wavenumbers).
//
// A bucket starts at its smallest k, and takes the next k as long as the
// ratio to the smallest one is at most 4 and the bucket has fewer than
// CUDEFT_MAX_BATCH_K of them.
//
// Example. ln k of {0.1, 0.01, 0.5, 0.03, 0.15, 0.02, 0.05} gives
// order = {1, 5, 3, 6, 0, 4, 2}, three buckets and first = {0, 3, 6, 7}:
// the buckets are {0.01, 0.02, 0.03}, {0.05, 0.1, 0.15} and {0.5}.
//
// Side effects: writes order and first. A message on stderr if there is no
// memory.
// Thread safety: any number of threads, each with its own outputs.
//
// Parameters:
//   logk  - ln k of the wavenumbers [nk]
//   nk    - number of wavenumbers, at least 1
//   order - output: the positions in logk, from the smallest k to the
//           largest [nk]
//   first - output: bucket b holds order[first[b]] ... order[first[b+1]-1]
//           [nk + 1, of which the number of buckets + 1 are written]
//
// Returns:
//   the number of buckets, or -1 if there is no memory
// ---------------------------------------------------------------------------
int cudeft_make_buckets(            // number of buckets, or -1
    const double* logk,             // [nk]
    int nk,                         // at least 1
    int* order,                     // output: wavenumbers by size [nk]
    int* first                      // output: first of each bucket [nk + 1]
  );

// ---------------------------------------------------------------------------
// Fill a bucket with its active wavenumbers: ln k, k^3, k^6, P(k), the
// weights of the adaptation, and the range of ln r that covers every one of
// them (cudeft_bucket in structs.h).
//
// The weights. adapt_w is 1/(allowed error)^2 of each k. Before the first
// measurement the allowed errors are unknown, and adapt_w = NULL takes
// 1/P(k)^2: errors in proportion to P(k). A floor of 1e-30 (Mpc/h)^6 on
// P(k)^2 (MIN_WEIGHT_P2 of batch.c) keeps the weight finite where P(k) = 0.
//
// Side effects: writes bucket; the places after the last active k are 0.
// Thread safety: any number of threads, each with its own bucket.
//
// Parameters:
//   bucket     - output: the bucket
//   logk       - ln k of all wavenumbers of the bucket, active or not [at
//                least 1 + the largest number in active]
//   P_k        - P(k) of the same wavenumbers [(Mpc/h)^3] [as logk]
//   active     - the positions in logk of the active wavenumbers, in
//                increasing k [nactive]
//   nactive    - number of active wavenumbers, 1 to CUDEFT_MAX_BATCH_K
//   adapt_w    - 1/(allowed error)^2 of the same wavenumbers as logk, or
//                NULL for 1/P(k)^2
//   log_qmin   - ln q_min, the smallest loop momentum
//   log_cutoff - ln lambda, the largest loop momentum
// ---------------------------------------------------------------------------
void cudeft_fill_bucket(
    cudeft_bucket* bucket,          // output
    const double* logk,             // of all wavenumbers of the bucket
    const double* P_k,              // of the same wavenumbers
    const int* active,              // numbers of the active ones [nactive]
    int nactive,                    // number of active wavenumbers
    const double* adapt_w,          // NULL for 1/P(k)^2
    double log_qmin,                // ln q_min
    double log_cutoff               // ln lambda
  );

// ---------------------------------------------------------------------------
// The numbers of points of the rounds of one integral (cudeft_rounds in
// structs.h; source/README.md, section Rounds).
//
// The values, for 2, 3 and 5 variables (one loop, bispectrum, two loops):
//   - adaptation rounds:           3, 4, 4, of 2048 points each;
//   - points after the first main
//     round:                       4096, 8192, 16384;
//   - largest number of points:    max(n_calls*factor/16, least cap), with
//                                  factor 64, 64, 32 and least cap 1048576,
//                                  2097152, 65536;
//   - seed:                        20261224, 20261225, 20261224.
// All numbers count the points of one replicate.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   ndim    - number of variables: 2, 3 or 5; any other number takes the
//             values of 2
//   n_calls - the scale of the largest number of points (cudeft_options)
//
// Returns:
//   the numbers of points and the seed
// ---------------------------------------------------------------------------
cudeft_rounds cudeft_make_rounds(
    int ndim,                       // 2, 3 or 5
    int n_calls                     // see cudeft_options
  );

// ---------------------------------------------------------------------------
// The number of points of a replicate after the next round: done times 2,
// 4 or 8, at most max_points. The factor grows with the largest
// error/allowed error of the active integrals: 2 up to 2, 4 up to 4, and 8
// above (source/README.md, section Rounds).
//
// Example. done = 4096 with the largest ratio 3 gives 16384 points; the next
// round then adds 12288 points to each replicate.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   done       - points of a replicate so far, at least 1
//   max_excess - the largest error/allowed error of the active integrals
//   max_points - the largest number of points of a replicate
//
// Returns:
//   the points of a replicate after the next round
// ---------------------------------------------------------------------------
uint64_t cudeft_next_goal(
    uint64_t done,                  // points of a replicate so far
    double max_excess,              // largest error/allowed error
    uint64_t max_points             // limit of the points of a replicate
  );

// ---------------------------------------------------------------------------
// The value of one integral and its error, from the sums of the
// CUDEFT_NREP replicates (source/README.md, section Replicates and errors).
//
// With S_r the sum of replicate r over N points, I_r = S_r/N is its
// estimate. The value is the mean of the I_r, and the error is the standard
// deviation of the mean, sqrt(sum_r (I_r - mean)^2/(16 x 15)).
//
// Strided sums. The sum of replicate r is sums[r*stride]: the caller stores
// the sums of all its integrals together and passes the first one.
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
double cudeft_replicate_error(      // error of the mean
    const double* sums,             // sum of each replicate, stride apart
    int stride,                     // distance of two replicates
    uint64_t npoints,               // points of each replicate
    double* value                   // output: the mean
  );

// ---------------------------------------------------------------------------
// The allowed error of an integral: max(epsrel |value|, epsabs). The caller
// has already turned epsabs into units of the integral (cudeft_options).
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   value  - the value of the integral
//   epsrel - allowed relative error
//   epsabs - allowed absolute error, in the units of value
//
// Returns:
//   the allowed error, 0 or larger
// ---------------------------------------------------------------------------
double cudeft_allowed_error(
    double value,                   // value of the integral
    double epsrel,                  // allowed relative error
    double epsabs                   // allowed absolute error
  );

// ---------------------------------------------------------------------------
// The weight of an integral in the adaptation of the grid: 1/allowed^2,
// so that each sample adds (J f/allowed error)^2 to its cells, with J f
// the contribution of the sample to the integral. Every integral then has
// the same importance, whatever its size. A floor of 1e-60 on allowed^2
// keeps the weight finite when no error is allowed.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   allowed - the allowed error of the integral
//
// Returns:
//   1/max(allowed^2, 1e-60)
// ---------------------------------------------------------------------------
double cudeft_adapt_weight(double allowed);

// ---------------------------------------------------------------------------
// Warn that integrals of a request reached the largest number of points with
// an error above the allowed one. The request still returns their values.
//
// Each device calls it once at the end of a request, so a request with many
// such integrals writes one line. The line names the n_calls above which a
// larger n_calls adds samples (cudeft_make_rounds).
//
// Side effects: one line on stderr if nmissed > 0.
// Thread safety: any number of threads.
//
// Parameters:
//   nmissed - integrals of the request above their allowed error
//   n       - integrals of the request
//   ndim    - number of variables of the integrals: 2, 3 or 5
//   options - the accuracy and the number of samples
// ---------------------------------------------------------------------------
void cudeft_warn_missed(
    int nmissed,                    // integrals above their allowed error
    int n,                          // integrals of the request
    int ndim,                       // number of variables: 2, 3 or 5
    const cudeft_options* options   // the accuracy and n_calls
  );

#ifdef __cplusplus
}
#endif

#endif // CUDEFT_BATCH_H
