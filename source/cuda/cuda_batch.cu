// ---------------------------------------------------------------------------
// cuda_batch.cu: the loop integrals of batch_gpu.h on an NVIDIA GPU
//
// The method is that of batch.c, and source/README.md explains it with
// equations. This file computes the same integrals with the same lattice,
// importance grid, rounds and errors, but the GPU adds up the samples. The
// processor keeps the rest: it adapts the grid, chooses the samples of each
// round, and computes the errors. source/cuda/README.md describes the
// stages, the arithmetic, the memory and the build of this folder.
//
// The comments cite the sections of source/README.md by their titles, such
// as "(source/README.md, section Rounds)".
//
// Stages. CUDA calls a function that runs on the GPU a kernel. In this file,
// a kernel is always a kernel F_n or G_n of perturbation theory, and a GPU
// function marked __global__ is a stage. The section "CUDA FOR A READER WHO
// HAS NEVER USED IT" below explains the words of the GPU: thread, block,
// warp, lane, launch, stream, shared memory and atomicAdd.
//
// Words of the calculation (source/README.md explains them):
//   - the lattice is a fixed sequence of points in the unit cube; the code
//     names each point by its number i in the sequence (section The
//     lattice rule);
//   - a replicate is one of the CUDEFT_NREP = 16 copies of the lattice,
//     each moved by its own random shift. The scatter of their 16 estimates
//     gives the error (section Replicates and errors);
//   - a sample is point i of one replicate, mapped through the importance
//     grid, which moves the samples to where the integrand is large
//     (section The importance grid);
//   - a round adds a number of points of every replicate. The first rounds
//     only adapt the importance grid (section Rounds);
//   - an active integral still needs samples, in general because its error
//     is above its allowed error (finish_round has the full rule);
//   - a hard sample loses too many digits in 32 bits and needs 64 bits; the
//     other samples are easy (is_hard, bispectrum_value_float);
//   - a slot is one replicate of one active triangle of the bispectrum;
//   - a chunk is the part of a round that one 32-bit launch adds
//     (add_two_loops_mixed).
//
// THE INTEGRALS
// The power spectrum has three terms (CUDEFT_PMM_* of ../structs.h):
//   - "1": P22 + P13, the spectrum at one loop;
//   - "quad": P22 with one F_2 replaced by 1, without a closed part;
//   - "2": P51 + P42 + P33a + P33b, the spectrum at two loops.
// The GPU computes one term of the bispectrum: B222 + B321a + B321b + B411,
// the bispectrum at one loop (term "1"). The other terms of the bispectrum
// need no integral, and batch.c computes them on the processor
// (source/README.md, sections The power spectrum at one loop, The power
// spectrum at two loops and The bispectrum).
//
// Every result contains all its factors, the volume k^3 or k^6 included.
// With k in h/Mpc, the power spectrum is in (Mpc/h)^3 and the bispectrum in
// (Mpc/h)^6.
//
// The loop momenta. Every loop momentum q lies between q_min = 1e-4 h/Mpc
// (CUDEFT_LOG_QMIN of ../structs.h) and the cutoff lambda of the request.
// The open momenta, such as k - q, have no cutoff.
//
// THE IDEA
// The kernels depend only on the loop momenta in units of k. A bucket of up
// to 64 wavenumbers therefore shares its samples: one sample of r = q/k,
// with its kernels computed once, serves every k of the bucket
// (source/README.md, section Buckets of wavenumbers). The bispectrum samples
// q itself, one integral for each triangle, but up to MAX_TRIANGLES = 512
// triangles share one launch.
//
// One thread, a few samples. Each thread of a sum stage computes a few
// samples, one after the other. For each sample, it computes the kernels
// once and then the value at every active k of the bucket. The threads of a
// block add their values together, and each block adds its totals to the
// sums of its replicate (section SUMS OF A BLOCK OF THREADS below). For the
// bispectrum, a sample has one value, and the sums are those of its slot.
//
// THE PATH OF ONE CALL
// batch.c calls cudeft_gpu_pmm_batch or cudeft_gpu_bispec_1loop_batch, at
// the end of this file. To follow a call, read the file from the bottom up:
//
//   cudeft_gpu_pmm_batch          the rows of the spectrum, the buckets
//     integrate_buckets           the buckets, one after the other
//       open_state, close_state   memory, stream and spectrum of the call
//       integrate_bucket          all integrals of one bucket:
//         1. adapt the grid       start_sum with do_adapt = 1, adapt_grid
//         2. the main rounds      start_sum, or add_two_loops_mixed on a GPU
//                                 that is slow in 64 bits; finish_round
//
//   cudeft_gpu_bispec_1loop_batch groups of MAX_TRIANGLES triangles
//     open_state, close_state     memory, stream and spectrum of the call
//     integrate_triangles         all integrals of one group:
//       1. adapt the grids        start_bispectrum_sum, adapt_grid
//       2. the main rounds        start_bispectrum_sum, or
//                                 add_bispectrum_mixed; finish_round
//
// The stages, one for each kind of sum:
//
//   sum_one_loop          P22 + P13, or quad, in 64 bits
//   sum_two_loops         two loops in 64 bits
//   sum_two_loops_32bit   two loops in 32 bits, and the list of the samples
//                         that need a 64-bit value
//   sum_two_loops_listed  the listed samples in 64 bits
//   sum_bispectrum, sum_bispectrum_32bit and sum_bispectrum_listed
//                         the same three for the bispectrum
//
// PRECISION
// open_state asks the GPU how many 32-bit operations it does in the time of
// one 64-bit operation. A GPU with a ratio of SLOW_DOUBLE_RATIO = 8 or more
// is slow in 64 bits (structs_cuda.h). On such a GPU:
//   - one loop and quad stay in 64 bits: they have no 32-bit stage;
//   - the rounds that adapt the grid stay in 64 bits;
//   - the main rounds of two loops and of the bispectrum use the mixed
//     calculation. Every sample is placed and tested in 32 bits. An easy
//     sample gets a 32-bit value, a hard sample a 64-bit value, and every
//     CORRECTION_STEP-th point (CORRECTION_STEP = 64), if it is easy, both:
//     the correction.
//     Two loops use it only in a bucket with ln(lambda/k_max) <= ln 250
//     (MAX_LN_CUTOFF_MIXED), with k_max the largest k of the bucket. A
//     bucket also leaves it after a first main round in which more than
//     55 percent of the samples needed a 64-bit value (integrate_bucket).
// A GPU with a smaller ratio uses 64 bits everywhere. The sums are always
// 64-bit numbers.
//
// The mixed sum of one replicate is
//
//   S = sum_easy g_i + sum_hard f_i + 64 sum_{easy, i a multiple of 64}
//       (f_i - g_i)
//
// with f_i and g_i the values of point i in 64 and in 32 bits. A hard sample
// is one whose 32-bit value loses too many digits (is_hard). The last sum
// estimates the sum of f_i - g_i over all easy samples, so S has the mean
// of the 64-bit sum (source/README.md, section The mixed 32-bit and 64-bit
// calculation). The correction adds noise, which enters the scatter of the
// replicates, and with it the error.
//
// Two stages compute S. Every 64-bit value f_i of S belongs to a hard sample
// or to a correction point, an easy sample whose number i is a multiple of
// 64. The code collects the terms of S by precision:
//   - the 32-bit stage adds g_i of every easy sample, times 1 - 64 = -63 at a
//     correction point;
//   - the 32-bit stage also writes both kinds of points to one list, and the
//     64-bit stage adds f_i of every listed point, times 64 at a correction
//     point.
//
// Why one list. A GPU that is slow in 64 bits spends most of its time on the
// 64-bit values. A warp needs the same time for a 64-bit instruction with 1
// active lane as with 32. On a list, the points of all replicates and slots
// stand next to each other, so every warp but the last one has 32 of them.
//
// Example. With 116 active triangles, a chunk of the bispectrum has 1088
// points of each slot, and 17 of them have a number that is a multiple of
// 64: at most 17 correction points. A warp of the 32-bit stage covers 128
// points of one slot (32 lanes, FEW_SAMPLES = 4 points each), so it holds
// 2 of them. If that warp computed their 64-bit values itself, 2 lanes of
// 32 would work. On the list, the points of all 1856 slots fill whole warps.
//
// Why a correction. The rounding error of a 32-bit value is a fixed
// function of the sample: the same sample always gives the same error. Its
// average over the samples is in general not 0, so the 32-bit sum tends to a
// slightly wrong value, a bias, that more samples do not remove. The last
// sum of S measures this bias.
//
// REPRODUCIBLE BITS
// The samples follow from the seed, as on the processor. The sums of a
// round, however, use atomicAdd: the blocks, and in the stages of the list
// the warps, add their totals in the order in which they finish, and this
// order changes from run to run. A sum of floating-point numbers depends on
// its order.
//
// The grid and the rounds follow. The weights of the cells (g->cells) are
// added with atomicAdd as well, first in shared memory and then in GPU
// memory, and they move the edges of the importance grid, and with them the
// samples. For the power spectrum, the sums of an adaptation round also set
// the weights of the wavenumbers in the next one (integrate_bucket). The
// sums of the main rounds give the errors, which decide the next rounds.
//
// So a result on the GPU changes from run to run by more than rounding, but
// by much less than its error (source/README.md, section How the bits stay
// reproducible). The results agree with those of the processor within
// their errors.
//
// ONE GPU
// A call computes on the first GPU that CUDA shows to the program, GPU 0. The
// environment variable CUDA_VISIBLE_DEVICES chooses it. So each process of
// an MPI program, a program that runs as several processes that exchange
// messages, can have a GPU of its own (source/cuda/README.md, FAQ: How is
// the GPU chosen?).
//
// The file keeps no global state, and each call has its own memory and its
// own stream. So several threads of the caller may call the three functions
// of batch_gpu.h at the same time; calls on one GPU share its time and
// memory.
// ---------------------------------------------------------------------------

// ============================================================================
// [SECTION] CUDA FOR A READER WHO HAS NEVER USED IT
//
// CUDA is the language of NVIDIA GPUs: C++ with a few additions. This
// section explains the words that the comments of this folder use. The
// functions below repeat what applies to them.
//
// HOST AND DEVICE
// The GPU is a second computer on a card, with its own memory. CUDA calls
// the processor the host and the GPU the device. A pointer into the memory
// of one has no meaning on the other:
//   - cudaMalloc reserves device memory, and cudaFree releases it;
//   - cudaMemcpyAsync copies bytes between the two memories, in the
//     direction cudaMemcpyHostToDevice or cudaMemcpyDeviceToHost;
//   - cudaMemsetAsync fills device memory with one byte value, here zero.
// CUDA calls this device memory global memory, because every thread of the
// GPU reaches it. The comments call it GPU memory.
//
// THREADS, STAGES AND LAUNCHES
// A function marked __global__ runs on the GPU in many copies at the same
// time. Each copy is a thread, and the function is a stage. A function
// marked __device__ runs on the GPU and is called by a thread.
// __forceinline__ makes the compiler copy such a function into every
// caller, so that there is no call. The statement
//
//   stage<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(arguments);
//
// is a launch. It starts the threads in blocks of THREADS_PER_BLOCK = 128
// threads. grid is a dim3, a struct of three numbers: grid.x blocks along x
// times grid.y blocks along y. All blocks of a launch form its grid (not to
// be mixed up with the importance grid). In a stage:
//   - threadIdx.x is the number of the thread in its block, 0 ... 127;
//   - blockIdx.x and blockIdx.y are the numbers of its block;
//   - blockIdx.y is the replicate (power spectrum) or the slot (bispectrum)
//     in the stages that add points; the stages of the list (the names that
//     end in _listed) have one row of blocks, and blockIdx.y = 0.
// The 0 asks for no extra shared memory, and s->stream names the stream.
// The arguments reach the GPU as copies: a struct such as cudeft_lattice
// arrives whole, and a pointer must point into device memory.
//
// Example: 16384 points of each replicate, with 4 samples for each thread,
// need blocks(16384, 4) = 32 blocks along x. dim3(32, 16) then starts 512
// blocks of 128 threads, 32 for each of the 16 replicates.
//
// WARPS AND LANES
// The GPU runs the threads of a block in groups of 32, the warps. The 32
// threads of a warp execute the same instruction at the same time, like the
// lanes of a SIMD vector of the processor (single instruction, multiple
// data: one instruction acts on 4 or 8 numbers; source/README.md, section
// Vectors of four and eight numbers).
//
// The number of a thread in its warp is its lane, t % WARP. If an if divides
// a warp, the warp executes both sides, one after the other.
//
// The functions that end in _sync exchange numbers within a warp, without
// memory. Their mask is a 32-bit number with one bit for each lane, and
// every lane of the mask must call them. Here the mask is always
// WHOLE_WARP, all 32 lanes:
//   - __shfl_down_sync(mask, v, d): lane l receives v of lane l + d;
//   - __shfl_sync(mask, v, 0): every lane receives v of lane 0;
//   - __ballot_sync(mask, p): a 32-bit number whose bit l is 1 if p is
//     nonzero in lane l;
//   - __any_sync(mask, p) and __all_sync(mask, p): 1 if p is nonzero in
//     some lane, or in every lane.
// __popc(m) counts the bits of m that are 1.
//
// SHARED MEMORY, REGISTERS AND OCCUPANCY
// The arithmetic units of a GPU form groups, the streaming multiprocessors
// (SM), each with its own registers and shared memory. Each block runs on
// one SM. NVIDIA calls each arithmetic unit a CUDA core, and an SM holds
// many of them.
//
// An array declared __shared__ in a stage exists once for each block, in the
// small fast shared memory of the SM that runs the block. All threads of the
// block read and write it. __syncthreads() makes every thread of the block
// wait until all of them have reached it, so that each one then sees what
// the others wrote before.
//
// The numbers of one thread lie in its registers, the fastest memory. A
// register has no address, so an array stays in registers only if every
// index is known when the stage is compiled. #pragma unroll asks the
// compiler to write a loop body once for each value of its index, for this.
//
// The threads on one SM share its registers. The occupancy is the number of
// threads that an SM keeps in progress at once, often given as a share of
// the most it can hold: more registers for each thread leave room for fewer
// threads.
//
// ATOMIC ADDITIONS
// Two threads that add to the same number at the same time could lose one
// of the additions. atomicAdd(&x, v) adds v to x in one step that no other
// thread can interrupt, and returns x before the addition. The additions of
// many threads then all count, in an order that changes from run to run.
// atomicAdd of a double needs a GPU of compute capability 6.0 or later:
// the compute capability is the version number of the GPU hardware.
//
// STREAMS AND WAITING
// The GPU executes launches and copies from a queue, the stream, in their
// order. A stage therefore finds the finished results of the copies and
// stages before it in the same stream.
//
// A launch and a cudaMemsetAsync return at once, and the processor
// continues while the GPU works.
//
// A cudaMemcpyAsync is fully asynchronous only for page-locked processor
// memory: memory that the operating system may not move or swap out, so
// that the GPU can copy it directly (cudaMallocHost allocates it).
//
// The arrays of this file are ordinary, pageable memory (the stack,
// malloc). For them the copy may hold the processor: a download may return
// only when the copy, and so the stages before it, are done (CUDA Runtime
// API, section API synchronization behavior).
//
// The code is correct either way. The processor waits with
// cudaStreamSynchronize (wait_for) before it reads a number from the GPU,
// and before it changes an array that a copy reads.
//
// ERRORS
// The CUDA calls of this file return a cudaError_t (cudaGetErrorString
// aside), and cudaSuccess means that the call worked. A launch has no
// return value, and reports a wrong configuration only to cudaGetLastError
// (check_launch).
//
// An error while a stage runs comes back from a later CUDA call of the
// thread, often the first one that must wait for the stage. In this file a
// download into processor memory comes before every wait_for, so the error
// can come back from the download as well.
//
// So "copying from the GPU failed" can also mean that a stage before the
// copy failed (source/cuda/README.md, FAQ: What does a CUDA error message
// mean?). failed() turns every error into a message.
//
// C++ IN THIS FILE
// CUDA compiles the file as C++. The code reads like C, and besides
// extern "C" (below) it uses three features of C++:
//   - a reference: a parameter written const spectrum_double& spec names
//     the struct of the caller itself, without a copy. The function writes
//     spec.dk for its members, as for a struct variable. A local reference,
//     such as const cudeft_bucket& bucket = shared.b, is a second name of
//     shared.b, so bucket.nk reads shared.b.nk; the & is not an address;
//   - overloading: one name for functions of several argument types.
//     atomicAdd adds a double (the sums) or an unsigned int (the counts),
//     and __ldg reads a double2, a float2 or a 32-bit word;
//   - a constructor: dim3 grid(x, y) builds a dim3 with grid.x = x,
//     grid.y = y and grid.z = 1, and dim3 list(x) one with a single row,
//     list.y = 1.
// ============================================================================

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "structs_cuda.h"
#include "../batch.h"
#include "../batch_gpu.h"
// log.c is compiled as C. extern "C" tells the C++ compiler of CUDA that its
// functions have C names. The functions of batch_gpu.h at the end of this
// file are extern "C" for the same reason, so that batch.c can call them.
extern "C" {
  #include "../log.c/src/log.h"
}

// The functions of batch_stages.h in 64 bits (place_momenta_double, ...),
// then in 32 bits (place_momenta_float, ...). The 32-bit text uses MATH(x) =
// xf of math.h, such as sqrtf, and FAST(x) = __xf, the faster intrinsics of
// CUDA, such as __expf (batch_stages.h). An intrinsic is a function that the
// compiler turns into a few instructions of the GPU, without a call.
//
// The intrinsics are less exact than expf, logf and cosf. __expf(x) is exact
// to 2 + floor(1.173 |x|) units in the last place, 37 at |x| = 30, and
// __cosf to 2^-21.41 for x in [-pi, pi] (CUDA C++ Programming Guide,
// intrinsic functions). These errors are part of the 32-bit values g_i, so
// the correction of the mixed sum removes their bias too.
#define REAL double
#define STAGE(x) x##_double
#define MATH(x) x
#define FAST(x) x
#include "batch_stages.h"
#undef REAL
#undef STAGE
#undef MATH
#undef FAST

#define REAL float
#define STAGE(x) x##_float
#define MATH(x) x##f
#define FAST(x) __##x##f
#include "batch_stages.h"
#undef REAL
#undef STAGE
#undef MATH
#undef FAST

// ============================================================================
// [SECTION] SPECTRUM AND SAMPLES
//
// The functions that turn a number of the lattice into a sample, and a
// momentum into a linear spectrum, on the GPU. They follow batch.c, so the
// GPU and the processor place the same points (source/README.md, sections
// The lattice rule, The importance grid and The linear spectrum as a table).
// ============================================================================

// ---------------------------------------------------------------------------
// The linear spectrum P(k) in 64 bits, on the straight lines of ln P against
// ln k between the rows of the input table (spectrum_double of
// structs_cuda.h)
//
// The row. The input rows are evenly spaced in ln k, so the row below ln k
// follows by arithmetic, i = floor((ln k - logk0)/dk), without a search. It
// is clamped to 0 ... max_idx, so the first and the last line continue
// outside the table. In the code, x = ln k - logk0, and x - i dk is
// ln k - ln k_i.
//
// The pair. Row i is a double2, a struct of two doubles that the GPU reads
// in one access: row.x = P_i [(Mpc/h)^3] and row.y = d ln P/d ln k from row
// i to row i + 1.
//
// The step. u = (ln k - ln k_i) d ln P/d ln k is the change of ln P from
// row i, and P(k) = P_i exp(u). This u is a local name of the exponent, not
// the lattice coordinate. For |u| <= MAX_HORNER = 0.1, exp(u) is its
// Taylor series up to u^8, in the Horner form. fma(a, b, c) computes a b + c
// with one rounding, so each fma multiplies by u and adds the next
// coefficient:
//
//   exp(u) = 1 + u (1 + u (1/2 + u (1/6 + ... + u (1/5040 + u/40320)))).
//
// The first term left out is u^9/9!, at most 2.8e-15. For a larger |u|, far
// outside the table or between two rows of a steep spectrum, the function
// calls exp.
//
// Example. With logk0 = ln 1e-4 = -9.2103 and dk = 0.01, ln k = ln 0.1 =
// -2.3026 gives x = 6.9078 and the row i = 690. With a slope of -1.5, u =
// (6.9078 - 6.90) times (-1.5) = -0.012, so the polynomial applies.
//
// __ldg reads through the read-only cache of the GPU, a small fast memory
// of each SM for data that no thread writes during the stage. The rows
// never change during a stage, and many threads read the same rows.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   spec - the spectrum in 64 bits
//   logk - ln k, k in h/Mpc
//
// Returns:
//   P(k) [(Mpc/h)^3]
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double linear_spectrum_double(
    const spectrum_double& spec,  // the spectrum in 64 bits
    const double logk             // ln k, k in h/Mpc
  )
{
  const double x = logk - spec.logk0;
  int i = (int) floor(x*spec.inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec.max_idx) ? spec.max_idx : i;
  const double2 row = __ldg(&spec.row[i]);
  const double u    = (x - (double) i*spec.dk)*row.y;  // change of ln P
  if (fabs(u) > MAX_HORNER) {
    return row.x*exp(u);
  }
  double e = fma(u, 1.0/40320.0, 1.0/5040.0);
  e = fma(u, e, 1.0/720.0);
  e = fma(u, e, 1.0/120.0);
  e = fma(u, e, 1.0/24.0);
  e = fma(u, e, 1.0/6.0);
  e = fma(u, e, 0.5);
  e = fma(u, e, 1.0);
  e = fma(u, e, 1.0);
  return row.x*e;
}

// ---------------------------------------------------------------------------
// ln P(k) in 32 bits, on the same straight lines as linear_spectrum_double
//
// The 32-bit rows hold ln P, so the line itself gives the result, ln P_i +
// (ln k - ln k_i) d ln P/d ln k, without exp: row.x = ln P_i and row.y the
// slope. The products of several spectra and volumes can leave the range
// of a float, so the 32-bit stages start from logarithms:
//   - two loops add the logarithms of all factors and call one exponential
//     (sample_value_float);
//   - the bispectrum takes the exponential of each spectrum and multiplies
//     it by the factor scale of the triangle (bispectrum_value_float).
//
// __float2int_rd(x) converts x to an int and rounds down, as floor does, in
// one instruction. fmaf is fma for floats.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   spec - the spectrum in 32 bits
//   logk - ln k, k in h/Mpc
//
// Returns:
//   ln P(k), P in (Mpc/h)^3
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float ln_spectrum_float(
    const spectrum_float& spec,  // the spectrum in 32 bits
    const float logk             // ln k, k in h/Mpc
  )
{
  const float x = logk - spec.logk0;
  int i = __float2int_rd(x*spec.inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec.max_idx) ? spec.max_idx : i;
  const float2 row = __ldg(&spec.row[i]);
  return fmaf(x - (float) i*spec.dk, row.y, row.x);
}

// ---------------------------------------------------------------------------
// Coordinate d of point idx of replicate r, in (0, 1), the formula of
// lattice_points in batch.c (source/README.md, section The lattice rule)
//
// Integers as fractions. A uint64_t n stands for the fraction n/2^64. The
// point is frac(shift + idx alpha), and in this form the sum
// shift + idx*alpha needs no modulo: an unsigned integer that overflows
// drops its carry, and the dropped carry is the integer part.
//
// The double. The top 52 bits of the position, plus half a step, times 2^-52
// give a double strictly between 0 and 1. Example: position = 2^63, the
// fraction 0.5, gives (2^51 + 0.5) 2^-52 = 0.5 + 2^-53.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   lattice - steps and shifts of the lattice
//   r       - replicate, 0 ... CUDEFT_NREP - 1
//   idx     - number of the point
//   d       - axis
//
// Returns:
//   coordinate d of the point, in (0, 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double lattice_point_double(
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const int r,                    // replicate
    const uint64_t idx,             // number of the point
    const int d                     // axis
  )
{
  const uint64_t position = lattice.shift[r][d] + idx*lattice.alpha[d];
  return ((double) (position >> 12) + 0.5)*(1.0/4503599627370496.0);  // 2^-52
}

// ---------------------------------------------------------------------------
// The variable of the coordinate u through the importance grid of one axis
// (source/README.md, section The importance grid)
//
// The 64 cells of the grid have equal widths in u and different widths in
// the variable. u falls in the cell c = floor(64 u), and the map is linear
// inside the cell, from edge[c] to edge[c + 1]:
//
//   x = edge[c] + (64 u - c) width,   jacobian = dx/du = 64 width,
//
// with width = edge[c + 1] - edge[c]. A narrow cell thus receives as many
// points as a wide one, and more points fall where the integrand is large.
//
// u stays below 1 here: lattice_point_double gives at most 1 - 2^-53, and
// so does the mirror point 1 - u of sum_one_loop. The clamp to cell 63 is
// only a guard, as in map_axis of batch.c.
//
// Example. On a uniform grid, every width is 1/64: x = u and jacobian = 1.
//
// Side effects: writes *cell and *jacobian. Thread safety: any thread may
// call it.
//
// Parameters:
//   edge     - the edges of the axis [CUDEFT_GRID_NCELLS + 1]
//   u        - the coordinate, in (0, 1)
//   cell     - output: c
//   jacobian - output: dx/du
//
// Returns:
//   the variable x, in [0, 1]
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double map_axis_double(
    const double* edge,        // [CUDEFT_GRID_NCELLS + 1]
    const double u,            // the coordinate, in (0, 1)
    int* cell,                 // output
    double* jacobian           // output
  )
{
  const double s = u*(double) CUDEFT_GRID_NCELLS;
  int c = (int) s;
  c = (c >= CUDEFT_GRID_NCELLS) ? CUDEFT_GRID_NCELLS - 1 : c;
  const double low   = edge[c];
  const double width = edge[c + 1] - low;
  *cell     = c;
  *jacobian = width*(double) CUDEFT_GRID_NCELLS;
  return fma(s - (double) c, width, low);
}

// ---------------------------------------------------------------------------
// The point idx of replicate r through the importance grid on all ndim axes,
// in 64 bits: the variables x, their cells, and the product of the
// Jacobians of the axes
//
// ndim is 5 or 3 at the calls, a literal. After the inlining, the loop count
// is a constant, so #pragma unroll writes one copy of the body for each
// axis, and x and cell stay in registers.
//
// Side effects: writes x, cell and *jacobian. Thread safety: any thread may
// call it.
//
// Parameters:
//   ndim     - number of variables, 5 (two loops) or 3 (bispectrum)
//   lattice  - steps and shifts of the lattice
//   grid     - the importance grid
//   r        - replicate
//   idx      - number of the point
//   x        - output: the variables [ndim]
//   cell     - output: the cell of each axis [ndim]
//   jacobian - output: the product of the Jacobians of the axes
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void map_point_double(
    const int ndim,            // a literal at every call unrolls the loop
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const cudeft_grid& grid,   // the importance grid
    const int r,               // replicate
    const uint64_t idx,        // number of the point
    double* x,                 // output [ndim]
    int* cell,                 // output [ndim]
    double* jacobian           // output
  )
{
  *jacobian = 1.0;
  // One iteration: axis d, its coordinate on the lattice and its map.
  #pragma unroll
  for (int d=0; d<ndim; d++) {
    double factor = 1.0;
    x[d] = map_axis_double(grid.edge[d],
                           lattice_point_double(lattice, r, idx, d), &cell[d],
                           &factor);
    *jacobian *= factor;
  }
}

// ---------------------------------------------------------------------------
// The same point in 32 bits, from the upper 24 bits of its position
//
// The position on the lattice is the same 64-bit integer as in
// lattice_point_double. Its upper 24 bits, plus half a step, times 2^-24
// give the coordinate u, the 24 significant bits of a float. The 32-bit and
// the 64-bit sample of one point therefore lie close together, so the
// correction compares the same point in two precisions.
//
// The rounding of the half step. The sum upper + 0.5 needs 25 bits and
// rounds for upper >= 2^23, that is for u >= 1/2: it becomes upper or
// upper + 1, an end of the step. For the largest upper, 2^24 - 1, it rounds
// up to 2^24, and u is 1. The clamp of the cell then keeps c = 63, and x is
// the last edge, 1.
//
// The difference of the two coordinates u of one point. The 64-bit u is the
// middle of a step of 2^-52 that lies inside the step of 2^-24 of the
// 32-bit u:
//   - below u = 1/2, the 32-bit u is the middle of its step: less than
//     2^-25 = 3e-8 away;
//   - from u = 1/2 on, it is an end of its step: less than 2^-24 = 6e-8.
// The grid stretches the difference by dx/du, at most 64, in the variable
// x. It matters for the test at each k of sample_value_float (structs_cuda.h,
// next to RANGE_MARGIN).
//
// The cells are not returned: the 32-bit stages never adapt the grid.
//
// Side effects: writes x and *jacobian. Thread safety: any thread may call
// it.
//
// Parameters:
//   ndim     - number of variables, 5 (two loops) or 3 (bispectrum)
//   lattice  - steps and shifts of the lattice
//   grid     - the importance grid in 32 bits
//   r        - replicate
//   idx      - number of the point
//   x        - output: the variables [ndim]
//   jacobian - output: the product of the Jacobians of the axes
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void map_point_float(
    const int ndim,            // a literal at every call unrolls the loop
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const grid_float& grid,    // the importance grid in 32 bits
    const int r,               // replicate
    const uint64_t idx,        // number of the point
    float* x,                  // output [ndim]
    float* jacobian            // output
  )
{
  *jacobian = 1.0f;
  // One iteration: axis d. The same steps as map_axis_double, in 32 bits.
  #pragma unroll
  for (int d=0; d<ndim; d++) {
    const uint64_t position = lattice.shift[r][d] + idx*lattice.alpha[d];
    const uint32_t upper    = (uint32_t) (position >> 40);
    const float u = ((float) upper + 0.5f)*(1.0f/16777216.0f);  // 2^-24
    const float s = u*(float) CUDEFT_GRID_NCELLS;
    int c = __float2int_rd(s);
    c = (c >= CUDEFT_GRID_NCELLS) ? CUDEFT_GRID_NCELLS - 1 : c;
    const float low   = grid.edge[d][c];
    const float width = grid.edge[d][c + 1] - low;
    x[d]       = fmaf(s - (float) c, width, low);
    *jacobian *= width*(float) CUDEFT_GRID_NCELLS;
  }
}

// ============================================================================
// [SECTION] SUMS OF A BLOCK OF THREADS
//
// t is the number of a thread in its block, lane = t % WARP its number in its
// warp, and t/WARP the number of the warp. Shared arrays belong to the block.
//
// Three levels. The values of the samples reach the sums of the GPU in three
// steps:
//   1. warp_sum adds the values of the 32 lanes of a warp, in a fixed tree;
//   2. lane 0 of each warp adds the total to its column of the shared array
//      block, and add_block adds the WARPS_PER_BLOCK = 4 columns in a fixed
//      order;
//   3. thread j of the block adds the total of sum j to the sums in GPU
//      memory with one atomicAdd; a block of the bispectrum has one sum,
//      which thread 0 adds.
// Steps 1 and 2 have a fixed order. Step 3 adds the blocks in the order in
// which they finish, which changes from run to run. The stages of the list
// skip steps 2 and 3: their warps add to GPU memory (add_listed).
//
// Why not one atomicAdd for each value. An atomicAdd on one address waits
// for the one before it. One addition for each block, instead of one for
// each sample and k, keeps these waits few.
// ============================================================================

// ---------------------------------------------------------------------------
// Copy a struct, or its first bytes, to shared memory. Every thread copies
// every THREADS_PER_BLOCK-th word.
//
// The words. The struct is copied as 32-bit words: thread t copies the words
// t, t + 128, t + 256, ... Neighboring threads read neighboring words, so a
// warp reads 32 neighbors at once. bytes must be a multiple of 4, and both
// addresses aligned to 4 bytes. Every struct copied here holds only 4-byte
// and 8-byte numbers, so its size is a multiple of 4: grid_float, for
// example, has 5 x 65 x 4 = 1300 bytes.
//
// The callers pass fewer bytes to copy only the axes of the grid that they
// use, such as 2*sizeof(grid.edge[0]) for the two axes of one loop.
//
// The caller must call __syncthreads() afterwards, before any thread reads
// the copy.
//
// Side effects: writes its words of target. Thread safety: every thread of
// the block calls it with its own t.
//
// Parameters:
//   target - the copy, in shared memory
//   source - the struct, in GPU memory
//   bytes  - number of bytes, a multiple of 4
//   t      - number of the thread in its block
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void load_shared(
    void* target,              // shared
    const void* source,        // in GPU memory
    const int bytes,           // a multiple of 4
    const int t                // number of the thread in its block
  )
{
  uint32_t* to         = (uint32_t*) target;
  const uint32_t* from = (const uint32_t*) source;
  for (int i=t; i<bytes/4; i+=THREADS_PER_BLOCK) {
    to[i] = __ldg(&from[i]);
  }
}

// ---------------------------------------------------------------------------
// Set n doubles of shared memory to zero. Thread t clears the elements t,
// t + 128, ..., as in load_shared. n = 0 does nothing: the stages pass 0 for
// the cells when they do not adapt the grid. The caller must call
// __syncthreads() afterwards.
//
// Side effects: writes its elements of target. Thread safety: every thread
// of the block calls it with its own t.
//
// Parameters:
//   target - the array, in shared memory [n]
//   n      - number of elements
//   t      - number of the thread in its block
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void clear_shared(
    double* target,            // shared [n]
    const int n,               // number of elements
    const int t                // number of the thread in its block
  )
{
  for (int i=t; i<n; i+=THREADS_PER_BLOCK) {
    target[i] = 0.0;
  }
}

// ---------------------------------------------------------------------------
// The sum of one value of each of the 32 lanes of a warp, in lane 0
//
// The tree. __shfl_down_sync(mask, v, d) gives lane l the value v of lane
// l + d. After the step d = 16, lane l < 16 holds v_l + v_(l+16); after
// d = 8, lane l < 8 holds the sum of four values; after d = 1, lane 0 holds
// the sum of all 32. A lane l + d beyond 31 gives lane l its own value, so
// the upper lanes end with numbers that are not sums of the warp. Lane 0
// never depends on them, and the callers read lane 0 only.
//
// The order of the additions is fixed, so the same 32 values give the same
// bits in every run. Every lane of the warp must call the function.
//
// Side effects: none. Thread safety: all 32 lanes of a warp call it
// together.
//
// Parameters:
//   value - the value of this lane
//
// Returns:
//   the sum of the warp, in lane 0 only
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double warp_sum(double value)
{
  value += __shfl_down_sync(WHOLE_WARP, value, 16);
  value += __shfl_down_sync(WHOLE_WARP, value, 8);
  value += __shfl_down_sync(WHOLE_WARP, value, 4);
  value += __shfl_down_sync(WHOLE_WARP, value, 2);
  value += __shfl_down_sync(WHOLE_WARP, value, 1);
  return value;                // the sum of the warp, in lane 0 only
}

// ---------------------------------------------------------------------------
// Count the lanes of a warp whose sample has a nonzero value
//
// __ballot_sync gives every lane the 32-bit mask whose bit l is is_hit of
// lane l. Lane 0 adds the number of bits that are 1 (__popc) to *hits with
// one atomicAdd, and only if some bit is 1. The count is an integer, so the
// order of the additions does not change it.
//
// finish_round reads the counts: an integral with zero error leaves the
// active list only if some sample of replicate 0 gave it a nonzero value
// (the rule is in finish_round; bucket_arrays of structs_cuda.h holds the
// counts). It only tests for a count above 0. In the mixed two-loop sum a
// correction point counts twice, once in each stage.
//
// Side effects: adds to *hits. Thread safety: all 32 lanes of a warp call it
// together.
//
// Parameters:
//   is_hit - 1 if the sample of this lane has a nonzero value
//   hits   - the count, in GPU memory
//   lane   - number of the thread in its warp
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void count_hits(
    const int is_hit,          // 1 if the sample has a nonzero value
    unsigned int* hits,        // the count, in GPU memory
    const int lane             // number of the thread in its warp
  )
{
  const unsigned int mask = __ballot_sync(WHOLE_WARP, is_hit);
  if (0 == lane && 0u != mask) {
    atomicAdd(hits, __popc(mask));
  }
}

// ---------------------------------------------------------------------------
// Add the sums of the warps of a block to the sums on the GPU
//
// The layout. block[j][w] is the total of warp w for the sum j, so the four
// totals of sum j are neighbors: block + j*WARPS_PER_BLOCK. Thread t < n adds
// the four of sum t in a fixed order, warp[0] + warp[1] + warp[2] + warp[3],
// and adds the result to sums[t] with one atomicAdd. A total of zero is not
// added, which saves atomic additions in blocks that no sample reached.
//
// The __syncthreads() at the start waits until every warp has written its
// totals. Every thread of the block must therefore call the function, also
// the threads without a sum. The four terms in a row hold for
// WARPS_PER_BLOCK = 4 only (structs_cuda.h).
//
// Example. A bucket of nk = 10 wavenumbers: threads 0 to 9 each add one
// wavenumber, and threads 10 to 127 only wait at the barrier.
//
// Side effects: adds to sums[0 ... n-1]. Thread safety: every thread of the
// block calls it together; the atomic additions make it safe for many
// blocks at once.
//
// Parameters:
//   sums  - the sums in GPU memory [n]
//   block - the totals of the warps, in shared memory [n][WARPS_PER_BLOCK]
//   n     - number of sums, at most THREADS_PER_BLOCK
//   t     - number of the thread in its block
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void add_block(
    double* sums,              // [n]
    const double* block,       // shared [n][WARPS_PER_BLOCK]
    const int n,               // at most THREADS_PER_BLOCK
    const int t                // number of the thread in its block
  )
{
  __syncthreads();
  if (t < n) {
    const double* warp = block + t*WARPS_PER_BLOCK;
    const double total = warp[0] + warp[1] + warp[2] + warp[3];
    if (0.0 != total) {
      atomicAdd(&sums[t], total);
    }
  }
}

// ---------------------------------------------------------------------------
// Add the weights of the cells of a block to those on the GPU
//
// During a round that adapts the grid, the threads of a block add the
// weight of each sample to the cells of the shared array, with atomicAdd on
// shared memory. This function then adds every nonzero cell to the GPU
// memory: thread t takes the cells t, t + 128, ...
//
// It has no __syncthreads() of its own. The stages call it right after
// add_block, whose barrier already waits for every weight of the block.
//
// Side effects: adds to cells. Thread safety: every thread of the block
// calls it together, after add_block.
//
// Parameters:
//   cells - the weights in GPU memory [ndim][CUDEFT_GRID_NCELLS]
//   block - the weights of the block, in shared memory, of the same size
//   ndim  - number of axes
//   t     - number of the thread in its block
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void add_block_cells(
    double* cells,             // [ndim*CUDEFT_GRID_NCELLS]
    const double* block,       // shared, of the same size
    const int ndim,            // number of axes
    const int t                // number of the thread in its block
  )
{
  for (int i=t; i<ndim*CUDEFT_GRID_NCELLS; i+=THREADS_PER_BLOCK) {
    if (0.0 != block[i]) {
      atomicAdd(&cells[i], block[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// Append the samples of a warp that need a 64-bit value to the list. Lane 0
// reserves the places of all of them.
//
// The steps:
//   1. __ballot_sync gives every lane the mask of the lanes with a sample for
//      the list. A warp without one returns at once: the mask is the same in
//      every lane, so the whole warp takes this branch.
//   2. Lane 0 raises the length *nlisted by the number of these lanes with
//      one atomicAdd, which returns the length before the addition: the
//      first place of the warp.
//   3. __shfl_sync hands this place from lane 0 to every lane.
//   4. A lane with a sample writes its item at the first place plus the
//      number of such lanes below it, __popc(mask & ((1 << lane) - 1)).
//
// Example. Lanes 0, 1 and 3 have a sample for the list, mask = 0b1011, and
// the list holds 100 items. Lane 0 reserves places 100 to 102. Lane 0 writes
// at 100 + 0, lane 1 at 100 + popc(0b1) = 101, lane 3 at 100 + popc(0b011) =
// 102.
//
// The order of the list depends on the order in which the warps reach step
// 2, which changes from run to run. Each item names its own point, so the
// list gives the same samples in any order. No test checks the length
// against MAX_LISTED: the callers size their chunks so that the list holds
// every sample (structs_cuda.h).
//
// Side effects: writes listed and adds to *nlisted. Thread safety: all 32
// lanes of a warp call it together; the atomic addition makes it safe for
// many warps at once.
//
// Parameters:
//   is_listed - 1 if the sample of this lane goes to the list
//   item      - the item of the sample (ITEM_R_SHIFT, ITEM_SLOT_SHIFT)
//   listed    - the list, in GPU memory [MAX_LISTED]
//   nlisted   - its length, in GPU memory
//   lane      - number of the thread in its warp
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void append_listed(
    const int is_listed,       // 1 if the sample goes to the list
    const uint64_t item,       // the point and its replicate or slot
    uint64_t* listed,          // the list [MAX_LISTED]
    unsigned int* nlisted,     // its length
    const int lane             // number of the thread in its warp
  )
{
  const unsigned int mask = __ballot_sync(WHOLE_WARP, is_listed);
  if (0u == mask) {
    return;
  }
  unsigned int place = 0;
  if (0 == lane) {
    place = atomicAdd(nlisted, (unsigned int) __popc(mask));
  }
  place = __shfl_sync(WHOLE_WARP, place, 0);
  if (is_listed) {
    listed[place + __popc(mask & ((1u << lane) - 1u))] = item;
  }
}

// ---------------------------------------------------------------------------
// Add a value of each thread of a warp to its sum. Almost always all threads
// have the same sum, and one of them adds the total.
//
// The stages of the list call it. Neighboring items of the list belong
// almost always to one replicate or slot, so the 32 lanes almost always add
// to one sum. Then warp_sum adds the values and lane 0 makes one atomicAdd.
// Otherwise every lane with a nonzero value adds its own.
//
// is_same_sum comes from __all_sync and is the same in all lanes, so the
// whole warp takes one branch, and warp_sum has all 32 lanes.
//
// Side effects: adds to *sum. Thread safety: all 32 lanes of a warp call it
// together.
//
// Parameters:
//   sum         - the sum of this lane, in GPU memory
//   value       - the value of this lane
//   is_same_sum - 1 if sum is the same in all lanes
//   lane        - number of the thread in its warp
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void add_listed(
    double* sum,               // the sum of this lane, in GPU memory
    const double value,        // the value of this lane
    const int is_same_sum,     // 1 if sum is the same in all lanes
    const int lane             // number of the thread in its warp
  )
{
  if (is_same_sum) {
    const double total = warp_sum(value);
    if (0 == lane && 0.0 != total) {
      atomicAdd(sum, total);
    }
  } else if (0.0 != value) {
    atomicAdd(sum, value);
  }
}

// ============================================================================
// [SECTION] STAGES OF THE POWER SPECTRUM
//
// In the stages that add points (sum_one_loop, sum_two_loops and
// sum_two_loops_32bit), blockIdx.y is the replicate, and the threads of the
// blocks in x share the points first ... first + npoints - 1. Each thread
// adds samples of them. sum_two_loops_listed instead gives each thread one
// item of the list (see its header).
//
// Which points a thread adds. Thread T = blockIdx.x*THREADS_PER_BLOCK +
// threadIdx.x adds the points first + T*samples + i, for i = 0 ... samples-1.
// Example: with samples = 4, thread 0 adds the points first ... first + 3,
// thread 1 the points first + 4 ... first + 7, and thread 0 of block 1 starts
// at first + 512. A point at or beyond first + npoints adds nothing, but its
// thread still takes part in the functions of its warp.
//
// What each stage that adds points does:
//   1. copy the bucket and the grid from GPU memory to shared memory;
//   2. for each point: place the sample, compute its kernels once, then its
//      value at every active k of the bucket;
//   3. add the values of a warp (warp_sum) to the shared totals, k by k;
//   4. add the totals of the block to g->sums (add_block), and, in a round
//      that adapts the grid, the weights of the cells (add_block_cells).
// The sums g->sums of replicate r start at g->sums + r*nk: the layout is
// [CUDEFT_NREP][nk], with nk the active wavenumbers.
//
// The value of a sample at one k is its contribution to the sum of its
// replicate: the integrand times the volume of the sample. The mean of the
// values of a replicate estimates the integral (source/README.md, section
// Replicates and errors).
// ============================================================================

// ---------------------------------------------------------------------------
// P22, P13 and quad: variables ln r and mu, each point with its mirror point
//
// The variables (source/README.md, sections The power spectrum at one loop
// and Open momenta and their regions):
//   - x on axis 0 gives ln r = lnr_lo + L x, with r = q/k on the range of
//     the bucket;
//   - the lattice coordinate u on axis 1 gives mu in [0, 1], the variable
//     of the cosine: the branches minus and plus of kernels_one_loop map it
//     to the cosine c of q with k. The angle around k needs no variable:
//     the integrand does not depend on it.
// kernels_one_loop of ../spt_kernels.h returns the factors of P(k) (closed,
// P13) and of P(|k - r|) and P(|k + r|) (minus and plus, P22 or quad), with
// the logarithms of the open momenta.
//
// The mirror point, the map of 1 - u. Each point is evaluated at mu_a =
// map(u) and at mu_b = map(1 - u), each with the Jacobian of its own cell.
// The two values are two estimates of the same integral, and their errors
// partly cancel. The factor 0.5 of front makes the pair count as one
// sample. The weight for the grid goes to the cell of u only, as in batch.c.
//
// The factors of front. front = 0.5/(2 pi^2) = 1/(4 pi^2), read as three
// factors, as in fill_one_loop of batch.c (source/README.md, section The
// variables of the samples):
//   - 1/(4 pi^2), the measure int_q = k^3/(4 pi^2) int r^3 d(ln r)
//     int_{-1}^{1} dc, with c the cosine of q with k;
//   - 2, because mu in [0, 1] stands for all cosines: the closed term is
//     even in the cosine, and the two branches of the open terms cover the
//     region |k - q| > q, which counts twice;
//   - 1/2 for the mirror pair, whose sum counts twice.
//
// J = front L J_r r^3 is the volume of the sample on the axis of ln r. The
// Jacobians of mu, J_a and J_b, multiply the kernels of their point, and
// k^3 of each wavenumber turns the volume into (h/Mpc)^3.
//
// The value at wavenumber j, with q = k r inside [q_min, lambda]:
//
//   value = J k^3 P(q) [(closed_a + closed_b) P(k)
//           + minus P(|k - q|) + plus P(|k + q|) at mu_a and at mu_b].
//
// Each branch places q at its own cosine (kernels_one_loop). The code finds
// each P(|k -+ q|) at ln k + ln_minus or ln k + ln_plus: the kernels return
// the logarithms of the open momenta in units of k.
//
// The open momenta are not tested against the cutoff: lambda limits the loop
// momentum q only.
//
// The weight of the sample for the grid is the sum over the wavenumbers of
// value^2 adapt_w, with adapt_w = 1/max((allowed error)^2, 1e-60)
// (cudeft_adapt_weight), or 1/max(P(k)^2, 1e-30) in the first round that
// adapts the grid (cudeft_fill_bucket with NULL). The floors keep the
// weight finite where the allowed error or P(k) is 0. In the main rounds,
// replicate 0 counts the nonzero values instead (count_hits).
//
// Side effects: adds to g->sums, and to g->cells (do_adapt = 1) or g->hits
// (do_adapt = 0, replicate 0). Thread safety: a stage; its blocks add with
// atomicAdd.
//
// Parameters:
//   is_quad  - 1 for quad, 0 for P22 + P13
//   spec     - the spectrum in 64 bits
//   g        - the GPU memory of the bucket
//   lattice  - steps and shifts of the lattice of this round
//   first    - first point of each replicate
//   npoints  - number of points of each replicate
//   samples  - points of each thread, FEW_SAMPLES or MANY_SAMPLES
//   do_adapt - 1 to fill the cells, 0 to fill the hits
// ---------------------------------------------------------------------------
static __global__ void sum_one_loop(
    const int is_quad,         // 1 for quad, 0 for P22 + P13
    const spectrum_double spec,  // the spectrum in 64 bits
    bucket_arrays* g,          // reads bucket and grid, adds to sums, and to
                               // cells or hits
    const cudeft_lattice lattice,  // the lattice of this round
    const uint64_t first,      // first point of each replicate
    const uint64_t npoints,    // points of each replicate
    const int samples,         // points of each thread
    const int do_adapt         // 1 to fill cells, 0 to fill hits
  )
{
  // --- 1. THE BUCKET AND THE GRID IN SHARED MEMORY ---
  // The bucket, the first two axes of the grid, the totals of the warps
  // [k][warp] and the weights of the cells [axis][cell], once for the block.
  // The grid array has room for five axes; only axes 0 and 1 are copied.
  // The barrier after the copies lets every thread read them; the barrier
  // after the clears keeps the zeros ahead of the first addition.
  __shared__ gpu_bucket shared;
  __shared__ cudeft_grid grid;
  __shared__ double block[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];
  __shared__ double cells[2*CUDEFT_GRID_NCELLS];
  const int t    = threadIdx.x;
  const int lane = t % WARP;
  const int r    = blockIdx.y;
  load_shared(&shared, &g->bucket, sizeof(shared), t);
  load_shared(&grid, &g->grid, 2*sizeof(grid.edge[0]), t);
  __syncthreads();
  const cudeft_bucket& bucket = shared.b;
  const int nk                = bucket.nk;
  clear_shared(&block[0][0], nk*WARPS_PER_BLOCK, t);
  clear_shared(cells, do_adapt ? 2*CUDEFT_GRID_NCELLS : 0, t);
  __syncthreads();

  // --- 2. THE SAMPLES OF THIS THREAD ---
  // One iteration: one point and its mirror. It places the sample, computes
  // the kernels of both, and then adds the value at every k (step 3).
  // thread is a 64-bit number because thread*samples can pass 2^32 for a
  // large n_calls; the stages of the list need only 32 bits.
  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  const double front    = 0.5/(2.0*CUDEFT_PI*CUDEFT_PI);
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const int is_active   = (offset < npoints);
    one_loop_double a = {0.0};  // kernels at mu_a, times its Jacobian
    one_loop_double b = {0.0};  // kernels at the mirror mu_b
    int cell[2] = {0, 0};       // cells of the point on axes 0 and 1
    double lnr  = 0.0;          // ln r of the sample
    double J    = 0.0;          // volume of the sample, without k^3
    if (is_active) {
      const uint64_t idx = first + offset;
      int mirror_cell    = 0;  // not used: the weight goes to the cell of u
      double J_r = 0.0;
      double J_a = 0.0;
      double J_b = 0.0;
      const double u_r  = lattice_point_double(lattice, r, idx, 0);
      const double u    = lattice_point_double(lattice, r, idx, 1);
      const double x    = map_axis_double(grid.edge[0], u_r, &cell[0], &J_r);
      const double mu_a = map_axis_double(grid.edge[1], u, &cell[1], &J_a);
      const double mu_b = map_axis_double(grid.edge[1], 1.0 - u, &mirror_cell,
                                          &J_b);
      lnr = fma(bucket.L, x, bucket.lnr_lo);
      const double q  = exp(lnr);  // holds r = q/k; the name r is the replicate
      const double q2 = q*q;
      a = kernels_one_loop_double(is_quad, q, q2, mu_a);
      b = kernels_one_loop_double(is_quad, q, q2, mu_b);
      a.closed *= J_a;
      a.minus  *= J_a;
      a.plus   *= J_a;
      b.closed *= J_b;
      b.minus  *= J_b;
      b.plus   *= J_b;
      J = front*bucket.L*J_r*(q2*q);
    }

    // --- 3. THE VALUE AT EVERY ACTIVE k ---
    // One iteration: wavenumber j. All lanes run every j, also those without
    // a point, because warp_sum and count_hits need all 32 lanes. Lane 0 of
    // warp w adds the total of its warp to block[j][w]. Each warp writes its
    // own column, so this addition needs no atomicAdd.
    //
    // count_hits sits inside an if, but its condition !do_adapt && 0 == r is
    // the same in all lanes: do_adapt is an argument of the launch, and
    // r = blockIdx.y is the same for the whole block. So all 32 lanes of a
    // warp call count_hits, or none does.
    double weight = 0.0;  // sum of value^2 adapt_w over the k
    for (int j=0; j<nk; j++) {
      const double lnk = bucket.logk[j];
      const double lnq = lnk + lnr;
      double value = 0.0;
      if (is_active && lnq >= bucket.log_qmin && lnq <= bucket.log_cutoff) {
        const double P_q = linear_spectrum_double(spec, lnq);
        double inner = (a.closed + b.closed)*bucket.P_k[j];
        inner += a.minus*linear_spectrum_double(spec, lnk + a.ln_minus)
               + a.plus*linear_spectrum_double(spec, lnk + a.ln_plus);
        inner += b.minus*linear_spectrum_double(spec, lnk + b.ln_minus)
               + b.plus*linear_spectrum_double(spec, lnk + b.ln_plus);
        value   = J*bucket.k3[j]*P_q*inner;
        weight += value*value*bucket.adapt_w[j];
      }
      const double total = warp_sum(value);
      if (0 == lane) {
        block[j][t/WARP] += total;
      }
      if (!do_adapt && 0 == r) {
        count_hits(0.0 != value, &g->hits[j], lane);
      }
    }
    // atomicAdd on shared memory: the threads of the block add to the cells
    // at the same time.
    if (do_adapt && weight > 0.0) {
      atomicAdd(&cells[cell[0]], weight);
      atomicAdd(&cells[CUDEFT_GRID_NCELLS + cell[1]], weight);
    }
  }

  // --- 4. THE TOTALS OF THE BLOCK ---
  add_block(g->sums + r*nk, &block[0][0], nk, t);
  if (do_adapt) {
    add_block_cells(g->cells, cells, 2, t);
  }
}

// ---------------------------------------------------------------------------
// A sample of two loops in 64 bits: what its value at every k needs. The
// kernels depend only on the momenta in units of k, so one sample serves
// every wavenumber of the bucket.
// ---------------------------------------------------------------------------
typedef struct
{
  double lnr1;                 // ln r1, see momenta_double
  double lnr2;                 // ln r2
  double jacobian;             // volume of the sample, without k^6
  two_loops_double kernel;     // the kernels of the four terms
} sample_double;

// ---------------------------------------------------------------------------
// Place the point idx of replicate r as a sample of two loops in 64 bits,
// with its kernels and its volume (source/README.md, sections The power
// spectrum at two loops and The two-loop samples)
//
// Returns 0, without the kernels, if the sample is out of range at every k
// by the test below, else 1. A sample that passes can still add 0 at every
// k; sample_value_double then returns 0.
//
// The test of the range. The wavenumbers of the bucket are sorted, so
// logk[nk - 1] is the largest one and logk[0] the smallest. If even the
// largest k gives q1 = k r1 below q_min, or even the smallest k gives
// q2 = k r2 above lambda, no wavenumber can use the sample. The kernels,
// the longest part of the work, are then skipped.
//
// When it fires. The range of ln r of the bucket ends exactly at these
// limits (cudeft_fill_bucket), so in exact numbers the test never fires. It
// fires only by rounding, at x within a few roundings of 0 or 1
// (structs_cuda.h, next to RANGE_MARGIN). The test at each k
// (sample_value_double) drops the samples that one wavenumber cannot use.
//
// The measure. front = 0.5/(4 pi^4). 1/(4 pi^4) is d^3q1 d^3q2/(2 pi)^6
// for a unit volume of the five variables x, without L^2 r1^3 r2^3 and k^6.
// The angles give 2 pi (the free angle of r1 around k), 2 (phi in [0, pi]),
// 2 (mu1 in [0, 1]), 2 (d mu2 = 2 dx[3]) and pi (d phi = pi dx[4]):
// 16 pi^2/(2 pi)^6 = 1/(4 pi^4) (source/README.md, section The two-loop
// samples).
//
// The half. The 0.5 counts the half r1 <= r2 of the sorted pair once, and
// every kernel carries twice the factor that it has on all momenta
// (place_momenta in batch_stages.h). With the range L on each of the two
// axes of ln r, the Jacobian of the grid, and r1^3 r2^3 from
// d^3q = q^3 d ln q d mu d phi:
//
//   J = front L^2 jacobian r1^3 r2^3,
//
// the volume without the factor k^6, which sample_value_double adds for
// each wavenumber. cospi(x) computes cos(pi x) without the rounding of the
// product pi x.
//
// Side effects: writes cell and, for a sample in range, *sample.
// Thread safety: any thread may call it.
//
// Parameters:
//   bucket  - the active wavenumbers
//   grid    - the importance grid
//   lattice - steps and shifts of the lattice
//   r       - replicate
//   idx     - number of the point
//   cell    - output: the cells of the point [5]
//   sample  - output: the sample
//
// Returns:
//   0 if the test of the range rejects the sample, else 1
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int make_sample_double(
    const cudeft_bucket& bucket,  // the active wavenumbers
    const cudeft_grid& grid,   // the importance grid
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const int r,               // replicate
    const uint64_t idx,        // number of the point
    int* cell,                 // output: cells of the point [5]
    sample_double* sample      // output
  )
{
  const double front = 0.5/(4.0*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI);
  double x[5];
  double jacobian;
  map_point_double(5, lattice, grid, r, idx, x, cell, &jacobian);
  const momenta_double p = place_momenta_double(bucket.lnr_lo, bucket.L, x,
                                                cospi(x[4]));
  if (bucket.logk[bucket.nk - 1] + p.lnr1 < bucket.log_qmin ||
      bucket.logk[0] + p.lnr2 > bucket.log_cutoff) {
    return 0;
  }
  sample->lnr1     = p.lnr1;
  sample->lnr2     = p.lnr2;
  sample->kernel   = kernels_two_loops_double(p.r1, p.r2, p.A, p.B, p.C);
  sample->jacobian = front*(bucket.L*bucket.L)*jacobian*(p.r1*p.r1*p.r1)
                     *(p.r2*p.r2*p.r2);
  return 1;
}

// ---------------------------------------------------------------------------
// The value of a sample of two loops at the active wavenumber j, in 64 bits
//
// With q1 = k r1 and q2 = k r2 inside [q_min, lambda]:
//
//   value = J k^6 P(q1) P(q2) [closed P(k) + sum_e P42[e] P(k s_e)
//           + sum_e P33[e] P(k s_(4+e))],
//
// with e = 0 ... 3 and s_e the open momentum of entry e, in units of k: the
// 8 entries of two_loops in ../spt_kernels.h.
//
// The terms. closed holds P51 and P33a, the terms with a closed pair. The
// loop momentum of the open pair of P42 is r1, -r1, r2 or -r2, and the four
// entries of P33b are the four signs of r1 and r2 (kernels_two_loops;
// source/README.md, section Open momenta and their regions). The kernels
// return the logarithms ln_P42[e] and ln_P33[e] of these momenta, so each
// spectrum is read at ln k plus one of them.
//
// An entry outside its region has the kernel 0, and the test 0 != P42[e]
// skips its spectrum. The test does not change the value. It saves work
// only where no lane of the warp needs the entry: a warp that the if
// divides reads the spectrum for the lanes that need it, while the others
// wait (WARPS AND LANES above).
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   spec   - the spectrum in 64 bits
//   bucket - the active wavenumbers
//   sample - the sample, from make_sample_double
//   j      - the active wavenumber
//
// Returns:
//   the value of the sample at k_j [(Mpc/h)^3], 0 outside the range
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double sample_value_double(
    const spectrum_double& spec,  // the spectrum in 64 bits
    const cudeft_bucket& bucket,  // the active wavenumbers
    const sample_double& sample,  // the sample
    const int j                // active wavenumber
  )
{
  const double lnk  = bucket.logk[j];
  const double lnq1 = lnk + sample.lnr1;
  const double lnq2 = lnk + sample.lnr2;
  if (lnq1 < bucket.log_qmin || lnq2 > bucket.log_cutoff) {
    return 0.0;
  }
  const two_loops_double& kernel = sample.kernel;
  const double P12 = linear_spectrum_double(spec, lnq1)
                     *linear_spectrum_double(spec, lnq2);
  double inner = kernel.closed*bucket.P_k[j];
  // One iteration: entry e of P42, then, in the second loop, of P33b. The
  // four values of e are literals after the unrolling.
  #pragma unroll
  for (int e=0; e<4; e++) {
    if (0 != kernel.P42[e]) {
      inner += kernel.P42[e]
               *linear_spectrum_double(spec, lnk + kernel.ln_P42[e]);
    }
  }
  #pragma unroll
  for (int e=0; e<4; e++) {
    if (0 != kernel.P33[e]) {
      inner += kernel.P33[e]
               *linear_spectrum_double(spec, lnk + kernel.ln_P33[e]);
    }
  }
  return sample.jacobian*bucket.k6[j]*(P12*inner);
}

// ---------------------------------------------------------------------------
// A sample of two loops in 32 bits. The volume is kept as its logarithm,
// like every factor of the value (sample_value_float).
// ---------------------------------------------------------------------------
typedef struct
{
  float lnr1;                  // ln r1
  float lnr2;                  // ln r2
  float ln_jacobian;           // ln of the volume, without k^6
  two_loops_float kernel;      // the kernels of the four terms
} sample_float;

// ---------------------------------------------------------------------------
// 1 if the kernels lose too many digits in 32 bits: a sum of momenta in the
// kernels is short, or the loop momenta are far from k or from each other
//
// The limits HARD_* and their reasons are in structs_cuda.h. The squared
// sums of momenta, in units of k^2, follow from R1 = r1^2, R2 = r2^2 and
// the dot products A = k.r1, B = k.r2 and C = r1.r2:
//   - |k - r1|^2 = 1 + R1 - 2A, |k -+ r2|^2 = 1 + R2 -+ 2B;
//   - |r1 -+ r2|^2 = R1 + R2 -+ 2C;
//   - |k + s1 r1 + s2 r2|^2 = 1 + R1 + R2 + 2 s1 A + 2 s2 B + 2 s1 s2 C,
//     for the four signs s1, s2 = +1 or -1.
//
// least is the smallest squared sum that an easy sample may have,
// HARD_MIN_NORM2 max(1, R2). |k + r1|^2 is not tested: mu1 >= 0, so A >= 0
// and |k + r1|^2 >= 1. That passes every sample with r2 <= HARD_MAX_R2,
// because least <= 3e-5 x 45^2 = 0.06 there; a larger r2 is hard anyway.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   p - the momenta of the sample in 32 bits
//
// Returns:
//   1 if the sample needs 64 bits, else 0
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int is_hard(const momenta_float& p)
{
  const float R1    = p.r1*p.r1;
  const float R2    = p.r2*p.r2;
  const float least = fmaxf(1.0f, R2)*HARD_MIN_NORM2;  // smallest squared sum
  const float all   = 1.0f + R1 + R2;
  const float A2    = 2.0f*p.A;
  const float B2    = 2.0f*p.B;
  const float C2    = 2.0f*p.C;
  return p.r1 < HARD_MIN_R1 ||
         p.r2 > HARD_MAX_R2 ||
         p.r2 > HARD_MAX_RATIO*p.r1 ||
         1.0f + R1 - A2 < least ||       // |k - r1|^2
         1.0f + R2 - B2 < least ||       // |k - r2|^2
         1.0f + R2 + B2 < least ||       // |k + r2|^2
         R1 + R2 - C2 < least ||         // |r1 - r2|^2
         R1 + R2 + C2 < least ||         // |r1 + r2|^2
         all - A2 - B2 + C2 < least ||   // |k - r1 - r2|^2
         all + A2 - B2 - C2 < least ||   // |k + r1 - r2|^2
         all - A2 + B2 - C2 < least ||   // |k - r1 + r2|^2
         all + A2 + B2 + C2 < least;     // |k + r1 + r2|^2
}

// ---------------------------------------------------------------------------
// Place the point idx of replicate r as a sample of two loops in 32 bits,
// and sort it: outside, hard or easy
//
// Returns SAMPLE_OUTSIDE, SAMPLE_HARD, or SAMPLE_EASY with the sample.
//
// The three types:
//   - outside: the test of the range of make_sample_double, widened by
//     RANGE_MARGIN at both ends (structs_cuda.h), rejects it. The sample
//     adds nothing. By the argument below this never happens to a point of
//     the round, so in practice only the threads beyond npoints have this
//     type (sum_two_loops_32bit);
//   - hard: is_hard is true. The caller puts it on the list;
//   - easy: the function computes the kernels in 32 bits.
//
// Why the margin. An outside sample enters neither the 32-bit sum nor the
// list, so the correction cannot repair a sample that this test drops and
// the 64-bit test keeps. structs_cuda.h shows, next to RANGE_MARGIN, that
// the margin 1e-4 rules this out:
//   - in exact numbers the test never fires: the range of ln r of the
//     bucket ends at ln q_min - ln k_max and ln lambda - ln k_min
//     (cudeft_fill_bucket), and x lies in [0, 1];
//   - in 32 bits the roundings keep the order, so ln q is never further out
//     than at x = 0 or x = 1. There it is off by at most seven roundings of
//     numbers of size at most 100: 4.2e-5. The bound 100 holds because the
//     checks bound |ln k| and ln lambda by 50 (MAX_ABS_LN of ../structs.c).
//
// The test at each k of sample_value_float has no margin. There the 32-bit
// and the 64-bit ln q of one point can differ through u, stretched by the
// grid and by L (map_point_float), and the correction measures such
// differences.
//
// The volume as a logarithm: ln J = ln(front L^2 jacobian) + 3 (ln r1 +
// ln r2), with front as in make_sample_double. __logf and __cosf are the
// faster and less exact intrinsics of CUDA (their accuracy is given before
// the inclusion of batch_stages.h).
//
// Side effects: writes *sample for an easy sample. Thread safety: any thread
// may call it.
//
// Parameters:
//   bucket  - the active wavenumbers, with the 32-bit fields
//   grid    - the importance grid in 32 bits
//   lattice - steps and shifts of the lattice
//   r       - replicate
//   idx     - number of the point
//   sample  - output: the sample, for SAMPLE_EASY
//
// Returns:
//   SAMPLE_OUTSIDE, SAMPLE_HARD or SAMPLE_EASY
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int make_sample_float(
    const gpu_bucket& bucket,  // the active wavenumbers
    const grid_float& grid,    // the importance grid in 32 bits
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const int r,               // replicate
    const uint64_t idx,        // number of the point
    sample_float* sample       // output
  )
{
  const float front =
    (float) (0.5/(4.0*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI));
  float x[5];
  float jacobian;
  map_point_float(5, lattice, grid, r, idx, x, &jacobian);
  const momenta_float p = place_momenta_float(bucket.lnr_lo, bucket.L, x,
                                              __cosf(PI_FLOAT*x[4]));
  if (bucket.logk[bucket.b.nk - 1] + p.lnr1 < bucket.log_qmin - RANGE_MARGIN ||
      bucket.logk[0] + p.lnr2 > bucket.log_cutoff + RANGE_MARGIN) {
    return SAMPLE_OUTSIDE;
  }
  if (is_hard(p)) {
    return SAMPLE_HARD;
  }
  sample->lnr1        = p.lnr1;
  sample->lnr2        = p.lnr2;
  sample->kernel      = kernels_two_loops_float(p.r1, p.r2, p.A, p.B, p.C);
  sample->ln_jacobian = __logf(front*bucket.L*bucket.L*jacobian)
                        + 3.0f*(p.lnr1 + p.lnr2);
  return SAMPLE_EASY;
}

// ---------------------------------------------------------------------------
// The value of an easy sample of two loops at the active wavenumber j, in 32
// bits: the same number as sample_value_double, up to rounding
//
// The volume J and the factors k^6, P(k) and P of both loop momenta enter as
// logarithms, whose sum stays in the range of a float.
//
// The test of the range at k_j has no margin, unlike that of
// make_sample_float. A sample that the two precisions treat differently
// here gives two different values of one point, and the correction
// measures such differences (source/cuda/README.md, section The hard
// samples and their list).
//
// A float spans about 1e-38 to 3e38. k^6 alone is 1e-24 at k = 1e-4 h/Mpc,
// and a product of several such factors can leave this range in an
// intermediate step even where the result does not. The function therefore
// adds their logarithms,
//
//   ln_front = ln J + 6 ln k + ln P(q1) + ln P(q2) + ln P(k),
//
// and calls __expf once. The open terms enter in units of P(k), as
// exp(ln P(k s_e) - ln P(k)), so the bracket inner stays near the size of
// the kernels:
//
//   value = exp(ln_front) [closed + sum_e P42[e] P(k s_e)/P(k)
//           + sum_e P33[e] P(k s_(4+e))/P(k)],
//
// with the entries of sample_value_double.
//
// A value that is not finite gives 0. The value returns as a double, so the
// sums of the stages are 64-bit numbers.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   spec   - the spectrum in 32 bits
//   bucket - the active wavenumbers, with the 32-bit fields
//   sample - the sample, from make_sample_float
//   j      - the active wavenumber
//
// Returns:
//   the value of the sample at k_j [(Mpc/h)^3], 0 outside the range
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double sample_value_float(
    const spectrum_float& spec,  // the spectrum in 32 bits
    const gpu_bucket& bucket,  // the active wavenumbers
    const sample_float& sample,  // the sample
    const int j                // active wavenumber
  )
{
  const float lnk  = bucket.logk[j];
  const float lnq1 = lnk + sample.lnr1;
  const float lnq2 = lnk + sample.lnr2;
  if (lnq1 < bucket.log_qmin || lnq2 > bucket.log_cutoff) {
    return 0.0;
  }
  const two_loops_float& kernel = sample.kernel;
  const float ln_Pk = bucket.log_Pk[j];
  float inner = kernel.closed;
  // One iteration: entry e of P42, then, in the second loop, of P33b. fmaf
  // adds P42[e] P(k s_e)/P(k) to inner with one rounding; the ratio comes
  // from the difference of the logarithms.
  #pragma unroll
  for (int e=0; e<4; e++) {
    if (0 != kernel.P42[e]) {
      const float ln_P = ln_spectrum_float(spec, lnk + kernel.ln_P42[e]);
      inner = fmaf(kernel.P42[e], __expf(ln_P - ln_Pk), inner);
    }
  }
  #pragma unroll
  for (int e=0; e<4; e++) {
    if (0 != kernel.P33[e]) {
      const float ln_P = ln_spectrum_float(spec, lnk + kernel.ln_P33[e]);
      inner = fmaf(kernel.P33[e], __expf(ln_P - ln_Pk), inner);
    }
  }
  const float ln_front = sample.ln_jacobian + 6.0f*lnk
                         + ln_spectrum_float(spec, lnq1)
                         + ln_spectrum_float(spec, lnq2) + ln_Pk;
  const float value = inner*__expf(ln_front);
  return isfinite(value) ? (double) value : 0.0;
}

// ---------------------------------------------------------------------------
// P51, P42, P33a and P33b in 64 bits
//
// The steps of sum_one_loop, with the five variables of two loops: each
// point is one sample (make_sample_double), without a mirror. The value at
// each k is sample_value_double. In a round that adapts the grid, the weight
// of a sample goes to its cell on each of the five axes.
//
// A warp without a sample in range. __any_sync tells every lane whether some
// lane of the warp has a sample in range. If none has, the whole warp skips
// the loop over the wavenumbers. The answer is the same in all lanes, so
// warp_sum and count_hits in the loop still have all 32 lanes. The test of
// the range fires only by rounding (make_sample_double), so in practice
// these are the warps whose points all lie beyond first + npoints - 1.
//
// When the stage runs (integrate_bucket):
//   - on every GPU, in the rounds that adapt the grid;
//   - in the main rounds on a GPU that is fast in 64 bits;
//   - in the main rounds on any GPU, if ln(lambda/k_max) > ln 250 for the
//     bucket (MAX_LN_CUTOFF_MIXED);
//   - in the later main rounds of a bucket where more than 55 percent of
//     the samples of the first main round were listed.
//
// Side effects: adds to g->sums, and to g->cells (do_adapt = 1) or g->hits
// (do_adapt = 0, replicate 0). Thread safety: a stage; its blocks add with
// atomicAdd.
//
// Parameters:
//   spec     - the spectrum in 64 bits
//   g        - the GPU memory of the bucket
//   lattice  - steps and shifts of the lattice of this round
//   first    - first point of each replicate
//   npoints  - number of points of each replicate
//   samples  - points of each thread, FEW_SAMPLES or MANY_SAMPLES
//   do_adapt - 1 to fill the cells, 0 to fill the hits
// ---------------------------------------------------------------------------
static __global__ void sum_two_loops(
    const spectrum_double spec,  // the spectrum in 64 bits
    bucket_arrays* g,          // reads bucket and grid, adds to sums, and to
                               // cells or hits
    const cudeft_lattice lattice,  // the lattice of this round
    const uint64_t first,      // first point of each replicate
    const uint64_t npoints,    // points of each replicate
    const int samples,         // points of each thread
    const int do_adapt         // 1 to fill cells, 0 to fill hits
  )
{
  // --- 1. THE BUCKET AND THE GRID IN SHARED MEMORY ---
  // The arrays of sum_one_loop, with all five axes of the grid and of the
  // cells: 3136 + 2600 + 2048 + 2560 bytes, about 10 kB for each block
  // (source/cuda/README.md, section The blocks of a launch).
  __shared__ gpu_bucket shared;
  __shared__ cudeft_grid grid;
  __shared__ double block[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];
  __shared__ double cells[5*CUDEFT_GRID_NCELLS];
  const int t    = threadIdx.x;
  const int lane = t % WARP;
  const int r    = blockIdx.y;
  load_shared(&shared, &g->bucket, sizeof(shared), t);
  load_shared(&grid, &g->grid, sizeof(grid), t);
  __syncthreads();
  const cudeft_bucket& bucket = shared.b;
  const int nk                = bucket.nk;
  clear_shared(&block[0][0], nk*WARPS_PER_BLOCK, t);
  clear_shared(cells, do_adapt ? 5*CUDEFT_GRID_NCELLS : 0, t);
  __syncthreads();

  // --- 2. THE SAMPLES OF THIS THREAD ---
  // One iteration: one point, its kernels, and its value at every k.
  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    sample_double sample  = {0.0};
    int cell[5]   = {0, 0, 0, 0, 0};  // cells of the point on the five axes
    int is_active = 0;                // 1 if the test of the range passes
    if (offset < npoints) {
      is_active = make_sample_double(bucket, grid, lattice, r, first + offset,
                                     cell, &sample);
    }
    if (!__any_sync(WHOLE_WARP, is_active)) {
      continue;
    }

    // --- 3. THE VALUE AT EVERY ACTIVE k ---
    // One iteration: wavenumber j, as in sum_one_loop. A lane without a
    // sample in range adds 0, but runs the loop for warp_sum and count_hits.
    // The if around count_hits is the same in all lanes, as in sum_one_loop.
    double weight = 0.0;  // sum of value^2 adapt_w over the k
    for (int j=0; j<nk; j++) {
      double value = 0.0;
      if (is_active) {
        value   = sample_value_double(spec, bucket, sample, j);
        weight += value*value*bucket.adapt_w[j];
      }
      const double total = warp_sum(value);
      if (0 == lane) {
        block[j][t/WARP] += total;
      }
      if (!do_adapt && 0 == r) {
        count_hits(0.0 != value, &g->hits[j], lane);
      }
    }
    if (do_adapt && weight > 0.0) {
      #pragma unroll
      for (int d=0; d<5; d++) {
        atomicAdd(&cells[d*CUDEFT_GRID_NCELLS + cell[d]], weight);
      }
    }
  }

  // --- 4. THE TOTALS OF THE BLOCK ---
  add_block(g->sums + r*nk, &block[0][0], nk, t);
  if (do_adapt) {
    add_block_cells(g->cells, cells, 5, t);
  }
}

// ---------------------------------------------------------------------------
// The same in 32 bits. The samples that need a 64-bit value go to the list
// g->listed.
//
// The first stage of the mixed calculation (add_two_loops_mixed; PRECISION
// at the top of this file). Each point is sorted by make_sample_float:
//   - an easy sample adds its 32-bit value g at every k to the sums;
//   - an easy sample whose number is a multiple of 64 is a correction point.
//     It adds (1 - 64) g instead, and goes to the list with the bit
//     IS_CORRECTION;
//   - a hard sample adds nothing here and goes to the list;
//   - a sample outside adds nothing.
// sum_two_loops_listed adds the 64-bit values of the list later. The item of
// a point is (r << 56) | idx (structs_cuda.h). The fields never overlap:
// idx is below max_points, at most max(2 n_calls, 65536) < 2^32
// (cudeft_make_rounds), r < 16 takes the bits 56 to 59, and IS_CORRECTION
// is bit 63.
//
// Every lane calls append_listed in every iteration, also a lane without a
// point: append_listed needs all 32 lanes.
//
// The 32-bit stages never adapt the grid, so there are no cells. The values
// are 32-bit numbers, but warp_sum, the block totals and g->sums add them in
// 64 bits.
//
// The launch bounds. __launch_bounds__(THREADS_PER_BLOCK, 4) tells the
// compiler that a block has at most 128 threads, and that 4 blocks should
// fit on one SM at once. The compiler then limits the registers of a
// thread to the number that allows this occupancy. While some warps wait
// for a result, the SM has others to run.
//
// Side effects: adds to g->sums and g->hits (replicate 0), appends to
// g->listed and raises g->nlisted. Thread safety: a stage; its blocks add with
// atomicAdd.
//
// Parameters:
//   spec    - the spectrum in 32 bits
//   g       - the GPU memory of the bucket
//   lattice - steps and shifts of the lattice of this round
//   first   - first point of each replicate
//   npoints - number of points of each replicate, at most the chunk of
//             add_two_loops_mixed
//   samples - points of each thread, FEW_SAMPLES or MANY_SAMPLES
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(THREADS_PER_BLOCK, 4)
void sum_two_loops_32bit(
    const spectrum_float spec,  // the spectrum in 32 bits
    bucket_arrays* g,          // reads bucket and grid_32bit, adds to sums,
                               // hits, listed and nlisted
    const cudeft_lattice lattice,  // the lattice of this round
    const uint64_t first,      // first point of each replicate
    const uint64_t npoints,    // points of each replicate
    const int samples          // points of each thread
  )
{
  // --- 1. THE BUCKET AND THE 32-BIT GRID IN SHARED MEMORY ---
  // The bucket with its 32-bit fields, the five axes of the 32-bit grid
  // (1300 bytes) and the totals of the warps [k][warp]. No cells: the stage
  // does not adapt the grid.
  __shared__ gpu_bucket bucket;
  __shared__ grid_float grid;
  __shared__ double block[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];
  const int t    = threadIdx.x;
  const int lane = t % WARP;
  const int r    = blockIdx.y;
  load_shared(&bucket, &g->bucket, sizeof(bucket), t);
  load_shared(&grid, &g->grid_32bit, sizeof(grid), t);
  __syncthreads();
  const int nk = bucket.b.nk;
  clear_shared(&block[0][0], nk*WARPS_PER_BLOCK, t);
  __syncthreads();

  // --- 2. THE SAMPLES OF THIS THREAD ---
  // One iteration: one point. It is sorted, listed if it needs a 64-bit
  // value, and its value at every k is added if it is easy.
  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const uint64_t idx    = first + offset;
    sample_float sample   = {0.0f};
    int type = SAMPLE_OUTSIDE;  // SAMPLE_OUTSIDE, SAMPLE_HARD or SAMPLE_EASY
    if (offset < npoints) {
      type = make_sample_float(bucket, grid, lattice, r, idx, &sample);
    }
    const int is_correction = SAMPLE_EASY == type &&
                              0 == idx % CORRECTION_STEP;
    append_listed(SAMPLE_HARD == type || is_correction,
                  (is_correction ? IS_CORRECTION : 0ULL)
                  | ((uint64_t) r << ITEM_R_SHIFT) | idx,
                  g->listed, &g->nlisted, lane);
    if (!__any_sync(WHOLE_WARP, SAMPLE_EASY == type)) {
      continue;
    }
    // --- 3. THE VALUE AT EVERY ACTIVE k ---
    // One iteration: wavenumber j. An easy lane adds g, or (1 - 64) g at a
    // correction point; the other lanes add 0 and run the loop for warp_sum
    // and count_hits. The if 0 == r around count_hits is the same in all
    // lanes, because r = blockIdx.y.
    for (int j=0; j<nk; j++) {
      double value = 0.0;
      if (SAMPLE_EASY == type) {
        value = sample_value_float(spec, bucket, sample, j);
      }
      if (is_correction) {
        value *= (double) (1 - CORRECTION_STEP);
      }
      const double total = warp_sum(value);
      if (0 == lane) {
        block[j][t/WARP] += total;
      }
      if (0 == r) {
        count_hits(0.0 != value, &g->hits[j], lane);
      }
    }
  }
  // --- 4. THE TOTALS OF THE BLOCK ---
  add_block(g->sums + r*nk, &block[0][0], nk, t);
}

// ---------------------------------------------------------------------------
// The listed samples in 64 bits, one in each thread. blockIdx.x is the only
// axis.
//
// The second stage of the mixed calculation. Thread n of the launch takes item
// n of the list, which names a replicate and a point (ITEM_R_SHIFT). It places
// the point again in 64 bits and adds its value at every k to the sum of its
// replicate, with the factor
//   - 1 for a hard sample;
//   - CORRECTION_STEP = 64 for a correction point (the bit IS_CORRECTION). The
//     factor multiplies the volume of the sample once, before the values.
//
// One item for each thread. The blocks are then small pieces of work, and the
// GPU spreads them evenly over its SMs. Copying the bucket and the grid to
// shared memory costs little next to the 64-bit kernels.
//
// One sum for a warp. A warp of sum_two_loops_32bit appends its samples next
// to each other, and all of them belong to one replicate. Neighboring items
// therefore almost always share their replicate. is_same_r tells the warp
// whether all its lanes do, and add_listed then needs one atomicAdd for each
// k instead of 32.
//
// The test of the range of make_sample_double can fire only by rounding, at
// x next to 0 or 1. It then returns 0, and the sample adds nothing, as it
// would in a calculation in 64 bits alone.
//
// Side effects: adds to g->sums and g->hits (replicate 0). Thread safety: a
// stage; its warps add with atomicAdd.
//
// Parameters:
//   spec    - the spectrum in 64 bits
//   g       - the GPU memory of the bucket, with the list
//   lattice - steps and shifts of the lattice of this round
//   nlisted - length of the list
// ---------------------------------------------------------------------------
static __global__ void sum_two_loops_listed(
    const spectrum_double spec,  // the spectrum in 64 bits
    bucket_arrays* g,          // reads bucket, grid and listed, adds to sums
                               // and hits
    const cudeft_lattice lattice,  // the lattice of this round
    const unsigned int nlisted  // length of the list
  )
{
  // --- 1. THE BUCKET AND THE GRID IN SHARED MEMORY ---
  __shared__ gpu_bucket shared;
  __shared__ cudeft_grid grid;
  const int t    = threadIdx.x;
  const int lane = t % WARP;
  load_shared(&shared, &g->bucket, sizeof(shared), t);
  load_shared(&grid, &g->grid, sizeof(grid), t);
  __syncthreads();
  const cudeft_bucket& bucket = shared.b;

  // --- 2. THE ITEM OF THIS THREAD ---
  // A warp without an item, in the last block, returns at once. It may: the
  // stage has no __syncthreads() after this point, so no other thread waits
  // for it.
  //
  // The item without the bit IS_CORRECTION holds the replicate above bit
  // ITEM_R_SHIFT and the point below it. It differs from the stored item
  // exactly when that bit was set, which marks a correction point. n has 32
  // bits, enough for a list of at most MAX_LISTED = 2^21 items.
  const unsigned int n = blockIdx.x*THREADS_PER_BLOCK + t;
  const int is_active  = (n < nlisted);
  if (!__any_sync(WHOLE_WARP, is_active)) {
    return;
  }
  sample_double sample = {0.0};
  int has_sample = 0;  // 1 if the test of the range passes
  int r          = 0;  // its replicate
  if (is_active) {
    const uint64_t item = g->listed[n] & ~IS_CORRECTION;
    const uint64_t idx  = item & ((1ULL << ITEM_R_SHIFT) - 1ULL);
    int cell[5];  // not used: the stages of the list do not adapt the grid
    r          = (int) (item >> ITEM_R_SHIFT);
    has_sample = make_sample_double(bucket, grid, lattice, r, idx, cell,
                                    &sample);
    if (item != g->listed[n]) {
      sample.jacobian *= (double) CORRECTION_STEP;
    }
  }

  // --- 3. THE VALUE AT EVERY ACTIVE k ---
  // The values go straight to g->sums, because the items of a block can
  // belong to several replicates. The threads of a warp have neighboring
  // items, which almost always belong to one replicate. A lane without an
  // item keeps r = 0 and the value 0, so it changes no sum. count_hits
  // counts the values of replicate 0 only.
  //
  // One iteration: wavenumber j; every lane adds its value to the sum of
  // its replicate at j.
  const int r_of_lane0 = __shfl_sync(WHOLE_WARP, r, 0);
  const int is_same_r  = __all_sync(WHOLE_WARP, !is_active || r == r_of_lane0);
  for (int j=0; j<bucket.nk; j++) {
    double value = 0.0;
    if (has_sample) {
      value = sample_value_double(spec, bucket, sample, j);
    }
    add_listed(&g->sums[r*bucket.nk + j], value, is_same_r, lane);
    count_hits(0 == r && 0.0 != value, &g->hits[j], lane);
  }
}

// ============================================================================
// [SECTION] STAGES OF THE BISPECTRUM
//
// In sum_bispectrum and sum_bispectrum_32bit, blockIdx.y is a slot:
// replicate slot % CUDEFT_NREP of the active triangle slot/CUDEFT_NREP.
// sum_bispectrum_listed reads the slot from the item instead. The variables
// are ln q, the cosine of q with k1, and the angle of q around k1.
//
// One integral for each triangle. A triangle is the integral of one
// bispectrum, with its own importance grid. Unlike the power spectrum, the
// sample is the loop momentum q itself, in h/Mpc, on the range from q_min to
// the cutoff lambda.
//
// Example of the slots. With 3 active triangles there are 48 slots. Slot 37
// is replicate 37 % 16 = 5 of the active triangle 37/16 = 2, the triangle
// g->active[2] of the group.
//
// Each thread adds its samples to one total, and add_threads adds the
// totals of a block to g->sums[slot]. The layout of the sums is
// [nactive][CUDEFT_NREP].
// ============================================================================

// ---------------------------------------------------------------------------
// The value of one sample of the one-loop bispectrum in 64 bits
// (source/README.md, sections The bispectrum and The bispectrum samples)
//
// The variables of the point:
//   - x[0] gives ln q = ln q_min + lnq_range x[0], with q in h/Mpc;
//   - x[1] is mu, the cosine of q with k1, in [0, 1];
//   - x[2] gives the angle phi = pi x[2] of q around k1, in [0, pi].
// q then has the component q mu along k1, and q sqrt(1 - mu^2) cos(phi) in
// the plane of the triangle.
//
// The spectra at the open momenta. P(|k_i - q|) and P(|k_i + q|) come from
// ln |k_i -+ q| = 0.5 ln |k_i -+ q|^2. A squared length that is not positive
// keeps the spectrum 0: the kernels of such a group are 0 as well
// (../spt_kernels.h; source/README.md, section The kernels as groups of
// momenta).
//
// The volume. d^3q/(2 pi)^3 = q^3 d ln q d mu d phi/(8 pi^3), with
// d ln q = (ln lambda - ln q_min) dx[0], d mu = dx[1], d phi = pi dx[2],
// and 2 for the half range of phi. So front = (ln lambda - ln q_min)/(4 pi^2)
// for a unit volume of x. sum_diagrams adds the open terms at -q for the
// negative cosines, and the closed terms once with twice their factors
// (batch_stages.h). With the Jacobian of the grid:
//
//   value = jacobian front q^3 P(q) sum_diagrams.
//
// Side effects: writes cell. Thread safety: any thread may call it.
//
// Parameters:
//   spec      - the spectrum in 64 bits
//   triangle  - the triangle, in h/Mpc
//   grid      - its importance grid
//   lnq_range - ln lambda - ln q_min
//   lattice   - steps and shifts of the lattice
//   r         - replicate
//   idx       - number of the point
//   cell      - output: the cells of the point [3]
//
// Returns:
//   the value of the sample [(Mpc/h)^6]
// ---------------------------------------------------------------------------
static __device__ __forceinline__ double bispectrum_value_double(
    const spectrum_double& spec,  // the spectrum in 64 bits
    const cudeft_triangle& triangle,  // the triangle, in h/Mpc
    const cudeft_grid& grid,   // its importance grid
    const double lnq_range,    // ln lambda - ln q_min
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const int r,               // replicate
    const uint64_t idx,        // number of the point
    int* cell                  // output: cells of the point [3]
  )
{
  double x[3];
  double jacobian;
  map_point_double(3, lattice, grid, r, idx, x, cell, &jacobian);
  const double front = lnq_range/(4.0*CUDEFT_PI*CUDEFT_PI);
  const double lnq   = fma(lnq_range, x[0], CUDEFT_LOG_QMIN);
  const double mu    = x[1];
  const double cphi  = cospi(x[2]);
  const double q     = exp(lnq);
  const double q2    = q*q;
  const double s     = sqrt(fmax(0.0, 1.0 - mu*mu));
  // q against the sides (batch_stages.h): qx = q s cos(phi) in the plane of
  // the triangle and qz = q mu along k1, with s = sqrt(1 - mu^2).
  const sides_double sides = make_sides_double(triangle);
  loop_point_double point  = place_loop_point_double(triangle, sides, q2,
                                                     q*s*cphi, q*mu);
  // One iteration: side i, the spectra at |k_i - q| and |k_i + q|.
  // Squared lengths <= SPT_MIN_NORM2 have zero kernels (SPT(length)), so
  // skipping reads below SPT_MIN_NORM2 keeps every lookup inside the range
  // checked by cudeft_check_bispec_request.
  #pragma unroll
  for (int i=0; i<3; i++) {
    if (point.minus2[i] > SPT_MIN_NORM2) {
      point.P_minus[i] = linear_spectrum_double(spec,
                                                0.5*log(point.minus2[i]));
    } else {
      point.P_minus[i] = 0.0;
    }
    if (point.plus2[i] > SPT_MIN_NORM2) {
      point.P_plus[i] = linear_spectrum_double(spec, 0.5*log(point.plus2[i]));
    } else {
      point.P_plus[i] = 0.0;
    }
  }
  const double P_q = linear_spectrum_double(spec, lnq);
  return jacobian*(front*(q2*q)*P_q*sum_diagrams_double(sides, point));
}

// ---------------------------------------------------------------------------
// The same sample in 32 bits, or the answer that it is hard
//
// Returns SAMPLE_HARD without a value, or SAMPLE_EASY.
//
// Units of k1. The momenta enter the kernels in units of k1: q_k1 = q/k1,
// and the sides of triangle_float (structs_cuda.h). sides.k1_2 is set to the
// literal 1, so that the compiler can drop the multiplications by it. The
// spectra need the momenta in h/Mpc: ln |k_i -+ q| = ln k1 + 0.5 ln of the
// squared length in units of k1^2.
//
// The hard test (structs_cuda.h): the sample is easy if q is at least 0.015
// times the shortest side, at most 45 times the longest side and at most 200
// times the shortest one, and if every squared length |k_i -+ q|^2 is at
// least 5e-5 max(q^2, longest side^2).
//
// The factor scale. Every spectrum of a side or of an open momentum is
// multiplied by scale, and the sum of the terms, which has two such spectra
// besides P(q) in each term, by inv_scale2 = 1/scale^2 at the end. This
// keeps the products within the range of a float. A value that is not
// finite gives 0.
//
// Side effects: writes *value. Thread safety: any thread may call it.
//
// Parameters:
//   spec      - the spectrum in 32 bits
//   triangle  - the triangle in units of k1
//   grid      - its importance grid in 32 bits
//   lnq_range - ln lambda - ln q_min
//   lattice   - steps and shifts of the lattice
//   r         - replicate
//   idx       - number of the point
//   value     - output: the value of an easy sample [(Mpc/h)^6], else 0
//
// Returns:
//   SAMPLE_HARD or SAMPLE_EASY
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int bispectrum_value_float(
    const spectrum_float& spec,  // the spectrum in 32 bits
    const triangle_float& triangle,  // the triangle in units of k1
    const grid_float& grid,    // its importance grid in 32 bits
    const float lnq_range,     // ln lambda - ln q_min
    const cudeft_lattice& lattice,  // steps and shifts of the lattice
    const int r,               // replicate
    const uint64_t idx,        // number of the point
    float* value               // output, 0 instead of an infinite value
  )
{
  float x[3];
  float jacobian;
  map_point_float(3, lattice, grid, r, idx, x, &jacobian);
  const float lnq  = fmaf(lnq_range, x[0], (float) CUDEFT_LOG_QMIN);
  const float mu   = x[1];
  const float cphi = __cosf(PI_FLOAT*x[2]);
  const float q    = __expf(lnq);
  const float q_k1 = q*triangle.inv_k1;  // q in units of k1
  const float q2   = q_k1*q_k1;
  const float s    = sqrtf(fmaxf(0.0f, 1.0f - mu*mu));
  sides_float sides = make_sides_float(triangle);
  sides.k1_2        = 1.0f;              // a literal saves multiplications
  loop_point_float point = place_loop_point_float(triangle, sides, q2,
                                                  q_k1*s*cphi, q_k1*mu);

  // The hard test: the range of q, then the six squared lengths, all in
  // units of k1.
  const float least = fmaxf(triangle.k_max2, q2)*HARD_MIN_SIDE2;
  int is_easy = q_k1 >= HARD_MIN_Q*triangle.k_min &&
                q_k1 <= HARD_MAX_Q*triangle.k_max &&
                q_k1 <= HARD_MAX_Q_SHORT*triangle.k_min;
  #pragma unroll
  for (int i=0; i<3; i++) {
    is_easy = is_easy && point.minus2[i] >= least && point.plus2[i] >= least;
  }
  *value = 0.0f;
  if (!is_easy) {
    return SAMPLE_HARD;
  }

  // One iteration: side i. The squared lengths are positive here, because
  // the hard test passed. The spectra take their momenta in h/Mpc, and are
  // then multiplied by scale.
  #pragma unroll
  for (int i=0; i<3; i++) {
    const float ln_minus = triangle.lnk1 + 0.5f*__logf(point.minus2[i]);
    const float ln_plus  = triangle.lnk1 + 0.5f*__logf(point.plus2[i]);
    point.P_minus[i] = __expf(ln_spectrum_float(spec, ln_minus))
                       *triangle.scale;
    point.P_plus[i]  = __expf(ln_spectrum_float(spec, ln_plus))*triangle.scale;
  }
  const float front  = lnq_range*(float) (1.0/(4.0*CUDEFT_PI*CUDEFT_PI));
  const float P_q    = __expf(ln_spectrum_float(spec, lnq));
  const float sum    = sum_diagrams_float(sides, point)*triangle.inv_scale2;
  const float result = jacobian*front*(q*q*q)*P_q*sum;
  *value = isfinite(result) ? result : 0.0f;
  return SAMPLE_EASY;
}

// ---------------------------------------------------------------------------
// Add a number of each thread of a block to sum
//
// The levels of SUMS OF A BLOCK OF THREADS, for one sum: warp_sum adds the
// numbers of a warp, lane 0 writes the total to block[warp], and add_block
// with n = 1 lets thread 0 add the four totals and make one atomicAdd.
// add_block has a __syncthreads(), so every thread of the block must call
// this function.
//
// Side effects: writes block and adds to *sum. Thread safety: every thread
// of the block calls it together.
//
// Parameters:
//   sum   - the sum, in GPU memory
//   block - the totals of the warps, in shared memory [WARPS_PER_BLOCK]
//   value - the number of this thread
//   t     - number of the thread in its block
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void add_threads(
    double* sum,               // the sum, in GPU memory
    double* block,             // shared [WARPS_PER_BLOCK]
    const double value,        // the number of this thread
    const int t                // number of the thread in its block
  )
{
  const double total = warp_sum(value);
  if (0 == t % WARP) {
    block[t/WARP] = total;
  }
  add_block(sum, block, 1, t);
}

// ---------------------------------------------------------------------------
// The one-loop bispectrum in 64 bits: the points first ... first + npoints -
// 1 of every slot
//
// The steps of the stages of the power spectrum, for one integral:
//   1. the row blockIdx.y of the launch is the slot; the block finds its
//      triangle through g->active and copies the three axes of its grid to
//      shared memory;
//   2. each thread adds the values of its points (bispectrum_value_double)
//      to one total in a register;
//   3. add_threads adds the totals of the block to g->sums[slot].
// Every thread copies the struct of the triangle from GPU memory into a
// local variable. All threads of a block read the same bytes, which the
// cache serves.
//
// Shared memory: the three axes of the grid that the block copies (in an
// array with room for five), the totals of the four warps, and the weights
// of the cells [axis][cell].
//
// In a round that adapts the grid, the weight of a sample is value^2. Each
// triangle has a grid of its own, so no allowed error is needed to compare
// the integrals: cudeft_refine_axis needs only the shares of the cells.
//
// The cells of a block go to g->cells + a*3*64, with a the active number
// of the triangle. In the rounds that adapt the grids every triangle is
// active, in order, so a is also its number in the group
// (integrate_triangles).
//
// A thread stops at the first point beyond npoints: the loop has no
// function of the warp, so the lanes may leave it at different times.
//
// Side effects: adds to g->sums and, with do_adapt = 1, to g->cells.
// Thread safety: a stage; its blocks add with atomicAdd.
//
// Parameters:
//   spec      - the spectrum in 64 bits
//   g         - the GPU memory of the group of triangles
//   lnq_range - ln lambda - ln q_min
//   lattice   - steps and shifts of the lattice of this round
//   first     - first point of each slot
//   npoints   - number of points of each slot
//   samples   - points of each thread, FEW_SAMPLES or MANY_SAMPLES
//   do_adapt  - 1 to fill the cells
// ---------------------------------------------------------------------------
static __global__ void sum_bispectrum(
    const spectrum_double spec,  // the spectrum in 64 bits
    bispectrum_arrays* g,      // reads triangle, grid and active, adds to sums
                               // and cells
    const double lnq_range,    // ln lambda - ln q_min
    const cudeft_lattice lattice,  // the lattice of this round
    const uint64_t first,      // first point of each slot
    const uint64_t npoints,    // points of each slot
    const int samples,         // points of each thread
    const int do_adapt         // 1 to fill cells
  )
{
  // --- 1. THE TRIANGLE AND ITS GRID ---
  __shared__ cudeft_grid grid;
  __shared__ double block[WARPS_PER_BLOCK];
  __shared__ double cells[3*CUDEFT_GRID_NCELLS];
  const int t    = threadIdx.x;
  const int slot = blockIdx.y;
  const int a    = slot/CUDEFT_NREP;  // the active triangle
  const int r    = slot % CUDEFT_NREP;  // the replicate
  const cudeft_triangle triangle = g->in.triangle[g->active[a]];
  load_shared(&grid, &g->in.grid[g->active[a]], 3*sizeof(grid.edge[0]), t);
  clear_shared(cells, do_adapt ? 3*CUDEFT_GRID_NCELLS : 0, t);
  __syncthreads();

  // --- 2. THE SAMPLES OF THIS THREAD ---
  // One iteration: one point and its value; its weight goes to the cells.
  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  double total = 0.0;  // sum of the values of this thread
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    if (offset >= npoints) {
      break;
    }
    int cell[3];
    const double value = bispectrum_value_double(spec, triangle, grid,
                           lnq_range, lattice, r, first + offset, cell);
    total += value;
    if (do_adapt && 0.0 != value) {
      #pragma unroll
      for (int d=0; d<3; d++) {
        atomicAdd(&cells[d*CUDEFT_GRID_NCELLS + cell[d]], value*value);
      }
    }
  }
  // --- 3. THE TOTALS OF THE BLOCK ---
  add_threads(&g->sums[slot], block, total, t);
  if (do_adapt) {
    add_block_cells(g->cells + a*3*CUDEFT_GRID_NCELLS, cells, 3, t);
  }
}

// ---------------------------------------------------------------------------
// The same in 32 bits. The samples that need a 64-bit value go to the list
// g->listed.
//
// The first stage of the mixed calculation of the bispectrum
// (add_bispectrum_mixed). As in sum_two_loops_32bit, an easy sample adds its
// 32-bit value to the total of the thread, times 1 - 64 at a correction
// point. The hard samples and the correction points go to the list with the
// item (slot << 40) | idx, and with the bit IS_CORRECTION at a correction
// point, for sum_bispectrum_listed.
//
// The fields of an item never overlap: idx is below max_points, at most
// max(4 n_calls, 2^21) < 2^33 < 2^40 (cudeft_make_rounds), and the slot,
// below MAX_TRIANGLES x 16 = 2^13, takes the bits 40 to 52.
//
// Every lane runs all iterations, also beyond npoints, because
// append_listed needs all 32 lanes.
//
// __launch_bounds__(THREADS_PER_BLOCK, 3) tells the compiler that a block has
// at most 128 threads and that 3 blocks should fit on one SM at once. The
// compiler then limits the registers of a thread to the number that allows
// this occupancy.
//
// Side effects: adds to g->sums, appends to g->listed and raises g->nlisted.
// Thread safety: a stage; its blocks add with atomicAdd.
//
// Parameters:
//   spec      - the spectrum in 32 bits
//   g         - the GPU memory of the group of triangles
//   lnq_range - ln lambda - ln q_min, rounded to a float
//   lattice   - steps and shifts of the lattice of this round
//   first     - first point of each slot
//   npoints   - number of points of each slot, at most the chunk of
//               add_bispectrum_mixed
//   samples   - points of each thread, FEW_SAMPLES or MANY_SAMPLES
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(THREADS_PER_BLOCK, 3)
void sum_bispectrum_32bit(
    const spectrum_float spec,  // the spectrum in 32 bits
    bispectrum_arrays* g,      // reads triangle_32bit, grid_32bit and active,
                               // adds to sums, listed and nlisted
    const float lnq_range,     // ln lambda - ln q_min
    const cudeft_lattice lattice,  // the lattice of this round
    const uint64_t first,      // first point of each slot
    const uint64_t npoints,    // points of each slot
    const int samples          // points of each thread
  )
{
  // --- 1. THE TRIANGLE AND ITS GRID IN 32 BITS ---
  __shared__ grid_float grid;
  __shared__ double block[WARPS_PER_BLOCK];
  const int t    = threadIdx.x;
  const int slot = blockIdx.y;
  const int i_triangle = g->active[slot/CUDEFT_NREP];  // its number in g->in
  const int r          = slot % CUDEFT_NREP;
  const triangle_float triangle = g->in.triangle_32bit[i_triangle];
  load_shared(&grid, &g->in.grid_32bit[i_triangle], 3*sizeof(grid.edge[0]), t);
  __syncthreads();

  // --- 2. THE SAMPLES OF THIS THREAD ---
  // One iteration: one point, its 32-bit value if it is easy, and its item if
  // it needs a 64-bit value. The total is a double, so the 32-bit values are
  // added in 64 bits.
  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  double total = 0.0;  // sum of the 32-bit values of this thread
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const uint64_t idx    = first + offset;
    float value = 0.0f;
    int type    = SAMPLE_OUTSIDE;
    if (offset < npoints) {
      type = bispectrum_value_float(spec, triangle, grid, lnq_range, lattice, r,
                                    idx, &value);
    }
    const int is_correction = SAMPLE_EASY == type &&
                              0 == idx % CORRECTION_STEP;
    total += is_correction ? (double) (1 - CORRECTION_STEP)*(double) value
                           : (double) value;
    append_listed(SAMPLE_HARD == type || is_correction,
                  (is_correction ? IS_CORRECTION : 0ULL)
                  | ((uint64_t) slot << ITEM_SLOT_SHIFT) | idx,
                  g->listed, &g->nlisted, t % WARP);
  }
  // --- 3. THE TOTALS OF THE BLOCK ---
  add_threads(&g->sums[slot], block, total, t);
}

// ---------------------------------------------------------------------------
// The listed samples in 64 bits, one in each thread
//
// The second stage of the mixed calculation of the bispectrum. Thread n takes
// item n of the list: its slot gives the triangle and the replicate, and its
// lower bits the point. The triangle and its grid are read from GPU memory,
// not copied to shared memory, because the items of one block can belong to
// different triangles.
//
// The factor of the value is 1 for a hard sample and 64 for a correction
// point, as in sum_two_loops_listed. add_listed adds the value to
// g->sums[slot], with one atomicAdd for the warp when all its lanes share
// the slot.
//
// Side effects: adds to g->sums. Thread safety: a stage; its warps add with
// atomicAdd.
//
// Parameters:
//   spec      - the spectrum in 64 bits
//   g         - the GPU memory of the group of triangles, with the list
//   lnq_range - ln lambda - ln q_min
//   lattice   - steps and shifts of the lattice of this round
//   nlisted   - length of the list
// ---------------------------------------------------------------------------
static __global__ void sum_bispectrum_listed(
    const spectrum_double spec,  // the spectrum in 64 bits
    bispectrum_arrays* g,      // reads triangle, grid, active and listed, adds
                               // to sums
    const double lnq_range,    // ln lambda - ln q_min
    const cudeft_lattice lattice,  // the lattice of this round
    const unsigned int nlisted  // length of the list
  )
{
  // The item without the bit IS_CORRECTION holds the slot above bit
  // ITEM_SLOT_SHIFT and the point below it; as in sum_two_loops_listed, it
  // differs from the stored item exactly at a correction point. A lane
  // without an item keeps slot 0 and the value 0, so it changes no sum. n
  // has 32 bits, enough for a list of at most MAX_LISTED = 2^21 items.
  const unsigned int n = blockIdx.x*THREADS_PER_BLOCK + threadIdx.x;
  const int is_active  = (n < nlisted);
  double value = 0.0;  // the 64-bit value of item n, times its factor
  int slot     = 0;    // its slot
  if (is_active) {
    const uint64_t item = g->listed[n] & ~IS_CORRECTION;
    const uint64_t idx  = item & ((1ULL << ITEM_SLOT_SHIFT) - 1ULL);
    slot = (int) (item >> ITEM_SLOT_SHIFT);
    const int i = g->active[slot/CUDEFT_NREP];
    const cudeft_triangle triangle = g->in.triangle[i];
    int cell[3];  // not used: the stages of the list do not adapt the grid
    value = bispectrum_value_double(spec, triangle, g->in.grid[i], lnq_range,
                                    lattice, slot % CUDEFT_NREP, idx, cell);
    if (item != g->listed[n]) {
      value *= (double) CORRECTION_STEP;
    }
  }
  const int slot_of_lane0 = __shfl_sync(WHOLE_WARP, slot, 0);
  const int is_same_slot  = __all_sync(WHOLE_WARP,
                                       !is_active || slot == slot_of_lane0);
  add_listed(&g->sums[slot], value, is_same_slot, threadIdx.x % WARP);
}

// ============================================================================
// [SECTION] THE PROCESSOR SIDE
//
// Every int function returns CUDEFT_OK, or CUDEFT_ERROR after log_error wrote
// the reason, if its comment does not say otherwise.
//
// Chains of calls. CUDEFT_OK is 0 and CUDEFT_ERROR is 1, so a chain such as
//
//   if (upload(...) || clear(...) || wait_for(s)) { return CUDEFT_ERROR; }
//
// stops at the first call that fails: || evaluates from left to right and
// stops at the first nonzero value. The calls of a chain go into one stream,
// so they also run on the GPU in this order.
//
// The functions of this section run on the processor. Those that take a
// gpu_state work in its stream, and one thread calls them for its own state.
// ============================================================================

// ---------------------------------------------------------------------------
// Report an error of CUDA
//
// The message names the action of the caller and CUDA's own description of
// the error, which cudaGetErrorString returns, for example
//
//   cudeft CUDA: allocating the memory failed: out of memory
//
// log_error writes it to stderr, and the caller returns CUDEFT_ERROR, which
// Python raises as ValueError (source/cuda/README.md, FAQ: What does a CUDA
// error message mean?).
//
// The place in the message. log_error stamps the file and the line where it
// is written, so every CUDA message shows the same line, that of log_error
// inside this function, not the line of the call that failed. The action
// names that call.
//
// Side effects: writes the message with log_error for an error.
// Thread safety: any processor thread may call it.
//
// Parameters:
//   error  - return value of a CUDA call
//   action - what the call did, for the message
//
// Returns:
//   CUDEFT_OK for cudaSuccess, else CUDEFT_ERROR
// ---------------------------------------------------------------------------
static int failed(             // CUDEFT_ERROR after an error of CUDA
    const cudaError_t error,   // return value of a CUDA call
    const char* action         // what the call did, for the message
  )
{
  if (cudaSuccess == error) {
    return CUDEFT_OK;
  }
  log_error("cudeft CUDA: %s failed: %s", action, cudaGetErrorString(error));
  return CUDEFT_ERROR;
}

// ---------------------------------------------------------------------------
// upload, download and clear: the copies of a call, in its stream
//
// One stream. upload copies bytes from the processor to the GPU, download
// from the GPU to the processor, and clear sets bytes of the GPU to zero.
// All three put their work into the stream of the call (cudaMemcpyAsync,
// cudaMemsetAsync). The GPU executes the work in the order of the stream,
// between the stages before and after it.
//
// When the bytes arrive. The arrays of the processor are ordinary memory,
// not page-locked memory, so an upload may go through a buffer of CUDA, and
// a download may wait until it is done (STREAMS AND WAITING above). The
// code waits (wait_for) before it reads the target of a download, and
// before it changes the source of an upload of the same round.
//
// The messages. Each function has one message that names what it does:
// "copying to the GPU", "copying from the GPU" and "clearing memory of the
// GPU".
//
// Side effects: queue a copy or a fill of GPU memory; a copy may make the
// calling thread wait (STREAMS AND WAITING). Thread safety: one thread
// calls them for its own state.
//
// Parameters:
//   s      - the state of the call, for its stream
//   target - the destination: GPU memory for upload and clear, processor
//            memory for download
//   source - the origin: processor memory for upload, GPU memory for
//            download
//   bytes  - number of bytes
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr if CUDA
//   refuses the copy or the fill
// ---------------------------------------------------------------------------
static int upload(
    gpu_state* s,              // the state of the call
    void* target,              // on the GPU
    const void* source,        // on the processor
    const size_t bytes         // number of bytes
  )
{
  return failed(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice,
                                s->stream), "copying to the GPU");
}

// download: from the GPU to the processor (family block above upload)
static int download(           // target is complete after wait_for
    gpu_state* s,              // the state of the call
    void* target,              // on the processor
    const void* source,        // on the GPU
    const size_t bytes         // number of bytes
  )
{
  return failed(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToHost,
                                s->stream), "copying from the GPU");
}

// clear: zero bytes of the GPU (family block above upload)
static int clear(
    gpu_state* s,              // the state of the call
    void* target,              // on the GPU
    const size_t bytes         // number of bytes
  )
{
  return failed(cudaMemsetAsync(target, 0, bytes, s->stream),
                "clearing memory of the GPU");
}

// ---------------------------------------------------------------------------
// Wait until the GPU has finished all work of the stream of s
//
// cudaStreamSynchronize returns when every launch and copy before it in the
// stream is done. It reports an error that a stage met while it ran, unless
// an earlier call reported it first: a download into processor memory can
// also wait for the stages before it. The messages "waiting for the GPU
// failed" and "copying from the GPU failed" can therefore both stand for
// any stage of the round.
//
// After such an error the later CUDA calls can fail with it as well (ERRORS
// above; source/cuda/README.md, FAQ: What does a CUDA error message mean?).
//
// Side effects: blocks the calling thread. Thread safety: one thread calls
// it for its own state.
//
// Parameters:
//   s - the state of the call
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr if a copy or a
//   stage of the stream failed
// ---------------------------------------------------------------------------
static int wait_for(gpu_state* s)
{
  return failed(cudaStreamSynchronize(s->stream), "waiting for the GPU");
}

// ---------------------------------------------------------------------------
// The error of the last launch of the calling thread
//
// A launch has no return value. A wrong configuration, such as a grid of 0
// blocks, or a GPU for which the build has no code, shows only in
// cudaGetLastError, which also resets it.
//
// cudaGetLastError can also return the error of an earlier stage that
// failed while it ran, so "starting a stage failed" can name a stage before
// this launch (ERRORS above).
//
// Side effects: resets the last error of CUDA in this thread. Thread safety:
// any processor thread may call it, for its own launches.
//
// Parameters: none
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr if the last
//   launch, or an earlier stage, failed
// ---------------------------------------------------------------------------
static int check_launch(void)  // a launch reports its error only here
{
  return failed(cudaGetLastError(), "starting a stage");
}

// ---------------------------------------------------------------------------
// Blocks for n points with the given number of samples in each thread
//
// A block of THREADS_PER_BLOCK threads covers 128 x samples points, so n
// points need n/(128 x samples) blocks, rounded up. Example: n = 16384
// points and samples = 4 give 16384/512 = 32 blocks; n = 600 gives 2 blocks,
// whose threads 600/4 = 150 ... 255 have no point. The callers never pass
// n = 0, which would give a grid of 0 blocks.
//
// Side effects: none. Thread safety: any thread may call it.
//
// Parameters:
//   n       - number of points, or of items of a list
//   samples - points of each thread
//
// Returns:
//   the number of blocks
// ---------------------------------------------------------------------------
static unsigned int blocks(
    const uint64_t n,          // number of points
    const int samples          // points of each thread
  )
{
  const uint64_t per_block = (uint64_t) THREADS_PER_BLOCK*samples;
  return (unsigned int) ((n + per_block - 1)/per_block);
}

// ---------------------------------------------------------------------------
// The 32-bit fields of a bucket
//
// Copies ln k, the range of ln r and the limits of ln q of bucket->b to
// float, and adds ln P(k). P(k) is floored at MIN_SPECTRUM, so that ln P(k)
// is finite where P(k) = 0. Call it after every cudeft_fill_bucket.
//
// One iteration of the loop: active wavenumber a. The places from nk on
// keep whatever they held. The 32-bit stages read only the places below
// nk, so these values never enter a sum.
//
// Side effects: writes the 32-bit fields of *bucket. Thread safety: any
// processor thread may call it for its own bucket.
//
// Parameters:
//   bucket - input: b; output: the 32-bit fields
// ---------------------------------------------------------------------------
static void complete_bucket(gpu_bucket* bucket)
{
  const cudeft_bucket* b = &bucket->b;
  for (int a=0; a<b->nk; a++) {
    const double P    = (b->P_k[a] > MIN_SPECTRUM) ? b->P_k[a] : MIN_SPECTRUM;
    bucket->logk[a]   = (float) b->logk[a];
    bucket->log_Pk[a] = (float) log(P);
  }
  bucket->lnr_lo     = (float) b->lnr_lo;
  bucket->L          = (float) b->L;
  bucket->log_qmin   = (float) b->log_qmin;
  bucket->log_cutoff = (float) b->log_cutoff;
}

// ---------------------------------------------------------------------------
// The importance grid rounded to 32 bits, for the 32-bit stages. All
// CUDEFT_MAX_NDIM axes are copied, also those that the integral does not
// use.
//
// Side effects: writes *out. Thread safety: any processor thread may call
// it.
//
// Parameters:
//   grid - the grid in 64 bits
//   out  - output: the grid in 32 bits
// ---------------------------------------------------------------------------
static void make_grid_float(
    const cudeft_grid* grid,   // the grid in 64 bits
    grid_float* out            // output: the grid in 32 bits
  )
{
  for (int d=0; d<CUDEFT_MAX_NDIM; d++) {
    for (int c=0; c<=CUDEFT_GRID_NCELLS; c++) {
      out->edge[d][c] = (float) grid->edge[d][c];
    }
  }
}

// ---------------------------------------------------------------------------
// The triangle in units of k1. The spectra are multiplied by
// scale = 1/max(1, P1 + P2 + P3), which keeps their products within the
// range of a float.
//
// The units (triangle_float of structs_cuda.h):
//   - lengths are divided by k1, squares and dot products by k1^2;
//   - the spectra P_i and the factors of F_3 carry scale or scale^2, with
//     scale = 1/max(1, P1 + P2 + P3);
//   - k_min and k_max are the shortest and the longest of the three sides,
//     in units of k1. k1 itself is 1, so k_min <= 1 <= k_max.
//
// Example. k1 = 0.1, k2 = 0.05 and k3 = 0.12 h/Mpc give k_min = 0.5 and
// k_max = 1.2. With P1 + P2 + P3 = 40000 (Mpc/h)^3, scale = 2.5e-5, and a
// product P1 P2 near 1e8 becomes near 0.06.
//
// Side effects: writes *out. Thread safety: any processor thread may call
// it.
//
// Parameters:
//   t   - the triangle in 64 bits, in h/Mpc
//   out - output: the triangle in 32 bits
// ---------------------------------------------------------------------------
static void make_triangle_float(
    const cudeft_triangle* t,  // the triangle in 64 bits
    triangle_float* out        // output: the triangle in 32 bits
  )
{
  const double inv_k  = 1.0/t->k1;
  const double inv_k2 = inv_k*inv_k;
  const double P_sum  = t->P1 + t->P2 + t->P3;
  const double scale  = 1.0/((P_sum > 1.0) ? P_sum : 1.0);
  const double scale2 = scale*scale;
  double k_min = (t->k2 < t->k3) ? t->k2*inv_k : t->k3*inv_k;  // shortest
  double k_max = (t->k2 > t->k3) ? t->k2*inv_k : t->k3*inv_k;  // longest
  k_min = (k_min < 1.0) ? k_min : 1.0;
  k_max = (k_max > 1.0) ? k_max : 1.0;
  out->k2x        = (float) (t->k2x*inv_k);
  out->k2z        = (float) (t->k2z*inv_k);
  out->k1_2       = 1.0f;
  out->k2_2       = (float) (t->k2_2*inv_k2);
  out->k3_2       = (float) (t->k3_2*inv_k2);
  out->k1dk2      = (float) (t->k1dk2*inv_k2);
  out->k1dk3      = (float) (t->k1dk3*inv_k2);
  out->k2dk3      = (float) (t->k2dk3*inv_k2);
  out->P1         = (float) (t->P1*scale);
  out->P2         = (float) (t->P2*scale);
  out->P3         = (float) (t->P3*scale);
  out->P1P2       = (float) (t->P1P2*scale2);
  out->P1P3       = (float) (t->P1P3*scale2);
  out->P2P3       = (float) (t->P2P3*scale2);
  out->B321_c1    = (float) (t->B321_c1*scale2);
  out->B321_c2    = (float) (t->B321_c2*scale2);
  out->B321_c3    = (float) (t->B321_c3*scale2);
  out->k1         = 1.0f;
  out->inv_k1     = (float) inv_k;
  out->lnk1       = (float) log(t->k1);
  out->scale      = (float) scale;
  out->inv_scale2 = (float) (1.0/scale2);
  out->k_min      = (float) k_min;
  out->k_max      = (float) k_max;
  out->k_max2     = (float) (k_max*k_max);
}

// ---------------------------------------------------------------------------
// Adapt the grid to the weights of its cells. The two radial variables of two
// loops are alike and share one axis.
//
// The same steps as in integrate of batch.c. cudeft_refine_axis smooths the
// weights of the 64 cells of one axis, damps them and moves the edges so
// that each cell gets an equal share (source/README.md, section The
// importance grid).
//
// One axis for ln r1 and ln r2. At two loops (ndim = 5), the axes 0 and 1
// sample ln r_a and ln r_b, which place_momenta sorts. The two variables
// are alike, so their weights are averaged, axis 0 is refined, and axis 1
// takes its edges: memcpy of string.h copies the 65 edges of axis 0 into
// axis 1. The other axes are refined one by one.
//
// Side effects: changes the edges of *grid. Thread safety: any processor
// thread may call it for its own grid.
//
// Parameters:
//   grid  - input and output: the importance grid
//   ndim  - number of variables: 2, 3 or 5
//   cells - the weights of the cells of the last round [ndim][64]
// ---------------------------------------------------------------------------
static void adapt_grid(
    cudeft_grid* grid,         // input and output: the importance grid
    const int ndim,            // number of variables: 2, 3 or 5
    const double* cells        // [ndim][CUDEFT_GRID_NCELLS]
  )
{
  const int n = CUDEFT_GRID_NCELLS;
  int d = 0;
  if (5 == ndim) {
    double radial[CUDEFT_GRID_NCELLS];
    for (int c=0; c<n; c++) {
      radial[c] = 0.5*(cells[c] + cells[n + c]);
    }
    cudeft_refine_axis(grid->edge[0], radial);
    memcpy(grid->edge[1], grid->edge[0], sizeof(grid->edge[0]));
    d = 2;
  }
  for (; d<ndim; d++) {
    cudeft_refine_axis(grid->edge[d], cells + d*n);
  }
}

// ---------------------------------------------------------------------------
// Add the sums of a round to the totals, and drop the integrals whose error is
// allowed from the active ones. Returns the goal of the next round.
//
// The layout of sums. The sum of active integral a and replicate r is
// sums[a*integral_step + r*replicate_step]:
//   - a bucket has [CUDEFT_NREP][nactive]: integral_step 1, replicate_step
//     nactive;
//   - a group of triangles has [nactive][CUDEFT_NREP]: integral_step
//     CUDEFT_NREP, replicate_step 1.
//
// One iteration: active integral a, the integral i = x->active[a]. It adds
// the sums of the round to the totals of i, computes the mean and its error
// from the 16 replicates (cudeft_replicate_error), and compares the error
// with the allowed error max(epsrel |value|, epsabs) (source/README.md,
// section Replicates and errors).
//
// When an integral leaves. It leaves the active list if its error is
// allowed and it counts as sampled. With hits, an integral with zero error
// counts as sampled only if some sample of replicate 0 had a nonzero value:
// a region that no sample has reached yet stays active.
//
// Without hits (the bispectrum), every integral counts as sampled: a
// triangle whose replicates all give 0 leaves after its first main round.
// The processor instead keeps such an integral active
// (source/cuda/README.md, section Limits).
//
// The size of the next round. The excess of an integral that stays is its
// error over its allowed error, or CUDEFT_NO_ERROR_EXCESS if it allows no
// error. The largest excess sets the growth of the next round:
// cudeft_next_goal multiplies done by 2, 4 or 8, at most up to max_points
// (source/README.md, section Rounds).
//
// The count nmissed. The integrals that stay with an error above the allowed
// one. After the last round, these are the integrals that missed their
// allowed error.
//
// Side effects: changes x: totals, results, the active list and nmissed.
// Thread safety: any processor thread may call it for its own set.
//
// Parameters:
//   x              - input and output: the integrals
//   sums           - the sums of this round, of the active integrals
//   integral_step  - distance of two integrals in sums
//   replicate_step - distance of two replicates in sums
//   hits           - nonzero values of replicate 0 in this round
//                    [x->nactive], or NULL
//   epsrel         - allowed relative error
//   done           - points of each replicate so far, this round included
//   max_points     - largest number of points of each replicate
//
// Returns:
//   the number of points of each replicate after the next round
// ---------------------------------------------------------------------------
static uint64_t finish_round(
    integral_set* x,           // input and output: the integrals
    const double* sums,        // of the active integrals and replicates
    const int integral_step,   // distance of two integrals in sums
    const int replicate_step,  // distance of two replicates
    const unsigned int* hits,  // nonzero samples [x->nactive], or NULL
    const double epsrel,       // allowed relative error
    const uint64_t done,       // points of each replicate so far
    const uint64_t max_points  // largest number of points of a replicate
  )
{
  double max_excess = 0.0;  // largest error/allowed error that stays
  int nnext = 0;            // integrals that stay active
  x->nmissed = 0;
  for (int a=0; a<x->nactive; a++) {
    const int i = x->active[a];
    for (int r=0; r<CUDEFT_NREP; r++) {
      x->total[i][r] += sums[a*integral_step + r*replicate_step];
    }
    const double error   = cudeft_replicate_error(x->total[i], 1, done,
                                                  &x->result[i]);
    const double allowed = cudeft_allowed_error(x->result[i], epsrel,
                                                x->epsabs[i]);
    const int is_sampled = (error > 0.0 || NULL == hits || hits[a] > 0);
    if (error <= allowed && is_sampled) {
      continue;
    }
    x->nmissed += (error <= allowed) ? 0 : 1;
    const double excess = (allowed > 0.0) ? error/allowed
                                          : CUDEFT_NO_ERROR_EXCESS;
    max_excess       = (excess > max_excess) ? excess : max_excess;
    x->active[nnext] = i;
    nnext++;
  }
  x->nactive = nnext;
  return cudeft_next_goal(done, max_excess, max_points);
}

// ---------------------------------------------------------------------------
// Rows of the spectrum for the GPU: nrows double2, then nrows float2. NULL if
// there is no memory.
//
// One processor array in the layout of the GPU memory (gpu_state), so that
// open_state copies it with one upload:
//   - row[i] = (P_i, slope_i) for linear_spectrum_double;
//   - then (ln P_i, slope_i) in 32 bits for ln_spectrum_float.
// slope_i is d ln P/d ln k from row i to row i + 1 (cudeft_spectrum_init).
// make_double2(x, y) and make_float2(x, y) build the pairs. The caller frees
// the array with free.
//
// Side effects: allocates the array. Thread safety: any processor thread
// may call it.
//
// Parameters:
//   table - the input spectrum
//   nrows - number of rows
//
// Returns:
//   the rows, or NULL if malloc fails
// ---------------------------------------------------------------------------
static double2* make_spectrum_rows(
    const cudeft_spectrum* table,  // the input spectrum
    const int nrows            // number of rows
  )
{
  const size_t bytes = (size_t) nrows*(sizeof(double2) + sizeof(float2));
  double2* row = (double2*) malloc(bytes);
  if (NULL == row) {
    return NULL;
  }
  float2* row_float = (float2*) (row + nrows);
  for (int i=0; i<nrows; i++) {
    row[i]       = make_double2(table->p_val[i], table->slope[i]);
    row_float[i] = make_float2((float) table->logp[i],
                               (float) table->slope[i]);
  }
  return row;
}

// ---------------------------------------------------------------------------
// Release the stream and the memory of a call
//
// Safe after a failed open_state: open_state sets every member to zero
// first, and only the members that exist are released. The errors of both
// calls are joined with |, so either one gives CUDEFT_ERROR.
//
// Side effects: destroys s->stream and frees s->memory. Thread safety: one
// thread calls it for its own state.
//
// Parameters:
//   s - the state of the call
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr if CUDA could
//   not release the stream or the memory
// ---------------------------------------------------------------------------
static int close_state(gpu_state* s)
{
  int status = CUDEFT_OK;
  if (NULL != s->stream) {
    status |= failed(cudaStreamDestroy(s->stream), "closing the stream");
  }
  if (NULL != s->memory) {
    status |= failed(cudaFree(s->memory), "releasing the memory");
  }
  return status;
}

// ---------------------------------------------------------------------------
// Memory, stream and spectrum of one call. close_state releases them, also
// after an error.
//
// The steps:
//   1. memset of string.h sets every byte of *s to 0, so the stream and the
//      memory are NULL until CUDA creates them;
//   2. cudaGetLastError clears an error that an earlier call left in this
//      thread, so that check_launch reports only the launches of this call;
//   3. cudaSetDevice makes GPU 0, the first one that CUDA shows, the current
//      GPU of the calling thread;
//   4. cudaDeviceGetAttribute asks for the ratio of the 32-bit to the 64-bit
//      speed; a ratio of SLOW_DOUBLE_RATIO or more sets slow_double;
//   5. cudaMalloc reserves one allocation: first the arrays, bytes long and
//      rounded up to a multiple of 256 bytes, then the rows of the spectrum;
//   6. cudaStreamCreateWithFlags makes the stream of the call. The flag
//      cudaStreamNonBlocking makes it independent of the default stream of
//      CUDA, which otherwise synchronizes with every other stream;
//   7. the spectrum structs point into the allocation, and upload copies
//      the rows.
//
// Example of the allocation. bytes = 18000 and nrows = 1000 give
// rows_start = 18176 and rows_bytes = 24000: an allocation of 42176 bytes.
//
// Side effects: allocates GPU memory and a stream, queues the copy of the
// rows, and makes GPU 0 the current GPU of the calling thread
// (cudaSetDevice). Thread safety: each thread calls it for its own state.
//
// Parameters:
//   s     - output: the state of the call
//   bytes - size of bucket_arrays or bispectrum_arrays that the call needs
//   table - the input spectrum
//   row   - its rows, from make_spectrum_rows
//   nrows - number of rows
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int open_state(
    gpu_state* s,              // output
    const size_t bytes,        // of the arrays
    const cudeft_spectrum* table,  // the input spectrum
    const double2* row,        // see make_spectrum_rows
    const int nrows            // number of rows
  )
{
  const size_t rows_start = (bytes + 255)/256*256;  // aligned for double2
  const size_t rows_bytes = (size_t) nrows*(sizeof(double2) + sizeof(float2));
  const int gpu = 0;  // the first GPU that CUDA shows
  int ratio     = 0;  // 32-bit operations in the time of one 64-bit operation
  memset(s, 0, sizeof(*s));
  cudaGetLastError();  // clears the error of an earlier call
  if (failed(cudaSetDevice(gpu), "selecting the GPU") ||
      failed(cudaDeviceGetAttribute(&ratio,
               cudaDevAttrSingleToDoublePrecisionPerfRatio, gpu),
             "asking for the speed in 64 bits") ||
      failed(cudaMalloc(&s->memory, rows_start + rows_bytes),
             "allocating the memory") ||
      failed(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking),
             "opening a stream")) {
    return CUDEFT_ERROR;
  }
  double2* gpu_row      = (double2*) ((char*) s->memory + rows_start);
  s->slow_double        = (ratio >= SLOW_DOUBLE_RATIO);
  s->spec.row           = gpu_row;
  s->spec.logk0         = table->logk0;
  s->spec.dk            = table->dk;
  s->spec.inv_dk        = table->inv_dk;
  s->spec.max_idx       = table->max_idx;
  s->spec_float.row     = (float2*) (gpu_row + nrows);
  s->spec_float.logk0   = (float) table->logk0;
  s->spec_float.dk      = (float) table->dk;
  s->spec_float.inv_dk  = (float) table->inv_dk;
  s->spec_float.max_idx = table->max_idx;
  return upload(s, gpu_row, row, rows_bytes);
}

// ============================================================================
// [SECTION] THE POWER SPECTRUM
//
// The processor side of p_mm: the buckets one after the other, round by
// round, as integrate of batch.c does. The GPU adds the samples of a round
// to g->sums; the processor reads the sums once per round, computes the
// errors and decides on the next round.
// ============================================================================

// ---------------------------------------------------------------------------
// Start the 64-bit sums of the points first ... first + npoints - 1. do_adapt
// is 1 in the rounds that adapt the grid.
//
// One launch of sum_one_loop (terms "1" and "quad") or sum_two_loops (term
// "2"), with one row of blocks for each of the 16 replicates. A large round
// gives each thread MANY_SAMPLES points, a small one FEW_SAMPLES
// (structs_cuda.h). The launch returns at once; the caller waits later.
//
// Side effects: queues a stage in the stream of s. Thread safety: one thread
// calls it for its own state.
//
// Parameters:
//   s        - the state of the call
//   term     - CUDEFT_PMM_1LOOP, CUDEFT_PMM_QUAD or CUDEFT_PMM_2LOOP
//   lattice  - the lattice of this round
//   first    - first point of each replicate
//   npoints  - number of points of each replicate, at least 1
//   do_adapt - 1 to fill the cells, 0 to fill the hits
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int start_sum(
    gpu_state* s,              // the state of the call
    const int term,            // CUDEFT_PMM_*
    const cudeft_lattice& lattice,  // the lattice of this round
    const uint64_t first,      // first point of each replicate
    const uint64_t npoints,    // points of each replicate
    const int do_adapt         // 1 to fill cells, 0 to fill hits
  )
{
  bucket_arrays* g    = (bucket_arrays*) s->memory;
  const int is_2loop  = (CUDEFT_PMM_2LOOP == term);
  const uint64_t many = is_2loop ? MANY_POINTS : MANY_POINTS_ONE_LOOP;
  const int samples   = (npoints >= many) ? MANY_SAMPLES : FEW_SAMPLES;
  const dim3 grid(blocks(npoints, samples), CUDEFT_NREP);  // [x][replicate]
  if (is_2loop) {
    sum_two_loops<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, g, lattice, first, npoints, samples, do_adapt);
  } else {
    sum_one_loop<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
      CUDEFT_PMM_QUAD == term, s->spec, g, lattice, first, npoints, samples,
      do_adapt);
  }
  return check_launch();
}

// ---------------------------------------------------------------------------
// The same sums of two loops in 32 bits, corrected by every CORRECTION_STEP-th
// sample in both precisions. The samples that need a 64-bit value go to a
// list. A chunk has at most as many samples as the list has places.
//
// The chunks. A round is cut into chunks of at most max_chunk =
// MAX_LISTED/16/64*64 = 131072 points of each replicate: 16 x 131072 = 2^21
// samples, as many as the list holds. max_chunk is a multiple of 64, so
// every chunk starts at a multiple of 64. Example: npoints = 300032 gives
// chunks of 131072, 131072 and 37888 points.
//
// The steps of one chunk, all in the stream of the call:
//   1. clear the length of the list;
//   2. sum_two_loops_32bit: every point is placed and sorted in 32 bits.
//      The easy ones add their values; the hard ones and the correction
//      points go to the list;
//   3. download the length of the list, and wait: the processor needs it to
//      size the next launch;
//   4. sum_two_loops_listed: the listed samples in 64 bits.
// Both stages add to the same sums g->sums, so the round adds the corrected
// sum of every replicate (source/README.md, section The mixed 32-bit and
// 64-bit calculation).
//
// The list of one chunk is used before the next chunk clears it: the stream
// runs step 4 of one chunk before step 1 of the next.
//
// Side effects: queues the stages, which add to g->sums and g->hits; waits
// for the GPU once in each chunk; writes *nlisted.
// Thread safety: one thread calls it for its own state.
//
// Parameters:
//   s       - the state of the call
//   lattice - the lattice of this round
//   first   - first point of each replicate, a multiple of 64
//   npoints - number of points of each replicate, a multiple of 64
//   nlisted - output: the number of listed samples of the round, all chunks
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int add_two_loops_mixed(
    gpu_state* s,              // the state of the call
    const cudeft_lattice& lattice,  // the lattice of this round
    const uint64_t first,      // first point of each replicate
    const uint64_t npoints,    // a multiple of CORRECTION_STEP
    uint64_t* nlisted          // output: number of listed samples
  )
{
  bucket_arrays* g = (bucket_arrays*) s->memory;
  const uint64_t max_chunk = MAX_LISTED/CUDEFT_NREP/CORRECTION_STEP
                             *CORRECTION_STEP;
  *nlisted = 0;
  // One iteration: one chunk, steps 1 to 4.
  for (uint64_t offset=0; offset<npoints; offset+=max_chunk) {
    const uint64_t start = first + offset;
    const uint64_t left  = npoints - offset;
    const uint64_t n     = (left < max_chunk) ? left : max_chunk;
    const int samples    = (n >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
    const dim3 grid(blocks(n, samples), CUDEFT_NREP);
    // 1. and 2.: an empty list, then every point in 32 bits
    if (clear(s, &g->nlisted, sizeof(g->nlisted))) {
      return CUDEFT_ERROR;
    }
    sum_two_loops_32bit<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec_float, g, lattice, start, n, samples);

    // 3. the length of the list
    unsigned int listed = 0;
    if (check_launch() ||
        download(s, &listed, &g->nlisted, sizeof(listed)) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    *nlisted += listed;
    if (0 == listed) {
      continue;
    }
    // 4. the listed samples in 64 bits
    const dim3 list(blocks(listed, 1));
    sum_two_loops_listed<<<list, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, g, lattice, listed);
    if (check_launch()) {
      return CUDEFT_ERROR;
    }
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// All wavenumbers of one bucket, as integrate of batch.c
//
// The wavenumbers come sorted: wavenumber[0] is the smallest k of the bucket
// and wavenumber[nk - 1] the largest (cudeft_make_buckets of batch.c).
// Integral i of the bucket is wavenumber i. Its result goes to
// results[wavenumber[i]], its place in the request.
//
// The allowed error of integral i is max(epsrel |value|, epsabs), with
// epsabs times P(k_i) if epsabs_scale is set (source/README.md, section
// Replicates and errors). P(k_i) comes from the input table,
// exp(cudeft_spectrum_logp), as on the processor.
//
// The two stages, each described where it starts:
//   1. adapt the importance grid, in 64 bits;
//   2. add rounds of samples until every error is allowed, or until
//      max_points.
// An integral that reaches max_points without its allowed error returns
// its last mean, and *nmissed counts it.
//
// Side effects: uses the GPU memory of s and waits for the GPU in every
// round; writes the results of the bucket and adds to *nmissed.
// Thread safety: one thread calls it for its own state.
//
// Parameters:
//   s          - the state of the call
//   table      - the input spectrum
//   request    - the request of p_mm
//   options    - the allowed errors and n_calls
//   wavenumber - the numbers of the wavenumbers of the bucket in the
//                request, sorted by k [nk]
//   nk         - number of wavenumbers of the bucket, 1 ... 64
//   results    - output: the results of the whole request [request->nk]
//   nmissed    - input and output: grows by the number of integrals above
//                their allowed error
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int integrate_bucket(
    gpu_state* s,              // the state of the call
    const cudeft_spectrum* table,  // the input spectrum
    const cudeft_pmm_request* request,  // the request of p_mm
    const cudeft_options* options,  // the allowed errors and n_calls
    const int* wavenumber,     // their numbers in the request [nk]
    const int nk,              // number of wavenumbers of the bucket
    double* results,           // output, of the whole request
    int* nmissed               // input and output: count of the missed
  )
{
  bucket_arrays* g        = (bucket_arrays*) s->memory;
  const int term          = request->term;
  const int ndim          = (CUDEFT_PMM_2LOOP == term) ? 5 : 2;
  const double log_cutoff = log(request->lambda);
  cudeft_rounds rounds    = cudeft_make_rounds(ndim, options->n_calls);
  double logk[CUDEFT_MAX_BATCH_K];                    // ln k of the bucket
  double P_k[CUDEFT_MAX_BATCH_K];                     // P(k) of the bucket
  double weight[CUDEFT_MAX_BATCH_K];                  // 1/(allowed error)^2
  double sums[CUDEFT_NREP*CUDEFT_MAX_BATCH_K];        // copy of g->sums
                                                      // [CUDEFT_NREP][nactive]
  double cells[CUDEFT_MAX_NDIM*CUDEFT_GRID_NCELLS];   // copy of g->cells
  unsigned int hits[CUDEFT_MAX_BATCH_K];              // copy of g->hits
  integral_set x;  // the integrals of the bucket, about 76 kB on the stack
  // One iteration: wavenumber i of the bucket, with its ln k, its P(k) and
  // its allowed absolute error. Every integral starts active.
  memset(&x, 0, sizeof(x));
  x.nactive = nk;
  for (int i=0; i<nk; i++) {
    logk[i]     = request->logk_eval[wavenumber[i]];
    P_k[i]      = exp(cudeft_spectrum_logp(table, logk[i]));
    x.active[i] = i;
    x.epsabs[i] = options->epsabs;
    if (options->epsabs_scale) {
      x.epsabs[i] = options->epsabs*P_k[i];
    }
  }

  gpu_bucket bucket;       // the active wavenumbers, copied to g->bucket
  cudeft_grid grid;        // the importance grid, copied to g->grid
  grid_float grid_32bit;   // the same in 32 bits
  cudeft_lattice lattice;  // the lattice of the round
  const size_t cells_bytes = ndim*CUDEFT_GRID_NCELLS*sizeof(double);
  size_t sums_bytes        = CUDEFT_NREP*nk*sizeof(double);

  // --- 1. ADAPT THE IMPORTANCE GRID ---
  // rounds.nadapt rounds of rounds.npoints = 2048 points of each replicate,
  // each round on a lattice of its own (round number a + 1), all in 64 bits
  // (source/README.md, section Rounds). The points of these rounds move the
  // grid only; their sums enter no result.
  //
  // One iteration: copy the bucket and the grid, clear the sums and the
  // cells, add the points, copy the sums and the cells back, and wait. The
  // processor then moves the edges of the grid (adapt_grid).
  //
  // The weights. From the sums the processor computes the allowed error of
  // each k, and the weight 1/(allowed error)^2 of each k for the next
  // round, floored as in cudeft_adapt_weight. The first round, before any
  // error is known, weighs each k with 1/P(k)^2, floored at P(k)^2 = 1e-30
  // (cudeft_fill_bucket with NULL).
  //
  // The grid in 32 bits is made once, from the final grid: the 32-bit
  // stages run only in stage 2.
  cudeft_make_uniform_grid(&grid);
  cudeft_fill_bucket(&bucket.b, logk, P_k, x.active, nk, NULL,
                     CUDEFT_LOG_QMIN, log_cutoff);
  complete_bucket(&bucket);
  for (int a=0; a<rounds.nadapt; a++) {
    cudeft_make_lattice(&lattice, ndim, rounds.seed, (uint64_t) (a + 1));
    if (upload(s, &g->bucket, &bucket, sizeof(bucket)) ||
        upload(s, &g->grid, &grid, sizeof(grid)) ||
        clear(s, g->sums, sums_bytes) ||
        clear(s, g->cells, cells_bytes) ||
        start_sum(s, term, lattice, 0, rounds.npoints, 1) ||
        download(s, sums, g->sums, sums_bytes) ||
        download(s, cells, g->cells, cells_bytes) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    adapt_grid(&grid, ndim, cells);
    for (int i=0; i<nk; i++) {
      double value = 0.0;
      cudeft_replicate_error(sums + i, nk, rounds.npoints, &value);
      weight[i] = cudeft_adapt_weight(
        cudeft_allowed_error(value, options->epsrel, x.epsabs[i]));
    }
    cudeft_fill_bucket(&bucket.b, logk, P_k, x.active, nk, weight,
                       CUDEFT_LOG_QMIN, log_cutoff);
    complete_bucket(&bucket);
  }
  make_grid_float(&grid, &grid_32bit);
  if (upload(s, &g->grid, &grid, sizeof(grid)) ||
      upload(s, &g->grid_32bit, &grid_32bit, sizeof(grid_32bit))) {
    return CUDEFT_ERROR;
  }

  // --- 2. ADD SAMPLES UNTIL EVERY ERROR IS ALLOWED ---
  // The mixed sum corrects every CORRECTION_STEP-th sample, so the rounds of
  // two loops are multiples of it. It does not pay if most samples need 64
  // bits.
  //
  // The main rounds continue one lattice, round number 0: the round that
  // ends at goal adds the points done ... goal - 1 of each replicate, so the
  // sums of all rounds together are the sums over the points 0 ... goal - 1.
  // At two loops, first_goal = 16384 and the factors 2, 4 and 8 of
  // cudeft_next_goal keep every goal a multiple of 64, once max_points is
  // rounded down to a multiple of 64.
  //
  // The mixed sum. It runs at two loops on a GPU that is slow in 64 bits, if
  // ln(lambda/k_max) <= MAX_LN_CUTOFF_MIXED, with k_max = k of logk[nk - 1].
  // If more than MAX_LISTED_PERCENT = 55 percent of the samples of the first
  // main round are on the list, the later rounds of the bucket use 64 bits.
  //
  // One iteration: one round. Fill the bucket with the active wavenumbers,
  // copy it, clear the sums and the hits, add the points, copy the sums and
  // the hits back, and wait. finish_round then adds the sums to the totals,
  // drops the integrals whose error is allowed, and returns the next goal.
  int is_mixed = 0;  // 1 for the mixed 32-bit and 64-bit sum
  if (CUDEFT_PMM_2LOOP == term) {
    rounds.max_points -= rounds.max_points % CORRECTION_STEP;
    is_mixed = s->slow_double &&
               (log_cutoff - logk[nk - 1] <= MAX_LN_CUTOFF_MIXED);
  }
  cudeft_make_lattice(&lattice, ndim, rounds.seed, 0);
  uint64_t done = 0;                 // points of each replicate so far
  uint64_t goal = rounds.first_goal; // points after the next round
  while (x.nactive > 0 && done < rounds.max_points) {
    const uint64_t npoints  = goal - done;
    const size_t hits_bytes = x.nactive*sizeof(unsigned int);
    uint64_t nlisted        = 0;  // listed samples of the round, all replicates
    int status              = CUDEFT_OK;
    sums_bytes = CUDEFT_NREP*x.nactive*sizeof(double);
    cudeft_fill_bucket(&bucket.b, logk, P_k, x.active, x.nactive, NULL,
                       CUDEFT_LOG_QMIN, log_cutoff);
    complete_bucket(&bucket);
    if (upload(s, &g->bucket, &bucket, sizeof(bucket)) ||
        clear(s, g->sums, sums_bytes) ||
        clear(s, g->hits, hits_bytes)) {
      return CUDEFT_ERROR;
    }
    if (is_mixed) {
      status = add_two_loops_mixed(s, lattice, done, npoints, &nlisted);
    } else {
      status = start_sum(s, term, lattice, done, npoints, 0);
    }
    if (CUDEFT_OK != status ||
        download(s, sums, g->sums, sums_bytes) ||
        download(s, hits, g->hits, hits_bytes) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    const uint64_t nsamples = npoints*CUDEFT_NREP;  // of the round
    if (0 == done && nlisted > (nsamples*MAX_LISTED_PERCENT)/100ULL) {
      is_mixed = 0;
    }
    done = goal;
    goal = finish_round(&x, sums, 1, x.nactive, hits, options->epsrel, done,
                        rounds.max_points);
  }
  for (int i=0; i<nk; i++) {
    results[wavenumber[i]] = x.result[i];
  }
  *nmissed += x.nmissed;
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// All buckets of a request, one after the other. The loop stops after an
// error.
//
// The memory. Two loops need the list of samples for 64 bits, the last member
// of bucket_arrays: 2^21 items of 8 bytes, 16.8 MB. One loop and quad
// allocate only the members before it: offsetof(bucket_arrays, listed), the
// position of listed in the struct, is about 18 kB.
//
// Side effects: writes results; allocates and releases the GPU memory of the
// call. GPU 0 is the current GPU of the calling thread afterwards.
// cudeft_warn_missed writes one line on stderr if an integral missed its
// allowed error.
// Thread safety: several threads of the caller may call it at the same
// time, each with its own arguments.
//
// Parameters:
//   request  - the request of p_mm
//   options  - the allowed errors and n_calls
//   table    - the input spectrum
//   row      - its rows, from make_spectrum_rows
//   order    - the wavenumbers sorted by size [nk]
//   first    - the first sorted wavenumber of each bucket [nbuckets + 1]
//   nbuckets - number of buckets, at least 1
//   results  - output [request->nk]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int integrate_buckets(
    const cudeft_pmm_request* request,  // the request of p_mm
    const cudeft_options* options,  // the allowed errors and n_calls
    const cudeft_spectrum* table,  // the input spectrum
    const double2* row,        // see make_spectrum_rows
    const int* order,          // wavenumbers by size [nk]
    const int* first,          // first of each bucket [nbuckets + 1]
    const int nbuckets,        // number of buckets
    double* results            // output [nk]
  )
{
  // One loop and quad need no list.
  size_t bytes = offsetof(bucket_arrays, listed);
  if (CUDEFT_PMM_2LOOP == request->term) {
    bytes = sizeof(bucket_arrays);
  }
  gpu_state state;
  int nmissed = 0;  // integrals above their allowed error, of all buckets
  int status  = open_state(&state, bytes, table, row, request->nrows);
  // One iteration: bucket b, the sorted wavenumbers first[b] ...
  // first[b + 1] - 1.
  for (int b=0; b<nbuckets && CUDEFT_OK == status; b++) {
    status = integrate_bucket(&state, table, request, options,
                              order + first[b], first[b + 1] - first[b],
                              results, &nmissed);
  }
  status |= close_state(&state);
  cudeft_warn_missed(nmissed, request->nk,
                     (CUDEFT_PMM_2LOOP == request->term) ? 5 : 2, options);
  return status;
}

// ============================================================================
// [SECTION] THE BISPECTRUM
//
// The processor side of b_mmm with the term "1". It computes the triangles
// in groups of up to MAX_TRIANGLES. All active triangles of a group share
// each launch, one row of blocks for each slot.
// ============================================================================

// ---------------------------------------------------------------------------
// Start the 64-bit sums of the points first ... first + npoints - 1 of every
// active triangle and replicate: one launch of sum_bispectrum with
// nactive x 16 rows of blocks, one for each slot. do_adapt is 1 in the
// rounds that adapt the grids.
//
// Side effects: queues a stage in the stream of s. Thread safety: one thread
// calls it for its own state.
//
// Parameters:
//   s         - the state of the call
//   lattice   - the lattice of this round
//   lnq_range - ln lambda - ln q_min
//   nactive   - number of active triangles, 1 ... MAX_TRIANGLES
//   first     - first point of each slot
//   npoints   - number of points of each slot, at least 1
//   do_adapt  - 1 to fill the cells
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int start_bispectrum_sum(
    gpu_state* s,              // the state of the call
    const cudeft_lattice& lattice,  // the lattice of this round
    const double lnq_range,    // ln lambda - ln q_min
    const int nactive,         // number of active triangles
    const uint64_t first,      // first point of each slot
    const uint64_t npoints,    // points of each slot
    const int do_adapt         // 1 to fill cells
  )
{
  bispectrum_arrays* g = (bispectrum_arrays*) s->memory;
  const int samples    = (npoints >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
  const dim3 grid(blocks(npoints, samples), nactive*CUDEFT_NREP);  // [x][slot]
  sum_bispectrum<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
    s->spec, g, lnq_range, lattice, first, npoints, samples, do_adapt);
  return check_launch();
}

// ---------------------------------------------------------------------------
// The same as add_two_loops_mixed, for all active triangles
//
// The chunks. A chunk has at most max_chunk = MAX_LISTED/nslots/64*64 points
// of each slot, so that the list holds every sample of the chunk. Example:
// 4 active triangles give 64 slots and max_chunk = 32768; 512 triangles give
// 8192 slots and max_chunk = 256, the smallest value.
//
// The steps of one chunk are the four of add_two_loops_mixed: clear the
// length of the list, sum_bispectrum_32bit, download the length with a
// wait, and sum_bispectrum_listed. lnq_range is rounded to a float for the
// 32-bit stage.
//
// Side effects: queues the stages, which add to g->sums; waits for the GPU
// once in each chunk. Thread safety: one thread calls it for its own state.
//
// Parameters:
//   s         - the state of the call
//   lattice   - the lattice of this round
//   lnq_range - ln lambda - ln q_min
//   nactive   - number of active triangles, 1 ... MAX_TRIANGLES
//   first     - first point of each slot, a multiple of 64
//   npoints   - number of points of each slot, a multiple of 64
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int add_bispectrum_mixed(
    gpu_state* s,              // the state of the call
    const cudeft_lattice& lattice,  // the lattice of this round
    const double lnq_range,    // ln lambda - ln q_min
    const int nactive,         // number of active triangles
    const uint64_t first,      // first point of each slot
    const uint64_t npoints     // a multiple of CORRECTION_STEP
  )
{
  bispectrum_arrays* g      = (bispectrum_arrays*) s->memory;
  const unsigned int nslots = nactive*CUDEFT_NREP;
  const uint64_t max_chunk  = MAX_LISTED/nslots/CORRECTION_STEP*CORRECTION_STEP;
  // One iteration: one chunk.
  for (uint64_t offset=0; offset<npoints; offset+=max_chunk) {
    const uint64_t start = first + offset;
    const uint64_t left  = npoints - offset;
    const uint64_t n     = (left < max_chunk) ? left : max_chunk;
    const int samples    = (n >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
    const dim3 grid(blocks(n, samples), nslots);
    if (clear(s, &g->nlisted, sizeof(g->nlisted))) {
      return CUDEFT_ERROR;
    }
    sum_bispectrum_32bit<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec_float, g, (float) lnq_range, lattice, start, n, samples);

    unsigned int listed = 0;
    if (check_launch() ||
        download(s, &listed, &g->nlisted, sizeof(listed)) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    if (0 == listed) {
      continue;
    }
    const dim3 list(blocks(listed, 1));
    sum_bispectrum_listed<<<list, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, g, lnq_range, lattice, listed);
    if (check_launch()) {
      return CUDEFT_ERROR;
    }
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// At most MAX_TRIANGLES triangles, starting with triangle first of the request
//
// Integral i is triangle first + i of the request. The function builds the
// triangles in both precisions (cudeft_make_triangle, make_triangle_float),
// gives each a uniform grid, and sets the allowed absolute error: epsabs,
// times |B_tree| of the triangle if epsabs_scale is set.
//
// The two stages, as in integrate_bucket:
//   1. adapt the grid of every triangle, in 64 bits;
//   2. add rounds of samples until every error is allowed. A GPU that is
//      slow in 64 bits uses the mixed sum in every main round.
// An integral that reaches max_points without its allowed error returns
// its last mean, and *nmissed counts it.
//
// Side effects: uses the GPU memory of s and the workspace host, and waits
// for the GPU in every round; writes results[first ... first + n - 1] and
// adds to *nmissed. Thread safety: one thread calls it for its own state.
//
// Parameters:
//   s       - the state of the call
//   host    - workspace: the processor copy of the group
//   request - the request of b_mmm
//   options - the allowed errors and n_calls
//   table   - the input spectrum
//   first   - the first triangle of the group in the request
//   n       - number of triangles, 1 ... MAX_TRIANGLES
//   results - output: the results of the whole request [request->ntri]
//   nmissed - input and output: grows by the number of triangles above
//             their allowed error
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after a message on stderr
// ---------------------------------------------------------------------------
static int integrate_triangles(
    gpu_state* s,              // the state of the call
    bispectrum_host* host,     // workspace
    const cudeft_bispec_request* request,  // the request of b_mmm
    const cudeft_options* options,  // the allowed errors and n_calls
    const cudeft_spectrum* table,  // the input spectrum
    const int first,           // the first triangle of the group
    const int n,               // number of triangles
    double* results,           // output, of the whole request
    int* nmissed               // input and output: count of the missed
  )
{
  bispectrum_arrays* g    = (bispectrum_arrays*) s->memory;
  triangle_arrays* in     = &host->in;
  integral_set* x         = &host->set;
  const double lnq_range  = log(request->lambda) - CUDEFT_LOG_QMIN;
  const size_t ncells     = 3*CUDEFT_GRID_NCELLS;  // cells of one triangle
  const size_t grid_bytes = n*sizeof(cudeft_grid);
  // One iteration: triangle i of the group, in 64 and in 32 bits, with a
  // uniform grid and its allowed absolute error. Every integral starts
  // active. Then one upload each copies the triangles and the active list.
  memset(x, 0, sizeof(*x));
  x->nactive = n;
  for (int i=0; i<n; i++) {
    in->triangle[i] = cudeft_make_triangle(table,
                                           request->logk1_eval[first + i],
                                           request->logk2_eval[first + i],
                                           request->k2_theta_eval[first + i]);
    make_triangle_float(&in->triangle[i], &in->triangle_32bit[i]);
    cudeft_make_uniform_grid(&in->grid[i]);
    x->active[i] = i;
    x->epsabs[i] = options->epsabs;
    if (options->epsabs_scale) {
      x->epsabs[i] = options->epsabs*fabs(
        cudeft_eval_bispec_tree(&in->triangle[i], CUDEFT_BISPEC_0LOOP));
    }
  }
  if (upload(s, g->in.triangle, in->triangle, n*sizeof(cudeft_triangle)) ||
      upload(s, g->in.triangle_32bit, in->triangle_32bit,
             n*sizeof(triangle_float)) ||
      upload(s, g->active, x->active, n*sizeof(int))) {
    return CUDEFT_ERROR;
  }

  // --- 1. ADAPT THE IMPORTANCE GRIDS ---
  // rounds.nadapt rounds of 2048 points of each slot, each on a lattice of
  // its own (round number a + 1), all in 64 bits. Every triangle is active
  // here, so the active list is 0 ... n - 1, and the cells of triangle i
  // start at host->cells + i*ncells. The sums of these rounds are not read:
  // the weight of a sample is value^2, which needs no allowed error.
  //
  // max_points is rounded down to a multiple of 64 for the mixed sum of
  // stage 2, on every GPU.
  cudeft_rounds rounds = cudeft_make_rounds(3, options->n_calls);
  rounds.max_points   -= rounds.max_points % CORRECTION_STEP;
  cudeft_lattice lattice;  // the lattice of the round
  for (int a=0; a<rounds.nadapt; a++) {
    cudeft_make_lattice(&lattice, 3, rounds.seed, (uint64_t) (a + 1));
    if (upload(s, g->in.grid, in->grid, grid_bytes) ||
        clear(s, g->sums, n*CUDEFT_NREP*sizeof(double)) ||
        clear(s, g->cells, n*ncells*sizeof(double)) ||
        start_bispectrum_sum(s, lattice, lnq_range, n, 0, rounds.npoints,
                             1) ||
        download(s, host->cells, g->cells, n*ncells*sizeof(double)) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    for (int i=0; i<n; i++) {
      adapt_grid(&in->grid[i], 3, host->cells + i*ncells);
    }
  }
  for (int i=0; i<n; i++) {
    make_grid_float(&in->grid[i], &in->grid_32bit[i]);
  }
  if (upload(s, g->in.grid, in->grid, grid_bytes) ||
      upload(s, g->in.grid_32bit, in->grid_32bit, n*sizeof(grid_float))) {
    return CUDEFT_ERROR;
  }

  // --- 2. ADD SAMPLES UNTIL EVERY ERROR IS ALLOWED ---
  // The main rounds continue the lattice of round number 0, as for the
  // power spectrum. One iteration: copy the active list, clear the sums of
  // its slots, add the points done ... goal - 1 (mixed on a GPU that is
  // slow in 64 bits), copy the sums back, and wait. finish_round reads them
  // in the layout [nactive][CUDEFT_NREP], without hits.
  cudeft_make_lattice(&lattice, 3, rounds.seed, 0);
  uint64_t done = 0;                 // points of each slot so far
  uint64_t goal = rounds.first_goal; // points after the next round
  while (x->nactive > 0 && done < rounds.max_points) {
    const uint64_t npoints  = goal - done;
    const size_t sums_bytes = x->nactive*CUDEFT_NREP*sizeof(double);
    int status = CUDEFT_OK;
    if (upload(s, g->active, x->active, x->nactive*sizeof(int)) ||
        clear(s, g->sums, sums_bytes)) {
      return CUDEFT_ERROR;
    }
    if (s->slow_double) {
      status = add_bispectrum_mixed(s, lattice, lnq_range, x->nactive, done,
                                    npoints);
    } else {
      status = start_bispectrum_sum(s, lattice, lnq_range, x->nactive, done,
                                    npoints, 0);
    }
    if (CUDEFT_OK != status ||
        download(s, host->sums, g->sums, sums_bytes) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    done = goal;
    goal = finish_round(x, host->sums, CUDEFT_NREP, 1, NULL, options->epsrel,
                        done, rounds.max_points);
  }
  for (int i=0; i<n; i++) {
    results[first + i] = x->result[i];
  }
  *nmissed += x->nmissed;
  return CUDEFT_OK;
}

// ============================================================================
// [SECTION] THE FUNCTIONS OF batch_gpu.h
//
// batch.c calls these three functions from choose_device,
// cudeft_has_batch_gpu, cudeft_pmm_batch and cudeft_bispec_batch. batch.c
// has checked the request before, and calls them only with at least one
// wavenumber or triangle. extern "C" gives them C names, so that the C code
// of batch.c can call them.
// ============================================================================

// ---------------------------------------------------------------------------
// 1 if CUDA finds a GPU, else 0
//
// cudaGetDeviceCount fails on a computer without a GPU or without the
// driver of NVIDIA, and the function then returns 0. With device = "auto",
// batch.c uses the GPU if this function returns 1.
//
// Side effects: the first call starts CUDA in the process, so a copy of the
// process made later with fork cannot use the GPU (source/cuda/README.md,
// section Limits). Thread safety: any thread may call it.
//
// Parameters: none
//
// Returns:
//   1 if a GPU is available, else 0
// ---------------------------------------------------------------------------
extern "C" int cudeft_gpu_available(void)
{
  int n = 0;
  return (cudaSuccess == cudaGetDeviceCount(&n) && n > 0) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// The loop terms of the power spectrum at every wavenumber of the request
// (p_mm with device = "gpu")
//
// The steps:
//   1. the input table of the linear spectrum (cudeft_spectrum_init), and
//      its rows in the layout of the GPU (make_spectrum_rows);
//   2. the buckets: cudeft_make_buckets sorts the wavenumbers into order
//      and groups up to 64 of them whose ln k differ by at most ln 4;
//   3. integrate_buckets: the integrals of every bucket.
// Every array is freed on every path. The result of wavenumber i goes to
// results[i], whatever the order of the request.
//
// Side effects: writes results; allocates and frees processor and GPU
// memory. GPU 0 is the current GPU of the calling thread afterwards
// (integrate_buckets). One line on stderr if an integral missed its
// allowed error (cudeft_warn_missed).
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no memory.
//
// Parameters:
//   request - the request: term, cutoff, linear spectrum and wavenumbers
//   options - the allowed errors and n_calls
//   results - output: the term at every wavenumber [(Mpc/h)^3] [nk]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after log_error wrote the reason
// ---------------------------------------------------------------------------
extern "C" int cudeft_gpu_pmm_batch(
    const cudeft_pmm_request* request,  // the request
    const cudeft_options* options,  // the allowed errors and n_calls
    double* results            // output [nk]
  )
{
  cudeft_spectrum table;
  if (CUDEFT_OK != cudeft_spectrum_init(&table, request->log_klin,
                                        request->log_plin, request->nrows)) {
    return CUDEFT_ERROR;
  }
  int status     = CUDEFT_ERROR;
  const size_t n = request->nk;
  double2* row   = make_spectrum_rows(&table, request->nrows);
  int* order     = (int*) malloc(n*sizeof(int));        // sorted wavenumbers
  int* first     = (int*) malloc((n + 1)*sizeof(int));  // first of each
                                                        // bucket
  if (NULL == row || NULL == order || NULL == first) {
    log_error("cudeft CUDA: no memory for %d wavenumbers", request->nk);
  } else {
    const int nbuckets = cudeft_make_buckets(request->logk_eval, request->nk,
                                             order, first);
    if (nbuckets > 0) {
      status = integrate_buckets(request, options, &table, row, order, first,
                                 nbuckets, results);
    }
  }
  free(row);
  free(order);
  free(first);
  cudeft_spectrum_free(&table);
  return status;
}

// ---------------------------------------------------------------------------
// The one-loop bispectrum of every triangle of the request (b_mmm with the
// term "1" and device = "gpu")
//
// The triangles run in groups of MAX_TRIANGLES, one group after the other
// (integrate_triangles). The workspace host, 3.1 MB, is allocated once
// with malloc, and the groups use it in turn. A group starts only if every
// group before it succeeded. The tree-level terms of the bispectrum never
// come here: batch.c computes them on the processor.
//
// Example. 1200 triangles give the groups 0 ... 511, 512 ... 1023 and
// 1024 ... 1199.
//
// Side effects: writes results; allocates and frees processor and GPU
// memory. GPU 0 is the current GPU of the calling thread afterwards
// (cudaSetDevice of open_state). One line on stderr if a triangle missed
// its allowed error (cudeft_warn_missed).
// Thread safety: several threads of the caller may call it at the same
// time, because the calls share no memory.
//
// Parameters:
//   request - the request: cutoff, linear spectrum and triangles
//   options - the allowed errors and n_calls
//   results - output: the bispectrum of every triangle [(Mpc/h)^6] [ntri]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR after log_error wrote the reason
// ---------------------------------------------------------------------------
extern "C" int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,  // the request
    const cudeft_options* options,  // the allowed errors and n_calls
    double* results            // output [ntri]
  )
{
  cudeft_spectrum table;
  if (CUDEFT_OK != cudeft_spectrum_init(&table, request->log_klin,
                                        request->log_plin, request->nrows)) {
    return CUDEFT_ERROR;
  }
  int status            = CUDEFT_ERROR;
  double2* row          = make_spectrum_rows(&table, request->nrows);
  bispectrum_host* host = (bispectrum_host*) malloc(sizeof(bispectrum_host));
  if (NULL == row || NULL == host) {
    log_error("cudeft CUDA: no memory for %d triangles", request->ntri);
  } else {
    gpu_state state;
    int nmissed = 0;  // triangles above their allowed error
    status = open_state(&state, sizeof(bispectrum_arrays), &table, row,
                        request->nrows);
    // One iteration: the group of the triangles first ... first + n - 1.
    for (int first=0; first<request->ntri; first+=MAX_TRIANGLES) {
      const int left = request->ntri - first;
      const int n    = (left < MAX_TRIANGLES) ? left : MAX_TRIANGLES;
      if (CUDEFT_OK == status) {
        status = integrate_triangles(&state, host, request, options, &table,
                                     first, n, results, &nmissed);
      }
    }
    status |= close_state(&state);
    cudeft_warn_missed(nmissed, request->ntri, 3, options);
  }
  free(row);
  free(host);
  cudeft_spectrum_free(&table);
  return status;
}
