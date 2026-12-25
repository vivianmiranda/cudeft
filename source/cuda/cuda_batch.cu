// ---------------------------------------------------------------------------
// cuda_batch.cu: the functions of batch_gpu.h on an NVIDIA GPU
//
// The GPU functions (__global__) are called stages here, since a kernel is a
// kernel F_n of perturbation theory.
// ---------------------------------------------------------------------------

#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "structs_cuda.h"
#include "../batch.h"
#include "../batch_gpu.h"
extern "C" {
  #include "../log.c/src/log.h"
}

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
// ============================================================================

// P(k) in 64 bits: exp(u) of the step u inside an interval is a polynomial of
// order 8, exact to 3e-15 for |u| <= MAX_HORNER
static __device__ __forceinline__ double linear_spectrum_double(
    const spectrum_double& spec,
    const double logk
  )
{
  const double x = logk - spec.logk0;
  int i = (int) floor(x*spec.inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec.max_idx) ? spec.max_idx : i;
  const double2 row = __ldg(&spec.row[i]);
  const double u    = (x - (double) i*spec.dk)*row.y;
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

// ln P(k) in 32 bits
static __device__ __forceinline__ float ln_spectrum_float(
    const spectrum_float& spec,
    const float logk
  )
{
  const float x = logk - spec.logk0;
  int i = __float2int_rd(x*spec.inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec.max_idx) ? spec.max_idx : i;
  const float2 row = __ldg(&spec.row[i]);
  return fmaf(x - (float) i*spec.dk, row.y, row.x);
}

// Coordinate d of the point idx of replicate r, in (0, 1)
static __device__ __forceinline__ double lattice_point_double(
    const cudeft_lattice& lattice,
    const int r,
    const uint64_t idx,
    const int d
  )
{
  const uint64_t position = lattice.shift[r][d] + idx*lattice.alpha[d];
  return ((double) (position >> 12) + 0.5)*(1.0/4503599627370496.0);  // 2^-52
}

// The variable of the coordinate u through the importance grid of one axis
static __device__ __forceinline__ double map_axis_double(
    const double* edge,        // [CUDEFT_GRID_NCELLS + 1]
    const double u,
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

static __device__ __forceinline__ void map_point_double(
    const int ndim,            // a literal at every call unrolls the loop
    const cudeft_lattice& lattice,
    const cudeft_grid& grid,
    const int r,
    const uint64_t idx,
    double* x,                 // output [ndim]
    int* cell,                 // output [ndim]
    double* jacobian           // output
  )
{
  *jacobian = 1.0;
  #pragma unroll
  for (int d=0; d<ndim; d++) {
    double factor = 1.0;
    x[d] = map_axis_double(grid.edge[d],
                           lattice_point_double(lattice, r, idx, d), &cell[d],
                           &factor);
    *jacobian *= factor;
  }
}

// The same point in 32 bits, from the upper 24 bits of its position
static __device__ __forceinline__ void map_point_float(
    const int ndim,            // a literal at every call unrolls the loop
    const cudeft_lattice& lattice,
    const grid_float& grid,
    const int r,
    const uint64_t idx,
    float* x,                  // output [ndim]
    float* jacobian            // output
  )
{
  *jacobian = 1.0f;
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
// ============================================================================

// Copy a struct, or its first bytes, to shared memory. Every thread copies
// every THREADS_PER_BLOCK-th word.
static __device__ __forceinline__ void load_shared(
    void* target,              // shared
    const void* source,
    const int bytes,           // a multiple of 4
    const int t
  )
{
  uint32_t* to         = (uint32_t*) target;
  const uint32_t* from = (const uint32_t*) source;
  for (int i=t; i<bytes/4; i+=THREADS_PER_BLOCK) {
    to[i] = __ldg(&from[i]);
  }
}

static __device__ __forceinline__ void clear_shared(
    double* target,            // shared [n]
    const int n,
    const int t
  )
{
  for (int i=t; i<n; i+=THREADS_PER_BLOCK) {
    target[i] = 0.0;
  }
}

static __device__ __forceinline__ double warp_sum(double value)
{
  value += __shfl_down_sync(WHOLE_WARP, value, 16);
  value += __shfl_down_sync(WHOLE_WARP, value, 8);
  value += __shfl_down_sync(WHOLE_WARP, value, 4);
  value += __shfl_down_sync(WHOLE_WARP, value, 2);
  value += __shfl_down_sync(WHOLE_WARP, value, 1);
  return value;                // the sum of the warp, in lane 0 only
}

static __device__ __forceinline__ void count_hits(
    const int is_hit,
    unsigned int* hits,
    const int lane
  )
{
  const unsigned int mask = __ballot_sync(WHOLE_WARP, is_hit);
  if (0 == lane && 0u != mask) {
    atomicAdd(hits, __popc(mask));
  }
}

// Add the sums of the warps of a block to the sums on the GPU
static __device__ __forceinline__ void add_block(
    double* sums,              // [n]
    const double* block,       // shared [n][WARPS_PER_BLOCK]
    const int n,               // at most THREADS_PER_BLOCK
    const int t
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

static __device__ __forceinline__ void add_block_cells(
    double* cells,             // [ndim*CUDEFT_GRID_NCELLS]
    const double* block,       // shared, of the same size
    const int ndim,
    const int t
  )
{
  for (int i=t; i<ndim*CUDEFT_GRID_NCELLS; i+=THREADS_PER_BLOCK) {
    if (0.0 != block[i]) {
      atomicAdd(&cells[i], block[i]);
    }
  }
}

// Append the samples of a warp that need 64 bits to the list. Lane 0 reserves
// the places of all of them.
static __device__ __forceinline__ void append_hard(
    const int is_hard,
    const uint64_t item,
    uint64_t* hard,
    unsigned int* nhard,
    const int lane
  )
{
  const unsigned int mask = __ballot_sync(WHOLE_WARP, is_hard);
  if (0u == mask) {
    return;
  }
  unsigned int place = 0;
  if (0 == lane) {
    place = atomicAdd(nhard, (unsigned int) __popc(mask));
  }
  place = __shfl_sync(WHOLE_WARP, place, 0);
  if (is_hard) {
    hard[place + __popc(mask & ((1u << lane) - 1u))] = item;
  }
}

// Add a value of each thread of a warp to its sum. Almost always all threads
// have the same sum, and one of them adds the total.
static __device__ __forceinline__ void add_listed(
    double* sum,
    const double value,
    const int is_same_sum,     // 1 if sum is the same in all lanes
    const int lane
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
// blockIdx.y is the replicate, and the threads of the blocks in x share the
// points first ... first + npoints - 1. Each thread adds samples of them.
// ============================================================================

// P22, P13 and quad: variables ln r and mu, each point with its mirror 1 - mu
static __global__ void sum_one_loop(
    const int is_quad,
    const spectrum_double spec,
    bucket_arrays* g,          // reads bucket and grid, adds to sums, and to
                               // cells or hits
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t npoints,
    const int samples,
    const int do_adapt         // 1 to fill cells, 0 to fill hits
  )
{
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

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  const double front    = 0.5/(2.0*CUDEFT_PI*CUDEFT_PI);
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const int is_active   = (offset < npoints);
    one_loop_double a = {0.0};
    one_loop_double b = {0.0};
    int cell[2] = {0, 0};
    double lnr  = 0.0;
    double J    = 0.0;
    if (is_active) {
      const uint64_t idx = first + offset;
      int mirror_cell    = 0;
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
      const double q  = exp(lnr);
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

    double weight = 0.0;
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
    if (do_adapt && weight > 0.0) {
      atomicAdd(&cells[cell[0]], weight);
      atomicAdd(&cells[CUDEFT_GRID_NCELLS + cell[1]], weight);
    }
  }

  add_block(g->sums + r*nk, &block[0][0], nk, t);
  if (do_adapt) {
    add_block_cells(g->cells, cells, 2, t);
  }
}

// A sample of two loops in 64 bits
typedef struct
{
  double lnr1;                 // see momenta_double
  double lnr2;
  double jacobian;
  two_loops_double kernel;
} sample_double;

// Returns 0, without the kernels, if no active wavenumber has both momenta
// between log_qmin and log_cutoff, and 1 otherwise.
static __device__ __forceinline__ int make_sample_double(
    const cudeft_bucket& bucket,
    const cudeft_grid& grid,
    const cudeft_lattice& lattice,
    const int r,
    const uint64_t idx,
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

static __device__ __forceinline__ double sample_value_double(
    const spectrum_double& spec,
    const cudeft_bucket& bucket,
    const sample_double& sample,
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

// A sample of two loops in 32 bits
typedef struct
{
  float lnr1;
  float lnr2;
  float ln_jacobian;
  two_loops_float kernel;
} sample_float;

// 1 if the kernels lose too many digits in 32 bits: a momentum of the diagrams
// is short, or the loop momenta are far from k or from each other
static __device__ __forceinline__ int is_hard(const momenta_float& p)
{
  const float R1    = p.r1*p.r1;
  const float R2    = p.r2*p.r2;
  const float least = fmaxf(1.0f, R2)*HARD_MIN_NORM2;
  const float all   = 1.0f + R1 + R2;
  const float A2    = 2.0f*p.A;
  const float B2    = 2.0f*p.B;
  const float C2    = 2.0f*p.C;
  return p.r1 < HARD_MIN_R1 ||
         p.r2 > HARD_MAX_R2 ||
         p.r2 > HARD_MAX_RATIO*p.r1 ||
         1.0f + R1 - A2 < least ||       // |k - r1|^2
         1.0f + R2 - B2 < least ||       // |k - r2|^2
         1.0f + R2 + B2 < least ||
         R1 + R2 - C2 < least ||         // |r1 - r2|^2
         R1 + R2 + C2 < least ||
         all - A2 - B2 + C2 < least ||   // |k - r1 - r2|^2
         all + A2 - B2 - C2 < least ||
         all - A2 + B2 - C2 < least ||
         all + A2 + B2 + C2 < least;
}

// Returns SAMPLE_OUTSIDE, SAMPLE_HARD, or SAMPLE_EASY with the sample. The
// stages that call it agree, since it uses no 64-bit number.
static __device__ __forceinline__ int make_sample_float(
    const gpu_bucket& bucket,
    const grid_float& grid,
    const cudeft_lattice& lattice,
    const int r,
    const uint64_t idx,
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

// The factors k^6, P(k) and P of both loop momenta enter as logarithms, whose
// sum stays in the range of a float.
static __device__ __forceinline__ double sample_value_float(
    const spectrum_float& spec,
    const gpu_bucket& bucket,
    const sample_float& sample,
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

// P51, P42, P33a and P33b in 64 bits
static __global__ void sum_two_loops(
    const spectrum_double spec,
    bucket_arrays* g,          // reads bucket and grid, adds to sums, and to
                               // cells or hits
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t npoints,
    const int samples,
    const int do_adapt         // 1 to fill cells, 0 to fill hits
  )
{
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

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    sample_double sample  = {0.0};
    int cell[5]   = {0, 0, 0, 0, 0};
    int is_active = 0;
    if (offset < npoints) {
      is_active = make_sample_double(bucket, grid, lattice, r, first + offset,
                                     cell, &sample);
    }
    if (!__any_sync(WHOLE_WARP, is_active)) {
      continue;
    }

    double weight = 0.0;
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

  add_block(g->sums + r*nk, &block[0][0], nk, t);
  if (do_adapt) {
    add_block_cells(g->cells, cells, 5, t);
  }
}

// The same in 32 bits. The hard samples go to the list g->hard instead.
static __global__ void sum_two_loops_32bit(
    const spectrum_float spec,
    bucket_arrays* g,          // reads bucket and grid_32bit, adds to sums,
                               // hits, hard and nhard
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t npoints,
    const int samples
  )
{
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

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const uint64_t idx    = first + offset;
    sample_float sample   = {0.0f};
    int type = SAMPLE_OUTSIDE;
    if (offset < npoints) {
      type = make_sample_float(bucket, grid, lattice, r, idx, &sample);
    }
    append_hard(SAMPLE_HARD == type, ((uint64_t) r << HARD_R_SHIFT) | idx,
                g->hard, &g->nhard, lane);
    if (!__any_sync(WHOLE_WARP, SAMPLE_EASY == type)) {
      continue;
    }
    for (int j=0; j<nk; j++) {
      double value = 0.0;
      if (SAMPLE_EASY == type) {
        value = sample_value_float(spec, bucket, sample, j);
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
  add_block(g->sums + r*nk, &block[0][0], nk, t);
}

// The hard samples of the list in 64 bits. blockIdx.x is the only axis.
static __global__ void sum_two_loops_hard(
    const spectrum_double spec,
    bucket_arrays* g,          // reads bucket, grid and hard, adds to sums and
                               // hits
    const cudeft_lattice lattice,
    const unsigned int nhard,  // length of the list
    const int samples
  )
{
  __shared__ gpu_bucket shared;
  __shared__ cudeft_grid grid;
  const int t    = threadIdx.x;
  const int lane = t % WARP;
  load_shared(&shared, &g->bucket, sizeof(shared), t);
  load_shared(&grid, &g->grid, sizeof(grid), t);
  __syncthreads();
  const cudeft_bucket& bucket = shared.b;
  const int nk                = bucket.nk;

  for (int i=0; i<samples; i++) {
    // The threads of a warp take neighboring items, which almost always belong
    // to one replicate.
    const unsigned int n = (blockIdx.x*samples + i)*THREADS_PER_BLOCK + t;
    const int is_active  = (n < nhard);
    if (!__any_sync(WHOLE_WARP, is_active)) {
      continue;
    }
    sample_double sample = {0.0};
    int has_sample = 0;
    int r          = 0;
    if (is_active) {
      const uint64_t item = g->hard[n];
      const uint64_t idx  = item & ((1ULL << HARD_R_SHIFT) - 1ULL);
      int cell[5];
      r          = (int) (item >> HARD_R_SHIFT);
      has_sample = make_sample_double(bucket, grid, lattice, r, idx, cell,
                                      &sample);
    }
    const int r_of_lane0 = __shfl_sync(WHOLE_WARP, r, 0);
    const int is_same_r  = __all_sync(WHOLE_WARP,
                                      !is_active || r == r_of_lane0);
    for (int j=0; j<nk; j++) {
      double value = 0.0;
      if (has_sample) {
        value = sample_value_double(spec, bucket, sample, j);
      }
      add_listed(&g->sums[r*nk + j], value, is_same_r, lane);
      count_hits(0 == r && 0.0 != value, &g->hits[j], lane);
    }
  }
}

// CORRECTION_STEP times the 64-bit minus the 32-bit value of every
// CORRECTION_STEP-th sample. It removes the bias of the 32-bit sums.
static __global__ void correct_two_loops(
    const spectrum_double spec,
    const spectrum_float spec_float,
    bucket_arrays* g,          // reads bucket and both grids, adds to sums
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t ncorrect,   // corrected samples of each replicate
    const int samples
  )
{
  __shared__ gpu_bucket bucket;
  __shared__ cudeft_grid grid;
  __shared__ grid_float grid_32bit;
  __shared__ double block[CUDEFT_MAX_BATCH_K][WARPS_PER_BLOCK];
  const int t    = threadIdx.x;
  const int lane = t % WARP;
  const int r    = blockIdx.y;
  load_shared(&bucket, &g->bucket, sizeof(bucket), t);
  load_shared(&grid, &g->grid, sizeof(grid), t);
  load_shared(&grid_32bit, &g->grid_32bit, sizeof(grid_32bit), t);
  __syncthreads();
  const int nk = bucket.b.nk;
  clear_shared(&block[0][0], nk*WARPS_PER_BLOCK, t);
  __syncthreads();

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const uint64_t idx    = first + offset*CORRECTION_STEP;
    sample_double exact   = {0.0};
    sample_float sample   = {0.0f};
    int type      = SAMPLE_OUTSIDE;
    int has_exact = 0;
    if (offset < ncorrect) {
      type = make_sample_float(bucket, grid_32bit, lattice, r, idx, &sample);
    }
    if (SAMPLE_EASY == type) {
      int cell[5];
      has_exact = make_sample_double(bucket.b, grid, lattice, r, idx, cell,
                                     &exact);
    }
    if (!__any_sync(WHOLE_WARP, SAMPLE_EASY == type)) {
      continue;
    }
    for (int j=0; j<nk; j++) {
      double value = 0.0;
      if (has_exact) {
        value = sample_value_double(spec, bucket.b, exact, j);
      }
      if (SAMPLE_EASY == type) {
        value -= sample_value_float(spec_float, bucket, sample, j);
      }
      const double total = warp_sum((double) CORRECTION_STEP*value);
      if (0 == lane) {
        block[j][t/WARP] += total;
      }
    }
  }
  add_block(g->sums + r*nk, &block[0][0], nk, t);
}

// ============================================================================
// [SECTION] STAGES OF THE BISPECTRUM
//
// blockIdx.y is a slot: replicate slot % CUDEFT_NREP of the active triangle
// slot/CUDEFT_NREP. The variables are ln q, the cosine of q with k1, and the
// angle of q around k1.
// ============================================================================

static __device__ __forceinline__ double bispectrum_value_double(
    const spectrum_double& spec,
    const cudeft_triangle& triangle,
    const cudeft_grid& grid,
    const double lnq_range,
    const cudeft_lattice& lattice,
    const int r,
    const uint64_t idx,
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
  const sides_double sides = make_sides_double(triangle);
  loop_point_double point  = place_loop_point_double(triangle, sides, q2,
                                                     q*s*cphi, q*mu);
  #pragma unroll
  for (int i=0; i<3; i++) {
    if (point.minus2[i] > 0.0) {
      point.P_minus[i] = linear_spectrum_double(spec,
                                                0.5*log(point.minus2[i]));
    }
    if (point.plus2[i] > 0.0) {
      point.P_plus[i] = linear_spectrum_double(spec, 0.5*log(point.plus2[i]));
    }
  }
  const double P_q = linear_spectrum_double(spec, lnq);
  return jacobian*(front*(q2*q)*P_q*sum_diagrams_double(sides, point));
}

// Returns SAMPLE_HARD without a value, or SAMPLE_EASY. The stages that call it
// agree, since it uses no 64-bit number.
static __device__ __forceinline__ int bispectrum_value_float(
    const spectrum_float& spec,
    const triangle_float& triangle,
    const grid_float& grid,
    const float lnq_range,
    const cudeft_lattice& lattice,
    const int r,
    const uint64_t idx,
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

  const float least = fmaxf(triangle.k_max2, q2)*HARD_MIN_SIDE2;
  int is_easy = q_k1 >= HARD_MIN_Q*triangle.k_min &&
                q_k1 <= HARD_MAX_Q*triangle.k_max;
  #pragma unroll
  for (int i=0; i<3; i++) {
    is_easy = is_easy && point.minus2[i] >= least && point.plus2[i] >= least;
  }
  *value = 0.0f;
  if (!is_easy) {
    return SAMPLE_HARD;
  }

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

// Add a number of each thread of a block to sum
static __device__ __forceinline__ void add_threads(
    double* sum,
    double* block,             // shared [WARPS_PER_BLOCK]
    const double value,
    const int t
  )
{
  const double total = warp_sum(value);
  if (0 == t % WARP) {
    block[t/WARP] = total;
  }
  add_block(sum, block, 1, t);
}

static __global__ void sum_bispectrum(
    const spectrum_double spec,
    bispectrum_arrays* g,      // reads triangle, grid and active, adds to sums
                               // and cells
    const double lnq_range,
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t npoints,
    const int samples,
    const int do_adapt         // 1 to fill cells
  )
{
  __shared__ cudeft_grid grid;
  __shared__ double block[WARPS_PER_BLOCK];
  __shared__ double cells[3*CUDEFT_GRID_NCELLS];
  const int t    = threadIdx.x;
  const int slot = blockIdx.y;
  const int a    = slot/CUDEFT_NREP;
  const int r    = slot % CUDEFT_NREP;
  const cudeft_triangle triangle = g->in.triangle[g->active[a]];
  load_shared(&grid, &g->in.grid[g->active[a]], 3*sizeof(grid.edge[0]), t);
  clear_shared(cells, do_adapt ? 3*CUDEFT_GRID_NCELLS : 0, t);
  __syncthreads();

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  double total = 0.0;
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
  add_threads(&g->sums[slot], block, total, t);
  if (do_adapt) {
    add_block_cells(g->cells + a*3*CUDEFT_GRID_NCELLS, cells, 3, t);
  }
}

// The same in 32 bits. The hard samples go to the list g->hard instead. The
// launch bounds give the compiler the registers for three blocks at a time.
static __global__ __launch_bounds__(THREADS_PER_BLOCK, 3)
void sum_bispectrum_32bit(
    const spectrum_float spec,
    bispectrum_arrays* g,      // reads triangle_32bit, grid_32bit and active,
                               // adds to sums, hard and nhard
    const float lnq_range,
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t npoints,
    const int samples
  )
{
  __shared__ grid_float grid;
  __shared__ double block[WARPS_PER_BLOCK];
  const int t    = threadIdx.x;
  const int slot = blockIdx.y;
  const int i_triangle = g->active[slot/CUDEFT_NREP];
  const int r          = slot % CUDEFT_NREP;
  const triangle_float triangle = g->in.triangle_32bit[i_triangle];
  load_shared(&grid, &g->in.grid_32bit[i_triangle], 3*sizeof(grid.edge[0]), t);
  __syncthreads();

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  double total = 0.0;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    const uint64_t idx    = first + offset;
    float value = 0.0f;
    int type    = SAMPLE_OUTSIDE;
    if (offset < npoints) {
      type = bispectrum_value_float(spec, triangle, grid, lnq_range, lattice, r,
                                    idx, &value);
    }
    total += (double) value;
    append_hard(SAMPLE_HARD == type,
                ((uint64_t) slot << HARD_SLOT_SHIFT) | idx, g->hard, &g->nhard,
                t % WARP);
  }
  add_threads(&g->sums[slot], block, total, t);
}

// The hard samples of the list in 64 bits, one in each thread
static __global__ void sum_bispectrum_hard(
    const spectrum_double spec,
    bispectrum_arrays* g,      // reads triangle, grid, active and hard, adds
                               // to sums
    const double lnq_range,
    const cudeft_lattice lattice,
    const unsigned int nhard   // length of the list
  )
{
  const unsigned int n = blockIdx.x*THREADS_PER_BLOCK + threadIdx.x;
  const int is_active  = (n < nhard);
  double value = 0.0;
  int slot     = 0;
  if (is_active) {
    const uint64_t item = g->hard[n];
    const uint64_t idx  = item & ((1ULL << HARD_SLOT_SHIFT) - 1ULL);
    slot = (int) (item >> HARD_SLOT_SHIFT);
    const int i = g->active[slot/CUDEFT_NREP];
    const cudeft_triangle triangle = g->in.triangle[i];
    int cell[3];
    value = bispectrum_value_double(spec, triangle, g->in.grid[i], lnq_range,
                                    lattice, slot % CUDEFT_NREP, idx, cell);
  }
  const int slot_of_lane0 = __shfl_sync(WHOLE_WARP, slot, 0);
  const int is_same_slot  = __all_sync(WHOLE_WARP,
                                       !is_active || slot == slot_of_lane0);
  add_listed(&g->sums[slot], value, is_same_slot, threadIdx.x % WARP);
}

// See correct_two_loops.
static __global__ void correct_bispectrum(
    const spectrum_double spec,
    const spectrum_float spec_float,
    bispectrum_arrays* g,      // reads the triangles and grids in both
                               // precisions and active, adds to sums
    const double lnq_range,
    const cudeft_lattice lattice,
    const uint64_t first,
    const uint64_t ncorrect,   // corrected samples of each replicate
    const int samples
  )
{
  __shared__ cudeft_grid grid;
  __shared__ grid_float grid_32bit;
  __shared__ double block[WARPS_PER_BLOCK];
  const int t    = threadIdx.x;
  const int slot = blockIdx.y;
  const int i_triangle = g->active[slot/CUDEFT_NREP];
  const int r          = slot % CUDEFT_NREP;
  const cudeft_triangle triangle      = g->in.triangle[i_triangle];
  const triangle_float triangle_32bit = g->in.triangle_32bit[i_triangle];
  load_shared(&grid, &g->in.grid[i_triangle], 3*sizeof(grid.edge[0]), t);
  load_shared(&grid_32bit, &g->in.grid_32bit[i_triangle],
              3*sizeof(grid_32bit.edge[0]), t);
  __syncthreads();

  const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
  double total = 0.0;
  for (int i=0; i<samples; i++) {
    const uint64_t offset = thread*samples + i;
    if (offset >= ncorrect) {
      break;
    }
    const uint64_t idx = first + offset*CORRECTION_STEP;
    float value = 0.0f;
    const int type = bispectrum_value_float(spec_float, triangle_32bit,
                       grid_32bit, (float) lnq_range, lattice, r, idx, &value);
    if (SAMPLE_EASY == type) {
      int cell[3];
      const double exact = bispectrum_value_double(spec, triangle, grid,
                             lnq_range, lattice, r, idx, cell);
      total += (double) CORRECTION_STEP*(exact - (double) value);
    }
  }
  add_threads(&g->sums[slot], block, total, t);
}

// ============================================================================
// [SECTION] THE PROCESSOR SIDE
//
// Every int function returns CUDEFT_OK, or CUDEFT_ERROR after log_error wrote
// the reason, if its comment does not say otherwise.
// ============================================================================

static int failed(             // CUDEFT_ERROR after an error of CUDA
    const cudaError_t error,
    const char* action         // what the call did, for the message
  )
{
  if (cudaSuccess == error) {
    return CUDEFT_OK;
  }
  log_error("cudeft CUDA: %s failed: %s", action, cudaGetErrorString(error));
  return CUDEFT_ERROR;
}

static int upload(
    gpu_state* s,
    void* target,              // on the GPU
    const void* source,
    const size_t bytes
  )
{
  return failed(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice,
                                s->stream), "copying the input");
}

static int download(           // target is complete after wait_for
    gpu_state* s,
    void* target,
    const void* source,        // on the GPU
    const size_t bytes
  )
{
  return failed(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToHost,
                                s->stream), "copying the sums");
}

static int clear(
    gpu_state* s,
    void* target,              // on the GPU
    const size_t bytes
  )
{
  return failed(cudaMemsetAsync(target, 0, bytes, s->stream),
                "clearing the sums");
}

static int wait_for(gpu_state* s)
{
  return failed(cudaStreamSynchronize(s->stream), "adding the samples");
}

static int check_launch(void)  // a launch reports its error only here
{
  return failed(cudaGetLastError(), "starting a stage");
}

// Blocks for n points with the given number of samples in each thread
static unsigned int blocks(
    const uint64_t n,
    const int samples
  )
{
  const uint64_t per_block = (uint64_t) THREADS_PER_BLOCK*samples;
  return (unsigned int) ((n + per_block - 1)/per_block);
}

// The 32-bit fields of a bucket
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

static void make_grid_float(
    const cudeft_grid* grid,
    grid_float* out
  )
{
  for (int d=0; d<CUDEFT_MAX_NDIM; d++) {
    for (int c=0; c<=CUDEFT_GRID_NCELLS; c++) {
      out->edge[d][c] = (float) grid->edge[d][c];
    }
  }
}

// The triangle in units of k1. The spectra are divided by the sum of the three
// P(k_i), at least 1, which keeps their products within the range of a float.
static void make_triangle_float(
    const cudeft_triangle* t,
    triangle_float* out
  )
{
  const double inv_k  = 1.0/t->k1;
  const double inv_k2 = inv_k*inv_k;
  const double P_sum  = t->P1 + t->P2 + t->P3;
  const double scale  = 1.0/((P_sum > 1.0) ? P_sum : 1.0);
  const double scale2 = scale*scale;
  double k_min = (t->k2 < t->k3) ? t->k2*inv_k : t->k3*inv_k;
  double k_max = (t->k2 > t->k3) ? t->k2*inv_k : t->k3*inv_k;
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

// Adapt the grid to the weights of its cells. The two radial variables of two
// loops are alike and share one axis.
static void adapt_grid(
    cudeft_grid* grid,
    const int ndim,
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

// Add the sums of a round to the totals, and drop the integrals whose error is
// allowed from the active ones. Returns the points of the next round.
static uint64_t finish_round(
    integral_set* x,
    const double* sums,        // of the active integrals and replicates
    const int integral_step,   // distance of two integrals in sums
    const int replicate_step,  // distance of two replicates
    const unsigned int* hits,  // nonzero samples [x->nactive], or NULL
    const double epsrel,
    const uint64_t done,       // points of each replicate so far
    const uint64_t max_points
  )
{
  double max_excess = 0.0;
  int nnext = 0;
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
    const double excess = (allowed > 0.0) ? error/allowed
                                          : CUDEFT_NO_ERROR_EXCESS;
    max_excess       = (excess > max_excess) ? excess : max_excess;
    x->active[nnext] = i;
    nnext++;
  }
  x->nactive = nnext;
  return cudeft_next_goal(done, max_excess, max_points);
}

// Rows of the spectrum for the GPU: nrows double2, then nrows float2. NULL if
// there is no memory.
static double2* make_spectrum_rows(
    const cudeft_spectrum* table,
    const int nrows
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

// Memory, stream and spectrum of one worker. close_state releases them, also
// after an error.
static int open_state(
    gpu_state* s,              // output
    const int gpu,
    const size_t bytes,        // of the arrays
    const cudeft_spectrum* table,
    const double2* row,        // see make_spectrum_rows
    const int nrows
  )
{
  const size_t rows_start = (bytes + 255)/256*256;  // aligned for double2
  const size_t rows_bytes = (size_t) nrows*(sizeof(double2) + sizeof(float2));
  int ratio = 0;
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
// ============================================================================

// Start the 64-bit sums of the points first ... first + npoints - 1. do_adapt
// is 1 in the rounds that adapt the grid.
static int start_sum(
    gpu_state* s,
    const int term,
    const cudeft_lattice& lattice,
    const uint64_t first,
    const uint64_t npoints,
    const int do_adapt
  )
{
  bucket_arrays* g    = (bucket_arrays*) s->memory;
  const int is_2loop  = (CUDEFT_PMM_2LOOP == term);
  const uint64_t many = is_2loop ? MANY_POINTS : MANY_POINTS_ONE_LOOP;
  const int samples   = (npoints >= many) ? MANY_SAMPLES : FEW_SAMPLES;
  const dim3 grid(blocks(npoints, samples), CUDEFT_NREP);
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

// The same sums of two loops in 32 bits, corrected by every CORRECTION_STEP-th
// sample in both precisions. The samples that need 64 bits go to a list. A
// chunk has at most as many samples as the list has places.
static int add_two_loops_mixed(
    gpu_state* s,
    const cudeft_lattice& lattice,
    const uint64_t first,
    const uint64_t npoints,    // a multiple of CORRECTION_STEP
    uint64_t* nhard            // output: number of listed samples
  )
{
  bucket_arrays* g = (bucket_arrays*) s->memory;
  const uint64_t max_chunk = MAX_HARD/CUDEFT_NREP/CORRECTION_STEP
                             *CORRECTION_STEP;
  *nhard = 0;
  for (uint64_t offset=0; offset<npoints; offset+=max_chunk) {
    const uint64_t start = first + offset;
    const uint64_t left  = npoints - offset;
    const uint64_t n     = (left < max_chunk) ? left : max_chunk;
    const int samples    = (n >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
    const dim3 grid(blocks(n, samples), CUDEFT_NREP);
    if (clear(s, &g->nhard, sizeof(g->nhard))) {
      return CUDEFT_ERROR;
    }
    sum_two_loops_32bit<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec_float, g, lattice, start, n, samples);

    const uint64_t ncorrect = n/CORRECTION_STEP;
    const int per_thread    = (ncorrect >= MANY_CORRECTIONS) ? FEW_SAMPLES : 1;
    const dim3 correction(blocks(ncorrect, per_thread), CUDEFT_NREP);
    correct_two_loops<<<correction, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, s->spec_float, g, lattice, start, ncorrect, per_thread);

    unsigned int listed = 0;
    if (check_launch() ||
        download(s, &listed, &g->nhard, sizeof(listed)) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    *nhard += listed;
    if (0 == listed) {
      continue;
    }
    int samples_hard = 1;
    if (listed >= MANY_HARD) {
      samples_hard = MANY_SAMPLES_HARD;
    } else if (listed >= SOME_HARD) {
      samples_hard = FEW_SAMPLES;
    }
    const dim3 list(blocks(listed, samples_hard));
    sum_two_loops_hard<<<list, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, g, lattice, listed, samples_hard);
    if (check_launch()) {
      return CUDEFT_ERROR;
    }
  }
  return CUDEFT_OK;
}

// All wavenumbers of one bucket, as integrate of batch.c
static int integrate_bucket(
    gpu_state* s,
    const cudeft_spectrum* table,
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const int* wavenumber,     // their numbers in the request [nk]
    const int nk,
    double* results            // output, of the whole request
  )
{
  bucket_arrays* g        = (bucket_arrays*) s->memory;
  const int term          = request->term;
  const int ndim          = (CUDEFT_PMM_2LOOP == term) ? 5 : 2;
  const double log_cutoff = log(request->lambda);
  cudeft_rounds rounds    = cudeft_make_rounds(ndim, options->n_calls);
  double logk[CUDEFT_MAX_BATCH_K];
  double P_k[CUDEFT_MAX_BATCH_K];
  double weight[CUDEFT_MAX_BATCH_K];
  double sums[CUDEFT_NREP*CUDEFT_MAX_BATCH_K];
  double cells[CUDEFT_MAX_NDIM*CUDEFT_GRID_NCELLS];
  unsigned int hits[CUDEFT_MAX_BATCH_K];
  integral_set x;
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

  gpu_bucket bucket;
  cudeft_grid grid;
  grid_float grid_32bit;
  cudeft_lattice lattice;
  const size_t cells_bytes = ndim*CUDEFT_GRID_NCELLS*sizeof(double);
  size_t sums_bytes        = CUDEFT_NREP*nk*sizeof(double);

  // --- 1. ADAPT THE IMPORTANCE GRID ---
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
  // two loops are multiples of it. It does not pay if most samples are hard.
  int is_mixed = 0;
  if (CUDEFT_PMM_2LOOP == term) {
    rounds.max_points -= rounds.max_points % CORRECTION_STEP;
    is_mixed = s->slow_double &&
               (log_cutoff - logk[nk - 1] <= MAX_LN_CUTOFF_MIXED);
  }
  cudeft_make_lattice(&lattice, ndim, rounds.seed, 0);
  uint64_t done = 0;
  uint64_t goal = rounds.first_goal;
  while (x.nactive > 0 && done < rounds.max_points) {
    const uint64_t npoints  = goal - done;
    const size_t hits_bytes = x.nactive*sizeof(unsigned int);
    uint64_t nhard          = 0;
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
      status = add_two_loops_mixed(s, lattice, done, npoints, &nhard);
    } else {
      status = start_sum(s, term, lattice, done, npoints, 0);
    }
    if (CUDEFT_OK != status ||
        download(s, sums, g->sums, sums_bytes) ||
        download(s, hits, g->hits, hits_bytes) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    if (0 == done && nhard > (npoints*CUDEFT_NREP*MAX_HARD_PERCENT)/100ULL) {
      is_mixed = 0;
    }
    done = goal;
    goal = finish_round(&x, sums, 1, x.nactive, hits, options->epsrel, done,
                        rounds.max_points);
  }
  for (int i=0; i<nk; i++) {
    results[wavenumber[i]] = x.result[i];
  }
  return CUDEFT_OK;
}

// All buckets, with WORKERS_PER_GPU threads for each GPU. A worker stops after
// an error, and the reduction passes it on.
static int integrate_buckets(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const cudeft_spectrum* table,
    const double2* row,        // see make_spectrum_rows
    const int* order,          // wavenumbers by size [nk]
    const int* first,          // first of each bucket [nbuckets + 1]
    const int nbuckets,
    double* results
  )
{
  int ngpus = 0;
  if (failed(cudaGetDeviceCount(&ngpus), "counting the GPUs")) {
    return CUDEFT_ERROR;
  }
  int nworkers = ngpus*WORKERS_PER_GPU;
  nworkers     = (nworkers > nbuckets) ? nbuckets : nworkers;
  // One loop and quad need no list of hard samples.
  size_t bytes = offsetof(bucket_arrays, hard);
  if (CUDEFT_PMM_2LOOP == request->term) {
    bytes = sizeof(bucket_arrays);
  }

  int status = CUDEFT_OK;
  #pragma omp parallel num_threads(nworkers) reduction(|:status)
  {
    gpu_state state;
    status = open_state(&state, omp_get_thread_num() % ngpus, bytes, table,
                        row, request->nrows);
    #pragma omp for schedule(dynamic,1)
    for (int b=0; b<nbuckets; b++) {
      if (CUDEFT_OK == status) {
        status = integrate_bucket(&state, table, request, options,
                                  order + first[b], first[b + 1] - first[b],
                                  results);
      }
    }
    status |= close_state(&state);
  }
  return status;
}

// ============================================================================
// [SECTION] THE BISPECTRUM
// ============================================================================

static int start_bispectrum_sum(
    gpu_state* s,
    const cudeft_lattice& lattice,
    const double lnq_range,
    const int nactive,
    const uint64_t first,
    const uint64_t npoints,
    const int do_adapt
  )
{
  bispectrum_arrays* g = (bispectrum_arrays*) s->memory;
  const int samples    = (npoints >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
  const dim3 grid(blocks(npoints, samples), nactive*CUDEFT_NREP);
  sum_bispectrum<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
    s->spec, g, lnq_range, lattice, first, npoints, samples, do_adapt);
  return check_launch();
}

// The same as add_two_loops_mixed, for all active triangles
static int add_bispectrum_mixed(
    gpu_state* s,
    const cudeft_lattice& lattice,
    const double lnq_range,
    const int nactive,
    const uint64_t first,
    const uint64_t npoints     // a multiple of CORRECTION_STEP
  )
{
  bispectrum_arrays* g      = (bispectrum_arrays*) s->memory;
  const unsigned int nslots = nactive*CUDEFT_NREP;
  const uint64_t max_chunk  = MAX_HARD/nslots/CORRECTION_STEP*CORRECTION_STEP;
  for (uint64_t offset=0; offset<npoints; offset+=max_chunk) {
    const uint64_t start = first + offset;
    const uint64_t left  = npoints - offset;
    const uint64_t n     = (left < max_chunk) ? left : max_chunk;
    const int samples    = (n >= MANY_POINTS) ? MANY_SAMPLES : FEW_SAMPLES;
    const dim3 grid(blocks(n, samples), nslots);
    if (clear(s, &g->nhard, sizeof(g->nhard))) {
      return CUDEFT_ERROR;
    }
    sum_bispectrum_32bit<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec_float, g, (float) lnq_range, lattice, start, n, samples);

    const uint64_t ncorrect = n/CORRECTION_STEP;
    const int per_thread    = (ncorrect >= MANY_CORRECTIONS) ? FEW_SAMPLES : 1;
    const dim3 correction(blocks(ncorrect, per_thread), nslots);
    correct_bispectrum<<<correction, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, s->spec_float, g, lnq_range, lattice, start, ncorrect,
      per_thread);

    unsigned int listed = 0;
    if (check_launch() ||
        download(s, &listed, &g->nhard, sizeof(listed)) ||
        wait_for(s)) {
      return CUDEFT_ERROR;
    }
    if (0 == listed) {
      continue;
    }
    const dim3 list(blocks(listed, 1));
    sum_bispectrum_hard<<<list, THREADS_PER_BLOCK, 0, s->stream>>>(
      s->spec, g, lnq_range, lattice, listed);
    if (check_launch()) {
      return CUDEFT_ERROR;
    }
  }
  return CUDEFT_OK;
}

// At most MAX_TRIANGLES triangles, starting with triangle first of the request
static int integrate_triangles(
    gpu_state* s,
    bispectrum_host* host,     // workspace
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    const cudeft_spectrum* table,
    const int first,
    const int n,
    double* results            // output, of the whole request
  )
{
  bispectrum_arrays* g    = (bispectrum_arrays*) s->memory;
  triangle_arrays* in     = &host->in;
  integral_set* x         = &host->set;
  const double lnq_range  = log(request->lambda) - CUDEFT_LOG_QMIN;
  const size_t ncells     = 3*CUDEFT_GRID_NCELLS;
  const size_t grid_bytes = n*sizeof(cudeft_grid);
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
  cudeft_rounds rounds = cudeft_make_rounds(3, options->n_calls);
  rounds.max_points   -= rounds.max_points % CORRECTION_STEP;
  cudeft_lattice lattice;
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
  cudeft_make_lattice(&lattice, 3, rounds.seed, 0);
  uint64_t done = 0;
  uint64_t goal = rounds.first_goal;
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
  return CUDEFT_OK;
}

// ============================================================================
// [SECTION] THE FUNCTIONS OF batch_gpu.h
// ============================================================================

extern "C" int cudeft_gpu_available(void)
{
  int n = 0;
  return (cudaSuccess == cudaGetDeviceCount(&n) && n > 0) ? 1 : 0;
}

extern "C" int cudeft_gpu_pmm_batch(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    double* results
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
  int* order     = (int*) malloc(n*sizeof(int));
  int* first     = (int*) malloc((n + 1)*sizeof(int));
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

extern "C" int cudeft_gpu_bispec_1loop_batch(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    double* results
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
    status = open_state(&state, 0, sizeof(bispectrum_arrays), &table, row,
                        request->nrows);
    for (int first=0; first<request->ntri; first+=MAX_TRIANGLES) {
      const int left = request->ntri - first;
      const int n    = (left < MAX_TRIANGLES) ? left : MAX_TRIANGLES;
      if (CUDEFT_OK == status) {
        status = integrate_triangles(&state, host, request, options, &table,
                                     first, n, results);
      }
    }
    status |= close_state(&state);
  }
  free(row);
  free(host);
  cudeft_spectrum_free(&table);
  return status;
}
