// ---------------------------------------------------------------------------
// structs_cuda.h: the constants and structs of the CUDA code
// ---------------------------------------------------------------------------
#ifndef CUDEFT_STRUCTS_CUDA_H
#define CUDEFT_STRUCTS_CUDA_H

#include <cuda_runtime.h>
#include "../structs.h"

// --- SIZES ---
#define THREADS_PER_BLOCK 128          // threads of every block
#define WARP 32                        // threads that run together
#define WARPS_PER_BLOCK (THREADS_PER_BLOCK/WARP)
#define WHOLE_WARP 0xffffffffu         // mask of all threads of a warp
#define WORKERS_PER_GPU 2              // streams that work on buckets at the
                                       // same time
#define MAX_TRIANGLES 512              // triangles in one launch, which has a
                                       // block for each replicate and at most
                                       // 65535 of them on this axis
#define MAX_HARD 2097152u              // length of the list of hard samples

// --- SAMPLES IN ONE THREAD ---
#define FEW_SAMPLES 4
#define MANY_SAMPLES 16
#define MANY_POINTS_ONE_LOOP 32768ULL  // points of a replicate from which a
#define MANY_POINTS 65536ULL           // thread adds MANY_SAMPLES: one loop,
                                       // and two loops and bispectrum
#define MANY_CORRECTIONS 1024ULL       // points from which it adds FEW_SAMPLES
                                       // corrections instead of 1
#define SOME_HARD 8192u                // listed samples from which a thread
#define MANY_HARD 65536u               // adds FEW_SAMPLES of them, and from
#define MANY_SAMPLES_HARD 8            // which MANY_SAMPLES_HARD, instead of 1

// --- 32 BITS OR 64 BITS ---
#define SLOW_DOUBLE_RATIO 8            // a GPU with at least this ratio of
                                       // 32-bit to 64-bit speed mixes them
#define CORRECTION_STEP 64             // one sample in 64 corrects the 32-bit
                                       // sums
#define MAX_LN_CUTOFF_MIXED 5.521460917862246  // ln 250: largest ln(cutoff/k)
                                               // of a bucket for the mixed sum
#define MAX_HARD_PERCENT 55ULL         // largest percentage of hard samples in
                                       // the first round for the mixed sum
#define SAMPLE_OUTSIDE 0               // no active integral uses the sample
#define SAMPLE_HARD 1                  // it needs 64 bits
#define SAMPLE_EASY 2                  // 32 bits are enough
#define HARD_R_SHIFT 56                // an item of the list of hard samples:
#define HARD_SLOT_SHIFT 40             // the number of the sample in the lower
                                       // bits, and above them the replicate or
                                       // the slot of the bispectrum

// Hard samples of two loops, r1 <= r2 in units of k
#define HARD_MIN_R1 0.012f             // shorter r1
#define HARD_MAX_R2 45.0f              // longer r2
#define HARD_MAX_RATIO 100.0f          // larger r2/r1
#define HARD_MIN_NORM2 3e-5f           // a smaller squared sum of momenta, in
                                       // units of max(1, r2^2)

// Hard samples of the bispectrum
#define HARD_MIN_Q 0.015f              // smaller q/(shortest side)
#define HARD_MAX_Q 45.0f               // larger q/(longest side)
#define HARD_MIN_SIDE2 5e-5f           // a smaller |k_i +- q|^2, in units of
                                       // max(q^2, longest side^2)

// --- NUMBERS ---
#define PI_FLOAT 3.14159265358979323846f
#define MAX_HORNER 0.10                // |u| up to which exp(u) is a polynomial
#define RANGE_MARGIN 1e-4f             // margin of ln q in 32 bits
#define MIN_SPECTRUM 1e-300            // floor of P(k) in ln P(k)
#define NO_ERROR_EXCESS 8.0            // excess if no error is allowed

// The importance grid in 32 bits
typedef struct
{
  float edge[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS + 1];
} grid_float;

// The linear spectrum in 64 bits
typedef struct
{
  const double2* row;  // P of each row, and d ln P/d ln k after it [nrows]
  double logk0;        // ln k of the first row
  double dk;           // spacing in ln k
  double inv_dk;       // 1/dk
  int max_idx;         // last interval, nrows - 2
} spectrum_double;

// The linear spectrum in 32 bits
typedef struct
{
  const float2* row;   // ln P of each row, and d ln P/d ln k after it [nrows]
  float logk0;
  float dk;
  float inv_dk;
  int max_idx;
} spectrum_float;

// A bucket of wavenumbers with a copy of what the 32-bit stages read
typedef struct
{
  cudeft_bucket b;
  float logk[CUDEFT_MAX_BATCH_K];    // ln k
  float log_Pk[CUDEFT_MAX_BATCH_K];  // ln P(k)
  float lnr_lo;
  float L;
  float log_qmin;
  float log_cutoff;
} gpu_bucket;

typedef cudeft_triangle triangle_double;  // its name in batch_stages.h

// The triangle in 32 bits: lengths in units of k1, and spectra times scale
typedef struct
{
  float k2x;          // see cudeft_triangle
  float k2z;
  float k1_2;
  float k2_2;
  float k3_2;
  float k1dk2;
  float k1dk3;
  float k2dk3;
  float P1;
  float P2;
  float P3;
  float P1P2;
  float P1P3;
  float P2P3;
  float B321_c1;
  float B321_c2;
  float B321_c3;
  float k1;           // 1
  float inv_k1;       // 1/k1 [Mpc/h]
  float lnk1;         // ln k1, k1 in h/Mpc
  float scale;        // 1/max(1, P1 + P2 + P3)
  float inv_scale2;   // 1/scale^2
  float k_min;        // shortest side
  float k_max;        // longest side
  float k_max2;
} triangle_float;

// The arrays of a bucket of wavenumbers on the GPU
typedef struct
{
  gpu_bucket bucket;
  cudeft_grid grid;
  grid_float grid_32bit;
  double sums[CUDEFT_NREP*CUDEFT_MAX_BATCH_K];        // [CUDEFT_NREP][nk]
  double cells[CUDEFT_MAX_NDIM*CUDEFT_GRID_NCELLS];   // weight of each cell
  unsigned int hits[CUDEFT_MAX_BATCH_K];              // nonzero samples
  unsigned int nhard;                                 // length of hard
  uint64_t hard[MAX_HARD];                            // two loops only
} bucket_arrays;

// The input of a group of triangles
typedef struct
{
  cudeft_triangle triangle[MAX_TRIANGLES];
  triangle_float triangle_32bit[MAX_TRIANGLES];
  cudeft_grid grid[MAX_TRIANGLES];
  grid_float grid_32bit[MAX_TRIANGLES];
} triangle_arrays;

// The arrays of a group of triangles on the GPU
typedef struct
{
  triangle_arrays in;
  int active[MAX_TRIANGLES];                          // active triangles
  double sums[MAX_TRIANGLES*CUDEFT_NREP];             // [nactive][CUDEFT_NREP]
  double cells[MAX_TRIANGLES*3*CUDEFT_GRID_NCELLS];   // [n][3][cells]
  unsigned int nhard;
  uint64_t hard[MAX_HARD];
} bispectrum_arrays;

// The integrals of a bucket or of a group of triangles
typedef struct
{
  int nactive;                               // integrals that need samples
  int active[MAX_TRIANGLES];                 // their numbers [nactive]
  double total[MAX_TRIANGLES][CUDEFT_NREP];  // sum of each replicate
  double epsabs[MAX_TRIANGLES];              // allowed absolute error
  double result[MAX_TRIANGLES];
} integral_set;

// The arrays of a group of triangles on the processor
typedef struct
{
  triangle_arrays in;
  integral_set set;
  double sums[MAX_TRIANGLES*CUDEFT_NREP];
  double cells[MAX_TRIANGLES*3*CUDEFT_GRID_NCELLS];
} bispectrum_host;

// What a worker holds during one call
typedef struct
{
  cudaStream_t stream;        // the queue of its stages and copies
  void* memory;               // bucket_arrays or bispectrum_arrays, and the
                              // rows of the spectrum after them
  int slow_double;            // 1 for a GPU that is slow in 64 bits
  spectrum_double spec;
  spectrum_float spec_float;
} gpu_state;

#endif // CUDEFT_STRUCTS_CUDA_H
