// ---------------------------------------------------------------------------
// batch.c: the loop integrals on the processor, and the parts of the
// calculation that the GPU shares (batch.h)
// ---------------------------------------------------------------------------
#include "batch.h"
#include "batch_gpu.h"
#include "log.c/src/log.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>


#define LOOP_BLOCK 256                    // samples of one block, a multiple
                                          // of NLANES_F32
#define MAX_ENTRIES 8                     // most open momenta of a sample
#define NADAPT_POINTS 2048ULL             // points of a replicate in one
                                          // adaptation round
#define BUCKET_DLNK 1.3862943611198906    // ln 4: range of ln k in one bucket
#define MIN_WEIGHT_P2 1.0e-30             // floors of 1/(allowed error)^2
#define MIN_WEIGHT_ERROR2 1.0e-60
#define NO_ERROR_EXCESS 8.0               // excess if no error is allowed
#define NPARTS 16                         // parts of a replicate in a round:
                                          // a fixed number, so that the
                                          // threads do not change the sums

// The two-loop kernels in 32 bits. A sample needs 64 bits if a momentum is
// very small or large in units of k, or if a sum of momenta nearly cancels.
// Every CORRECTION_STEP-th sample is computed in both precisions, and the
// average difference corrects the rest.
#define CORRECTION_STEP 64
#define MIN_R1_F32 0.012      // smallest q1/k
#define MAX_R2_F32 12.0       // largest q2/k
#define MAX_RATIO_F32 100.0   // largest q2/q1
#define MIN_SUM2_F32 3.0e-5   // smallest squared sum of momenta, in units of
                              // max(k^2, q2^2)
#define MAX_CUTOFF_F32 250.0  // largest cutoff/k: above it, most samples need
                              // 64 bits

// Steps of the lattice in units of 2^-64: 1/g, 1/g^2, ... with g the
// generalized golden ratio of each dimension
static const uint64_t ALPHA_2D[2] = {
  0xC13FA9A902A6328FULL,
  0x91E10DA5C79E7B1DULL
};
static const uint64_t ALPHA_3D[3] = {
  0xD1B54A32D192ED03ULL,
  0xABC98388FB8FAC03ULL,
  0x8CB92BA72F3D8DD7ULL
};
static const uint64_t ALPHA_5D[5] = {
  0xE19B01AA9D42C633ULL,
  0xC6D1D6C8ED0C9631ULL,
  0xAF36D01EF7518DBBULL,
  0x9A69443F36F710E7ULL,
  0x881403B9339BD42DULL
};

// The linear spectrum for the vectors: evenly spaced rows of ln k, so close
// that exp_small gives P between two rows, up to the largest open momentum
typedef struct
{
  double logk0;     // ln k of the first row
  double density;   // rows for one unit of ln k
  int last;         // the last row
  double unit_f32;  // largest P of all rows, the unit of rows_f32
  double* rows;     // P, and the change of ln P up to the next row [last+1][2]
  float* rows_f32;  // the same in 32 bits [last+1][2]
} spectrum_table;

// What add_samples adds up: the integrals of one bucket of wavenumbers, or
// the bispectrum of one triangle
typedef struct
{
  int term;                        // CUDEFT_PMM_*, or 0 for the bispectrum
  int ndim;                        // number of integration variables
  int n;                           // number of integrals
  const spectrum_table* table;
  const cudeft_lattice* lattice;
  const cudeft_grid* grid;
  const cudeft_bucket* bucket;     // power spectrum only
  const cudeft_triangle* triangle; // bispectrum only
  double lnq_lo;                   // bispectrum: smallest ln q
  double lnq_range;                // bispectrum: range of ln q
  int use_32_bits;                 // two loops: 1 for the mixed calculation
} integrand;

typedef struct
{
  double sum[CUDEFT_MAX_BATCH_K];                         // of each integral
  double cells[CUDEFT_MAX_NDIM][CUDEFT_GRID_NCELLS];      // weight of each cell
} sample_sums;

#define KERNEL_V4D
#define ROWS rows
#define P_UNIT(table) 1.0
#include "kernel_types.h"
#include "spt_kernels.h"
#include "batch_samples.h"
#undef ROWS
#undef P_UNIT

#define KERNEL_V8F
#define ROWS rows_f32
#define P_UNIT(table) ((table)->unit_f32)
#include "kernel_types.h"
#include "spt_kernels.h"
#include "batch_samples.h"

// ============================================================================
// [SECTION] LATTICE AND IMPORTANCE GRID
// ============================================================================

static uint64_t splitmix64(uint64_t* state)
{
  *state += 0x9E3779B97F4A7C15ULL;
  uint64_t z = *state;
  z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27))*0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

void cudeft_make_lattice(
    cudeft_lattice* lattice,
    const int ndim,
    const uint64_t seed,
    const uint64_t round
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

void cudeft_make_uniform_grid(cudeft_grid* grid)
{
  for (int d=0; d<CUDEFT_MAX_NDIM; d++) {
    for (int c=0; c<=CUDEFT_GRID_NCELLS; c++) {
      grid->edge[d][c] = (double) c/(double) CUDEFT_GRID_NCELLS;
    }
  }
}

void cudeft_refine_axis(
    double edge[CUDEFT_GRID_NCELLS + 1],
    const double cells[CUDEFT_GRID_NCELLS]
  )
{
  const int n = CUDEFT_GRID_NCELLS;

  // --- 1. SMOOTH THE WEIGHTS ---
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
  const double share = damped_total/(double) n;
  double new_edge[CUDEFT_GRID_NCELLS + 1];
  new_edge[0] = 0.0;
  new_edge[n] = 1.0;

  int k = 0;
  double rest = 0.0;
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
  for (int i=1; i<n; i++) {
    if (new_edge[i] > new_edge[i - 1] && new_edge[i] < 1.0) {
      edge[i] = new_edge[i];
    }
  }
}

// ============================================================================
// [SECTION] BUCKETS OF WAVENUMBERS, ROUNDS AND ERRORS
// ============================================================================

typedef struct
{
  int index;
  double logk;
} sort_pair;

static int compare_logk(const void* a, const void* b)
{
  const double x = ((const sort_pair*) a)->logk;
  const double y = ((const sort_pair*) b)->logk;
  return (x > y) - (x < y);
}

int cudeft_make_buckets(
    const double* logk,
    const int nk,
    int* order,
    int* first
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

void cudeft_fill_bucket(
    cudeft_bucket* bucket,
    const double* logk,
    const double* P_k,
    const int* active,
    const int nactive,
    const double* adapt_w,
    const double log_qmin,
    const double log_cutoff
  )
{
  memset(bucket, 0, sizeof(*bucket));
  bucket->nk = nactive;
  double lnk_min = logk[active[0]];
  double lnk_max = lnk_min;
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

cudeft_rounds cudeft_make_rounds(const int ndim, const int n_calls)
{
  // [2, 3, 5 variables]: one loop, bispectrum, two loops
  static const int nadapt[3] = {3, 4, 4};
  static const uint64_t first_goal[3] = {4096ULL, 8192ULL, 16384ULL};
  static const uint64_t factor[3] = {64ULL, 64ULL, 32ULL};
  static const uint64_t least_cap[3] = {1048576ULL, 2097152ULL, 65536ULL};
  static const uint64_t seed[3] = {20261224ULL, 20261225ULL, 20261224ULL};
  int i = 0;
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
  if (rounds.max_points < least_cap[i]) {
    rounds.max_points = least_cap[i];
  }
  return rounds;
}

uint64_t cudeft_next_goal(
    const uint64_t done,
    const double max_excess,
    const uint64_t max_points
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

double cudeft_replicate_error(
    const double* sums,
    const int stride,
    const uint64_t npoints,
    double* value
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
  const double npairs = (double) (CUDEFT_NREP*(CUDEFT_NREP - 1));
  *value = mean/(double) npoints;
  return sqrt(variance/npairs)/(double) npoints;
}

double cudeft_allowed_error(
    const double value,
    const double epsrel,
    const double epsabs
  )
{
  const double relative = epsrel*fabs(value);
  return (relative > epsabs) ? relative : epsabs;
}

double cudeft_adapt_weight(const double allowed)
{
  const double allowed2 = allowed*allowed;
  return 1.0/((allowed2 > MIN_WEIGHT_ERROR2) ? allowed2 : MIN_WEIGHT_ERROR2);
}

// ============================================================================
// [SECTION] SAMPLES
// ============================================================================

static void table_free(spectrum_table* table)
{
  free(table->rows);
  free(table->rows_f32);
}

static int table_init(
    spectrum_table* table,        // output, freed with table_free
    const cudeft_spectrum* spec,
    const double k_max,           // largest momentum of the integrand [h/Mpc]
    const double k_min            // smallest one, or a guess
  )
{
  // --- 1. THE SPACING ---
  // Each interval of the input has parts equal parts.
  double steepest = 0.0;
  for (int i=0; i<=spec->max_idx; i++) {
    steepest = fmax(steepest, fabs(spec->slope[i]*spec->dk));
  }
  const int parts = 1 + (int) (steepest/MAX_SMALL_EXPONENT);
  table->density  = parts*spec->inv_dk;
  const double gap = ceil((spec->logk0 - log(k_min))*spec->inv_dk);
  const int before = parts*(int) fmax(gap, 0.0);  // rows before the input
  table->logk0     = spec->logk0 - before/table->density;
  const double end = ceil((log(k_max) - table->logk0)*table->density);
  table->last     = (int) fmax(end, before + (spec->max_idx + 1)*parts);
  table->unit_f32 = 0.0;

  // --- 2. THE ROWS ---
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
  for (int i=0; i<=table->last; i++) {
    table->rows_f32[2*i]     = (float) (table->rows[2*i]/table->unit_f32);
    table->rows_f32[2*i + 1] = (float) table->rows[2*i + 1];
  }
  return CUDEFT_OK;
}

static inline double lattice_point(
    const cudeft_lattice* lattice,
    const int r,
    const uint64_t i,
    const int d
  )
{
  const uint64_t position = lattice->shift[r][d] + i*lattice->alpha[d];
  return ((double) (position >> 12) + 0.5)*(1.0/4503599627370496.0);  // 2^-52
}

// The variable of the point u through the importance grid of one axis
static inline double map_axis(
    const double edge[CUDEFT_GRID_NCELLS + 1],
    const double u,
    int* cell,
    double* jacobian
  )
{
  const double s = u*(double) CUDEFT_GRID_NCELLS;
  int c = (int) s;
  c = (c >= CUDEFT_GRID_NCELLS) ? CUDEFT_GRID_NCELLS - 1 : c;
  const double width = edge[c + 1] - edge[c];
  *cell     = c;
  *jacobian = width*(double) CUDEFT_GRID_NCELLS;
  return fma(s - (double) c, width, edge[c]);
}

static inline double map_point(
    const integrand* f,
    const int r,
    const uint64_t i,
    double x[CUDEFT_MAX_NDIM],
    int cell[CUDEFT_MAX_NDIM]
  )
{
  double jacobian = 1.0;
  for (int d=0; d<f->ndim; d++) {
    double factor = 1.0;
    x[d] = map_axis(f->grid->edge[d], lattice_point(f->lattice, r, i, d),
                    &cell[d], &factor);
    jacobian *= factor;
  }
  return jacobian;
}

static inline void add_cells(
    const integrand* f,
    const int cell[CUDEFT_MAX_NDIM],
    const double weight,
    sample_sums* out
  )
{
  for (int d=0; d<f->ndim; d++) {
    out->cells[d][cell[d]] += weight;
  }
}

// P22, P13 and quad: variables ln r and mu, each point with its mirror 1 - mu
static void fill_one_loop(
    const integrand* f,
    const int r,
    const uint64_t begin,
    const int n,
    int cell[LOOP_BLOCK][CUDEFT_MAX_NDIM],  // output
    sample_block_v4d* block                 // output
  )
{
  const int is_quad  = (CUDEFT_PMM_QUAD == f->term);
  const double front = 0.5/(2.0*CUDEFT_PI*CUDEFT_PI);
  double q[LOOP_BLOCK];
  double mu[2][LOOP_BLOCK];
  double J_mu[2][LOOP_BLOCK];

  for (int i=0; i<n; i++) {
    const uint64_t point = begin + (uint64_t) i;
    const double u = lattice_point(f->lattice, r, point, 1);
    int mirror_cell = 0;
    double J_r = 0.0;
    const double x = map_axis(f->grid->edge[0],
                              lattice_point(f->lattice, r, point, 0),
                              &cell[i][0], &J_r);
    mu[0][i] = map_axis(f->grid->edge[1], u, &cell[i][1], &J_mu[0][i]);
    mu[1][i] = map_axis(f->grid->edge[1], 1.0 - u, &mirror_cell, &J_mu[1][i]);
    block->lnr1[i] = fma(f->bucket->L, x, f->bucket->lnr_lo);
    block->lnr2[i] = block->lnr1[i];
    q[i]           = exp(block->lnr1[i]);
    block->J[i]    = front*f->bucket->L*J_r*(q[i]*q[i]*q[i]);
  }
  for (int i=n; 0 != i % NLANES; i++) {
    q[i]       = 1.0;
    mu[0][i]   = 0.5;
    mu[1][i]   = 0.5;
    J_mu[0][i] = 0.0;
    J_mu[1][i] = 0.0;
  }

  block->n        = n;
  block->nloops   = 1;
  block->nentries = 4;
  for (int i=0; i<n; i+=NLANES) {
    const v4d r1 = simde_mm256_loadu_pd(q + i);
    v4d closed   = simde_mm256_setzero_pd();
    for (int m=0; m<2; m++) {
      const v4d J = simde_mm256_loadu_pd(J_mu[m] + i);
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

// 1 if the 32-bit kernels lose too many digits
static inline int needs_64_bits(
    const double r1,
    const double r2,
    const double A,  // k.r1
    const double B,  // k.r2
    const double C   // r1.r2
  )
{
  if (r1 < MIN_R1_F32 ||
      r2 > MAX_R2_F32 ||
      r2 > MAX_RATIO_F32*r1) {
    return 1;
  }
  const double R1   = r1*r1;
  const double R2   = r2*r2;
  const double all  = 1.0 + R1 + R2;
  const double pair = fmin(1.0 + R1 - 2.0*fabs(A),
                      fmin(1.0 + R2 - 2.0*fabs(B), R1 + R2 - 2.0*fabs(C)));
  const double triple = fmin(fmin(all - 2.0*A - 2.0*B + 2.0*C,
                                  all + 2.0*A - 2.0*B - 2.0*C),
                             fmin(all - 2.0*A + 2.0*B - 2.0*C,
                                  all + 2.0*A + 2.0*B + 2.0*C));
  return fmin(pair, triple) < MIN_SUM2_F32*fmax(1.0, R2);
}

// P51, P42, P33a and P33b: variables ln r of both momenta, their cosines
// with k, and the angle phi between them around k. A sample goes to m, or in
// the mixed calculation to m_f32: those that need 64 bits go to m, and a
// correction sample goes to both, with the volumes N J in m and (1 - N) J in
// m_f32, N = CORRECTION_STEP.
static void place_two_loops(
    const integrand* f,
    const int r,
    const uint64_t begin,
    const int n,
    int cell[LOOP_BLOCK][CUDEFT_MAX_NDIM],  // output: cells of m
    momenta_v4d* m,                         // output
    momenta_v8f* m_f32                      // output
  )
{
  const cudeft_bucket* bucket = f->bucket;
  const double front = 0.5/(4.0*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI*CUDEFT_PI);
  const double step  = (double) CORRECTION_STEP;
  m->n     = 0;
  m_f32->n = 0;
  for (int i=0; i<n; i++) {
    const uint64_t point = begin + (uint64_t) i;
    double x[CUDEFT_MAX_NDIM];
    const double jacobian = map_point(f, r, point, x, cell[m->n]);
    const double lnr_a = fma(bucket->L, x[0], bucket->lnr_lo);
    const double lnr_b = fma(bucket->L, x[1], bucket->lnr_lo);
    const double lnr1  = (lnr_a < lnr_b) ? lnr_a : lnr_b;
    const double lnr2  = (lnr_a < lnr_b) ? lnr_b : lnr_a;
    if (bucket->logk[bucket->nk - 1] + lnr1 < bucket->log_qmin ||
        bucket->logk[0] + lnr2 > bucket->log_cutoff) {
      continue;  // out of range for every k
    }
    const double mu1  = x[2];
    const double mu2  = fma(2.0, x[3], -1.0);
    const double cphi = cos(CUDEFT_PI*x[4]);
    const double s1   = sqrt(fmax(1.0 - mu1*mu1, 0.0));
    const double s2   = sqrt(fmax(1.0 - mu2*mu2, 0.0));
    const double r1   = exp(lnr1);
    const double r2   = exp(lnr2);
    const double C    = r1*r2*fma(s1*s2, cphi, mu1*mu2);
    const double J    = front*(bucket->L*bucket->L)*jacobian
                        *(r1*r1*r1)*(r2*r2*r2);

    double J_64 = 0.0;  // volumes of the sample in 64 and in 32 bits
    double J_32 = J;
    if (0 == f->use_32_bits || needs_64_bits(r1, r2, r1*mu1, r2*mu2, C)) {
      J_64 = J;
      J_32 = 0.0;
    } else if (0 == point % CORRECTION_STEP) {
      J_64 = step*J;
      J_32 = (1.0 - step)*J;
    }
    if (0.0 != J_64) {
      append_v4d(m, J_64, lnr1, lnr2, r1, r2, r1*mu1, r2*mu2, C);
    }
    if (0.0 != J_32) {
      append_v8f(m_f32, J_32, lnr1, lnr2, r1, r2, r1*mu1, r2*mu2, C);
    }
  }
}

// The one-loop bispectrum: variables ln q, the cosine of q with k1, and the
// angle of q around k1. Four samples at a time, each with q and -q.
static void add_bispectrum(
    const integrand* f,
    const int r,
    const uint64_t begin,
    const int n,
    const int do_adapt,
    sample_sums* out
  )
{
  const cudeft_triangle* t = f->triangle;
  const double front = f->lnq_range/(4.0*CUDEFT_PI*CUDEFT_PI);
  const spectrum_table* table = f->table;
  const v4d zero     = simde_mm256_setzero_pd();
  const v4d one      = simde_mm256_set1_pd(1.0);
  const v4d k2[3]    = {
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

  for (int start=0; start<n; start+=NLANES) {
    int cell[NLANES][CUDEFT_MAX_NDIM] = {{0}};
    double J[NLANES]    = {0.0};  // 0 for the lanes after the last sample
    double lnq[NLANES]  = {0.0};
    double q[NLANES]    = {1.0, 1.0, 1.0, 1.0};
    double mu[NLANES]   = {0.0};
    double cphi[NLANES] = {0.0};
    for (int l=0; l<NLANES && start + l<n; l++) {
      double x[CUDEFT_MAX_NDIM];
      J[l]    = map_point(f, r, begin + (uint64_t) (start + l), x, cell[l]);
      lnq[l]  = fma(f->lnq_range, x[0], f->lnq_lo);
      q[l]    = exp(lnq[l]);
      mu[l]   = x[1];
      cphi[l] = cos(CUDEFT_PI*x[2]);
    }

    const v4d vq  = simde_mm256_loadu_pd(q);
    const v4d vmu = simde_mm256_loadu_pd(mu);
    const v4d q2  = vq*vq;
    const v4d s   = simde_mm256_sqrt_pd(
      simde_mm256_max_pd(one - vmu*vmu, zero));
    const v4d qx  = vq*s*simde_mm256_loadu_pd(cphi);
    const v4d qz  = vq*vmu;

    loop_point_v4d plus;
    plus.q2     = q2;
    plus.dot[0] = t->k1*qz;
    plus.dot[1] = t->k2x*qx + t->k2z*qz;
    plus.dot[2] = -plus.dot[0] - plus.dot[1];
    for (int j=0; j<3; j++) {
      const v4d minus2 = k2[j] + q2 - 2.0*plus.dot[j];
      const v4d plus2  = k2[j] + q2 + 2.0*plus.dot[j];
      // A squared length can round to 0. Its kernels are 0, and so is its term.
      const v4d a2 = if_larger_v4d(minus2, zero, minus2, one);
      const v4d b2 = if_larger_v4d(plus2, zero, plus2, one);
      plus.minus2[j]  = minus2;
      plus.plus2[j]   = plus2;
      plus.P_minus[j] = linear_spectrum_v4d(table,
                          (0.5*log_v4d(a2) - table->logk0)*table->density);
      plus.P_plus[j]  = linear_spectrum_v4d(table,
                          (0.5*log_v4d(b2) - table->logk0)*table->density);
    }
    const loop_point_v4d minus = opposite_point_v4d(&plus);
    const v4d P_q = linear_spectrum_v4d(table,
      (simde_mm256_loadu_pd(lnq) - table->logk0)*table->density);

    v4d inner = bispectrum_closed_v4d(&sides, &plus);
    inner += bispectrum_open_v4d(&sides, &plus);
    inner += bispectrum_open_v4d(&sides, &minus);

    double value[NLANES];
    simde_mm256_storeu_pd(value, simde_mm256_loadu_pd(J)
                                 *(front*(q2*vq)*P_q*inner));
    for (int l=0; l<NLANES; l++) {
      out->sum[0] += value[l];
      if (do_adapt) {
        add_cells(f, cell[l], value[l]*value[l], out);
      }
    }
  }
}

static void add_samples(
    const integrand* f,
    const int r,            // replicate
    const uint64_t begin,   // first sample
    const uint64_t end,     // one after the last sample
    const int do_adapt,     // 1 to fill out->cells, in 64 bits only
    sample_sums* out        // input and output
  )
{
  int cell[LOOP_BLOCK][CUDEFT_MAX_NDIM];
  double weight[LOOP_BLOCK];
  sample_block_v4d block;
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
    for (int i=0; i<block.n && do_adapt; i++) {
      add_cells(f, cell[i], weight[i], out);
    }
  }
}

// ============================================================================
// [SECTION] THE INTEGRATION
// ============================================================================

// Add the samples first ... last - 1 of every replicate. The threads share the
// parts, and the parts are added in a fixed order: the result does not depend
// on the number of threads.
static void add_round(
    const integrand* f,
    const uint64_t first,
    const uint64_t last,
    const int do_adapt,
    sample_sums* parts,          // workspace [CUDEFT_NREP*NPARTS]
    double* sums,                // output [CUDEFT_NREP][f->n]
    sample_sums* all             // output: sums of all replicates
  )
{
  #pragma omp parallel for collapse(2) schedule(dynamic,1)
  for (int r=0; r<CUDEFT_NREP; r++) {
    for (int p=0; p<NPARTS; p++) {
      const uint64_t begin = first + (last - first)*(uint64_t) p/NPARTS;
      const uint64_t end   = first + (last - first)*(uint64_t) (p + 1)/NPARTS;
      sample_sums part;
      memset(&part, 0, sizeof(part));
      add_samples(f, r, begin, end, do_adapt, &part);
      parts[r*NPARTS + p] = part;
    }
  }

  memset(all, 0, sizeof(*all));
  for (int r=0; r<CUDEFT_NREP; r++) {
    double* sum = sums + r*f->n;
    for (int j=0; j<f->n; j++) {
      sum[j] = 0.0;
    }
    for (int p=0; p<NPARTS; p++) {
      const sample_sums* part = &parts[r*NPARTS + p];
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

// All integrals of f to the requested error. logk and P_k are those of a
// bucket, or NULL for the bispectrum.
static int integrate(
    integrand* f,
    const cudeft_rounds* rounds,
    const double* logk,          // [f->n]
    const double* P_k,           // [f->n]
    const double log_cutoff,
    const double epsrel,
    const double* epsabs,        // [f->n]
    double* result               // output [f->n]
  )
{
  const int n = f->n;
  int active[CUDEFT_MAX_BATCH_K];
  double weight[CUDEFT_MAX_BATCH_K];
  double sums[CUDEFT_NREP*CUDEFT_MAX_BATCH_K];
  double total[CUDEFT_NREP*CUDEFT_MAX_BATCH_K] = {0.0};
  sample_sums all;
  cudeft_bucket bucket;
  cudeft_grid grid;
  cudeft_lattice lattice;
  const size_t nparts = CUDEFT_NREP*NPARTS;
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
  for (int a=0; a<rounds->nadapt; a++) {
    cudeft_make_lattice(&lattice, f->ndim, rounds->seed, (uint64_t) (a + 1));
    add_round(f, 0ULL, rounds->npoints, 1, parts, sums, &all);

    int d = 0;
    if (CUDEFT_PMM_2LOOP == f->term) {
      // The two radial variables are alike and share one axis of the grid.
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
        double value = 0.0;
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
  f->use_32_bits = (CUDEFT_PMM_2LOOP == f->term &&
                    log_cutoff - logk[n - 1] <= log(MAX_CUTOFF_F32));
  cudeft_make_lattice(&lattice, f->ndim, rounds->seed, 0ULL);
  int nactive   = n;
  uint64_t done = 0;
  uint64_t goal = rounds->first_goal;
  while (nactive > 0 && done < rounds->max_points) {
    f->n = nactive;
    if (NULL != logk) {
      cudeft_fill_bucket(&bucket, logk, P_k, active, nactive, NULL,
                         CUDEFT_LOG_QMIN, log_cutoff);
    }
    add_round(f, done, goal, 0, parts, sums, &all);
    done = goal;

    double max_excess = 0.0;
    int nnext = 0;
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
      const double excess = (allowed > 0.0) ? error/allowed : NO_ERROR_EXCESS;
      max_excess    = (excess > max_excess) ? excess : max_excess;
      active[nnext] = i;
      nnext++;
    }
    nactive = nnext;
    goal    = cudeft_next_goal(done, max_excess, rounds->max_points);
  }
  f->n = n;
  free(parts);
  return CUDEFT_OK;
}

// ============================================================================
// [SECTION] THE REQUESTS
// ============================================================================

int cudeft_has_batch_gpu(void)
{
  return cudeft_gpu_available();
}

static int choose_device(const char* device, int* use_gpu)
{
  *use_gpu = 0;
  if (NULL == device || 0 == strcmp(device, "auto")) {
    *use_gpu = cudeft_gpu_available();
    return CUDEFT_OK;
  }
  if (0 == strcmp(device, "cpu")) {
    return CUDEFT_OK;
  }
  if (0 == strcmp(device, "gpu")) {
    if (0 == cudeft_gpu_available()) {
      log_error("cudeft: device = 'gpu', but there is no GPU, or the package "
        "was installed without CUDEFT_GPU=ON");
      return CUDEFT_ERROR;
    }
    *use_gpu = 1;
    return CUDEFT_OK;
  }
  log_error("cudeft: device = '%s' is not 'auto', 'cpu' or 'gpu'", device);
  return CUDEFT_ERROR;
}

static int pmm_buckets(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const cudeft_spectrum* spec,
    const int* order,
    const int* first,
    const int nbuckets,
    double* results
  )
{
  const int ndim = (CUDEFT_PMM_2LOOP == request->term) ? 5 : 2;
  const cudeft_rounds rounds = cudeft_make_rounds(ndim, options->n_calls);
  // An open momentum is at most k + 2 lambda. The lanes of a vector go up to
  // 4 times further, because the wavenumbers of a bucket differ by up to 4.
  const double k_last = exp(request->logk_eval[order[request->nk - 1]]);
  const double k_max  = 4.0*(k_last + 2.0*request->lambda);
  spectrum_table table;
  if (CUDEFT_OK != table_init(&table, spec, k_max, 0.25*exp(CUDEFT_LOG_QMIN))) {
    return CUDEFT_ERROR;
  }
  int status = CUDEFT_OK;
  for (int b=0; b<nbuckets && CUDEFT_OK == status; b++) {
    double logk[CUDEFT_MAX_BATCH_K];
    double P_k[CUDEFT_MAX_BATCH_K];
    double epsabs[CUDEFT_MAX_BATCH_K];
    double result[CUDEFT_MAX_BATCH_K];
    integrand f;
    memset(&f, 0, sizeof(f));
    f.term = request->term;
    f.ndim = ndim;
    f.n    = first[b + 1] - first[b];
    f.table = &table;
    for (int j=0; j<f.n; j++) {
      logk[j]   = request->logk_eval[order[first[b] + j]];
      P_k[j]    = exp(cudeft_spectrum_logp(spec, logk[j]));
      epsabs[j] = options->epsabs_scale ? options->epsabs*P_k[j]
                                        : options->epsabs;
    }
    status = integrate(&f, &rounds, logk, P_k, log(request->lambda),
                       options->epsrel, epsabs, result);
    for (int j=0; j<f.n; j++) {
      results[order[first[b] + j]] = result[j];
    }
  }
  table_free(&table);
  return status;
}

int cudeft_pmm_batch(
    const cudeft_pmm_request* request,
    const cudeft_options* options,
    const char* device,
    double* results
  )
{
  if (CUDEFT_OK != cudeft_check_pmm_request(request, options)) {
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

static int bispectrum_one_loop(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    const cudeft_spectrum* spec,
    double* results
  )
{
  const cudeft_rounds rounds = cudeft_make_rounds(3, options->n_calls);
  // An open momentum is at most k_i + lambda.
  double k_last = 0.0;
  for (int i=0; i<request->ntri; i++) {
    k_last = fmax(k_last, exp(request->logk1_eval[i])
                          + exp(request->logk2_eval[i]));
  }
  spectrum_table table;
  if (CUDEFT_OK != table_init(&table, spec, k_last + request->lambda,
                              exp(CUDEFT_LOG_QMIN))) {
    return CUDEFT_ERROR;
  }
  int status = CUDEFT_OK;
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
                       &results[i]);
  }
  table_free(&table);
  return status;
}

int cudeft_bispec_batch(
    const cudeft_bispec_request* request,
    const cudeft_options* options,
    const char* device,
    double* results
  )
{
  if (CUDEFT_OK != cudeft_check_bispec_request(request, options)) {
    return CUDEFT_ERROR;
  }
  if (0 == request->ntri) {
    return CUDEFT_OK;
  }
  int use_gpu = 0;  // the tree-level terms need no integral and no GPU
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
