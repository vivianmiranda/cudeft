// ---------------------------------------------------------------------------
// batch_samples.h: the samples of the power spectrum, for v4d and for v8f
//
// batch.c includes the file after kernel_types.h and spt_kernels.h, once for
// each type of vector. LANE is double or float, and LANES their number.
// ROWS and P_UNIT name the rows of a spectrum_table in this precision.
// ---------------------------------------------------------------------------

// Loop momenta of two-loop samples, in units of k
typedef struct
{
  int n;                  // number of samples
  double J[LOOP_BLOCK];   // volume of the sample
  LANE lnr1[LOOP_BLOCK];  // ln r1, the shorter momentum
  LANE lnr2[LOOP_BLOCK];  // ln r2
  LANE r1[LOOP_BLOCK];
  LANE r2[LOOP_BLOCK];
  LANE A[LOOP_BLOCK];     // k.r1
  LANE B[LOOP_BLOCK];     // k.r2
  LANE C[LOOP_BLOCK];     // r1.r2
} SPT(momenta);

static inline void SPT(append)(
    SPT(momenta)* m,
    const double J,
    const double lnr1,
    const double lnr2,
    const double r1,
    const double r2,
    const double A,
    const double B,
    const double C
  )
{
  const int i = m->n;
  m->J[i]     = J;
  m->lnr1[i]  = (LANE) lnr1;
  m->lnr2[i]  = (LANE) lnr2;
  m->r1[i]    = (LANE) r1;
  m->r2[i]    = (LANE) r2;
  m->A[i]     = (LANE) A;
  m->B[i]     = (LANE) B;
  m->C[i]     = (LANE) C;
  m->n        = i + 1;
}

// Samples with their kernels. A term is
//   (closed P(k) + sum_e kernel[e] P(s_e)) P(q1) P(q2), one loop without q2.
typedef struct
{
  int n;                                 // number of samples
  int nloops;                            // 1 or 2
  int nentries;                          // open momenta s_e: 4 or 8
  double J[LOOP_BLOCK];                  // volume of the sample
  LANE lnr1[LOOP_BLOCK];                 // ln q1/k, the shorter momentum
  LANE lnr2[LOOP_BLOCK];                 // ln q2/k; ln q1/k at one loop
  LANE closed[LOOP_BLOCK];
  LANE kernel[MAX_ENTRIES][LOOP_BLOCK];  // 0 if the entry does not count
  LANE ln_s[MAX_ENTRIES][LOOP_BLOCK];    // ln s_e/k
} SPT(sample_block);

// P in units of P_UNIT at a position in the table, (ln k - logk0)*density
KERNEL REAL SPT(linear_spectrum)(
    const spectrum_table* table,
    const REAL position
  )
{
  REAL row = MIN(MAX(position, RC(0.0)), RC(table->last));
  row = FLOOR(row);
  int i[LANES];
  STORE_INT(i, row);
  REAL P;
  REAL slope;  // change of ln P up to the next row
  SPT(read_pairs)(table->ROWS, i, &P, &slope);
  const REAL u = (position - row)*slope;
  if (0 == ANY_LARGER(MAX(u, -u), RC(MAX_SMALL_EXPONENT))) {
    return P*SPT(exp_small)(u);
  }
  LANE lane[LANES];
  STORE(lane, u);
  for (int l=0; l<LANES; l++) {
    lane[l] = (LANE) exp(lane[l]);
  }
  return P*LOAD(lane);
}

static void SPT(fill_two_loops)(
    SPT(momenta)* m,          // completed to a multiple of LANES
    SPT(sample_block)* block  // output
  )
{
  block->n        = m->n;
  block->nloops   = 2;
  block->nentries = 8;
  memcpy(block->J, m->J, (size_t) m->n*sizeof(double));
  memcpy(block->lnr1, m->lnr1, (size_t) m->n*sizeof(LANE));
  memcpy(block->lnr2, m->lnr2, (size_t) m->n*sizeof(LANE));
  for (int i=m->n; 0 != i % LANES; i++) {
    m->r1[i] = (LANE) 1.0;
    m->r2[i] = (LANE) 1.0;
    m->A[i]  = (LANE) 0.0;
    m->B[i]  = (LANE) 0.0;
    m->C[i]  = (LANE) 0.0;
  }
  for (int i=0; i<m->n; i+=LANES) {
    const SPT(two_loops) a = SPT(kernels_two_loops)(LOAD(m->r1 + i),
      LOAD(m->r2 + i), LOAD(m->A + i), LOAD(m->B + i), LOAD(m->C + i));
    STORE(block->closed + i, a.closed);
    for (int e=0; e<4; e++) {
      STORE(block->kernel[e] + i, a.P42[e]);
      STORE(block->kernel[4 + e] + i, a.P33[e]);
      STORE(block->ln_s[e] + i, a.ln_P42[e]);
      STORE(block->ln_s[4 + e] + i, a.ln_P33[e]);
    }
  }
}

// Add the samples of a block at every wavenumber, LANES wavenumbers at a
// time. The bucket holds zeros after the last wavenumber. weight receives the
// sum of (value/allowed error)^2 of each sample.
static void SPT(add_block)(
    const spectrum_table* table,
    const cudeft_bucket* bucket,
    const SPT(sample_block)* block,
    double* weight,  // output [LOOP_BLOCK], or NULL
    double* sum      // input and output: of each integral
  )
{
  const double* volume = (1 == block->nloops) ? bucket->k3 : bucket->k6;
  const double scale   = P_UNIT(table);
  const double unit    = (1 == block->nloops) ? scale*scale : scale*scale*scale;
  const double density = table->density;
  const REAL low       = RC((bucket->log_qmin - table->logk0)*density);
  const REAL high      = RC((bucket->log_cutoff - table->logk0)*density);
  LANE position[CUDEFT_MAX_BATCH_K];  // of each k in the table
  LANE P_k[CUDEFT_MAX_BATCH_K];
  // The lanes after the last wavenumber repeat it. Their volume is 0.
  for (int j=0; j<CUDEFT_MAX_BATCH_K; j++) {
    const int last = (j < bucket->nk) ? j : bucket->nk - 1;
    position[j] = (LANE) ((bucket->logk[last] - table->logk0)*density);
    P_k[j]      = (LANE) (bucket->P_k[last]/scale);
  }

  for (int i=0; i<block->n; i++) {
    // The entries that count, and their distances from k in rows
    int nentries = 0;
    REAL kernel[MAX_ENTRIES];
    REAL shift[MAX_ENTRIES];
    for (int e=0; e<block->nentries; e++) {
      if (0.0 != block->kernel[e][i]) {
        kernel[nentries] = RC(block->kernel[e][i]);
        shift[nentries]  = RC(block->ln_s[e][i]*density);
        nentries++;
      }
    }
    const REAL closed = RC(block->closed[i]);
    const REAL shift1 = RC(block->lnr1[i]*density);
    const REAL shift2 = RC(block->lnr2[i]*density);

    double size = 0.0;
    for (int j=0; j<bucket->nk; j+=LANES) {
      const REAL k      = LOAD(position + j);
      const REAL q1     = k + shift1;
      const REAL q2     = k + shift2;
      const REAL inside = IF_LARGER(low, q1, RC(0.0),
                                    IF_LARGER(q2, high, RC(0.0), RC(1.0)));
      if (0 == ANY_LARGER(inside, RC(0.0))) {
        continue;
      }
      REAL P_loops = SPT(linear_spectrum)(table, q1);
      if (2 == block->nloops) {
        P_loops = P_loops*SPT(linear_spectrum)(table, q2);
      }
      REAL inner = closed*LOAD(P_k + j);
      for (int e=0; e<nentries; e++) {
        inner += kernel[e]*SPT(linear_spectrum)(table, k + shift[e]);
      }
      size += SPT(add_values)(inside*P_loops*inner, block->J[i]*unit,
                              volume + j, (NULL == weight) ? NULL
                                          : bucket->adapt_w + j, sum + j);
    }
    if (NULL != weight) {
      weight[i] = size;
    }
  }
}
