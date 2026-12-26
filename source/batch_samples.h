// ---------------------------------------------------------------------------
// batch_samples.h: the blocks of samples of the power spectrum, and their sum
// at every wavenumber of a bucket, for v4d and for v8f
//
// Inclusion. batch.c includes this file twice, each time after kernel_types.h
// and spt_kernels.h: first with LANE = double and LANES = 4 (v4d), then with
// LANE = float and LANES = 8 (v8f). SPT(x) names x_v4d or x_v8f. batch.c also
// defines two macros before each inclusion:
//   - ROWS: the member of spectrum_table with the rows of this precision,
//     rows or rows_f32;
//   - P_UNIT(table): the unit of P in these rows, 1.0 or table->unit_f32.
//
// The path of one block (add_samples in batch.c):
//   1. Two loops: place_two_loops of batch.c puts the samples of the block
//      into a momenta struct of each precision (SPT(append)), and
//      SPT(fill_two_loops) computes their kernels into a sample_block. One
//      loop: fill_one_loop of batch.c fills a sample_block_v4d directly.
//   2. SPT(add_block) adds every sample of the block to the integral of
//      every wavenumber of the bucket, with the linear spectrum from
//      SPT(linear_spectrum).
//
// One sample, all wavenumbers. A sample stores its loop momenta in units of
// k, r = q/k, and its kernels depend on nothing else. So the kernels of a
// sample serve every k of the bucket: at the wavenumber k the loop momentum
// is q = r k, and ln q = ln k + ln r (source/README.md, sections Momenta in
// units of k and Buckets of wavenumbers).
//
// Positions. The table of the linear spectrum has evenly spaced rows in
// ln k. The position of a momentum q is (ln q - logk0) density: its row
// number with a fraction. For q = r k the position is the sum of the
// position of k and the shift ln r density. So add_block computes the
// position of each k once, and the shift of each momentum of a sample once.
//
// Example: logk0 = ln 1e-4 and density = 100 rows for one unit of ln k.
// k = 0.1 h/Mpc has the position 100 ln(1000) = 690.8, and r = 0.5 the shift
// 100 ln 0.5 = -69.3. So q = 0.05 h/Mpc is at the position 621.5, between
// the rows 621 and 622.
// ---------------------------------------------------------------------------

// The loop momenta of the two-loop samples of one block, in one precision, in
// units of k. place_two_loops of batch.c appends a sample (SPT(append))
// unless it is out of range at every k by one of two simple tests: q1 below
// q_min at the largest k, or q2 above lambda at the smallest k. A sample
// that passes can still be out of range at every k; the mask inside of
// add_block then gives it 0.
//
// A sample goes to the v4d struct, to the v8f struct, or to both if it
// corrects the 32-bit sum (source/README.md, section The mixed 32-bit and
// 64-bit calculation). In units of k the vector k has length 1. The arrays
// are indexed by the sample.
typedef struct
{
  int n;                  // number of samples, at most LOOP_BLOCK
  double J[LOOP_BLOCK];   // volume of the sample (place_two_loops), a double
                          // in both precisions
  LANE lnr1[LOOP_BLOCK];  // ln r1, the shorter momentum
  LANE lnr2[LOOP_BLOCK];  // ln r2, the longer one
  LANE r1[LOOP_BLOCK];    // r1 = q1/k
  LANE r2[LOOP_BLOCK];    // r2 = q2/k
  LANE A[LOOP_BLOCK];     // k.r1 = r1 mu1, mu1 the cosine of r1 with k
  LANE B[LOOP_BLOCK];     // k.r2 = r2 mu2
  LANE C[LOOP_BLOCK];     // r1.r2
} SPT(momenta);

// ---------------------------------------------------------------------------
// Append one sample to m, in the precision LANE. J stays a double, because
// add_block multiplies it in 64 bits.
//
// A correction sample comes twice, once to each precision: with the volume
// N J for v4d and (1 - N) J for v8f, N = CORRECTION_STEP (place_two_loops of
// batch.c).
//
// Side effects: writes the element m->n of every array of m, and adds 1 to
// m->n. There is no check of the length: the caller appends at most
// LOOP_BLOCK samples. Thread safety: one thread for each m.
//
// Parameters:
//   m    - input and output: the samples of the block
//   J    - the volume of the sample
//   lnr1 - ln r1, with r1 = q1/k the shorter loop momentum
//   lnr2 - ln r2, with r2 = q2/k the longer one
//   r1   - exp(lnr1)
//   r2   - exp(lnr2)
//   A    - k.r1 = r1 mu1
//   B    - k.r2 = r2 mu2
//   C    - r1.r2
// ---------------------------------------------------------------------------
static inline void SPT(append)(
    SPT(momenta)* m,    // input and output: the samples
    const double J,     // volume of the sample
    const double lnr1,  // ln r1
    const double lnr2,  // ln r2
    const double r1,    // q1/k, the shorter momentum
    const double r2,    // q2/k, the longer momentum
    const double A,     // k.r1
    const double B,     // k.r2
    const double C      // r1.r2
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
//
// The contribution of a sample at the wavenumber k is this times J k^3
// (one loop) or J k^6 (two loops), with q1 = r1 k, q2 = r2 k and s_e the
// open momentum of the entry e. An entry is one open momentum of a sample,
// with its kernel:
//   - one loop (fill_one_loop of batch.c), 4 entries: the branches minus and
//     plus of the point and of its mirror point (u the lattice coordinate
//     of the cosine, and the mirror point the map of 1 - u), in the order
//     minus, plus, mirror minus, mirror plus. The kernels and closed
//     contain the Jacobians of the two cosines; J holds the rest of the
//     volume;
//   - two loops (SPT(fill_two_loops)), 8 entries: the 4 of P42, then the 4
//     of P33b (SPT(two_loops) of spt_kernels.h).
// The arrays [entry][sample] have the sample as the fast index, so that one
// vector reads LANES samples of one entry.
typedef struct
{
  int n;                                 // number of samples
  int nloops;                            // 1 or 2
  int nentries;                          // open momenta s_e: 4 or 8
  double J[LOOP_BLOCK];                  // volume of the sample
  LANE lnr1[LOOP_BLOCK];                 // ln q1/k, the shorter momentum
  LANE lnr2[LOOP_BLOCK];                 // ln q2/k; ln q1/k at one loop
  LANE closed[LOOP_BLOCK];               // factor of P(k): P13, or P51+P33a
  LANE kernel[MAX_ENTRIES][LOOP_BLOCK];  // 0 if the entry does not count
  LANE ln_s[MAX_ENTRIES][LOOP_BLOCK];    // ln s_e/k
} SPT(sample_block);

// ---------------------------------------------------------------------------
// P in units of P_UNIT at a position in the table, (ln k - logk0)*density,
// one position in each lane
//
// The calculation in one lane:
//   1. row = floor(position), held inside the rows 0 ... table->last;
//   2. P_row, and slope = the change of ln P from this row to the next, from
//      the pairs of the table (read_pairs);
//   3. u = (position - row) slope, and P = P_row e^u.
// Step 3 is the straight line in ln P against ln k between two rows. Here u
// is a local name of the exponent, not the lattice coordinate. Outside
// the table the row stays at the first or the last row, so P continues the
// line of that row.
//
// The row as an integer. STORE_INT truncates toward zero. This equals floor
// here, because the row is already a whole number and not negative.
//
// exp_small or exp. Inside the table |u| < MAX_SMALL_EXPONENT, because
// table_init of batch.c spaces the rows so, and the short series exp_small
// gives e^u for all lanes at once. If a lane lies outside the table, |u| can
// be larger, and every lane of the vector takes exp of math.h, one by one.
// The tables of the power spectrum contain every momentum of every lane
// (table_init), so in practice only the bispectrum takes exp, where
// |k_i - q| can be shorter than the first row.
//
// Example: position = 621.46 and slope = -0.02 give row = 621,
// u = 0.46 x (-0.02) = -0.0092 and P = P_621 e^(-0.0092).
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   table    - the rows of the linear spectrum (spectrum_table of batch.c)
//   position - the position of the momentum of each lane, in rows
//
// Returns:
//   P/P_UNIT(table) in each lane
// ---------------------------------------------------------------------------
KERNEL REAL SPT(linear_spectrum)(
    const spectrum_table* table,  // the rows of the linear spectrum
    const REAL position           // of the momentum of each lane, in rows
  )
{
  REAL row = MIN(MAX(position, RC(0.0)), RC(table->last));
  row = FLOOR(row);
  int i[LANES];  // the row of each lane
  STORE_INT(i, row);
  REAL P;
  REAL slope;  // change of ln P up to the next row
  SPT(read_pairs)(table->ROWS, i, &P, &slope);
  const REAL u = (position - row)*slope;
  // MAX(u, -u) is |u|.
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

// ---------------------------------------------------------------------------
// Compute the two-loop kernels of the samples in m, LANES samples at a time,
// and write them into block in the layout that add_block reads
//
// LANES samples in one vector. In one call of SPT(kernels_two_loops), lane l
// holds the sample i + l. So the arrays of m are read in steps of LANES
// (LOAD), and the kernels are stored in the same steps (STORE).
//
// The padding. If m->n is not a multiple of LANES, the last vector reaches
// past the last sample. The first loop sets these lanes to r1 = r2 = 1 and
// A = B = C = 0: k, r1 and r2 of length 1 and orthogonal, so that no sum of
// momenta is short and the kernels stay finite. Their results land in block
// after the sample n - 1, where add_block does not read. LOOP_BLOCK is a
// multiple of NLANES_F32, so the padding stays inside the arrays.
//
// The entries. kernel[0 ... 3] and ln_s[0 ... 3] are the four entries of
// P42, kernel[4 ... 7] and ln_s[4 ... 7] those of P33b, and closed holds P51
// and P33a.
//
// An empty list. m->n = 0 is allowed, for a block in which no sample went
// to this precision: no lane is padded, block->n is 0, and add_block adds
// nothing.
//
// Side effects: writes the padding lanes of m, and block. Thread safety: one
// thread for each m and block.
//
// Parameters:
//   m     - input: the samples; output: the padding lanes after the last one
//   block - output: the samples with their kernels
// ---------------------------------------------------------------------------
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
  // One iteration: the kernels of the samples i ... i + LANES - 1.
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

// ---------------------------------------------------------------------------
// Add the samples of a block to the integrals of every wavenumber of the
// bucket, LANES wavenumbers at a time
//
// The contribution. Sample i adds to the integral of the wavenumber k_j
//
//   inside J_i k_j^d P(q1) [P(q2)] [closed_i P(k_j) + sum_e kernel_e P(s_e)]
//
// with d = 3 and no P(q2) at one loop, d = 6 at two loops, q1 = r1 k_j,
// q2 = r2 k_j and s_e = (s_e/k) k_j. This is J f: the volume J_i k_j^d
// times the integrand f. sum[j] gets the contributions of all samples, in
// the order of the samples (SPT(sample_block)).
//
// Lanes are wavenumbers. Here lane l holds the wavenumber j + l of the
// bucket. The numbers of the sample are the same in all lanes (RC). The
// kernels were computed once for the sample; only the spectra differ from
// lane to lane.
//
// The mask inside. The samples cover the range of ln r of the whole bucket,
// from ln q_min - ln k_max to ln lambda - ln k_min, but at one k both loop
// momenta must lie between q_min and the cutoff lambda. inside is 1 in the
// lanes where q1 >= q_min and q2 <= lambda (q1 is the shorter and q2 the
// longer momentum; at one loop they are equal), and 0 elsewhere. So a sample
// out of range for one k counts zero there. A vector of wavenumbers with no
// lane inside is skipped.
//
// The lanes after the last wavenumber. nk need not be a multiple of LANES,
// so the last vector can reach past the last wavenumber. position and P_k
// repeat the last wavenumber there, and the bucket holds 0 for k^3, k^6 and
// adapt_w (cudeft_fill_bucket of batch.c clears it). These lanes compute the
// same finite numbers as the last wavenumber, inside the table and with its
// mask. So they never make a vector look inside when it is not, and their
// volume 0 makes them add 0.
//
// Units. In 32 bits the rows hold P/P_UNIT. The integrand f then has
// nloops + 1 spectra in this unit: two at one loop, three at two loops.
// unit = P_UNIT^2 or P_UNIT^3 puts the unit back. In 64 bits P_UNIT is 1.
//
// Entries that do not count. An entry outside its region has the kernel 0
// (entry_P42 and entry_P33 of spt_kernels.h). The first loop over e keeps
// only the other entries, which saves their table reads.
//
// Weights. If weight is not NULL (the adaptation rounds, in 64 bits only),
// weight[i] gets the sum over the wavenumbers of (J f/allowed error)^2 of
// the sample i, with adapt_w = 1/(allowed error)^2 of the bucket.
// add_samples of batch.c adds it to the cells of the importance grid.
//
// Side effects: adds to sum, and writes weight. Thread safety: one thread for
// each sum and weight.
//
// Parameters:
//   table  - the rows of the linear spectrum
//   bucket - the wavenumbers with k^3, k^6, P(k) and adapt_w, and the range
//            of ln q
//   block  - the samples with their kernels
//   weight - output: the weight of each sample [LOOP_BLOCK], or NULL
//   sum    - input and output: the sum of each integral, one for each
//            wavenumber, with room up to the next multiple of LANES
//            [CUDEFT_MAX_BATCH_K]
// ---------------------------------------------------------------------------
static void SPT(add_block)(
    const spectrum_table* table,     // the rows of the linear spectrum
    const cudeft_bucket* bucket,     // the wavenumbers
    const SPT(sample_block)* block,  // the samples with their kernels
    double* weight,  // output [LOOP_BLOCK], or NULL
    double* sum      // input and output: of each integral
  )
{
  // The factors of all samples: the volume k^d of each wavenumber, the units
  // of the spectra, and the positions of q_min and lambda in the table
  const double* volume = (1 == block->nloops) ? bucket->k3 : bucket->k6;
  const double scale   = P_UNIT(table);
  const double unit    = (1 == block->nloops) ? scale*scale : scale*scale*scale;
  const double density = table->density;
  const REAL low       = RC((bucket->log_qmin - table->logk0)*density);
  const REAL high      = RC((bucket->log_cutoff - table->logk0)*density);
  LANE position[CUDEFT_MAX_BATCH_K];  // of each k in the table
  LANE P_k[CUDEFT_MAX_BATCH_K];       // P(k) of each k, in units of P_UNIT
  // The lanes after the last wavenumber repeat it. Their volume is 0.
  for (int j=0; j<CUDEFT_MAX_BATCH_K; j++) {
    const int last = (j < bucket->nk) ? j : bucket->nk - 1;
    position[j] = (LANE) ((bucket->logk[last] - table->logk0)*density);
    P_k[j]      = (LANE) (bucket->P_k[last]/scale);
  }

  // One iteration: the sample i at all wavenumbers. The kernels and shifts
  // of the sample are put into all lanes once, before the wavenumbers.
  for (int i=0; i<block->n; i++) {
    // The entries that count, and their distances from k in rows
    int nentries = 0;
    REAL kernel[MAX_ENTRIES];
    REAL shift[MAX_ENTRIES];  // ln(s_e/k) density
    for (int e=0; e<block->nentries; e++) {
      if (0.0 != block->kernel[e][i]) {
        kernel[nentries] = RC(block->kernel[e][i]);
        shift[nentries]  = RC(block->ln_s[e][i]*density);
        nentries++;
      }
    }
    const REAL closed = RC(block->closed[i]);
    const REAL shift1 = RC(block->lnr1[i]*density);  // of q1 from k
    const REAL shift2 = RC(block->lnr2[i]*density);  // of q2 from k

    // One iteration: the wavenumbers j ... j + LANES - 1, one in each lane.
    // In one lane, with the positions of q1, q2 and s_e from that of k:
    //   f = inside P(q1) [P(q2)] (closed P(k) + sum_e kernel_e P(s_e))
    //   sum[j + l] += f J unit k^d
    double size = 0.0;  // the weight of the sample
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
