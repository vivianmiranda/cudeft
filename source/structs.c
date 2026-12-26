// ---------------------------------------------------------------------------
// structs.c: the linear spectrum, the checks of a request, and the bispectrum
// at tree level
//
// These are the parts of the calculation that need no samples. batch.c and
// the processor side of cuda/cuda_batch.cu call them; no GPU thread does.
// structs.h documents the public functions for their callers, and explains
// the structs. source/README.md gives the equations in its sections The
// linear spectrum as a table, The bispectrum and Counterterm shapes of the
// bispectrum.
//
// Three sections:
//   - the linear spectrum: the table of the request as straight lines in
//     ln P against ln k (cudeft_spectrum_init, cudeft_spectrum_logp);
//   - the checks of a request (cudeft_check_pmm_request,
//     cudeft_check_bispec_request);
//   - one triangle of the bispectrum, and the terms without an integral
//     (cudeft_make_triangle, cudeft_eval_bispec_tree).
// ---------------------------------------------------------------------------
#include "structs.h"
#include "log.c/src/log.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// The kernels in plain doubles. The tree level and the factors B321_c of a
// triangle need F_2 of its sides. spt_kernels.h writes the kernels once, for
// any type of number, and these macros choose the type double:
//   - REAL is the type of the numbers, here double;
//   - SPT(x) is the name of x for this type: SPT(pair) is pair_double;
//   - RC(x) turns a constant into a REAL, here the number itself;
//   - IF_LARGER(a, b, x, y) is x if a > b, else y;
//   - LOG is the natural logarithm;
//   - MADD(a, b, c) is a*b + c with one rounding, fma of math.h;
//   - KERNEL is the storage class of the kernels. static makes them local
//     to this file: the linker never sees their names. So they do not
//     clash with the GPU functions of the same names, such as pair_double
//     of cuda/batch_stages.h. inline asks the compiler to copy the body
//     into each caller.
#define REAL double
#define SPT(x) x##_double
#define RC(x) (x)
#define IF_LARGER(a, b, x, y) (((a) > (b)) ? (x) : (y))
#define LOG(x) log(x)
#define MADD(a, b, c) fma(a, b, c)
#define KERNEL static inline
#include "spt_kernels.h"

// The smallest cutoff lambda [h/Mpc]. It is q_min = exp(CUDEFT_LOG_QMIN),
// the smallest loop momentum. A cutoff at or below it leaves no loop
// momenta, so check_spectrum refuses it.
#define MIN_LAMBDA 1.0e-4  // smallest loop momentum, and bound of lambda
                           // [h/Mpc]

// The largest |ln x| of a wavenumber and of the cutoff, and the largest ln P.
// ln x = 50 is x = 5e21 and ln x = -50 is 2e-22, far outside every physical
// value in h/Mpc or (Mpc/h)^3. The bound refuses NaN and infinite numbers,
// and keeps the size of the tables and the powers of k and P finite. ln P has
// no lower bound: a spectrum with a cutoff falls to P = 0 at large k.
//
// check_numbers takes the same bound for the angles of the triangles, in
// radians.
#define MAX_ABS_LN 50.0  // largest |ln k|, |angle|, ln lambda and ln P

// The processor reads the power spectrum with a vector of wavenumbers of one
// bucket, which differ by up to a factor 4. Its table therefore reaches 4
// times beyond the smallest and the largest momentum of the integrals
// (pmm_buckets of batch.c).
#define LN_REACH 1.38629436111989061883  // ln 4: how far the table of
                                         // batch.c reaches past the momenta

// The largest distance of a row of the table from its place on an evenly
// spaced grid in ln k, in units of the spacing. It allows for the rounding of
// numbers read from a text file. Example: 1200 rows from 1e-4 to 10 h/Mpc
// have the spacing 0.0096, and 7 significant digits of k move a row by at
// most 5e-7 in ln k, or 5e-5 of the spacing.
#define ROW_TOLERANCE 1.0e-3  // largest distance of a row from its place,
                              // in units of the spacing of ln k

// ============================================================================
// [SECTION] LINEAR SPECTRUM
// ============================================================================

// ---------------------------------------------------------------------------
// Fill a spectrum from the table of a request (structs.h documents the
// arguments for the callers).
//
// Steps.
//   1. Zero the struct and check the table. memset sets every byte to 0,
//      so every number is 0.0 and every pointer NULL. A struct that stops
//      halfway can therefore be released with cudeft_spectrum_free.
//   2. Allocate the three arrays of the rows.
//   3. The spacing dk from the first and the last row, and ln P and P of
//      every row.
//   4. The slope of every interval, (ln P_{i+1} - ln P_i)/dk. The last row
//      repeats the slope before it.
//
// Example. Three rows at ln k = 0, 1, 2 with ln P = 5, 4, 2 give dk = 1,
// max_idx = 1 and the slopes -1, -2, -2.
//
// Side effects: allocates spec->logp, p_val and slope. After an error, spec
// owns nothing and all its members are zero.
// Thread safety: any number of threads, each with its own spec.
//
// Parameters:
//   spec     - output: the spectrum
//   log_klin - ln k of the rows, evenly spaced and increasing [nrows]
//   log_plin - ln P of the rows [nrows]
//   nrows    - number of rows, at least 2
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
int cudeft_spectrum_init(
    cudeft_spectrum* spec,      // output
    const double* log_klin,     // ln k [nrows]
    const double* log_plin,     // ln P [nrows]
    const int nrows             // number of rows
  )
{
  memset(spec, 0, sizeof(*spec));
  if (nrows < 2 || NULL == log_klin || NULL == log_plin) {
    log_error("cudeft: the linear spectrum needs 2 rows or more, not %d",
              nrows);
    return CUDEFT_ERROR;
  }
  // The form !(range > 0) refuses a NaN as well, because every comparison
  // with a NaN is false.
  const double range = log_klin[nrows - 1] - log_klin[0];
  if (!(range > 0.0)) {
    log_error("cudeft: log_klin must increase");
    return CUDEFT_ERROR;
  }

  // malloc of stdlib.h reserves the bytes of an array, or returns NULL if
  // there is no memory; free returns them.
  spec->logp  = (double*) malloc((size_t) nrows*sizeof(double));
  spec->p_val = (double*) malloc((size_t) nrows*sizeof(double));
  spec->slope = (double*) malloc((size_t) nrows*sizeof(double));
  if (NULL == spec->logp || NULL == spec->p_val || NULL == spec->slope) {
    log_error("cudeft: no memory for a linear spectrum of %d rows", nrows);
    cudeft_spectrum_free(spec);
    return CUDEFT_ERROR;
  }

  spec->logk0   = log_klin[0];
  spec->dk      = range/(double) (nrows - 1);
  spec->inv_dk  = 1.0/spec->dk;
  spec->max_idx = nrows - 2;
  for (int i=0; i<nrows; i++) {
    spec->logp[i]  = log_plin[i];
    spec->p_val[i] = exp(log_plin[i]);
  }
  for (int i=0; i<nrows-1; i++) {
    spec->slope[i] = (log_plin[i + 1] - log_plin[i])*spec->inv_dk;
  }
  spec->slope[nrows - 1] = spec->slope[nrows - 2];
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// Release the arrays of a spectrum, and set all its members to zero.
// free(NULL) does nothing, so a spectrum that cudeft_spectrum_init left
// zero after an error can be released too.
//
// Side effects: frees the arrays of spec, and sets its members to zero.
// Thread safety: one thread for each spec, after every use of it.
//
// Parameters:
//   spec - the spectrum; all members zero on return
// ---------------------------------------------------------------------------
void cudeft_spectrum_free(cudeft_spectrum* spec)
{
  free(spec->logp);
  free(spec->p_val);
  free(spec->slope);
  memset(spec, 0, sizeof(*spec));
}

// ---------------------------------------------------------------------------
// ln P(k): the straight line of the interval that holds ln k.
//
// The interval. x = ln k - logk0 counts the distance from the first row, so
// floor(x/dk) is the interval, with no search. The clamp to 0 ... max_idx
// makes a k outside the table use the first or the last interval, so that
// its line continues there.
//
// fma(a, b, c) of math.h computes a*b + c with one rounding instead of two.
//
// Example. logk0 = -9 and dk = 1. ln k = -3.4 gives x = 5.6, the interval
// i = 5, and ln P = logp[5] + 0.6 slope[5]. ln k = -12 gives x = -3, the
// interval 0, and ln P = logp[0] - 3 slope[0].
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   spec - the spectrum
//   logk - ln k
//
// Returns:
//   ln P(k), P in (Mpc/h)^3
// ---------------------------------------------------------------------------
double cudeft_spectrum_logp(
    const cudeft_spectrum* spec,  // the spectrum
    const double logk             // ln k
  )
{
  const double x = logk - spec->logk0;
  int i = (int) floor(x*spec->inv_dk);
  i = (i < 0) ? 0 : i;
  i = (i > spec->max_idx) ? spec->max_idx : i;
  return fma(x - (double) i*spec->dk, spec->slope[i], spec->logp[i]);
}

// ============================================================================
// [SECTION] CHECKS OF A REQUEST
// ============================================================================

// ---------------------------------------------------------------------------
// Refuse a list that contains a NaN, an infinite number, or a number of
// absolute value above MAX_ABS_LN.
//
// The lists are logarithms, or the angles of the triangles in radians. The
// form !(|x| <= MAX_ABS_LN) refuses a NaN as well, because every comparison
// with a NaN is false. The message names the first refused element.
//
// Side effects: a message with log_error for a refused list.
// Thread safety: any number of threads.
//
// Parameters:
//   name - name of the list in the message, that of the Python argument
//   x    - the list [n]
//   n    - its length, 0 or larger
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
static int check_numbers(
    const char* name,           // name of the list in the message
    const double* x,            // [n]
    const int n                 // length of the list
  )
{
  for (int i=0; i<n; i++) {
    if (!(fabs(x[i]) <= MAX_ABS_LN)) {
      log_error("cudeft: %s[%d] = %g must be a number from %g to %g", name, i,
                x[i], -MAX_ABS_LN, MAX_ABS_LN);
      return CUDEFT_ERROR;
    }
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// The checks of the cutoff and the table that the power spectrum and the
// bispectrum share.
//
// The cutoff. It must be above MIN_LAMBDA, the smallest loop momentum, and
// ln lambda at most MAX_ABS_LN. The negated comparisons !(...) refuse a NaN
// as well, because every comparison with a NaN is false.
//
// The table. ln k passes check_numbers and increases in equal steps within
// ROW_TOLERANCE, because the code finds the row of a momentum by arithmetic
// and not by a search. ln P is finite and at most MAX_ABS_LN. P = 0 is not
// possible in ln P: such a row needs a small number instead.
//
// Side effects: a message with log_error for a refused request.
// Thread safety: any number of threads.
//
// Parameters:
//   lambda   - the cutoff [h/Mpc]
//   nrows    - rows of the table
//   log_klin - ln k of the rows [nrows]
//   log_plin - ln P of the rows [nrows]
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
static int check_spectrum(
    const double lambda,        // cutoff [h/Mpc]
    const int nrows,            // rows of the table
    const double* log_klin,     // [nrows]
    const double* log_plin      // [nrows]
  )
{
  if (!(lambda > MIN_LAMBDA)) {
    log_error("cudeft: lambda = %g must be larger than %g h/Mpc", lambda,
              MIN_LAMBDA);
    return CUDEFT_ERROR;
  }
  if (!(log(lambda) <= MAX_ABS_LN)) {
    log_error("cudeft: lambda = %g is too large", lambda);
    return CUDEFT_ERROR;
  }
  if (nrows < 2 || NULL == log_klin || NULL == log_plin) {
    log_error("cudeft: the linear spectrum needs 2 rows or more, not %d",
              nrows);
    return CUDEFT_ERROR;
  }
  if (CUDEFT_OK != check_numbers("log_klin", log_klin, nrows)) {
    return CUDEFT_ERROR;
  }

  // One iteration: one row. place is where its ln k lies, counted in rows
  // from the first one, and must be close to i. A table that does not
  // increase has step <= 0 and fails at its first row.
  const double step = (log_klin[nrows - 1] - log_klin[0])/(nrows - 1);
  for (int i=0; i<nrows; i++) {
    const double place = (log_klin[i] - log_klin[0])/step;
    if (!(step > 0.0) || !(fabs(place - i) < ROW_TOLERANCE)) {
      log_error("cudeft: log_klin must increase in equal steps, but row %d, "
                "ln k = %g, is not at its place. Interpolate ln P to evenly "
                "spaced ln k", i, log_klin[i]);
      return CUDEFT_ERROR;
    }
    // isfinite of math.h is 0 for a NaN and for an infinite number.
    if (!isfinite(log_plin[i]) || log_plin[i] > MAX_ABS_LN) {
      log_error("cudeft: log_plin[%d] = %g must be a finite number of at most "
                "%g", i, log_plin[i], MAX_ABS_LN);
      return CUDEFT_ERROR;
    }
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// Refuse a table that climbs above ln P = MAX_ABS_LN beyond its rows, inside
// the range of momenta that the caller gives (logk_low to logk_high).
//
// Why. Outside the rows, the first and the last straight line of ln P against
// ln k continue (cudeft_spectrum_logp). A steep line can pass ln P = 709
// there, where exp gives infinity. The results are then infinite or NaN,
// although every row passes check_spectrum, and more samples do not help.
//
// Two tests are enough. A straight line is largest at one of its ends, and
// its end in the table is at most MAX_ABS_LN. So each line needs a test at
// its outermost momentum only. If the rows reach this momentum, nothing
// continues there.
//
// Example. Two rows, ln P = 50 at ln k = 0 and ln P = -50 at ln k = 1, fall
// by 100 for each unit of ln k. At the smallest loop momentum,
// ln k = -9.21, the first line gives ln P = 50 + 921 = 971.
//
// Side effects: a message with log_error for a refused table.
// Thread safety: any number of threads.
//
// Parameters:
//   nrows     - rows of the table, 2 or more
//   log_klin  - ln k of the rows, checked by check_spectrum [nrows]
//   log_plin  - ln P of the rows, checked as well [nrows]
//   logk_low  - ln of the smallest momentum that the calculation reads
//   logk_high - ln of the largest one
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
static int check_continuation(
    const int nrows,            // rows of the table
    const double* log_klin,     // [nrows]
    const double* log_plin,     // [nrows]
    const double logk_low,      // ln of the smallest momentum
    const double logk_high      // ln of the largest momentum
  )
{
  const int n         = nrows - 1;                       // the last row
  const double step   = (log_klin[n] - log_klin[0])/n;   // in ln k
  const double before = (log_klin[0] - logk_low)/step;   // rows below row 0
  const double after  = (logk_high - log_klin[n])/step;  // rows above row n
  const double low    = log_plin[0] + before*(log_plin[0] - log_plin[1]);
  const double high   = log_plin[n] + after*(log_plin[n] - log_plin[n - 1]);
  if (before > 0.0 && low > MAX_ABS_LN) {
    log_error("cudeft: the line of the first two rows of the linear spectrum "
              "gives ln P = %g at k = %g h/Mpc, above %g. Give rows down to "
              "this k", low, exp(logk_low), MAX_ABS_LN);
    return CUDEFT_ERROR;
  }
  if (after > 0.0 && high > MAX_ABS_LN) {
    log_error("cudeft: the line of the last two rows of the linear spectrum "
              "gives ln P = %g at k = %g h/Mpc, above %g. Give rows up to "
              "this k", high, exp(logk_high), MAX_ABS_LN);
    return CUDEFT_ERROR;
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// The checks of the options of an integral: tolerances not negative and not
// both 0, and at least one call.
//
// Both tolerances 0 would allow no error, so no integral could finish
// before the largest number of points. The forms !(a >= 0) refuse a NaN as
// well, because every comparison with a NaN is false.
//
// Side effects: a message with log_error for refused options.
// Thread safety: any number of threads.
//
// Parameters:
//   options - the accuracy and the number of samples
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
static int check_options(const cudeft_options* options)
{
  if (!(options->epsrel >= 0.0) ||
      !(options->epsabs >= 0.0) ||
      (0.0 == options->epsrel && 0.0 == options->epsabs)) {
    log_error("cudeft: epsrel = %g and epsabs = %g must be 0 or larger, and "
              "not both 0", options->epsrel, options->epsabs);
    return CUDEFT_ERROR;
  }
  if (options->n_calls < 1) {
    log_error("cudeft: n_calls = %d must be 1 or larger", options->n_calls);
    return CUDEFT_ERROR;
  }
  return CUDEFT_OK;
}

// ---------------------------------------------------------------------------
// The checks of a request of the power spectrum (structs.h lists the rules):
// the term, the list of wavenumbers, the table and the cutoff, the options.
//
// The momenta that the calculation reads, for check_continuation. The smallest
// is q_min or a wavenumber k below it. The largest is the open momentum
// k + 2 lambda of two loops. LN_REACH moves both outwards.
//
// An empty list (nk = 0) passes, and may have logk_eval = NULL.
//
// Side effects: a message with log_error for a refused request.
// Thread safety: any number of threads.
//
// Parameters:
//   request - the request
//   options - the accuracy and the number of samples
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
int cudeft_check_pmm_request(
    const cudeft_pmm_request* request,  // what to compute
    const cudeft_options* options       // accuracy and samples
  )
{
  if (CUDEFT_PMM_1LOOP != request->term &&
      CUDEFT_PMM_2LOOP != request->term &&
      CUDEFT_PMM_QUAD != request->term) {
    log_error("cudeft: unknown term %d of the power spectrum", request->term);
    return CUDEFT_ERROR;
  }
  if (request->nk < 0 || (request->nk > 0 && NULL == request->logk_eval)) {
    log_error("cudeft: %d wavenumbers", request->nk);
    return CUDEFT_ERROR;
  }
  if (CUDEFT_OK != check_numbers("logk_eval", request->logk_eval,
                                 request->nk) ||
      CUDEFT_OK != check_spectrum(request->lambda, request->nrows,
                                  request->log_klin, request->log_plin)) {
    return CUDEFT_ERROR;
  }
  double logk_low = CUDEFT_LOG_QMIN;  // ln of the smallest momentum
  double k_last   = 0.0;              // the largest wavenumber [h/Mpc]
  // One iteration: wavenumber i, which can lower logk_low and raise k_last.
  // fmin and fmax of math.h give the smaller and the larger of two numbers.
  for (int i=0; i<request->nk; i++) {
    logk_low = fmin(logk_low, request->logk_eval[i]);
    k_last   = fmax(k_last, exp(request->logk_eval[i]));
  }
  if (request->nk > 0 &&
      CUDEFT_OK != check_continuation(request->nrows, request->log_klin,
        request->log_plin, logk_low - LN_REACH,
        log(k_last + 2.0*request->lambda) + LN_REACH)) {
    return CUDEFT_ERROR;
  }
  return check_options(options);
}

// ---------------------------------------------------------------------------
// The checks of a request of the bispectrum (structs.h lists the rules): the
// term, the lists of the triangles, the table and the cutoff, and the
// options of the one-loop term.
//
// The terms without an integral skip the options, because they do not use
// them. An empty list (ntri = 0) passes, and may have NULL arrays.
//
// The momenta that the calculation reads. Every term reads the spectrum at
// the three sides, up to k3 <= k1 + k2. The one-loop term also reads it at
// q, from q_min to lambda, and at the open momenta |k_i - q| and |k_i + q|
// of every sample, up to k1 + k2 + lambda.
//
// The range that check_continuation tests. It starts at the shortest side
// of all triangles, or at q_min for the one-loop term if q_min is shorter.
// It ends at the largest k1 + k2, plus lambda for the one-loop term. The
// kernels count a side k3 with k3^2 <= SPT_MIN_NORM2 as 0, so the test
// takes SPT_MIN_NORM2 as the smallest square of a side.
//
// Reads that can fall outside that range, where the test does not look:
//   - open momenta below q_min. Where q nearly meets a side, |k_i - q| or
//     |k_i + q| can be much shorter than q_min. Image a of B222, with q the
//     longest of its three momenta, uses such a spectrum with a kernel that
//     is not 0, down to sqrt(SPT_MIN_NORM2) = 1e-6 h/Mpc (bispectrum_open in
//     spt_kernels.h). Shorter ones have kernels 0, but the code still reads
//     their spectrum (add_bispectrum of batch.c, bispectrum_value_double of
//     cuda/cuda_batch.cu);
//   - the true k3 of a nearly closed triangle. cudeft_make_triangle reads P3
//     at k3 itself, and QUAD1, QUAD2 and QUAD3 multiply P1 P3 and P2 P3 by
//     shapes that are in general not 0 there;
//   - a read at 1 h/Mpc on the processor. add_bispectrum reads the spectrum
//     at 1 h/Mpc in place of a squared length that rounds to 0 or below. If
//     k1 + k2 + lambda < 1 h/Mpc, this lies above the range. The kernel
//     there is 0, and such a sample is very rare.
// There the first or the last straight line continues further than the
// test looked. A line that rises steeply away from the table can then give
// an infinite spectrum, and an infinite spectrum times a kernel 0 gives NaN.
//
// Side effects: a message with log_error for a refused request.
// Thread safety: any number of threads.
//
// Parameters:
//   request - the request
//   options - the accuracy and the number of samples
//
// Returns:
//   CUDEFT_OK, or CUDEFT_ERROR with a message on stderr
// ---------------------------------------------------------------------------
int cudeft_check_bispec_request(
    const cudeft_bispec_request* request,  // what to compute
    const cudeft_options* options          // accuracy and samples
  )
{
  if (request->term < CUDEFT_BISPEC_0LOOP
      || request->term > CUDEFT_BISPEC_QUAD3) {
    log_error("cudeft: unknown term %d of the bispectrum", request->term);
    return CUDEFT_ERROR;
  }
  if (request->ntri < 0 ||
      (request->ntri > 0 && (NULL == request->logk1_eval ||
                             NULL == request->logk2_eval ||
                             NULL == request->k2_theta_eval))) {
    log_error("cudeft: %d triangles", request->ntri);
    return CUDEFT_ERROR;
  }
  if (CUDEFT_OK != check_numbers("logk1_eval", request->logk1_eval,
                                 request->ntri) ||
      CUDEFT_OK != check_numbers("logk2_eval", request->logk2_eval,
                                 request->ntri) ||
      CUDEFT_OK != check_numbers("k2_theta_eval", request->k2_theta_eval,
                                 request->ntri) ||
      CUDEFT_OK != check_spectrum(request->lambda, request->nrows,
                                  request->log_klin, request->log_plin)) {
    return CUDEFT_ERROR;
  }
  const int has_loop = (CUDEFT_BISPEC_1LOOP == request->term);
  // INFINITY (math.h) for the terms without an integral: the first fmin
  // then takes a side.
  double logk_low = has_loop ? CUDEFT_LOG_QMIN : INFINITY;  // smallest ln k
  double k_last   = 0.0;  // the largest k1 + k2 [h/Mpc]
  // One iteration: triangle i. Its shortest side can lower logk_low, and
  // k1 + k2, at least as long as each side, can raise k_last.
  for (int i=0; i<request->ntri; i++) {
    const double logk1 = request->logk1_eval[i];
    const double logk2 = request->logk2_eval[i];
    const double k1    = exp(logk1);
    const double k2    = exp(logk2);
    // The components of k1 + k2 = -k3, with k1 along z
    // (cudeft_make_triangle). The test needs only the squared length k3^2,
    // which is the same for -k3 and k3.
    const double k3x   = k2*sin(request->k2_theta_eval[i]);
    const double k3z   = k1 + k2*cos(request->k2_theta_eval[i]);
    const double k3_2  = fmax(k3x*k3x + k3z*k3z, SPT_MIN_NORM2);
    logk_low = fmin(logk_low, fmin(logk1, logk2));
    logk_low = fmin(logk_low, 0.5*log(k3_2));
    k_last   = fmax(k_last, k1 + k2);
  }
  const double longest = k_last + (has_loop ? request->lambda : 0.0);
  if (request->ntri > 0 &&
      CUDEFT_OK != check_continuation(request->nrows, request->log_klin,
        request->log_plin, logk_low, log(longest))) {
    return CUDEFT_ERROR;
  }
  if (!has_loop) {
    return CUDEFT_OK;  // the options are for the integral
  }
  return check_options(options);
}

// ============================================================================
// [SECTION] THE BISPECTRUM AT TREE LEVEL
// ============================================================================

// ---------------------------------------------------------------------------
// The fixed numbers of one triangle (cudeft_triangle in structs.h explains
// the coordinates and the factors B321_c).
//
// Steps.
//   1. The sides as vectors: k1 along z, k2 in the x-z plane at the angle
//      k2_theta, and k3 = -k1 - k2.
//   2. The squared sides and the dot products, from the components.
//   3. The spectra. P1 P2 is exp(ln P1 + ln P2): one call of exp, and no
//      rounding of a product of two rounded spectra.
//   4. F_2 of each pair of sides. pair_double(sum, a, b, a.b) of
//      spt_kernels.h needs the length of a + b, which is the third side:
//      |k1 + k2| = k3, |k1 + k3| = k2 and |k2 + k3| = k1.
//   5. The factors B321_c of the one-loop integrand.
//
// Squared lengths in (h/Mpc)^2. The kernels here use the sides themselves,
// not lengths in units of k. A side of 1e-6 h/Mpc or less, whose square is
// at or below SPT_MIN_NORM2 = 1e-12, therefore counts as zero, and its
// kernels are 0.
//
// A nearly closed triangle. k2 = -k1 cannot be met exactly: the sine of a
// double is 0 only at the angle 0, and sin(pi) gives 1.2e-16. For k1 = k2
// at the angle pi, k3 is therefore about 1e-16 k1 and not 0. Such a side
// counts as zero in the kernels, as above, and P3 continues the line of the
// first interval of the table.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   spec     - the linear spectrum
//   logk1    - ln k1
//   logk2    - ln k2
//   k2_theta - the angle between k1 and k2 [rad]
//
// Returns:
//   the triangle, with every member set
// ---------------------------------------------------------------------------
cudeft_triangle cudeft_make_triangle(
    const cudeft_spectrum* spec,  // linear spectrum
    const double logk1,           // ln k1
    const double logk2,           // ln k2
    const double k2_theta         // angle between k1 and k2 [rad]
  )
{
  // --- 1. THE SIDES ---
  cudeft_triangle t;
  t.k1  = exp(logk1);
  t.k2  = exp(logk2);
  t.k2x = t.k2*sin(k2_theta);
  t.k2z = t.k2*cos(k2_theta);
  t.k3x = -t.k2x;
  t.k3z = -t.k2z - t.k1;

  // --- 2. SQUARES AND DOT PRODUCTS ---
  // k1 has only a z component, so k1.k_j = k1 k_jz.
  t.k1_2  = t.k1*t.k1;
  t.k2_2  = t.k2*t.k2;
  t.k3_2  = t.k3x*t.k3x + t.k3z*t.k3z;
  t.k3    = sqrt(t.k3_2);
  t.k1dk2 = t.k1*t.k2z;
  t.k1dk3 = t.k1*t.k3z;
  t.k2dk3 = t.k2x*t.k3x + t.k2z*t.k3z;

  // --- 3. THE SPECTRA ---
  // ln k3 = ln(k3^2)/2, with no square root.
  const double lnP1 = cudeft_spectrum_logp(spec, logk1);
  const double lnP2 = cudeft_spectrum_logp(spec, logk2);
  const double lnP3 = cudeft_spectrum_logp(spec, 0.5*log(t.k3_2));
  t.P1   = exp(lnP1);
  t.P2   = exp(lnP2);
  t.P3   = exp(lnP3);
  t.P1P2 = exp(lnP1 + lnP2);
  t.P1P3 = exp(lnP1 + lnP3);
  t.P2P3 = exp(lnP2 + lnP3);

  // --- 4. F_2 OF EACH PAIR OF SIDES ---
  // length_double gives the group of one momentum: its squared length, the
  // inverse, and F = G = 1, or all 0 but the squared length for a side that
  // counts as zero. The first argument of pair_double is the length of the
  // sum of the pair.
  const group_double k1 = length_double(t.k1_2);
  const group_double k2 = length_double(t.k2_2);
  const group_double k3 = length_double(t.k3_2);
  t.F2_12 = pair_double(k3, k1, k2, t.k1dk2).f;
  t.F2_13 = pair_double(k2, k1, k3, t.k1dk3).f;
  t.F2_23 = pair_double(k1, k2, k3, t.k2dk3).f;

  // --- 5. THE FACTORS OF F_3(k_i, q, -q) ---
  // w_ij = F_2(k_i, k_j) P_i P_j. Side i collects the two pairs that contain
  // it: B321_c1 = 12 (w_13 + w_12) = 12 P1 [F_2(k1, k3) P3 + F_2(k1, k2) P2].
  const double w12 = t.F2_12*t.P1P2;
  const double w13 = t.F2_13*t.P1P3;
  const double w23 = t.F2_23*t.P2P3;
  t.B321_c1 = 12.0*(w13 + w12);
  t.B321_c2 = 12.0*(w23 + w12);
  t.B321_c3 = 12.0*(w23 + w13);
  return t;
}

// ---------------------------------------------------------------------------
// A sum over the three pairs of sides, each with its shape e_ij:
//
//   2 (e23 P2 P3 + e13 P1 P3 + e12 P1 P2).
//
// The terms without an integral differ only in the shape of a pair. With
// e_ij = F_2(k_i, k_j) the sum is the tree level.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   t   - the triangle
//   e12 - the shape of the pair of sides 1 and 2
//   e13 - the same for the sides 1 and 3
//   e23 - the same for the sides 2 and 3
//
// Returns:
//   the sum
// ---------------------------------------------------------------------------
static double sum_of_pairs(
    const cudeft_triangle* t,   // the triangle
    const double e12,           // shape of the sides 1 and 2
    const double e13,           // of 1 and 3
    const double e23            // of 2 and 3
  )
{
  return 2.0*(e23*t->P2P3 + e13*t->P1P3 + e12*t->P1P2);
}

// ---------------------------------------------------------------------------
// The shapes of quad2 and quad3: two quadratic shapes of a pair of sides a
// and b, from a^2, b^2 and a.b.
//
// Projections. Both shapes are made of the projections of the sum a + b on
// the directions of a and of b, with a^ = a/|a| and b^ = b/|b|:
//
//   quad2 = [(a^.(a+b))^2 + (b^.(a+b))^2]/2,
//   quad3 = (a^.(a+b)) (b^.(a+b)) (a^.b^).
//
// The code writes them with a.(a+b) = a^2 + a.b and b.(a+b) = b^2 + a.b, so
// it needs no square root. quad1 is the third shape, |a + b|^2.
//
// Example. a = b with length 1 gives a.b = 1: quad2 = (1 + 1)/2 + 2 +
// (1/2)(1 + 1) = 4 = |a + b|^2, and quad3 = 2 x 2 x 1 = 4.
//
// No division by 0. a^2 and b^2 are squared sides of a triangle, which are
// positive (cudeft_make_triangle).
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   a2 - a^2 [(h/Mpc)^2]
//   b2 - b^2 [(h/Mpc)^2]
//   ab - a.b [(h/Mpc)^2]
//
// Returns:
//   the shape [(h/Mpc)^2]
// ---------------------------------------------------------------------------
static double quad2_shape(
    const double a2,            // a^2
    const double b2,            // b^2
    const double ab             // a.b
  )
{
  return 0.5*(a2 + b2) + 2.0*ab + 0.5*(ab*ab)*(1.0/a2 + 1.0/b2);
}

// The shape of quad3: the family block above quad2_shape.
static double quad3_shape(
    const double a2,            // a^2
    const double b2,            // b^2
    const double ab             // a.b
  )
{
  return (a2 + ab)*(b2 + ab)*ab/(a2*b2);
}

// ---------------------------------------------------------------------------
// One term of the bispectrum without an integral (structs.h documents the
// arguments for the callers). The pair of the sides i and j comes with
// P_i P_j, and the pair 1, 2 has the sum k1 + k2 = -k3:
//   - 0LOOP:      2 [F_2(k1, k2) P1 P2 + 2 permutations];
//   - SOUNDSPEED: (k1^2 + k2^2 + k3^2) [F_2(k1, k2) P1 P2 + 2 permutations],
//                 the sum of the squared sides times half the tree level;
//   - QUAD1:      2 [k3^2 P1 P2 + 2 permutations], since |k1 + k2| = k3;
//   - QUAD2, QUAD3: sum_of_pairs with quad2_shape and quad3_shape of each
//                 pair.
//
// The last return serves QUAD3, and every other number that reaches it.
//
// Side effects: none. Thread safety: any number of threads.
//
// Parameters:
//   t    - the triangle
//   term - CUDEFT_BISPEC_0LOOP, SOUNDSPEED, QUAD1, QUAD2 or QUAD3
//
// Returns:
//   the term [(Mpc/h)^6 for 0LOOP; the shapes carry (h/Mpc)^2 more]
// ---------------------------------------------------------------------------
double cudeft_eval_bispec_tree(
    const cudeft_triangle* t,   // the triangle
    const int term              // CUDEFT_BISPEC_*, not the one-loop term
  )
{
  if (CUDEFT_BISPEC_0LOOP == term) {
    return sum_of_pairs(t, t->F2_12, t->F2_13, t->F2_23);
  }
  if (CUDEFT_BISPEC_SOUNDSPEED == term) {
    return (t->k1_2 + t->k2_2 + t->k3_2)
          *(t->F2_23*t->P2P3 + t->F2_13*t->P1P3 + t->F2_12*t->P1P2);
  }
  if (CUDEFT_BISPEC_QUAD1 == term) {
    return sum_of_pairs(t, t->k3_2, t->k2_2, t->k1_2);
  }
  if (CUDEFT_BISPEC_QUAD2 == term) {
    return sum_of_pairs(t, quad2_shape(t->k1_2, t->k2_2, t->k1dk2),
                           quad2_shape(t->k1_2, t->k3_2, t->k1dk3),
                           quad2_shape(t->k2_2, t->k3_2, t->k2dk3));
  }
  return sum_of_pairs(t, quad3_shape(t->k1_2, t->k2_2, t->k1dk2),
                         quad3_shape(t->k1_2, t->k3_2, t->k1dk3),
                         quad3_shape(t->k2_2, t->k3_2, t->k2dk3));
}
