// ---------------------------------------------------------------------------
// spt_kernels.h: the kernels F_n and G_n of the loop integrals, for C and CUDA
//
// What the file computes. The loop terms of the power spectrum and of the
// bispectrum are integrals over the loop momenta of kernels F_n times linear
// spectra (source/README.md, sections The power spectrum at one loop, The
// power spectrum at two loops and The bispectrum). For one sample of the
// loop momenta, the functions of this file return the kernels of each term
// with the number in front of it:
//   1. groups of momenta: F_n and G_n up to n = 4, by the recursion;
//   2. the power spectrum: P22 (or quad) and P13 at one loop; P51, P42, P33a
//      and P33b at two loops, with F_5;
//   3. the one-loop bispectrum: B222, B321a, B321b and B411.
// The callers multiply by the linear spectra and by the volume of the
// sample. The code names the terms P15 and P24 as P51 and P42.
//
// One text for every type. The file has no include guard: it is included
// once for each type of number. Before that, define
//
//   REAL                    double, float, or a vector of them
//   SPT(x)                  the name of x for this type
//   RC(x)                   the constant x as a REAL
//   IF_LARGER(a, b, x, y)   x where a > b, else y
//   LOG(x)                  the logarithm
//   MADD(a, b, c)           a*b + c with one rounding (a fused multiply-add)
//   KERNEL                  the storage class of a function
//
// The includers:
//   - batch.c, after kernel_types.h: REAL = v4d (names x_v4d) for every
//     integral on the processor, and v8f (x_v8f) for the 32-bit samples of
//     two loops;
//   - structs.c: REAL = double (x_double), for F_2 of the sides of a
//     triangle (cudeft_make_triangle);
//   - cuda/batch_stages.h, which cuda/cuda_batch.cu includes twice: double
//     and float (x_double and x_float), for the GPU. There REAL is one
//     number, and each thread evaluates the kernels of its own samples
//     (source/cuda/README.md).
//
// THE RECURSION
// The kernels are symmetrized: averages over all orders of their momenta,
// the legs. A group is a set of legs, and its momentum is their sum. A split
// divides a group of n legs into two groups a and b of m and n - m legs. The
// recursion of perturbation theory (the review arXiv:astro-ph/0112551 and
// the papers it cites), in the symmetrized form (source/README.md, section
// The kernels F_n and G_n), is
//
//   F_n = 1/((2n+3)(n-1)) sum_splits w [(2n+1) A + 2 B]
//   G_n = 1/((2n+3)(n-1)) sum_splits w [3 A + 2n B]
//   A   = (G_a F_b (1 + a.b/a^2) + F_a G_b (1 + a.b/b^2))/2
//   B   = G_a G_b (a.b) |a+b|^2/(2 a^2 b^2)
//
// with w = 2 m! (n-m)!/n! for groups of m and n - m momenta, and each split
// counted once. Here a and b also stand for the momenta of the two groups.
//
// How the code sums. add_split and add_single add alpha = 2A and
// beta = 2B/|a+b|^2 of a split, with its w in units of the w of the splits
// (1, n-1). These sums are not the functions alpha(a, b) = 1 + a.b/a^2 and
// beta(a, b) = |a+b|^2 (a.b)/(2 a^2 b^2) of the review, which
// source/README.md (section The kernels F_n and G_n) also names. The sum
// alpha holds w G_a F_b alpha(a, b) + w F_a G_b alpha(b, a), and the sum
// beta holds w G_a G_b 2 beta(a, b)/|a+b|^2, over the splits.
//
// finish_order3 and finish_order4 then multiply beta by |a+b|^2, which is
// the squared length of the whole group for every split, and put in the
// factors that all splits share:
//   - w(1, n-1) = 2 (n-1)!/n! = 2/n;
//   - the 1/2 of A and B;
//   - 1/((2n+3)(n-1)).
// Their product is 1/(n (2n+3) (n-1)). The numbers of the code:
//
//   n   shared factor   F_n from alpha, beta   G_n from alpha, beta
//   2   1/14            5/14, 2/14             3/14, 4/14     (pair)
//   3   1/54            7/54, 2/54             3/54, 6/54
//   4   1/132           9/132, 2/132           3/132, 8/132
//   5   1/260           11/260, 2/260          not needed
//
// The splits with other sizes have the weights w(2,2)/w(1,3) = (1/3)/(1/2)
// = 2/3 (quadruple) and w(2,3)/w(1,4) = (1/5)/(2/5) = 1/2
// (kernels_two_loops).
//
// CLOSED AND OPEN
// A pair q, -q inside one kernel is closed, and a term whose loop momenta
// enter only as closed pairs is a closed term: P13, P51, P33a, B321b and
// B411.
//
// A momentum such as s = k - q that joins two kernels is open and brings
// its own spectrum P(s): P22, quad, P42, P33b, B222 and B321a are open
// terms. An entry is one open momentum of a sample with the factor of its
// spectrum (source/README.md, sections Open momenta and their regions and
// The words of the code).
//
// GROUPS AND LEGS
// - A group (SPT(group)) stores its squared length, the inverse of that, its
//   kernels F and G, and G divided by the squared length.
// - A leg (SPT(leg)) is a momentum a with a closed pair p, -p: the groups a,
//   a + p, a - p and {a, p, -p}. The kernels of the closed terms, such as
//   F_3(k, q, -q) and F_5(k, q1, -q1, q2, -q2), are built from legs.
// - A split with a group of momentum 0, such as {p, -p}, adds nothing, so
//   the code leaves it out.
//
// Shared lengths. Many groups have the same momentum: k - r1 is the sum of
// r2 and k - r1 - r2, and also the open momentum of an entry of P42. So a
// squared length and its inverse are computed once, by SPT(length), and
// handed to every group with that momentum (the argument sum). The
// divisions happen only there (source/README.md, section The kernels as
// groups of momenta).
//
// G over the squared length. In every split, G of a group appears as G_a and as
// G_a/a^2: G_a (1 + a.b/a^2) = G_a + (a.b) G_a/a^2. A group enters many
// splits, so it stores G_a/a^2 once (g_over_norm2). A split of add_split
// then takes 8 operations, a fused multiply-add counted as one. Without
// g_over_norm2 it would also multiply G_a by 1/a^2 and G_b by 1/b^2: two
// more multiplications in every split.
//
// Zero lengths. A squared length at or below SPT_MIN_NORM2 counts as zero.
// Its inverse is 0, and SPT(length) and set_kernels give its group
// F = G = 0, so the splits with this group add 0. This avoids a division by
// zero where momenta cancel.
//
// The single momentum of add_single. It is the exception: add_single takes
// F_a = G_a = 1 for it and reads only a.inverse, which is 0 for a zero
// length. The callers pass k, a loop momentum, a side of the triangle, or an
// open momentum whose term they set to 0 where it is short.
//
// A loop momentum or a side counts as zero only in rare limits, such as a
// side of a nearly closed triangle (cudeft_make_triangle in structs.c), or
// a loop momentum r = q/k <= 1e-6 of the power spectrum. The last needs
// k >= 100 h/Mpc, because q >= q_min = 1e-4 h/Mpc.
//
// No branches on a REAL. The lanes of a vector can take different branches.
// So the code computes every alternative and chooses with IF_LARGER, and the
// same text is right for vectors and for single numbers. The only if
// (is_quad in kernels_one_loop) is the same for all lanes.
//
// Units. The kernels depend only on ratios of dot products, so any unit of
// the momenta works. The power spectrum passes the momenta in units of k, so
// that k has the length 1. The bispectrum passes them in h/Mpc on the
// processor and in the 64-bit GPU stages, and in units of k1 in the 32-bit
// GPU stages. SPT_MIN_NORM2 is in the squared unit of the caller.
// ---------------------------------------------------------------------------

// Why 1e-12. A squared sum such as 1 + r1^2 - 2 k.r1 has a rounding error
// near 1e-16 times the squared lengths that enter: near 1e-16 in 64 bits
// for momenta of the order of k. 1e-12 lies far above that, so there a sum
// that cancels in exact arithmetic counts as zero after rounding.
//
// Long momenta. Their error can pass 1e-12: |r1 - r2|^2 with r1 = r2 = 200
// comes out as 0 or +-1.5e-11, one rounding step of r1^2 + r2^2 = 8e4.
// SPT(length) still never divides by zero, because it divides by 1 at or
// below the bound.
//
// 32 bits. The rounding is near 6e-8, and the 32-bit paths leave the samples
// with short sums to 64 bits (which_need_64_bits in batch.c, and the hard
// samples of the GPU). The first inclusion defines the value.
#ifndef SPT_MIN_NORM2
#define SPT_MIN_NORM2 1.0e-12  // smaller squared lengths count as zero
#endif

// A group of momenta. SPT(length) makes it from a squared length, with
// F = G = 1: right for a single momentum. For a sum of momenta, set_kernels
// (through pair, triple, finish_order3, finish_order4) puts in its kernels.
typedef struct
{
  REAL norm2;    // squared length of the sum of the momenta
  REAL inverse;  // 1/norm2, or 0 if norm2 counts as zero
  REAL f;        // F_n, 0 if norm2 counts as zero
  REAL g;        // G_n, 0 if norm2 counts as zero
  REAL g_over_norm2;  // G_n/norm2, 0 if norm2 counts as zero
} SPT(group);

// The sums over the splits of one group, before the factors that all splits
// share. w is the weight of a split in units of the weight of the splits
// (1, n-1). alpha is the sum of w 2A, and beta the sum of w 2B/|a+b|^2.
typedef struct
{
  REAL alpha;    // sum of w (G_a F_b (1 + a.b/a^2) + F_a G_b (1 + a.b/b^2))
  REAL beta;     // sum of w G_a G_b (a.b)/(a^2 b^2)
} SPT(split_sum);

// A momentum a with a closed pair p, -p. make_leg builds it. The legs that
// enter one kernel have the same p.
typedef struct
{
  SPT(group) self;    // a momentum a
  REAL dot;           // a.p
  SPT(group) plus;    // a + p: F_2(a, p), G_2(a, p)
  SPT(group) minus;   // a - p: F_2(a, -p), G_2(a, -p)
  SPT(group) closed;  // a, p, -p: momentum a, F_3(a, p, -p), G_3
} SPT(leg);

// --- 1. GROUPS OF MOMENTA ---
// The building blocks of every kernel: a group from a squared length
// (length) and its kernels (set_kernels); the sums over the splits
// (add_split, add_single, no_splits, finish_order3, finish_order4); and the
// groups of two, three and four legs (pair, triple, closed_triple, make_leg,
// opposite, quadruple, F2_F4).

// ---------------------------------------------------------------------------
// The squared length of a sum, and the group of a single momentum, with
// F_1 = G_1 = 1
//
// The result serves as the group of a single momentum, or as the length of
// a sum of momenta, to which set_kernels later gives its kernels.
//
// Zero lengths. If norm2 <= SPT_MIN_NORM2, keep = 0: the inverse is 0 and
// F = G = 0. The divisor is then 1 in place of norm2, so that no lane divides
// by zero. A squared length from dot products can come out slightly negative
// by rounding where the momenta cancel; it counts as zero as well.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   norm2 - the squared length
//
// Returns:
//   the group with norm2, 1/norm2, F = G = 1 and G/norm2 = 1/norm2; if norm2
//   counts as zero, all but norm2 are 0
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(length)(const REAL norm2)
{
  const REAL least = RC(SPT_MIN_NORM2);
  const REAL one   = RC(1.0);
  const REAL keep  = IF_LARGER(norm2, least, one, RC(0.0));  // 1, or 0 if zero
  SPT(group) a;
  a.norm2   = norm2;
  a.inverse = keep/IF_LARGER(norm2, least, norm2, one);
  a.f       = keep;
  a.g       = keep;
  a.g_over_norm2 = a.inverse;
  return a;
}

// ---------------------------------------------------------------------------
// The group of a sum with its kernels f and g, and with g/norm2, or with
// F = G = 0 if its length counts as zero (norm2 <= SPT_MIN_NORM2)
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   sum - the length of the group, from SPT(length)
//   f   - F_n of the group
//   g   - G_n of the group
//
// Returns:
//   sum with the kernels f and g, or with 0 and 0
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(set_kernels)(
    const SPT(group) sum,  // the length of the group
    const REAL f,          // F_n of the group
    const REAL g           // G_n of the group
  )
{
  const REAL least = RC(SPT_MIN_NORM2);
  SPT(group) a = sum;
  a.f = IF_LARGER(sum.norm2, least, f, RC(0.0));
  a.g = IF_LARGER(sum.norm2, least, g, RC(0.0));
  a.g_over_norm2 = a.g*sum.inverse;
  return a;
}

// ---------------------------------------------------------------------------
// add_split and add_single: add one split {a}{b} of a group to its sums
//
// What they add. alpha += w (G_a F_b (1 + a.b/a^2) + F_a G_b (1 + a.b/b^2))
// and beta += w G_a G_b (a.b)/(a^2 b^2). The factor |a+b|^2 of B is the same
// for every split of the group, and finish_order3 or finish_order4 puts it in.
//
// How the code groups the factors. With G_a/a^2 stored in the group:
//   - a_term = G_a (1 + a.b/a^2) = G_a + (a.b) G_a/a^2, and b_term likewise;
//   - alpha += w (F_b a_term + F_a b_term);
//   - beta  += w (a.b) (G_a/a^2) (G_b/b^2).
//
// add_split. The general split of two groups, with the weight w of the split
// in units of the weight of the splits (1, n-1).
//
// add_single. The split of a single momentum a and the group b of the other
// n - 1 legs, with F_a = G_a = 1 and w = 1. So a_term is 1 + a.b/a^2, and
// G_a/a^2 is a.inverse. It does not read a.f and a.g: for a momentum a that
// counts as zero it still takes F_a = G_a = 1, with a.inverse = 0. The file
// header (The single momentum of add_single) says when a caller can pass
// one.
//
// Zero groups. A group whose length counts as zero has F = G = 0 and the
// inverse 0, so a split with it adds 0: each product in alpha contains its
// F or its a_term (b_term), and beta its G/norm2, all 0. The single
// momentum of add_single is the exception (above).
//
// Side effects: adds to *splits. Thread safety: one thread for each
// split_sum.
//
// Parameters:
//   splits - input and output: the sums over the splits of one group
//   w      - add_split only: the weight of the split, in units of w(1, n-1)
//   a      - the first group; for add_single a single momentum
//   b      - the second group
//   dot    - a.b of the momenta of the two groups
// ---------------------------------------------------------------------------
KERNEL void SPT(add_split)(
    SPT(split_sum)* splits, // input and output
    const REAL w,           // weight of the split
    const SPT(group) a,     // first group
    const SPT(group) b,  // second group
    const REAL dot       // a.b
  )
{
  const REAL a_term = MADD(dot, a.g_over_norm2, a.g);
  const REAL b_term = MADD(dot, b.g_over_norm2, b.g);
  splits->alpha = MADD(w, MADD(b.f, a_term, a.f*b_term), splits->alpha);
  splits->beta  = MADD(w*dot, a.g_over_norm2*b.g_over_norm2, splits->beta);
}

// The split of a single momentum a, F_a = G_a = 1, with w = 1 (see the block
// of add_split and add_single above)
KERNEL void SPT(add_single)(
    SPT(split_sum)* splits, // input and output
    const SPT(group) a,     // a single momentum
    const SPT(group) b,  // second group
    const REAL dot       // a.b
  )
{
  const REAL one = RC(1.0);
  splits->alpha += MADD(b.f, MADD(dot, a.inverse, one),
                        MADD(dot, b.g_over_norm2, b.g));
  splits->beta  = MADD(dot, a.inverse*b.g_over_norm2, splits->beta);
}

// ---------------------------------------------------------------------------
// Empty sums, alpha = beta = 0, to start the splits of a group
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters: none
//
// Returns:
//   a split_sum with alpha = beta = 0
// ---------------------------------------------------------------------------
KERNEL SPT(split_sum) SPT(no_splits)(void)
{
  SPT(split_sum) splits;
  splits.alpha = RC(0.0);
  splits.beta  = RC(0.0);
  return splits;
}

// ---------------------------------------------------------------------------
// finish_order3 and finish_order4: F_n and G_n of a group of n = 3 or 4 legs
// from the sums over its splits
//
// The factors that the splits of order n share: 1/((2n+3)(n-1)), the 1/2 of A
// and B, and w of the splits (1, n-1), which is 2/n. add_split measures the
// weights of all splits in units of this w.
//
// Their product is 1/(n (2n+3) (n-1)):
//   - n = 3: (1/18)(1/2)(2/3) = 1/54, so F_3 = (7 alpha + 2 beta)/54 and
//     G_3 = (3 alpha + 6 beta)/54, with 2n + 1 = 7 and 2n = 6;
//   - n = 4: (1/33)(1/2)(1/2) = 1/132, so F_4 = (9 alpha + 2 beta)/132 and
//     G_4 = (3 alpha + 8 beta)/132, with 2n + 1 = 9 and 2n = 8.
// Here beta is splits.beta times |a+b|^2 = sum.norm2, the squared length of
// the whole group.
//
// Side effects: none. Thread safety: any number of threads may call them.
//
// Parameters:
//   sum    - the length of the whole group, from SPT(length)
//   splits - the sums over all its splits
//
// Returns:
//   the group with F_n and G_n, or with 0 and 0 if its length counts as zero
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(finish_order3)(
    const SPT(group) sum, // length of the group
    const SPT(split_sum) splits // sums over its splits
  )
{
  const REAL beta = sum.norm2*splits.beta;
  return SPT(set_kernels)(sum,
    MADD(RC(7.0/54.0), splits.alpha, RC(2.0/54.0)*beta),
    MADD(RC(3.0/54.0), splits.alpha, RC(6.0/54.0)*beta));
}

// n = 4: see the block of finish_order3 and finish_order4 above.
KERNEL SPT(group) SPT(finish_order4)(
    const SPT(group) sum, // length of the group
    const SPT(split_sum) splits // sums over its splits
  )
{
  const REAL beta = sum.norm2*splits.beta;
  return SPT(set_kernels)(sum,
    MADD(RC(9.0/132.0), splits.alpha, RC(2.0/132.0)*beta),
    MADD(RC(3.0/132.0), splits.alpha, RC(8.0/132.0)*beta));
}

// ---------------------------------------------------------------------------
// F_2(a, b) and G_2(a, b) of two single momenta, written out:
//
//   F_2 = 5/7 + (a.b/2)(1/a^2 + 1/b^2) + (2/7)(a.b)^2/(a^2 b^2)
//   G_2 = 3/7 + (a.b/2)(1/a^2 + 1/b^2) + (4/7)(a.b)^2/(a^2 b^2)
//
// This is the recursion for n = 2, with the single split {a}{b} (the row
// n = 2 of the table in the file header). With x = a.b/a^2 and y = a.b/b^2,
//
//   F_2 = 5/7 + (x + y)/2 + (2/7) x y,   G_2 = F_2 - 2/7 + (2/7) x y.
//
// a and b can be any momenta that enter as single legs, such as the open
// momentum k + r of P22. Both kernels are 0 if a or b counts as zero, or if
// a + b does (set_kernels).
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   sum - the length of a + b
//   a   - the first momentum, as the group of a single momentum
//   b   - the second momentum
//   dot - a.b
//
// Returns:
//   the group a + b with F_2(a, b) and G_2(a, b)
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(pair)(
    const SPT(group) sum,  // length of a + b
    const SPT(group) a,    // first momentum
    const SPT(group) b,    // second momentum
    const REAL dot         // a.b
  )
{
  const REAL least = RC(SPT_MIN_NORM2);
  const REAL zero  = RC(0.0);
  const REAL x     = dot*a.inverse;
  const REAL y     = dot*b.inverse;
  const REAL y27   = RC(2.0/7.0)*y;  // (2/7) y
  const REAL f     = MADD(x, y27, MADD(RC(0.5), x + y, RC(5.0/7.0)));
  const REAL g     = MADD(x, y27, f - RC(2.0/7.0));
  return SPT(set_kernels)(sum,
    IF_LARGER(a.norm2, least, IF_LARGER(b.norm2, least, f, zero), zero),
    IF_LARGER(a.norm2, least, IF_LARGER(b.norm2, least, g, zero), zero));
}

// ---------------------------------------------------------------------------
// F_3(a, b, c) and G_3 of three single momenta
//
// The splits of three legs are the three splits (1,2): {a}{b, c}, {b}{a, c}
// and {c}{a, b}, all with the same weight. The dot product of a with b + c
// is a.b + a.c, and so on. The groups of two come with their kernels, so
// that callers who need them elsewhere compute them once.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   sum    - the length of a + b + c
//   a      - the first momentum, as a single group
//   b      - the second momentum
//   c      - the third momentum
//   ab     - a.b
//   ac     - a.c
//   bc     - b.c
//   sum_ab - the group a + b with F_2(a, b), G_2 (pair)
//   sum_ac - the group a + c with F_2(a, c), G_2
//   sum_bc - the group b + c with F_2(b, c), G_2
//
// Returns:
//   the group a + b + c with F_3(a, b, c) and G_3
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(triple)(
    const SPT(group) sum,  // length of a + b + c
    const SPT(group) a,    // first momentum
    const SPT(group) b,    // second momentum
    const SPT(group) c,    // third momentum
    const REAL ab,         // a.b
    const REAL ac,         // a.c
    const REAL bc,         // b.c
    const SPT(group) sum_ab, // a + b with F_2, G_2
    const SPT(group) sum_ac, // a + c with F_2, G_2
    const SPT(group) sum_bc  // b + c with F_2, G_2
  )
{
  SPT(split_sum) splits = SPT(no_splits)();
  SPT(add_single)(&splits, a, sum_bc, ab + ac);
  SPT(add_single)(&splits, b, sum_ac, ab + bc);
  SPT(add_single)(&splits, c, sum_ab, ac + bc);
  return SPT(finish_order3)(sum, splits);
}

// ---------------------------------------------------------------------------
// F_3(a, p, -p) and G_3 of a momentum a with a closed pair p, -p
//
// The splits of a, p, -p. The split {a}{p, -p} gives zero, because its
// group {p, -p} has the momentum 0. The other two are {p}{a, -p}, with
// p.(a - p) = a.p - p^2, and {-p}{a, p}, with -p.(a + p) = -a.p - p^2.
// The group of -p has the length of p, so p serves for both. The momentum
// of the whole group is a.
//
// Example: P13 needs 6 F_3(k, q, -q). kernels_one_loop calls make_leg, and
// make_leg calls this function with a = k and p = q.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   a     - the momentum a, as a single group
//   p     - the closed momentum p
//   dot   - a.p
//   plus  - the group a + p with F_2(a, p), G_2 (pair)
//   minus - the group a - p with F_2(a, -p), G_2
//
// Returns:
//   the group a with F_3(a, p, -p) and G_3
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(closed_triple)(
    const SPT(group) a,      // the momentum a
    const SPT(group) p,      // the closed momentum
    const REAL dot,          // a.p
    const SPT(group) plus,   // a + p
    const SPT(group) minus   // a - p
  )
{
  SPT(split_sum) splits = SPT(no_splits)();
  SPT(add_single)(&splits, p, minus, dot - p.norm2);
  SPT(add_single)(&splits, p, plus, -dot - p.norm2);
  return SPT(finish_order3)(a, splits);
}

// ---------------------------------------------------------------------------
// The leg of the momentum self with the closed pair p, -p: F_2(self, p),
// F_2(self, -p) and F_3(self, p, -p), with their G
//
// The group of -p has the length of p, and self.(-p) = -dot.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   self  - the momentum, as a single group
//   p     - the closed momentum
//   dot   - self.p
//   plus  - the length of self + p
//   minus - the length of self - p
//
// Returns:
//   the leg
// ---------------------------------------------------------------------------
KERNEL SPT(leg) SPT(make_leg)(
    const SPT(group) self,   // the momentum
    const SPT(group) p,      // the closed momentum
    const REAL dot,          // self.p
    const SPT(group) plus,   // length of self + p
    const SPT(group) minus   // length of self - p
  )
{
  SPT(leg) a;
  a.self   = self;
  a.dot    = dot;
  a.plus   = SPT(pair)(plus, self, p, dot);
  a.minus  = SPT(pair)(minus, self, p, -dot);
  a.closed = SPT(closed_triple)(self, p, dot, a.plus, a.minus);
  return a;
}

// ---------------------------------------------------------------------------
// The leg of -a from the leg of a, with the same pair p, -p, without
// computing any kernel
//
// The kernels do not change if all their legs change sign. So -a + p =
// -(a - p) has the group of a - p, -a - p has that of a + p, and
// F_3(-a, p, -p) = F_3(a, p, -p). Only the dot product changes sign. self
// keeps the group of a, which has the length of -a.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   a - the leg of a
//
// Returns:
//   the leg of -a
// ---------------------------------------------------------------------------
KERNEL SPT(leg) SPT(opposite)(const SPT(leg) a)  // the leg of a
{
  SPT(leg) b = a;
  b.dot   = -a.dot;
  b.plus  = a.minus;
  b.minus = a.plus;
  return b;
}

// ---------------------------------------------------------------------------
// F_4(a, b, p, -p) and G_4 of two legs a and b with the same closed pair
// p, -p
//
// The splits of {a, b, p, -p}, with their dot products and groups:
//
//   (1,3) {a}{b, p, -p}    a.b                (a.self, b.closed)
//         {b}{a, p, -p}    a.b                (b.self, a.closed)
//         {p}{a, b, -p}    a.p + b.p - p^2    (p, minus)
//         {-p}{a, b, p}    -a.p - b.p - p^2   (p, plus)
//   (2,2) {a, p}{b, -p}    (a + p).(b - p)    (a.plus, b.minus)
//         {a, -p}{b, p}    (a - p).(b + p)    (a.minus, b.plus)
//
// The split {a, b}{p, -p} has a group of momentum 0 and is left out. The
// splits (2,2) have the weight w(2,2)/w(1,3) = (1/3)/(1/2) = 2/3.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   sum   - the length of a + b
//   a     - the leg of a, with the closed pair p, -p
//   b     - the leg of b, with the same pair
//   ab    - a.b
//   p     - the closed momentum
//   plus  - the group a + b + p with F_3(a, b, p), G_3 (triple)
//   minus - the group a + b - p with F_3(a, b, -p), G_3
//
// Returns:
//   the group a + b with F_4(a, b, p, -p) and G_4
// ---------------------------------------------------------------------------
KERNEL SPT(group) SPT(quadruple)(
    const SPT(group) sum,    // length of a + b
    const SPT(leg) a,        // leg of a
    const SPT(leg) b,        // leg of b
    const REAL ab,           // a.b
    const SPT(group) p,      // the closed momentum
    const SPT(group) plus,   // a + b + p
    const SPT(group) minus   // a + b - p
  )
{
  const REAL w = RC(2.0/3.0);  // of the splits (2,2) over that of (1,3)
  SPT(split_sum) splits = SPT(no_splits)();
  SPT(add_single)(&splits, a.self, b.closed, ab);
  SPT(add_single)(&splits, b.self, a.closed, ab);
  SPT(add_single)(&splits, p, minus, a.dot + b.dot - p.norm2);
  SPT(add_single)(&splits, p, plus, -a.dot - b.dot - p.norm2);
  SPT(add_split)(&splits, w, a.plus, b.minus, ab - a.dot + b.dot - p.norm2);
  SPT(add_split)(&splits, w, a.minus, b.plus, ab + a.dot - b.dot - p.norm2);
  return SPT(finish_order4)(sum, splits);
}

// ---------------------------------------------------------------------------
// F_2(a, b) F_4(a, b, p, -p) of two legs a and b with the same closed pair
// p, -p, and F_4 alone
//
// This is the product of an open pair a, b, such as F_2(q1, k - q1)
// F_4(q1, k - q1, q2, -q2) of P42. The function builds the groups that F_4
// needs: F_2(a, b), and the groups of three a + b + p and a + b - p from the
// pairs of the two legs. bispectrum_closed needs only F_4 and drops the
// product.
//
// Side effects: writes *F4. Thread safety: any number of threads may call
// it.
//
// Parameters:
//   sum   - the length of a + b
//   a     - the leg of a, with the closed pair p, -p
//   b     - the leg of b, with the same pair
//   ab    - a.b
//   p     - the closed momentum
//   plus  - the length of a + b + p
//   minus - the length of a + b - p
//   F4    - output: F_4(a, b, p, -p)
//
// Returns:
//   F_2(a, b) F_4(a, b, p, -p)
// ---------------------------------------------------------------------------
KERNEL REAL SPT(F2_F4)(
    const SPT(group) sum,    // length of a + b
    const SPT(leg) a,        // leg of a
    const SPT(leg) b,        // leg of b
    const REAL ab,           // a.b
    const SPT(group) p,      // the closed momentum
    const SPT(group) plus,   // length of a + b + p
    const SPT(group) minus,  // length of a + b - p
    REAL* F4                 // output
  )
{
  const SPT(group) sum_ab = SPT(pair)(sum, a.self, b.self, ab);
  const SPT(group) triple_plus = SPT(triple)(plus, a.self, b.self, p,
    ab, a.dot, b.dot, sum_ab, a.plus, b.plus);
  const SPT(group) triple_minus = SPT(triple)(minus, a.self, b.self, p,
    ab, -a.dot, -b.dot, sum_ab, a.minus, b.minus);
  *F4 = SPT(quadruple)(sum, a, b, ab, p, triple_plus, triple_minus).f;
  return sum_ab.f**F4;
}

// --- 2. KERNELS OF THE POWER SPECTRUM ---
// All momenta are in units of k, so the vector k has the length 1, and
// r = q/k. P(...) below is the linear spectrum at the momentum in h/Mpc:
// P(r) stands for P(q) = P(r k), and P(|k - r|) for P(|k - q|).
//
// A sample returns the factor of each product of spectra. The volume of the
// sample comes from fill_one_loop and place_two_loops of batch.c, and the
// spectra from add_block and add_last of batch_samples.h (or from the GPU
// stages).

// The kernels of one sample at one loop, with the factors of the terms. Up
// to its volume, the sample adds
//   closed P(k) P(r) + minus P(r) P(|k - r|) + plus P(r) P(|k + r|).
// The branch minus places r at the cosine mu mu_max with k, the branch plus
// and the closed term at the cosine mu (kernels_one_loop). For the term
// quad, minus and plus hold the factors of quad, and closed is 0. ln_minus
// and ln_plus are in units of k.
typedef struct
{
  REAL closed;    // P13: factor of P(k) P(r)
  REAL minus;     // P22: factor of P(r) P(|k - r|), times mu_max, the
                  // Jacobian of the map of this branch
  REAL plus;      // P22: factor of P(r) P(|k + r|)
  REAL ln_minus;  // ln |k - r|
  REAL ln_plus;   // ln |k + r|
} SPT(one_loop);

// The kernels of one sample at two loops, with the factors of the terms. Up
// to its volume, the sample adds
//   P(r1) P(r2) [closed P(k) + sum_e P42[e] P(s_e) + sum_e P33[e] P(s_(4+e))],
// with e = 0 ... 3 and s_e the open momentum of entry e (the 8 entries of
// batch_samples.h). The 4 entries of P42 take r1, -r1, r2 or -r2 as the
// loop momentum of the open pair; the 4 entries of P33b are the signs of r1
// and r2 (kernels_two_loops). An entry outside its region has the factor 0
// and the logarithm 0.
typedef struct
{
  REAL closed;    // P51 and P33a: factor of P(k) P(r1) P(r2)
  REAL P42[4];    // factors of P(r1) P(r2) P(s), one for each momentum s:
                  // 0 outside the region of the entry
  REAL ln_P42[4]; // ln s, s in units of k; 0 outside the region
  REAL P33[4];    // factors of P(r1) P(r2) P(s), one for each open momentum
                  // s of P33b: 0 outside the region of the entry
  REAL ln_P33[4]; // ln s, s in units of k; 0 outside the region
} SPT(two_loops);

// ---------------------------------------------------------------------------
// The one-loop kernels of the power spectrum at one sample, with their
// factors: P22 (or quad) and P13
//
// The terms (source/README.md, section The power spectrum at one loop):
//   P22  = 2 int_q F_2(q, k - q)^2 P(q) P(|k - q|)
//   P13  = 6 P(k) int_q F_3(k, q, -q) P(q)
//   quad = 2 int_q F_2(q, k - q) P(q) P(|k - q|), with no closed term
//
// The region. The integrand of P22 does not change under q -> k - q. So the
// code integrates it only where the open momentum is the longer one,
// |k - q| > q, and doubles it. The reason: there only q can be short, so
// the large infrared part of P22 sits at small q, where that of P13 sits,
// and the two cancel inside each sample instead of only on average
// (source/README.md, section Open momenta and their regions).
//
// In units of k, |k - q|^2 - q^2 = 1 - 2 k.q, so the region is k.q < 1/2.
// Two branches cover it, each with mu in [0, 1]:
//   - plus: q = -r with k.r = r mu >= 0, and the open momentum k + r. All of
//     this branch is inside the region.
//   - minus: q = r with k.r = r mu mu_max, from 0 to min(r, 1/2), where
//     mu_max = min(1, 1/(2r)). The open momentum is k - r, and mu_max
//     multiplies the kernel: it is the Jacobian of the map.
// The closed term takes r at the cosine mu itself: F_3(k, q, -q) is even in
// the cosine, so mu in [0, 1] covers it.
//
// The factors. The members plus and minus of the result carry the 2 of P22
// (or quad), and closed the 6 of P13.
//
// The volume of fill_one_loop of batch.c has the measure 1/(4 pi^2), the
// factor 2 that both the region (open terms) and the evenness in the cosine
// (closed term) need, and 1/2 for the mirror point, which samples the same
// integral a second time. The mirror point is the map of 1 - u, with u the
// lattice coordinate on the axis of mu: the position of the point on that
// axis of the unit cube (source/README.md, section The variables of the
// samples).
//
// Example: r = 1 and mu = 1. Branch plus: |k + r|^2 = 4. Branch minus:
// mu_max = 1/2, so k.r = 1/2 and |k - r|^2 = 1 = r^2, the edge of the
// region.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   is_quad - 1 for the term quad, 0 for P22 and P13
//   r       - q/k, the length of the loop momentum
//   r2      - r^2
//   mu      - the variable of the angle, 0 to 1 (see the branches)
//
// Returns:
//   the factors, and the logarithms of the open momenta
// ---------------------------------------------------------------------------
KERNEL SPT(one_loop) SPT(kernels_one_loop)(
    const int is_quad,  // 1 for quad, 0 for P22 and P13
    const REAL r,       // q/k
    const REAL r2,      // r^2
    const REAL mu       // the variable of the angle, 0 to 1 (the branches)
  )
{
  const REAL one      = RC(1.0);
  const REAL two      = RC(2.0);
  const SPT(group) k  = SPT(length)(one);
  const SPT(group) q  = SPT(length)(r2);
  SPT(one_loop) kernel;

  // The branch plus: F_2(k + r, -r), with (k + r).(-r) = -k.r - r^2
  const REAL dot        = r*mu;  // k.r
  const SPT(group) plus = SPT(length)(MADD(two, dot, one) + r2);
  const REAL F2_plus    = SPT(pair)(k, plus, q, -dot - r2).f;
  kernel.ln_plus = RC(0.5)*LOG(plus.norm2);
  kernel.plus    = two*F2_plus;

  // The branch minus: F_2(k - r, r) at k.r = r mu mu_max, with
  // (k - r).r = k.r - r^2
  const REAL mu_max      = IF_LARGER(r, RC(0.5), RC(0.5)/r, one);
  const REAL dot_minus   = r*(mu*mu_max);
  const SPT(group) minus = SPT(length)(MADD(-two, dot_minus, one) + r2);
  const REAL F2_minus    = SPT(pair)(k, minus, q, dot_minus - r2).f;
  kernel.ln_minus = RC(0.5)*LOG(minus.norm2);
  kernel.minus    = mu_max*(two*F2_minus);

  // P22 squares F_2, and P13 adds 6 F_3(k, r, -r) at the cosine mu. quad
  // keeps one F_2 and has no closed term.
  kernel.closed = RC(0.0);
  if (0 == is_quad) {
    // the length of k - r, |k - r|^2 = 1 - 2 k.r + r^2
    const SPT(group) k_minus = SPT(length)(MADD(-two, dot, one) + r2);
    kernel.plus   = kernel.plus*F2_plus;
    kernel.minus  = kernel.minus*F2_minus;
    kernel.closed = RC(6.0)*SPT(make_leg)(k, q, dot, plus, k_minus).closed.f;
  }
  return kernel;
}

// ---------------------------------------------------------------------------
// One entry of P42: 24 F_2(a, s) F_4(a, s, p, -p), where |s| > |a|.
//
// The two pairs. a is the loop momentum of the open pair: the pair a,
// s = k - a that F_2(a, s) and the spectra P(a) P(s) join. The sum a + s is
// k. p is the loop momentum of the closed pair p, -p.
//
// The region. The integrand of P24 does not change under a -> k - a, which
// exchanges a and s. So the entry counts only where s is the longer one
// (kernels_two_loops has the factors). Elsewhere the kernel is 0, and ln s
// is 0: the code takes the logarithm of 1 in place of the squared length,
// which can be 0 or negative by rounding there. On the processor, add_block
// of batch_samples.h skips an entry with the kernel 0, and add_last skips
// an entry where its kernel is 0 in every lane of a vector.
//
// As at one loop, the region keeps the short momentum a loop momentum, so
// that the infrared parts cancel inside a sample (kernels_one_loop).
//
// The groups. The function makes the leg of s with the pair p, -p, with
// s.p = k.p - a.p. F2_F4 builds F_2(a, s) with the sum a + s = k, and F_4
// from the legs of a and s.
//
// Side effects: writes *kernel and *ln_s. Thread safety: any number of
// threads may call it.
//
// Parameters:
//   k       - the group of k, of length 1
//   a       - the leg of a, the loop momentum of the open pair, with the
//             closed pair
//   p       - the loop momentum of the closed pair
//   k_dot_a - k.a
//   k_dot_p - k.p
//   s       - the length of s = k - a
//   s_plus  - the length of s + p = k - a + p
//   s_minus - the length of s - p = k - a - p
//   k_plus  - the length of k + p = a + s + p
//   k_minus - the length of k - p = a + s - p
//   kernel  - output: 24 F_2 F_4 where |s| > |a|, else 0
//   ln_s    - output: ln |s| where |s| > |a|, else 0
// ---------------------------------------------------------------------------
KERNEL void SPT(entry_P42)(
    const SPT(group) k,        // k, of length 1
    const SPT(leg) a,          // a with p
    const SPT(group) p,        // loop momentum of the closed pair
    const REAL k_dot_a,        // k.a
    const REAL k_dot_p,        // k.p
    const SPT(group) s,        // length of k - a
    const SPT(group) s_plus,   // length of k - a + p
    const SPT(group) s_minus,  // length of k - a - p
    const SPT(group) k_plus,   // length of k + p
    const SPT(group) k_minus,  // length of k - p
    REAL* kernel,              // output
    REAL* ln_s                 // output
  )
{
  // The leg of s with the pair p, -p, and F_2(a, s) F_4(a, s, p, -p) with
  // a.s = k.a - a^2
  const REAL a2      = a.self.norm2;  // |a|^2
  const SPT(leg) b   = SPT(make_leg)(s, p, k_dot_p - a.dot, s_plus, s_minus);
  REAL F4;
  const REAL product = SPT(F2_F4)(k, a, b, k_dot_a - a2, p, k_plus, k_minus,
                                  &F4);
  *kernel = IF_LARGER(s.norm2, a2, RC(24.0)*product, RC(0.0));
  *ln_s   = RC(0.5)*LOG(IF_LARGER(s.norm2, a2, s.norm2, RC(1.0)));
}

// ---------------------------------------------------------------------------
// One entry of P33b: 9 F_3(a, b, s)^2 for the loop momenta a and b and the
// open momentum s = k - a - b, where |s| > |b|, and b is the longer loop
// momentum
//
// The name u. The parameter u holds the open momentum s, and ln_u its
// logarithm. This u is a local name, not the lattice coordinate.
//
// The region. The integrand of P33b does not change under any exchange of
// its three momenta a, b and s. With |a| <= |b|, the condition |s| > |b|
// keeps the points where s is the longest of the three: one of the six
// orders of the three lengths (kernels_two_loops has the factors). Elsewhere
// the kernel is 0, and ln s is 0, as in entry_P42.
//
// As at one loop, the region keeps the short momentum a loop momentum, so
// that the infrared parts cancel inside a sample (kernels_one_loop).
//
// The signs. a and b are the groups of the lengths only. The signs of the
// entry enter through the dot products and through the groups a + b,
// k - a, k - b and s.
//
// Side effects: writes *kernel and *ln_u. Thread safety: any number of
// threads may call it.
//
// Parameters:
//   k       - the group of k, of length 1
//   a       - the shorter loop momentum, as a single group
//   b       - the longer loop momentum
//   k_dot_a - k.a, with the sign of the entry
//   k_dot_b - k.b, with the sign of the entry
//   ab      - a.b, with the signs of the entry
//   sum_ab  - the group a + b with F_2(a, b), G_2 (pair)
//   u       - the length of the open momentum s = k - a - b
//   k_a     - the length of k - a = b + s
//   k_b     - the length of k - b = a + s
//   kernel  - output: 9 F_3^2 where |s| > |b|, else 0
//   ln_u    - output: ln |s| where |s| > |b|, else 0
// ---------------------------------------------------------------------------
KERNEL void SPT(entry_P33)(
    const SPT(group) k,        // k, of length 1
    const SPT(group) a,        // the shorter loop momentum
    const SPT(group) b,        // the longer loop momentum
    const REAL k_dot_a,        // k.a
    const REAL k_dot_b,        // k.b
    const REAL ab,             // a.b
    const SPT(group) sum_ab,   // a + b
    const SPT(group) u,        // length of s = k - a - b
    const SPT(group) k_a,      // length of k - a = b + s
    const SPT(group) k_b,      // length of k - b = a + s
    REAL* kernel,              // output
    REAL* ln_u                 // output: ln |s|
  )
{
  // F_3(a, b, s) from the pairs a + b, a + s = k - b and b + s = k - a
  const REAL au = k_dot_a - a.norm2 - ab;  // a.s
  const REAL bu = k_dot_b - ab - b.norm2;  // b.s
  const REAL F3 = SPT(triple)(k, a, b, u, ab, au, bu, sum_ab,
    SPT(pair)(k_b, a, u, au), SPT(pair)(k_a, b, u, bu)).f;
  *kernel = IF_LARGER(u.norm2, b.norm2, RC(9.0)*F3*F3, RC(0.0));
  *ln_u   = RC(0.5)*LOG(IF_LARGER(u.norm2, b.norm2, u.norm2, RC(1.0)));
}

// ---------------------------------------------------------------------------
// The two-loop kernels of the power spectrum at one sample, with their
// factors: P51 and P33a (closed), and the four entries of P42 and of P33b
// (open)
//
// The terms (source/README.md, section The power spectrum at two loops),
// with the code names P51 for P15 and P42 for P24:
//   P15  = 30 P(k) int int F_5(k, q1, -q1, q2, -q2) P(q1) P(q2)
//   P33a = 9 P(k) [int F_3(k, q, -q) P(q)]^2
//   P24  = 24 int int F_2(q1, k - q1) F_4(q1, k - q1, q2, -q2)
//          P(q1) P(|k - q1|) P(q2)
//   P33b = 6 int int F_3(q1, q2, k - q1 - q2)^2 P(q1) P(q2) P(|k - q1 - q2|)
// Below a and b are the loop momenta in units of k, with |a| = r1 <= r2 =
// |b|. The arguments A, B and C are the dot products k.a, k.b and a.b. They
// are not the A and B of the recursion in the file header.
//
// The volume. The volume of a sample (place_two_loops of batch.c) has the
// factor 0.5/(4 pi^4) (source/README.md, section The two-loop samples):
//   - 1/(4 pi^4) = 16 pi^2/(2 pi)^6 is the measure of the angles for one
//     unit of volume of the variables x_2, x_3, x_4 of the unit cube
//     (equation (28) of source/README.md). 16 pi^2 is 2 pi for the angle of
//     a around k, 2 from mu2 = 2 x_3 - 1, pi from phi = pi x_4, and 2 x 2
//     because mu1 = x_2 covers only [0, 1] and phi only [0, pi]. mu1 and
//     mu2 are the cosines of a and b with k, and phi is the angle between
//     the planes (k, a) and (k, b).
//   - These half ranges cover all directions: the sum over the entries of
//     a sample does not change with the sign of phi, or with the signs of
//     mu1 and mu2 together.
//   - ln r of both momenta runs over the whole range, and the code sorts
//     the two, so every pair of lengths comes twice. With the 0.5, the sum
//     counts the half |a| <= |b| once.
//
// The factors of the kernels. On the half, every kernel carries twice the
// factor that it has on all momenta. The 0.5 and this 2 cancel, so the sum
// is the integral over all momenta (source/README.md, section The two-loop
// samples, Table 2):
//   - closed = 60 F_5 + 18 F_3 F_3: twice the 30 of P15 and the 9 of P33a.
//   - P42: 24 F_2 F_4 in each of 4 entries. The loop momentum of the open
//     pair is a, -a, b or -b, and the other loop momentum gives the closed
//     pair. On all momenta each entry is the same integral, after a change
//     of sign or an exchange of a and b, so the entries give 4 x 24 = 96.
//     This is twice 24 x 2 = 48, the factor of P24 on the region
//     |k - open| > |open| of entry_P42.
//   - P33b: 9 F_3^2 in each of 4 entries, the signs of a and b: 4 x 9 = 36.
//     This is twice 6 x 3 = 18, the factor of P33b on the region where the
//     open momentum s is the longest of the three momenta (entry_P33).
//
// The four stages below: 1. the 13 lengths, 2. the legs and the groups of
// three, 3. F_5 and the closed terms, 4. the entries of the open terms.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   r1 - |a|, the shorter loop momentum
//   r2 - |b|, the longer one
//   A  - k.a = r1 mu1, with mu1 the cosine of a with k
//   B  - k.b = r2 mu2
//   C  - a.b
//
// Returns:
//   the factors, and the logarithms of the open momenta
// ---------------------------------------------------------------------------
KERNEL SPT(two_loops) SPT(kernels_two_loops)(
    const REAL r1,  // the shorter loop momentum
    const REAL r2,  // the longer one
    const REAL A,   // k.a
    const REAL B,   // k.b
    const REAL C    // a.b
  )
{
  const REAL two = RC(2.0);
  SPT(two_loops) out;

  // --- 1. THE LENGTHS ---
  // Every group below has one of 13 momenta: k, a, b, and the 10 sums
  // k +- a, k +- b, a +- b and k +- a +- b. Their squared lengths follow from
  // A, B and C, such as |k - a|^2 = 1 + r1^2 - 2A and
  // |k + a - b|^2 = 1 + r1^2 + r2^2 + 2(A - B - C). The names of the last
  // four give the signs of a and b in this order: plus_minus is k + a - b.
  //
  // Single momenta and lengths. k, a and b serve as single momenta
  // (F = G = 1). The 10 sums serve only as lengths: the stages 2 to 4 pass
  // them to make_leg, triple, quadruple and the entries, which return new
  // groups with the kernels.
  const SPT(group) k = SPT(length)(RC(1.0));
  const SPT(group) a = SPT(length)(r1*r1);
  const SPT(group) b = SPT(length)(r2*r2);
  const REAL k_a     = k.norm2 + a.norm2;  // 1 + r1^2
  const REAL k_b     = k.norm2 + b.norm2;  // 1 + r2^2
  const REAL a_b     = a.norm2 + b.norm2;  // r1^2 + r2^2
  const REAL all     = k_a + b.norm2;      // 1 + r1^2 + r2^2
  const SPT(group) k_plus_a    = SPT(length)(k_a + two*A);
  const SPT(group) k_minus_a   = SPT(length)(k_a - two*A);
  const SPT(group) k_plus_b    = SPT(length)(k_b + two*B);
  const SPT(group) k_minus_b   = SPT(length)(k_b - two*B);
  const SPT(group) a_plus_b    = SPT(length)(a_b + two*C);
  const SPT(group) a_minus_b   = SPT(length)(a_b - two*C);
  const SPT(group) plus_plus   = SPT(length)(MADD(two, A + B + C, all));
  const SPT(group) plus_minus  = SPT(length)(MADD(two, A - B - C, all));
  const SPT(group) minus_plus  = SPT(length)(MADD(two, -A + B - C, all));
  const SPT(group) minus_minus = SPT(length)(MADD(two, -A - B + C, all));

  // --- 2. GROUPS OF TWO AND THREE ---
  // The legs, each with F_2 of both signs and the closed F_3:
  //   k_1      k with the pair a, -a: F_2(k, +-a) and F_3(k, a, -a)
  //   k_2      k with the pair b, -b
  //   a_2      a with the pair b, -b
  //   b_1      b with the pair a, -a. Its groups b + a and b - a are those of
  //            a_2, because F_2(b, a) = F_2(a, b) and F_2(b, -a) =
  //            F_2(a, -b), so only F_3(b, a, -a) is computed for it.
  //   minus_a  -a with the pair b, -b (opposite of a_2)
  //   minus_b  -b with the pair a, -a (opposite of b_1)
  // The groups of three: pp = F_3(k, a, b), pm = F_3(k, a, -b),
  // mp = F_3(k, -a, b) and mm = F_3(k, -a, -b). Stage 3 builds F_5 from
  // these legs and groups, and stage 4 the open entries.
  const SPT(leg) k_1 = SPT(make_leg)(k, a, A, k_plus_a, k_minus_a);
  const SPT(leg) k_2 = SPT(make_leg)(k, b, B, k_plus_b, k_minus_b);
  const SPT(leg) a_2 = SPT(make_leg)(a, b, C, a_plus_b, a_minus_b);
  SPT(leg) b_1 = a_2;  // b with the pair a, -a
  b_1.self     = b;
  b_1.closed   = SPT(closed_triple)(b, a, C, a_2.plus, a_2.minus);
  const SPT(leg) minus_a = SPT(opposite)(a_2);
  const SPT(leg) minus_b = SPT(opposite)(b_1);

  const SPT(group) pp = SPT(triple)(plus_plus, k, a, b,  A,  B,  C,
    k_1.plus, k_2.plus, a_2.plus);
  const SPT(group) pm = SPT(triple)(plus_minus, k, a, b,  A, -B, -C,
    k_1.plus, k_2.minus, a_2.minus);
  const SPT(group) mp = SPT(triple)(minus_plus, k, a, b, -A,  B, -C,
    k_1.minus, k_2.plus, a_2.minus);
  const SPT(group) mm = SPT(triple)(minus_minus, k, a, b, -A, -B,  C,
    k_1.minus, k_2.minus, a_2.plus);

  // --- 3. P51 AND P33a ---
  // F_5(k, a, -a, b, -b): the groups of four are k + a, k - a, k + b and
  // k - b, each with the other closed pair: p1 = F_4(k, a, b, -b),
  // m1 = F_4(k, -a, b, -b), p2 = F_4(k, b, a, -a) and m2 = F_4(k, -b, a, -a).
  // Each is made from the legs of k and of +-a (or +-b).
  //
  // The splits of F_5. Three of its 15 splits have a group of momentum 0,
  // {k}{a, -a, b, -b}, {a, -a}{k, b, -b} and {b, -b}{k, a, -a}, and add
  // nothing. The other twelve, with the groups that the code passes:
  //
  //   split                groups                 dot product
  //   {a}{k, -a, b, -b}    a, m1                  A - a^2
  //   {-a}{k, a, b, -b}    a, p1                  -A - a^2
  //   {b}{k, a, -a, -b}    b, m2                  B - b^2
  //   {-b}{k, a, -a, b}    b, p2                  -B - b^2
  //   {k, a}{-a, b, -b}    k_1.plus, a_2.closed   -A - a^2
  //   {k, -a}{a, b, -b}    k_1.minus, a_2.closed  A - a^2
  //   {k, b}{-b, a, -a}    k_2.plus, b_1.closed   -B - b^2
  //   {k, -b}{b, a, -a}    k_2.minus, b_1.closed  B - b^2
  //   {a, b}{k, -a, -b}    a_2.plus, mm           A + B - |a + b|^2
  //   {-a, -b}{k, a, b}    a_2.plus, pp           -A - B - |a + b|^2
  //   {a, -b}{k, -a, b}    a_2.minus, mp          A - B - |a - b|^2
  //   {-a, b}{k, a, -b}    a_2.minus, pm          -A + B - |a - b|^2
  //
  // The first four are splits (1,4) with w = 1, the others splits (2,3)
  // with w = 1/2. The groups of -a and -b have the kernels of a and b,
  // because the kernels do not change if all their legs change sign.
  const SPT(group) p1 = SPT(quadruple)(k_plus_a, k_2, a_2, A, b, pp, pm);
  const SPT(group) m1 = SPT(quadruple)(k_minus_a, k_2, minus_a, -A, b, mp, mm);
  const SPT(group) p2 = SPT(quadruple)(k_plus_b, k_1, b_1, B, a, pp, mp);
  const SPT(group) m2 = SPT(quadruple)(k_minus_b, k_1, minus_b, -B, a, pm, mm);
  const REAL w = RC(0.5);  // of the splits (2,3) over that of (1,4)
  SPT(split_sum) splits = SPT(no_splits)();
  SPT(add_single)(&splits, a, m1,  A - a.norm2);
  SPT(add_single)(&splits, a, p1, -A - a.norm2);
  SPT(add_single)(&splits, b, m2,  B - b.norm2);
  SPT(add_single)(&splits, b, p2, -B - b.norm2);
  SPT(add_split)(&splits, w, k_1.plus,  a_2.closed, -A - a.norm2);
  SPT(add_split)(&splits, w, k_1.minus, a_2.closed,  A - a.norm2);
  SPT(add_split)(&splits, w, k_2.plus,  b_1.closed, -B - b.norm2);
  SPT(add_split)(&splits, w, k_2.minus, b_1.closed,  B - b.norm2);
  SPT(add_split)(&splits, w, a_2.plus,  mm,  A + B - a_plus_b.norm2);
  SPT(add_split)(&splits, w, a_2.plus,  pp, -A - B - a_plus_b.norm2);
  SPT(add_split)(&splits, w, a_2.minus, mp,  A - B - a_minus_b.norm2);
  SPT(add_split)(&splits, w, a_2.minus, pm, -A + B - a_minus_b.norm2);
  // The factors of order 5, as in finish_order4: n = 5 gives
  // 1/(5 x 13 x 4) = 1/260 and 2n + 1 = 11. The group k never counts
  // as zero, so set_kernels is not needed, and G_5 is not either. The
  // closed factor is 60 F_5 + 18 F_3(k, a, -a) F_3(k, b, -b), twice the 30
  // and 9 of the terms (see the volume above).
  const REAL F5 = MADD(RC(11.0/260.0), splits.alpha,
                       RC(2.0/260.0)*(k.norm2*splits.beta));
  out.closed = MADD(RC(60.0), F5, RC(18.0)*k_1.closed.f*k_2.closed.f);

  // --- 4. P42 AND P33b ---
  // The four entries of each term: P42 takes a, -a, b or -b as the loop
  // momentum of the open pair, and P33b takes the four signs of a and b.
  //
  // P42. Entry e has o, the loop momentum of the open pair, s = k - o, and
  // the closed pair of the other loop momentum:
  //   e = 0: o = a, s = k - a, pair b     e = 1: o = -a, s = k + a, pair b
  //   e = 2: o = b, s = k - b, pair a     e = 3: o = -b, s = k + b, pair a
  //
  // P33b. Entry e has the signs (+a, +b), (-a, +b), (+a, -b) and (-a, -b),
  // with the open momentum s = k - a - b, k + a - b, k - a + b and
  // k + a + b.
  //
  // Each call writes the factor and ln s of one entry: out.P42[e] and
  // out.ln_P42[e], or out.P33[e] and out.ln_P33[e].
  SPT(entry_P42)(k, a_2, b, A, B, k_minus_a, minus_plus, minus_minus,
    k_plus_b, k_minus_b, &out.P42[0], &out.ln_P42[0]);
  SPT(entry_P42)(k, minus_a, b, -A, B, k_plus_a, plus_plus, plus_minus,
    k_plus_b, k_minus_b, &out.P42[1], &out.ln_P42[1]);
  SPT(entry_P42)(k, b_1, a, B, A, k_minus_b, plus_minus, minus_minus,
    k_plus_a, k_minus_a, &out.P42[2], &out.ln_P42[2]);
  SPT(entry_P42)(k, minus_b, a, -B, A, k_plus_b, plus_plus, minus_plus,
    k_plus_a, k_minus_a, &out.P42[3], &out.ln_P42[3]);

  SPT(entry_P33)(k, a, b,  A,  B,  C, a_2.plus, minus_minus,
    k_minus_a, k_minus_b, &out.P33[0], &out.ln_P33[0]);
  SPT(entry_P33)(k, a, b, -A,  B, -C, a_2.minus, plus_minus,
    k_plus_a, k_minus_b, &out.P33[1], &out.ln_P33[1]);
  SPT(entry_P33)(k, a, b,  A, -B, -C, a_2.minus, minus_plus,
    k_minus_a, k_plus_b, &out.P33[2], &out.ln_P33[2]);
  SPT(entry_P33)(k, a, b, -A, -B,  C, a_2.plus, plus_plus,
    k_plus_a, k_plus_b, &out.P33[3], &out.ln_P33[3]);
  return out;
}

// --- 3. INTEGRAND OF THE ONE-LOOP BISPECTRUM ---
// The bispectrum has one loop momentum q, and the momenta are not in units
// of k (Units in the file header). The sides have k1 + k2 + k3 = 0, with k1
// along z and k2 in the xz plane (cudeft_make_triangle in structs.c).
//
// q and -q. add_bispectrum of batch.c evaluates the closed terms once at q,
// and the open terms at q and at -q (opposite_point). Its volume covers the
// directions of q with mu in [0, 1] and phi in [0, pi], a quarter of the
// sphere: mu is the cosine of q with k1, and phi its angle around k1 from
// the plane of the triangle.
//
// The pair q, -q and the reflection through the plane of the triangle,
// which changes no dot product, complete the sphere. The closed terms do not
// change under q -> -q, so the code evaluates them once with twice their
// factors (bispectrum_closed).

// The sides of one triangle and the spectra at them, the same for every
// sample of the triangle (from a cudeft_triangle of structs.h). The lengths
// are in the unit of the caller (Units in the file header), and the spectra
// in the unit of P of the caller: (Mpc/h)^3 on the processor.
typedef struct
{
  REAL k1_2;   // k1^2, the squared side 1
  REAL k2_2;   // k2^2
  REAL k3_2;   // k3^2
  REAL k1dk2;  // k1.k2
  REAL k1dk3;  // k1.k3
  REAL k2dk3;  // k2.k3
  REAL P1;     // P(k1)
  REAL P2;     // P(k2)
  REAL P3;     // P(k3)
  REAL P1P2;   // P(k1) P(k2)
  REAL P1P3;   // P(k1) P(k3)
  REAL P2P3;   // P(k2) P(k3)
  // B321b: c_i = 12 x the sum over j != i of F_2(k_i, k_j) P(k_i) P(k_j)
  REAL c1;     // factor of F_3(k1, q, -q), see cudeft_make_triangle
  REAL c2;     // factor of F_3(k2, q, -q)
  REAL c3;     // factor of F_3(k3, q, -q)
} SPT(sides);

// The loop momentum q of one sample, with the sums of q and the sides.
// The arrays hold the sides 1, 2, 3 at the indices 0, 1, 2.
typedef struct
{
  REAL q2;          // squared loop momentum q
  REAL dot[3];      // k_i.q
  REAL minus2[3];   // |k_i - q|^2
  REAL plus2[3];    // |k_i + q|^2
  REAL P_minus[3];  // P(|k_i - q|)
  REAL P_plus[3];   // P(|k_i + q|)
} SPT(loop_point);

// ---------------------------------------------------------------------------
// The closed terms of the one-loop bispectrum at one loop momentum q, B321b
// and B411, with their factors
//
// The pair q, -q closes on one side (B321b) or on two sides (B411). The sum
// of two sides is minus the third one.
//
// The terms (source/README.md, section The bispectrum):
//   B321b = 6 F_2(k1, k2) P1 P2 int F_3(k1, q, -q) P(q) + 5 perms
//   B411  = 12 P1 P2 int F_4(k1, k2, q, -q) P(q) + 2 perms
// source/README.md writes the equal kernel F_4(q, -q, -k1, -k2): a kernel
// does not change if all its legs change sign, or if its legs change order.
// The perms ("permutations") are the other assignments of the three sides
// k1, k2 and k3 to the places of the formula. The perms of B321b with the
// same side in F_3 share it: c_i F_3(k_i, q, -q) (SPT(sides)).
//
// The factors 12 and 24. These terms do not change under q -> -q, and the
// code evaluates them only at q, not at -q (the paragraph "q and -q" under
// the banner of the bispectrum above). So they carry twice the factors of
// the terms: 12 in c_i (twice 6) and 24 here (twice 12).
//
// The groups. The legs of the sides have the pair q, -q. F_4(k2, k3, q, -q)
// has the momentum k2 + k3 = -k1, of length k1, and its groups of three
// k2 + k3 + q = q - k1 and k2 + k3 - q = -(k1 + q) have the lengths
// |k1 - q| and |k1 + q|. The same holds for the other two sides.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   t - the sides of the triangle
//   x - the loop point q
//
// Returns:
//   the sum of the closed terms at q, without P(q)
// ---------------------------------------------------------------------------
KERNEL REAL SPT(bispectrum_closed)(
    const SPT(sides)* t,                       // the sides of the triangle
    const SPT(loop_point)* x                   // the loop point q
  )
{
  const SPT(group) q  = SPT(length)(x->q2);
  const SPT(group) s1 = SPT(length)(t->k1_2);  // the sides as single momenta
  const SPT(group) s2 = SPT(length)(t->k2_2);
  const SPT(group) s3 = SPT(length)(t->k3_2);
  const SPT(group) minus1 = SPT(length)(x->minus2[0]);  // |k1 - q|^2
  const SPT(group) minus2 = SPT(length)(x->minus2[1]);
  const SPT(group) minus3 = SPT(length)(x->minus2[2]);
  const SPT(group) plus1  = SPT(length)(x->plus2[0]);   // |k1 + q|^2
  const SPT(group) plus2  = SPT(length)(x->plus2[1]);
  const SPT(group) plus3  = SPT(length)(x->plus2[2]);
  const SPT(leg) k1 = SPT(make_leg)(s1, q, x->dot[0], plus1, minus1);
  const SPT(leg) k2 = SPT(make_leg)(s2, q, x->dot[1], plus2, minus2);
  const SPT(leg) k3 = SPT(make_leg)(s3, q, x->dot[2], plus3, minus3);

  REAL F4_23;  // F_4(k2, k3, q, -q)
  REAL F4_13;
  REAL F4_12;
  (void) SPT(F2_F4)(s1, k2, k3, t->k2dk3, q, minus1, plus1, &F4_23);
  (void) SPT(F2_F4)(s2, k1, k3, t->k1dk3, q, minus2, plus2, &F4_13);
  (void) SPT(F2_F4)(s3, k1, k2, t->k1dk2, q, minus3, plus3, &F4_12);
  const REAL B321 = MADD(t->c1, k1.closed.f,
                         MADD(t->c2, k2.closed.f, t->c3*k3.closed.f));
  const REAL F4   = MADD(t->P2P3, F4_23, MADD(t->P1P3, F4_13, t->P1P2*F4_12));
  return MADD(RC(24.0), F4, B321);
}

// ---------------------------------------------------------------------------
// The two terms of B321a with the open side k_i, at one loop momentum q:
//
//   12 F_2(q, k_i - q) P(|k_i - q|) [F_3(k_j, q, k_i - q) P_j
//                                     + F_3(k_l, q, k_i - q) P_l]
//
// where |k_i - q| > q, and 0 elsewhere. The caller multiplies by P(q).
//
// The term. B321a = 6 P_j int F_3(k_j, q, k_i - q) F_2(q, k_i - q) P(q)
// P(|k_i - q|) + 5 perms: i is the side of F_2, j the side of the linear
// spectrum, l the third side. source/README.md (section The bispectrum)
// writes the equal kernel F_3(-k_j, -q, q - k_i). bispectrum_open calls this
// function with i = 2, 3 and 1, and each call has both choices of j, so the
// calls cover the 6 perms.
//
// The factor 12. The integrand does not change under q -> k_i - q. So the
// code keeps the region where the open momentum k_i - q is the longer one,
// and doubles the factor 6. As at one loop, the region keeps the short
// momentum a loop momentum, so that the infrared parts cancel inside a
// sample (kernels_one_loop).
//
// The groups. F_3(k_j, q, k_i - q) has the momentum k_j + k_i = -k_l, of
// length k_l. Its groups of two are k_j + q, k_j + k_i - q = -(k_l + q) and
// q + (k_i - q) = k_i, the last one F_2(q, k_i - q) itself (both).
// F_3(k_l, q, k_i - q) is the same with j and l exchanged.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   q       - the loop momentum, as a single group
//   ki      - the open side k_i
//   kj      - the side k_j
//   kl      - the side k_l
//   qi      - q.k_i
//   qj      - q.k_j
//   ql      - q.k_l
//   ij      - k_i.k_j
//   il      - k_i.k_l
//   i_minus - the length of k_i - q
//   j_plus  - the length of k_j + q
//   l_plus  - the length of k_l + q
//   P_i     - P(|k_i - q|)
//   P_j     - P(k_j)
//   P_l     - P(k_l)
//
// Returns:
//   the two terms at q, without P(q)
// ---------------------------------------------------------------------------
KERNEL REAL SPT(open_side)(
    const SPT(group) q,        // the loop momentum
    const SPT(group) ki,       // the open side k_i
    const SPT(group) kj,       // the side k_j
    const SPT(group) kl,       // the side k_l
    const REAL qi,             // q.k_i
    const REAL qj,             // q.k_j
    const REAL ql,             // q.k_l
    const REAL ij,             // k_i.k_j
    const REAL il,             // k_i.k_l
    const SPT(group) i_minus,  // length of k_i - q
    const SPT(group) j_plus,   // length of k_j + q
    const SPT(group) l_plus,   // length of k_l + q
    const REAL P_i,            // P(|k_i - q|)
    const REAL P_j,            // P(k_j)
    const REAL P_l             // P(k_l)
  )
{
  const REAL qs = qi - q.norm2;                       // q.(k_i - q)
  const SPT(group) both = SPT(pair)(ki, q, i_minus, qs);  // F_2(q, k_i - q)
  const REAL F3_j = SPT(triple)(kl, kj, q, i_minus, qj, ij - qj, qs,
    SPT(pair)(j_plus, kj, q, qj), SPT(pair)(l_plus, kj, i_minus, ij - qj),
    both).f;
  const REAL F3_l = SPT(triple)(kj, kl, q, i_minus, ql, il - ql, qs,
    SPT(pair)(l_plus, kl, q, ql), SPT(pair)(j_plus, kl, i_minus, il - ql),
    both).f;
  return IF_LARGER(i_minus.norm2, q.norm2,
                   RC(12.0)*both.f*P_i*MADD(F3_j, P_j, F3_l*P_l),
                   RC(0.0));
}

// ---------------------------------------------------------------------------
// The open terms of the one-loop bispectrum at one loop momentum q, B321a
// and B222, with their factors, for one sign of q. add_bispectrum of batch.c
// calls this function at q and at -q.
//
// B321a. Three calls of open_side, with the open sides k2, k3 and k1.
//
// B222. The code writes it with the momenta q, k3 - q and k2 + q:
//
//   B222 = 8 int F_2(k3 - q, q) F_2(k2 + q, -q) F_2(k3 - q, k2 + q)
//          P(q) P(|k3 - q|) P(|k2 + q|).
//
// This is the B222 of source/README.md, section The bispectrum, with k1 and
// k3 exchanged and q -> -q, which gives the same integral (section The
// images of B222 derives this form). B222 is one term, without perms: the
// pair q, -q of the caller is in its volume (the paragraph "q and -q" under
// the banner of the bispectrum above), so 8 is the whole factor.
//
// Three images. An image is the same integrand after a change of the loop
// momentum (source/README.md, section The images of B222). Take a point q
// of the integral above. The order of its three lengths q, |k3 - q| and
// |k2 + q| decides which image adds it:
//   - q the shortest, or q the longest (four of the six orders): the form
//     above itself, image a, at the sample q (mask region_a);
//   - |k3 - q| < q < |k2 + q|: image b, at the sample q' = k3 - q, the
//     shortest. The three lengths are then q', |k3 - q'| and |k1 + q'|, in
//     the order q' < |k3 - q'| < |k1 + q'|. So at a sample q, image b counts
//     where q < |k3 - q| < |k1 + q| (mask region_b);
//   - |k2 + q| < q < |k3 - q|: image c, at the sample q' = -(k2 + q), with
//     the lengths in the order q' < |k2 + q'| < |k1 - q'|. At a sample q,
//     image c counts where q < |k2 + q| < |k1 - q| (mask region_c).
// Each of the six orders goes to exactly one image, so the three images
// together give the whole integral. At a sample q, image b evaluates the
// form above at the point k3 - q, and image c at the point -(k2 + q).
//
// Which momentum is the shortest. In the images b and c, and in image a
// with q the shortest, the shortest of the three momenta is q, the
// variable of the samples. In image a with q the longest, the shortest
// momentum is k3 - q or k2 + q: an open momentum, not the variable of the
// samples. So the variable of the samples is the shortest momentum in four
// of the six orders (source/README.md, section Open momenta and their
// regions).
//
// This brings every infrared part of B222 to small q only for a triangle
// whose side k1 is the longest. For the other triangles one or two parts
// stay at an open momentum of image a and cancel only on average; the
// value is still unbiased (source/README.md, section The images of B222).
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   t - the sides of the triangle
//   x - the loop point q (or -q)
//
// Returns:
//   the sum of the open terms at this point, without P(q)
// ---------------------------------------------------------------------------
KERNEL REAL SPT(bispectrum_open)(
    const SPT(sides)* t,         // the sides of the triangle
    const SPT(loop_point)* x     // the loop point q
  )
{
  const REAL q2 = x->q2;
  const REAL d1 = x->dot[0];     // k1.q
  const REAL d2 = x->dot[1];     // k2.q
  const REAL d3 = x->dot[2];     // k3.q
  const REAL m1 = x->minus2[0];  // |k1 - q|^2
  const REAL m3 = x->minus2[2];  // |k3 - q|^2
  const REAL p1 = x->plus2[0];   // |k1 + q|^2
  const REAL p2 = x->plus2[1];   // |k2 + q|^2
  const SPT(group) q  = SPT(length)(q2);
  const SPT(group) k1 = SPT(length)(t->k1_2);
  const SPT(group) k2 = SPT(length)(t->k2_2);
  const SPT(group) k3 = SPT(length)(t->k3_2);
  const SPT(group) minus1 = SPT(length)(m1);
  const SPT(group) minus2 = SPT(length)(x->minus2[1]);
  const SPT(group) minus3 = SPT(length)(m3);
  const SPT(group) plus1  = SPT(length)(p1);
  const SPT(group) plus2  = SPT(length)(p2);
  const SPT(group) plus3  = SPT(length)(x->plus2[2]);

  REAL total = SPT(open_side)(q, k2, k3, k1, d2, d3, d1, t->k2dk3, t->k1dk2,
                              minus2, plus3, plus1, x->P_minus[1], t->P3,
                              t->P1);
  total += SPT(open_side)(q, k3, k2, k1, d3, d2, d1, t->k2dk3, t->k1dk3,
                          minus3, plus2, plus1, x->P_minus[2], t->P2, t->P1);
  total += SPT(open_side)(q, k1, k3, k2, d1, d3, d2, t->k1dk3, t->k1dk2,
                          minus1, plus3, plus2, x->P_minus[0], t->P3, t->P2);

  // B222: the masks of the three images (see the header), from strict
  // comparisons of squared lengths:
  //   region_a = m3_q p2_q + q_both. m3_q p2_q = 1 where q is the shortest
  //              of q, |k3 - q| and |k2 + q|, and q_both = 1 where q is the
  //              longest. The two never hold together: region_a is 0 or 1;
  //   region_b = 1 where q < |k3 - q| < |k1 + q|;
  //   region_c = 1 where q < |k2 + q| < |k1 - q|.
  // Each mask belongs to its own image, so one sample can add two or three
  // images.
  const REAL one    = RC(1.0);
  const REAL zero   = RC(0.0);
  const REAL m3_q   = IF_LARGER(m3, q2, one, zero);  // 1 where |k3 - q| > q
  const REAL p2_q   = IF_LARGER(p2, q2, one, zero);  // 1 where |k2 + q| > q
  const REAL q_both = IF_LARGER(q2, m3, IF_LARGER(q2, p2, one, zero), zero);
  const REAL region_a = m3_q*p2_q + q_both;
  const REAL region_b = m3_q*IF_LARGER(p1, m3, one, zero);
  const REAL region_c = p2_q*IF_LARGER(m1, p2, one, zero);

  // The kernels of the images: image a has F2_m3 F2_p2 F2_a, image b
  // F2_m3 F2_b F2_p1 and image c F2_c F2_p2 F2_m1, with
  // F2_a = F_2(k3 - q, k2 + q) (momentum -k1), F2_b = F_2(k1 + q, k3 - q)
  // (momentum -k2) and F2_c = F_2(k1 - q, k2 + q) (momentum -k3). The first
  // argument of pair is the length of the sum of the two momenta: for F2_a,
  // |k3 - q + k2 + q| = |-k1| = k1.
  const REAL F2_m3 = SPT(pair)(k3, minus3, q, d3 - q2).f;  // F_2(k3 - q, q)
  const REAL F2_p2 = SPT(pair)(k2, plus2, q, -d2 - q2).f;  // F_2(k2 + q, -q)
  const REAL F2_p1 = SPT(pair)(k1, plus1, q, -d1 - q2).f;  // F_2(k1 + q, -q)
  const REAL F2_m1 = SPT(pair)(k1, minus1, q, d1 - q2).f;  // F_2(k1 - q, q)
  const REAL F2_a  = SPT(pair)(k1, minus3, plus2, t->k2dk3 + d3 - d2 - q2).f;
  const REAL F2_b  = SPT(pair)(k2, plus1, minus3, t->k1dk3 - d1 + d3 - q2).f;
  const REAL F2_c  = SPT(pair)(k3, minus1, plus2, t->k1dk2 + d1 - d2 - q2).f;

  // a, b, c: the last kernel of each image, times its two open spectra. The
  // factor 8 of B222 comes at the end.
  const REAL a = F2_a*x->P_minus[2]*x->P_plus[1];
  const REAL b = F2_b*x->P_minus[2]*x->P_plus[0];
  const REAL c = F2_c*x->P_minus[0]*x->P_plus[1];
  const REAL B222 = MADD(region_a*F2_m3*F2_p2, a,
                         MADD(region_b*F2_m3*F2_p1, b, region_c*F2_p2*F2_m1*c));
  return MADD(RC(8.0), B222, total);
}

// ---------------------------------------------------------------------------
// The loop point of -q from the loop point of q
//
// The dot products change sign, and k_i - q and k_i + q exchange their
// roles, with their spectra. The function evaluates no spectrum: it swaps
// the two that x holds.
//
// Side effects: none. Thread safety: any number of threads may call it.
//
// Parameters:
//   x - the loop point of q
//
// Returns:
//   the loop point of -q
// ---------------------------------------------------------------------------
KERNEL SPT(loop_point) SPT(opposite_point)(const SPT(loop_point)* x)  // q
{
  SPT(loop_point) y;
  y.q2 = x->q2;
  // One iteration: the side i + 1 (index i), with -q in place of q
  for (int i = 0; i < 3; i++) {
    y.dot[i]     = -x->dot[i];
    y.minus2[i]  = x->plus2[i];
    y.plus2[i]   = x->minus2[i];
    y.P_minus[i] = x->P_plus[i];
    y.P_plus[i]  = x->P_minus[i];
  }
  return y;
}
