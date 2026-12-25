// ---------------------------------------------------------------------------
// spt_kernels.h: the kernels F_n and G_n of the loop integrals, for C and CUDA
//
// The file is included once for each type of number. Before that, define
//
//   REAL                    double, float, or a vector of them
//   SPT(x)                  the name of x for this type
//   RC(x)                   the constant x as a REAL
//   IF_LARGER(a, b, x, y)   x where a > b, else y
//   LOG(x)                  the logarithm
//   KERNEL                  the storage class of a function
//
// A group is the sum of some momenta: its squared length and its symmetrized
// kernels F and G. A group of n momenta is a sum over its splits {a}{b} in two
// groups (source/README.md):
//
//   F_n = 1/((2n+3)(n-1)) sum_splits w [(2n+1) A + 2 B]
//   G_n = 1/((2n+3)(n-1)) sum_splits w [3 A + 2n B]
//   A   = (G_a F_b (1 + a.b/a^2) + F_a G_b (1 + a.b/b^2))/2
//   B   = G_a G_b (a.b) |a+b|^2/(2 a^2 b^2)
//
// with w = 2 m! (n-m)!/n! for groups of m and n - m momenta. add_split sums A
// and B without the factors that all splits share, and finish_order_n puts
// them in.
//
// Many groups share their squared length: k - r1 is the sum of r2 and
// k - r1 - r2, and also the leg of P42. A length is therefore computed once,
// by SPT(length), and handed to every group that has it (the argument sum).
//
// There is no if: the lanes of a vector take different branches, so every
// branch is computed and IF_LARGER chooses. A length below SPT_MIN_NORM2 has
// the inverse 0, and its groups have F = G = 0, so their splits add nothing.
// ---------------------------------------------------------------------------

#ifndef SPT_MIN_NORM2
#define SPT_MIN_NORM2 1.0e-12  // smaller squared lengths count as zero
#endif

typedef struct
{
  REAL norm2;    // squared length of the sum of the momenta
  REAL inverse;  // 1/norm2
  REAL f;        // F_n
  REAL g;        // G_n
} SPT(group);

typedef struct
{
  REAL alpha;    // sum of w (G_a F_b (1 + a.b/a^2) + F_a G_b (1 + a.b/b^2))
  REAL beta;     // sum of w G_a G_b (a.b)/(a^2 b^2)
} SPT(split_sum);

typedef struct
{
  SPT(group) self;    // a momentum a
  REAL dot;           // a.p
  SPT(group) plus;    // a + p
  SPT(group) minus;   // a - p
  SPT(group) closed;  // a, p, -p
} SPT(leg);

// --- 1. GROUPS OF MOMENTA ---

// The squared length of a sum, and the group of a single momentum: F_1 = G_1
// = 1
KERNEL SPT(group) SPT(length)(const REAL norm2)
{
  const REAL least = RC(SPT_MIN_NORM2);
  const REAL one   = RC(1.0);
  const REAL keep  = IF_LARGER(norm2, least, one, RC(0.0));
  SPT(group) a;
  a.norm2   = norm2;
  a.inverse = keep/IF_LARGER(norm2, least, norm2, one);
  a.f       = keep;
  a.g       = keep;
  return a;
}

KERNEL SPT(group) SPT(set_kernels)(
    const SPT(group) sum,  // the length of the group
    const REAL f,
    const REAL g
  )
{
  SPT(group) a = sum;
  a.f = IF_LARGER(sum.inverse, RC(0.0), f, RC(0.0));
  a.g = IF_LARGER(sum.inverse, RC(0.0), g, RC(0.0));
  return a;
}

KERNEL void SPT(add_split)(
    SPT(split_sum)* splits,
    const REAL w,
    const SPT(group) a,
    const SPT(group) b,
    const REAL dot       // a.b
  )
{
  const REAL a_term = a.g*b.f*(RC(1.0) + dot*a.inverse);
  const REAL b_term = a.f*b.g*(RC(1.0) + dot*b.inverse);
  splits->alpha += w*(a_term + b_term);
  splits->beta  += w*(a.g*b.g*(dot*(a.inverse*b.inverse)));
}

// The split of a single momentum a, F_a = G_a = 1, with w = 1
KERNEL void SPT(add_single)(
    SPT(split_sum)* splits,
    const SPT(group) a,
    const SPT(group) b,
    const REAL dot       // a.b
  )
{
  const REAL one = RC(1.0);
  splits->alpha += b.f*(one + dot*a.inverse) + b.g*(one + dot*b.inverse);
  splits->beta  += b.g*(dot*(a.inverse*b.inverse));
}

KERNEL SPT(split_sum) SPT(no_splits)(void)
{
  SPT(split_sum) splits;
  splits.alpha = RC(0.0);
  splits.beta  = RC(0.0);
  return splits;
}

// The factors that the splits of order n share: 1/((2n+3)(n-1)), the 1/2 of A
// and B, and w of the splits (1, n-1), which is 2/n
KERNEL SPT(group) SPT(finish_order3)(
    const SPT(group) sum,
    const SPT(split_sum) splits
  )
{
  const REAL beta = sum.norm2*splits.beta;
  return SPT(set_kernels)(sum,
    RC(7.0/54.0)*splits.alpha + RC(2.0/54.0)*beta,
    RC(3.0/54.0)*splits.alpha + RC(6.0/54.0)*beta);
}

KERNEL SPT(group) SPT(finish_order4)(
    const SPT(group) sum,
    const SPT(split_sum) splits
  )
{
  const REAL beta = sum.norm2*splits.beta;
  return SPT(set_kernels)(sum,
    RC(9.0/132.0)*splits.alpha + RC(2.0/132.0)*beta,
    RC(3.0/132.0)*splits.alpha + RC(8.0/132.0)*beta);
}

KERNEL SPT(group) SPT(pair)(
    const SPT(group) sum,  // length of a + b
    const SPT(group) a,    // single momenta
    const SPT(group) b,
    const REAL dot         // a.b
  )
{
  const REAL shift   = RC(0.5)*dot*(a.inverse + b.inverse);
  const REAL cosine2 = (dot*dot)*(a.inverse*b.inverse);
  const REAL both    = a.f*b.f;  // 0 if a or b counts as zero
  return SPT(set_kernels)(sum,
    both*(RC(5.0/7.0) + shift + RC(2.0/7.0)*cosine2),
    both*(RC(3.0/7.0) + shift + RC(4.0/7.0)*cosine2));
}

KERNEL SPT(group) SPT(triple)(
    const SPT(group) sum,  // length of a + b + c
    const SPT(group) a,    // single momenta
    const SPT(group) b,
    const SPT(group) c,
    const REAL ab,         // a.b
    const REAL ac,
    const REAL bc,
    const SPT(group) sum_ab,
    const SPT(group) sum_ac,
    const SPT(group) sum_bc
  )
{
  SPT(split_sum) splits = SPT(no_splits)();
  SPT(add_single)(&splits, a, sum_bc, ab + ac);
  SPT(add_single)(&splits, b, sum_ac, ab + bc);
  SPT(add_single)(&splits, c, sum_ab, ac + bc);
  return SPT(finish_order3)(sum, splits);
}

// a, p, -p. The split {p, -p} gives zero.
KERNEL SPT(group) SPT(closed_triple)(
    const SPT(group) a,      // single momenta
    const SPT(group) p,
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

KERNEL SPT(leg) SPT(make_leg)(
    const SPT(group) self,
    const SPT(group) p,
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

KERNEL SPT(leg) SPT(opposite)(const SPT(leg) a)  // the leg of -a
{
  SPT(leg) b = a;
  b.dot   = -a.dot;
  b.plus  = a.minus;
  b.minus = a.plus;
  return b;
}

// a, b, p, -p
KERNEL SPT(group) SPT(quadruple)(
    const SPT(group) sum,    // length of a + b
    const SPT(leg) a,
    const SPT(leg) b,
    const REAL ab,           // a.b
    const SPT(group) p,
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

// F_2(a, b) F_4(a, b, p, -p)
KERNEL REAL SPT(F2_F4)(
    const SPT(group) sum,    // length of a + b
    const SPT(leg) a,
    const SPT(leg) b,
    const REAL ab,           // a.b
    const SPT(group) p,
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
// All momenta are in units of k. P(...) below is the linear spectrum.

typedef struct
{
  REAL closed;    // P13: factor of P(k) P(r)
  REAL minus;     // P22: factor of P(r) P(|k - r|), with the volume of its map
  REAL plus;      // P22: factor of P(r) P(|k + r|)
  REAL ln_minus;  // ln |k - r|
  REAL ln_plus;   // ln |k + r|
} SPT(one_loop);

typedef struct
{
  REAL closed;    // P51 and P33a: factor of P(k) P(r1) P(r2)
  REAL P42[4];    // factors of P(r1) P(r2) P(s), one for each momentum s:
                  // 0 outside the region of the entry
  REAL ln_P42[4]; // ln s
  REAL P33[4];    // factors of P(r1) P(r2) P(u), one for each momentum u
  REAL ln_P33[4]; // ln u
} SPT(two_loops);

// The branch k - r covers r.k from 0 to min(r, 1/2), where |k - r| > r: mu
// maps [0, 1] on it. quad replaces F_2^2 by F_2 and has no closed term.
KERNEL SPT(one_loop) SPT(kernels_one_loop)(
    const int is_quad,
    const REAL r,
    const REAL r2,
    const REAL mu  // cosine of the angle between r and k, 0 to 1
  )
{
  const REAL one      = RC(1.0);
  const REAL two      = RC(2.0);
  const SPT(group) k  = SPT(length)(one);
  const SPT(group) q  = SPT(length)(r2);
  SPT(one_loop) kernel;

  const REAL dot        = r*mu;
  const SPT(group) plus = SPT(length)(one + two*dot + r2);
  const REAL F2_plus    = SPT(pair)(k, plus, q, -dot - r2).f;
  kernel.ln_plus = RC(0.5)*LOG(plus.norm2);
  kernel.plus    = two*F2_plus;

  const REAL mu_max      = IF_LARGER(r, RC(0.5), RC(0.5)/r, one);
  const REAL dot_minus   = r*(mu*mu_max);
  const SPT(group) minus = SPT(length)((one - two*dot_minus) + r2);
  const REAL F2_minus    = SPT(pair)(k, minus, q, dot_minus - r2).f;
  kernel.ln_minus = RC(0.5)*LOG(minus.norm2);
  kernel.minus    = mu_max*(two*F2_minus);

  kernel.closed = RC(0.0);
  if (0 == is_quad) {
    const SPT(group) k_minus = SPT(length)(one - two*dot + r2);
    kernel.plus   = kernel.plus*F2_plus;
    kernel.minus  = kernel.minus*F2_minus;
    kernel.closed = RC(6.0)*SPT(make_leg)(k, q, dot, plus, k_minus).closed.f;
  }
  return kernel;
}

// One entry of P42: the open momentum s = k - a, where |s| > |a|, and the
// closed pair p, -p. The sum a + s is k.
KERNEL void SPT(entry_P42)(
    const SPT(group) k,
    const SPT(leg) a,          // a with p
    const SPT(group) p,
    const REAL k_dot_a,
    const REAL k_dot_p,
    const SPT(group) s,        // length of k - a
    const SPT(group) s_plus,   // length of k - a + p
    const SPT(group) s_minus,  // length of k - a - p
    const SPT(group) k_plus,   // length of k + p
    const SPT(group) k_minus,  // length of k - p
    REAL* kernel,              // output
    REAL* ln_s                 // output
  )
{
  const REAL a2      = a.self.norm2;
  const SPT(leg) b   = SPT(make_leg)(s, p, k_dot_p - a.dot, s_plus, s_minus);
  REAL F4;
  const REAL product = SPT(F2_F4)(k, a, b, k_dot_a - a2, p, k_plus, k_minus,
                                  &F4);
  *kernel = IF_LARGER(s.norm2, a2, RC(24.0)*product, RC(0.0));
  *ln_s   = RC(0.5)*LOG(IF_LARGER(s.norm2, a2, s.norm2, RC(1.0)));
}

// One entry of P33b: the open momentum u = k - a - b, where |u| > |b|, and b
// is the longer loop momentum
KERNEL void SPT(entry_P33)(
    const SPT(group) k,
    const SPT(group) a,
    const SPT(group) b,
    const REAL k_dot_a,
    const REAL k_dot_b,
    const REAL ab,             // a.b
    const SPT(group) sum_ab,   // a + b
    const SPT(group) u,        // length of k - a - b
    const SPT(group) k_a,      // length of k - a = b + u
    const SPT(group) k_b,      // length of k - b = a + u
    REAL* kernel,              // output
    REAL* ln_u                 // output
  )
{
  const REAL au = k_dot_a - a.norm2 - ab;
  const REAL bu = k_dot_b - ab - b.norm2;
  const REAL F3 = SPT(triple)(k, a, b, u, ab, au, bu, sum_ab,
    SPT(pair)(k_b, a, u, au), SPT(pair)(k_a, b, u, bu)).f;
  *kernel = IF_LARGER(u.norm2, b.norm2, RC(9.0)*F3*F3, RC(0.0));
  *ln_u   = RC(0.5)*LOG(IF_LARGER(u.norm2, b.norm2, u.norm2, RC(1.0)));
}

KERNEL SPT(two_loops) SPT(kernels_two_loops)(
    const REAL r1,  // the shorter loop momentum
    const REAL r2,  // the longer one
    const REAL A,   // k.r1
    const REAL B,   // k.r2
    const REAL C    // r1.r2
  )
{
  const REAL two = RC(2.0);
  SPT(two_loops) out;

  // --- 1. THE LENGTHS ---
  const SPT(group) k = SPT(length)(RC(1.0));
  const SPT(group) a = SPT(length)(r1*r1);
  const SPT(group) b = SPT(length)(r2*r2);
  const REAL k_a     = k.norm2 + a.norm2;
  const REAL k_b     = k.norm2 + b.norm2;
  const REAL a_b     = a.norm2 + b.norm2;
  const REAL all     = k_a + b.norm2;
  const SPT(group) k_plus_a    = SPT(length)(k_a + two*A);
  const SPT(group) k_minus_a   = SPT(length)(k_a - two*A);
  const SPT(group) k_plus_b    = SPT(length)(k_b + two*B);
  const SPT(group) k_minus_b   = SPT(length)(k_b - two*B);
  const SPT(group) a_plus_b    = SPT(length)(a_b + two*C);
  const SPT(group) a_minus_b   = SPT(length)(a_b - two*C);
  const SPT(group) plus_plus   = SPT(length)(all + two*(A + B + C));
  const SPT(group) plus_minus  = SPT(length)(all + two*(A - B - C));
  const SPT(group) minus_plus  = SPT(length)(all + two*(-A + B - C));
  const SPT(group) minus_minus = SPT(length)(all + two*(-A - B + C));

  // --- 2. GROUPS OF TWO AND THREE ---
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
  // k - b, each with the other closed pair.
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
  // The factors of order 5, as in finish_order4
  const REAL F5 = RC(11.0/260.0)*splits.alpha
                  + RC(2.0/260.0)*(k.norm2*splits.beta);
  out.closed = RC(60.0)*F5 + RC(18.0)*k_1.closed.f*k_2.closed.f;

  // --- 4. P42 AND P33b ---
  // The signs of a and b give the four entries of each term.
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

typedef struct
{
  REAL k1_2;   // squared sides k_i^2
  REAL k2_2;
  REAL k3_2;
  REAL k1dk2;  // k_i.k_j
  REAL k1dk3;
  REAL k2dk3;
  REAL P1;     // P(k_i)
  REAL P2;
  REAL P3;
  REAL P1P2;   // P(k_i) P(k_j)
  REAL P1P3;
  REAL P2P3;
  REAL c1;     // factors of F_3(k_i, q, -q), see cudeft_make_triangle
  REAL c2;
  REAL c3;
} SPT(sides);

typedef struct
{
  REAL q2;          // squared loop momentum q
  REAL dot[3];      // k_i.q
  REAL minus2[3];   // |k_i - q|^2
  REAL plus2[3];    // |k_i + q|^2
  REAL P_minus[3];  // P(|k_i - q|)
  REAL P_plus[3];   // P(|k_i + q|)
} SPT(loop_point);

// P321b and P411: the pair q, -q closes on one or two sides. The sum of two
// sides is minus the third one.
KERNEL REAL SPT(bispectrum_closed)(
    const SPT(sides)* t,
    const SPT(loop_point)* x
  )
{
  const SPT(group) q  = SPT(length)(x->q2);
  const SPT(group) s1 = SPT(length)(t->k1_2);
  const SPT(group) s2 = SPT(length)(t->k2_2);
  const SPT(group) s3 = SPT(length)(t->k3_2);
  const SPT(group) minus1 = SPT(length)(x->minus2[0]);
  const SPT(group) minus2 = SPT(length)(x->minus2[1]);
  const SPT(group) minus3 = SPT(length)(x->minus2[2]);
  const SPT(group) plus1  = SPT(length)(x->plus2[0]);
  const SPT(group) plus2  = SPT(length)(x->plus2[1]);
  const SPT(group) plus3  = SPT(length)(x->plus2[2]);
  const SPT(leg) k1 = SPT(make_leg)(s1, q, x->dot[0], plus1, minus1);
  const SPT(leg) k2 = SPT(make_leg)(s2, q, x->dot[1], plus2, minus2);
  const SPT(leg) k3 = SPT(make_leg)(s3, q, x->dot[2], plus3, minus3);

  REAL F4_23;
  REAL F4_13;
  REAL F4_12;
  (void) SPT(F2_F4)(s1, k2, k3, t->k2dk3, q, minus1, plus1, &F4_23);
  (void) SPT(F2_F4)(s2, k1, k3, t->k1dk3, q, minus2, plus2, &F4_13);
  (void) SPT(F2_F4)(s3, k1, k2, t->k1dk2, q, minus3, plus3, &F4_12);
  REAL total = t->c1*k1.closed.f + t->c2*k2.closed.f + t->c3*k3.closed.f;
  total += RC(24.0)*(t->P2P3*F4_23 + t->P1P3*F4_13 + t->P1P2*F4_12);
  return total;
}

// P321a: F_2(q, k_i - q) F_3(-k_j, q, k_i - q) P(q) P(|k_i - q|) P(k_j) and
// the same with k_l, where k_i - q is longer than q
KERNEL REAL SPT(open_side)(
    const SPT(group) q,
    const SPT(group) ki,
    const SPT(group) kj,
    const SPT(group) kl,
    const REAL qi,             // q.k_i
    const REAL qj,
    const REAL ql,
    const REAL ij,             // k_i.k_j
    const REAL il,
    const SPT(group) i_minus,  // length of k_i - q
    const SPT(group) j_plus,   // length of k_j + q
    const SPT(group) l_plus,   // length of k_l + q
    const REAL P_i,            // P(|k_i - q|)
    const REAL P_j,            // P(k_j)
    const REAL P_l             // P(k_l)
  )
{
  const REAL qs = qi - q.norm2;                       // q.(k_i - q)
  const SPT(group) both = SPT(pair)(ki, q, i_minus, qs);
  const REAL F3_j = SPT(triple)(kl, kj, q, i_minus, qj, ij - qj, qs,
    SPT(pair)(j_plus, kj, q, qj), SPT(pair)(l_plus, kj, i_minus, ij - qj),
    both).f;
  const REAL F3_l = SPT(triple)(kj, kl, q, i_minus, ql, il - ql, qs,
    SPT(pair)(l_plus, kl, q, ql), SPT(pair)(j_plus, kl, i_minus, il - ql),
    both).f;
  return IF_LARGER(i_minus.norm2, q.norm2,
                   RC(12.0)*both.f*P_i*(F3_j*P_j + F3_l*P_l), RC(0.0));
}

// P321a and P222 for one sign of q
KERNEL REAL SPT(bispectrum_open)(
    const SPT(sides)* t,
    const SPT(loop_point)* x
  )
{
  const REAL q2 = x->q2;
  const REAL d1 = x->dot[0];
  const REAL d2 = x->dot[1];
  const REAL d3 = x->dot[2];
  const REAL m1 = x->minus2[0];
  const REAL m3 = x->minus2[2];
  const REAL p1 = x->plus2[0];
  const REAL p2 = x->plus2[1];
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

  // P222: three regions, each 1 where its two momenta are the longer ones.
  // The first one also counts the points where q is the longest.
  const REAL one    = RC(1.0);
  const REAL zero   = RC(0.0);
  const REAL m3_q   = IF_LARGER(m3, q2, one, zero);
  const REAL p2_q   = IF_LARGER(p2, q2, one, zero);
  const REAL q_both = IF_LARGER(q2, m3, IF_LARGER(q2, p2, one, zero), zero);
  const REAL region_a = m3_q*p2_q + q_both;
  const REAL region_b = m3_q*IF_LARGER(p1, m3, one, zero);
  const REAL region_c = p2_q*IF_LARGER(m1, p2, one, zero);

  const REAL F2_m3 = SPT(pair)(k3, minus3, q, d3 - q2).f;  // F_2(k3 - q, q)
  const REAL F2_p2 = SPT(pair)(k2, plus2, q, -d2 - q2).f;  // F_2(k2 + q, -q)
  const REAL F2_p1 = SPT(pair)(k1, plus1, q, -d1 - q2).f;
  const REAL F2_m1 = SPT(pair)(k1, minus1, q, d1 - q2).f;
  const REAL F2_a  = SPT(pair)(k1, minus3, plus2, t->k2dk3 + d3 - d2 - q2).f;
  const REAL F2_b  = SPT(pair)(k2, plus1, minus3, t->k1dk3 - d1 + d3 - q2).f;
  const REAL F2_c  = SPT(pair)(k3, minus1, plus2, t->k1dk2 + d1 - d2 - q2).f;
  total += region_a*(RC(8.0)*F2_m3*F2_p2*F2_a*x->P_minus[2]*x->P_plus[1]);
  total += region_b*(RC(8.0)*F2_m3*F2_b*F2_p1*x->P_minus[2]*x->P_plus[0]);
  total += region_c*(RC(8.0)*F2_c*F2_p2*F2_m1*x->P_minus[0]*x->P_plus[1]);
  return total;
}

KERNEL SPT(loop_point) SPT(opposite_point)(const SPT(loop_point)* x)  // -q
{
  SPT(loop_point) y;
  y.q2 = x->q2;
  for (int i = 0; i < 3; i++) {
    y.dot[i]     = -x->dot[i];
    y.minus2[i]  = x->plus2[i];
    y.plus2[i]   = x->minus2[i];
    y.P_minus[i] = x->P_plus[i];
    y.P_plus[i]  = x->P_minus[i];
  }
  return y;
}
