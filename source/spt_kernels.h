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
// There is no if: the lanes of a vector take different branches, so every
// branch is computed and IF_LARGER chooses. A length below SPT_MIN_NORM2 has
// the inverse 0 and the weight 0, which keeps all numbers finite.
//
// A group is the sum of some momenta: its squared length and its symmetrized
// kernels F and G. A group of n momenta is a sum over its splits in two groups.
// ---------------------------------------------------------------------------

#ifndef SPT_MIN_NORM2
#define SPT_MIN_NORM2 1.0e-12  // smaller squared lengths count as zero
#endif

typedef struct
{
  REAL norm2;  // squared length of the sum of the momenta
  REAL f;      // F_n
  REAL g;      // G_n
} SPT(group);

typedef struct
{
  SPT(group) self;    // a momentum a
  REAL dot;           // a.p
  SPT(group) plus;    // a + p
  SPT(group) minus;   // a - p
  SPT(group) closed;  // a, p, -p
} SPT(leg);

KERNEL SPT(group) SPT(single)(const REAL norm2)
{
  SPT(group) a;
  a.norm2 = norm2;
  a.f     = RC(1.0);
  a.g     = RC(1.0);
  return a;
}

KERNEL SPT(group) SPT(empty)(const REAL norm2)
{
  SPT(group) a;
  a.norm2 = norm2;
  a.f     = RC(0.0);
  a.g     = RC(0.0);
  return a;
}

// 1 if both squared lengths count, else 0
KERNEL REAL SPT(both_nonzero)(
    const REAL a2,
    const REAL b2
  )
{
  const REAL b = IF_LARGER(b2, RC(SPT_MIN_NORM2), RC(1.0), RC(0.0));
  return IF_LARGER(a2, RC(SPT_MIN_NORM2), b, RC(0.0));
}

// The group a where a.norm2 > 0, else an empty group
KERNEL SPT(group) SPT(if_nonzero)(SPT(group) a)
{
  a.f = IF_LARGER(a.norm2, RC(0.0), a.f, RC(0.0));
  a.g = IF_LARGER(a.norm2, RC(0.0), a.g, RC(0.0));
  return a;
}

// Add the split {a}{b} to the group total. factor counts the orders of the
// momenta; f_alpha, f_beta, g_alpha and g_beta are the weights of the order n.
KERNEL void SPT(add_split)(
    SPT(group)* total,
    const SPT(group) a,
    const SPT(group) b,
    const REAL dot,      // a.b
    const REAL factor,
    const REAL f_alpha,
    const REAL f_beta,
    const REAL g_alpha,
    const REAL g_beta
  )
{
  const REAL both    = SPT(both_nonzero)(a.norm2, b.norm2);
  const REAL weight  = both*factor;
  const REAL inverse = both/IF_LARGER(both, RC(0.0), a.norm2*b.norm2, RC(1.0));
  const REAL alpha_a = RC(0.5)*(RC(1.0) + dot*(b.norm2*inverse));
  const REAL alpha_b = RC(0.5)*(RC(1.0) + dot*(a.norm2*inverse));
  const REAL sum2    = a.norm2 + b.norm2 + RC(2.0)*dot;
  const REAL beta    = RC(0.5)*dot*sum2*inverse;
  const REAL alpha_term = a.g*alpha_a*b.f + a.f*alpha_b*b.g;
  const REAL beta_term  = a.g*beta*b.g;
  total->f += weight*(f_alpha*alpha_term + f_beta*beta_term);
  total->g += weight*(g_alpha*alpha_term + g_beta*beta_term);
}

// The weights are (2n+1), 2, 3 and 2n over (2n+3)(n-1).
KERNEL void SPT(add_order3)(  // splits (1,2)
    SPT(group)* total,
    const SPT(group) a,
    const SPT(group) b,
    const REAL dot
  )
{
  SPT(add_split)(total, a, b, dot, RC(2.0/3.0),
    RC(7.0/18.0), RC(1.0/9.0), RC(1.0/6.0), RC(1.0/3.0));
}

KERNEL void SPT(add_order4)(  // factor 1/2 for (1,3), 1/3 for (2,2)
    SPT(group)* total,
    const SPT(group) a,
    const SPT(group) b,
    const REAL dot,
    const REAL factor
  )
{
  SPT(add_split)(total, a, b, dot, factor,
    RC(3.0/11.0), RC(2.0/33.0), RC(1.0/11.0), RC(8.0/33.0));
}

KERNEL void SPT(add_order5)(  // factor 2/5 for (1,4), 1/5 for (2,3)
    SPT(group)* total,
    const SPT(group) a,
    const SPT(group) b,
    const REAL dot,
    const REAL factor
  )
{
  SPT(add_split)(total, a, b, dot, factor,
    RC(11.0/52.0), RC(1.0/26.0),
    RC(3.0/52.0), RC(5.0/26.0));
}

KERNEL SPT(group) SPT(pair)(
    const REAL a2,
    const REAL b2,
    const REAL dot  // a.b
  )
{
  const REAL both    = SPT(both_nonzero)(a2, b2);
  const REAL inverse = both/IF_LARGER(both, RC(0.0), a2*b2, RC(1.0));
  const REAL shift   = RC(0.5)*dot*(a2 + b2)*inverse;
  const REAL cosine2 = (dot*dot)*inverse;
  SPT(group) sum;
  sum.norm2 = a2 + b2 + RC(2.0)*dot;
  sum.f     = both*(RC(5.0/7.0) + shift + RC(2.0/7.0)*cosine2);
  sum.g     = both*(RC(3.0/7.0) + shift + RC(4.0/7.0)*cosine2);
  return sum;
}

KERNEL SPT(group) SPT(triple)(
    const REAL norm2,        // squared length of a + b + c
    const REAL a2,
    const REAL b2,
    const REAL c2,
    const REAL ab,
    const REAL ac,
    const REAL bc,
    const SPT(group) sum_ab,
    const SPT(group) sum_ac,
    const SPT(group) sum_bc
  )
{
  SPT(group) sum = SPT(empty)(norm2);
  SPT(add_order3)(&sum, SPT(single)(a2), sum_bc, ab + ac);
  SPT(add_order3)(&sum, SPT(single)(b2), sum_ac, ab + bc);
  SPT(add_order3)(&sum, SPT(single)(c2), sum_ab, ac + bc);
  return SPT(if_nonzero)(sum);
}

KERNEL REAL SPT(F3)(
    const REAL norm2,  // squared length of a + b + c
    const REAL a2,
    const REAL b2,
    const REAL c2,
    const REAL ab,
    const REAL ac,
    const REAL bc
  )
{
  return SPT(triple)(norm2, a2, b2, c2, ab, ac, bc,
    SPT(pair)(a2, b2, ab), SPT(pair)(a2, c2, ac), SPT(pair)(b2, c2, bc)).f;
}

// The groups of a with the closed pair p, -p. The split {p, -p} gives zero.
KERNEL SPT(leg) SPT(make_leg)(
    const REAL a2,
    const REAL p2,
    const REAL dot  // a.p
  )
{
  SPT(leg) a;
  a.self   = SPT(single)(a2);
  a.dot    = dot;
  a.plus   = SPT(pair)(a2, p2, dot);
  a.minus  = SPT(pair)(a2, p2, -dot);
  a.closed = SPT(empty)(a2);
  SPT(add_order3)(&a.closed, SPT(single)(p2), a.minus, dot - p2);
  SPT(add_order3)(&a.closed, SPT(single)(p2), a.plus, -dot - p2);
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

// F_4 and G_4 of a, b, p, -p
KERNEL SPT(group) SPT(quadruple)(
    const REAL norm2,       // squared length of a + b
    const SPT(leg) a,
    const SPT(leg) b,
    const REAL ab,
    const REAL p2,
    const SPT(group) plus,  // a + b + p
    const SPT(group) minus  // a + b - p
  )
{
  const REAL half  = RC(0.5);
  const REAL third = RC(1.0/3.0);
  SPT(group) sum = SPT(empty)(norm2);
  SPT(add_order4)(&sum, a.self, b.closed, ab, half);
  SPT(add_order4)(&sum, b.self, a.closed, ab, half);
  SPT(add_order4)(&sum, SPT(single)(p2), minus, a.dot + b.dot - p2, half);
  SPT(add_order4)(&sum, SPT(single)(p2), plus, -a.dot - b.dot - p2, half);
  SPT(add_order4)(&sum, a.plus, b.minus, ab - a.dot + b.dot - p2, third);
  SPT(add_order4)(&sum, a.minus, b.plus, ab + a.dot - b.dot - p2, third);
  return SPT(if_nonzero)(sum);
}

// F_4(a, b, p, -p) from the legs of a and b. plus2 and minus2 are the squared
// lengths of a + b + p and a + b - p.
KERNEL REAL SPT(F4_closed)(
    const SPT(group) sum_ab,
    const SPT(leg) a,
    const SPT(leg) b,
    const REAL ab,
    const REAL p2,
    const REAL plus2,
    const REAL minus2
  )
{
  const SPT(group) plus = SPT(triple)(plus2, a.self.norm2, b.self.norm2, p2,
    ab, a.dot, b.dot, sum_ab, a.plus, b.plus);
  const SPT(group) minus = SPT(triple)(minus2, a.self.norm2, b.self.norm2, p2,
    ab, -a.dot, -b.dot, sum_ab, a.minus, b.minus);
  return SPT(quadruple)(sum_ab.norm2, a, b, ab, p2, plus, minus).f;
}

// F_5(k, q1, -q1, q2, -q2), and F_3(k, q1, -q1), F_3(k, q2, -q2)
KERNEL REAL SPT(F5_closed)(
    const REAL K,   // k^2
    const REAL Q1,  // q1^2
    const REAL Q2,  // q2^2
    const REAL A,   // k.q1
    const REAL B,   // k.q2
    const REAL C,   // q1.q2
    REAL* F3_1,
    REAL* F3_2
  )
{
  const SPT(leg) k_1 = SPT(make_leg)(K, Q1, A);
  const SPT(leg) k_2 = SPT(make_leg)(K, Q2, B);
  const SPT(leg) q1_2 = SPT(make_leg)(Q1, Q2, C);
  SPT(leg) q2_1 = q1_2;  // q2 with the pair q1, -q1
  q2_1.self   = SPT(single)(Q2);
  q2_1.closed = SPT(empty)(Q2);
  SPT(add_order3)(&q2_1.closed, SPT(single)(Q1), q1_2.minus, C - Q1);
  SPT(add_order3)(&q2_1.closed, SPT(single)(Q1), q1_2.plus, -C - Q1);
  *F3_1 = k_1.closed.f;
  *F3_2 = k_2.closed.f;

  const REAL pp2 = K + Q1 + Q2 + RC(2.0)*(A + B + C);   // |k + q1 + q2|^2
  const REAL pm2 = K + Q1 + Q2 + RC(2.0)*(A - B - C);   // |k + q1 - q2|^2
  const REAL mp2 = K + Q1 + Q2 + RC(2.0)*(-A + B - C);  // |k - q1 + q2|^2
  const REAL mm2 = K + Q1 + Q2 + RC(2.0)*(-A - B + C);  // |k - q1 - q2|^2
  const SPT(group) pp = SPT(triple)(pp2, K, Q1, Q2,  A,  B,  C,
    k_1.plus, k_2.plus, q1_2.plus);
  const SPT(group) pm = SPT(triple)(pm2, K, Q1, Q2,  A, -B, -C,
    k_1.plus, k_2.minus, q1_2.minus);
  const SPT(group) mp = SPT(triple)(mp2, K, Q1, Q2, -A,  B, -C,
    k_1.minus, k_2.plus, q1_2.minus);
  const SPT(group) mm = SPT(triple)(mm2, K, Q1, Q2, -A, -B,  C,
    k_1.minus, k_2.minus, q1_2.plus);

  // k + q1, k - q1, k + q2 and k - q2, each with the other closed pair
  const SPT(group) p1 = SPT(quadruple)(k_1.plus.norm2, k_2,
    q1_2, A, Q2, pp, pm);
  const SPT(group) m1 = SPT(quadruple)(k_1.minus.norm2, k_2,
    SPT(opposite)(q1_2), -A, Q2, mp, mm);
  const SPT(group) p2 = SPT(quadruple)(k_2.plus.norm2, k_1,
    q2_1, B, Q1, pp, mp);
  const SPT(group) m2 = SPT(quadruple)(k_2.minus.norm2, k_1,
    SPT(opposite)(q2_1), -B, Q1, pm, mm);

  const REAL one_four  = RC(0.4);
  const REAL two_three = RC(0.2);
  SPT(group) sum = SPT(empty)(K);
  SPT(add_order5)(&sum, SPT(single)(Q1), m1,  A - Q1, one_four);
  SPT(add_order5)(&sum, SPT(single)(Q1), p1, -A - Q1, one_four);
  SPT(add_order5)(&sum, SPT(single)(Q2), m2,  B - Q2, one_four);
  SPT(add_order5)(&sum, SPT(single)(Q2), p2, -B - Q2, one_four);
  SPT(add_order5)(&sum, k_1.plus,  q1_2.closed, -A - Q1, two_three);
  SPT(add_order5)(&sum, k_1.minus, q1_2.closed,  A - Q1, two_three);
  SPT(add_order5)(&sum, k_2.plus,  q2_1.closed, -B - Q2, two_three);
  SPT(add_order5)(&sum, k_2.minus, q2_1.closed,  B - Q2, two_three);
  SPT(add_order5)(&sum, q1_2.plus,  mm,  A + B - Q1 - Q2 - RC(2.0)*C,
      two_three);
  SPT(add_order5)(&sum, q1_2.plus,  pp, -A - B - Q1 - Q2 - RC(2.0)*C,
      two_three);
  SPT(add_order5)(&sum, q1_2.minus, mp,  A - B - Q1 - Q2 + RC(2.0)*C,
      two_three);
  SPT(add_order5)(&sum, q1_2.minus, pm, -A + B - Q1 - Q2 + RC(2.0)*C,
      two_three);
  return sum.f;
}

// --- KERNELS OF THE POWER SPECTRUM ---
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
  SPT(one_loop) kernel;

  const REAL dot_plus = r*mu;
  const REAL plus2    = RC(1.0) + RC(2.0)*dot_plus + r2;
  const REAL F2_plus  = SPT(pair)(plus2, r2, -dot_plus - r2).f;
  kernel.ln_plus = RC(0.5)*LOG(plus2);
  kernel.plus    = is_quad ? (RC(2.0)*F2_plus)
                           : (RC(2.0)*F2_plus*F2_plus);

  const REAL mu_max    = IF_LARGER(r, RC(0.5), RC(0.5)/r, RC(1.0));
  const REAL dot_minus = r*(mu*mu_max);
  const REAL minus2    = (RC(1.0) - RC(2.0)*dot_minus) + r2;
  const REAL F2_minus  = SPT(pair)(minus2, r2, dot_minus - r2).f;
  kernel.ln_minus = RC(0.5)*LOG(minus2);
  kernel.minus    = mu_max*(is_quad ? (RC(2.0)*F2_minus)
                                    : (RC(2.0)*F2_minus*F2_minus));

  kernel.closed = RC(0.0);
  if (0 == is_quad) {
    kernel.closed = RC(6.0)*SPT(make_leg)(RC(1.0), r2, dot_plus).closed.f;
  }
  return kernel;
}

// One entry of P42: s = k - r1 where |s| > r1, with the closed pair r2, -r2
KERNEL void SPT(entry_P42)(
    const REAL R1,  // r1^2
    const REAL R2,  // r2^2
    const REAL A,   // k.r1
    const REAL B,   // k.r2
    const REAL C,   // r1.r2
    const int e,    // number of the entry, 0 to 3
    SPT(two_loops)* out
  )
{
  const REAL region = RC(1.0) - RC(2.0)*A;
  const REAL s2 = region + R1;
  const REAL ab = A - R1;
  const SPT(leg) a = SPT(make_leg)(R1, R2, C);
  const SPT(leg) b = SPT(make_leg)(s2, R2, B - C);
  const SPT(group) sum = SPT(pair)(R1, s2, ab);
  const REAL plus2  = sum.norm2 + R2 + RC(2.0)*(a.dot + b.dot);
  const REAL minus2 = sum.norm2 + R2 - RC(2.0)*(a.dot + b.dot);
  const REAL F4 = SPT(F4_closed)(sum, a, b, ab, R2, plus2, minus2);
  out->P42[e]    = IF_LARGER(region, RC(0.0), RC(24.0)*sum.f*F4, RC(0.0));
  out->ln_P42[e] = RC(0.5)*LOG(IF_LARGER(region, RC(0.0), s2, RC(1.0)));
}

// One entry of P33: u = k - r1 - r2 where |u| > r2, the longer momentum
KERNEL void SPT(entry_P33)(
    const REAL R1,
    const REAL R2,
    const REAL A,
    const REAL B,
    const REAL C,
    const int e,
    SPT(two_loops)* out
  )
{
  const REAL two    = RC(2.0);
  const REAL region = RC(1.0) + R1 - two*A - two*B + two*C;
  const REAL u2 = region + R2;
  const REAL F3 = SPT(F3)(RC(1.0), R1, R2, u2, C, A - R1 - C, B - C - R2);
  out->P33[e]    = IF_LARGER(region, RC(0.0), RC(9.0)*F3*F3, RC(0.0));
  out->ln_P33[e] = RC(0.5)*LOG(IF_LARGER(region, RC(0.0), u2, RC(1.0)));
}

KERNEL SPT(two_loops) SPT(kernels_two_loops)(
    const REAL r1,  // the shorter loop momentum
    const REAL r2,  // the longer one
    const REAL A,   // k.r1
    const REAL B,   // k.r2
    const REAL C    // r1.r2
  )
{
  const REAL R1 = r1*r1;
  const REAL R2 = r2*r2;
  SPT(two_loops) out;

  REAL F3_1;
  REAL F3_2;
  const REAL F5 = SPT(F5_closed)(RC(1.0), R1, R2, A, B, C, &F3_1, &F3_2);
  out.closed = RC(60.0)*F5 + RC(18.0)*F3_1*F3_2;

  // The signs of r1 and r2 give the four entries of P42 and of P33.
  SPT(entry_P42)(R1, R2,  A, B,  C, 0, &out);
  SPT(entry_P42)(R1, R2, -A, B, -C, 1, &out);
  SPT(entry_P42)(R2, R1,  B, A,  C, 2, &out);
  SPT(entry_P42)(R2, R1, -B, A, -C, 3, &out);

  SPT(entry_P33)(R1, R2,  A,  B,  C, 0, &out);
  SPT(entry_P33)(R1, R2, -A,  B, -C, 1, &out);
  SPT(entry_P33)(R1, R2,  A, -B, -C, 2, &out);
  SPT(entry_P33)(R1, R2, -A, -B,  C, 3, &out);
  return out;
}

// --- INTEGRAND OF THE ONE-LOOP BISPECTRUM ---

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

// P321b and P411: the pair q, -q closes on one or two sides
KERNEL REAL SPT(bispectrum_closed)(
    const SPT(sides)* t,
    const SPT(loop_point)* x
  )
{
  const REAL q2 = x->q2;
  const SPT(leg) k1 = SPT(make_leg)(t->k1_2, q2, x->dot[0]);
  const SPT(leg) k2 = SPT(make_leg)(t->k2_2, q2, x->dot[1]);
  const SPT(leg) k3 = SPT(make_leg)(t->k3_2, q2, x->dot[2]);

  SPT(group) sum = SPT(pair)(t->k2_2, t->k3_2, t->k2dk3);
  sum.norm2 = t->k1_2;
  const REAL F4_23 = SPT(F4_closed)(sum, k2, k3, t->k2dk3, q2, x->minus2[0],
      x->plus2[0]);
  sum = SPT(pair)(t->k1_2, t->k3_2, t->k1dk3);
  sum.norm2 = t->k2_2;
  const REAL F4_13 = SPT(F4_closed)(sum, k1, k3, t->k1dk3, q2, x->minus2[1],
      x->plus2[1]);
  sum = SPT(pair)(t->k1_2, t->k2_2, t->k1dk2);
  sum.norm2 = t->k3_2;
  const REAL F4_12 = SPT(F4_closed)(sum, k1, k2, t->k1dk2, q2, x->minus2[2],
      x->plus2[2]);

  REAL total = t->c1*k1.closed.f + t->c2*k2.closed.f + t->c3*k3.closed.f;
  total += RC(24.0)*(t->P2P3*F4_23 + t->P1P3*F4_13 + t->P1P2*F4_12);
  return total;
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
  const REAL m2 = x->minus2[1];
  const REAL m3 = x->minus2[2];
  const REAL p1 = x->plus2[0];
  const REAL p2 = x->plus2[1];

  // P321a: the open momentum k_i - q is longer than q
  REAL F2  = SPT(pair)(q2, m2, d2 - q2).f;
  REAL F3a = SPT(F3)(t->k1_2, t->k3_2, q2, m2, d3, t->k2dk3 - d3, d2 - q2);
  REAL F3b = SPT(F3)(t->k3_2, t->k1_2, q2, m2, d1, t->k1dk2 - d1, d2 - q2);
  REAL total = IF_LARGER(m2, q2, RC(12.0)*F2*x->P_minus[1]
                                 *(F3a*t->P3 + F3b*t->P1), RC(0.0));

  F2  = SPT(pair)(q2, m3, d3 - q2).f;
  F3a = SPT(F3)(t->k1_2, t->k2_2, q2, m3, d2, t->k2dk3 - d2, d3 - q2);
  F3b = SPT(F3)(t->k2_2, t->k1_2, q2, m3, d1, t->k1dk3 - d1, d3 - q2);
  total += IF_LARGER(m3, q2, RC(12.0)*F2*x->P_minus[2]
                             *(F3a*t->P2 + F3b*t->P1), RC(0.0));

  F2  = SPT(pair)(q2, m1, d1 - q2).f;
  F3a = SPT(F3)(t->k2_2, t->k3_2, q2, m1, d3, t->k1dk3 - d3, d1 - q2);
  F3b = SPT(F3)(t->k3_2, t->k2_2, q2, m1, d2, t->k1dk2 - d2, d1 - q2);
  total += IF_LARGER(m1, q2, RC(12.0)*F2*x->P_minus[0]
                             *(F3a*t->P3 + F3b*t->P2), RC(0.0));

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

  const REAL F2_m3 = SPT(pair)(m3, q2, d3 - q2).f;   // F_2(k3 - q, q)
  const REAL F2_p2 = SPT(pair)(p2, q2, -d2 - q2).f;  // F_2(k2 + q, -q)
  const REAL F2_p1 = SPT(pair)(p1, q2, -d1 - q2).f;  // F_2(k1 + q, -q)
  const REAL F2_m1 = SPT(pair)(m1, q2, d1 - q2).f;   // F_2(k1 - q, q)
  F2 = SPT(pair)(m3, p2, t->k2dk3 + d3 - d2 - q2).f;
  total += region_a*(RC(8.0)*F2_m3*F2_p2*F2*x->P_minus[2]*x->P_plus[1]);
  F2 = SPT(pair)(p1, m3, t->k1dk3 - d1 + d3 - q2).f;
  total += region_b*(RC(8.0)*F2_m3*F2*F2_p1*x->P_minus[2]*x->P_plus[0]);
  F2 = SPT(pair)(m1, p2, t->k1dk2 + d1 - d2 - q2).f;
  total += region_c*(RC(8.0)*F2*F2_p2*F2_m1*x->P_minus[0]*x->P_plus[1]);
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
