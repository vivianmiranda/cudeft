// ---------------------------------------------------------------------------
// batch_stages.h: the functions of cuda_batch.cu that exist in 32-bit and in
// 64-bit precision, and the kernels of ../spt_kernels.h in both
//
// cuda_batch.cu includes this file twice. Before each inclusion it defines
//
//   REAL       double or float
//   STAGE(x)   the name of x in this precision, x_double or x_float
//   MATH(x)    the function x in this precision, x or the fast __xf
// ---------------------------------------------------------------------------

#define SPT(x) STAGE(x)
#define KERNEL static __device__ __forceinline__
#define RC(x) ((REAL) (x))
#define IF_LARGER(a, b, x, y) (((a) > (b)) ? (x) : (y))
#define LOG(x) MATH(log)(x)
#include "spt_kernels.h"
#undef SPT
#undef KERNEL
#undef RC
#undef IF_LARGER
#undef LOG

static __device__ __forceinline__ STAGE(sides) STAGE(make_sides)(
    const STAGE(triangle)& t
  )
{
  const STAGE(sides) sides = {
    t.k1_2, t.k2_2, t.k3_2, t.k1dk2, t.k1dk3, t.k2dk3, t.P1, t.P2, t.P3,
    t.P1P2, t.P1P3, t.P2P3, t.B321_c1, t.B321_c2, t.B321_c3
  };
  return sides;
}

// The loop momentum q and the sides, without the spectra. q has the component
// qz along k1, and qx in the plane of the triangle.
static __device__ __forceinline__ STAGE(loop_point) STAGE(place_loop_point)(
    const STAGE(triangle)& t,
    const STAGE(sides)& sides,
    const REAL q2,
    const REAL qx,
    const REAL qz
  )
{
  const REAL side2[3] = {sides.k1_2, sides.k2_2, sides.k3_2};
  STAGE(loop_point) point;
  point.q2     = q2;
  point.dot[0] = t.k1*qz;
  point.dot[1] = t.k2x*qx + t.k2z*qz;
  point.dot[2] = -point.dot[0] - point.dot[1];
  #pragma unroll
  for (int i=0; i<3; i++) {
    point.minus2[i]  = side2[i] + q2 - (REAL) 2.0*point.dot[i];
    point.plus2[i]   = side2[i] + q2 + (REAL) 2.0*point.dot[i];
    point.P_minus[i] = (REAL) 0.0;
    point.P_plus[i]  = (REAL) 0.0;
  }
  return point;
}

// The sum of all diagrams at q and -q
static __device__ __forceinline__ REAL STAGE(bispectrum_inner)(
    const STAGE(sides)& sides,
    const STAGE(loop_point)& point
  )
{
  const STAGE(loop_point) opposite = STAGE(opposite_point)(&point);
  REAL inner = STAGE(bispectrum_closed)(&sides, &point);
  inner += STAGE(bispectrum_open)(&sides, &point);
  inner += STAGE(bispectrum_open)(&sides, &opposite);
  return inner;
}
