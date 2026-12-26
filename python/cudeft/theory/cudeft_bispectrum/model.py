"""The producer of the table of the tree-level matter bispectrum.

How to read this module
-----------------------
TreeBispectrumProducer computes the matter bispectrum at tree level of
standard perturbation theory (SPT), which describes gravity alone:

    B_tree(k1, k2, k3; z) = 2 [F_2(k1, k2) P_1 P_2 + 2 perms],

with P_i = P_lin(k_i, z), F_2 the kernel of second order, and "2 perms" the
two other pairs of sides. The page python/cudeft/theory/README.md, called
the README below, explains it (section The tree-level formula and
four-dimensional table). The Cobaya class of cudeft_bispectrum.py calls the
producer, and a program without Cobaya can call it directly. Read the
module in this order:

  1. TreeBispectrumProducer.prepare: the inputs, the cache and the table.
  2. _triangle_geometry: the triangle of each point, and the two regions.
  3. _eval_tree_slice and _eval_corner_chunk: the two ways to compute B.
  4. _LogLinearSpectrum: P_lin between its rows, by the rule of cudeft.
  5. The helpers at the top, which check and hash the inputs.

The table
---------
The table has four evenly spaced axes. Sort the sides of a triangle as
k_s <= k_m <= k_l, the short, the middle and the long side:

  - z    = the redshift [nz], from z >= 0 (default 49 points on [0, 3.1]);
  - logk = ln r [nk], with r = k_m in h/Mpc (default 193 points on
           [-18, 12]);
  - logu = ln u [nu], with u = k_s/k_m in (0, 1] (default 97 points on
           [-24, 0]);
  - v    = (k_l - k_m)/k_s in [0, 1] [nv] (default 33 points on [0, 1]).

So k_m = r, k_s = u r and k_l = (1 + u v) r. The output log_bispectrum holds
ln B_tree, with B in (Mpc/h)^6, as one flat float64 array of nz nk nu nv
values in C order: v runs fastest, and the point (iz, ik, iu, iv) is at
((iz nk + ik) nu + iu) nv + iv. The axes and the names of the products are
those of the block bihalofit of CosmoLike Core.

The two regions
---------------
P_lin is a table of ln P on rows evenly spaced in ln k. Between the rows,
ln P is a straight line in ln k, and the first and the last line continue
beyond the table: the rule of cudeft_spectrum_logp of source/structs.c.
Each triangle of a slice, the table at one redshift [nk, nu, nv], belongs
to one of two regions (README, section How the table is filled).

  1. cudeft.b_mmm(..., term="0") computes the triangles with u >= 1e-4,
     k_s > 1e-5 h/Mpc, |ln k| <= 40 for the three sides and for k_m + k_s,
     ln P from -300 to 48 at the three sides, and ln P <= 48 at k_m + k_s.
     The table itself must have |ln k| <= 48 and ln P <= 48 on every row.
  2. A form of the same formula without cancellation computes all other
     triangles: the squeezed ones, with small u, and those with extreme
     sides. It factors out P_s P_m, combines the two terms that grow as 1/u
     into one, and works with logarithms, so it forms no product of two
     spectra (_eval_corner_chunk; README, FAQ: How does cudeft_bispectrum
     handle ultra-squeezed triangles?).

With the default axes, region 1 holds at most 149,193 of the 617,793
triangles of a slice (24 percent): u >= 1e-4 keeps 37 of the 97 points of
ln u, and k_s > 1e-5 h/Mpc removes more. The tests of ln P can only move
more triangles into region 2.

The bounds of region 1 keep a margin from the limits of b_mmm. It refuses
|ln k| > 50 and ln P > 50, and it counts a side of 1e-6 h/Mpc or less as
zero, because its square is at or below SPT_MIN_NORM2 = 1e-12 (h/Mpc)^2 of
source/spt_kernels.h. ln P >= -300 keeps every product P_i P_j above the
smallest double, about 1e-308.

Imports: NumPy and cudeft only, no Cobaya and no SciPy.
"""

from __future__ import annotations

import hashlib
import json
from numbers import Real

import numpy as np

import cudeft


# ---------------------------------------------------------------------------
# Named constants, defaults and numerical bounds
# ---------------------------------------------------------------------------

# The default axes of the table, those of the block bihalofit of CosmoLike
# Core. The sides are sorted as k_s <= k_m <= k_l.
DEFAULT_BASELINE_NZ = 49           # points of z
DEFAULT_BASELINE_NK = 193          # points of ln r, r = k_m
DEFAULT_BASELINE_NU = 97           # points of ln u, u = k_s/k_m
DEFAULT_BASELINE_NV = 33           # points of v = (k_l - k_m)/k_s
DEFAULT_BASELINE_ZMAX = 3.1        # last z of the table; the first is 0
DEFAULT_BASELINE_LOGK_MIN = -18.0  # first ln r, r in h/Mpc
DEFAULT_BASELINE_LOGK_MAX = 12.0   # last ln r, r in h/Mpc
DEFAULT_BASELINE_LOGU_MIN = -24.0  # first ln u; the last is 0

# The bounds of the checks of the inputs.
MIN_AXIS_NODES = 4                 # fewest points of an axis of the table
MIN_SPECTRUM_NODES = 2             # fewest rows of P_lin, z and Omega_m
UNIFORM_AXIS_ULP_TOL = 64.0        # even axis: within 64 eps max(1, max |x|)
UNIFORM_LOGK_STEP_TOL = 5.0e-4     # in steps; half of ROW_TOLERANCE of C
GROWTH_ZERO_TOL = 1.0e-12          # largest allowed |D(0) - 1|
C_INT32_MAX = int(np.iinfo(np.int32).max)  # largest C int, 2^31 - 1

# The bounds of region 1 (cudeft.b_mmm) and of region 2 (the form without
# cancellation); the docstring of the module explains the regions. They
# keep a margin from the limits of b_mmm in source/structs.c: a side of
# 1e-6 h/Mpc or less counts as zero (k^2 <= SPT_MIN_NORM2 = 1e-12), and
# |ln k| > 50 or ln P > 50 is refused. b_mmm also adds two terms of size
# about v/(2u) P_s P_m that cancel, so its rounding error relative to B
# grows as 1/u. Region 1 therefore stops at u = 1e-4.
CUDEFT_MIN_U = 1.0e-4              # smallest u of region 1
CUDEFT_MIN_KS = 1.0e-5             # region 1 needs k_s above it [h/Mpc]
LOG_CUDEFT_MIN_KS = float(np.log(CUDEFT_MIN_KS))  # ln(CUDEFT_MIN_KS)
CUDEFT_MAX_ABS_LOGK = 40.0         # largest |ln k| of region 1, k in h/Mpc
CUDEFT_MAX_TABLE_ABS_LOGK = 48.0   # largest |ln k| of a row, for region 1
CUDEFT_MAX_LOGP = 48.0             # largest ln P of region 1 and of a row
CUDEFT_MIN_LOGP = -300.0           # smallest ln P of a side of region 1
CUDEFT_MIN_LAMBDA = 1.0e-4         # Lambda must exceed it [h/Mpc]
CUDEFT_MAX_LOG_LAMBDA = 48.0       # largest ln Lambda; b_mmm allows 50
DEFAULT_LAMBDA_CUTOFF = 10.0       # Lambda passed to b_mmm [h/Mpc]
DEFAULT_BLOCK_SIZE = 65536         # most triangles in one chunk
DEFAULT_RESAMPLE_MIN_NODES = 256   # fewest rows of a resampled P_lin

# F_2(a, b) = 5/7 + (mu/2)(a/b + b/a) + (2/7) mu^2, with mu the cosine of
# the angle between the vectors a and b (README, section The tree-level
# formula and four-dimensional table). As u -> 0,
# F_2(k_m, k_l)/u^2 -> [3/7 (1 - v^2) - v^2]/2.
F2_CONST = 5.0 / 7.0               # the constant 5/7 of F_2
F2_QUAD = 2.0 / 7.0                # 2/7, the factor of mu^2
F2_ML_LEAD = 3.0 / 7.0             # factor of 1 - v^2 in that limit
LN_TWO = float(np.log(2.0))        # ln 2, of the factor 2 of B_tree


# ---------------------------------------------------------------------------
# Validation and content-hashing helpers
# ---------------------------------------------------------------------------

def _is_finite_real(value) -> bool:
    """Tell whether a value is one finite real number, and not a bool.

    numbers.Real covers int, float and the number types of NumPy. The test
    refuses bool and np.bool_, because bool is a subclass of int in Python,
    so True would count as the number 1.

    Arguments:
      value = the value, of any type.

    Returns:
      True for a finite real number that is not a bool, else False.
    """
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(value))
    )


def _reject_masked(
    value,      # the input, of any type
    name: str,  # its name, for the message of the error
) -> None:
    """Refuse a masked array of NumPy.

    A masked array marks some of its values as missing. np.asarray and
    np.array drop the mask and keep the values below it, so the missing
    values would enter the calculation.

    Arguments:
      value = the input, of any type.
      name  = its name, for the message of the error.

    Raises:
      ValueError if value is a masked array.
    """
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} cannot be a masked array.")


def _axis(
    values,                        # the coordinates [n]
    name: str,                     # name of the axis, for the errors
    uniform: bool = False,         # True requires even spacing
    minimum: int = MIN_AXIS_NODES, # fewest points
) -> np.ndarray:
    """Copy and check an axis: 1D, finite and strictly increasing.

    With uniform True, the axis must also be evenly spaced. The test
    compares it with np.linspace(first, last, n): each point may differ by
    at most UNIFORM_AXIS_ULP_TOL eps max(1, max |x|), where eps = 2.2e-16
    is the spacing of doubles near 1. For an axis within [-1, 1] this is
    64 eps = 1.4e-14.

    Arguments:
      values  = the coordinates: a sequence or a 1D array [n].
      name    = the name of the axis, for the messages of the errors.
      uniform = True to require even spacing.
      minimum = the fewest points.

    Returns:
      a new float64 array [n], C-contiguous: its values lie in one block
      of memory, in the order of the axis.

    Raises:
      ValueError if values is a masked array, is not 1D, has fewer than
      minimum points, holds a value that is not finite, does not strictly
      increase, or is not evenly spaced when uniform is True.
    """
    _reject_masked(values, name)
    result = np.array(
        values,
        dtype=np.float64,
        order="C",
        copy=True,
    )
    if 1 != result.ndim or minimum > result.size:
        raise ValueError(f"{name} needs at least {minimum} nodes on one axis.")
    if not np.all(np.isfinite(result)) or np.any(0.0 >= np.diff(result)):
        raise ValueError(f"{name} must contain finite increasing coordinates.")
    if uniform:
        regular = np.linspace(
            start=result[0],
            stop=result[-1],
            num=result.size,
        )
        scale = max(1.0, float(np.max(np.abs(result))))
        tolerance = UNIFORM_AXIS_ULP_TOL * np.finfo(np.float64).eps * scale
        if not np.allclose(
            result,
            regular,
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError(f"{name} must have uniform stored coordinates.")
    return result


def _integer(
    value,        # the count
    name: str,    # its name, for the messages of the errors
    minimum: int, # the smallest allowed value
) -> int:
    """Check a count: an integer of at least minimum, within a C int.

    Counts reach C code as int, of at most 2^31 - 1 = 2,147,483,647. A
    float with an integral value, such as 4.0, passes; a bool does not.

    Arguments:
      value   = the count.
      name    = its name, for the messages of the errors.
      minimum = the smallest allowed value.

    Returns:
      the count as a Python int.

    Raises:
      ValueError if value is not a finite integral number, is a bool, is
      below minimum, or exceeds C_INT32_MAX.
    """
    if not _is_finite_real(value) or int(value) != value or minimum > value:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    if C_INT32_MAX < value:
        raise ValueError(f"{name} exceeds the C integer range.")
    return int(value)


def _values(
    values,                 # the numbers
    shape: tuple[int, ...], # the required shape
    name: str,              # name of the array, for the errors
    positive: bool = False, # True requires every value > 0
) -> np.ndarray:
    """Copy and check an array of numbers: its shape, and finite values.

    Arguments:
      values   = the numbers: an array, or a nested sequence.
      shape    = the required shape, a tuple.
      name     = the name of the array, for the messages of the errors.
      positive = True to require every value > 0.

    Returns:
      a new C-contiguous float64 array of the given shape.

    Raises:
      ValueError if values is a masked array, has another shape, holds a
      value that is not finite, or holds a value <= 0 when positive is
      True.
    """
    _reject_masked(values, name)
    result = np.array(
        values,
        dtype=np.float64,
        order="C",
        copy=True,
    )
    if shape != result.shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} requires finite values with shape {shape}.")
    if positive and np.any(0.0 >= result):
        raise ValueError(f"{name} must be strictly positive.")
    return result


def _validate_lambda_cutoff(lambda_cutoff) -> float:
    """Check the cutoff Lambda that prepare passes to cudeft.b_mmm.

    The term "0" has no loop integral, but cudeft_check_bispec_request of
    source/structs.c checks the cutoff for every term: Lambda > 1e-4 h/Mpc
    and ln Lambda <= 50. This function refuses ln Lambda > 48, a margin
    below that limit.

    Arguments:
      lambda_cutoff = Lambda, the largest loop momentum [h/Mpc].

    Returns:
      Lambda as a Python float.

    Raises:
      ValueError if lambda_cutoff is not a finite real number, is at or
      below 1e-4 h/Mpc, or has ln Lambda > 48.
    """
    if not _is_finite_real(lambda_cutoff):
        raise ValueError("lambda_cutoff must be a finite real number.")
    cutoff = float(lambda_cutoff)
    if CUDEFT_MIN_LAMBDA >= cutoff:
        raise ValueError(
            f"lambda_cutoff must exceed {CUDEFT_MIN_LAMBDA} h/Mpc "
            f"(got {cutoff})."
        )
    if CUDEFT_MAX_LOG_LAMBDA < float(np.log(cutoff)):
        raise ValueError(
            f"ln(lambda_cutoff) must be at most {CUDEFT_MAX_LOG_LAMBDA} "
            f"(got lambda_cutoff={cutoff})."
        )
    return cutoff


def input_hashes(
    arrays: dict[str, np.ndarray], # the arrays, by name
    settings: dict,                # the settings, for JSON
) -> dict[str, str]:
    """Compute the SHA-256 digests of the inputs, for the key of the cache.

    SHA-256 maps any sequence of bytes to a digest of 256 bits, written as
    64 hexadecimal digits. Equal inputs give equal digests, and different
    inputs give different digests in practice. The scheme is that of
    input_hashes of the block bihalofit of CosmoLike Core, so an array
    hashed under the same name gets the same digest in the records of both
    blocks.

      - An array: the digest of a JSON header with its shape and its type,
        followed by its bytes in C order. Two arrays with the same bytes
        and different shapes therefore get different digests.
      - The settings: the digest of their JSON text with sorted keys, so
        the order of the keys does not matter.

    Arguments:
      arrays   = dictionary from a name to an array or a sequence of
                 numbers.
      settings = dictionary of the settings: numbers, strings and bools.

    Returns:
      dictionary from each name of arrays, and from "settings", to its
      digest as a hexadecimal string.

    Raises:
      ValueError if an array is masked, or if settings holds NaN or an
      infinite number (allow_nan=False).
      TypeError if settings holds a value that JSON cannot write.
    """
    result = {}
    for name in sorted(arrays):
        _reject_masked(arrays[name], name)
        array = np.ascontiguousarray(arrays[name])
        header = json.dumps({"shape": array.shape, "dtype": array.dtype.str})
        digest = hashlib.sha256(header.encode("utf-8"))
        digest.update(array.tobytes(order="C"))
        result[name] = digest.hexdigest()
    controls = json.dumps(
        settings,
        sort_keys=True,
        allow_nan=False,
    )
    result["settings"] = hashlib.sha256(controls.encode("utf-8")).hexdigest()
    return result


# ---------------------------------------------------------------------------
# The linear spectrum on rows evenly spaced in ln k, by the rule of cudeft
# ---------------------------------------------------------------------------

def _is_uniform_logk(log_k: np.ndarray) -> bool:
    """Tell whether ln k increases in equal steps, as cudeft requires.

    The test is that of check_spectrum of source/structs.c. With the mean
    step dk = (ln k[-1] - ln k[0])/(nrows - 1), row i must lie at the place
    (ln k[i] - ln k[0])/dk = i, within UNIFORM_LOGK_STEP_TOL. This
    tolerance is half that of the C code, so a table that passes here
    passes there with a margin.

    Example: np.geomspace(1e-5, 1e3, 256) passes, because its ln k is
    evenly spaced up to rounding.

    Arguments:
      log_k = ln k of the rows, finite and strictly increasing [nrows],
              with nrows >= 2.

    Returns:
      True if every row lies at its place within the tolerance, else False.
    """
    nrows = log_k.size
    step = (log_k[-1] - log_k[0]) / float(nrows - 1)
    if 0.0 >= step:
        return False
    places = (log_k - log_k[0]) / step
    expected = np.arange(nrows, dtype=np.float64)
    return bool(np.all(np.abs(places - expected) < UNIFORM_LOGK_STEP_TOL))


def _prepare_uniform_logk_table(
    k: np.ndarray,     # increasing wavenumbers [h/Mpc] [nk]
    log_p: np.ndarray, # ln P_lin: [nk], or [nz, nk]
) -> tuple[np.ndarray, np.ndarray]:
    """Put the table of P_lin on rows evenly spaced in ln k, as cudeft needs.

    If ln k is evenly spaced already (_is_uniform_logk), as for
    10**np.linspace(...), the rows stay as they are. Otherwise np.interp
    interpolates ln P linearly in ln k onto n = max(nk, 256) rows, evenly
    spaced from ln k[0] to ln k[-1].

    Arguments:
      k     = wavenumbers of the rows, positive and strictly increasing
              [h/Mpc] [nk].
      log_p = ln P_lin at the rows, P in (Mpc/h)^3: [nk], or [nz, nk] with
              one row of the table per redshift.

    Returns:
      tuple (log_klin, log_plin) of C-contiguous float64 arrays: log_klin
      evenly spaced [n], and log_plin [n] or [nz, n]. n = nk if the rows
      stay, else max(nk, 256).
    """
    log_k_in = np.ascontiguousarray(np.log(k), dtype=np.float64)
    if _is_uniform_logk(log_k_in):
        return (
            log_k_in,
            np.ascontiguousarray(log_p, dtype=np.float64),
        )
    n_uniform = max(log_k_in.size, DEFAULT_RESAMPLE_MIN_NODES)
    log_klin = np.linspace(
        start=log_k_in[0],
        stop=log_k_in[-1],
        num=n_uniform,
        dtype=np.float64,
    )
    if 1 == log_p.ndim:
        log_plin = np.interp(log_klin, log_k_in, log_p)
        return log_klin, np.ascontiguousarray(log_plin, dtype=np.float64)
    # One iteration: the table of one redshift, row of log_p.
    nz = log_p.shape[0]
    log_plin_2d = np.empty((nz, n_uniform), dtype=np.float64, order="C")
    for row in range(nz):
        log_plin_2d[row] = np.interp(log_klin, log_k_in, log_p[row])
    return log_klin, log_plin_2d


class _LogLinearSpectrum:
    """P_lin between its rows: a straight line of ln P against ln k.

    This is the rule of cudeft_spectrum_logp of source/structs.c, with the
    same logk0, dk, max_idx and slopes. Between rows i and i + 1, ln P is
    linear in ln k with the slope (log_plin[i + 1] - log_plin[i])/dk.
    Beyond the table, the first and the last line continue, so P_lin
    continues as a power law of k. The C code computes offset*slope + ln P
    with fma, one rounding instead of two, so the two can differ in the last
    bit.

    The interval of a point comes from arithmetic, not from a search:
    x = ln k - logk0, and i = floor(x/dk), clamped to 0 ... max_idx.
    Example: logk0 = -9 and dk = 1. ln k = -3.4 gives x = 5.6, the interval
    5, and ln P = log_plin[5] + 0.6 slopes[5]. ln k = -12 gives x = -3, the
    interval 0, and ln P = log_plin[0] - 3 slopes[0].
    """

    def __init__(
        self,
        log_klin: np.ndarray, # ln k of the rows, evenly spaced [nrows]
        log_plin: np.ndarray, # ln P_lin at the rows [nrows]
    ) -> None:
        """Keep the rows, the step, the slopes and the test of the bounds.

        The attributes:
          log_klin, log_plin  = ln k and ln P of the rows [nrows];
          logk0               = ln k of row 0;
          dk, inv_dk          = the step of ln k, and 1/dk;
          max_idx             = nrows - 2, the last interval;
          slopes              = d ln P/d ln k of each interval [nrows - 1];
          table_ok_for_cudeft = True if cudeft.b_mmm accepts the table,
                                with a margin.

        Arguments:
          log_klin = ln k of the rows, k in h/Mpc, evenly spaced and
                     increasing [nrows], with nrows >= 2.
          log_plin = ln P_lin at the rows, P in (Mpc/h)^3, finite [nrows].
        """
        self.log_klin = np.ascontiguousarray(log_klin, dtype=np.float64)
        self.log_plin = np.ascontiguousarray(log_plin, dtype=np.float64)
        nrows = self.log_klin.size
        self.logk0 = float(self.log_klin[0])
        self.dk = float((self.log_klin[-1] - self.log_klin[0]) / (nrows - 1))
        self.inv_dk = 1.0 / self.dk
        self.max_idx = nrows - 2
        self.slopes = np.ascontiguousarray(
            (self.log_plin[1:] - self.log_plin[:-1]) * self.inv_dk,
            dtype=np.float64,
        )
        # check_spectrum of source/structs.c refuses a row with |ln k| > 50
        # or ln P > 50. This test uses 48, a margin below these limits.
        self.table_ok_for_cudeft = (
            CUDEFT_MAX_TABLE_ABS_LOGK >= float(np.max(np.abs(self.log_klin)))
            and CUDEFT_MAX_LOGP >= float(np.max(self.log_plin))
        )

    def eval_logp(self, logk: np.ndarray) -> np.ndarray:
        """Evaluate ln P(k) by the rule of cudeft_spectrum_logp.

        np.floor and np.clip work on floats. The cast to np.intp, the
        integer type of NumPy for indices, comes after the clamp, so a k far
        outside the table cannot overflow the integer.

        Arguments:
          logk = ln k of the points, k in h/Mpc, an array of any shape.

        Returns:
          ln P(k), P in (Mpc/h)^3, a float64 array of the shape of logk.
        """
        x = logk - self.logk0
        idx = np.clip(
            np.floor(x * self.inv_dk),
            0.0,
            float(self.max_idx),
        ).astype(np.intp)
        return self.log_plin[idx] + (x - idx * self.dk) * self.slopes[idx]

    def eval_logp_and_diff(
        self,
        logk: np.ndarray,       # ln k_m [n]
        delta_logk: np.ndarray, # delta = ln(k_l/k_m) = ln(1 + u v) >= 0 [n]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ln P(k_m) and ln P(k_l) - ln P(k_m), with k_l = k_m e^delta.

        For a squeezed triangle, delta = ln(1 + u v) is about u v and tiny.
        The difference of two logarithms of size about 10 would then keep
        few digits: at u v = 1e-10 the difference is about 1e-10, and the
        rounding error of each logarithm about 1e-15. The code builds the
        difference from delta and the slopes instead. A knot is the ln k of
        a row, the end of an interval.

          - Same interval. When k_m and k_l lie in the same interval, also
            when both lie beyond the first or the last row,
            dln_p = slope[i_m] delta.
          - Across knots. When k_l lies in a later interval i_l > i_m, the
            line runs from k_m to the end of interval i_m, along the rows
            from row i_m + 1 to row i_l, and then to k_l:

              dln_p = (log_plin[i_l] - log_plin[i_m + 1])
                      + (dk - offset_m) slope[i_m] + offset_l slope[i_l],

            where offset_m and offset_l are the distances in ln k of k_m and
            k_l past the start of their intervals. For i_l = i_m + 1 the
            first bracket is exactly 0, and the other two terms are small
            when delta is small.

        Example: logk0 = 0 and dk = 1. ln k_m = 2.9 and delta = 0.2 give
        i_m = 2, offset_m = 0.9, i_l = 3 and offset_l = 0.1, so
        dln_p = 0.1 slope[2] + 0.1 slope[3].

        Arguments:
          logk       = ln k_m, k_m in h/Mpc [n].
          delta_logk = delta = ln(k_l/k_m), at least 0 [n].

        Returns:
          tuple (log_pm, dln_p, slope_m) of float64 arrays [n]:
            log_pm  = ln P(k_m);
            dln_p   = ln P(k_l) - ln P(k_m);
            slope_m = d ln P/d ln k in the interval of k_m.
        """
        x_m = logk - self.logk0
        i_m = np.clip(
            np.floor(x_m * self.inv_dk),
            0.0,
            float(self.max_idx),
        ).astype(np.intp)
        offset_m = x_m - i_m * self.dk
        slope_m = self.slopes[i_m]
        log_pm = self.log_plin[i_m] + offset_m * slope_m

        # i_l >= i_m, because delta >= 0. The shift of the interval comes
        # from offset_m + delta, which is small, so the tiny delta is not
        # added to the large x_m. The clamps keep i_l in 0 ... max_idx, so a
        # k_l beyond the last row stays on the last line.
        raw_shift = np.floor((offset_m + delta_logk) * self.inv_dk)
        shift = np.clip(raw_shift, 0.0, float(self.max_idx)).astype(np.intp)
        i_l = np.minimum(i_m + shift, self.max_idx)

        same = i_l == i_m
        dln_p = np.empty_like(log_pm)
        dln_p[same] = slope_m[same] * delta_logk[same]
        crossed = ~same
        if np.any(crossed):
            im_c = i_m[crossed]
            il_c = i_l[crossed]
            off_c = offset_m[crossed]
            d_to_next_knot = self.dk - off_c
            # d_to_next_knot is the distance from k_m to the end of interval
            # i_m. offset_l is the distance of k_l past knot i_l:
            #   (offset_m + delta) - (i_l - i_m) dk.
            # Subtracting (i_l - i_m) dk from off_c first keeps the small
            # delta accurate when i_l = i_m + 1.
            offset_l = (off_c - (il_c - im_c) * self.dk) + delta_logk[crossed]
            dln_p[crossed] = (
                (self.log_plin[il_c] - self.log_plin[im_c + 1])
                + d_to_next_knot * self.slopes[im_c]
                + offset_l * self.slopes[il_c]
            )
        return log_pm, dln_p, slope_m


# ---------------------------------------------------------------------------
# The producer
# ---------------------------------------------------------------------------

class TreeBispectrumProducer:
    """Compute and cache the table of ln B_tree on the axes (z, ln r, ln u, v).

    The producer keeps the four axes, the settings, the geometry of the
    triangles (_triangle_geometry), and the last table that prepare
    computed, with its key: a cache of one entry. prepare checks the
    settings and the axes again at each call, so a change of an attribute
    after __init__ is checked before any calculation.

    Two modes of the dependence on redshift, growth_mode (README, section
    How the table is filled):
      - "factorized", the default: one slice ln B_tree(0, r, u, v) at z = 0,
        then ln B(z) = ln B(0) + 4 ln D(z), with the growth factor D(z) of
        the inputs. It is exact when the growth does not depend on k.
      - "evolving": each slice from its own P_lin(k, z), interpolated in
        ln P linearly in z between the background redshifts. It keeps a
        dependence of the growth on k, such as that of massive neutrinos,
        and costs one slice per redshift.

    Thread safety: one thread at a time per producer, because prepare
    changes its attributes.
    """

    def __init__(
        self,
        z=None,                              # z axis [nz], or None
        logk=None,                           # ln r axis [nk], or None
        logu=None,                           # ln u axis [nu], or None
        v=None,                              # v axis [nv], or None
        boost: int = 1,                      # boost of the table, >= 1
        domain: str = "error",               # "error" or "clamp"
        block_size: int = DEFAULT_BLOCK_SIZE,# most triangles in one chunk
        lambda_cutoff: float = DEFAULT_LAMBDA_CUTOFF,  # Lambda [h/Mpc]
        growth_mode: str = "factorized",     # "factorized" or "evolving"
    ) -> None:
        """Check the four axes of the table and the settings, and keep them.

        Side effects: sets the attributes z, logk, logu, v (checked copies),
        boost, block_size, domain, growth_mode and lambda_cutoff, and the
        records of the check (_checked_axis_objects, _checked_axes). The
        caches _latest_cache and _geometry start empty, as None.

        Arguments:
          z             = redshifts of the table, evenly spaced, z >= 0 [nz].
                          None gives 49 points on [0, 3.1].
          logk          = ln r, with r = k_m in h/Mpc, evenly spaced [nk].
                          None gives 193 points on [-18, 12].
          logu          = ln u, with u = k_s/k_m <= 1, evenly spaced [nu].
                          None gives 97 points on [-24, 0].
          v             = v = (k_l - k_m)/k_s in [0, 1], evenly spaced [nv].
                          None gives 33 points on [0, 1].
          boost         = the factor by which the table reader of CosmoLike
                          refines the table, at least 1. The producer only
                          stores it in the product, and checks that each
                          refined axis fits a C int.
          domain        = what the table reader of CosmoLike does with a
                          point outside the table: "error" refuses it,
                          "clamp" takes the value at the edge. The producer
                          only stores it, as clamp = 0 or 1.
          block_size    = the most triangles in one call of cudeft.b_mmm or
                          of _eval_corner_chunk, at least 1. It bounds the
                          size of the temporary arrays.
          lambda_cutoff = the cutoff Lambda passed to cudeft.b_mmm [h/Mpc],
                          above 1e-4 and with ln Lambda <= 48. The term "0"
                          does not use it, but b_mmm checks it.
          growth_mode   = "factorized" or "evolving" (see the class).

        Raises:
          ValueError for an invalid axis, count, domain, cutoff or
          growth_mode.
        """
        if z is None:
            z = np.linspace(
                start=0.0,
                stop=DEFAULT_BASELINE_ZMAX,
                num=DEFAULT_BASELINE_NZ,
            )
        if logk is None:
            logk = np.linspace(
                start=DEFAULT_BASELINE_LOGK_MIN,
                stop=DEFAULT_BASELINE_LOGK_MAX,
                num=DEFAULT_BASELINE_NK,
            )
        if logu is None:
            logu = np.linspace(
                start=DEFAULT_BASELINE_LOGU_MIN,
                stop=0.0,
                num=DEFAULT_BASELINE_NU,
            )
        if v is None:
            v = np.linspace(
                start=0.0,
                stop=1.0,
                num=DEFAULT_BASELINE_NV,
            )

        self.boost = _integer(
            value=boost,
            name="baseline boost",
            minimum=1,
        )
        self.block_size = _integer(
            value=block_size,
            name="triangle block size",
            minimum=1,
        )
        if domain not in ("error", "clamp"):
            raise ValueError("Baseline domain must be 'error' or 'clamp'.")
        if growth_mode not in ("factorized", "evolving"):
            raise ValueError(
                "growth_mode must be 'factorized' or 'evolving'."
            )
        self.domain = domain
        self.growth_mode = growth_mode
        self.lambda_cutoff = _validate_lambda_cutoff(lambda_cutoff)

        self.z, self.logk, self.logu, self.v = self._validated_axes(
            z=z,
            logk=logk,
            logu=logu,
            v=v,
        )
        # The records of the check: the four array objects and their
        # fingerprint. prepare compares both to find a change of an axis.
        # _latest_cache will hold (key, result) of the last table, and
        # _geometry (key, geometry) of the last axes.
        self._checked_axis_objects = (self.z, self.logk, self.logu, self.v)
        self._checked_axes = self._axis_key()
        self._latest_cache = None
        self._geometry = None
        self._cache_hits = 0
        self._cache_misses = 0

    def cache_stats(self) -> dict[str, int]:
        """Return cache occupancy and hit/miss counters."""
        return {
            "entries": 0 if self._latest_cache is None else 1,
            "hits": self._cache_hits,
            "misses": self._cache_misses,
        }

    @staticmethod
    def _freeze_payload(record: dict) -> dict:
        """Copy a result dict with read-only array copies for cache storage."""
        frozen = {}
        for key, value in record.items():
            if isinstance(value, np.ndarray):
                arr = np.array(value, dtype=value.dtype, order="C", copy=True)
                arr.setflags(write=False)
                frozen[key] = arr
            elif isinstance(value, dict):
                frozen[key] = TreeBispectrumProducer._freeze_payload(value)
            else:
                frozen[key] = value
        return frozen

    @staticmethod
    def _copy_payload(record: dict) -> dict:
        """Deep-copy a cached result dict into fresh writable arrays and dicts."""
        out = {}
        for key, value in record.items():
            if isinstance(value, np.ndarray):
                out[key] = np.array(value, dtype=value.dtype, order="C", copy=True)
            elif isinstance(value, dict):
                out[key] = TreeBispectrumProducer._copy_payload(value)
            else:
                out[key] = value
        return out

    def _axis_key(self) -> tuple:
        """Return a fingerprint of boost and of the four axes.

        prepare compares it with the fingerprint of the last check. It finds
        a change in place, such as producer.z[0] = 0.5, which keeps the same
        array object. boost is part of the fingerprint, because
        _validated_axes checks boost (n - 1) + 1 against the range of a C
        int.

        Returns:
          tuple (boost, ((shape, dtype, bytes) of z, logk, logu and v)),
          which Python can compare and hash.
        """
        return (
            self.boost,
            tuple(
                (axis.shape, axis.dtype.str, axis.tobytes())
                for axis in (self.z, self.logk, self.logu, self.v)
            ),
        )

    def _validated_axes(
        self,
        z,    # the z axis
        logk, # the ln r axis
        logu, # the ln u axis
        v,    # the v axis
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Check the four axes of the table, and return copies.

        Each axis is 1D, finite, strictly increasing, evenly spaced and has
        at least 4 points (_axis). Besides:
          - z[0] >= 0, and ln u <= 0, so u <= 1;
          - v lies in [0, 1];
          - exp of the first and the last ln r and ln u is finite and
            positive, so u > 0 on the whole axis;
          - boost (n - 1) + 1 fits a C int for each axis: the reader of
            CosmoLike refines an axis of n points to a denser one of
            boost (n - 1) + 1 points.

        Arguments:
          z, logk, logu, v = the four axes: sequences or 1D arrays.

        Returns:
          tuple (z, logk, logu, v) of new C-contiguous float64 arrays.

        Raises:
          ValueError if an axis fails a check.
        """
        z_arr = _axis(values=z, name="baseline z", uniform=True)
        logk_arr = _axis(values=logk, name="baseline logk", uniform=True)
        logu_arr = _axis(values=logu, name="baseline logu", uniform=True)
        v_arr = _axis(values=v, name="baseline v", uniform=True)
        if 0.0 > z_arr[0] or 0.0 < logu_arr[-1]:
            raise ValueError(
                "Baseline coordinates require z >= 0 and logu <= 0."
            )
        if 0.0 > v_arr[0] or 1.0 < v_arr[-1]:
            raise ValueError("Baseline v must lie in [0, 1].")
        for name, axis in (("logk", logk_arr), ("logu", logu_arr)):
            endpoints = np.exp(axis[[0, -1]])
            if np.any(~np.isfinite(endpoints)) or np.any(0.0 >= endpoints):
                raise ValueError(f"Invalid positive baseline exp({name}).")
        for axis in (z_arr, logk_arr, logu_arr, v_arr):
            if C_INT32_MAX < self.boost * (axis.size - 1) + 1:
                raise ValueError("Dense baseline axis exceeds the C range.")
        return z_arr, logk_arr, logu_arr, v_arr

    def _triangle_geometry(self) -> dict:
        """Compute, once per set of axes, the triangles and the two regions.

        The shape of a triangle depends on u and v only, not on r. The angle
        and the factors of F_2 therefore form arrays on the plane [nu, nv],
        of 97 x 33 = 3,201 points with the defaults.

        The function also splits the points [nk, nu, nv] of a slice by their
        sides into the candidates of region 1 and the others (the docstring
        of the module). _eval_tree_slice adds the tests of ln P, which
        depend on the spectrum.

        The cache. self._geometry holds (key, geometry), with the key from
        the bytes of logk, logu and v. A call with the same axes returns the
        stored dictionary.

        Side effects: sets self._geometry.

        Returns:
          dictionary of
            nk, nu, nv, nuv = nu nv, ntri = nk nu nv: the counts;
            logu_uv, u_uv, v_uv: ln u, u and v at each point of the plane
              [nuv];
            delta_logk_uv: ln(1 + u v) = ln(k_l/k_m) [nuv];
            log1p_u_uv: ln(1 + u) = ln((k_m + k_s)/k_m) [nuv];
            k2_theta_uv: the angle theta between k_m and k_s [rad] [nuv];
            reg_sm_uv, reg_sl_uv, f2_ml_over_u2_uv: the factors of F_2
              (step 3 of the code) [nuv];
            geom_physical_indices, geom_corner_indices: the flat indices
              (ik nu + iu) nv + iv of the candidates of region 1 and of the
              other points, ntri indices together.
        """
        key = tuple(
            (axis.shape, axis.dtype.str, axis.tobytes())
            for axis in (self.logk, self.logu, self.v)
        )
        previous = self._geometry
        if previous is not None and key == previous[0]:
            return previous[1]

        nk = self.logk.size
        nu = self.logu.size
        nv = self.v.size
        nuv = nu * nv

        # --- 1. THE PLANE OF SHAPES [nu, nv] ---
        # v runs fastest, as in the table. np.broadcast_to repeats ln u along
        # v, and v along ln u, as read-only views without copies.
        # np.log1p(x) = ln(1 + x) keeps its digits for small x, where 1 + x
        # would round: delta_logk_2d = ln(k_l/k_m) and
        # log1p_u_2d = ln((k_m + k_s)/k_m).
        logu_2d = np.broadcast_to(self.logu[:, None], (nu, nv))
        v_2d = np.broadcast_to(self.v[None, :], (nu, nv))
        u_2d = np.exp(logu_2d)
        uv_2d = u_2d * v_2d
        one_plus_uv = 1.0 + uv_2d
        delta_logk_2d = np.log1p(uv_2d)
        log1p_u_2d = np.log1p(u_2d)

        # --- 2. THE ANGLE ---
        # b_mmm closes the triangle with k3 = -k1 - k2. With k1 = k_m = r,
        # k2 = k_s = u r and |k3| = k_l = (1 + u v) r,
        #   k3^2 = k1^2 + k2^2 + 2 k1 k2 cos(theta)
        # gives the cosine of the angle theta between k_s and k_m, with no
        # cancellation:
        #   cos_sm = v + 0.5 u (v^2 - 1).
        # Example: u = 1 and v = 0, the equilateral triangle, give
        # cos_sm = -1/2 and theta = 2 pi/3. np.clip keeps a cosine that
        # rounding puts just outside [-1, 1] from giving NaN in np.arccos.
        v_sq = v_2d * v_2d
        cos_sm = v_2d + 0.5 * u_2d * (v_sq - 1.0)
        k2_theta = np.arccos(np.clip(cos_sm, -1.0, 1.0))

        # --- 3. THE FACTORS OF F_2 ---
        # The three kernels in a form that stays finite as u -> 0:
        #   F_2(k_s, k_m) = reg_sm + v/(2u),
        #   F_2(k_s, k_l) = reg_sl - v/(2u),
        #   F_2(k_m, k_l) = u^2 f2_ml_over_u2.
        # _eval_corner_chunk combines the two terms v/(2u). It computes
        # F_2(k_m, k_l) P_l/P_s as f2_ml_over_u2 exp(2 ln u + ln P_l - ln P_s),
        # so neither u^2 underflows nor P_l/P_s overflows alone.
        #   - cos_sl is the cosine between k_s and k_l.
        #   - delta_tilde = (1 + cos_ml)/u^2, with cos_ml the cosine between
        #     k_m and k_l. cos_ml -> -1 as u -> 0, and delta_tilde stays
        #     finite.
        cos_sl = -(v_2d + 0.5 * u_2d * (1.0 + v_sq)) / one_plus_uv
        delta_tilde = 0.5 * (1.0 - v_sq) / one_plus_uv
        f2_ml_over_u2 = (
            (1.0 / (2.0 * one_plus_uv)) * (F2_ML_LEAD * (1.0 - v_sq) - v_sq)
            + (u_2d * u_2d) * (
                F2_QUAD * delta_tilde * delta_tilde
                + 0.5 * delta_tilde * v_sq / one_plus_uv
            )
        )
        reg_sm = (
            F2_CONST
            + 0.25 * (v_sq - 1.0)
            + 0.5 * u_2d * cos_sm
            + F2_QUAD * cos_sm * cos_sm
        )
        reg_sl = (
            F2_CONST
            - 0.25 * (1.0 + v_sq)
            + 0.5 * (u_2d / one_plus_uv) * cos_sl
            + F2_QUAD * cos_sl * cos_sl
        )

        # --- 4. THE TWO REGIONS, BY THE SIDES ---
        # The candidates of region 1 have u >= 1e-4, k_s > 1e-5 h/Mpc, and
        # |ln k| <= 40 for k_m, k_s, k_l and k_m + k_s. The ln k of the sides
        # are arrays [nk, nu, nv], from ln r [nk, 1, 1] and the plane
        # [1, nu, nv] by broadcasting. ln(k_m + k_s) = ln r + ln(1 + u) is
        # the largest momentum that check_continuation of source/structs.c
        # reads for the term "0", the largest k1 + k2.
        #
        # ravel(order="C") flattens the mask in the order of the table, and
        # np.flatnonzero gives the indices of its True values. Example with
        # the defaults: nuv = 3,201, so the flat index 6,403 is ik = 2,
        # iu = 0 and iv = 1.
        logk_m_3d = self.logk[:, None, None]
        logk_s_3d = logk_m_3d + logu_2d[None, :, :]
        logk_l_3d = logk_m_3d + delta_logk_2d[None, :, :]
        logk_sum_3d = logk_m_3d + log1p_u_2d[None, :, :]

        geom_physical_3d = (
            (CUDEFT_MIN_U <= u_2d[None, :, :])
            & (LOG_CUDEFT_MIN_KS < logk_s_3d)
            & (CUDEFT_MAX_ABS_LOGK >= np.abs(logk_m_3d))
            & (CUDEFT_MAX_ABS_LOGK >= np.abs(logk_s_3d))
            & (CUDEFT_MAX_ABS_LOGK >= np.abs(logk_l_3d))
            & (CUDEFT_MAX_ABS_LOGK >= np.abs(logk_sum_3d))
        )
        geom_physical_flat = geom_physical_3d.ravel(order="C")
        geom_physical_indices = np.flatnonzero(geom_physical_flat)
        geom_corner_indices = np.flatnonzero(~geom_physical_flat)

        # Each array of the plane is stored flat [nuv], at iu nv + iv.
        geom = {
            "nk": nk,
            "nu": nu,
            "nv": nv,
            "nuv": nuv,
            "ntri": nk * nuv,
            "logu_uv": np.ascontiguousarray(logu_2d.ravel(order="C")),
            "u_uv": np.ascontiguousarray(u_2d.ravel(order="C")),
            "v_uv": np.ascontiguousarray(v_2d.ravel(order="C")),
            "delta_logk_uv": np.ascontiguousarray(
                delta_logk_2d.ravel(order="C")
            ),
            "log1p_u_uv": np.ascontiguousarray(log1p_u_2d.ravel(order="C")),
            "k2_theta_uv": np.ascontiguousarray(k2_theta.ravel(order="C")),
            "reg_sm_uv": np.ascontiguousarray(reg_sm.ravel(order="C")),
            "reg_sl_uv": np.ascontiguousarray(reg_sl.ravel(order="C")),
            "f2_ml_over_u2_uv": np.ascontiguousarray(
                f2_ml_over_u2.ravel(order="C")
            ),
            "geom_physical_indices": geom_physical_indices,
            "geom_corner_indices": geom_corner_indices,
        }
        self._geometry = (key, geom)
        return geom

    def _eval_corner_chunk(
        self,
        spec: _LogLinearSpectrum, # P_lin of this redshift
        geometry: dict,           # the result of _triangle_geometry
        flat_indices: np.ndarray, # triangles of the slice [n]
    ) -> np.ndarray:
        """Compute ln B_tree of region 2, with the form without cancellation.

        P_s, P_m and P_l are the spectra at the three sides, and
        Delta = ln P_l - ln P_m is a step in ln P. Do not confuse it with
        delta = ln(k_l/k_m), a step in ln k (eval_logp_and_diff). Then

            ln B_tree = ln 2 + ln P_s + ln P_m + ln(bracket),
            bracket   = reg_sm + reg_sl e^Delta - (v/2) (e^Delta - 1)/u
                        + f2_ml_over_u2 e^(2 ln u + ln P_l - ln P_s).

        This is B_tree = 2 [F_2(s, m) P_s P_m + F_2(s, l) P_s P_l +
        F_2(m, l) P_m P_l] with P_s P_m factored out (README, FAQ: How does
        cudeft_bispectrum handle ultra-squeezed triangles?):
          - F_2(s, m) = reg_sm + v/(2u) and F_2(s, l) = reg_sl - v/(2u).
            Their two terms v/(2u) combine into -(v/2) (e^Delta - 1)/u,
            which stays finite as u -> 0.
          - np.expm1(x) = e^x - 1 keeps its digits for small x, and Delta
            comes from eval_logp_and_diff, without the difference of two
            large logarithms.
          - F_2(m, l) = u^2 f2_ml_over_u2 vanishes as u^2. The factor u^2
            goes into the exponential with P_l/P_s, so neither underflows
            nor overflows alone.

        The spectra come from the same table and rule as in cudeft.b_mmm.

        Arguments:
          spec         = the table of P_lin of this redshift.
          geometry     = the dictionary of _triangle_geometry.
          flat_indices = flat indices (ik nu + iu) nv + iv of triangles of
                         the slice, each in [0, ntri) [n].

        Returns:
          ln B_tree, B in (Mpc/h)^6, a float64 array [n].

        Raises:
          ValueError if the bracket is not finite or not positive, so that
          ln B does not exist, or if ln B is not finite.
        """
        # The triangles: ik = index // nuv is the row of ln r, and
        # index % nuv the point of the plane. The sides: k_m = r, k_s = u r
        # and k_l = r e^delta, with delta = ln(1 + u v) (delta_logk_c).
        # eval_logp_and_diff gives P_l through Delta = ln P_l - ln P_m.
        nuv = geometry["nuv"]
        k_idx = flat_indices // nuv
        uv_idx = flat_indices % nuv

        logk_m = self.logk[k_idx]
        logu_c = geometry["logu_uv"][uv_idx]
        u_c = geometry["u_uv"][uv_idx]
        v_c = geometry["v_uv"][uv_idx]
        delta_logk_c = geometry["delta_logk_uv"][uv_idx]
        reg_sm_c = geometry["reg_sm_uv"][uv_idx]
        reg_sl_c = geometry["reg_sl_uv"][uv_idx]
        f2_ml_over_u2_c = geometry["f2_ml_over_u2_uv"][uv_idx]

        log_pm, dln_p, slope_m = spec.eval_logp_and_diff(
            logk=logk_m,
            delta_logk=delta_logk_c,
        )
        log_pl = log_pm + dln_p
        log_ps = spec.eval_logp(logk=logk_m + logu_c)

        # expm1_over_u = (e^Delta - 1)/u. _validated_axes guarantees exp(logu) > 0,
        # so u_c is strictly positive on the entire table.
        expm1_over_u = np.expm1(dln_p) / u_c
        ml_term = f2_ml_over_u2_c * np.exp(2.0 * logu_c + log_pl - log_ps)
        bracket = (
            reg_sm_c
            + reg_sl_c * np.exp(dln_p)
            - 0.5 * v_c * expm1_over_u
            + ml_term
        )
        if np.any(~np.isfinite(bracket)) or np.any(0.0 >= bracket):
            raise ValueError(
                "Tree-level bispectrum must be finite and strictly positive "
                "on all corner triangles to store ln B."
            )
        log_b = LN_TWO + log_ps + log_pm + np.log(bracket)
        if np.any(~np.isfinite(log_b)):
            raise ValueError(
                "Non-finite ln B_tree encountered on corner triangles."
            )
        return log_b

    def _eval_tree_slice(
        self,
        spec: _LogLinearSpectrum, # P_lin of this redshift
        geometry: dict,           # the result of _triangle_geometry
        out_slice: np.ndarray,    # output: ln B of the slice [nk nu nv]
    ) -> tuple[int, int]:
        """Fill one slice [nk, nu, nv] of the table: ln B_tree at one z.

        The steps:
          1. The regions. If the table of P_lin fails the bounds of b_mmm
             (table_ok_for_cudeft), every triangle goes to region 2.
             Otherwise a candidate of _triangle_geometry stays in region 1
             if ln P lies in [-300, 48] at its three sides and ln P <= 48 at
             k_m + k_s. The other candidates join region 2.
          2. Region 1: cudeft.b_mmm(..., term="0"), in chunks.
          3. Region 2: _eval_corner_chunk, in chunks.
        A chunk holds at most block_size triangles, which bounds the size of
        the temporary arrays. Each triangle belongs to one region, so each
        value of the slice is written once.

        Arguments:
          spec      = the table of P_lin of this redshift.
          geometry  = the dictionary of _triangle_geometry.
          out_slice = output: ln B_tree, B in (Mpc/h)^6, written in place,
                      float64 [nk nu nv]. It may be a view into the table of
                      all redshifts.

        Returns:
          tuple (n_cudeft, n_corner): the numbers of triangles of region 1
          and of region 2.

        Raises:
          ValueError if a value of B_tree is not finite or not positive, or
          if cudeft.b_mmm refuses the request.
        """
        # --- 1. THE REGIONS ---
        nuv = geometry["nuv"]
        ntri = geometry["ntri"]
        if not spec.table_ok_for_cudeft:
            phys_indices = np.empty(0, dtype=np.intp)
            corner_indices = np.arange(ntri, dtype=np.intp)
        else:
            cand = geometry["geom_physical_indices"]
            if 0 == cand.size:
                phys_indices = cand
                corner_indices = geometry["geom_corner_indices"]
            else:
                # The tests of ln P, which depend on the spectrum. power_ok
                # holds one bool per candidate.
                #   - ln P >= CUDEFT_MIN_LOGP at each side, so that no
                #     product P_i P_j underflows.
                #   - ln P <= CUDEFT_MAX_LOGP at each side and at k_m + k_s,
                #     a margin below the limit 50 of check_continuation of
                #     source/structs.c. It refuses a call whose line below
                #     the first row passes ln P = 50 at the shortest side,
                #     or whose line above the last row passes it at the
                #     largest k1 + k2 = k_m + k_s.
                k_cand = cand // nuv
                uv_cand = cand % nuv
                logk_m_cand = self.logk[k_cand]
                logk_s_cand = logk_m_cand + geometry["logu_uv"][uv_cand]
                logk_l_cand = logk_m_cand + geometry["delta_logk_uv"][uv_cand]
                logk_sum_cand = logk_m_cand + geometry["log1p_u_uv"][uv_cand]

                log_pm_cand = spec.eval_logp(logk=logk_m_cand)
                log_ps_cand = spec.eval_logp(logk=logk_s_cand)
                log_pl_cand = spec.eval_logp(logk=logk_l_cand)
                log_psum_cand = spec.eval_logp(logk=logk_sum_cand)

                power_ok = (
                    (CUDEFT_MAX_LOGP >= log_pm_cand)
                    & (CUDEFT_MIN_LOGP <= log_pm_cand)
                    & (CUDEFT_MAX_LOGP >= log_ps_cand)
                    & (CUDEFT_MIN_LOGP <= log_ps_cand)
                    & (CUDEFT_MAX_LOGP >= log_pl_cand)
                    & (CUDEFT_MIN_LOGP <= log_pl_cand)
                    & (CUDEFT_MAX_LOGP >= log_psum_cand)
                )
                if bool(np.all(power_ok)):
                    phys_indices = cand
                    corner_indices = geometry["geom_corner_indices"]
                else:
                    phys_indices = cand[power_ok]
                    extra_corner = cand[~power_ok]
                    corner_indices = np.concatenate(
                        (geometry["geom_corner_indices"], extra_corner)
                    )

        # --- 2. REGION 1, WITH cudeft.b_mmm ---
        # One iteration: one chunk, phys_indices[start:stop]. It decodes the
        # row ik = index // nuv and the point of the plane index % nuv, and
        # calls b_mmm with k1 = k_m = r, k2 = k_s = u r and the angle theta
        # between them. It writes ln B into out_slice at the same indices.
        # device="cpu": b_mmm runs on the processor.
        phys_count = phys_indices.size
        for start in range(0, phys_count, self.block_size):
            stop = min(start + self.block_size, phys_count)
            chunk = phys_indices[start:stop]
            k_chunk = chunk // nuv
            uv_chunk = chunk % nuv
            logk1 = self.logk[k_chunk]
            logk2 = logk1 + geometry["logu_uv"][uv_chunk]
            k2_theta = geometry["k2_theta_uv"][uv_chunk]
            b_values = cudeft.b_mmm(
                logk1_eval=logk1,
                logk2_eval=logk2,
                k2_theta_eval=k2_theta,
                log_plin=spec.log_plin,
                log_klin=spec.log_klin,
                lambda_=self.lambda_cutoff,
                term="0",
                device="cpu",
            )
            if np.any(~np.isfinite(b_values)) or np.any(0.0 >= b_values):
                raise ValueError(
                    "Tree-level bispectrum from cudeft.b_mmm must be finite "
                    "and strictly positive to store ln B."
                )
            out_slice[chunk] = np.log(b_values)

        # --- 3. REGION 2, WITH THE FORM WITHOUT CANCELLATION ---
        # One iteration: one chunk, corner_indices[start:stop], which
        # _eval_corner_chunk computes and out_slice receives. A last check
        # covers the whole slice.
        corner_count = corner_indices.size
        for start in range(0, corner_count, self.block_size):
            stop = min(start + self.block_size, corner_count)
            chunk = corner_indices[start:stop]
            out_slice[chunk] = self._eval_corner_chunk(
                spec=spec,
                geometry=geometry,
                flat_indices=chunk,
            )

        if np.any(~np.isfinite(out_slice)):
            raise ValueError(
                "Prepared tree-level bispectrum slice contains non-finite "
                "values."
            )
        return int(phys_count), int(corner_count)

    def prepare(
        self,
        tables: dict,                  # the inputs, in h-units
        p_linear_zk=None,              # P_lin(k, z) [nz_bg, nk_pow], or None
        native_input_hash: bool = True,# True: digests of the output too
    ) -> dict:
        """Compute the table of ln B_tree, or return the cached one.

        The steps, marked in the code:
          1. Check the settings and the axes again: they may have changed
             since __init__.
          2. Copy the inputs that the mode reads, and compute the key of the
             cache from their SHA-256 digests, the axes, the settings and
             native_input_hash. If the key equals that of the last table,
             return the cached result.
          3. Check the inputs, and put Omega_m(z) on the background
             redshifts.
          4. The table. Mode "factorized": one slice at z = 0, plus
             4 ln D(z) at each redshift of the table. Mode "evolving": one
             slice per redshift, each from its own P_lin(k, z).
          5. The products and the metadata, which also go into the cache.

        The cache. Both cache hits and cache misses return fresh deep copies
        with writable arrays, so a caller that mutates the returned dictionary
        or its arrays never alters the cached entry.

        The inputs in tables, in h-units:
          k                [nk_pow] the rows of P_lin [h/Mpc];
          p_linear0        [nk_pow] P_lin(k, 0) [(Mpc/h)^3], mode
                           "factorized";
          z                [nz_bg] the background redshifts, from 0;
          growth           [nz_bg] D(z), with D(0) = 1, mode "factorized";
          omega_m_z        [n_omega] Omega_m(z), positive;
          omega_m_redshift [n_omega] the redshifts of omega_m_z, optional,
                           by default z;
          p_linear_zk      [nz_bg, nk_pow] P_lin(k, z) [(Mpc/h)^3], mode
                           "evolving", here or as the argument.
        Each mode ignores the entries that it does not read, and they do not
        enter the key.

        Arguments:
          tables            = the dictionary of the inputs above.
          p_linear_zk       = P_lin(k, z) [(Mpc/h)^3] [nz_bg, nk_pow] on the
                              axes (tables["z"], tables["k"]), for the mode
                              "evolving", or None. The mode "factorized"
                              refuses it.
          native_input_hash = True to add the SHA-256 digests of the output
                              arrays to the metadata, as
                              native_input_sha256. It costs a second pass
                              over the table.

        Returns:
          dictionary of
            native: the axes z, logk, logu and v (copies), log_bispectrum
              (ln B, B in (Mpc/h)^6, flat [nz nk nu nv]), boost, and clamp
              (0 for "error", 1 for "clamp");
            metadata: the settings, the numbers of triangles of the two
              regions, and the digests;
            background_z [nz_bg] and background_omega_m_z [nz_bg].
          The keys are those of the block bihalofit of CosmoLike Core with
          baseline_mode: table (README, section Products and CosmoLike 3PCF
          handoff). Its default, baseline_mode: fit, puts fit curves into
          native in place of log_bispectrum.

        Side effects: rewrites boost, block_size and lambda_cutoff with
        their checked values. Sets _latest_cache, and _geometry for new
        axes. If an axis changed, replaces the four axes with checked copies
        and renews _checked_axis_objects and _checked_axes.

        Raises:
          ValueError for a missing input, a masked array, a value that is
          not finite or not positive, a wrong shape, the argument
          p_linear_zk in the mode "factorized", p_linear_zk both as the
          argument and in tables, a table that reaches beyond the last
          background redshift,
          Omega_m(z) that does not cover the background redshifts,
          D(0) != 1, or a value of B_tree that is not finite or not
          positive.
        """
        # --- 1. THE SETTINGS AND THE AXES, CHECKED AGAIN ---
        # A caller may change an attribute after __init__. The axes are
        # checked again if one of them is another object or has other bytes.
        if not isinstance(native_input_hash, (bool, np.bool_)):
            raise ValueError("native_input_hash must be a boolean.")
        if self.domain not in ("error", "clamp"):
            raise ValueError("Baseline domain must be 'error' or 'clamp'.")
        if self.growth_mode not in ("factorized", "evolving"):
            raise ValueError(
                "growth_mode must be 'factorized' or 'evolving'."
            )

        self.boost = _integer(
            value=self.boost,
            name="baseline boost",
            minimum=1,
        )
        self.block_size = _integer(
            value=self.block_size,
            name="triangle block size",
            minimum=1,
        )
        self.lambda_cutoff = _validate_lambda_cutoff(self.lambda_cutoff)
        axes = (self.z, self.logk, self.logu, self.v)
        if (
            any(x is not y for x, y in zip(axes, self._checked_axis_objects))
            or self._axis_key() != self._checked_axes
        ):
            self.z, self.logk, self.logu, self.v = self._validated_axes(*axes)
            self._checked_axis_objects = (self.z, self.logk, self.logu, self.v)
            self._checked_axes = self._axis_key()

        # --- 2. THE INPUTS AND THE KEY OF THE CACHE ---
        # Each input that the mode reads becomes a float64 copy in C order,
        # so a list and an array of equal values give equal digests, and a
        # later change of the caller's arrays does not reach the copies.
        arrays = {}
        common_required = ("k", "z", "omega_m_z")
        for name in common_required:
            if name not in tables:
                raise ValueError(
                    f"Supplied tree-bispectrum inputs lack {name}."
                )
            _reject_masked(tables[name], name)
            arrays[name] = np.array(
                tables[name],
                dtype=np.float64,
                order="C",
                copy=True,
            )

        omega_m_redshift = tables.get("omega_m_redshift", tables["z"])
        _reject_masked(omega_m_redshift, "omega_m_redshift")
        arrays["omega_m_redshift"] = np.array(
            omega_m_redshift,
            dtype=np.float64,
            order="C",
            copy=True,
        )

        if "factorized" == self.growth_mode:
            if p_linear_zk is not None:
                raise ValueError(
                    "p_linear_zk is only used when growth_mode='evolving'."
                )
            for name in ("p_linear0", "growth"):
                if name not in tables:
                    raise ValueError(
                        f"Factorized tree-bispectrum inputs lack {name}."
                    )
                _reject_masked(tables[name], name)
                arrays[name] = np.array(
                    tables[name],
                    dtype=np.float64,
                    order="C",
                    copy=True,
                )
        else:
            has_kw = p_linear_zk is not None
            has_key = (
                "p_linear_zk" in tables
                and tables["p_linear_zk"] is not None
            )
            if has_kw and has_key:
                raise ValueError(
                    "Supply p_linear_zk either as an argument or in tables, "
                    "not both."
                )
            if not has_kw and not has_key:
                raise ValueError(
                    "growth_mode='evolving' requires p_linear_zk of shape "
                    "[nz_bg, nk_pow]."
                )
            evolving_source = p_linear_zk if has_kw else tables["p_linear_zk"]
            _reject_masked(evolving_source, "p_linear_zk")
            arrays["p_linear_zk"] = np.array(
                evolving_source,
                dtype=np.float64,
                order="C",
                copy=True,
            )

        # The key: the digests of the inputs, of the four axes and of the
        # settings, as one JSON text, and native_input_hash, which changes
        # the metadata of the result. A hit returns a fresh deep copy so
        # caller mutations never alter the cached arrays or dictionaries.
        controls = {
            "growth_mode": self.growth_mode,
            "lambda_cutoff": float(self.lambda_cutoff),
            "baseline_boost": int(self.boost),
            "domain": self.domain,
            "block_size": int(self.block_size),
        }
        all_inputs = dict(arrays)
        all_inputs.update(
            {
                "output_z": self.z,
                "output_logk": self.logk,
                "output_logu": self.logu,
                "output_v": self.v,
            }
        )
        hashes = input_hashes(arrays=all_inputs, settings=controls)
        key = (
            json.dumps(hashes, sort_keys=True),
            bool(native_input_hash),
        )
        latest = self._latest_cache
        if latest is not None and key == latest[0]:
            self._cache_hits += 1
            return self._copy_payload(latest[1])
        self._cache_misses += 1

        # --- 3. THE CHECKS OF THE INPUTS ---
        # They run after a miss only: the inputs of a hit are those of the
        # last table, which passed them. The rows of P_lin, the background
        # redshifts and the redshifts of Omega_m must increase, but need not
        # be evenly spaced. np.interp puts Omega_m(z) on the background
        # redshifts, linearly in z.
        k_axis = _axis(
            values=arrays["k"],
            name="power k",
            minimum=MIN_SPECTRUM_NODES,
        )
        bg_z = _axis(
            values=arrays["z"],
            name="background z",
            minimum=MIN_SPECTRUM_NODES,
        )
        if 0.0 >= k_axis[0] or 0.0 != bg_z[0]:
            raise ValueError(
                "Require k > 0 and background z starting at 0."
            )
        if self.z[-1] > bg_z[-1]:
            raise ValueError(
                "Baseline table extends beyond the background redshift range."
            )
        omega_z = _axis(
            values=arrays["omega_m_redshift"],
            name="Omega_m redshift",
            minimum=MIN_SPECTRUM_NODES,
        )
        omega_m_z = _values(
            values=arrays["omega_m_z"],
            shape=omega_z.shape,
            name="omega_m_z",
            positive=True,
        )
        if omega_z[0] > bg_z[0] or omega_z[-1] < bg_z[-1]:
            raise ValueError(
                "Omega_m samples must cover the whole background."
            )
        if np.array_equal(omega_z, bg_z):
            background_omega_m_z = omega_m_z.copy()
        else:
            background_omega_m_z = np.ascontiguousarray(
                np.interp(bg_z, omega_z, omega_m_z),
                dtype=np.float64,
            )
        if (
            not np.all(np.isfinite(background_omega_m_z))
            or np.any(0.0 >= background_omega_m_z)
        ):
            raise ValueError(
                "Interpolated Omega_m must be finite and positive."
            )

        # --- 4. THE TABLE ---
        # log_bispectrum [nz_out ntri] holds the slices one after the other:
        # slice row is log_bispectrum[row ntri : (row + 1) ntri].
        geometry = self._triangle_geometry()
        nz_out = self.z.size
        ntri = geometry["ntri"]
        log_bispectrum = np.empty(
            nz_out * ntri,
            dtype=np.float64,
            order="C",
        )

        total_cudeft = 0
        total_corner = 0

        if "factorized" == self.growth_mode:
            p_linear0 = _values(
                values=arrays["p_linear0"],
                shape=k_axis.shape,
                name="p_linear0",
                positive=True,
            )
            growth = _values(
                values=arrays["growth"],
                shape=bg_z.shape,
                name="growth",
                positive=True,
            )
            if GROWTH_ZERO_TOL < abs(float(growth[0]) - 1.0):
                raise ValueError("Growth must be normalized to D(0) = 1.")

            # The mode "factorized": the slice ln B(0) [ntri] at z = 0, then
            # ln D at the redshifts of the table, linear in z between the
            # background redshifts (np.interp).
            log_klin, log_plin0 = _prepare_uniform_logk_table(
                k=k_axis,
                log_p=np.log(p_linear0),
            )
            spec0 = _LogLinearSpectrum(log_klin=log_klin, log_plin=log_plin0)
            log_b0 = np.empty(ntri, dtype=np.float64, order="C")
            total_cudeft, total_corner = self._eval_tree_slice(
                spec=spec0,
                geometry=geometry,
                out_slice=log_b0,
            )

            log_growth_bg = np.log(growth)
            if np.array_equal(self.z, bg_z):
                log_growth_out = log_growth_bg
            else:
                log_growth_out = np.interp(self.z, bg_z, log_growth_bg)

            # One iteration: one redshift of the table. B(z) = B(0) D(z)^4,
            # so ln B(z) = ln B(0) + 4 ln D(z). np.add(a, b, out=view) writes
            # the sum straight into slice row of the flat table, without a
            # temporary array.
            for row in range(nz_out):
                offset = 4.0 * float(log_growth_out[row])
                np.add(
                    log_b0,
                    offset,
                    out=log_bispectrum[row * ntri : (row + 1) * ntri],
                )
        else:
            p_zk = _values(
                values=arrays["p_linear_zk"],
                shape=(bg_z.size, k_axis.size),
                name="p_linear_zk",
                positive=True,
            )
            log_klin, log_p_zk = _prepare_uniform_logk_table(
                k=k_axis,
                log_p=np.log(p_zk),
            )
            # The mode "evolving". One iteration: one redshift z of the
            # table. Its ln P_lin(k, z) is row row of log_p_zk if the two
            # sets of redshifts are equal. Otherwise ln P is interpolated
            # linearly in z between the two bracketing background redshifts:
            #   - when bg_z is evenly spaced (the standard Cobaya and table
            #     case), the interval index follows by O(1) arithmetic;
            #   - for a general strictly increasing bg_z, a single monotonic
            #     cursor advances in O(nz_bg + nz_out) total without search.
            exact_z_match = np.array_equal(self.z, bg_z)
            bg_dz = float(bg_z[-1] - bg_z[0]) / float(bg_z.size - 1)
            bg_uniform = (
                2 >= bg_z.size
                or np.allclose(
                    bg_z,
                    bg_z[0] + np.arange(bg_z.size, dtype=np.float64) * bg_dz,
                    rtol=0.0,
                    atol=1.0e-9 * max(1.0, bg_dz),
                )
            )
            cursor = 0
            for row in range(nz_out):
                if exact_z_match:
                    log_p_slice = log_p_zk[row]
                else:
                    z_val = float(self.z[row])
                    if bg_uniform:
                        idx = int(np.floor((z_val - float(bg_z[0])) / bg_dz))
                        idx = max(0, min(idx, bg_z.size - 2))
                    else:
                        while cursor < bg_z.size - 2 and bg_z[cursor + 1] <= z_val:
                            cursor += 1
                        idx = cursor
                    weight = (z_val - bg_z[idx]) / (bg_z[idx + 1] - bg_z[idx])
                    log_p_slice = log_p_zk[idx] + weight * (
                        log_p_zk[idx + 1] - log_p_zk[idx]
                    )
                spec_z = _LogLinearSpectrum(
                    log_klin=log_klin,
                    log_plin=log_p_slice,
                )
                n_cudeft, n_corner = self._eval_tree_slice(
                    spec=spec_z,
                    geometry=geometry,
                    out_slice=log_bispectrum[row * ntri : (row + 1) * ntri],
                )
                total_cudeft += n_cudeft
                total_corner += n_corner

        # --- 5. THE PRODUCTS ---
        # A last check of the table, then the dictionaries of the result.
        #   - native: copies of the axes, and the table itself;
        #   - metadata (record): the settings and the digests. The counts of
        #     the two regions are those of the one slice at z = 0 in the
        #     mode "factorized", and sums over the slices in "evolving";
        #   - with native_input_hash, the digests of the arrays of native and
        #     of the background, with boost and clamp as their settings.
        if (
            1 != log_bispectrum.ndim
            or nz_out * ntri != log_bispectrum.size
            or np.float64 != log_bispectrum.dtype
            or not log_bispectrum.flags.c_contiguous
            or not log_bispectrum.flags.aligned
            or not np.all(np.isfinite(log_bispectrum))
        ):
            raise ValueError(
                "Prepared log_bispectrum must be a finite 1D C-contiguous "
                "float64 array of length nz * nk * nu * nv."
            )

        native = {
            "z": self.z.copy(),
            "logk": self.logk.copy(),
            "logu": self.logu.copy(),
            "v": self.v.copy(),
            "log_bispectrum": log_bispectrum,
            "boost": int(self.boost),
            "clamp": int("clamp" == self.domain),
        }
        background_z = bg_z.copy()
        record = {
            "model": "SPT tree-level matter bispectrum (cudeft)",
            "table_builder": "cudeft_tree_hybrid",
            "matter_field": "total",
            "growth_mode": self.growth_mode,
            "growth_convention": (
                "P_linear(k, 0) times D(z)^2 (B_tree scales as D(z)^4)"
                if "factorized" == self.growth_mode
                else "per-redshift P_linear(k, z) interpolated in ln P vs z"
            ),
            "omega_m_source": "explicit supplied density-fraction array",
            "coordinates": "z, ln(middle side), ln(short/middle), gap/short",
            "bispectrum_units": "(Mpc/h)^6",
            "domain": self.domain,
            "boost": int(self.boost),
            "cudeft_triangles": int(total_cudeft),
            "corner_triangles": int(total_corner),
            "input_sha256": hashes,
            "controls": controls,
        }
        if native_input_hash:
            native_arrays = {}
            for name, value in native.items():
                if type(value) is np.ndarray:
                    native_arrays[name] = value
            native_arrays["background_z"] = background_z
            native_arrays["background_omega_m_z"] = background_omega_m_z
            record["native_input_sha256"] = input_hashes(
                arrays=native_arrays,
                settings={
                    "boost": int(self.boost),
                    "clamp": native["clamp"],
                },
            )

        result = {
            "native": native,
            "metadata": record,
            "background_z": background_z,
            "background_omega_m_z": background_omega_m_z,
        }
        # Store a frozen read-only copy in the cache and return a fresh
        # writable deep copy to the caller.
        frozen = self._freeze_payload(result)
        self._latest_cache = (key, frozen)
        return self._copy_payload(frozen)
