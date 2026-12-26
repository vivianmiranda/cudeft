"""The EFT matter power spectrum at one or two loops, without Cobaya.

How to read this module
-----------------------
This module computes P_EFT(k, z), the matter power spectrum of the
effective field theory of large-scale structure, from a linear spectrum.
The Cobaya class of cudeft_pk.py reads its inputs from Cobaya and calls
this module; a script without Cobaya can call it directly. Cobaya is the
Python framework for Bayesian analyses that Cocoa uses. Read the module in
this order:

  - EFTPowerProducer.prepare: the whole calculation, in seven stages.
    Start here.
  - EFTPowerProducer._compute_z0_loops: the calls of cudeft.p_mm.
  - PowerSpectrumInterpolator: a spline of the result, with the methods P
    and logP of the interpolators of Cobaya.
  - load_pca_basis and the helpers at the top: the checks and copies of
    the arguments, the cache keys and the caches.

The page python/cudeft/theory/README.md explains the physics and the
options (section The matter power spectrum block, cudeft_pk, and the
sections under it). The functions of the physics are in
python/cudeft/theory/ir_resummation.py.

The terms
---------
  - EFT. Standard perturbation theory (SPT) writes P(k) as the linear
    spectrum P_lin plus loop integrals, which cudeft.p_mm computes. The
    effective field theory of large-scale structure (EFT, or EFTofLSS)
    adds counterterms to them.
  - Counterterm. A known shape in k, such as k^2 P_lin, times a free
    coefficient. The loops include every momentum up to the cutoff Lambda,
    10 h/Mpc by default, and so also momenta where perturbation theory
    fails. The counterterms remove the effect of these momenta and
    describe the effect of small-scale physics on large scales. An
    analysis fits the coefficients to data.
  - The terms of cudeft.p_mm. "1" is the one-loop spectrum P22 + P13, "2"
    the two-loop spectrum, and "quad" the shape of the counterterm c_quad
    with a factor 2: the term is 2 P_quad (source/README.md, equation (7)),
    and counterterm_templates of ir_resummation.py halves it.
  - Growth factor. D(z) is the linear growth factor, with D(0) = 1. Where D
    does not depend on k, P_lin(k, z) = D(z)^2 P_lin(k, 0).
  - BAO and the no-wiggle spectrum. The baryon acoustic oscillations (BAO)
    are wiggles of P_lin(k) with a period of about 0.06 h/Mpc. The
    no-wiggle spectrum P_nw(k) has the broad shape of P_lin without them.
  - IR resummation. Flows of matter on large scales (the infrared, IR)
    damp the wiggles by about exp(-k^2 Sigma^2), with Sigma a distance of
    a few Mpc/h. IR resummation keeps the whole exponential for the
    wiggles, which a loop expansion of fixed order does not.
  - UV completion. Above k_UV/D(z) (the ultraviolet, UV) the EFT is not
    trusted. There the result is the nonlinear spectrum of another model,
    times a factor A(z) that makes the two meet.
  - B-spline. A cubic polynomial on each interval between two knots,
    nonzero on at most four neighboring intervals. The mode "spline" writes
    each coefficient as a sum of B-splines in z.
  - PCA. Principal component analysis. The mode "pca" writes the spline
    coefficients as the first n_pca columns of a matrix U times sampled
    amplitudes gamma. U holds, for example, the eigenvectors of the Fisher
    matrix F = J^T C^-1 J of the coefficients, in the order of decreasing
    eigenvalue: J holds the derivatives of the data with respect to the
    coefficients, and C is the covariance of the data. The first columns
    are then the combinations that the data measure best.

What prepare computes
---------------------
For one table of P_lin(k, 0) and a grid of redshifts z, in the seven
stages that the banners of prepare number:

  1. Check and copy every input.
  2. The loops at z = 0, from the loop cache or from cudeft.p_mm on the
     wavenumbers of the results k_eval_h: the term "1" at one loop, and
     "1", "2" and "quad" at two loops. With IR resummation, each term a
     second time from P_nw.
  3. The output cache: a call whose output is there returns here.
  4. The loops at each z: D(z)^4 times the one loop and quad, D(z)^6
     times the two loops. The kernels of cudeft do not depend on time, so
     a term with m factors P_lin scales as D(z)^(2m), exactly if D does
     not depend on k (python/examples/README.md, section The rescaling and
     the tables). Then IR resummation of each piece.
  5. The coefficients c(z) = c_bg(z) + delta_c(z): a background c_bg,
     fitted or given, plus the sampled deviation delta_c of the mode
     "constant", "spline" or "pca".
  6. P_EFT = P_SPT + sum_a c_a T_a, with P_SPT = P_lin plus the loops and
     the shapes T_a of counterterm_templates, then the UV completion.
  7. The refusal of a P_EFT that is not positive: NonPositivePowerError.

The two caches
--------------
A cache key is the SHA-256 digest of every input of a calculation. SHA-256
maps any sequence of bytes to 256 bits. Equal inputs give equal digests,
and different inputs give different digests in practice. Each cache keeps
at most 8 entries by default. When it is full, it removes the entry used
least recently: a least-recently-used (LRU) cache.

  - The loop cache. Its key covers the table of P_lin(k, 0), the
    wavenumbers of the results and the settings of p_mm; with IR
    resummation also its settings and the four parameters of the
    Eisenstein-Hu fit of the no-wiggle split (cosmo_ir). It keeps the
    results of p_mm and Sigma^2(0). A call that changes only the
    counterterms, the redshifts, D(z) or the UV matching finds its loops
    there and makes no call of p_mm.
  - The output cache. Its key adds every other input of prepare. It keeps
    the final arrays, so a state that comes back, such as A in A -> B -> A,
    costs no calculation while its loops are still in the loop cache.
    Inside Cobaya such a short return never reaches prepare: by default
    each block keeps its last three states (FAQ: Why does cudeft_pk use
    two SHA-256 caches? of the README).

The order of the lookups. Stage 2 looks up the loops before stage 3 looks
up the output, so a call whose loops have left the loop cache computes
them again before it finds its output. A call that raises at stage 7 adds
loops but no output, so such calls can push loops out while the output
stays.

Every array of a result is a new copy, so a caller that writes into it
does not change the cache (section Two-level caching and negative-power
rejection of the README).

Units
-----
EFTPowerProducer works in h-units, as cudeft.p_mm: k in h/Mpc and P in
(Mpc/h)^3, with h = H_0/(100 km/s/Mpc). A PowerSpectrumInterpolator holds
either these units or those of Cobaya, k in 1/Mpc and P in Mpc^3.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import hashlib
import json
from numbers import Real
from pathlib import Path

import numpy as np

from cudeft.theory.ir_resummation import (
    COUNTERTERM_NAMES_1LOOP,
    COUNTERTERM_NAMES_2LOOP,
    DEFAULT_IR_KS,
    DEFAULT_K_NL,
    DEFAULT_R_BAO_H,
    DEFAULT_SPLINE_NB,
    DEFAULT_SPLINE_ZMAX,
    DEFAULT_SPLINE_ZMIN,
    apply_uv_completion,
    assemble_eft_pk,
    bspline_basis,
    fit_background_counterterms,
    ir_damping_sigma2,
    ir_resum_piece,
    nowiggle_spectrum,
)


# The values that the options may take. The units "Mpc" of an interpolator
# mean k in 1/Mpc and P in Mpc^3; "Mpc/h" means k in h/Mpc and P in
# (Mpc/h)^3.
VALID_LOOP_ORDERS = (1, 2)                           # the loop order N
VALID_COUNTERTERM_MODES = ("constant", "spline", "pca")  # forms of delta_c
VALID_DEVICES = ("auto", "cpu", "gpu")               # device of cudeft.p_mm
VALID_INTERP_UNITS = ("Mpc", "Mpc/h")                # units of interpolators
NPZ_PCA_BASIS_KEYS = ("pca_basis", "U", "basis")     # names of U in a .npz

# The defaults of the loops: the wavenumbers of the results, and the cutoff
# and the accuracy of cudeft.p_mm, which are the defaults of p_mm itself.
DEFAULT_LAMBDA_CUTOFF = 10.0   # largest loop momentum Lambda [h/Mpc]
DEFAULT_EVAL_KMIN = 1.0e-3     # first wavenumber of the results [h/Mpc]
DEFAULT_EVAL_KMAX = 5.0        # last wavenumber of the results [h/Mpc]
DEFAULT_EVAL_NK = 96           # number of k, evenly spaced in ln k
DEFAULT_EPSREL = 1.0e-3        # allowed relative error of cudeft.p_mm
DEFAULT_EPSABS = 5.0e-4        # allowed absolute error of cudeft.p_mm
DEFAULT_EPSABS_SCALE = True    # True: epsabs in units of P_lin(k)
DEFAULT_DEVICE = "auto"        # the GPU if has_gpu(), else the processor

# The defaults of IR resummation (section IR resummation of
# python/cudeft/theory/README.md). The no-wiggle split divides P_lin by the
# smooth fit P_EH of Eisenstein and Hu, arXiv:astro-ph/9709112. It then
# removes, from a sine transform of ln(P_lin/P_EH), the band of distances r
# from DEFAULT_IR_R_LO to DEFAULT_IR_R_HI, where the BAO wiggles lie
# (nowiggle_spectrum).
#
# The values DEFAULT_EH_* enter P_EH when the argument cosmo_ir of prepare
# leaves them out; the Cobaya class always passes those of the provider.
DEFAULT_IR_R_LO = 60.0         # first distance of the cut band [Mpc/h]
DEFAULT_IR_R_HI = 220.0        # last distance of the cut band [Mpc/h]
DEFAULT_IR_N_DST = 1024        # points of the sine transform of the split
DEFAULT_IR_N_Q = 192           # Gauss-Legendre points of Sigma^2(0)
DEFAULT_EH_OMEGAM = 0.315      # Omega_m of P_EH
DEFAULT_EH_OMEGAB = 0.049      # Omega_b of P_EH
DEFAULT_EH_H = 0.674           # h = H_0/(100 km/s/Mpc) of P_EH
DEFAULT_EH_NS = 0.965          # spectral index n_s of P_EH

# The defaults of the background fit (section The background counterterms of
# the README), and the wavenumber at which prepare measures D(z) when the
# caller gives no growth. The Cobaya class passes D(z) itself, from
# growth_k in 1/Mpc, so DEFAULT_K_GROWTH_H serves only a call of prepare
# without growth.
DEFAULT_FIT_KMIN = 0.01        # smallest wavenumber of the fit [h/Mpc]
DEFAULT_FIT_LAMBDA = 0.01      # weight lambda of the smoothness term
DEFAULT_K_GROWTH_H = 0.05      # k of D(z) from p_linear_zk [h/Mpc]

# The bounds of the C engine (the docstring of cudeft.p_mm) and the
# tolerances of the checks of this module.
MIN_LOOP_MOMENTUM_H = 1.0e-4   # smallest loop momentum of cudeft [h/Mpc]
MAX_ABS_LOGK = 50.0            # largest |ln k| that cudeft takes
MAX_LOGP = 50.0                # largest ln P_lin that cudeft takes
UNIFORM_LOGK_RTOL = 1.0e-3     # largest |step - first step|/first step
GROWTH_Z0_TOL = 1.0e-6         # rtol and atol of the check D(0) = 1
MIN_AXIS_NODES = 2             # fewest points of an axis of k
MIN_IR_GRID_NODES = 8          # smallest ir_n_dst and ir_n_q
RANGE_CHECK_RTOL = 1.0e-5      # rtol of a query just outside a range
RANGE_CHECK_ATOL = 1.0e-8      # atol of a query just outside a range

# The sizes of the two caches (section Two-level caching and
# negative-power rejection of the README).
DEFAULT_LOOP_CACHE_SIZE = 8    # most entries of the loop cache
DEFAULT_OUTPUT_CACHE_SIZE = 8  # most entries of the output cache


class NonPositivePowerError(ValueError):
    """P_EFT(k, z) has a value that is zero, negative or not finite.

    Large counterterms cause it, because a counterterm such as
    2 pi^2 c (k/k_NL)^2 P_lin can exceed P_lin (FAQ: Why can the mode
    "constant" make P_EFT negative? of python/cudeft/theory/README.md).

    Who raises and catches it. EFTPowerProducer.prepare raises it, and the
    Cobaya class cudeft_pk raises it as well for a ratio of
    baryon_suppression that is not positive. It is a subclass of
    ValueError, so a caller that catches ValueError catches it too.
    cudeft_pk catches it to reject the point when its option
    reject_negative_pk is True.
    """


# ---------------------------------------------------------------------------
# The SciPy import and the checks of the arguments
# ---------------------------------------------------------------------------

def _require_scipy_splines():
    """Import two spline classes of SciPy when a spline is first built.

    The import sits in a function, so importing this module needs NumPy
    only. RectBivariateSpline is a spline of two variables on a rectangular
    grid. InterpolatedUnivariateSpline is a spline of one variable that
    passes through every point.

    Returns:
      tuple (RectBivariateSpline, InterpolatedUnivariateSpline), the two
      classes of scipy.interpolate.

    Raises:
      ModuleNotFoundError if SciPy is not installed.
    """
    try:
        from scipy.interpolate import (
            InterpolatedUnivariateSpline,
            RectBivariateSpline,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "cudeft.theory.cudeft_pk.model requires SciPy "
            "(install with: pip install scipy)."
        ) from exc
    return RectBivariateSpline, InterpolatedUnivariateSpline


def _is_finite_real(value) -> bool:
    """Tell whether a value is one finite real number, and not a bool.

    numbers.Real covers the int and the float of Python and the scalars of
    NumPy, such as np.float64. A bool is an int in Python, so it is refused
    explicitly: True would else count as 1. A string, None and an array,
    also an array of one element, give False.

    Arguments:
      value = the value to test.

    Returns:
      True for a finite real number that is not a bool, else False.
    """
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(value))
    )


def _reject_masked(
    value,      # candidate array or sequence to inspect
    name: str,  # argument name for diagnostics
) -> None:
    """Refuse a masked array of NumPy.

    A masked array (np.ma) marks some of its entries as invalid. np.array
    and np.asarray drop this mask and keep the numbers under it, so the
    invalid entries would enter the calculation as values.

    Arguments:
      value = the argument to test.
      name  = its name, for the message of the error.

    Returns:
      None.

    Raises:
      ValueError if value is a masked array.
    """
    if np.ma.isMaskedArray(value):
        raise ValueError(f"cudeft_pk: {name} cannot be a masked array.")


def _require_bool(
    value,      # candidate Boolean control
    name: str,  # argument name for diagnostics
) -> bool:
    """Give a bool, and refuse every other type.

    A caller can pass a string or a number where a bool is meant, and
    bool("False") is True, because the string is not empty. Only True and
    False pass, of Python or of NumPy (np.bool_).

    Arguments:
      value = the value of the option.
      name  = its name, for the message of the error.

    Returns:
      the value as a bool of Python.

    Raises:
      ValueError if value is not a bool.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"cudeft_pk: {name} must be an explicit bool (got {value!r})."
        )
    return bool(value)


def _require_integer(
    value,         # candidate integer count
    name: str,     # argument name for diagnostics
    minimum: int,  # smallest permitted integer value
) -> int:
    """Give an int of at least minimum that fits a 32-bit C int.

    A float with an integer value, such as 3.0, passes and becomes 3. A bool
    does not pass (_is_finite_real). The bound 2^31 - 1 is the largest
    32-bit C int, the bound of n_calls in cudeft.p_mm; the other counts
    checked here share it.

    Arguments:
      value   = the value of the option.
      name    = its name, for the message of the error.
      minimum = the smallest allowed value.

    Returns:
      the value as an int of Python.

    Raises:
      ValueError if value is not a finite real number, is not an integer,
      is below minimum, or is above 2^31 - 1.
    """
    if (
        not _is_finite_real(value)
        or int(value) != value
        or minimum > value
    ):
        raise ValueError(
            f"cudeft_pk: {name} must be an integer of at least {minimum} "
            f"(got {value!r})."
        )
    if np.iinfo(np.int32).max < value:
        raise ValueError(
            f"cudeft_pk: {name} exceeds the 32-bit C integer range "
            f"(got {value!r})."
        )
    return int(value)


def _require_positive_real(
    value,      # candidate strictly positive scalar
    name: str,  # argument name for diagnostics
) -> float:
    """Give a float that is finite and above 0.

    Arguments:
      value = the value of the option: an int, a float or a NumPy scalar.
      name  = its name, for the message of the error.

    Returns:
      the value as a float of Python.

    Raises:
      ValueError if value is a bool, is not a finite real number, or is 0
      or below.
    """
    if not _is_finite_real(value) or 0.0 >= float(value):
        raise ValueError(
            f"cudeft_pk: {name} must be finite and strictly positive "
            f"(got {value!r})."
        )
    return float(value)


def _require_nonnegative_real(
    value,      # candidate nonnegative scalar
    name: str,  # argument name for diagnostics
) -> float:
    """Give a float that is finite and 0 or above.

    Arguments:
      value = the value of the option: an int, a float or a NumPy scalar.
      name  = its name, for the message of the error.

    Returns:
      the value as a float of Python.

    Raises:
      ValueError if value is a bool, is not a finite real number, or is
      below 0.
    """
    if not _is_finite_real(value) or 0.0 > float(value):
        raise ValueError(
            f"cudeft_pk: {name} must be finite and nonnegative "
            f"(got {value!r})."
        )
    return float(value)


def _axis(
    values,                        # 1D strictly increasing coordinate sequence
    name: str,                     # axis name for diagnostics
    minimum: int = MIN_AXIS_NODES,  # smallest permitted node count
    positive: bool = False,        # True: require all entries > 0
    nonnegative: bool = False,     # True: require all entries >= 0
) -> np.ndarray:
    """Copy a coordinate axis and check it.

    The copy owns its memory, so a later change of the array of the caller
    reaches neither the calculation nor a cache key.

    Arguments:
      values      = the coordinates: a 1D array, a list or another
                    sequence [n].
      name        = the name of the axis, for the message of an error.
      minimum     = the fewest points allowed.
      positive    = True: every coordinate must be above 0.
      nonnegative = True: every coordinate must be 0 or above.

    Returns:
      the new float64 array [n], in one block of memory (order "C").

    Raises:
      ValueError for a masked array, an array without exactly one axis,
      fewer than minimum points, a value that is not finite, coordinates
      that do not increase strictly, or a coordinate that breaks positive
      or nonnegative.
    """
    _reject_masked(values, name)
    axis = np.array(values, dtype=np.float64, order="C", copy=True)
    if 1 != axis.ndim or minimum > axis.size:
        raise ValueError(
            f"cudeft_pk: {name} must be 1D with at least {minimum} nodes "
            f"(got shape {axis.shape})."
        )
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"cudeft_pk: {name} must contain only finite values.")
    if 1 < axis.size and np.any(0.0 >= np.diff(axis)):
        raise ValueError(
            f"cudeft_pk: {name} must be strictly increasing."
        )
    if positive and np.any(0.0 >= axis):
        raise ValueError(f"cudeft_pk: {name} must be strictly positive.")
    if nonnegative and np.any(0.0 > axis):
        raise ValueError(f"cudeft_pk: {name} must be nonnegative.")
    return axis


def _check_uniform_logk(
    k_h: np.ndarray,  # strictly increasing positive wavenumbers [h/Mpc]
    name: str,        # axis name for diagnostics
) -> np.ndarray:
    """Compute ln k, and check its range and its nearly equal steps.

    The C engine finds the row of a wavenumber by arithmetic, from its
    distance to the first row in units of the step, without a search. The
    rows must therefore be evenly spaced in ln k. Here every step may differ
    from the first step by at most UNIFORM_LOGK_RTOL (1e-3) times the first
    step. An axis of two points has one step and passes. |ln k| must also
    be at most MAX_ABS_LOGK (50), the limit of the engine.

    p_mm tests a table in another way (check_spectrum of source/structs.c):
    each row must lie within 1e-3 of the mean step (ROW_TOLERANCE) from its
    place on the even grid between the first and the last row. Neither test
    implies the other. Example: 512 rows whose first step is s, then 255
    steps of s (1 + 9e-4) and 255 of s (1 - 9e-4), pass here; the middle
    row lies 0.23 steps from its place, so p_mm refuses the table.

    p_mm requires the rows of the linear spectrum table to be evenly spaced
    in ln k and checks each row's position against the mean step
    (check_spectrum of source/structs.c, ROW_TOLERANCE = 1e-3):
      |ln k_i - (ln k_0 + i * mean_step)| <= 1e-3 * mean_step,
    with mean_step = (ln k_{n-1} - ln k_0) / (n - 1). Every |ln k_i| must
    also stay within MAX_ABS_LOGK = 50 (check_numbers of source/structs.c).

    Arguments:
      k_h  = the wavenumbers [h/Mpc] [n], already checked by _axis:
             increasing and above 0.
      name = the name of the axis, for the message of an error.

    Returns:
      the new float64 array ln(k_h) [n].

    Raises:
      ValueError if a |ln k| exceeds 50, or if any row deviates from its
      mean-step position by more than 1e-3 times the mean step.
    """
    lnk = _check_logk_bounds(k_h, name)
    if 2 < lnk.size:
        mean_step = float(lnk[-1] - lnk[0]) / float(lnk.size - 1)
        expected = lnk[0] + np.arange(lnk.size, dtype=np.float64) * mean_step
        max_dev = float(np.max(np.abs(lnk - expected)))
        if UNIFORM_LOGK_RTOL * mean_step < max_dev:
            raise ValueError(
                f"cudeft_pk: {name} must be evenly spaced in ln k within "
                f"relative tolerance {UNIFORM_LOGK_RTOL} "
                f"(max relative deviation {max_dev / mean_step:.3e})."
            )
    return lnk


def _check_logk_bounds(
    k_h: np.ndarray,  # strictly increasing positive wavenumbers [h/Mpc]
    name: str,        # axis name for error messages
) -> np.ndarray:
    """Compute ln(k_h) and check |ln k| <= MAX_ABS_LOGK without requiring even steps.

    Arguments:
      k_h  = the wavenumbers [h/Mpc] [n], already checked by _axis:
             increasing and above 0.
      name = the name of the axis, for the message of an error.

    Returns:
      the new float64 array ln(k_h) [n].

    Raises:
      ValueError if any |ln k| exceeds MAX_ABS_LOGK.
    """
    lnk = np.log(k_h)
    if np.any(MAX_ABS_LOGK < np.abs(lnk)):
        raise ValueError(
            f"cudeft_pk: ln({name}) must lie within "
            f"[-{MAX_ABS_LOGK}, {MAX_ABS_LOGK}]."
        )
    return lnk


def _values(
    values,                  # array-like table to copy and validate
    shape: tuple[int, ...],  # required output shape
    name: str,               # name for diagnostics
    positive: bool = False,  # require strictly positive entries when True
) -> np.ndarray:
    """Copy an array of numbers and check its shape and its values.

    Arguments:
      values   = the array, a nested list or another sequence.
      shape    = the shape that the array must have, such as (nz, nk).
      name     = its name, for the message of an error.
      positive = True: every value must be above 0.

    Returns:
      the new float64 array of the given shape, in one block of memory
      (order "C").

    Raises:
      ValueError for a masked array, another shape, a value that is not
      finite, or a value of 0 or below when positive is True.
    """
    _reject_masked(values, name)
    array = np.array(values, dtype=np.float64, order="C", copy=True)
    if shape != array.shape:
        raise ValueError(
            f"cudeft_pk: {name} must have shape {shape} "
            f"(got {array.shape})."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"cudeft_pk: {name} must contain only finite values.")
    if positive and np.any(0.0 >= array):
        raise ValueError(f"cudeft_pk: {name} must be strictly positive.")
    return array


def _loglog_interp_linear(
    log_k_eval: np.ndarray,  # target ln k values [nk_eval]
    log_k_tab: np.ndarray,   # strictly increasing tabulated ln k [nk_tab]
    log_p_tab: np.ndarray,   # tabulated ln P [nk_tab]
) -> np.ndarray:
    """Interpolate ln P on straight lines in ln k, by the rule of the engine.

    Between two rows the value lies on the straight line through them.
    Outside the table the first and the last line continue, so P continues
    as a power law. This is the rule of the C engine (the docstring of
    cudeft.p_mm, paragraph The linear spectrum).

    Arguments:
      log_k_eval = ln k of the results [n_eval].
      log_k_tab  = ln k of the rows, increasing, 2 or more [n_tab].
      log_p_tab  = ln P at the rows [n_tab].

    Returns:
      a new float64 array of ln P at log_k_eval [n_eval].
    """
    # np.interp holds the end values constant outside the table. The two
    # masks below replace those entries by the continued lines.
    out = np.interp(log_k_eval, log_k_tab, log_p_tab)
    lo = log_k_eval < log_k_tab[0]
    if np.any(lo):
        slope_lo = (log_p_tab[1] - log_p_tab[0]) / (log_k_tab[1] - log_k_tab[0])
        out[lo] = log_p_tab[0] + slope_lo * (log_k_eval[lo] - log_k_tab[0])
    hi = log_k_eval > log_k_tab[-1]
    if np.any(hi):
        slope_hi = (log_p_tab[-1] - log_p_tab[-2]) / (
            log_k_tab[-1] - log_k_tab[-2]
        )
        out[hi] = log_p_tab[-1] + slope_hi * (log_k_eval[hi] - log_k_tab[-1])
    return out


def _input_hashes(
    arrays: Mapping[str, np.ndarray],  # named arrays to hash byte-for-byte
    settings: Mapping[str, object],    # JSON-serializable scalar controls
) -> tuple[dict[str, str], str]:
    """Compute the SHA-256 digest of each input and one digest of them all.

    SHA-256 maps any sequence of bytes to 256 bits, written here as 64
    hexadecimal characters. Equal inputs give equal digests, and different
    inputs give different digests in practice, so a digest serves as the
    key of a cache.

    - An array. Its digest covers its shape, its type (dtype.str, such as
      "<f8", a little-endian 64-bit float) and its bytes in C order. The
      same numbers with another shape or type give another digest.
    - The settings. json.dumps writes them as one text with sorted keys, so
      the order in which a dictionary got its keys does not matter.
      allow_nan=False refuses NaN and infinity, which standard JSON cannot
      write.
    - The combined digest is that of the JSON text of all the digests.

    Numbers of equal value with other bytes, such as 0.0 and -0.0, give
    other keys: one calculation more, never a wrong result.

    Arguments:
      arrays   = the arrays, by name. A masked array is refused.
      settings = the settings, by name: numbers, strings, bools, None, and
                 dictionaries of them.

    Returns:
      tuple (digests, combined). digests maps each name of arrays, and the
      name "settings", to its digest; combined is the key of the cache.

    Raises:
      ValueError for a masked array, or for a setting that is NaN or
      infinite.
      TypeError for a setting that json.dumps cannot write, such as a
      np.int64.
    """
    # One iteration: one array, in the order of the sorted names. hashlib
    # reads the header and then the bytes as one stream.
    per_entry: dict[str, str] = {}
    for name in sorted(arrays):
        _reject_masked(arrays[name], name)
        arr = np.ascontiguousarray(arrays[name])
        header = json.dumps(
            {"shape": arr.shape, "dtype": arr.dtype.str},
            sort_keys=True,
        )
        digest = hashlib.sha256(header.encode("utf-8"))
        digest.update(arr.tobytes(order="C"))
        per_entry[name] = digest.hexdigest()
    controls_json = json.dumps(
        settings,
        sort_keys=True,
        allow_nan=False,
    )
    per_entry["settings"] = hashlib.sha256(
        controls_json.encode("utf-8"),
    ).hexdigest()
    combined = hashlib.sha256(
        json.dumps(per_entry, sort_keys=True).encode("utf-8"),
    ).hexdigest()
    return per_entry, combined


def _freeze_dict_arrays(
    record: Mapping[str, object],  # dictionary containing arrays and scalars
) -> dict[str, object]:
    """Copy a dictionary for a cache, with read-only copies of its arrays.

    Each NumPy array becomes a new copy whose flag "writeable" is off, so a
    later write into it raises a ValueError. Nested dictionaries (such as
    metadata and its per-input hash dicts) are copied recursively so callers
    and cached records never share mutable mappings. Other values are kept
    as they are.

    Arguments:
      record = the dictionary of arrays, dictionaries and scalars.

    Returns:
      the new dictionary.
    """
    frozen: dict[str, object] = {}
    for key, value in record.items():
        if isinstance(value, np.ndarray):
            copy = np.array(value, copy=True, order="C")
            copy.setflags(write=False)
            frozen[key] = copy
        elif isinstance(value, dict):
            frozen[key] = _freeze_dict_arrays(value)
        else:
            frozen[key] = value
    return frozen


def _thaw_dict_arrays(
    record: Mapping[str, object],  # frozen dictionary from a cache
) -> dict[str, object]:
    """Deep-copy a frozen dictionary into fresh writable arrays and dicts."""
    out: dict[str, object] = {}
    for key, value in record.items():
        if isinstance(value, np.ndarray):
            out[key] = np.array(value, dtype=value.dtype, order="C", copy=True)
        elif isinstance(value, dict):
            out[key] = _thaw_dict_arrays(value)
        else:
            out[key] = value
    return out


def _lru_get(
    cache: OrderedDict,  # bounded LRU dictionary
    key: str,            # SHA-256 digest key
):
    """Look up a key in an LRU cache, and mark it as the one used last.

    An LRU (least recently used) cache removes, when it is full, the entry
    used least recently. An OrderedDict keeps its keys in order: the first
    key is the one used least recently, and move_to_end puts a key at the
    end, the place of the one used last.

    Arguments:
      cache = the cache, an OrderedDict from digests to entries.
      key   = the digest to look up.

    Returns:
      the entry itself, not a copy, or None if the key is absent.
    """
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _lru_put(
    cache: OrderedDict,  # bounded LRU dictionary
    key: str,            # SHA-256 digest key
    value,               # immutable / frozen cached payload
    maxsize: int,        # maximum entries kept in cache
) -> None:
    """Add an entry to an LRU cache, and keep at most maxsize entries.

    The entry goes to the end, as the one used last. While the cache holds
    more than maxsize entries, popitem(last=False) removes the first one,
    the entry used least recently.

    Arguments:
      cache   = the cache, an OrderedDict from digests to entries.
      key     = the digest of the entry.
      value   = the entry, with read-only arrays (_freeze_dict_arrays).
      maxsize = the most entries that the cache keeps, 1 or more.

    Returns:
      None.
    """
    cache[key] = value
    cache.move_to_end(key)
    while maxsize < len(cache):
        cache.popitem(last=False)


def load_pca_basis(
    source,                             # 2D array-like or path to .npy / .npz
    expected_rows: int | None = None,   # required row count n_ct * n_b
    n_pca: int | None = None,           # leading PCs to retain (None = all)
) -> np.ndarray:
    """Read the matrix U of the mode "pca" and check it.

    In the mode "pca" the spline coefficients c_{a,j} are the first n_pca
    columns of U times the sampled amplitudes gamma_i (section Counterterm
    modes and parameter names of python/cudeft/theory/README.md).

    The rows of U go by coefficient, then by B-spline: coefficient
    a = 0 ... n_ct - 1 at B-spline j = 0 ... n_b - 1 is row a*n_b + j.
    Example at two loops with n_b = 9: rows 0 to 8 hold c_bar_s_sq, rows 9
    to 17 hold c_s1_sq, and row 37 holds c_bar_stoch (a = 4) at the second
    B-spline (j = 1).

    The columns may have any finite values; the Roman example and the tests
    use orthonormal ones.

    Arguments:
      source        = U [rows, columns] as an array or a nested list, or the
                      path (str or Path) of a .npy or .npz file. A .npz
                      file gives the array of the one key among
                      "pca_basis", "U" and "basis" that it holds, or its
                      only array if it holds none of these keys.
      expected_rows = the number of rows that U must have, n_ct*n_b, or
                      None for no check.
      n_pca         = the number of leading columns to keep, 1 or more and
                      at most the columns of U, or None to keep all.

    Returns:
      a new float64 array [rows, n_pca] (all the columns if n_pca is None),
      in one block of memory.

    Raises:
      FileNotFoundError if source is a path that is not a file.
      ValueError for a suffix other than .npy or .npz; a .npz file with two
      or more of the keys, or with none of them and not exactly one array;
      a file that holds Python objects (np.load with allow_pickle=False); a
      masked array; a matrix without two axes or with an empty axis; a
      value that is not finite; a row count other than expected_rows; an
      n_pca that is not an integer of at least 1, or exceeds the columns.
    """
    # Read U from a file, or take the array of the caller. The suffix
    # chooses the reader; a .npz archive is closed again by the with block.
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(
                f"cudeft_pk: PCA basis file not found: {path}"
            )
        suffix = path.suffix.lower()
        if ".npy" == suffix:
            raw = np.load(path, allow_pickle=False)
        elif ".npz" == suffix:
            with np.load(path, allow_pickle=False) as archive:
                matched = [k for k in NPZ_PCA_BASIS_KEYS if k in archive.files]
                if 1 == len(matched):
                    raw = archive[matched[0]]
                elif 1 == len(archive.files) and 0 == len(matched):
                    raw = archive[archive.files[0]]
                else:
                    raise ValueError(
                        f"cudeft_pk: .npz PCA basis {path} must contain one "
                        f"recognized key {NPZ_PCA_BASIS_KEYS} or a single "
                        f"array (found keys {archive.files})."
                    )
        else:
            raise ValueError(
                f"cudeft_pk: pca_basis path must be .npy or .npz "
                f"(got {path.suffix!r})."
            )
    else:
        _reject_masked(source, "pca_basis")
        raw = source

    # Copy U, check its shape and its values, then keep the leading columns.
    basis = np.array(raw, dtype=np.float64, order="C", copy=True)
    if 2 != basis.ndim or 0 == basis.shape[0] or 0 == basis.shape[1]:
        raise ValueError(
            f"cudeft_pk: pca_basis must be a non-empty 2D array "
            f"(got shape {basis.shape})."
        )
    if not np.all(np.isfinite(basis)):
        raise ValueError("cudeft_pk: pca_basis must contain finite values.")
    if expected_rows is not None and expected_rows != basis.shape[0]:
        raise ValueError(
            f"cudeft_pk: pca_basis has {basis.shape[0]} rows, expected "
            f"n_ct * n_spline = {expected_rows}."
        )
    if n_pca is not None:
        n_keep = _require_integer(n_pca, "n_pca", minimum=1)
        if n_keep > basis.shape[1]:
            raise ValueError(
                f"cudeft_pk: requested n_pca={n_keep} exceeds pca_basis "
                f"columns ({basis.shape[1]})."
            )
        basis = np.array(basis[:, :n_keep], dtype=np.float64, order="C", copy=True)
    return basis


# ---------------------------------------------------------------------------
# The interpolator: PowerSpectrumInterpolator
# ---------------------------------------------------------------------------

class PowerSpectrumInterpolator:
    """A spline of ln P(z, k), with the methods P and logP of Cobaya.

    The class holds a cubic spline of ln P on the grid of (z, ln k), a
    RectBivariateSpline of SciPy. Along an axis of fewer than 4 points the
    degree drops to the number of points minus 1. With one redshift it is a
    spline of ln k alone, and a query must ask for that redshift.

    Beyond the table. Between the end of the table (input_kmin or
    input_kmax) and the limit extrap_kmin or extrap_kmax, ln P continues as
    a straight line in ln k: a power law. Its slope is that between the
    first two (or the last two) points of ln k, at the redshift of the
    query. A cubic spline continued beyond its points can bend away; the
    straight line cannot.

    A query outside [kmin, kmax] or [zmin, zmax] raises a ValueError
    (check_ranges).

    The methods P(z, k, grid) and logP(z, k, grid) take the arguments of
    those of Cobaya's PowerSpectrumInterpolator, so a likelihood reads this
    spectrum as it reads the spectra of Cobaya. The attribute islog is
    True, as in Cobaya, because the spline holds ln P.

    Units. The label units names the units of k and P:
      - "Mpc": k in 1/Mpc and P in Mpc^3, the units of Cobaya;
      - "Mpc/h": k in h/Mpc and P in (Mpc/h)^3, the units of cudeft.
    The class converts nothing: the label enters only the messages of the
    errors. EFTPowerProducer.build_interpolator converts.
    """

    def __init__(
        self,
        z,                         # strictly increasing redshifts [nz]
        k,                         # strictly increasing wavenumbers [nk]
        pk,                        # P or ln P (logP True) [nz, nk]
        extrap_kmin: float | None = None,  # lower power-law continuation bound
        extrap_kmax: float | None = None,  # upper power-law continuation bound
        logP: bool = False,        # True: pk already contains ln P(z, k)
        units: str = "Mpc",        # "Mpc" or "Mpc/h"
    ) -> None:
        """Build the spline from copies of the arrays.

        Arguments:
          z           = the redshifts [nz]: 0 or above, increasing, 1 or
                        more.
          k           = the wavenumbers [nk], in the units of units: above
                        0, increasing, 2 or more.
          pk          = P(z, k) [nz, nk], above 0, if logP is False; ln P
                        if logP is True. Finite in both cases.
          extrap_kmin = the lower limit of the power law, or None. A value
                        at or above k[0] counts as None: no continuation
                        below k[0].
          extrap_kmax = the upper limit of the power law, or None. A value
                        at or below k[-1] counts as None.
          logP        = True: pk holds ln P. False: pk holds P.
          units       = "Mpc" or "Mpc/h" (the docstring of the class).

        Raises:
          ValueError for an unknown units, a logP that is not a bool, axes or
          a pk that break the rules above, a limit that is not a finite
          number above 0, or a ln P that is not finite.
          ModuleNotFoundError if SciPy is not installed.
        """
        # Check and copy the arguments. ln_p [nz, nk] is ln P at the nodes.
        if units not in VALID_INTERP_UNITS:
            raise ValueError(
                f"cudeft_pk: units must be one of {VALID_INTERP_UNITS} "
                f"(got {units!r})."
            )
        is_log = _require_bool(logP, "logP")
        z_arr = _axis(z, "z", minimum=1, nonnegative=True)
        k_arr = _axis(k, "k", minimum=MIN_AXIS_NODES, positive=True)
        pk_arr = _values(
            pk,
            shape=(z_arr.size, k_arr.size),
            name="pk",
            positive=(not is_log),
        )
        ln_p = pk_arr if is_log else np.log(pk_arr)
        if not np.all(np.isfinite(ln_p)):
            raise ValueError("cudeft_pk: ln P must be finite at all nodes.")

        # The limits of the power law. A limit inside the table gives no
        # continuation on its side (None).
        emin = None
        if extrap_kmin is not None:
            emin = _require_positive_real(extrap_kmin, "extrap_kmin")
            if emin >= float(k_arr[0]):
                emin = None
        emax = None
        if extrap_kmax is not None:
            emax = _require_positive_real(extrap_kmax, "extrap_kmax")
            if emax <= float(k_arr[-1]):
                emax = None

        RectBivariateSpline, InterpolatedUnivariateSpline = _require_scipy_splines()

        # The attributes of Cobaya's interpolator, with the same names, and
        # the label units.
        self.z = z_arr                # redshifts of the nodes [nz]
        self.k = k_arr                # wavenumbers of the nodes [nk]
        self.zmin = float(z_arr[0])   # smallest z of a query
        self.zmax = float(z_arr[-1])  # largest z of a query
        self.extrap_kmin = emin       # lower limit of the power law, or None
        self.extrap_kmax = emax       # upper limit of the power law, or None
        self.islog = True             # the spline holds ln P
        self.units = units            # "Mpc" or "Mpc/h"

        # The end points of ln k, kept as floats for the power law.
        self._lnk = np.log(k_arr)                    # ln k of the nodes [nk]
        self._lnk_0 = float(self._lnk[0])            # first ln k
        self._lnk_1 = float(self._lnk[1])            # second ln k
        self._lnk_m2 = float(self._lnk[-2])          # second-to-last ln k
        self._lnk_m1 = float(self._lnk[-1])          # last ln k
        self._dlnk_lo = self._lnk_1 - self._lnk_0    # first step of ln k
        self._dlnk_hi = self._lnk_m1 - self._lnk_m2  # last step of ln k

        # The spline. One redshift: a spline of ln k alone. Otherwise a
        # spline on the grid (z, ln k). The degree is 3, or the number of
        # points minus 1 along a shorter axis, because a spline of degree d
        # needs d + 1 points. Both pass through every node (no smoothing).
        # Exactly one of _spline_1d and _spline_2d is None.
        if 1 == z_arr.size:
            ky = min(3, k_arr.size - 1)
            self._spline_1d = InterpolatedUnivariateSpline(
                self._lnk,
                ln_p[0],
                k=ky,
            )
            self._spline_2d = None
        else:
            kx = min(3, z_arr.size - 1)
            ky = min(3, k_arr.size - 1)
            self._spline_2d = RectBivariateSpline(
                z_arr,
                self._lnk,
                ln_p,
                kx=kx,
                ky=ky,
            )
            self._spline_1d = None

    @property
    def input_kmin(self) -> float:
        """The first wavenumber of the table, in the units of units."""
        return float(self.k[0])

    @property
    def input_kmax(self) -> float:
        """The last wavenumber of the table, in the units of units."""
        return float(self.k[-1])

    @property
    def kmin(self) -> float:
        """The smallest k of a query: extrap_kmin, or input_kmin without it."""
        if self.extrap_kmin is None:
            return self.input_kmin
        return float(self.extrap_kmin)

    @property
    def kmax(self) -> float:
        """The largest k of a query: extrap_kmax, or input_kmax without it."""
        if self.extrap_kmax is None:
            return self.input_kmax
        return float(self.extrap_kmax)

    def check_ranges(
        self,
        z,  # redshift scalar or array
        k,  # wavenumber scalar or array
    ) -> None:
        """Refuse a query outside the redshifts and wavenumbers of the spline.

        A value just outside [zmin, zmax] or [kmin, kmax] passes when it is
        within RANGE_CHECK_ATOL + RANGE_CHECK_RTOL |edge| of the edge
        (np.isclose), so that the rounding of a caller does not raise. logP
        then holds such a z at the edge, and continues the power law to such
        a k. An empty z or an empty k passes without a check.

        Arguments:
          z = the redshifts of the query: a number or an array of any shape.
          k = the wavenumbers of the query, in the units of units: a number
              or an array of any shape.

        Returns:
          None.

        Raises:
          ValueError for a masked array, a z that is not finite, a k that is
          not finite or not above 0, or a value outside the ranges.
        """
        _reject_masked(z, "z")
        _reject_masked(k, "k")
        z_flat = np.atleast_1d(np.asarray(z, dtype=np.float64)).ravel()
        k_flat = np.atleast_1d(np.asarray(k, dtype=np.float64)).ravel()
        if 0 == z_flat.size or 0 == k_flat.size:
            return
        if not np.all(np.isfinite(z_flat)):
            raise ValueError("cudeft_pk: queried z must be finite.")
        if not np.all(np.isfinite(k_flat)) or np.any(0.0 >= k_flat):
            raise ValueError(
                "cudeft_pk: queried k must be finite and strictly positive."
            )
        z_lo = float(np.min(z_flat))
        z_hi = float(np.max(z_flat))
        if z_lo < self.zmin and not np.isclose(
            z_lo,
            self.zmin,
            rtol=RANGE_CHECK_RTOL,
            atol=RANGE_CHECK_ATOL,
        ):
            raise ValueError(
                f"cudeft_pk: cannot extrapolate to z={z_lo} "
                f"(minimum z is {self.zmin})."
            )
        if z_hi > self.zmax and not np.isclose(
            z_hi,
            self.zmax,
            rtol=RANGE_CHECK_RTOL,
            atol=RANGE_CHECK_ATOL,
        ):
            raise ValueError(
                f"cudeft_pk: cannot extrapolate to z={z_hi} "
                f"(maximum z is {self.zmax})."
            )
        k_lo = float(np.min(k_flat))
        k_hi = float(np.max(k_flat))
        unit_label = "1/Mpc" if "Mpc" == self.units else "h/Mpc"
        if k_lo < self.kmin and not np.isclose(
            k_lo,
            self.kmin,
            rtol=RANGE_CHECK_RTOL,
            atol=RANGE_CHECK_ATOL,
        ):
            raise ValueError(
                f"cudeft_pk: cannot extrapolate to k={k_lo} {unit_label} "
                f"(minimum k is {self.kmin} {unit_label})."
            )
        if k_hi > self.kmax and not np.isclose(
            k_hi,
            self.kmax,
            rtol=RANGE_CHECK_RTOL,
            atol=RANGE_CHECK_ATOL,
        ):
            raise ValueError(
                f"cudeft_pk: cannot extrapolate to k={k_hi} {unit_label} "
                f"(maximum k is {self.kmax} {unit_label})."
            )

    def _eval_spline_pairs(
        self,
        z_flat: np.ndarray,    # 1D redshifts [n]
        lnk_flat: np.ndarray,  # 1D clamped ln k [n]
    ) -> np.ndarray:
        """Evaluate the spline at the points (z_flat[i], lnk_flat[i]).

        The method ev of RectBivariateSpline takes the points one by one, not
        as a grid. The spline of one redshift ignores z.

        Arguments:
          z_flat   = the redshifts of the points [n].
          lnk_flat = ln k of the points, inside the table [n].

        Returns:
          a float64 array of ln P [n].
        """
        if self._spline_1d is not None:
            return np.asarray(self._spline_1d(lnk_flat), dtype=np.float64)
        return np.asarray(
            self._spline_2d.ev(z_flat, lnk_flat),
            dtype=np.float64,
        )

    def _eval_spline_grid(
        self,
        z_1d: np.ndarray,    # 1D redshifts [nz_q]
        lnk_1d: np.ndarray,  # 1D clamped ln k [nk_q]
    ) -> np.ndarray:
        """Evaluate the spline at every z of z_1d with every ln k of lnk_1d.

        With grid=True, RectBivariateSpline needs both axes in increasing
        order. For an axis in another order, the code sorts both axes,
        evaluates, and puts the rows and the columns back in the order of
        the caller with the inverse permutation. mergesort is a stable sort:
        equal values keep their order.

        Example: z_1d = [2, 0, 1] gives iz = [1, 2, 0], the order that sorts
        it, and inv_z = [2, 0, 1]. The rows of the sorted result, taken in
        the order inv_z, are then those of z = 2, 0 and 1.

        Arguments:
          z_1d   = the redshifts [nz_q], in any order.
          lnk_1d = ln k, inside the table [nk_q], in any order.

        Returns:
          a new float64 array of ln P [nz_q, nk_q] that the caller may
          write into.
        """
        # One redshift: the same row for every z. np.broadcast_to repeats
        # the row as a read-only view; copy makes it an array of its own.
        if self._spline_1d is not None:
            row = np.asarray(self._spline_1d(lnk_1d), dtype=np.float64)
            return np.broadcast_to(row[None, :], (z_1d.size, lnk_1d.size)).copy()

        # Axes in increasing order, equal neighbors allowed, go to the spline
        # as they are. Else inv_z and inv_k undo the sorts iz and ik.
        z_sorted = 1 >= z_1d.size or bool(np.all(0.0 <= np.diff(z_1d)))
        k_sorted = 1 >= lnk_1d.size or bool(np.all(0.0 <= np.diff(lnk_1d)))
        if z_sorted and k_sorted:
            return np.asarray(
                self._spline_2d(z_1d, lnk_1d, grid=True),
                dtype=np.float64,
            )
        iz = np.argsort(z_1d, kind="mergesort")
        ik = np.argsort(lnk_1d, kind="mergesort")
        inv_z = np.empty_like(iz)
        inv_k = np.empty_like(ik)
        inv_z[iz] = np.arange(z_1d.size)
        inv_k[ik] = np.arange(lnk_1d.size)
        vals = np.asarray(
            self._spline_2d(z_1d[iz], lnk_1d[ik], grid=True),
            dtype=np.float64,
        )
        return vals[inv_z, :][:, inv_k]

    def logP(
        self,
        z,                  # redshift scalar or array
        k,                  # wavenumber scalar or array
        grid: bool | None = None,  # True: outer grid [nz, nk]; False: pairwise
    ):
        """Return ln P(z, k), with the arguments of Cobaya's interpolator.

        The two forms of a query:
          - grid=True: every z with every k, a result [z.size, k.size]. The
            code flattens z and k first.
          - grid=False: the pairs (z[i], k[i]), after NumPy broadcasts z and
            k against each other. The result has the broadcast shape, or is
            a float when z and k are both numbers.
        grid=None chooses True when z and k both have one axis or more, and
        False otherwise. Cobaya makes the same choice with np.isscalar,
        which differs only for an array of zero axes.

        A z just outside [zmin, zmax] (check_ranges) is held at the edge. A
        k beyond the table gets the power law of the docstring of the class.

        Arguments:
          z    = the redshifts: a number or an array.
          k    = the wavenumbers, in the units of units, above 0: a number
                 or an array.
          grid = True, False or None, as above.

        Returns:
          ln P, with P in the units of units: a float, or a new float64
          array.

        Raises:
          ValueError if z or k is outside its range or not finite, if a k
          is not above 0, or if grid is not a bool or None. The ValueError
          of NumPy if grid is False and z and k cannot be broadcast against
          each other.
        """
        # A number has 0 axes (ndim 0); it decides grid=None.
        self.check_ranges(z, k)
        z_arr = np.asarray(z, dtype=np.float64)
        k_arr = np.asarray(k, dtype=np.float64)
        z_scalar = 0 == z_arr.ndim
        k_scalar = 0 == k_arr.ndim
        if grid is None:
            use_grid = (not z_scalar) and (not k_scalar)
        else:
            use_grid = _require_bool(grid, "grid")

        # The grid. First the spline at ln k clipped into the table, then,
        # for each k below (above) the table, the line through the first
        # (last) two nodes of ln k at each z. edges [nz_q, 2] holds ln P at
        # those two nodes, and slope [nz_q] is d ln P/d ln k between them.
        if use_grid:
            z_1d = np.clip(
                np.atleast_1d(z_arr).ravel(),
                self.zmin,
                self.zmax,
            )
            lnk_1d = np.log(np.atleast_1d(k_arr).ravel())
            if 0 == z_1d.size or 0 == lnk_1d.size:
                return np.empty((z_1d.size, lnk_1d.size), dtype=np.float64)
            lnk_c = np.clip(lnk_1d, self._lnk_0, self._lnk_m1)
            out = self._eval_spline_grid(z_1d, lnk_c)

            lo = lnk_1d < self._lnk_0
            if np.any(lo):
                edges = self._eval_spline_grid(
                    z_1d,
                    np.array([self._lnk_0, self._lnk_1], dtype=np.float64),
                )
                slope = (edges[:, 1] - edges[:, 0]) / self._dlnk_lo
                out[:, lo] = (
                    edges[:, 0:1] + slope[:, None] * (lnk_1d[lo] - self._lnk_0)[None, :]
                )
            hi = lnk_1d > self._lnk_m1
            if np.any(hi):
                edges = self._eval_spline_grid(
                    z_1d,
                    np.array([self._lnk_m2, self._lnk_m1], dtype=np.float64),
                )
                slope = (edges[:, 1] - edges[:, 0]) / self._dlnk_hi
                out[:, hi] = (
                    edges[:, 1:2] + slope[:, None] * (lnk_1d[hi] - self._lnk_m1)[None, :]
                )
            return out

        # The pairs: the same two steps, one point at a time. The lines below
        # and above the table use the two end nodes at the z of each point.
        z_clamped = np.clip(z_arr, self.zmin, self.zmax)
        lnk_arr = np.log(k_arr)
        z_b, lnk_b = np.broadcast_arrays(z_clamped, lnk_arr)
        z_flat = z_b.ravel()
        lnk_flat = lnk_b.ravel()
        if 0 == z_flat.size:
            return np.empty(z_b.shape, dtype=np.float64)
        lnk_c = np.clip(lnk_flat, self._lnk_0, self._lnk_m1)
        out_flat = self._eval_spline_pairs(z_flat, lnk_c)

        lo = lnk_flat < self._lnk_0
        if np.any(lo):
            z_lo = z_flat[lo]
            p0 = self._eval_spline_pairs(z_lo, np.full(z_lo.size, self._lnk_0))
            p1 = self._eval_spline_pairs(z_lo, np.full(z_lo.size, self._lnk_1))
            slope = (p1 - p0) / self._dlnk_lo
            out_flat[lo] = p0 + slope * (lnk_flat[lo] - self._lnk_0)

        hi = lnk_flat > self._lnk_m1
        if np.any(hi):
            z_hi = z_flat[hi]
            pm2 = self._eval_spline_pairs(z_hi, np.full(z_hi.size, self._lnk_m2))
            pm1 = self._eval_spline_pairs(z_hi, np.full(z_hi.size, self._lnk_m1))
            slope = (pm1 - pm2) / self._dlnk_hi
            out_flat[hi] = pm1 + slope * (lnk_flat[hi] - self._lnk_m1)

        if z_scalar and k_scalar:
            return float(out_flat[0])
        return out_flat.reshape(z_b.shape)

    def P(
        self,
        z,                  # redshift scalar or array
        k,                  # wavenumber scalar or array
        grid: bool | None = None,  # True: outer grid [nz, nk]; False: pairwise
    ):
        """Return the matter power spectrum P(z, k) = exp(logP(z, k)).

        Arguments:
          z    = the redshifts: a number or an array.
          k    = the wavenumbers, in the units of units, above 0: a number
                 or an array.
          grid = True, False or None, as in logP.

        Returns:
          P in the units of units: a float, or a new float64 array.

        Raises:
          ValueError as logP.
        """
        ln_val = self.logP(z, k, grid=grid)
        if np.isscalar(ln_val):
            return float(np.exp(ln_val))
        return np.exp(ln_val)


# ---------------------------------------------------------------------------
# The producer: EFTPowerProducer
# ---------------------------------------------------------------------------

class EFTPowerProducer:
    """The EFT matter power spectrum at one or two loops, with two caches.

    A producer holds the settings that stay fixed during a chain: the loop
    order, the cutoff, the wavenumbers of the results k_eval_h [h/Mpc], the
    mode of the counterterms, the settings of IR resummation and the
    accuracy of cudeft.p_mm.

    Its method prepare takes what changes from point to point, the linear
    spectrum, D(z) and the counterterms, and returns P_EFT(k, z) on the
    grid (z, k_eval_h). The module docstring lists the stages of prepare
    and explains the two caches. build_interpolator turns a result into a
    PowerSpectrumInterpolator.

    With IR resummation, nowiggle_spectrum gives P_nw(k, 0),
    ir_damping_sigma2 gives the damping scale Sigma^2(0) [(Mpc/h)^2], p_mm
    computes every loop from P_lin and from P_nw, and ir_resum_piece damps
    the wiggles of each piece with Sigma^2(z) = D(z)^2 Sigma^2(0) (section
    IR resummation of python/cudeft/theory/README.md).

    Side effects: prepare changes the caches and the counters of the
    producer.
    """

    def __init__(
        self,
        k_eval_h=None,                         # k of the results, or None
        eval_kmin: float = DEFAULT_EVAL_KMIN,  # first k if k_eval_h is None
        eval_kmax: float = DEFAULT_EVAL_KMAX,  # last k if k_eval_h is None
        eval_nk: int = DEFAULT_EVAL_NK,        # node count if k_eval_h is None
        loop_order: int = 2,                   # 1 or 2
        lambda_cutoff: float = DEFAULT_LAMBDA_CUTOFF,  # Lambda [h/Mpc]
        use_ir_resummation: bool = True,       # True: damp the BAO wiggles
        counterterm_mode: str = "constant",    # "constant", "spline", or "pca"
        n_spline: int = DEFAULT_SPLINE_NB,     # number n_B of B-splines
        spline_zmin: float = DEFAULT_SPLINE_ZMIN,  # lower B-spline domain z_min
        spline_zmax: float = DEFAULT_SPLINE_ZMAX,  # upper B-spline domain z_max
        n_pca: int | None = None,              # columns of U kept; None: all
        pca_basis=None,                        # 2D matrix or .npy / .npz path
        calibrate_background: bool = False,    # True: fit c_bg(z) to p_uv_zk
        k_fit_z0: float | None = None,         # max fit k at z=0 [h/Mpc]
        k_min_fit: float = DEFAULT_FIT_KMIN,   # min fit k [h/Mpc]
        fit_lambda: float = DEFAULT_FIT_LAMBDA,  # weight of the smoothness term
        k_uv: float | None = None,             # k_UV at z = 0 [h/Mpc]
        k_nl: float = DEFAULT_K_NL,            # counterterm pivot k_NL [h/Mpc]
        epsrel: float = DEFAULT_EPSREL,        # cudeft.p_mm relative tolerance
        epsabs: float = DEFAULT_EPSABS,        # cudeft.p_mm absolute tolerance
        epsabs_scale: bool = DEFAULT_EPSABS_SCALE,  # scale epsabs by P_lin(k)
        n_calls: int | None = None,            # p_mm sample limit, or None
        device: str = DEFAULT_DEVICE,          # "auto", "cpu", or "gpu"
        ir_r_bao_h: float = DEFAULT_R_BAO_H,   # BAO scale [Mpc/h]
        ir_k_s: float = DEFAULT_IR_KS,         # k_IR of Sigma^2 [h/Mpc]
        ir_r_lo: float = DEFAULT_IR_R_LO,      # first r of the band [Mpc/h]
        ir_r_hi: float = DEFAULT_IR_R_HI,      # last r of the band [Mpc/h]
        ir_n_dst: int = DEFAULT_IR_N_DST,      # points of the sine transform
        ir_n_q: int = DEFAULT_IR_N_Q,          # Gauss-Legendre points
        loop_cache_size: int = DEFAULT_LOOP_CACHE_SIZE,      # most entries kept
        output_cache_size: int = DEFAULT_OUTPUT_CACHE_SIZE,  # most entries kept
    ) -> None:
        """Check the settings, and start with two empty caches.

        Every argument is checked here, so most wrong settings raise before
        any calculation. The exceptions: eval_kmin, eval_kmax and eval_nk
        are read only when k_eval_h is None, and pca_basis only in the mode
        "pca". The settings of IR resummation are checked also without it.
        device="gpu" on a computer without a GPU passes here; the first call
        of cudeft.p_mm raises the ValueError.

        Arguments:
          k_eval_h             = the wavenumbers of the results [h/Mpc]
                                 [nk_eval]: increasing, above 0, evenly
                                 spaced in ln k, 2 or more. None: eval_nk
                                 points from eval_kmin to eval_kmax, evenly
                                 spaced in ln k (np.geomspace).
          eval_kmin            = the first wavenumber when k_eval_h is None
                                 [h/Mpc].
          eval_kmax            = the last wavenumber when k_eval_h is None
                                 [h/Mpc], above eval_kmin.
          eval_nk              = the number of wavenumbers when k_eval_h is
                                 None, 2 or more.
          loop_order           = the loop order N, 1 or 2.
          lambda_cutoff        = the cutoff Lambda of the loops [h/Mpc],
                                 above 1e-4 h/Mpc.
          use_ir_resummation   = True: IR resummation of the BAO wiggles.
          counterterm_mode     = "constant", "spline" or "pca": the form of
                                 the sampled deviation delta_c(z).
          n_spline             = the number n_B of B-splines in z, 1 or
                                 more (modes "spline" and "pca"). They are
                                 cubic for n_B >= 4; below, bspline_basis
                                 uses the degree n_B - 1.
          spline_zmin          = the first redshift of the B-splines.
          spline_zmax          = the last redshift of the B-splines, above
                                 spline_zmin. Outside [spline_zmin,
                                 spline_zmax] every B-spline is 0.
          n_pca                = the number of leading columns of U that the
                                 mode "pca" keeps, or None for all. In the
                                 other modes it is checked and stored, but
                                 not used.
          pca_basis            = U, the matrix or the path of its .npy or
                                 .npz file (load_pca_basis), with
                                 n_ct*n_spline rows. Needed in the mode
                                 "pca"; not read in the other modes.
          calibrate_background = True: fit c_bg(z) at each redshift to the
                                 spectrum p_uv_zk of prepare.
          k_fit_z0             = the largest wavenumber of the fit at z = 0
                                 [h/Mpc], or None for 0.15 at one loop and
                                 0.70 at two loops. The fit at z goes up to
                                 k_fit_z0/D(z).
          k_min_fit            = the smallest wavenumber of the fit [h/Mpc].
          fit_lambda           = the weight lambda, 0 or above, of the term
                                 of the fit that ties c_bg(z_i) to
                                 c_bg(z_{i-1}). 0 fits each z alone.
          k_uv                 = the matching wavenumber k_UV of the UV
                                 completion at z = 0 [h/Mpc], or None for no
                                 completion unless prepare gets a k_uv. The
                                 match at z is at k_UV/D(z).
          k_nl                 = the pivot k_NL of the counterterms [h/Mpc],
                                 which makes the coefficients pure numbers.
          epsrel               = the allowed relative error of p_mm, 0 or
                                 above.
          epsabs               = the allowed absolute error of p_mm, 0 or
                                 above. epsrel and epsabs must not both
                                 be 0.
          epsabs_scale         = True: epsabs in units of P_lin(k).
          n_calls              = sets the largest number of samples of p_mm,
                                 1 to 2^31 - 1, or None for the default of
                                 p_mm for each term.
          device               = "auto", "cpu" or "gpu": the device of p_mm.
          ir_r_bao_h           = the scale r_BAO of the BAO peak in the
                                 damping scale Sigma^2 [Mpc/h].
          ir_k_s               = k_IR, the upper limit of the integral of
                                 Sigma^2 over the wavenumbers q of the long
                                 flows [h/Mpc] (section IR resummation of
                                 the README).
          ir_r_lo              = the first distance r of the band that the
                                 no-wiggle split removes from the discrete
                                 sine transform (DST) of ln(P_lin/P_EH)
                                 [Mpc/h]. Coefficient n of the DST belongs
                                 to a distance r_n; the BAO wiggles lie
                                 near 105 Mpc/h (nowiggle_spectrum). Only
                                 ir_r_lo and ir_r_hi place the band;
                                 ir_r_bao_h enters Sigma^2 alone.
          ir_r_hi              = the last distance of that band [Mpc/h],
                                 above ir_r_lo.
          ir_n_dst             = the number of points of the DST, 8 or more.
          ir_n_q               = the number of Gauss-Legendre points of
                                 Sigma^2(0), 8 or more.
          loop_cache_size      = the most entries of the loop cache, 1 or
                                 more.
          output_cache_size    = the most entries of the output cache, 1 or
                                 more.

        Raises:
          ValueError for a setting that breaks the rules above.
          FileNotFoundError if pca_basis names a file that does not exist.
        """
        # The choices: the loop order, the mode and the device.
        order = _require_integer(loop_order, "loop_order", minimum=1)
        if order not in VALID_LOOP_ORDERS:
            raise ValueError(
                f"cudeft_pk: loop_order must be one of {VALID_LOOP_ORDERS} "
                f"(got {loop_order!r})."
            )
        if counterterm_mode not in VALID_COUNTERTERM_MODES:
            raise ValueError(
                f"cudeft_pk: counterterm_mode must be one of "
                f"{VALID_COUNTERTERM_MODES} (got {counterterm_mode!r})."
            )
        if device not in VALID_DEVICES:
            raise ValueError(
                f"cudeft_pk: device must be one of {VALID_DEVICES} "
                f"(got {device!r})."
            )

        # The cutoff must exceed the smallest loop momentum of cudeft, so that
        # the range of the loop momenta is not empty.
        lam_cut = _require_positive_real(lambda_cutoff, "lambda_cutoff")
        if MIN_LOOP_MOMENTUM_H >= lam_cut:
            raise ValueError(
                f"cudeft_pk: lambda_cutoff must exceed {MIN_LOOP_MOMENTUM_H} "
                f"h/Mpc (got {lam_cut})."
            )

        # The wavenumbers of the results, given or evenly spaced in ln k,
        # Wavenumbers of the results, in h/Mpc. Only |ln k| <= 50 is required
        # here because p_mm accepts logk_eval in any spacing and downstream
        # steps (np.interp, splines, apply_uv_completion) handle general grids.
        if k_eval_h is None:
            kmin_e = _require_positive_real(eval_kmin, "eval_kmin")
            kmax_e = _require_positive_real(eval_kmax, "eval_kmax")
            if kmin_e >= kmax_e:
                raise ValueError(
                    "cudeft_pk: eval_kmin must be strictly less than eval_kmax."
                )
            nk_e = _require_integer(eval_nk, "eval_nk", minimum=MIN_AXIS_NODES)
            eval_grid = np.geomspace(kmin_e, kmax_e, nk_e)
        else:
            eval_grid = _axis(
                k_eval_h,
                "k_eval_h",
                minimum=MIN_AXIS_NODES,
                positive=True,
            )
        eval_logk = _check_logk_bounds(eval_grid, "k_eval_h")

        # The loops and the counterterms. counterterm_names are the names
        # of the coefficients in the order of the vector c: ("c_s1_sq",) at
        # one loop, and ("c_bar_s_sq", "c_s1_sq", "c_quad", "c_bar_4",
        # "c_bar_stoch") at two loops (ir_resummation.py). n_spline is the
        # number n_B of B-splines.
        self.loop_order = order                    # N, 1 or 2
        self.counterterm_names = (
            COUNTERTERM_NAMES_1LOOP if 1 == order else COUNTERTERM_NAMES_2LOOP
        )
        self.n_ct = len(self.counterterm_names)    # n_ct: 1 or 5
        self.lambda_cutoff = lam_cut               # Lambda [h/Mpc]
        self.use_ir_resummation = _require_bool(
            use_ir_resummation,
            "use_ir_resummation",
        )
        self.counterterm_mode = counterterm_mode   # "constant", "spline", "pca"
        self.n_spline = _require_integer(n_spline, "n_spline", minimum=1)
        if not _is_finite_real(spline_zmin) or not _is_finite_real(spline_zmax):
            raise ValueError(
                "cudeft_pk: spline_zmin and spline_zmax must be finite."
            )
        if float(spline_zmin) >= float(spline_zmax):
            raise ValueError(
                "cudeft_pk: spline_zmin must be strictly less than spline_zmax."
            )
        self.spline_zmin = float(spline_zmin)      # first z of the B-splines
        self.spline_zmax = float(spline_zmax)      # last z of the B-splines

        # The background fit and the UV completion, in h/Mpc. None for
        # k_fit_z0 takes the default of fit_background_counterterms, and
        # None for k_uv means no UV completion.
        self.calibrate_background = _require_bool(
            calibrate_background,
            "calibrate_background",
        )
        self.k_fit_z0 = (
            None
            if k_fit_z0 is None
            else _require_positive_real(k_fit_z0, "k_fit_z0")
        )
        self.k_min_fit = _require_positive_real(k_min_fit, "k_min_fit")
        self.fit_lambda = _require_nonnegative_real(fit_lambda, "fit_lambda")
        self.k_uv = (
            None
            if k_uv is None
            else _require_positive_real(k_uv, "k_uv")
        )
        self.k_nl = _require_positive_real(k_nl, "k_nl")  # k_NL [h/Mpc]

        # The accuracy and the device of cudeft.p_mm, passed as they are.
        self.epsrel = _require_nonnegative_real(epsrel, "epsrel")
        self.epsabs = _require_nonnegative_real(epsabs, "epsabs")
        if 0.0 == self.epsrel and 0.0 == self.epsabs:
            raise ValueError(
                "cudeft_pk: epsrel and epsabs cannot both be zero."
            )
        self.epsabs_scale = _require_bool(epsabs_scale, "epsabs_scale")
        self.n_calls = (
            None
            if n_calls is None
            else _require_integer(n_calls, "n_calls", minimum=1)
        )
        self.device = device                       # "auto", "cpu" or "gpu"

        # The settings of IR resummation, in one dictionary, because the key
        # of the loop cache takes them as one setting: r_bao_h [Mpc/h], k_s
        # (k_IR of the README) [h/Mpc], the band r_lo to r_hi [Mpc/h], and the
        # numbers of points n_dst and n_q.
        r_lo = _require_positive_real(ir_r_lo, "ir_r_lo")
        r_hi = _require_positive_real(ir_r_hi, "ir_r_hi")
        if r_lo >= r_hi:
            raise ValueError(
                "cudeft_pk: ir_r_lo must be strictly less than ir_r_hi."
            )
        self.ir_params = {
            "r_bao_h": _require_positive_real(ir_r_bao_h, "ir_r_bao_h"),
            "k_s": _require_positive_real(ir_k_s, "ir_k_s"),
            "r_lo": r_lo,
            "r_hi": r_hi,
            "n_dst": _require_integer(
                ir_n_dst,
                "ir_n_dst",
                minimum=MIN_IR_GRID_NODES,
            ),
            "n_q": _require_integer(
                ir_n_q,
                "ir_n_q",
                minimum=MIN_IR_GRID_NODES,
            ),
        }

        # The matrix U of the mode "pca", read once. setflags(write=False)
        # makes it read-only, so a write into it raises a ValueError. In
        # the other modes n_pca is 0 when None.
        if "pca" == self.counterterm_mode:
            if pca_basis is None:
                raise ValueError(
                    "cudeft_pk: counterterm_mode='pca' requires pca_basis."
                )
            basis = load_pca_basis(
                source=pca_basis,
                expected_rows=self.n_ct * self.n_spline,
                n_pca=n_pca,
            )
            basis.setflags(write=False)
            self._pca_basis: np.ndarray | None = basis  # U [n_ct*n_B, n_pca]
            self.n_pca = int(basis.shape[1])            # columns of U kept
        else:
            self._pca_basis = None
            self.n_pca = (
                0
                if n_pca is None
                else _require_integer(n_pca, "n_pca", minimum=1)
            )

        # The wavenumbers of the results, read-only for the same reason.
        self._k_eval_h = eval_grid           # k_eval_h [h/Mpc] [nk_eval]
        self._k_eval_h.setflags(write=False)
        self._log_k_eval_h = eval_logk       # ln k_eval_h [nk_eval]
        self._log_k_eval_h.setflags(write=False)

        # The two caches, OrderedDicts from digests to entries, and the
        # counters of hits and misses that cache_stats reports.
        self._loop_cache_size = _require_integer(
            loop_cache_size,
            "loop_cache_size",
            minimum=1,
        )
        self._output_cache_size = _require_integer(
            output_cache_size,
            "output_cache_size",
            minimum=1,
        )
        self._loop_cache: OrderedDict[str, dict[str, object]] = OrderedDict()
        self._output_cache: OrderedDict[str, dict[str, object]] = OrderedDict()
        self._loop_hits = 0        # calls of prepare that found their loops
        self._loop_misses = 0      # calls that computed their loops
        self._output_hits = 0      # calls that found their output
        self._output_misses = 0    # calls that went past the output cache

    @property
    def k_eval_h(self) -> np.ndarray:
        """A new copy of the wavenumbers of the results [h/Mpc] [nk_eval]."""
        return np.array(self._k_eval_h, dtype=np.float64, copy=True)

    @property
    def pca_basis(self) -> np.ndarray | None:
        """A new copy of U [n_ct*n_spline, n_pca], or None without "pca"."""
        if self._pca_basis is None:
            return None
        return np.array(self._pca_basis, dtype=np.float64, copy=True)

    def clear_cache(self) -> None:
        """Empty the loop cache and the output cache.

        The counters of cache_stats keep their values.

        Returns:
          None.
        """
        self._loop_cache.clear()
        self._output_cache.clear()

    def cache_stats(self) -> dict[str, int]:
        """Return the sizes of the caches and the counters of hits and misses.

        Returns:
          a new dict: loop_entries and output_entries, the entries that each
          cache holds; loop_hits, loop_misses, output_hits and
          output_misses, the counts of the calls of prepare since the
          producer was built.
        """
        return {
            "loop_entries": len(self._loop_cache),
            "output_entries": len(self._output_cache),
            "loop_hits": self._loop_hits,
            "loop_misses": self._loop_misses,
            "output_hits": self._output_hits,
            "output_misses": self._output_misses,
        }

    def _normalize_cosmo_ir(
        self,
        cosmo_ir: Mapping[str, float] | None,  # optional omegam, omegab, h, ns
    ) -> dict[str, float]:
        """Check the parameters of the Eisenstein-Hu fit of the no-wiggle split.

        The no-wiggle split divides P_lin by P_EH, the smooth fit without
        wiggles of arXiv:astro-ph/9709112, which needs Omega_m, Omega_b, h
        and n_s. A missing key takes its DEFAULT_EH_* value; other keys are
        ignored.

        Arguments:
          cosmo_ir = None, or a mapping with the keys "omegam", "omegab", "h"
                     and "ns". None gives every DEFAULT_EH_* value.

        Returns:
          a new dict with the four keys and float values.

        Raises:
          ValueError if cosmo_ir is neither a mapping nor None, if omegam,
          omegab or h is not a finite number above 0, if omegab is not below
          omegam, or if ns is not finite.
        """
        if cosmo_ir is None:
            return {
                "omegam": DEFAULT_EH_OMEGAM,
                "omegab": DEFAULT_EH_OMEGAB,
                "h": DEFAULT_EH_H,
                "ns": DEFAULT_EH_NS,
            }
        if not isinstance(cosmo_ir, Mapping):
            raise ValueError("cudeft_pk: cosmo_ir must be a mapping or None.")
        omegam = _require_positive_real(
            cosmo_ir.get("omegam", DEFAULT_EH_OMEGAM),
            "cosmo_ir['omegam']",
        )
        omegab = _require_positive_real(
            cosmo_ir.get("omegab", DEFAULT_EH_OMEGAB),
            "cosmo_ir['omegab']",
        )
        if omegab >= omegam:
            raise ValueError(
                "cudeft_pk: cosmo_ir['omegab'] must be less than omegam."
            )
        little_h = _require_positive_real(
            cosmo_ir.get("h", DEFAULT_EH_H),
            "cosmo_ir['h']",
        )
        ns_val = cosmo_ir.get("ns", DEFAULT_EH_NS)
        if not _is_finite_real(ns_val):
            raise ValueError("cudeft_pk: cosmo_ir['ns'] must be finite.")
        return {
            "omegam": omegam,
            "omegab": omegab,
            "h": little_h,
            "ns": float(ns_val),
        }

    def _canonical_counterterms(
        self,
        counterterms,  # None, dict, or array matching self.counterterm_mode
    ) -> np.ndarray:
        """Turn the counterterms of a call into one checked float64 array.

        The array enters the key of the output cache and delta_c(z), so a
        dict and an array with the same numbers give the same key. The
        names are those of counterterm_names, without the prefix cudeft_ of
        the Cobaya parameters. The forms, by mode:

          - "constant": a dict {name: value} with every name, or an array
            [n_ct]. Result [n_ct], in the order of counterterm_names.
          - "spline": a dict {name: [n_spline]}; a dict with the keys
            name_b1 ... name_b<n_spline> (j counted from 1); an array
            [n_ct, n_spline]; or an array [n_ct*n_spline] in C order, whose
            entry a*n_spline + j becomes (a, j). Result [n_ct, n_spline].
          - "pca": a dict with the keys gamma_1 ... gamma_<n_pca>, or an
            array [n_pca]. Result [n_pca].

        None gives zeros of the shape of the result. A dict must have
        exactly the keys of its form.

        Arguments:
          counterterms = None, a dict or an array, in a form above.

        Returns:
          a new float64 array, of the shape of the result of the mode.

        Raises:
          ValueError for other keys, another shape, a masked array, or a
          value that is not a finite real number.
        """
        # The mode "constant": one value per coefficient.
        if "constant" == self.counterterm_mode:
            if counterterms is None:
                return np.zeros(self.n_ct, dtype=np.float64)
            if isinstance(counterterms, Mapping):
                expected = set(self.counterterm_names)
                actual = set(counterterms.keys())
                if expected != actual:
                    raise ValueError(
                        f"cudeft_pk: constant counterterms keys must be "
                        f"{self.counterterm_names} (got {sorted(actual)})."
                    )
                vals = [counterterms[name] for name in self.counterterm_names]
                for name, val in zip(self.counterterm_names, vals):
                    if not _is_finite_real(val):
                        raise ValueError(
                            f"cudeft_pk: counterterm {name!r} must be finite."
                        )
                return np.array(vals, dtype=np.float64, order="C")
            return _values(counterterms, (self.n_ct,), "counterterms")

        # The mode "spline": one value per coefficient and B-spline.
        if "spline" == self.counterterm_mode:
            target_shape = (self.n_ct, self.n_spline)
            if counterterms is None:
                return np.zeros(target_shape, dtype=np.float64)
            if isinstance(counterterms, Mapping):
                # {name: [n_spline]}, or the flat keys {name_b1: value}.
                if set(counterterms.keys()) == set(self.counterterm_names):
                    out = np.empty(target_shape, dtype=np.float64)
                    for idx, name in enumerate(self.counterterm_names):
                        out[idx] = _values(
                            counterterms[name],
                            (self.n_spline,),
                            f"counterterms[{name!r}]",
                        )
                    return out
                expected_flat = [
                    f"{name}_b{j}"
                    for name in self.counterterm_names
                    for j in range(1, self.n_spline + 1)
                ]
                if set(counterterms.keys()) == set(expected_flat):
                    out = np.empty(target_shape, dtype=np.float64)
                    for idx, name in enumerate(self.counterterm_names):
                        for j in range(self.n_spline):
                            key = f"{name}_b{j + 1}"
                            val = counterterms[key]
                            if not _is_finite_real(val):
                                raise ValueError(
                                    f"cudeft_pk: counterterm {key!r} must be "
                                    "finite."
                                )
                            out[idx, j] = float(val)
                    return out
                raise ValueError(
                    "cudeft_pk: spline counterterms dict must map each "
                    f"counterterm name {self.counterterm_names} to a length-"
                    f"{self.n_spline} sequence, or supply flat keys "
                    "'<ct_name>_b1..b<n_spline>'."
                )
            _reject_masked(counterterms, "counterterms")
            arr = np.array(counterterms, dtype=np.float64, order="C", copy=True)
            if target_shape == arr.shape:
                pass
            elif (self.n_ct * self.n_spline,) == arr.shape:
                arr = arr.reshape(target_shape)
            else:
                raise ValueError(
                    f"cudeft_pk: spline counterterms must have shape "
                    f"{target_shape} or ({self.n_ct * self.n_spline},) "
                    f"(got {arr.shape})."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    "cudeft_pk: spline counterterms must be finite."
                )
            return arr

        # The mode "pca": one amplitude gamma_i per column of U.
        if counterterms is None:
            return np.zeros(self.n_pca, dtype=np.float64)
        if isinstance(counterterms, Mapping):
            expected_keys = [f"gamma_{i + 1}" for i in range(self.n_pca)]
            if set(counterterms.keys()) != set(expected_keys):
                raise ValueError(
                    f"cudeft_pk: PCA counterterms keys must be "
                    f"{expected_keys} (got {sorted(counterterms.keys())})."
                )
            vals = []
            for key in expected_keys:
                val = counterterms[key]
                if not _is_finite_real(val):
                    raise ValueError(
                        f"cudeft_pk: PCA amplitude {key!r} must be finite."
                    )
                vals.append(float(val))
            return np.array(vals, dtype=np.float64, order="C")
        return _values(counterterms, (self.n_pca,), "counterterms")

    def _compute_z0_loops(
        self,
        k_lin_h: np.ndarray,           # uniform ln(k) grid [h/Mpc]
        log_k_lin_h: np.ndarray,       # ln(k_lin_h)
        p_linear0: np.ndarray,         # P_lin(k, z=0) [(Mpc/h)^3]
        cosmo_ir: dict[str, float],    # EH broadband parameters
    ) -> dict[str, object]:
        """Compute the loops at z = 0 and the ingredients of IR resummation.

        This is the expensive part of prepare, which keeps its result in
        the loop cache. One call of cudeft.p_mm computes one term at every
        wavenumber of k_eval_h at once. The steps:

          1. P_lin(k_eval, 0) from the table, by the rule of the engine
             (_loglog_interp_linear).
          2. The term "1" of p_mm, and at two loops also "2" and "quad".
          3. With IR resummation: P_nw on the rows of the table
             (nowiggle_spectrum), the damping scale Sigma^2(0)
             (ir_damping_sigma2), P_nw(k_eval, 0), and the terms of step 2
             again, with ln P_nw as the table.

        So the method calls p_mm once at one loop and three times at two
        loops, and twice as often with IR resummation.

        Arguments:
          k_lin_h     = the wavenumbers of the table [h/Mpc] [nk_lin],
                        evenly spaced in ln k; 8 or more with IR
                        resummation (nowiggle_spectrum).
          log_k_lin_h = ln k_lin_h [nk_lin].
          p_linear0   = P_lin(k, 0) at the rows [(Mpc/h)^3] [nk_lin].
          cosmo_ir    = Omega_m, Omega_b, h and n_s of the Eisenstein-Hu fit
                        (_normalize_cosmo_ir).

        Returns:
          a new dict, with read-only arrays [nk_eval] in (Mpc/h)^3 at z = 0:
            p_lin0_eval  = P_lin(k_eval, 0);
            p1_full_0    = the term "1", P22 + P13;
            p2_full_0    = the term "2", the two-loop spectrum, or None at
                           one loop;
            pquad_full_0 = the term "quad", 2 P_quad, or None at one loop;
            p_nw0_eval   = P_nw(k_eval, 0), or None without IR resummation;
            p1_nw_0, p2_nw_0, pquad_nw_0
                         = the same three terms from P_nw, or None;
          and sigma2_0, Sigma^2(0) [(Mpc/h)^2], 0.0 without IR resummation.

        Raises:
          ValueError if ln P_lin or ln P_nw exceeds 50 at a row, or if P_nw
          has a value that is not finite or not above 0; the ValueError of
          nowiggle_spectrum and of cudeft.p_mm.
          ModuleNotFoundError from the no-wiggle split if SciPy is not
          installed.
        """
        # The import of cudeft.theory.ir_resummation at the top of this
        # module has loaded cudeft already; this line binds the name here.
        import cudeft

        # Step 1. ln P_lin of the table, and P_lin at the wavenumbers of the
        # results. p_mm checks the continued lines itself.
        log_p_lin0 = np.log(p_linear0)
        if np.any(MAX_LOGP < log_p_lin0):
            raise ValueError(
                f"cudeft_pk: ln P_lin(k, 0) exceeds engine bound {MAX_LOGP}."
            )

        p_lin0_eval = np.exp(
            _loglog_interp_linear(self._log_k_eval_h, log_k_lin_h, log_p_lin0),
        )

        # Step 2. The loops of P_lin, each at every k of k_eval_h [nk_eval].
        p1_full_0 = cudeft.p_mm(
            logk_eval=self._log_k_eval_h,
            log_plin=log_p_lin0,
            log_klin=log_k_lin_h,
            lambda_=self.lambda_cutoff,
            term="1",
            epsrel=self.epsrel,
            epsabs=self.epsabs,
            epsabs_scale=self.epsabs_scale,
            n_calls=self.n_calls,
            device=self.device,
        )
        p2_full_0 = None
        pquad_full_0 = None
        if 2 == self.loop_order:
            p2_full_0 = cudeft.p_mm(
                logk_eval=self._log_k_eval_h,
                log_plin=log_p_lin0,
                log_klin=log_k_lin_h,
                lambda_=self.lambda_cutoff,
                term="2",
                epsrel=self.epsrel,
                epsabs=self.epsabs,
                epsabs_scale=self.epsabs_scale,
                n_calls=self.n_calls,
                device=self.device,
            )
            pquad_full_0 = cudeft.p_mm(
                logk_eval=self._log_k_eval_h,
                log_plin=log_p_lin0,
                log_klin=log_k_lin_h,
                lambda_=self.lambda_cutoff,
                term="quad",
                epsrel=self.epsrel,
                epsabs=self.epsabs,
                epsabs_scale=self.epsabs_scale,
                n_calls=self.n_calls,
                device=self.device,
            )

        # Step 3. IR resummation: P_nw on the rows [nk_lin], Sigma^2(0) from
        # P_nw, and the loops again from ln P_nw. Without it, these entries
        # stay None, and sigma2_0 stays 0.
        p_nw0_eval = None
        sigma2_0 = 0.0
        p1_nw_0 = None
        p2_nw_0 = None
        pquad_nw_0 = None
        if self.use_ir_resummation:
            p_nw0_lin = nowiggle_spectrum(
                k_h=k_lin_h,
                pk_h=p_linear0,
                omegam=cosmo_ir["omegam"],
                omegab=cosmo_ir["omegab"],
                h=cosmo_ir["h"],
                ns=cosmo_ir["ns"],
                r_lo=self.ir_params["r_lo"],
                r_hi=self.ir_params["r_hi"],
                n_dst=self.ir_params["n_dst"],
            )
            if np.any(~np.isfinite(p_nw0_lin)) or np.any(0.0 >= p_nw0_lin):
                raise ValueError(
                    "cudeft_pk: no-wiggle decomposition produced non-positive "
                    "or non-finite values."
                )
            log_p_nw0 = np.log(p_nw0_lin)
            if np.any(MAX_LOGP < log_p_nw0):
                raise ValueError(
                    f"cudeft_pk: ln P_nw(k, 0) exceeds engine bound {MAX_LOGP}."
                )
            sigma2_0 = ir_damping_sigma2(
                k_h=k_lin_h,
                pk_nw=p_nw0_lin,
                r_bao_h=self.ir_params["r_bao_h"],
                k_s=self.ir_params["k_s"],
                n_q=self.ir_params["n_q"],
            )
            p_nw0_eval = np.exp(
                _loglog_interp_linear(self._log_k_eval_h, log_k_lin_h, log_p_nw0),
            )
            p1_nw_0 = cudeft.p_mm(
                logk_eval=self._log_k_eval_h,
                log_plin=log_p_nw0,
                log_klin=log_k_lin_h,
                lambda_=self.lambda_cutoff,
                term="1",
                epsrel=self.epsrel,
                epsabs=self.epsabs,
                epsabs_scale=self.epsabs_scale,
                n_calls=self.n_calls,
                device=self.device,
            )
            if 2 == self.loop_order:
                p2_nw_0 = cudeft.p_mm(
                    logk_eval=self._log_k_eval_h,
                    log_plin=log_p_nw0,
                    log_klin=log_k_lin_h,
                    lambda_=self.lambda_cutoff,
                    term="2",
                    epsrel=self.epsrel,
                    epsabs=self.epsabs,
                    epsabs_scale=self.epsabs_scale,
                    n_calls=self.n_calls,
                    device=self.device,
                )
                pquad_nw_0 = cudeft.p_mm(
                    logk_eval=self._log_k_eval_h,
                    log_plin=log_p_nw0,
                    log_klin=log_k_lin_h,
                    lambda_=self.lambda_cutoff,
                    term="quad",
                    epsrel=self.epsrel,
                    epsabs=self.epsabs,
                    epsabs_scale=self.epsabs_scale,
                    n_calls=self.n_calls,
                    device=self.device,
                )

        # The entry of the loop cache, with read-only copies of the arrays.
        bundle: dict[str, object] = {
            "p_lin0_eval": p_lin0_eval,
            "p1_full_0": p1_full_0,
            "p2_full_0": p2_full_0,
            "pquad_full_0": pquad_full_0,
            "p_nw0_eval": p_nw0_eval,
            "sigma2_0": float(sigma2_0),
            "p1_nw_0": p1_nw_0,
            "p2_nw_0": p2_nw_0,
            "pquad_nw_0": pquad_nw_0,
        }
        return _freeze_dict_arrays(bundle)

    def _copy_result(
        self,
        cached: Mapping[str, object],  # entry of the output cache
        loop_cache_hit: bool,          # True: the loops came from the cache
        output_cache_hit: bool,        # True: the output came from the cache
    ) -> dict[str, object]:
        """Return an entry of the output cache as new arrays of the caller.

        Each array and nested dictionary (including metadata and its per-input
        hash dicts) is deep-copied, so the caller can mutate any part of the
        returned dict without changing the cache.

        Arguments:
          cached           = the entry, from _freeze_dict_arrays.
          loop_cache_hit   = True if this call found its loops in the cache.
          output_cache_hit = True if this call found its output there.

        Returns:
          the new dict, with the keys of the entry.
        """
        out = _thaw_dict_arrays(cached)
        meta = out.get("metadata")
        if isinstance(meta, dict):
            meta["loop_cache_hit"] = bool(loop_cache_hit)
            meta["output_cache_hit"] = bool(output_cache_hit)
        return out

    def prepare(
        self,
        k_lin_h,                               # k of the table rows [h/Mpc]
        p_linear0,                             # P_lin(k, 0) [(Mpc/h)^3]
        z,                                     # increasing redshifts [nz]
        growth=None,                           # D(z), D(0) = 1 [nz], or None
        p_linear_zk=None,                      # P_lin(z, k_eval) or None
        counterterms=None,                     # parameters of delta_c, or None
        c_bg=None,                             # c_bg [n_ct] or [nz, n_ct]
        p_uv_zk=None,                          # P_UV(z, k_eval) or None
        cosmo_ir: Mapping[str, float] | None = None,  # P_EH parameters, or None
        k_uv: float | None = None,             # k_UV of this call [h/Mpc]
        k_growth_h: float | None = None,       # k_g of D(z) [h/Mpc]
        reject_nonpositive: bool = True,       # True: refuse P_EFT <= 0
    ) -> dict[str, object]:
        """Compute P_EFT(k, z) on the grid of z and k_eval_h, with the caches.

        The banners below number the seven stages. A call that finds its
        output in the output cache returns at stage 3, and a call that finds
        its loops in the loop cache makes no call of cudeft.p_mm.

        Side effects: prepare changes the caches and their counters. A call
        that raises at stage 7 keeps its loops in the loop cache, but adds
        nothing to the output cache.

        Arguments:
          k_lin_h            = the wavenumbers of the table of P_lin [h/Mpc]
                               [nk_lin]: increasing, evenly spaced in ln k,
                               2 or more, and 8 or more with IR resummation
                               (nowiggle_spectrum). The table should reach
                               from 1e-4 h/Mpc to max(k_eval_h) +
                               2 lambda_cutoff at two loops
                               (+ lambda_cutoff at one loop); beyond its
                               rows cudeft continues P_lin as a power law.
          p_linear0          = P_lin(k, 0) at the rows [(Mpc/h)^3] [nk_lin],
                               above 0.
          z                  = the redshifts [nz]: 0 or above, increasing,
                               1 or more.
          growth             = the linear growth factor D(z) [nz], above 0
                               and normalized to D(0) = 1, because the loops
                               of z = 0 are multiplied by its powers. The
                               check |D(0) - 1| <= 2e-6 runs only when
                               z[0] = 0. None: D(z) from p_linear_zk at
                               k_g = k_growth_h, as the square root of
                               P(k_g, z)/P(k_g, 0); this needs p_linear_zk
                               and z[0] = 0.
          p_linear_zk        = P_lin(z, k_eval_h) [(Mpc/h)^3] [nz, nk_eval],
                               above 0, or None for D(z)^2 P_lin(k_eval, 0).
          counterterms       = the sampled parameters of delta_c(z), in a
                               form of _canonical_counterterms for the
                               mode: the values of delta_c ("constant"),
                               its B-spline coefficients c_{a,j}
                               ("spline") or the amplitudes gamma ("pca").
                               Stage 5 makes delta_c(z) from them. None
                               gives zeros.
          c_bg               = a fixed background c_bg: [n_ct], the same at
                               every z, or [nz, n_ct]; None gives zeros.
                               Not allowed with calibrate_background.
          p_uv_zk            = a nonlinear spectrum on (z, k_eval_h)
                               [(Mpc/h)^3] [nz, nk_eval], above 0: the
                               target of the background fit and P_UV of the
                               UV completion. Required whenever
                               calibrate_background is True or k_uv is set.
          cosmo_ir           = Omega_m, Omega_b, h and n_s of the
                               Eisenstein-Hu fit (_normalize_cosmo_ir), or
                               None for the DEFAULT_EH_* values.
          k_uv               = k_UV for this call [h/Mpc], or None for the
                               k_uv of the producer.
          k_growth_h         = k_g of D(z) when growth is None [h/Mpc],
                               inside the range of k_eval_h; None gives
                               0.05 h/Mpc.
          reject_nonpositive = True: raise NonPositivePowerError if a value
                               of P_EFT is 0 or below.

        Returns:
          a new dict of new arrays:
            z            = the redshifts [nz];
            k_h          = k_eval_h [h/Mpc] [nk_eval];
            p_eft        = P_EFT, after the UV completion [(Mpc/h)^3]
                           [nz, nk_eval];
            p_linear     = P_lin(z, k_eval_h) without IR resummation
                           [(Mpc/h)^3] [nz, nk_eval];
            p_linear_ir  = P_lin with IR resummation, or the values of
                           p_linear without it [(Mpc/h)^3] [nz, nk_eval];
            growth       = D(z) [nz];
            counterterms = c(z) = c_bg(z) + delta_c(z) [nz, n_ct];
            c_bg         = c_bg(z) [nz, n_ct];
            metadata     = a dict: the settings, sigma2_0, whether the UV
                           completion was applied, the SHA-256 digests of
                           the two keys and of their inputs, and the flags
                           loop_cache_hit and output_cache_hit.

        Raises:
          ValueError for an input that breaks the rules above, a c_bg with
          calibrate_background, calibrate_background without p_uv_zk, a
          k_growth_h outside k_eval_h, and the errors of _compute_z0_loops.
          NonPositivePowerError if P_EFT has a value that is not finite
          (always), or that is 0 or below (with reject_nonpositive True).
          ModuleNotFoundError if SciPy is not installed: the no-wiggle split
          and the B-splines of the modes "spline" and "pca" need it.
        """
        reject_nonpos = _require_bool(reject_nonpositive, "reject_nonpositive")

        # --- 1. VALIDATE COSMOLOGY AND GRID INPUTS ---
        # Copy and check every input, so that the keys of the caches hash
        # exactly what the calculation uses. The stage hands on: the table
        # (k_lin, log_k_lin, p_lin0), the redshifts z_arr, D(z) as d_z, the
        # optional arrays p_lin_zk_arr, p_uv_arr and c_bg_input (None when
        # absent), the counterterms ct_canon, the parameters cosmo_ir_norm
        # and effective_k_uv.
        k_lin = _axis(k_lin_h, "k_lin_h", minimum=MIN_AXIS_NODES, positive=True)
        log_k_lin = _check_uniform_logk(k_lin, "k_lin_h")
        p_lin0 = _values(p_linear0, (k_lin.size,), "p_linear0", positive=True)
        z_arr = _axis(z, "z", minimum=1, nonnegative=True)
        nz = z_arr.size
        nk_eval = self._k_eval_h.size

        p_lin_zk_arr = None
        if p_linear_zk is not None:
            p_lin_zk_arr = _values(
                p_linear_zk,
                (nz, nk_eval),
                "p_linear_zk",
                positive=True,
            )

        # D(z): given, or from p_linear_zk at k_g. np.interp of ln P against
        # ln k gives ln P(k_g, z) on the straight line between the two
        # neighbors in k_eval_h, at each z; the first row is z = 0, so
        # P(k_g, z)/P(k_g, 0) = D(z)^2.
        if growth is None:
            if p_lin_zk_arr is None or 0.0 != float(z_arr[0]):
                raise ValueError(
                    "cudeft_pk: growth must be supplied unless p_linear_zk is "
                    "provided with z[0] == 0.0."
                )
            kg = (
                DEFAULT_K_GROWTH_H
                if k_growth_h is None
                else _require_positive_real(k_growth_h, "k_growth_h")
            )
            ln_kg = float(np.log(kg))
            if ln_kg < float(self._log_k_eval_h[0]) or ln_kg > float(self._log_k_eval_h[-1]):
                raise ValueError(
                    f"cudeft_pk: k_growth_h={kg} lies outside k_eval_h range "
                    f"[{float(self._k_eval_h[0])}, {float(self._k_eval_h[-1])}]."
                )
            p_kg = np.array(
                [
                    np.exp(np.interp(ln_kg, self._log_k_eval_h, np.log(p_lin_zk_arr[iz])))
                    for iz in range(nz)
                ],
                dtype=np.float64,
            )
            d_z = np.sqrt(p_kg / p_kg[0])
        else:
            d_z = _values(growth, (nz,), "growth", positive=True)
            if 0.0 == float(z_arr[0]) and not np.isclose(
                float(d_z[0]),
                1.0,
                rtol=GROWTH_Z0_TOL,
                atol=GROWTH_Z0_TOL,
            ):
                raise ValueError(
                    f"cudeft_pk: growth[0] must be 1.0 when z[0] == 0.0 "
                    f"(got {float(d_z[0])})."
                )

        ct_canon = self._canonical_counterterms(counterterms)
        cosmo_ir_norm = self._normalize_cosmo_ir(cosmo_ir)

        effective_k_uv = (
            self.k_uv
            if k_uv is None
            else _require_positive_real(k_uv, "k_uv")
        )

        p_uv_arr = None
        if p_uv_zk is not None:
            p_uv_arr = _values(p_uv_zk, (nz, nk_eval), "p_uv_zk", positive=True)
        if effective_k_uv is not None and p_uv_arr is None:
            raise ValueError(
                "cudeft_pk: k_uv requires p_uv_zk for UV completion."
            )

        # The background: fitted at stage 5 (needs p_uv_zk, refuses c_bg),
        # given as c_bg, or absent. A row c_bg [n_ct] is repeated at every z:
        # np.broadcast_to makes the read-only view [nz, n_ct], and copy an
        # array of its own.
        if self.calibrate_background:
            if c_bg is not None:
                raise ValueError(
                    "cudeft_pk: cannot supply explicit c_bg when "
                    "calibrate_background is True."
                )
            if p_uv_arr is None:
                raise ValueError(
                    "cudeft_pk: calibrate_background=True requires p_uv_zk."
                )
            c_bg_input = None
        elif c_bg is not None:
            _reject_masked(c_bg, "c_bg")
            c_bg_raw = np.array(c_bg, dtype=np.float64, order="C", copy=True)
            if (self.n_ct,) == c_bg_raw.shape:
                c_bg_input = np.broadcast_to(
                    c_bg_raw[None, :],
                    (nz, self.n_ct),
                ).copy()
            elif (nz, self.n_ct) == c_bg_raw.shape:
                c_bg_input = c_bg_raw
            else:
                raise ValueError(
                    f"cudeft_pk: c_bg must have shape ({self.n_ct},) or "
                    f"({nz}, {self.n_ct}) (got {c_bg_raw.shape})."
                )
            if not np.all(np.isfinite(c_bg_input)):
                raise ValueError("cudeft_pk: c_bg must contain finite values.")
        else:
            c_bg_input = None

        # --- 2. CACHE KEYS AND OUTPUT CACHE LOOKUP ---
        # Compute both SHA-256 keys up front and consult the output cache
        # before the loop cache, so an output hit never triggers a needless
        # cudeft.p_mm recomputation even when output_cache_size >
        # loop_cache_size or after earlier stage-7 rejections.
        loop_settings = {
            "loop_order": self.loop_order,
            "lambda_cutoff": self.lambda_cutoff,
            "use_ir_resummation": self.use_ir_resummation,
            "epsrel": self.epsrel,
            "epsabs": self.epsabs,
            "epsabs_scale": self.epsabs_scale,
            "n_calls": self.n_calls,
            "device": self.device,
            "ir_params": self.ir_params if self.use_ir_resummation else None,
            "cosmo_ir": cosmo_ir_norm if self.use_ir_resummation else None,
        }
        loop_hashes, loop_sha = _input_hashes(
            arrays={
                "k_lin_h": k_lin,
                "p_linear0": p_lin0,
                "k_eval_h": self._k_eval_h,
            },
            settings=loop_settings,
        )

        output_arrays: dict[str, np.ndarray] = {
            "z": z_arr,
            "growth": d_z,
            "counterterms": ct_canon,
        }
        if p_lin_zk_arr is not None:
            output_arrays["p_linear_zk"] = p_lin_zk_arr
        if c_bg_input is not None:
            output_arrays["c_bg"] = c_bg_input
        if p_uv_arr is not None:
            output_arrays["p_uv_zk"] = p_uv_arr
        if self._pca_basis is not None:
            output_arrays["pca_basis"] = self._pca_basis

        output_settings = {
            "loop_sha256": loop_sha,
            "counterterm_mode": self.counterterm_mode,
            "n_spline": self.n_spline,
            "spline_zmin": self.spline_zmin,
            "spline_zmax": self.spline_zmax,
            "n_pca": self.n_pca,
            "calibrate_background": self.calibrate_background,
            "k_fit_z0": self.k_fit_z0,
            "k_min_fit": self.k_min_fit,
            "fit_lambda": self.fit_lambda,
            "k_uv": effective_k_uv,
            "k_nl": self.k_nl,
            "has_p_linear_zk": p_lin_zk_arr is not None,
            "has_c_bg": c_bg_input is not None,
            "has_p_uv_zk": p_uv_arr is not None,
            "reject_nonpositive": reject_nonpos,
        }
        output_hashes, output_sha = _input_hashes(
            arrays=output_arrays,
            settings=output_settings,
        )
        cached_output = _lru_get(self._output_cache, output_sha)
        if cached_output is not None:
            loop_hit_on_output = _lru_get(self._loop_cache, loop_sha) is not None
            if loop_hit_on_output:
                self._loop_hits += 1
            self._output_hits += 1
            return self._copy_result(
                cached_output,
                loop_cache_hit=loop_hit_on_output,
                output_cache_hit=True,
            )
        self._output_misses += 1

        # --- 3. THE LOOP CACHE (SHA-256 KEY) ---
        # On an output miss, consult the loop cache before running cudeft.p_mm.
        loop_bundle = _lru_get(self._loop_cache, loop_sha)
        loop_cache_hit = loop_bundle is not None
        if loop_cache_hit:
            self._loop_hits += 1
        else:
            self._loop_misses += 1
            loop_bundle = self._compute_z0_loops(
                k_lin_h=k_lin,
                log_k_lin_h=log_k_lin,
                p_linear0=p_lin0,
                cosmo_ir=cosmo_ir_norm,
            )
            _lru_put(
                self._loop_cache,
                loop_sha,
                loop_bundle,
                self._loop_cache_size,
            )

        # --- 4. RESCALE LOOPS BY D(z)^4, D(z)^6 AND APPLY IR RESUMMATION ---
        # The loops of z = 0 become loops at every z: D(z)^4 times the one
        # loop and quad, D(z)^6 times the two loops. d2, d4 and d6 have the
        # shape [nz, 1], so a product with a row [None, :] of shape
        # [1, nk_eval] gives [nz, nk_eval] by the broadcasting of NumPy.
        #
        # With IR resummation each piece X becomes X_nw + (X - X_nw) D_{N-L}.
        # The damping factor D_n = exp(-y) sum_{m=0}^{n} y^m/m!, with
        # y = k^2 Sigma^2(z) (s_val of ir_damping_factor) and
        # Sigma^2(z) = D(z)^2 Sigma^2(0), is not the growth factor D(z); the
        # README writes it as a calligraphic D (section The EFT matter power
        # spectrum and counterterms, paragraph The IR damping). The order L
        # of a piece is 0 for P_lin, 1 for the one loop, and 2 for the two
        # loops and quad.
        #
        # The no-wiggle P_lin at z is P_lin(k, z) P_nw(k, 0)/P_lin(k, 0).
        # The stage hands p_lin_use, p1_use, p2_use and pquad_use
        # [nz, nk_eval] to the next ones; the last two are None at one loop.
        d2 = (d_z * d_z)[:, None]
        d4 = d2 * d2
        d6 = d4 * d2

        p_lin0_eval = loop_bundle["p_lin0_eval"]
        p_lin_full_zk = (
            p_lin_zk_arr
            if p_lin_zk_arr is not None
            else d2 * p_lin0_eval[None, :]
        )
        p1_full_zk = d4 * loop_bundle["p1_full_0"][None, :]
        p2_full_zk = (
            d6 * loop_bundle["p2_full_0"][None, :]
            if 2 == self.loop_order
            else None
        )
        pquad_full_zk = (
            d4 * loop_bundle["pquad_full_0"][None, :]
            if 2 == self.loop_order
            else None
        )

        sigma2_0 = float(loop_bundle["sigma2_0"])
        if self.use_ir_resummation:
            sigma2_z = (d_z * d_z) * sigma2_0
            nw_ratio = loop_bundle["p_nw0_eval"] / p_lin0_eval
            p_lin_nw_zk = p_lin_full_zk * nw_ratio[None, :]
            p_lin_use = ir_resum_piece(
                x_full=p_lin_full_zk,
                x_nw=p_lin_nw_zk,
                k_h=self._k_eval_h,
                sigma2_z=sigma2_z,
                loop_order=self.loop_order,
                piece_order=0,
            )
            p1_nw_zk = d4 * loop_bundle["p1_nw_0"][None, :]
            p1_use = ir_resum_piece(
                x_full=p1_full_zk,
                x_nw=p1_nw_zk,
                k_h=self._k_eval_h,
                sigma2_z=sigma2_z,
                loop_order=self.loop_order,
                piece_order=1,
            )
            if 2 == self.loop_order:
                p2_nw_zk = d6 * loop_bundle["p2_nw_0"][None, :]
                p2_use = ir_resum_piece(
                    x_full=p2_full_zk,
                    x_nw=p2_nw_zk,
                    k_h=self._k_eval_h,
                    sigma2_z=sigma2_z,
                    loop_order=2,
                    piece_order=2,
                )
                pquad_nw_zk = d4 * loop_bundle["pquad_nw_0"][None, :]
                # The counterterm k^2 P_quad enters at two loops, so quad is
                # a piece of order L = 2: its wiggles get D_0 = exp(-y), as
                # those of the two loops do. pquad_use is still 2 P_quad;
                # counterterm_templates halves it.
                pquad_use = ir_resum_piece(
                    x_full=pquad_full_zk,
                    x_nw=pquad_nw_zk,
                    k_h=self._k_eval_h,
                    sigma2_z=sigma2_z,
                    loop_order=2,
                    piece_order=2,
                )
            else:
                p2_use = None
                pquad_use = None
        else:
            p_lin_use = p_lin_full_zk
            p1_use = p1_full_zk
            p2_use = p2_full_zk
            pquad_use = pquad_full_zk

        # --- 5. BACKGROUND AND PARAMETERIZED COUNTERTERMS ---
        # c(z) = c_bg(z) + delta_c(z), each [nz, n_ct] (section Counterterm
        # modes and parameter names of the README).
        #   - c_bg: the fit of fit_background_counterterms to p_uv_zk at each
        #     z, from the IR-resummed pieces; or the given c_bg; or 0.
        #   - delta_c, by mode. "constant": the same row at every z.
        #     "spline": delta_c[z, a] = sum_j B[z, j] c[a, j], with the
        #     B-splines B [nz, n_spline] of bspline_basis, as the product of
        #     matrices B @ c.T. "pca": first the coefficients
        #     c[a, j] = (U gamma)[a*n_spline + j] (load_pca_basis), then the
        #     same sum.
        # The stage hands c_total_zk [nz, n_ct] to the assembly.
        if self.calibrate_background:
            c_bg_zk = fit_background_counterterms(
                k_h=self._k_eval_h,
                d_z=d_z,
                p_lin_zk=p_lin_use,
                p_1loop_zk=p1_use,
                p_ref_zk=p_uv_arr,
                p_2loop_zk=p2_use,
                p_quad_zk=pquad_use,
                loop_order=self.loop_order,
                k_c0=self.k_fit_z0,
                k_min_fit=self.k_min_fit,
                lam=self.fit_lambda,
                k_nl=self.k_nl,
            )
        elif c_bg_input is not None:
            c_bg_zk = c_bg_input
        else:
            c_bg_zk = np.zeros((nz, self.n_ct), dtype=np.float64)

        # The row of "constant" repeated as a read-only view; the sum below
        # makes c_total_zk an array of its own.
        if "constant" == self.counterterm_mode:
            delta_c_zk = np.broadcast_to(
                ct_canon[None, :],
                (nz, self.n_ct),
            )
        elif "spline" == self.counterterm_mode:
            basis = bspline_basis(
                z_eval=z_arr,
                n_b=self.n_spline,
                z_min=self.spline_zmin,
                z_max=self.spline_zmax,
            )
            delta_c_zk = basis @ ct_canon.T
        else:
            # "pca": U @ gamma has the length n_ct*n_spline. The reshape in
            # C order makes entry a*n_spline + j the coefficient (a, j).
            basis = bspline_basis(
                z_eval=z_arr,
                n_b=self.n_spline,
                z_min=self.spline_zmin,
                z_max=self.spline_zmax,
            )
            delta_coeffs = (self._pca_basis @ ct_canon).reshape(
                self.n_ct,
                self.n_spline,
            )
            delta_c_zk = basis @ delta_coeffs.T

        c_total_zk = c_bg_zk + delta_c_zk

        # --- 6. ASSEMBLE EFT SPECTRUM AND OPTIONAL UV COMPLETION ---
        # P_EFT = P_lin + P_1 (+ P_2 at two loops) + sum_a c_a(z) T_a(k, z),
        # from the pieces of stage 4. The shapes T_a of counterterm_templates
        # come from the same pieces and carry the minus sign of the
        # counterterms (section The EFT matter power spectrum and
        # counterterms of the README).
        #
        # With k_UV and p_uv_zk both present, the values above k_UV/D(z)
        # become A(z) P_UV, with the A(z) that makes P continuous there
        # (section The UV completion).
        p_eft = assemble_eft_pk(
            k_h=self._k_eval_h,
            p_lin=p_lin_use,
            p_1loop=p1_use,
            counterterms=c_total_zk,
            p_2loop=p2_use,
            p_quad_cudeft=pquad_use,
            loop_order=self.loop_order,
            k_nl=self.k_nl,
        )

        uv_applied = False
        if effective_k_uv is not None and p_uv_arr is not None:
            p_eft = apply_uv_completion(
                k_h=self._k_eval_h,
                p_eft_zk=p_eft,
                p_uv_zk=p_uv_arr,
                k_uv_z=effective_k_uv / d_z,
            )
            uv_applied = True

        # --- 7. VALIDATE POSITIVITY AFTER UV COMPLETION ---
        # A value that is not finite always raises. A value of 0 or below
        # raises when reject_nonpos is True, with the place of the smallest
        # value in the message: np.unravel_index turns the flat index of
        # np.argmin into (iz, ik). The check comes after the UV completion,
        # so it covers the values that the completion replaced.
        if not np.all(np.isfinite(p_eft)):
            raise NonPositivePowerError(
                "cudeft_pk: assembled EFT power spectrum contains non-finite "
                "values."
            )
        if reject_nonpos and np.any(0.0 >= p_eft):
            min_idx = np.unravel_index(int(np.argmin(p_eft)), p_eft.shape)
            raise NonPositivePowerError(
                f"cudeft_pk: EFT power spectrum became non-positive "
                f"(min P_EFT = {float(p_eft[min_idx]):.4e} (Mpc/h)^3 at "
                f"z = {float(z_arr[min_idx[0]]):.3f}, "
                f"k = {float(self._k_eval_h[min_idx[1]]):.4f} h/Mpc)."
            )

        # The result: the metadata and the arrays. A read-only copy enters
        # the output cache, and the caller gets new copies of it.
        metadata = {
            "loop_order": self.loop_order,
            "lambda_cutoff": self.lambda_cutoff,
            "use_ir_resummation": self.use_ir_resummation,
            "sigma2_0": sigma2_0,
            "counterterm_mode": self.counterterm_mode,
            "counterterm_names": self.counterterm_names,
            "n_spline": self.n_spline,
            "spline_zmin": self.spline_zmin,
            "spline_zmax": self.spline_zmax,
            "n_pca": self.n_pca,
            "calibrate_background": self.calibrate_background,
            "uv_completion_applied": uv_applied,
            "k_uv": effective_k_uv,
            "k_nl": self.k_nl,
            "loop_sha256": loop_sha,
            "output_sha256": output_sha,
            "loop_input_sha256": loop_hashes,
            "output_input_sha256": output_hashes,
        }
        payload: dict[str, object] = {
            "z": z_arr,
            "k_h": self._k_eval_h,
            "p_eft": p_eft,
            "p_linear": p_lin_full_zk,
            "p_linear_ir": p_lin_use,
            "growth": d_z,
            "counterterms": c_total_zk,
            "c_bg": c_bg_zk,
            "metadata": metadata,
        }
        frozen = _freeze_dict_arrays(payload)
        _lru_put(
            self._output_cache,
            output_sha,
            frozen,
            self._output_cache_size,
        )
        return self._copy_result(
            frozen,
            loop_cache_hit=loop_cache_hit,
            output_cache_hit=False,
        )

    def build_interpolator(
        self,
        result: Mapping[str, object],      # dictionary returned by prepare()
        h: float | None = None,            # H0/100 -> physical Mpc units if set
        extrap_kmin: float | None = None,  # lower continuation limit
        extrap_kmax: float | None = None,  # upper continuation limit
    ) -> PowerSpectrumInterpolator:
        """Build a PowerSpectrumInterpolator of P_EFT from a result of prepare.

        With h, the interpolator is in the units of Cobaya: k = h k_h in
        1/Mpc and P = P_h/h^3 in Mpc^3, because the same spectrum in h-units
        has P_h(k_h) = h^3 P(h k_h). Without h it keeps the h-units.

        Arguments:
          result      = a dict with the entries z, k_h and p_eft, such as
                        the result of prepare.
          h           = H_0/(100 km/s/Mpc), above 0, or None.
          extrap_kmin = the lower limit of the power law, in the units of
                        the interpolator, or None
                        (PowerSpectrumInterpolator).
          extrap_kmax = the upper limit of the power law, or None.

        Returns:
          a new PowerSpectrumInterpolator, with units "Mpc" if h is given
          and "Mpc/h" otherwise.

        Raises:
          ValueError for an h that is not a finite number above 0, and the
          ValueError of PowerSpectrumInterpolator, for example for a p_eft
          with a value of 0 or below (from prepare with reject_nonpositive
          False).
          ModuleNotFoundError if SciPy is not installed.
        """
        z_arr = np.asarray(result["z"], dtype=np.float64)
        k_h = np.asarray(result["k_h"], dtype=np.float64)
        p_h = np.asarray(result["p_eft"], dtype=np.float64)
        if h is None:
            return PowerSpectrumInterpolator(
                z=z_arr,
                k=k_h,
                pk=p_h,
                extrap_kmin=extrap_kmin,
                extrap_kmax=extrap_kmax,
                logP=False,
                units="Mpc/h",
            )
        little_h = _require_positive_real(h, "h")
        return PowerSpectrumInterpolator(
            z=z_arr,
            k=little_h * k_h,
            pk=p_h / (little_h ** 3),
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
            logP=False,
            units="Mpc",
        )
