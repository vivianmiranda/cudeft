"""Tree-level matter bispectrum producer on the uniform 4D triangle grid.

This module computes the gravity-only Standard Perturbation Theory (SPT)
tree-level matter bispectrum

    B_tree(k1, k2, k3; z) = 2 [F_2(k1, k2) P_lin(k1, z) P_lin(k2, z) + 2 perms]

on the uniform four-dimensional coordinate grid used by CosmoLike Core's
three-point projection engine and ``bihalofit`` baseline contract:

  - z    = uniform redshifts [nz], starting at z >= 0 (default 49 nodes on
           [0.0, 3.1]);
  - logk = uniform ln(r) [nk], where r = k_m is the middle triangle side in
           h/Mpc (default 193 nodes on [-18.0, 12.0]);
  - logu = uniform ln(u) [nu], where u = k_s / k_m in (0, 1] is the ratio of
           the short side to the middle side (default 97 nodes on [-24.0, 0.0]);
  - v    = uniform (k_l - k_m) / k_s in [0, 1] [nv], where k_l is the long
           side (default 33 nodes on [0.0, 1.0]).

The output array ``log_bispectrum`` is a flat C-order float64 buffer of length
``nz * nk * nu * nv`` holding ``ln B_tree`` with ``B_tree`` in ``(Mpc/h)^6``.

Region split and numerical accuracy
-----------------------------------
Every evaluation uses a single uniform-in-ln(k) log-linear power table
``(log_klin, log_plin)`` with straight-line power-law continuation beyond its
endpoints, matching ``cudeft_spectrum_logp`` in ``source/structs.c``. The 3D
triangle slice ``(nk, nu, nv)`` is partitioned into two disjoint sets:

  1. Physical region evaluated directly by ``cudeft.b_mmm(..., term="0")``:
     triangles with ``u >= 1e-4``, ``k_s > 1e-5 h/Mpc``, all side logarithms
     within ``[-40, 40]``, and all evaluated ``ln P`` within ``[-300, 48]``.
     This stays well above ``cudeft``'s ``SPT_MIN_NORM2 = 1e-12`` side-length
     floor, well inside its ``MAX_ABS_LN = 50`` check, and above the region
     where ``1 / u`` cancellation degrades naive sums of ``F_2``.
  2. Squeezed, infrared and ultraviolet corner: all remaining triangles,
     evaluated with the exact algebraically factored tree-level formula in
     ``(r, u, v)`` directly in log space on the same log-linear power table.
     Factoring out ``P_s P_m`` and evaluating ``ln P(k_l) - ln P(k_m)``
     without subtracting large logarithms eliminates both ``1 / u``
     cancellation as ``u -> 0`` and float64 underflow/overflow at extreme
     ``k``.

Importing this module requires NumPy and ``cudeft`` only; it does not import
Cobaya or SciPy.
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

# Default uniform 4D triangle grid matching bihalofit and CosmoLike's 3PCF
# engine (cosmolike_core.raw.threepcf.PhysicsModel).
DEFAULT_BASELINE_NZ = 49           # default output redshift node count
DEFAULT_BASELINE_NK = 193          # default ln(r) middle-side node count
DEFAULT_BASELINE_NU = 97           # default ln(u) short/middle ratio count
DEFAULT_BASELINE_NV = 33           # default v = (long - middle)/short count
DEFAULT_BASELINE_ZMAX = 3.1        # default largest output redshift
DEFAULT_BASELINE_LOGK_MIN = -18.0  # default smallest ln(r), r in h/Mpc
DEFAULT_BASELINE_LOGK_MAX = 12.0   # default largest ln(r), r in h/Mpc
DEFAULT_BASELINE_LOGU_MIN = -24.0  # default smallest ln(u), u = k_s / k_m

# Grid validation bounds matching bihalofit and cudeft's C checks.
MIN_AXIS_NODES = 4                 # smallest node count on a uniform 4D axis
MIN_SPECTRUM_NODES = 2             # smallest row count of a linear P(k) table
UNIFORM_AXIS_ULP_TOL = 64.0        # uniform-axis tolerance in units of eps
UNIFORM_LOGK_STEP_TOL = 5.0e-4     # half of cudeft ROW_TOLERANCE = 1e-3
GROWTH_ZERO_TOL = 1.0e-12          # allowed |D(0) - 1| tolerance
C_INT32_MAX = int(np.iinfo(np.int32).max)  # largest C int32 count

# Region-split thresholds between cudeft.b_mmm and the cancellation-free
# log-space corner evaluator. In source/structs.c, cudeft zeroes F_2 when
# k^2 <= SPT_MIN_NORM2 = 1e-12 (k <= 1e-6 h/Mpc), rejects |ln k| > 50 or
# ln P > 50, and loses digits from 1/u cancellation below u = 1e-4.
CUDEFT_MIN_U = 1.0e-4              # smallest u = k_s / k_m sent to cudeft
CUDEFT_MIN_KS = 1.0e-5             # smallest short side k_s [h/Mpc] for cudeft
LOG_CUDEFT_MIN_KS = float(np.log(CUDEFT_MIN_KS))  # ln(CUDEFT_MIN_KS)
CUDEFT_MAX_ABS_LOGK = 40.0         # largest |ln k_i| sent to cudeft.b_mmm
CUDEFT_MAX_TABLE_ABS_LOGK = 48.0   # largest |ln k| in table for cudeft.b_mmm
CUDEFT_MAX_LOGP = 48.0             # largest ln P sent to cudeft.b_mmm
CUDEFT_MIN_LOGP = -300.0           # smallest ln P before P_i P_j underflows
CUDEFT_MIN_LAMBDA = 1.0e-4         # cudeft MIN_LAMBDA lower bound [h/Mpc]
CUDEFT_MAX_LOG_LAMBDA = 48.0       # upper bound on ln(lambda_cutoff)
DEFAULT_LAMBDA_CUTOFF = 10.0       # default cutoff passed to cudeft [h/Mpc]
DEFAULT_BLOCK_SIZE = 65536         # default triangles per evaluation chunk
DEFAULT_RESAMPLE_MIN_NODES = 256   # minimum uniform ln k nodes when resampling

# Standard Perturbation Theory F_2 kernel rational coefficients.
F2_CONST = 5.0 / 7.0               # monopole coefficient in F_2
F2_QUAD = 2.0 / 7.0                # quadrupole coefficient in F_2
F2_ML_LEAD = 3.0 / 7.0             # leading squeezed F_2(k_m, k_l) coeff
LN_TWO = float(np.log(2.0))        # ln(2) prefactor of B_tree


# ---------------------------------------------------------------------------
# Validation and content-hashing helpers
# ---------------------------------------------------------------------------

def _is_finite_real(value) -> bool:
    """Return True for a finite real scalar that is not a Boolean.

    Arguments:
      value = candidate scalar value.

    Returns:
      True if value is a finite real non-Boolean number, else False.
    """
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(value))
    )


def _reject_masked(
    value,      # candidate array-like input
    name: str,  # argument name used in error messages
) -> None:
    """Raise ValueError for a NumPy masked array, whose mask asarray drops.

    Arguments:
      value = candidate array-like input.
      name  = argument name for error reporting.

    Raises:
      ValueError if value is a NumPy masked array.
    """
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} cannot be a masked array.")


def _axis(
    values,                        # coordinate sequence to copy and validate
    name: str,                     # axis name used in error messages
    uniform: bool = False,         # True requires uniform node spacing
    minimum: int = MIN_AXIS_NODES, # smallest permitted node count
) -> np.ndarray:
    """Copy a 1D strictly increasing finite coordinate axis.

    Arguments:
      values  = sequence or 1D array of coordinates.
      name    = axis name for error messages.
      uniform = if True, verify equal spacing within UNIFORM_AXIS_ULP_TOL eps.
      minimum = smallest permitted node count.

    Returns:
      new 1D C-contiguous float64 array [n].

    Raises:
      ValueError if values is masked, not 1D, shorter than minimum, contains
      non-finite entries, is not strictly increasing, or fails the uniformity
      check.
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
    value,        # candidate integer count
    name: str,    # count name used in error messages
    minimum: int, # smallest permitted integer value
) -> int:
    """Validate an explicit integer count within the C int32 range.

    Arguments:
      value   = candidate integer count (int or integral float, not bool).
      name    = name used in error messages.
      minimum = smallest permitted value.

    Returns:
      validated Python int.

    Raises:
      ValueError if value is non-integral, below minimum, or above C_INT32_MAX.
    """
    if not _is_finite_real(value) or int(value) != value or minimum > value:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    if C_INT32_MAX < value:
        raise ValueError(f"{name} exceeds the C integer range.")
    return int(value)


def _values(
    values,                 # candidate numerical array
    shape: tuple[int, ...], # required array shape
    name: str,              # array name used in error messages
    positive: bool = False, # True requires every element strictly positive
) -> np.ndarray:
    """Copy and validate a finite float64 array of declared shape.

    Arguments:
      values   = array-like numeric values.
      shape    = expected tuple shape.
      name     = array name for error messages.
      positive = if True, refuse any element <= 0.

    Returns:
      new C-contiguous float64 array with shape ``shape``.

    Raises:
      ValueError if masked, wrong shape, non-finite, or non-positive when
      positive is True.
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
    """Validate the loop-momentum cutoff passed through to cudeft.b_mmm.

    Even though term="0" performs no loop integral, cudeft_check_bispec_request
    validates lambda > 1e-4 h/Mpc and ln(lambda) <= 50.

    Arguments:
      lambda_cutoff = cutoff wavenumber Lambda [h/Mpc].

    Returns:
      validated cutoff as Python float.

    Raises:
      ValueError if lambda_cutoff is non-finite, <= 1e-4 h/Mpc, or exceeds
      exp(CUDEFT_MAX_LOG_LAMBDA).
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
    arrays: dict[str, np.ndarray], # named input arrays to digest
    settings: dict,                # scalar settings and numerical controls
) -> dict[str, str]:
    """Compute SHA-256 digests of array shapes, dtypes, bytes and controls.

    Matches the exact canonical hashing scheme of CosmoLike Core's
    ``BiHalofitProducer`` so cache keys and provenance records are directly
    comparable across bispectrum theory blocks.

    Arguments:
      arrays   = mapping from input name to array-like buffer.
      settings = JSON-serializable dictionary of scalar controls.

    Returns:
      mapping from each sorted array name (plus "settings") to its hex SHA-256.

    Raises:
      ValueError if any array is masked or settings contains NaN/Infinity.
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
# Uniform-in-ln(k) log-linear linear power spectrum matching cudeft
# ---------------------------------------------------------------------------

def _is_uniform_logk(log_k: np.ndarray) -> bool:
    """Return True if log_k is evenly spaced within UNIFORM_LOGK_STEP_TOL.

    Uses the exact row-placement test of check_spectrum in source/structs.c,
    with half the C tolerance so accepted grids always pass cudeft's check.

    Arguments:
      log_k = 1D strictly increasing finite ln(k) array [nrows].

    Returns:
      True if every row sits within UNIFORM_LOGK_STEP_TOL * dk of its uniform
      position, else False.
    """
    nrows = log_k.size
    step = (log_k[-1] - log_k[0]) / float(nrows - 1)
    if 0.0 >= step:
        return False
    places = (log_k - log_k[0]) / step
    expected = np.arange(nrows, dtype=np.float64)
    return bool(np.all(np.abs(places - expected) < UNIFORM_LOGK_STEP_TOL))


def _prepare_uniform_logk_table(
    k: np.ndarray,     # strictly increasing positive wavenumbers [h/Mpc] [nk]
    log_p: np.ndarray, # ln P_lin values, 1D [nk] or 2D [nz, nk]
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure the linear spectrum lies on an evenly spaced ln(k) grid.

    If ``ln(k)`` is already uniform within ``UNIFORM_LOGK_STEP_TOL`` of its
    spacing (for example logarithmic grids ``10**np.linspace(...)``), the table
    is returned without resampling. Otherwise ``ln P`` is linearly interpolated
    in ``ln k`` onto a uniform grid covering ``[ln k[0], ln k[-1]]``.

    Arguments:
      k     = 1D strictly increasing positive wavenumber array [nk].
      log_p = 1D [nk] or 2D [nz, nk] finite array of ln P_lin(k).

    Returns:
      tuple ``(log_klin, log_plin)`` where ``log_klin`` is 1D uniform float64
      [n_uniform] and ``log_plin`` has shape [n_uniform] or [nz, n_uniform].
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
    nz = log_p.shape[0]
    log_plin_2d = np.empty((nz, n_uniform), dtype=np.float64, order="C")
    for row in range(nz):
        log_plin_2d[row] = np.interp(log_klin, log_k_in, log_p[row])
    return log_klin, log_plin_2d


class _LogLinearSpectrum:
    """Piecewise-linear ln P(ln k) table matching cudeft_spectrum_logp.

    Between rows ``i`` and ``i + 1``, ``ln P`` is linear in ``ln k`` with slope
    ``(log_plin[i + 1] - log_plin[i]) / dk``. Outside the table, the first and
    last intervals continue as straight lines (power laws in k).
    """

    def __init__(
        self,
        log_klin: np.ndarray, # uniform increasing ln(k) grid [nrows]
        log_plin: np.ndarray, # ln P_lin(k) at log_klin, P in (Mpc/h)^3 [nrows]
    ) -> None:
        """Store table spacings, per-interval slopes and cudeft bounds check.

        Arguments:
          log_klin = 1D uniform increasing float64 ln(k) array [nrows >= 2].
          log_plin = 1D finite float64 ln P(k) array [nrows].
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
        # Table-level validity for cudeft_check_bispec_request: every row must
        # satisfy |ln k| <= 50 and ln P <= 50 (we enforce a 48 safety margin).
        self.table_ok_for_cudeft = (
            CUDEFT_MAX_TABLE_ABS_LOGK >= float(np.max(np.abs(self.log_klin)))
            and CUDEFT_MAX_LOGP >= float(np.max(self.log_plin))
        )

    def eval_logp(self, logk: np.ndarray) -> np.ndarray:
        """Evaluate ln P(k) matching cudeft_spectrum_logp in source/structs.c.

        Arguments:
          logk = array of ln(k) query points, k in h/Mpc.

        Returns:
          float64 array of ln P(k) with the same shape as logk.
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
        logk: np.ndarray,       # ln(k_m) query points [n]
        delta_logk: np.ndarray, # nonnegative step ln(1 + u * v) [n]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ln P(k_m) and ln P(k_m * e^{delta}) without cancellation.

        When ``logk`` and ``logk + delta_logk`` fall in the same linear segment
        (including both extrapolating below row 0 or above the last row), the
        difference is ``slope[i_m] * delta_logk`` directly, avoiding subtraction
        of large nearly equal logarithms when ``u -> 0``. When the step crosses
        one or more table knots ``i_l > i_m``, the exact piecewise-linear sum
        across the boundary preserves full precision even when ``delta_logk``
        is tiny and straddles a knot.

        Arguments:
          logk       = 1D float64 array of ln(k_m) [n].
          delta_logk = 1D nonnegative float64 array of ln(k_l / k_m) [n].

        Returns:
          tuple ``(log_pm, dln_p, slope_m)`` of 1D float64 arrays [n]:
            log_pm  = ln P(k_m);
            dln_p   = ln P(k_l) - ln P(k_m);
            slope_m = local slope d(ln P)/d(ln k) in the cell of k_m.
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

        # Since delta_logk >= 0, k_l >= k_m so i_l >= i_m always. Computing the
        # cell shift from offset_m + delta_logk avoids adding tiny delta_logk
        # to a large x_m.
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
            # offset_l is the exact distance past knot il_c:
            #   (offset_m + delta_logk) - (i_l - i_m) * dk.
            # Subtracting (i_l - i_m) * dk from off_c first keeps the small
            # delta_logk term accurate when i_l == i_m + 1.
            offset_l = (off_c - (il_c - im_c) * self.dk) + delta_logk[crossed]
            dln_p[crossed] = (
                (self.log_plin[il_c] - self.log_plin[im_c + 1])
                + d_to_next_knot * self.slopes[im_c]
                + offset_l * self.slopes[il_c]
            )
        return log_pm, dln_p, slope_m


# ---------------------------------------------------------------------------
# Producer class
# ---------------------------------------------------------------------------

class TreeBispectrumProducer:
    """Build and cache 4D tree-level matter bispectrum tables via cudeft.

    The producer retains the uniform output coordinates ``(z, logk, logu, v)``
    and a one-entry SHA-256 cache of the most recently prepared table. Edits to
    public axes or numeric controls between calls are detected and re-validated
    before any calculation runs.

    Two redshift-evolution modes are supported:
      - ``"factorized"`` (default): evaluate ``ln B_tree(0, r, u, v)`` once at
        ``z = 0`` and broadcast ``ln B(z) = ln B(0) + 4 ln D(z)`` using the
        supplied linear growth table ``D(z)``.
      - ``"evolving"``: evaluate ``ln B_tree`` independently on each output
        redshift slice using ``P_lin(k, z)`` interpolated in ``ln P`` vs ``z``.
    """

    def __init__(
        self,
        z=None,                              # uniform output redshifts [nz]
        logk=None,                           # uniform ln(r) middle sides [nk]
        logu=None,                           # uniform ln(u) side ratios [nu]
        v=None,                              # uniform (long - mid)/short [nv]
        boost: int = 1,                      # C table upsampling factor (>= 1)
        domain: str = "error",               # "error" or "clamp" out-of-grid
        block_size: int = DEFAULT_BLOCK_SIZE,# triangles per evaluation chunk
        lambda_cutoff: float = DEFAULT_LAMBDA_CUTOFF,  # cudeft cutoff [h/Mpc]
        growth_mode: str = "factorized",     # "factorized" or "evolving"
    ) -> None:
        """Validate the uniform 4D output axes and store evaluation settings.

        Arguments:
          z             = uniform output redshift array [nz], z >= 0. None
                          selects 49 nodes on [0.0, 3.1].
          logk          = uniform ln(r) array [nk], r in h/Mpc. None selects
                          193 nodes on [-18.0, 12.0].
          logu          = uniform ln(u) array [nu], u = k_s / k_m <= 1. None
                          selects 97 nodes on [-24.0, 0.0].
          v             = uniform v array [nv] in [0, 1]. None selects 33 nodes
                          on [0.0, 1.0].
          boost         = integer refinement factor forwarded to CosmoLike's C
                          table reader (>= 1; default 1).
          domain        = out-of-domain query policy: "error" or "clamp".
          block_size    = maximum triangles passed in each cudeft.b_mmm or
                          corner-evaluation chunk (>= 1).
          lambda_cutoff = loop-momentum cutoff passed to cudeft.b_mmm [h/Mpc],
                          strictly above 1e-4 h/Mpc.
          growth_mode   = "factorized" (scale z = 0 table by D(z)^4) or
                          "evolving" (evaluate per-z P_lin(k, z)).

        Raises:
          ValueError for invalid axes, counts, domain, cutoff or growth_mode.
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
        self._checked_axis_objects = (self.z, self.logk, self.logu, self.v)
        self._checked_axes = self._axis_key()
        self._latest_cache = None
        self._geometry = None

    def _axis_key(self) -> tuple:
        """Fingerprint the public axes and boost to detect in-place edits.

        Returns:
          hashable tuple of boost and each axis's shape, dtype and raw bytes.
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
        z,    # candidate redshift axis
        logk, # candidate ln(r) axis
        logu, # candidate ln(u) axis
        v,    # candidate v axis
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Validate all four uniform 4D baseline axes.

        Arguments:
          z, logk, logu, v = candidate 1D uniform coordinate arrays.

        Returns:
          tuple ``(z, logk, logu, v)`` of newly owned C-contiguous float64
          arrays.

        Raises:
          ValueError if any axis fails uniformity, bounds, positivity or C
          int32 index range checks.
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
        """Precompute and cache triangle shape factors on ``(logk, logu, v)``.

        All angular quantities (``cos_sm``, ``cos_sl``, ``k2_theta``,
        ``reg_sm``, ``reg_sl``, ``f2_ml_over_u2``, ``ln(1 + u v)``,
        ``ln(1 + u)``) depend only on the ``(nu, nv)`` shape plane, which has
        only ``97 * 33 = 3,201`` entries on the default grid. The static
        geometric split separating candidate ``cudeft.b_mmm`` triangles from
        the squeezed/IR/UV corner is also precomputed once per grid.

        Returns:
          dictionary of cached 1D/2D shape arrays and static index partitions.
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

        # Shape plane [nu, nv] with v varying fastest (C order).
        logu_2d = np.broadcast_to(self.logu[:, None], (nu, nv))
        v_2d = np.broadcast_to(self.v[None, :], (nu, nv))
        u_2d = np.exp(logu_2d)
        uv_2d = u_2d * v_2d
        one_plus_uv = 1.0 + uv_2d
        delta_logk_2d = np.log1p(uv_2d)
        log1p_u_2d = np.log1p(u_2d)

        # In cudeft's convention k3 = -k1 - k2 with k1 = k_m = r,
        # k2 = k_s = u * r, k3 = k_l = r * (1 + u * v):
        #   k3^2 = k1^2 + k2^2 + 2 k1 k2 cos(theta)
        # gives the exact cancellation-free cosine between k_s and k_m:
        #   cos_sm = v + 0.5 * u * (v^2 - 1).
        v_sq = v_2d * v_2d
        cos_sm = v_2d + 0.5 * u_2d * (v_sq - 1.0)
        k2_theta = np.arccos(np.clip(cos_sm, -1.0, 1.0))

        # Cancellation-free squeezed-limit factorization of F_2(k_s, k_m),
        # F_2(k_s, k_l) and F_2(k_m, k_l) / u^2:
        #   F_2(k_s, k_m) = reg_sm + v / (2 u)
        #   F_2(k_s, k_l) = reg_sl - v / (2 u)
        #   F_2(k_m, k_l) = u^2 * f2_ml_over_u2
        # Factoring u^2 out of F_2(k_m, k_l) evaluates F_2(k_m, k_l) * P_l/P_s
        # as f2_ml_over_u2 * exp(2 ln u + ln P_l - ln P_s), preventing
        # premature u^2 underflow and exp(ln P_l - ln P_s) overflow.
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

        # Static geometric partition of the 3D grid [nk, nu, nv].
        # Physical candidates must satisfy u >= 1e-4, k_s > 1e-5 h/Mpc, and
        # |ln k_1|, |ln k_2|, |ln k_3|, |ln(k_1 + k_2)| <= 40. Checking
        # ln(k_1 + k_2) = ln r + ln(1 + u) bounds cudeft's check_continuation
        # upper momentum k_last = max(k_1 + k_2).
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
        spec: _LogLinearSpectrum, # log-linear power spectrum table
        geometry: dict,           # cached triangle geometry
        flat_indices: np.ndarray, # flat indices into [nk, nu, nv]
    ) -> np.ndarray:
        """Evaluate ln B_tree on corner triangles in log space.

        Computes the exact tree-level bispectrum

            ln B_tree = ln 2 + ln P_s + ln P_m + ln(bracket),
            bracket   = reg_sm + reg_sl * exp(dlnP)
                        - 0.5 * v * expm1(dlnP) / u
                        + (F_2(k_m, k_l) / u^2) * exp(2 ln u + ln P_l - ln P_s)

        using the exact same log-linear power table as ``cudeft.b_mmm``.

        Arguments:
          spec         = uniform log-linear power spectrum table.
          geometry     = cached output of ``_triangle_geometry()``.
          flat_indices = 1D intp array of flat triangle indices in [0, ntri).

        Returns:
          1D float64 array of ln B_tree for each triangle in flat_indices.

        Raises:
          ValueError if any triangle produces a non-finite or non-positive
          bispectrum.
        """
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

        # (P_m - P_l) / (u * P_m) = -expm1(dlnP) / u; at u == 0 the limit is
        # -slope_m * v. The guard denominator avoids division by zero inside
        # np.where.
        zero_u = 0.0 == u_c
        safe_u = np.where(zero_u, 1.0, u_c)
        expm1_over_u = np.where(
            zero_u,
            slope_m * v_c,
            np.expm1(dln_p) / safe_u,
        )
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
        spec: _LogLinearSpectrum, # log-linear power spectrum for one redshift
        geometry: dict,           # cached triangle geometry
        out_slice: np.ndarray,    # 1D output buffer of length nk * nu * nv
    ) -> tuple[int, int]:
        """Fill one 3D ``(nk, nu, nv)`` slice of ``ln B_tree``.

        Splits the slice into physical triangles evaluated by
        ``cudeft.b_mmm(..., term="0")`` and corner triangles evaluated by the
        cancellation-free log-space formula, both in bounded chunks of
        ``self.block_size``.

        Arguments:
          spec      = uniform log-linear power spectrum at this redshift.
          geometry  = cached output of ``_triangle_geometry()``.
          out_slice = 1D float64 buffer [nk * nu * nv] written in place.

        Returns:
          tuple ``(n_cudeft, n_corner)`` giving the counts evaluated by
          ``cudeft.b_mmm`` and by the corner evaluator.

        Raises:
          ValueError if any triangle yields a non-finite or non-positive B_tree.
        """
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
                # Verify that every side (and k_1 + k_2 for check_continuation)
                # has ln P inside [CUDEFT_MIN_LOGP, CUDEFT_MAX_LOGP] so
                # cudeft.b_mmm neither rejects the table nor underflows P_i P_j.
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

        # Region (a): physical triangles evaluated directly by cudeft.b_mmm.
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

        # Region (b): squeezed / IR / UV corner in cancellation-free log space.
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
        tables: dict,                  # linear power and background tables
        p_linear_zk=None,              # optional P_lin(z, k) [nz_bg, nk_pow]
        native_input_hash: bool = True,# also hash native output arrays
    ) -> dict:
        """Prepare the 4D tree-level ``ln B`` table, reusing exact cache hits.

        In ``"factorized"`` mode, ``tables`` must supply ``k``, ``p_linear0``,
        ``z``, ``growth`` and ``omega_m_z`` (plus optional
        ``omega_m_redshift``). In ``"evolving"`` mode, ``tables`` must supply
        ``k``, ``z`` and ``omega_m_z``, and ``p_linear_zk`` of shape
        ``[nz_bg, nk_pow]`` must be supplied either as the ``p_linear_zk``
        argument or as ``tables["p_linear_zk"]``.

        Arguments:
          tables            = dictionary of input arrays in h-units:
                                k                [nk_pow] in h/Mpc;
                                p_linear0        [nk_pow] in (Mpc/h)^3;
                                z                [nz_bg] starting at 0;
                                growth           [nz_bg] with D(0) = 1;
                                omega_m_z        [n_omega] positive Omega_m(z);
                                omega_m_redshift [n_omega] optional z axis for
                                                 omega_m_z (defaults to z);
                                p_linear_zk      [nz_bg, nk_pow] optional here
                                                 in evolving mode.
          p_linear_zk       = optional 2D array P_lin(z, k) [(Mpc/h)^3] on
                              ``(tables["z"], tables["k"])`` for evolving mode.
          native_input_hash = if True, include SHA-256 digests of the output
                              native arrays in metadata["native_input_sha256"].

        Returns:
          dictionary with keys ``"native"``, ``"metadata"``,
          ``"background_z"`` and ``"background_omega_m_z"``, matching the
          ``bihalofit`` and CosmoLike Core 3PCF table contract.

        Raises:
          ValueError for missing, non-finite, non-positive or mis-shaped
          inputs, or if any evaluated B_tree is non-positive or non-finite.
        """
        if not isinstance(native_input_hash, (bool, np.bool_)):
            raise ValueError("native_input_hash must be a boolean.")
        if self.domain not in ("error", "clamp"):
            raise ValueError("Baseline domain must be 'error' or 'clamp'.")
        if self.growth_mode not in ("factorized", "evolving"):
            raise ValueError(
                "growth_mode must be 'factorized' or 'evolving'."
            )

        # Re-validate mutable settings and axes before any work or cache read.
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

        # Copy and stage consumed inputs for deterministic SHA-256 caching.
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
            return latest[1]

        # Validate physical ranges and shapes after cache miss.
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

            # Broadcast B_tree(z) = B_tree(0) * D(z)^4 in log space, slice by
            # slice, writing directly into the flat C-order buffer.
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
            exact_z_match = np.array_equal(self.z, bg_z)
            for row in range(nz_out):
                if exact_z_match:
                    log_p_slice = log_p_zk[row]
                else:
                    z_val = float(self.z[row])
                    idx = int(np.searchsorted(bg_z, z_val, side="right")) - 1
                    idx = max(0, min(idx, bg_z.size - 2))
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
        # Publish the cache key and result atomically as one tuple assignment.
        self._latest_cache = (key, result)
        return result
