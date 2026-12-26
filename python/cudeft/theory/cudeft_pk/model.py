"""One-loop and two-loop EFT matter power spectrum producer and interpolator.

This module computes the effective field theory of large-scale structure
(EFTofLSS) matter power spectrum P_EFT(k, z) independently of Cobaya, so it
can be used both in standalone Python scripts and behind the optional
``cudeft_pk`` Cobaya Theory block.

The main components of this module:
  PowerSpectrumInterpolator = 2D spline on (z, ln k) -> ln P with CAMB/Cobaya-
                              compatible .P(z, k, grid=None) and
                              .logP(z, k, grid=None) methods and log-linear
                              power-law continuation to extrap_kmin/extrap_kmax.
  EFTPowerProducer          = computes 1-loop or 2-loop EFT matter power spectra
                              using cudeft.p_mm once at z = 0, rescales by the
                              Einstein-de Sitter growth powers D(z)^4 and
                              D(z)^6, optionally applies real-space BAO IR
                              resummation, adds constant / cubic B-spline / PCA
                              counterterms on top of optional background
                              counterterms c_bg(z), and optionally attaches
                              continuity-matched UV completion above k_uv / D(z).
  NonPositivePowerError     = ValueError subclass raised when the assembled
                              EFT spectrum contains non-positive or non-finite
                              values so callers (such as MCMC samplers) can
                              reject unphysical counterterm points cleanly.

Two-level SHA-256 caching
-------------------------
EFTPowerProducer maintains two bounded LRU caches keyed on cryptographic
SHA-256 digests of every input array byte (with shape and dtype) and every
numerical control:

  Level 1 (loop cache)   = caches the expensive z = 0 cudeft.p_mm loop integrals
                           and no-wiggle IR ingredients. Varying counterterms,
                           PCA amplitudes, UV matching, or redshifts at fixed
                           linear spectrum reuses the loops in under 1 ms.
  Level 2 (output cache) = caches the assembled output arrays keyed on all
                           inputs, counterterms, background calibration, and
                           UV completion. Every return hands out independently
                           owned array copies so caller mutations cannot affect
                           cached entries, and alternating cosmologies
                           (A -> A -> B -> A) stay safe and fast.

Units
-----
EFTPowerProducer operates internally in h-units: wavenumbers k in h/Mpc and
power spectra P in (Mpc/h)^3, matching cudeft.p_mm and
cudeft.theory.ir_resummation. PowerSpectrumInterpolator documents its unit
system explicitly (defaulting to Cobaya physical units: k in 1/Mpc and P in
Mpc^3 when built for Cobaya consumers).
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


# Allowed discrete selectors.
VALID_LOOP_ORDERS = (1, 2)                           # supported EFT loop orders
VALID_COUNTERTERM_MODES = ("constant", "spline", "pca")  # counterterm bases
VALID_DEVICES = ("auto", "cpu", "gpu")               # cudeft execution targets
VALID_INTERP_UNITS = ("Mpc", "Mpc/h")                # documented unit systems
NPZ_PCA_BASIS_KEYS = ("pca_basis", "U", "basis")     # recognized .npz keys

# Default loop-evaluation grid and cudeft.p_mm accuracy controls.
DEFAULT_LAMBDA_CUTOFF = 10.0   # largest loop momentum Lambda [h/Mpc]
DEFAULT_EVAL_KMIN = 1.0e-3     # smallest loop evaluation wavenumber [h/Mpc]
DEFAULT_EVAL_KMAX = 5.0        # largest loop evaluation wavenumber [h/Mpc]
DEFAULT_EVAL_NK = 96           # uniform ln(k) nodes for loop evaluation
DEFAULT_EPSREL = 1.0e-3        # allowed relative error for cudeft.p_mm
DEFAULT_EPSABS = 5.0e-4        # allowed absolute error for cudeft.p_mm
DEFAULT_EPSABS_SCALE = True    # True: epsabs scaled by P_lin(k)
DEFAULT_DEVICE = "auto"        # cudeft device selector

# Default real-space IR-resummation and Eisenstein-Hu broadband settings.
DEFAULT_IR_R_LO = 60.0         # lower BAO notch bound [Mpc/h]
DEFAULT_IR_R_HI = 220.0        # upper BAO notch bound [Mpc/h]
DEFAULT_IR_N_DST = 1024        # uniform DST-I grid count for no-wiggle split
DEFAULT_IR_N_Q = 192           # Gauss-Legendre nodes for Sigma^2(0)
DEFAULT_EH_OMEGAM = 0.315      # fallback Omega_m for smooth EH baseline
DEFAULT_EH_OMEGAB = 0.049      # fallback Omega_b for smooth EH baseline
DEFAULT_EH_H = 0.674           # fallback H0/100 for smooth EH baseline
DEFAULT_EH_NS = 0.965          # fallback n_s for smooth EH baseline

# Default background counterterm fit parameters (arXiv:2603.13031 Eq. 4).
DEFAULT_FIT_KMIN = 0.01        # minimum wavenumber in background fit [h/Mpc]
DEFAULT_FIT_LAMBDA = 0.01      # sequential smoothing penalty lambda
DEFAULT_K_GROWTH_H = 0.05      # default k [h/Mpc] when deriving D(z) from P_lin

# Numerical bounds and tolerances matching cudeft's C engine and splines.
MIN_LOOP_MOMENTUM_H = 1.0e-4   # lower loop momentum bound of cudeft [h/Mpc]
MAX_ABS_LOGK = 50.0            # engine limit on |ln k|
MAX_LOGP = 50.0                # engine limit on ln P_lin
UNIFORM_LOGK_RTOL = 1.0e-3     # step-size uniformity tolerance of cudeft.p_mm
GROWTH_Z0_TOL = 1.0e-6         # tolerance for checking D(z=0) == 1
MIN_AXIS_NODES = 2             # minimum nodes for a valid 1D k table
MIN_IR_GRID_NODES = 8          # minimum nodes for DST / Gauss-Legendre grids
RANGE_CHECK_RTOL = 1.0e-5      # relative tolerance at interpolator boundaries
RANGE_CHECK_ATOL = 1.0e-8      # absolute tolerance at interpolator boundaries

# Bounded LRU cache sizes (sufficient for A -> A -> B -> A and MCMC jumps).
DEFAULT_LOOP_CACHE_SIZE = 8    # max cached z = 0 loop bundles
DEFAULT_OUTPUT_CACHE_SIZE = 8  # max cached full EFT outputs


class NonPositivePowerError(ValueError):
    """Raised when P_EFT(k, z) has non-positive or non-finite values."""


# ---------------------------------------------------------------------------
# Lazy SciPy loader and input validation helpers
# ---------------------------------------------------------------------------

def _require_scipy_splines():
    """Import SciPy spline classes lazily so importing model needs NumPy only.

    Returns:
      tuple (RectBivariateSpline, InterpolatedUnivariateSpline).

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
    """Return True for a finite real scalar that is not a Boolean."""
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(value))
    )


def _reject_masked(
    value,      # candidate array or sequence to inspect
    name: str,  # argument name for diagnostics
) -> None:
    """Raise ValueError for a masked array, whose mask np.asarray drops."""
    if np.ma.isMaskedArray(value):
        raise ValueError(f"cudeft_pk: {name} cannot be a masked array.")


def _require_bool(
    value,      # candidate Boolean control
    name: str,  # argument name for diagnostics
) -> bool:
    """Validate an explicit Boolean (rejecting strings and numbers)."""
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
    """Validate an exact integer within [minimum, 2^31 - 1]."""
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
    """Validate a finite strictly positive real number."""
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
    """Validate a finite nonnegative real number."""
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
    """Copy and validate a finite strictly increasing 1D float64 axis.

    Arguments:
      values      = 1D coordinate sequence.
      name        = name of the axis for error messages.
      minimum     = minimum required number of nodes.
      positive    = require strictly positive coordinates when True.
      nonnegative = require nonnegative coordinates when True.

    Returns:
      newly owned C-contiguous float64 array [n].

    Raises:
      ValueError if masked, non-1D, too short, non-finite, non-increasing,
      or violating positivity constraints.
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
    """Return ln(k_h) after verifying equal ln k spacing for cudeft.p_mm.

    cudeft computes table row indices by arithmetic without searching, so
    every step in ln k must agree with the mean step within UNIFORM_LOGK_RTOL
    (1e-3), and |ln k| must remain within MAX_ABS_LOGK (50).

    Arguments:
      k_h  = validated strictly increasing positive 1D wavenumber array.
      name = argument name for diagnostics.

    Returns:
      newly owned float64 array ln(k_h).

    Raises:
      ValueError if |ln k| exceeds 50 or spacing in ln k is non-uniform.
    """
    lnk = np.log(k_h)
    if np.any(MAX_ABS_LOGK < np.abs(lnk)):
        raise ValueError(
            f"cudeft_pk: ln({name}) must lie within "
            f"[-{MAX_ABS_LOGK}, {MAX_ABS_LOGK}]."
        )
    if 2 < lnk.size:
        steps = np.diff(lnk)
        step0 = float(steps[0])
        max_dev = float(np.max(np.abs(steps - step0)))
        if UNIFORM_LOGK_RTOL * step0 < max_dev:
            raise ValueError(
                f"cudeft_pk: {name} must be evenly spaced in ln k within "
                f"relative tolerance {UNIFORM_LOGK_RTOL} "
                f"(max relative deviation {max_dev / step0:.3e})."
            )
    return lnk


def _values(
    values,                  # array-like table to copy and validate
    shape: tuple[int, ...],  # required output shape
    name: str,               # name for diagnostics
    positive: bool = False,  # require strictly positive entries when True
) -> np.ndarray:
    """Copy and validate a finite C-contiguous float64 array of exact shape."""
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
    """Interpolate ln P linearly in ln k with linear continuation at both ends.

    Matches cudeft's C table rule: linear interpolation between adjacent rows
    and straight-line continuation of the first and last segment outside the
    table (exact power-law continuation instead of flat clamping).
    """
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
    """Compute per-input SHA-256 hex digests and a combined canonical digest.

    Every array digest includes its shape, dtype string, and raw C-contiguous
    bytes. Settings are serialized with sorted keys and allow_nan=False so no
    insertion-order or NaN ambiguity can enter a cache key.

    Arguments:
      arrays   = mapping from input name to NumPy array.
      settings = mapping from control name to JSON-serializable value.

    Returns:
      tuple (per_entry_digests, combined_sha256_hex).
    """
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
    """Return a shallow dict copy whose NumPy array entries are read-only."""
    frozen: dict[str, object] = {}
    for key, value in record.items():
        if isinstance(value, np.ndarray):
            copy = np.array(value, copy=True, order="C")
            copy.setflags(write=False)
            frozen[key] = copy
        elif isinstance(value, dict):
            frozen[key] = dict(value)
        else:
            frozen[key] = value
    return frozen


def _lru_get(
    cache: OrderedDict,  # bounded LRU dictionary
    key: str,            # SHA-256 digest key
):
    """Look up key in an OrderedDict LRU cache, marking it most-recent on hit."""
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
    """Insert (key, value) into a bounded LRU cache, evicting oldest entry."""
    cache[key] = value
    cache.move_to_end(key)
    while maxsize < len(cache):
        cache.popitem(last=False)


def load_pca_basis(
    source,                             # 2D array-like or path to .npy / .npz
    expected_rows: int | None = None,   # required row count n_ct * n_b
    n_pca: int | None = None,           # leading PCs to retain (None = all)
) -> np.ndarray:
    """Load and validate a PCA counterterm basis matrix U of shape (n_ct*n_b, n_pca).

    Rows follow C-order counterterm-major stacking: counterterm index a in
    0..n_ct-1 and B-spline basis index j in 0..n_b-1 occupy row a * n_b + j.
    Columns are orthonormal or scaled principal modes multiplied by the
    sampled amplitude vector gamma.

    Arguments:
      source        = 2D array-like or path (str / Path) to a .npy or .npz file.
                      For .npz files, one of the keys 'pca_basis', 'U', or
                      'basis' is loaded, or the sole array if the archive has
                      exactly one entry.
      expected_rows = if not None, verify basis.shape[0] == expected_rows.
      n_pca         = if not None, verify basis.shape[1] >= n_pca and retain
                      the leading n_pca columns basis[:, :n_pca].

    Returns:
      newly owned C-contiguous float64 array of shape (rows, n_pca_eff).

    Raises:
      ValueError for unsupported file types, ambiguous .npz archives, wrong
      dimensions, non-finite entries, or insufficient PC columns.
      FileNotFoundError if a filesystem path does not exist.
    """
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
# 1. PowerSpectrumInterpolator
# ---------------------------------------------------------------------------

class PowerSpectrumInterpolator:
    """2D spline of ln P(z, k) on (z, ln k) with CAMB/Cobaya-compatible API.

    Internally stores a SciPy ``RectBivariateSpline`` on ``(z, ln k) -> ln P``
    (with cubic degree whenever at least four nodes are available along an
    axis, or a 1D spline in ``ln k`` when constructed for a single redshift).
    For wavenumbers outside ``[input_kmin, input_kmax]`` and within
    ``[extrap_kmin, extrap_kmax]``, ``ln P`` continues linearly in ``ln k``
    (exact power-law continuation) using the boundary secant slope at each
    redshift, avoiding cubic-spline overshoot in the UV or IR tails.

    Units:
      - When ``units == "Mpc"`` (the default for Cobaya consumers), ``k`` is
        in ``1/Mpc`` and ``P`` is in ``Mpc^3``.
      - When ``units == "Mpc/h"`` (standalone h-unit consumers), ``k`` is in
        ``h/Mpc`` and ``P`` is in ``(Mpc/h)^3``.
    """

    def __init__(
        self,
        z,                         # strictly increasing redshifts [nz]
        k,                         # strictly increasing wavenumbers [nk]
        pk,                        # P(z, k) or ln P(z, k) (if logP=True) [nz, nk]
        extrap_kmin: float | None = None,  # lower power-law continuation bound
        extrap_kmax: float | None = None,  # upper power-law continuation bound
        logP: bool = False,        # True: pk already contains ln P(z, k)
        units: str = "Mpc",        # "Mpc" (1/Mpc, Mpc^3) or "Mpc/h" (h/Mpc, (Mpc/h)^3)
    ) -> None:
        """Build the 2D (z, ln k) -> ln P interpolator from owned array copies.

        Arguments:
          z           = 1D strictly increasing redshift array [nz] (nz >= 1).
          k           = 1D strictly increasing positive wavenumber array [nk]
                        (nk >= 2).
          pk          = 2D power spectrum array [nz, nk]. Must be strictly
                        positive when logP is False, and finite always.
          extrap_kmin = optional positive lower wavenumber limit below k[0]
                        for log-linear power-law continuation.
          extrap_kmax = optional positive upper wavenumber limit above k[-1]
                        for log-linear power-law continuation.
          logP        = if True, pk holds ln P; if False (default), pk holds P.
          units       = unit label, either "Mpc" or "Mpc/h".

        Raises:
          ValueError for invalid shapes, non-positive k or P, non-finite
          inputs, or unsupported unit labels.
        """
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

        self.z = z_arr
        self.k = k_arr
        self.zmin = float(z_arr[0])
        self.zmax = float(z_arr[-1])
        self.extrap_kmin = emin
        self.extrap_kmax = emax
        self.islog = True
        self.units = units

        self._lnk = np.log(k_arr)
        self._lnk_0 = float(self._lnk[0])
        self._lnk_1 = float(self._lnk[1])
        self._lnk_m2 = float(self._lnk[-2])
        self._lnk_m1 = float(self._lnk[-1])
        self._dlnk_lo = self._lnk_1 - self._lnk_0
        self._dlnk_hi = self._lnk_m1 - self._lnk_m2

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
        """Minimum tabulated wavenumber (excluding low-k continuation)."""
        return float(self.k[0])

    @property
    def input_kmax(self) -> float:
        """Maximum tabulated wavenumber (excluding high-k continuation)."""
        return float(self.k[-1])

    @property
    def kmin(self) -> float:
        """Smallest allowed query wavenumber (including extrap_kmin)."""
        if self.extrap_kmin is None:
            return self.input_kmin
        return float(self.extrap_kmin)

    @property
    def kmax(self) -> float:
        """Largest allowed query wavenumber (including extrap_kmax)."""
        if self.extrap_kmax is None:
            return self.input_kmax
        return float(self.extrap_kmax)

    def check_ranges(
        self,
        z,  # redshift scalar or array
        k,  # wavenumber scalar or array
    ) -> None:
        """Verify that queried z and k lie within the interpolator domain.

        Arguments:
          z = scalar or array of redshifts.
          k = scalar or array of positive wavenumbers.

        Raises:
          ValueError if any value is non-finite, non-positive (for k), or
          outside [zmin, zmax] / [kmin, kmax].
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
        """Evaluate the underlying spline pairwise on equal-length 1D arrays."""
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
        """Evaluate the underlying spline on the outer grid (z_1d, lnk_1d).

        SciPy's RectBivariateSpline(x, y, grid=True) requires sorted inputs;
        unsorted queries are sorted temporarily and restored to caller order.
        """
        if self._spline_1d is not None:
            row = np.asarray(self._spline_1d(lnk_1d), dtype=np.float64)
            return np.broadcast_to(row[None, :], (z_1d.size, lnk_1d.size)).copy()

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
        """Return ln P(z, k) with CAMB/Cobaya-compatible broadcasting.

        When ``grid`` is None, ``grid`` defaults to True if both ``z`` and
        ``k`` are non-scalar (returning shape ``(len(z), len(k))``), and False
        otherwise (matching ``camb`` and ``cobaya`` ``PowerSpectrumInterpolator``).

        Arguments:
          z    = redshift scalar or array.
          k    = wavenumber scalar or array (positive, in self.units).
          grid = optional grid evaluation flag.

        Returns:
          float scalar (when both z and k are scalar and grid is False) or
          float64 ndarray of ln P(z, k).

        Raises:
          ValueError if z or k is out of range, non-finite, or non-positive.
        """
        self.check_ranges(z, k)
        z_arr = np.asarray(z, dtype=np.float64)
        k_arr = np.asarray(k, dtype=np.float64)
        z_scalar = 0 == z_arr.ndim
        k_scalar = 0 == k_arr.ndim
        if grid is None:
            use_grid = (not z_scalar) and (not k_scalar)
        else:
            use_grid = _require_bool(grid, "grid")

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
        """Return the matter power spectrum P(z, k) = exp(logP(z, k))."""
        ln_val = self.logP(z, k, grid=grid)
        if np.isscalar(ln_val):
            return float(np.exp(ln_val))
        return np.exp(ln_val)


# ---------------------------------------------------------------------------
# 2. EFTPowerProducer
# ---------------------------------------------------------------------------

class EFTPowerProducer:
    """Compute one-loop or two-loop EFT matter power spectra with 2-level caching.

    At each cosmology, ``cudeft.p_mm`` computes the loop integrals once at
    z = 0 on the uniform ``ln k`` evaluation grid ``k_eval_h`` (in ``h/Mpc``),
    and rescales them to all requested redshifts via the Einstein-de Sitter
    growth factors ``D(z)^4`` (one-loop and ``quad``) and ``D(z)^6`` (two-loop).

    When ``use_ir_resummation`` is True, the z = 0 linear spectrum is split
    into smooth no-wiggle and BAO wiggle parts via ``nowiggle_spectrum``,
    the isotropic IR displacement variance ``Sigma^2(0)`` is integrated via
    ``ir_damping_sigma2``, ``cudeft.p_mm`` evaluates loops on both the full
    and no-wiggle spectra, and ``ir_resum_piece`` damps each perturbative
    order with ``Sigma^2(z) = D(z)^2 Sigma^2(0)``.
    """

    def __init__(
        self,
        k_eval_h=None,                         # eval k grid [h/Mpc] (None = build)
        eval_kmin: float = DEFAULT_EVAL_KMIN,  # min k_eval_h if k_eval_h is None
        eval_kmax: float = DEFAULT_EVAL_KMAX,  # max k_eval_h if k_eval_h is None
        eval_nk: int = DEFAULT_EVAL_NK,        # node count if k_eval_h is None
        loop_order: int = 2,                   # 1 or 2
        lambda_cutoff: float = DEFAULT_LAMBDA_CUTOFF,  # loop cutoff Lambda [h/Mpc]
        use_ir_resummation: bool = True,       # apply real-space BAO IR resummation
        counterterm_mode: str = "constant",    # "constant", "spline", or "pca"
        n_spline: int = DEFAULT_SPLINE_NB,     # cubic B-spline basis count n_B
        spline_zmin: float = DEFAULT_SPLINE_ZMIN,  # lower B-spline domain z_min
        spline_zmax: float = DEFAULT_SPLINE_ZMAX,  # upper B-spline domain z_max
        n_pca: int | None = None,              # leading PCA columns (None = all)
        pca_basis=None,                        # 2D matrix or .npy / .npz path
        calibrate_background: bool = False,    # fit c_bg(z) to p_uv_zk via Eq. (4)
        k_fit_z0: float | None = None,         # max fit k at z=0 [h/Mpc]
        k_min_fit: float = DEFAULT_FIT_KMIN,   # min fit k [h/Mpc]
        fit_lambda: float = DEFAULT_FIT_LAMBDA,  # continuity penalty lambda
        k_uv: float | None = None,             # UV matching scale at z=0 [h/Mpc]
        k_nl: float = DEFAULT_K_NL,            # counterterm pivot k_NL [h/Mpc]
        epsrel: float = DEFAULT_EPSREL,        # cudeft.p_mm relative tolerance
        epsabs: float = DEFAULT_EPSABS,        # cudeft.p_mm absolute tolerance
        epsabs_scale: bool = DEFAULT_EPSABS_SCALE,  # scale epsabs by P_lin(k)
        n_calls: int | None = None,            # cudeft.p_mm max samples (None = default)
        device: str = DEFAULT_DEVICE,          # "auto", "cpu", or "gpu"
        ir_r_bao_h: float = DEFAULT_R_BAO_H,   # BAO scale [Mpc/h]
        ir_k_s: float = DEFAULT_IR_KS,         # IR separation scale [h/Mpc]
        ir_r_lo: float = DEFAULT_IR_R_LO,      # DST notch lower bound [Mpc/h]
        ir_r_hi: float = DEFAULT_IR_R_HI,      # DST notch upper bound [Mpc/h]
        ir_n_dst: int = DEFAULT_IR_N_DST,      # DST grid length
        ir_n_q: int = DEFAULT_IR_N_Q,          # Gauss-Legendre nodes for Sigma^2
        loop_cache_size: int = DEFAULT_LOOP_CACHE_SIZE,      # Level 1 LRU size
        output_cache_size: int = DEFAULT_OUTPUT_CACHE_SIZE,  # Level 2 LRU size
    ) -> None:
        """Validate model controls and allocate empty two-level caches."""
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

        lam_cut = _require_positive_real(lambda_cutoff, "lambda_cutoff")
        if MIN_LOOP_MOMENTUM_H >= lam_cut:
            raise ValueError(
                f"cudeft_pk: lambda_cutoff must exceed {MIN_LOOP_MOMENTUM_H} "
                f"h/Mpc (got {lam_cut})."
            )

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
        eval_logk = _check_uniform_logk(eval_grid, "k_eval_h")

        self.loop_order = order
        self.counterterm_names = (
            COUNTERTERM_NAMES_1LOOP if 1 == order else COUNTERTERM_NAMES_2LOOP
        )
        self.n_ct = len(self.counterterm_names)
        self.lambda_cutoff = lam_cut
        self.use_ir_resummation = _require_bool(
            use_ir_resummation,
            "use_ir_resummation",
        )
        self.counterterm_mode = counterterm_mode
        self.n_spline = _require_integer(n_spline, "n_spline", minimum=1)
        if not _is_finite_real(spline_zmin) or not _is_finite_real(spline_zmax):
            raise ValueError(
                "cudeft_pk: spline_zmin and spline_zmax must be finite."
            )
        if float(spline_zmin) >= float(spline_zmax):
            raise ValueError(
                "cudeft_pk: spline_zmin must be strictly less than spline_zmax."
            )
        self.spline_zmin = float(spline_zmin)
        self.spline_zmax = float(spline_zmax)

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
        self.k_nl = _require_positive_real(k_nl, "k_nl")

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
        self.device = device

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
            self._pca_basis: np.ndarray | None = basis
            self.n_pca = int(basis.shape[1])
        else:
            self._pca_basis = None
            self.n_pca = (
                0
                if n_pca is None
                else _require_integer(n_pca, "n_pca", minimum=1)
            )

        self._k_eval_h = eval_grid
        self._k_eval_h.setflags(write=False)
        self._log_k_eval_h = eval_logk
        self._log_k_eval_h.setflags(write=False)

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
        self._loop_hits = 0
        self._loop_misses = 0
        self._output_hits = 0
        self._output_misses = 0

    @property
    def k_eval_h(self) -> np.ndarray:
        """Return an owned copy of the loop evaluation wavenumber grid [h/Mpc]."""
        return np.array(self._k_eval_h, dtype=np.float64, copy=True)

    @property
    def pca_basis(self) -> np.ndarray | None:
        """Return an owned copy of the PCA basis matrix U, or None."""
        if self._pca_basis is None:
            return None
        return np.array(self._pca_basis, dtype=np.float64, copy=True)

    def clear_cache(self) -> None:
        """Clear both the Level 1 loop cache and Level 2 output cache."""
        self._loop_cache.clear()
        self._output_cache.clear()

    def cache_stats(self) -> dict[str, int]:
        """Return entry counts and hit/miss counters for both cache levels."""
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
        """Validate Eisenstein-Hu broadband parameters used for no-wiggle split."""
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
        """Convert caller counterterms to a validated canonical float64 array.

        Shapes returned:
          - "constant": (n_ct,)
          - "spline":   (n_ct, n_spline)
          - "pca":      (n_pca,)
        """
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

        if "spline" == self.counterterm_mode:
            target_shape = (self.n_ct, self.n_spline)
            if counterterms is None:
                return np.zeros(target_shape, dtype=np.float64)
            if isinstance(counterterms, Mapping):
                # Support either {ct_name: [n_spline]} or flat {ct_name_b1: val}.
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

        # "pca" mode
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
        """Evaluate z = 0 cudeft.p_mm loop terms and IR ingredients once."""
        import cudeft

        log_p_lin0 = np.log(p_linear0)
        if np.any(MAX_LOGP < log_p_lin0):
            raise ValueError(
                f"cudeft_pk: ln P_lin(k, 0) exceeds engine bound {MAX_LOGP}."
            )

        p_lin0_eval = np.exp(
            _loglog_interp_linear(self._log_k_eval_h, log_k_lin_h, log_p_lin0),
        )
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
        cached: Mapping[str, object],  # frozen Level 2 payload
        loop_cache_hit: bool,          # whether Level 1 hit on this call
        output_cache_hit: bool,        # whether Level 2 hit on this call
    ) -> dict[str, object]:
        """Return a fresh dict of owned mutable array copies from a cached record."""
        out: dict[str, object] = {}
        for key, value in cached.items():
            if isinstance(value, np.ndarray):
                out[key] = np.array(value, dtype=value.dtype, order="C", copy=True)
            elif "metadata" == key and isinstance(value, dict):
                meta = dict(value)
                meta["loop_cache_hit"] = bool(loop_cache_hit)
                meta["output_cache_hit"] = bool(output_cache_hit)
                out[key] = meta
            else:
                out[key] = value
        return out

    def prepare(
        self,
        k_lin_h,                               # uniform ln(k) table [h/Mpc] [nk_lin]
        p_linear0,                             # P_lin(k, z=0) [(Mpc/h)^3] [nk_lin]
        z,                                     # strictly increasing redshifts [nz]
        growth=None,                           # D(z) [nz] with D(0)=1 (optional if p_linear_zk given)
        p_linear_zk=None,                      # optional exact P_lin(z, k_eval_h) [nz, nk_eval]
        counterterms=None,                     # counterterm params for self.counterterm_mode
        c_bg=None,                             # optional background counterterms [n_ct] or [nz, n_ct]
        p_uv_zk=None,                          # optional nonlinear UV/fit spectrum [nz, nk_eval]
        cosmo_ir: Mapping[str, float] | None = None,  # optional omegam, omegab, h, ns for EH
        k_uv: float | None = None,             # optional override for self.k_uv [h/Mpc]
        k_growth_h: float | None = None,       # wavenumber [h/Mpc] if deriving D(z) from p_linear_zk
        reject_nonpositive: bool = True,       # raise NonPositivePowerError if any P_EFT <= 0
    ) -> dict[str, object]:
        """Compute P_EFT(k, z) on (z, k_eval_h) using the two-level SHA-256 cache.

        Arguments:
          k_lin_h            = strictly increasing positive wavenumbers [h/Mpc],
                               evenly spaced in ln k, covering cudeft's loop
                               momenta.
          p_linear0          = positive linear matter power spectrum at z = 0
                               on k_lin_h [(Mpc/h)^3].
          z                  = strictly increasing nonnegative redshifts [nz].
          growth             = linear growth factor D(z) [nz] with D(0) = 1.
                               If None, derived from p_linear_zk at k_growth_h
                               when z[0] == 0.
          p_linear_zk        = optional exact linear spectrum on (z, k_eval_h)
                               [(Mpc/h)^3]. When omitted, D(z)^2 P_lin(k, 0)
                               is used.
          counterterms       = counterterm parameters matching counterterm_mode:
                               constant dict/1D array, spline 2D/flat array or
                               dict, or PCA gamma vector/dict. None means zero.
          c_bg               = optional user background counterterms [n_ct] or
                               [nz, n_ct]. Cannot be combined with
                               calibrate_background=True.
          p_uv_zk            = optional positive nonlinear spectrum on
                               (z, k_eval_h) [(Mpc/h)^3], required when
                               calibrate_background=True and used for UV
                               completion when k_uv is set.
          cosmo_ir           = optional dict with omegam, omegab, h, ns for the
                               Eisenstein-Hu broadband baseline of IR
                               resummation.
          k_uv               = optional per-call UV matching scale [h/Mpc],
                               defaulting to self.k_uv.
          k_growth_h         = wavenumber [h/Mpc] for inferring D(z) when
                               growth is None (defaults to 0.05 h/Mpc).
          reject_nonpositive = when True (default), raise NonPositivePowerError
                               if any entry of the final P_EFT is <= 0 or
                               non-finite.

        Returns:
          dictionary of freshly owned arrays and metadata:
            z            = redshifts [nz]
            k_h          = evaluation wavenumbers [h/Mpc] [nk_eval]
            p_eft        = final EFT power spectrum [(Mpc/h)^3] [nz, nk_eval]
            p_linear     = linear spectrum on (z, k_eval_h) [(Mpc/h)^3]
            p_linear_ir  = IR-resummed linear spectrum [(Mpc/h)^3]
            growth       = D(z) [nz]
            counterterms = total c(z) = c_bg(z) + delta_c(z) [nz, n_ct]
            c_bg         = background counterterms c_bg(z) [nz, n_ct]
            metadata     = controls, cache hit flags, and SHA-256 digests.

        Raises:
          ValueError for invalid inputs, shapes, modes, or missing p_uv_zk
          under calibrate_background=True.
          NonPositivePowerError when reject_nonpositive is True and the final
          EFT spectrum is non-positive or non-finite.
        """
        reject_nonpos = _require_bool(reject_nonpositive, "reject_nonpositive")

        # --- 1. VALIDATE COSMOLOGY AND GRID INPUTS ---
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

        # --- 2. LEVEL 1 SHA-256 LOOP CACHE ---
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

        # --- 3. LEVEL 2 SHA-256 OUTPUT CACHE ---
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
            self._output_hits += 1
            return self._copy_result(
                cached_output,
                loop_cache_hit=loop_cache_hit,
                output_cache_hit=True,
            )
        self._output_misses += 1

        # --- 4. RESCALE LOOPS BY D(z)^4, D(z)^6 AND APPLY IR RESUMMATION ---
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
                # k^2 P_quad enters at two-loop EFT order, so its BAO wiggles
                # receive the leading exp(-k^2 Sigma^2) damping (piece_order=2).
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
            # "pca": delta_flat = U @ gamma has length n_ct * n_spline,
            # reshaped to (n_ct, n_spline) in C order (counterterm-major).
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
        """Build a PowerSpectrumInterpolator from a prepare() result.

        Arguments:
          result      = dictionary returned by EFTPowerProducer.prepare().
          h           = dimensionless Hubble parameter H0 / 100. When supplied,
                        converts k_phys = h * k_h [1/Mpc] and
                        P_phys = P_h / h^3 [Mpc^3] (units="Mpc"). When None,
                        keeps h-units (units="Mpc/h").
          extrap_kmin = optional lower wavenumber continuation limit (in the
                        interpolator's unit system).
          extrap_kmax = optional upper wavenumber continuation limit (in the
                        interpolator's unit system).

        Returns:
          PowerSpectrumInterpolator instance.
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
