"""Cobaya Theory adapter for the 1-loop and 2-loop EFT matter power spectrum.

The class ``cudeft_pk`` is a Cobaya Theory block wrapping ``EFTPowerProducer``
(model.py). At each cosmology it reads the linear matter power spectrum (and
optional nonlinear reference spectrum), ``H0``, and matter density fractions
from the Cobaya provider, converts units once at the Cobaya boundary
(``k_phys = h * k_h``, ``P_h = h^3 * P_phys``), evaluates the EFT matter power
spectrum in ``h``-units via ``cudeft``, and converts back to physical Cobaya
units (``1/Mpc``, ``Mpc^3``) for downstream consumers.

Products provided
-----------------
  eft_matter_power    = dictionary containing ``Pk_interpolator`` (in 1/Mpc
                        and Mpc^3), ``z``, ``k_h``, ``p_eft``, ``p_linear``,
                        ``growth``, ``counterterms``, and ``metadata``.
  baryon_suppression  = dictionary ``{z_i: S(k_req, z_i)}`` of the ratio
                        ``P_EFT(k, z) / P_NL_base(k, z)`` on the exact
                        ``(z, k)`` grid requested in ``must_provide`` (with
                        ``k`` in ``1/Mpc``), matching the Cocoa / CosmoLike
                        ``external_baryon_suppression`` contract.

Import rule for Cocoa symlink discovery
---------------------------------------
Cocoa exposes this package to Cobaya through a symlink at
``cobaya/cobaya/theories/cudeft_pk``. This module therefore avoids parent
relative imports and imports only ``.model`` plus absolute ``cudeft`` paths.
"""

from __future__ import annotations

import numpy as np
from cobaya.log import LoggedError
from cobaya.theory import Theory

from cudeft.theory.ir_resummation import (
    COUNTERTERM_NAMES_1LOOP,
    COUNTERTERM_NAMES_2LOOP,
)

from .model import (
    DEFAULT_DEVICE,
    DEFAULT_EPSABS,
    DEFAULT_EPSABS_SCALE,
    DEFAULT_EPSREL,
    DEFAULT_EVAL_KMAX,
    DEFAULT_EVAL_KMIN,
    DEFAULT_EVAL_NK,
    DEFAULT_FIT_LAMBDA,
    DEFAULT_K_NL,
    DEFAULT_LAMBDA_CUTOFF,
    DEFAULT_SPLINE_NB,
    DEFAULT_SPLINE_ZMAX,
    DEFAULT_SPLINE_ZMIN,
    MIN_LOOP_MOMENTUM_H,
    EFTPowerProducer,
    NonPositivePowerError,
    PowerSpectrumInterpolator,
    _is_finite_real,
    _reject_masked,
    _require_bool,
    _require_integer,
    _require_positive_real,
)


# Linear power-table defaults covering cudeft's loop momenta up to k + 2 Lambda.
DEFAULT_POWER_KMAX_H = 25.0       # minimum upper k of the z=0 linear table [h/Mpc]
DEFAULT_EXTRAP_KMIN_MPC = 1.0e-6  # default lower continuation limit [1/Mpc]
DEFAULT_EXTRAP_KMAX_MPC = 250.0   # default upper continuation limit [1/Mpc]
HUBBLE_UNIT_KM_S_MPC = 100.0      # conversion H0 [km/s/Mpc] -> little h
EXTRAP_LO_MARGIN = 0.99           # margin below min physical k for provider spline
EXTRAP_HI_MARGIN = 1.01           # margin above max physical k for provider spline
MIN_GRID_NODES = 4                # minimum nodes for cubic 2D spline axes


def _require_scipy_rbs():
    """Import scipy.interpolate.RectBivariateSpline lazily."""
    try:
        from scipy.interpolate import RectBivariateSpline
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "cudeft_pk baryon_suppression interpolation requires SciPy "
            "(install with: pip install scipy)."
        ) from exc
    return RectBivariateSpline


class cudeft_pk(Theory):
    """Cobaya Theory block for the 1-loop / 2-loop EFT matter power spectrum.

    Each class attribute below is a Cobaya YAML option under
    ``theory: cudeft_pk``. Counterterm input parameters are declared
    dynamically in ``initialize()`` based on ``counterterm_mode`` and
    ``loop_order``.
    """

    # EFT physics and loop-engine options
    loop_order = 2
    lambda_cutoff = DEFAULT_LAMBDA_CUTOFF
    use_ir_resummation = True

    # Counterterm parameterization options
    counterterm_mode = "constant"
    n_spline = DEFAULT_SPLINE_NB
    spline_zmin = DEFAULT_SPLINE_ZMIN
    spline_zmax = DEFAULT_SPLINE_ZMAX
    n_pca = 5
    pca_basis_file = None
    pca_basis = None

    # Optional dark-matter-only background calibration and UV completion
    calibrate_background = False
    k_fit_z0 = None
    fit_lambda = DEFAULT_FIT_LAMBDA
    k_uv = None
    k_nl = DEFAULT_K_NL

    # Internal redshift and wavenumber grids
    zmax = 4.5
    nz = 64
    power_nk = 512
    eval_nk = DEFAULT_EVAL_NK
    eval_kmin = DEFAULT_EVAL_KMIN
    eval_kmax = DEFAULT_EVAL_KMAX
    kmax_boltzmann = 10.0
    growth_k = 0.05

    # Provider route: 0 = CAMB (Omega_b/cdm/nu_massive), 2 = EMUL2 (omegam/omegab)
    use_emulator = 0

    # cudeft.p_mm quadrature accuracy controls
    epsrel = DEFAULT_EPSREL
    epsabs = DEFAULT_EPSABS
    epsabs_scale = DEFAULT_EPSABS_SCALE
    n_calls = None
    device = DEFAULT_DEVICE

    # When True, return False in calculate() if P_EFT <= 0 so Cobaya rejects
    # unphysical counterterm samples cleanly instead of aborting the chain.
    reject_negative_pk = True

    def initialize(self):
        """Validate options, build internal grids/producer, and declare params."""
        if (
            not _is_finite_real(self.use_emulator)
            or self.use_emulator not in (0, 2)
        ):
            raise LoggedError(
                self.log,
                "cudeft_pk use_emulator must be 0 (CAMB) or 2 (EMUL2); "
                f"got {self.use_emulator!r}.",
            )
        self.use_emulator = int(self.use_emulator)

        self.reject_negative_pk = _require_bool(
            self.reject_negative_pk,
            "reject_negative_pk",
        )
        self.zmax = _require_positive_real(self.zmax, "zmax")
        self.nz = _require_integer(self.nz, "nz", minimum=MIN_GRID_NODES)
        self.power_nk = _require_integer(
            self.power_nk,
            "power_nk",
            minimum=MIN_GRID_NODES,
        )
        self.eval_nk = _require_integer(
            self.eval_nk,
            "eval_nk",
            minimum=MIN_GRID_NODES,
        )
        self.eval_kmin = _require_positive_real(self.eval_kmin, "eval_kmin")
        self.eval_kmax = _require_positive_real(self.eval_kmax, "eval_kmax")
        if self.eval_kmin >= self.eval_kmax:
            raise LoggedError(
                self.log,
                "cudeft_pk eval_kmin must be strictly less than eval_kmax.",
            )
        self.kmax_boltzmann = _require_positive_real(
            self.kmax_boltzmann,
            "kmax_boltzmann",
        )
        self.growth_k = _require_positive_real(self.growth_k, "growth_k")

        basis_source = None
        if "pca" == self.counterterm_mode:
            if self.pca_basis is not None and self.pca_basis_file is not None:
                raise LoggedError(
                    self.log,
                    "Specify only one of pca_basis or pca_basis_file, not both.",
                )
            basis_source = (
                self.pca_basis
                if self.pca_basis is not None
                else self.pca_basis_file
            )
            if basis_source is None:
                raise LoggedError(
                    self.log,
                    "counterterm_mode='pca' requires pca_basis or "
                    "pca_basis_file.",
                )

        # Uniform redshift axis starting at z = 0 so D(0) = 1 is exact.
        self._z_grid = np.linspace(0.0, self.zmax, self.nz, dtype=np.float64)
        self._eval_k_h = np.geomspace(
            self.eval_kmin,
            self.eval_kmax,
            self.eval_nk,
            dtype=np.float64,
        )
        self._log_eval_k_h = np.log(self._eval_k_h)

        # Linear z = 0 table covers cudeft's full loop momentum range
        # [1e-4, k + 2 * Lambda] h/Mpc evenly spaced in ln k.
        k_lin_min = min(MIN_LOOP_MOMENTUM_H, 0.5 * self.eval_kmin)
        k_lin_max = max(
            DEFAULT_POWER_KMAX_H,
            self.eval_kmax + 2.0 * float(self.lambda_cutoff),
        )
        self._power_k_h = np.geomspace(
            k_lin_min,
            k_lin_max,
            self.power_nk,
            dtype=np.float64,
        )

        self._producer = EFTPowerProducer(
            k_eval_h=self._eval_k_h,
            loop_order=self.loop_order,
            lambda_cutoff=self.lambda_cutoff,
            use_ir_resummation=self.use_ir_resummation,
            counterterm_mode=self.counterterm_mode,
            n_spline=self.n_spline,
            spline_zmin=self.spline_zmin,
            spline_zmax=self.spline_zmax,
            n_pca=self.n_pca if "pca" == self.counterterm_mode else None,
            pca_basis=basis_source,
            calibrate_background=self.calibrate_background,
            k_fit_z0=self.k_fit_z0,
            fit_lambda=self.fit_lambda,
            k_uv=self.k_uv,
            k_nl=self.k_nl,
            epsrel=self.epsrel,
            epsabs=self.epsabs,
            epsabs_scale=self.epsabs_scale,
            n_calls=self.n_calls,
            device=self.device,
        )

        # Declare Cobaya sampled/fixed input parameters dynamically based on
        # counterterm_mode and loop_order.
        ct_names = (
            COUNTERTERM_NAMES_1LOOP
            if 1 == self._producer.loop_order
            else COUNTERTERM_NAMES_2LOOP
        )
        if "constant" == self._producer.counterterm_mode:
            self._param_names = tuple(f"cudeft_{name}" for name in ct_names)
        elif "spline" == self._producer.counterterm_mode:
            self._param_names = tuple(
                f"cudeft_{name}_b{j}"
                for name in ct_names
                for j in range(1, self._producer.n_spline + 1)
            )
        else:
            self._param_names = tuple(
                f"cudeft_gamma_{i + 1}"
                for i in range(self._producer.n_pca)
            )
        self.params = {name: None for name in self._param_names}

        # Product demand state updated by must_provide().
        self._provide_eft_power = False
        self._provide_baryon_suppression = False
        self.requested_z = np.array([], dtype=np.float64)
        self.requested_k = np.array([], dtype=np.float64)

    def _need_nonlinear(self) -> bool:
        """Return True whenever a provider nonlinear P(k, z) is needed."""
        return bool(
            self._producer.k_uv is not None
            or self._producer.calibrate_background
            or self._provide_baryon_suppression
        )

    def _pk_interpolator_requirement(
        self,
        need_nonlinear: bool,  # True -> request (False, True); False -> False
    ) -> dict[str, object]:
        """Build the Cobaya Pk_interpolator requirement dictionary."""
        return {
            "z": self._z_grid.tolist(),
            "k_max": float(self.kmax_boltzmann),
            "nonlinear": (False, True) if need_nonlinear else False,
            "vars_pairs": [["delta_tot", "delta_tot"]],
        }

    def get_can_provide(self):
        """Return the product names supplied by this Theory block."""
        return ["eft_matter_power", "baryon_suppression"]

    def must_provide(self, **requirements):
        """Record downstream product requests and return conditional needs.

        Handles ``eft_matter_power`` (or ``eft_Pk_interpolator``) and optional
        ``baryon_suppression`` with ``{"z": ..., "k": ...}`` where ``k`` is in
        ``1/Mpc`` (matching ``bfmt.py`` and CosmoLike likelihoods). When
        ``baryon_suppression`` is requested, conditionally requests the
        nonlinear ``Pk_interpolator`` from the Boltzmann/emulator provider so
        ``S(k, z) = P_EFT / P_NL_base`` can be formed.

        Arguments:
          **requirements = product requests mapped to their option dicts.

        Returns:
          optional dict of conditional requirements for Cobaya, or None.

        Raises:
          LoggedError if baryon_suppression omits 'z' or 'k', or passes
          invalid grids.
        """
        super().must_provide(**requirements)
        if "eft_matter_power" in requirements or "eft_Pk_interpolator" in requirements:
            self._provide_eft_power = True

        if "baryon_suppression" in requirements:
            req = requirements["baryon_suppression"]
            if not isinstance(req, dict):
                raise LoggedError(
                    self.log,
                    "baryon_suppression requirement must be a dict with 'z' "
                    "and 'k' arrays.",
                )
            req_z = req.get("z", None)
            if req_z is None:
                raise LoggedError(
                    self.log,
                    "baryon_suppression requires 'z' array in requirements.",
                )
            req_k = req.get("k", None)
            if req_k is None:
                raise LoggedError(
                    self.log,
                    "baryon_suppression requires 'k' array in requirements.",
                )
            _reject_masked(req_z, "baryon_suppression['z']")
            _reject_masked(req_k, "baryon_suppression['k']")
            z_arr = np.atleast_1d(np.asarray(req_z, dtype=np.float64))
            k_arr = np.atleast_1d(np.asarray(req_k, dtype=np.float64))
            if 1 != z_arr.ndim or 1 != k_arr.ndim:
                raise LoggedError(
                    self.log,
                    "baryon_suppression 'z' and 'k' must be 1D arrays.",
                )
            if (
                0 < z_arr.size
                and (not np.all(np.isfinite(z_arr)) or np.any(0.0 > z_arr))
            ):
                raise LoggedError(
                    self.log,
                    "baryon_suppression 'z' must be finite and nonnegative.",
                )
            if (
                0 < k_arr.size
                and (not np.all(np.isfinite(k_arr)) or np.any(0.0 >= k_arr))
            ):
                raise LoggedError(
                    self.log,
                    "baryon_suppression 'k' must be finite and strictly "
                    "positive [1/Mpc].",
                )

            self.requested_z = z_arr.copy()
            self.requested_k = k_arr.copy()
            self._provide_baryon_suppression = True
            return {
                "Pk_interpolator": self._pk_interpolator_requirement(
                    need_nonlinear=True,
                ),
            }
        return None

    def get_requirements(self):
        """Declare cosmology dependencies for Cobaya cache validation."""
        reqs = {
            "ns": None,
            "Hubble": {"z": [0.0]},
            "Pk_interpolator": self._pk_interpolator_requirement(
                need_nonlinear=self._need_nonlinear(),
            ),
        }
        if 0 == self.use_emulator:
            reqs["Omega_b"] = {"z": [0.0]}
            reqs["Omega_cdm"] = {"z": [0.0]}
            reqs["Omega_nu_massive"] = {"z": [0.0]}
        else:
            reqs["omegam"] = None
            reqs["omegab"] = None
        return reqs

    def _extract_counterterms(
        self,
        params_values_dict: dict[str, float],  # sampled/fixed Cobaya params
    ):
        """Read and validate this block's counterterm parameters."""
        mode = self._producer.counterterm_mode
        ct_names = self._producer.counterterm_names

        if "constant" == mode:
            out = {}
            for name in ct_names:
                key = f"cudeft_{name}"
                if key not in params_values_dict:
                    raise ValueError(
                        f"cudeft_pk: missing counterterm parameter {key!r}."
                    )
                val = params_values_dict[key]
                if not _is_finite_real(val):
                    raise ValueError(
                        f"cudeft_pk: parameter {key!r} must be finite."
                    )
                out[name] = float(val)
            return out

        if "spline" == mode:
            n_b = self._producer.n_spline
            arr = np.empty((len(ct_names), n_b), dtype=np.float64)
            for idx, name in enumerate(ct_names):
                for j in range(n_b):
                    key = f"cudeft_{name}_b{j + 1}"
                    if key not in params_values_dict:
                        raise ValueError(
                            f"cudeft_pk: missing spline parameter {key!r}."
                        )
                    val = params_values_dict[key]
                    if not _is_finite_real(val):
                        raise ValueError(
                            f"cudeft_pk: parameter {key!r} must be finite."
                        )
                    arr[idx, j] = float(val)
            return arr

        n_pca = self._producer.n_pca
        gamma = np.empty(n_pca, dtype=np.float64)
        for idx in range(n_pca):
            key = f"cudeft_gamma_{idx + 1}"
            if key not in params_values_dict:
                raise ValueError(
                    f"cudeft_pk: missing PCA amplitude parameter {key!r}."
                )
            val = params_values_dict[key]
            if not _is_finite_real(val):
                raise ValueError(
                    f"cudeft_pk: parameter {key!r} must be finite."
                )
            gamma[idx] = float(val)
        return gamma

    def _compute_baryon_suppression(
        self,
        result: dict[str, object],     # output of EFTPowerProducer.prepare()
        p_nl_base_zk: np.ndarray,      # provider P_NL on (z_grid, eval_k_h) [(Mpc/h)^3]
        little_h: float,               # H0 / 100
    ) -> dict[float, np.ndarray]:
        """Compute S(k_req, z_req) = P_EFT / P_NL_base keyed by exact z values.

        Interpolation runs in log-space on (z, ln k_h):
          - For z > zmax: S = 1.0 (clustering is linear at high redshift).
          - For k_h < eval_kmin: S = 1.0 (linear large-scale limit).
          - For k_h >= k_uv / D(z) (when k_uv is set and k_uv / D(z) < eval_kmax):
            S matches the exact UV continuity amplitude A(z).
          - For k_h > eval_kmax (when UV matching is inactive or above eval_kmax):
            S clamps smoothly to S(z, eval_kmax).
        """
        z_out = self.requested_z
        k_out = self.requested_k
        if 0 == z_out.size or 0 == k_out.size:
            return {}

        RectBivariateSpline = _require_scipy_rbs()
        p_eft_zk = np.asarray(result["p_eft"], dtype=np.float64)
        d_z = np.asarray(result["growth"], dtype=np.float64)
        ratio_zk = p_eft_zk / p_nl_base_zk
        if not np.all(np.isfinite(ratio_zk)) or np.any(0.0 >= ratio_zk):
            raise NonPositivePowerError(
                "cudeft_pk: P_EFT / P_NL_base ratio is non-positive or "
                "non-finite."
            )
        ln_ratio_zk = np.log(ratio_zk)
        spline = RectBivariateSpline(
            self._z_grid,
            self._log_eval_k_h,
            ln_ratio_zk,
            kx=min(3, self._z_grid.size - 1),
            ky=min(3, self._log_eval_k_h.size - 1),
        )

        # Convert requested k from 1/Mpc to h/Mpc once for all rows.
        k_req_h = k_out / little_h
        k_min_h = float(self._eval_k_h[0])
        k_max_h = float(self._eval_k_h[-1])
        below_kmin = k_req_h < k_min_h
        ln_k_clamped = np.log(np.clip(k_req_h, k_min_h, k_max_h))
        z_top = float(self._z_grid[-1])
        k_uv = self._producer.k_uv
        # When k_uv / D(z_i) < eval_kmax, apply_uv_completion sets the upper
        # tail identically to A(z_i) * P_NL_base, so ln_ratio_zk[:, -1] equals
        # ln A(z_i) exactly where UV completion is active and connects smoothly
        # to the boundary value elsewhere.
        ln_uv_amp_z = ln_ratio_zk[:, -1]

        suppression: dict[float, np.ndarray] = {}
        for z_val in z_out:
            z_f = float(z_val)
            if z_top < z_f:
                suppression[z_val] = np.ones(k_req_h.size, dtype=np.float64)
                continue
            z_vec = np.full(ln_k_clamped.size, z_f, dtype=np.float64)
            ln_row = np.asarray(
                spline.ev(z_vec, ln_k_clamped),
                dtype=np.float64,
            )
            row = np.exp(ln_row)
            if k_uv is not None:
                d_val = float(np.interp(z_f, self._z_grid, d_z))
                k_match = float(k_uv) / d_val
                if k_match < k_max_h:
                    amp = float(
                        np.exp(np.interp(z_f, self._z_grid, ln_uv_amp_z)),
                    )
                    row[k_req_h >= k_match] = amp
            if np.any(below_kmin):
                row[below_kmin] = 1.0
            suppression[z_val] = row
        return suppression

    def calculate(
        self,
        state,                # Cobaya state dictionary receiving outputs
        want_derived=True,    # Cobaya derived-parameter flag (unused)
        **params_values_dict, # sampled/fixed counterterm parameters
    ):
        """Evaluate P_EFT(k, z) and optional baryon_suppression for one sample.

        Steps:
          1. Read H0, matter fractions, and n_s from the provider.
          2. Read linear P(k, 0), P(k, z), growth D(z), and (when needed)
             nonlinear P_NL_base(k, z), converting 1/Mpc and Mpc^3 to h/Mpc
             and (Mpc/h)^3 exactly once at this boundary.
          3. Run EFTPowerProducer.prepare() (with two-level SHA-256 caching).
             When reject_negative_pk is True and P_EFT <= 0, return False so
             Cobaya rejects the sample cleanly.
          4. Convert back to 1/Mpc and Mpc^3 for PowerSpectrumInterpolator and
             write state["eft_matter_power"] (and state["baryon_suppression"]
             when requested).

        Arguments:
          state              = Cobaya state dict populated in place.
          want_derived       = unused; this Theory has no derived parameters.
          params_values_dict = sampled/fixed counterterm parameters.

        Returns:
          True on success, or False when reject_negative_pk is True and the
          sample produces non-positive EFT power.

        Raises:
          ValueError for invalid provider products or missing parameters.
        """
        # --- 1. BACKGROUND COSMOLOGY FROM PROVIDER ---
        hubble0 = np.asarray(
            self.provider.get_Hubble(
                z=np.asarray([0.0], dtype=np.float64),
                units="km/s/Mpc",
            ),
            dtype=np.float64,
        )
        if (
            1 != hubble0.size
            or not np.isfinite(hubble0[0])
            or 0.0 >= hubble0[0]
        ):
            raise ValueError(
                "cudeft_pk: provider must supply one positive finite H0."
            )
        little_h = float(hubble0[0]) / HUBBLE_UNIT_KM_S_MPC

        ns_val = self.provider.get_param("ns")
        if not _is_finite_real(ns_val):
            raise ValueError("cudeft_pk: provider must supply finite ns.")

        if 0 == self.use_emulator:
            z0 = np.asarray([0.0], dtype=np.float64)
            omega_b = np.asarray(self.provider.get_Omega_b(z=z0), dtype=np.float64)
            omega_cdm = np.asarray(self.provider.get_Omega_cdm(z=z0), dtype=np.float64)
            omega_nu = np.asarray(
                self.provider.get_Omega_nu_massive(z=z0),
                dtype=np.float64,
            )
            for label, arr in (
                ("Omega_b", omega_b),
                ("Omega_cdm", omega_cdm),
                ("Omega_nu_massive", omega_nu),
            ):
                if (
                    (1,) != arr.shape
                    or not np.isfinite(arr[0])
                    or 0.0 > arr[0]
                ):
                    raise ValueError(
                        f"cudeft_pk: provider supplied invalid {label}(0)."
                    )
            omega_b0 = float(omega_b[0])
            omega_m0 = float(omega_b[0] + omega_cdm[0] + omega_nu[0])
        else:
            omega_m0 = self.provider.get_param("omegam")
            omega_b0 = self.provider.get_param("omegab")
            if not _is_finite_real(omega_m0) or 0.0 >= float(omega_m0):
                raise ValueError(
                    "cudeft_pk: provider must supply positive omegam."
                )
            if not _is_finite_real(omega_b0) or 0.0 >= float(omega_b0):
                raise ValueError(
                    "cudeft_pk: provider must supply positive omegab."
                )
            omega_m0 = float(omega_m0)
            omega_b0 = float(omega_b0)

        cosmo_ir = {
            "omegam": omega_m0,
            "omegab": omega_b0,
            "h": little_h,
            "ns": float(ns_val),
        }

        # --- 2. POWER SPECTRA AND GROWTH FACTOR (UNIT CONVERSION ONCE) ---
        physical_k_lin = little_h * self._power_k_h
        physical_k_eval = little_h * self._eval_k_h
        extrap_kmin = EXTRAP_LO_MARGIN * min(
            float(physical_k_lin[0]),
            float(physical_k_eval[0]),
            float(self.growth_k),
        )
        extrap_kmax = max(
            float(self.kmax_boltzmann),
            EXTRAP_HI_MARGIN * float(physical_k_lin[-1]),
            EXTRAP_HI_MARGIN * float(physical_k_eval[-1]),
            EXTRAP_HI_MARGIN * float(self.growth_k),
        )

        pkl = self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=False,
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
        )
        h3 = little_h ** 3
        p_linear0 = (
            np.asarray(pkl.P(z=0.0, k=physical_k_lin), dtype=np.float64) * h3
        )
        p_linear_zk = (
            np.asarray(
                pkl.P(z=self._z_grid, k=physical_k_eval, grid=True),
                dtype=np.float64,
            )
            * h3
        )

        growth_power = np.asarray(
            pkl.P(
                z=self._z_grid,
                k=np.array([float(self.growth_k)], dtype=np.float64),
                grid=True,
            ),
            dtype=np.float64,
        )
        if (
            (self._z_grid.size, 1) != growth_power.shape
            or not np.all(np.isfinite(growth_power))
            or np.any(0.0 >= growth_power)
        ):
            raise ValueError(
                "cudeft_pk: provider must supply positive finite growth power."
            )
        growth = np.sqrt(growth_power[:, 0] / growth_power[0, 0])

        p_nl_base_zk = None
        if self._need_nonlinear():
            pknl = self.provider.get_Pk_interpolator(
                var_pair=("delta_tot", "delta_tot"),
                nonlinear=True,
                extrap_kmin=extrap_kmin,
                extrap_kmax=extrap_kmax,
            )
            p_nl_base_zk = (
                np.asarray(
                    pknl.P(z=self._z_grid, k=physical_k_eval, grid=True),
                    dtype=np.float64,
                )
                * h3
            )
            if (
                (self._z_grid.size, self._eval_k_h.size) != p_nl_base_zk.shape
                or not np.all(np.isfinite(p_nl_base_zk))
                or np.any(0.0 >= p_nl_base_zk)
            ):
                raise ValueError(
                    "cudeft_pk: provider must supply positive finite "
                    "nonlinear P(k, z)."
                )

        # --- 3. EVALUATE EFT SPECTRUM IN h-UNITS ---
        ct_values = self._extract_counterterms(params_values_dict)
        try:
            result = self._producer.prepare(
                k_lin_h=self._power_k_h,
                p_linear0=p_linear0,
                z=self._z_grid,
                growth=growth,
                p_linear_zk=p_linear_zk,
                counterterms=ct_values,
                p_uv_zk=p_nl_base_zk,
                cosmo_ir=cosmo_ir,
                reject_nonpositive=True,
            )
        except NonPositivePowerError as exc:
            if self.reject_negative_pk:
                self.log.debug("%s; rejecting sample.", exc)
                return False
            raise

        # --- 4. CONVERT TO PHYSICAL UNITS FOR COBAYA CONSUMERS ---
        interp_kmin = min(
            DEFAULT_EXTRAP_KMIN_MPC,
            0.1 * float(physical_k_eval[0]),
        )
        interp_kmax = max(
            DEFAULT_EXTRAP_KMAX_MPC,
            10.0 * float(physical_k_eval[-1]),
        )
        pk_interp = self._producer.build_interpolator(
            result=result,
            h=little_h,
            extrap_kmin=interp_kmin,
            extrap_kmax=interp_kmax,
        )

        metadata = dict(result["metadata"])
        metadata["h"] = little_h
        metadata["interpolator_k_units"] = "1/Mpc"
        metadata["interpolator_p_units"] = "Mpc^3"
        metadata["array_k_units"] = "h/Mpc"
        metadata["array_p_units"] = "(Mpc/h)^3"

        state["eft_matter_power"] = {
            "Pk_interpolator": pk_interp,
            "z": result["z"],
            "k_h": result["k_h"],
            "p_eft": result["p_eft"],
            "p_linear": result["p_linear"],
            "growth": result["growth"],
            "counterterms": result["counterterms"],
            "metadata": metadata,
        }

        if self._provide_baryon_suppression:
            try:
                state["baryon_suppression"] = self._compute_baryon_suppression(
                    result=result,
                    p_nl_base_zk=p_nl_base_zk,
                    little_h=little_h,
                )
            except NonPositivePowerError as exc:
                if self.reject_negative_pk:
                    self.log.debug("%s; rejecting sample.", exc)
                    return False
                raise

        return True

    def get_eft_matter_power(self):
        """Return the current state's eft_matter_power dictionary."""
        return self.current_state["eft_matter_power"]

    def get_baryon_suppression(self):
        """Return the current state's {z: S(k, z)} suppression dictionary."""
        return self.current_state["baryon_suppression"]

    def get_eft_Pk_interpolator(
        self,
        extrap_kmin: float | None = None,  # optional lower continuation [1/Mpc]
        extrap_kmax: float | None = None,  # optional upper continuation [1/Mpc]
    ) -> PowerSpectrumInterpolator:
        """Return the current EFT PowerSpectrumInterpolator (1/Mpc, Mpc^3).

        Arguments:
          extrap_kmin = optional override for the lower continuation limit
                        [1/Mpc]. When both extrap_kmin and extrap_kmax are
                        None, returns the state's prebuilt interpolator.
          extrap_kmax = optional override for the upper continuation limit
                        [1/Mpc].

        Returns:
          PowerSpectrumInterpolator in physical Cobaya units (1/Mpc, Mpc^3).
        """
        bundle = self.current_state["eft_matter_power"]
        if extrap_kmin is None and extrap_kmax is None:
            return bundle["Pk_interpolator"]
        little_h = float(bundle["metadata"]["h"])
        return self._producer.build_interpolator(
            result=bundle,
            h=little_h,
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
        )
