"""The Cobaya theory block cudeft_pk: the EFT matter power spectrum.

How to read this module
-----------------------
Cobaya is the Python framework for Bayesian analyses that Cocoa uses. A
theory block is a class derived from cobaya.theory.Theory. Its class
attributes are the options of the YAML file, and Cobaya calls its methods
in this order:

  - initialize: once, at the start. Here it checks the options, builds the
    grids of z and k and the EFTPowerProducer of model.py, and declares the
    Cobaya parameters of the counterterms.
  - get_requirements, get_can_provide and must_provide: what the block
    needs from the provider, the object through which a block reads the
    results of the other blocks (here those of CAMB or of the emulators),
    which products the block can give, and which of them the other blocks
    ask for. A product is a named result of a block, such as
    eft_matter_power.
  - initialize_with_provider, of the base class: Cobaya sets
    self.provider after the requirements and before the first calculate,
    and again if Model.add_requirements resolves the requirements anew.
  - calculate: at each point of parameter space. It reads the provider,
    calls EFTPowerProducer.prepare and writes the products into the state,
    the dictionary that Cobaya keeps for the point.

The calculation of P_EFT is in model.py and ir_resummation.py. This class
reads the provider, converts the units, computes D(z) and the ratio S of
baryon_suppression, and writes the products (python/cudeft/theory/README.md,
section The matter power spectrum block, cudeft_pk).

The terms. The module docstring of model.py defines the terms that this
file uses: EFT and counterterm, the growth factor D(z), the background
c_bg(z) and the sampled deviation delta_c(z) of the coefficients, BAO and
the no-wiggle spectrum, IR resummation, the UV completion with k_UV and
A(z), B-spline and PCA.

  - The no-wiggle split divides P_lin by P_EH, the smooth fit of Eisenstein
    and Hu (arXiv:astro-ph/9709112), which needs Omega_m, Omega_b, h and
    n_s.
  - k_NL is a fixed pivot, 1 h/Mpc by default, that makes the coefficients
    pure numbers.
  - EMUL2 is the hybrid mode of Cocoa: emulators replace CAMB for P(k, z)
    and the distances.

Units
-----
Cobaya gives k in 1/Mpc and P in Mpc^3. cudeft works in h/Mpc and
(Mpc/h)^3, with h = H_0/(100 km/s/Mpc). The class converts once, where it
reads the provider: k = h k_h and P_h = h^3 P. The interpolator of the
product eft_matter_power is in the units of Cobaya again.

The products
------------
  eft_matter_power   = a dict: Pk_interpolator, the spline of P_EFT (k in
                       1/Mpc, P in Mpc^3), and the arrays z, k_h, p_eft,
                       p_linear, growth and counterterms of the grid, in
                       h-units, and the metadata (section Products and unit
                       conventions of the README).
  baryon_suppression = a dict {z: S} with S = P_EFT/P_NL,base at the z and k
                       (in 1/Mpc) that a likelihood requests, where P_NL,base
                       is the nonlinear spectrum of the provider. Cocoa's
                       likelihoods multiply their own nonlinear spectrum by
                       S (FAQ: How does baryon_suppression drop into existing
                       Cocoa likelihoods?).

The imports
-----------
Cocoa can expose this package to Cobaya through a symbolic link at
cobaya/cobaya/theories/cudeft_pk. Under that name the package is
cobaya.theories.cudeft_pk, so a relative import of a parent package would
fail. This module therefore imports its neighbor with "from .model import"
and all other code with absolute imports of cudeft (section Using the
theory blocks in Cobaya and Cocoa of the README).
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


# The table of P_lin(k, 0) reaches max(DEFAULT_POWER_KMAX_H, eval_kmax +
# 2 Lambda), so it covers the momenta of the loops up to k + 2 Lambda
# (initialize). With the defaults both are 25 h/Mpc.
#
# The interpolator of P_EFT is a spline on k_eval. Below k_min it continues
# as a power law down to min(DEFAULT_EXTRAP_KMIN_MPC, 0.1 k_min), and above
# k_max up to max(DEFAULT_EXTRAP_KMAX_MPC, 10 k_max). k_min and k_max are the
# ends of k_eval in 1/Mpc.
#
# The interpolators of the provider reach from 0.99 times the smallest to
# 1.01 times the largest k that calculate reads, and at least to
# kmax_boltzmann, so that rounding never puts a k outside them.
#
# With 4 points or more along z and ln k, the splines of this block are
# cubic along both. With IR resummation the no-wiggle split needs 8 rows or
# more of the table (power_nk).
DEFAULT_POWER_KMAX_H = 25.0       # smallest last row of the table [h/Mpc]
DEFAULT_EXTRAP_KMIN_MPC = 1.0e-6  # largest lower limit of P_EFT [1/Mpc]
DEFAULT_EXTRAP_KMAX_MPC = 250.0   # smallest upper limit of P_EFT [1/Mpc]
HUBBLE_UNIT_KM_S_MPC = 100.0      # h = H_0/(100 km/s/Mpc) [km/s/Mpc]
EXTRAP_LO_MARGIN = 0.99           # lower limit of the provider, per k
EXTRAP_HI_MARGIN = 1.01           # upper limit of the provider, per k
MIN_GRID_NODES = 4                # fewest nz, power_nk and eval_nk


def _require_scipy_rbs():
    """Import RectBivariateSpline of SciPy when baryon_suppression needs it.

    Returns:
      the class scipy.interpolate.RectBivariateSpline, a spline of two
      variables on a rectangular grid.

    Raises:
      ModuleNotFoundError if SciPy is not installed.
    """
    try:
        from scipy.interpolate import RectBivariateSpline
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "cudeft_pk baryon_suppression interpolation requires SciPy "
            "(install with: pip install scipy)."
        ) from exc
    return RectBivariateSpline


class cudeft_pk(Theory):
    """The Cobaya theory block of the EFT matter power spectrum.

    Each class attribute below is an option of the block in the YAML file,
    under theory: cudeft_pk:, with its default. The page
    python/cudeft/theory/README.md lists them in the section Configuration
    options of The matter power spectrum block, cudeft_pk.

    Cobaya sets the attributes from the YAML file before it calls
    initialize. The Cobaya parameters of the counterterms depend on
    counterterm_mode and loop_order, so initialize declares them (section
    Counterterm modes and parameter names).
    """

    # The loops (sections The EFT matter power spectrum and counterterms,
    # and IR resummation, of the README).
    loop_order = 2                         # loop order N: 1 or 2
    lambda_cutoff = DEFAULT_LAMBDA_CUTOFF  # cutoff Lambda [h/Mpc]
    use_ir_resummation = True              # True: damp the BAO wiggles (IR)

    # The counterterms: the form of delta_c(z), the B-splines in z and the
    # matrix U of the mode "pca" (one of pca_basis_file and pca_basis).
    # Default zmax equals DEFAULT_SPLINE_ZMAX = 4.0 so the spline boundary
    # lies at the top of the redshift grid without a step inside it.
    counterterm_mode = "constant"          # "constant", "spline" or "pca"
    n_spline = DEFAULT_SPLINE_NB           # number n_B of B-splines
    spline_zmin = DEFAULT_SPLINE_ZMIN      # first z of the B-splines
    spline_zmax = DEFAULT_SPLINE_ZMAX      # last z of the B-splines
    n_pca = 5                              # columns of U that "pca" keeps
    pca_basis_file = None                  # path of U: .npy or .npz
    pca_basis = None                       # U as a matrix in the YAML file

    # The background fit and the UV completion, both against the nonlinear
    # spectrum of the provider, and the pivot of the counterterms. The fit
    # of c_bg(z) uses the wavenumbers from k_min_fit = 0.01 h/Mpc up to
    # k_fit/D(z), with k_fit = k_fit_z0. k_fit_z0 None takes 0.15 h/Mpc at
    # one loop and 0.70 h/Mpc at two loops.
    calibrate_background = False           # True: fit c_bg(z)
    k_fit_z0 = None                        # k_fit at z = 0 [h/Mpc]
    fit_lambda = DEFAULT_FIT_LAMBDA        # weight of the smoothness term
    k_uv = None                            # k_UV [h/Mpc]; None: no completion
    k_nl = DEFAULT_K_NL                    # pivot k_NL [h/Mpc]

    # The grids of the block, and what it reads from the provider.
    zmax = DEFAULT_SPLINE_ZMAX             # last redshift of the grid
    nz = 64                                # number of redshifts, 0 to zmax
    power_nk = 512                         # rows of the table of P_lin(k, 0)
    eval_nk = DEFAULT_EVAL_NK              # number of k of the results
    eval_kmin = DEFAULT_EVAL_KMIN          # first of them [h/Mpc]
    eval_kmax = DEFAULT_EVAL_KMAX          # last of them [h/Mpc]
    kmax_boltzmann = 10.0                  # k_max of the provider [1/Mpc]
    growth_k = 0.05                        # k of D(z) [1/Mpc]

    # The provider: 0 is CAMB (the densities Omega_b, Omega_cdm and
    # Omega_nu_massive), 2 is EMUL2 (the parameters omegam and omegab).
    use_emulator = 0                       # 0: CAMB, 2: EMUL2

    # The accuracy and the device of cudeft.p_mm (README.md, section The
    # functions p_mm and b_mmm). n_calls None takes the default of p_mm for
    # each term.
    epsrel = DEFAULT_EPSREL                # allowed relative error of p_mm
    epsabs = DEFAULT_EPSABS                # allowed absolute error of p_mm
    epsabs_scale = DEFAULT_EPSABS_SCALE    # True: epsabs in units of P_lin(k)
    n_calls = None                         # sample limit of p_mm; None: default
    device = DEFAULT_DEVICE                # "auto", "cpu" or "gpu"

    # True: calculate returns False for a point where P_EFT, or a ratio of
    # baryon_suppression, is not finite or not above 0, and Cobaya gives
    # the point zero likelihood. False: the NonPositivePowerError reaches
    # Cobaya, which stops if the option stop_at_error of the block is True,
    # and else also gives the point zero likelihood (section Two-level
    # caching and negative-power rejection).
    reject_negative_pk = True              # True: P_EFT <= 0 returns False

    def initialize(self):
        """Check the options, build the grids and the producer, declare params.

        Cobaya calls it once, after it has set the options as attributes.
        The grids, in h/Mpc:
          - z: nz redshifts from 0 to zmax, evenly spaced. The first is 0,
            so D(0) = 1 holds exactly in calculate.
          - the wavenumbers of the results: eval_nk from eval_kmin to
            eval_kmax, evenly spaced in ln k.
          - the table of P_lin(k, 0): power_nk rows, evenly spaced in ln k,
            from min(1e-4, eval_kmin/2) to max(25, eval_kmax +
            2 lambda_cutoff), so that it covers every momentum of the loops
            (the docstring of cudeft.p_mm).
        The options of the loops, of the counterterms, of the fit and of
        the accuracy go to EFTPowerProducer, which checks them.

        Returns:
          None.

        Raises:
          LoggedError, the error class of Cobaya that also writes its
          message to the log, for a use_emulator other than 0 or 2, an
          eval_kmin not below eval_kmax, and, in the mode "pca", for both or
          neither of pca_basis and pca_basis_file.
          ValueError for the other invalid options, from the checks of
          model.py and from EFTPowerProducer.
          TypeError if lambda_cutoff is None, or another value that float()
          refuses with a TypeError: the table reads float(lambda_cutoff)
          before EFTPowerProducer checks it.
          FileNotFoundError if pca_basis_file is not a file.
        """
        # The options that this class uses itself. use_emulator 2.0 passes
        # and becomes 2; a bool does not pass (_is_finite_real).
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

        # Refuse zmax > spline_zmax in spline/pca modes so the clamped B-spline
        # boundary (where B_{n_b}(z_max) = 1 drops to 0) never sits inside the
        # block's redshift grid and rings the cubic spline interpolator.
        if self.counterterm_mode in ("spline", "pca") and float(self.zmax) > float(self.spline_zmax):
            raise LoggedError(
                self.log,
                f"cudeft_pk: zmax ({self.zmax}) must not exceed spline_zmax "
                f"({self.spline_zmax}) in counterterm_mode={self.counterterm_mode!r}.",
            )

        # The source of U in the mode "pca": exactly one of the matrix and
        # the file. load_pca_basis reads it in EFTPowerProducer.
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

        # The redshifts [nz], evenly spaced from z = 0, so that D(0) = 1 is
        # exact, and the wavenumbers of the results [eval_nk] in h/Mpc,
        # evenly spaced in ln k (np.geomspace).
        self._z_grid = np.linspace(0.0, self.zmax, self.nz, dtype=np.float64)
        self._eval_k_h = np.geomspace(
            self.eval_kmin,
            self.eval_kmax,
            self.eval_nk,
            dtype=np.float64,
        )
        self._log_eval_k_h = np.log(self._eval_k_h)  # ln k_eval [eval_nk]

        # The table of P_lin(k, 0) [power_nk] in h/Mpc, evenly spaced in ln k
        # from at most 1e-4 h/Mpc, the smallest loop momentum, to at least
        # eval_kmax + 2 Lambda, the longest momentum of the two loops.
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

        # The producer of model.py, which keeps the caches for the whole
        # run. The settings of IR resummation, the smallest wavenumber of the
        # fit (k_min_fit) and the sizes of the caches keep the defaults of
        # EFTPowerProducer.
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

        # The Cobaya parameters of the counterterms, by mode (section
        # Counterterm modes and parameter names of the README):
        #   - "constant": cudeft_<name>, such as cudeft_c_s1_sq;
        #   - "spline": cudeft_<name>_b<j>, j = 1 ... n_spline;
        #   - "pca": cudeft_gamma_<i>, i = 1 ... n_pca.
        #
        # Cobaya reads the dict params after initialize and passes each of
        # these parameters to calculate as a keyword argument. The value
        # None marks an input parameter; the YAML file gives its prior or
        # its fixed value.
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

        # What the other blocks ask for, set by must_provide. requested_z
        # and requested_k hold the grid of baryon_suppression: z, and k [1/Mpc].
        self._provide_baryon_suppression = False
        self.requested_z = np.array([], dtype=np.float64)
        self.requested_k = np.array([], dtype=np.float64)

    def _need_nonlinear(self) -> bool:
        """Tell whether calculate needs the nonlinear spectrum of the provider.

        calculate needs it as P_UV of the UV completion (k_uv set), as the
        target of the background fit (calibrate_background), and as
        P_NL,base of baryon_suppression (requested through must_provide).

        Returns:
          True if any of the three holds, else False.
        """
        return bool(
            self._producer.k_uv is not None
            or self._producer.calibrate_background
            or self._provide_baryon_suppression
        )

    def _pk_interpolator_requirement(
        self,
        need_nonlinear: bool,  # True -> request (False, True); False -> False
    ) -> dict[str, object]:
        """Build the request of the spectra of the provider, in Cobaya's form.

        The requirement Pk_interpolator of Cobaya asks for interpolators of
        P(k, z) at the redshifts z, computed up to k_max [1/Mpc]. The entry
        nonlinear False asks for the linear spectrum alone, and (False, True)
        for the linear and the nonlinear one. vars_pairs [["delta_tot",
        "delta_tot"]] asks for the spectrum of the density of all matter.

        Arguments:
          need_nonlinear = True: ask for the nonlinear spectrum as well.

        Returns:
          the dict of options of the requirement.
        """
        return {
            "z": self._z_grid.tolist(),
            "k_max": float(self.kmax_boltzmann),
            "nonlinear": (False, True) if need_nonlinear else False,
            "vars_pairs": [["delta_tot", "delta_tot"]],
        }

    def get_can_provide(self):
        """Name the products that the other blocks can ask for.

        A block reads such a product with provider.get_result(name). Cobaya
        also counts each method get_<name> of the class as a product, so
        eft_Pk_interpolator (get_eft_Pk_interpolator) is one as well;
        calculate also writes state["eft_Pk_interpolator"] so both
        provider.get_eft_Pk_interpolator() and
        provider.get_result("eft_Pk_interpolator") return the interpolator.

        Returns:
          the list ["eft_matter_power", "baryon_suppression"].
        """
        return ["eft_matter_power", "baryon_suppression"]

    def must_provide(self, **requirements):
        """Record what the other blocks ask for, and ask the provider for more.

        Cobaya calls it once for each request of a product of this block,
        with one keyword argument: the name of the product and its options.
          - eft_matter_power or eft_Pk_interpolator: no options are read.
          - baryon_suppression: the options {"z": [...], "k": [...]}, the
            redshifts and the wavenumbers [1/Mpc] of S, 1D, with z of 0 or
            above and k above 0. An empty z or k passes and gives an empty
            product.

        For baryon_suppression the block keeps copies of the two arrays and
        asks for the nonlinear spectrum of the provider, which S needs. If
        multiple likelihoods request baryon_suppression:
          - identical k grids merge the union of their requested z values;
          - conflicting k grids raise a LoggedError rather than silently
            overwriting the first likelihood's grid.

        Cobaya calls get_requirements before must_provide, so the request
        of the nonlinear spectrum goes back to Cobaya here, as a
        conditional requirement. The call of the method of the base class
        empties the cache of states that Cobaya keeps for this block.

        Arguments:
          **requirements = the request: the name of the product and its
                           options.

        Returns:
          {"Pk_interpolator": ...} for baryon_suppression, else None.

        Raises:
          LoggedError if the options of baryon_suppression are not a dict
          with z and k, are not 1D, break the rules above, or conflict with
          an earlier baryon_suppression k grid.
          ValueError if z or k is a masked array.
        """
        super().must_provide(**requirements)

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
            # z and k as float64 arrays; np.atleast_1d turns a number into an
            # array of one element. The checks skip an empty array.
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

            # Merge compatible grids across multiple likelihoods; refuse
            # conflicting k grids rather than silently overwriting the first.
            if self._provide_baryon_suppression:
                if not np.array_equal(self.requested_k, k_arr):
                    raise LoggedError(
                        self.log,
                        "cudeft_pk received conflicting baryon_suppression "
                        "'k' grids from multiple likelihoods.",
                    )
                self.requested_z = np.union1d(self.requested_z, z_arr)
            else:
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
        """Name what the block needs from the provider at each point.

        With CAMB and with EMUL2: the parameter ns, H(z = 0) and the spectra
        of _pk_interpolator_requirement. With CAMB (use_emulator 0), also the
        densities Omega_b, Omega_cdm and Omega_nu_massive at z = 0, whose
        sum is Omega_m; with EMUL2 (use_emulator 2), the parameters omegam
        and omegab.

        h = H(0)/(100 km/s/Mpc) converts every k and P between the units of
        Cobaya and those of cudeft. Omega_m, Omega_b and n_s serve only the
        Eisenstein-Hu fit of the no-wiggle spectrum, which only IR
        resummation uses (FAQ: How do the blocks work with EMUL2 instead of
        CAMB? of the README).

        The block requests them also without IR resummation, and prepare
        checks them at every call: a point with Omega_b at or above
        Omega_m raises a ValueError.

        Returns:
          the dict of requirements, in the form of Cobaya.
        """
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
        """Read the counterterm parameters of this point from Cobaya.

        The names are those that initialize declared, with the prefix
        cudeft_. The result has a form that EFTPowerProducer.prepare takes
        for the mode:
          - "constant": a dict {name: value}, such as {"c_s1_sq": 0.01};
          - "spline": an array [n_ct, n_spline]. Entry (a, j), with a and j
            counted from 0, is the parameter cudeft_<name>_b<j + 1> of the
            name number a;
          - "pca": the array gamma [n_pca] of cudeft_gamma_1 and on.

        Arguments:
          params_values_dict = the values of the input parameters of this
                               block, by name.

        Returns:
          a new dict or a new float64 array, as above.

        Raises:
          ValueError for a missing parameter, or for a value that is not a
          finite real number.
        """
        mode = self._producer.counterterm_mode
        ct_names = self._producer.counterterm_names

        # The mode "constant": one parameter per name.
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

        # The mode "spline": one parameter per name and B-spline; the names
        # count the B-splines from 1.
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

        # The mode "pca": one amplitude per column of U.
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
        p_nl_base_zk: np.ndarray,      # P_NL,base [(Mpc/h)^3] [nz, eval_nk]
        little_h: float,               # h = H_0/(100 km/s/Mpc)
    ) -> dict[float, np.ndarray]:
        """Compute S(k, z) = P_EFT/P_NL,base at the requested z and k.

        P_NL,base is the nonlinear spectrum of the provider on the grid of
        the block. A cubic spline of ln S in (z, ln k) on that grid gives S
        between the nodes (section Products and unit conventions of the
        README). The rules beyond the grid, in the order of the code:
          - z above zmax: S = 1, so the likelihood keeps its own spectrum.
            S jumps there, from its value at zmax to 1.
          - k above eval_kmax: S keeps its value at eval_kmax (ln k is
            clipped to the grid).
          - k_uv set, and k_UV/D(z) below eval_kmax: S = A(z) from k_UV/D(z)
            on. Above k_UV/D(z) prepare made P_EFT = A(z) P_UV, with P_UV =
            P_NL,base, so ln S at the last node of k is ln A(z), up to
            rounding.

            Between two redshifts of the grid, D and ln A are interpolated
            linearly in z. At a z whose upper neighbor in the grid has
            k_UV/D at or above eval_kmax, this value mixes ln A with ln S
            at eval_kmax of that neighbor.
          - k below eval_kmin: ln S tapers linearly in ln k from its value at
            eval_kmin to 0 at 0.1 * eval_kmin, and stays S = 1 for
            k <= 0.1 * eval_kmin, so S joins continuously at eval_kmin with
            no step discontinuity.

        Arguments:
          result       = the result of EFTPowerProducer.prepare.
          p_nl_base_zk = P_NL,base on the grid (z, k) of the block
                         [(Mpc/h)^3] [nz, eval_nk].
          little_h     = h = H_0/(100 km/s/Mpc), which turns the requested
                         k [1/Mpc] into h/Mpc: k_h = k/h.

        Returns:
          a new dict {z: S [len(k)]}, with one entry for each requested z,
          keyed by the entries of requested_z (NumPy floats, which a float
          of Python of the same value finds); {} if z or k is empty.

        Raises:
          NonPositivePowerError if a ratio P_EFT/P_NL,base on the grid is
          not finite, or is 0 or below.
          ModuleNotFoundError if SciPy is not installed.
        """
        z_out = self.requested_z
        k_out = self.requested_k
        if 0 == z_out.size or 0 == k_out.size:
            return {}

        # The ratio on the grid [nz, eval_nk], and the spline of its log.
        # The degree is 3 along an axis of 4 points or more (MIN_GRID_NODES).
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

        # The requested k in h/Mpc, once for all rows, and ln k clipped to
        # the grid; below_kmin tapers ln S linearly in ln k from eval_kmin
        # down to 0 at 0.1 * eval_kmin (S = 1 for k <= 0.1 * eval_kmin).
        k_req_h = k_out / little_h
        k_min_h = float(self._eval_k_h[0])
        k_max_h = float(self._eval_k_h[-1])
        below_kmin = k_req_h < k_min_h
        ln_k_min = float(np.log(k_min_h))
        ln_k_taper_lo = float(np.log(0.1 * k_min_h))
        taper_frac = np.clip(
            (np.log(k_req_h[below_kmin]) - ln_k_taper_lo)
            / (ln_k_min - ln_k_taper_lo),
            0.0,
            1.0,
        )
        ln_k_clamped = np.log(np.clip(k_req_h, k_min_h, k_max_h))
        z_top = float(self._z_grid[-1])
        k_uv = self._producer.k_uv
        # At a z_i of the grid with k_UV/D(z_i) below eval_kmax, the UV
        # completion made P_EFT = A(z_i) P_NL,base at the last node, so
        # ln_ratio_zk[i, -1] is ln A(z_i). At the other z_i it is ln S at
        # eval_kmax.
        ln_uv_amp_z = ln_ratio_zk[:, -1]

        # One iteration: one requested z, a row of S at every requested k.
        # The row comes from the spline (ln k clipped), then tapers ln S to 0
        # below eval_kmin, then gets A(z) from k_UV/D(z) on.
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
            if np.any(below_kmin):
                ln_row[below_kmin] = ln_row[below_kmin] * taper_frac
            row = np.exp(ln_row)
            if k_uv is not None:
                d_val = float(np.interp(z_f, self._z_grid, d_z))
                k_match = float(k_uv) / d_val
                if k_match < k_max_h:
                    amp = float(
                        np.exp(np.interp(z_f, self._z_grid, ln_uv_amp_z)),
                    )
                    row[k_req_h >= k_match] = amp
            suppression[z_val] = row
        return suppression

    def calculate(
        self,
        state,                # Cobaya state dictionary receiving outputs
        want_derived=True,    # Cobaya derived-parameter flag (unused)
        **params_values_dict, # sampled/fixed counterterm parameters
    ):
        """Compute P_EFT and the products of this block at one point.

        Cobaya calls it at each point of parameter space that needs a new
        calculation. The stages, as the banners below number them:
          1. Read from the provider h = H(0)/(100 km/s/Mpc), which converts
             the units, and n_s, Omega_m and Omega_b, which serve the
             Eisenstein-Hu fit.
          2. Read P_lin(k, 0) on the table, P_lin(z, k) on the grid, D(z)
             and, if needed, P_NL,base(z, k), and convert them once to h/Mpc
             and (Mpc/h)^3.
          3. EFTPowerProducer.prepare, with its two caches.
          4. Build the interpolator in 1/Mpc and Mpc^3, and write the
             products into state.

        Arguments:
          state              = the dict of this point; calculate writes the
                               products into it.
          want_derived       = Cobaya's flag for derived parameters; the
                               block has none, and ignores it.
          params_values_dict = the input parameters of the block, by name:
                               the counterterm parameters. Cobaya can also
                               pass a parameter that the block requests
                               and another block computes
                               (input_params_extra of cobaya/theory.py);
                               _extract_counterterms reads only the
                               counterterm names.

        Returns:
          True, or False if reject_negative_pk is True and P_EFT, or a ratio
          of baryon_suppression, has a value that is not finite or not above
          0. Cobaya gives a point with False zero likelihood.

        Raises:
          ValueError for a value of the provider that breaks the checks
          below, a missing or invalid parameter, and the ValueError of
          prepare.
          NonPositivePowerError, if reject_negative_pk is False, in the cases
          that would return False.
          ModuleNotFoundError if SciPy is not installed.
        """
        # --- 1. BACKGROUND COSMOLOGY FROM PROVIDER ---
        # h, n_s, Omega_m and Omega_b at z = 0. h converts every k and P of
        # stage 2 and of the products. n_s, Omega_m and Omega_b serve only
        # the Eisenstein-Hu fit of the no-wiggle split.
        #
        # get_Hubble returns an array, here of one value. With CAMB, Omega_m
        # is the sum of the densities of baryons, cold dark matter and
        # massive neutrinos; a density may be 0 (no massive neutrinos), not
        # negative.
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
        # The provider works in 1/Mpc: k = h k_h. Its interpolators reach
        # from 0.99 times the smallest to 1.01 times the largest k read, and
        # at least to kmax_boltzmann; beyond the wavenumbers that it computed,
        # the provider continues P as a power law. Every spectrum becomes
        # (Mpc/h)^3 by P_h = h^3 P. D(z) = sqrt(P(k_g, z)/P(k_g, 0)) at
        # k_g = growth_k [1/Mpc], with P [nz, 1] from the grid query.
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
        # prepare refuses every P_EFT <= 0 (reject_nonpositive=True). The
        # option reject_negative_pk chooses what happens then: return False,
        # or let the error reach Cobaya.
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
        # The interpolator of P_EFT in 1/Mpc and Mpc^3, with its power law
        # down to min(1e-6/Mpc, 0.1 k_min) and up to max(250/Mpc, 10 k_max),
        # k_min and k_max the ends of k_eval in 1/Mpc. The arrays of the
        # product stay in h-units, and the metadata names both units.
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

        state["eft_Pk_interpolator"] = pk_interp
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

        # baryon_suppression, if a block asked for it. A ratio that is not
        # positive follows reject_negative_pk, as in stage 3.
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
        """Return the product eft_matter_power of the current point.

        A block reaches it as provider.get_eft_matter_power(), or as
        provider.get_result("eft_matter_power"), which gives the same dict
        (the module docstring).

        Returns:
          the dict that calculate wrote into the current state of Cobaya.

        Raises:
          LoggedError of Cobaya if no point has been computed.
        """
        return self.current_state["eft_matter_power"]

    def get_baryon_suppression(self):
        """Return the product baryon_suppression of the current point.

        Returns:
          the dict {z: S [len(k)]} of _compute_baryon_suppression.

        Raises:
          LoggedError of Cobaya if no point has been computed.
          KeyError if no block requested baryon_suppression.
        """
        return self.current_state["baryon_suppression"]

    def get_eft_Pk_interpolator(
        self,
        extrap_kmin: float | None = None,  # optional lower continuation [1/Mpc]
        extrap_kmax: float | None = None,  # optional upper continuation [1/Mpc]
    ) -> PowerSpectrumInterpolator:
        """Return the interpolator of P_EFT, with other limits if asked.

        With both limits None it returns the interpolator of the product.
        Otherwise it builds a new one from the arrays of the product. A
        limit left as None then gives no power law on its side, not the
        limit of the interpolator of the product.

        Arguments:
          extrap_kmin = the lower limit of the power law [1/Mpc], or None.
          extrap_kmax = the upper limit of the power law [1/Mpc], or None.

        Returns:
          a PowerSpectrumInterpolator in 1/Mpc and Mpc^3.

        Raises:
          ValueError for a limit that is not a finite number above 0.
          LoggedError of Cobaya if no point has been computed.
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
