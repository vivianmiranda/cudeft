"""The Cobaya theory block cudeft_bispectrum: B_tree on the triangle table.

How to read this module
-----------------------
A Cobaya theory block is a class derived from cobaya.theory.Theory. Cobaya
sets each option of the YAML file, under theory: cudeft_bispectrum, as an
attribute of the instance with the same name. It hides the default that
the class attribute gives. Cobaya then calls the methods of the block:

  initialize        once: check the options, build the axes and the
                    producer;
  get_requirements  when Cobaya builds the model: name the products of
                    other blocks that this block reads, such as the linear
                    spectrum;
  get_can_provide   when Cobaya builds the model: name the products of
                    this block;
  calculate         at each new point of parameter space: read the
                    provider, compute the products and store them in the
                    state.

The provider is the object through which a block reads the products of
other blocks. A likelihood reads the table with
self.provider.get_result("matter_bispectrum").

The calculation itself is TreeBispectrumProducer of model.py. This class
reads the provider, converts the units and calls the producer. The page
python/cudeft/theory/README.md, called the README below, explains the
table (sections The tree-level formula and four-dimensional table, and How
the table is filled) and the products (section Products and CosmoLike 3PCF
handoff).

The products and the table have the names and the layout of the block
bihalofit of CosmoLike Core with baseline_mode: table. The default of
bihalofit, baseline_mode: fit, puts fit curves into native in place of
log_bispectrum. The 3PCF code of CosmoLike evaluates either form, so a
likelihood that requests matter_bispectrum can take either block.

Units. The provider gives k in 1/Mpc and P in Mpc^3. cudeft works in h/Mpc
and (Mpc/h)^3, with h = H0/(100 km/s/Mpc). calculate converts once, when
it reads the provider: k_physical = h k_h and P_h = h^3 P_physical.

Omega_m(z), the density of matter over the critical density at z, comes
from one of two routes, the option use_emulator:
  - 0 (CAMB): the sum of Omega_b(z), Omega_cdm(z) and Omega_nu_massive(z)
    of the provider, on the background redshifts.
  - 2 (EMUL2, emulators in place of CAMB): Omega_m(z) = omegam (1 + z)^3
    (H(0)/H(z))^2, with omegam and H(z) of the provider. This counts all
    of omegam as matter that dilutes as (1 + z)^3. The block also reads H0,
    for h, and omegab and mnu, which it checks but does not use
    (README, FAQ: How do the blocks work with EMUL2 instead of CAMB?).

The growth factor of the mode "factorized" is
D(z) = sqrt(P_lin(z, k_g)/P_lin(0, k_g)) at k_g = growth_k, so D(0) = 1,
as in the block bihalofit.

Imports. This module imports its neighbor with `from .model import ...`
and has no other relative import. It therefore also loads through the
link cobaya/cobaya/theories/cudeft_bispectrum, which the user adds to
Cocoa with the command of the README (section Using the theory blocks in
Cobaya and Cocoa).
"""

from __future__ import annotations

import numpy as np
from cobaya.theory import Theory

from .model import (
    DEFAULT_BASELINE_LOGK_MAX,
    DEFAULT_BASELINE_LOGK_MIN,
    DEFAULT_BASELINE_LOGU_MIN,
    DEFAULT_BASELINE_NK,
    DEFAULT_BASELINE_NU,
    DEFAULT_BASELINE_NV,
    DEFAULT_BASELINE_NZ,
    DEFAULT_BASELINE_ZMAX,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_LAMBDA_CUTOFF,
    MIN_AXIS_NODES,
    TreeBispectrumProducer,
    _axis,
    _integer,
    _is_finite_real,
    _validate_lambda_cutoff,
)


# ---------------------------------------------------------------------------
# Named constants and provider defaults
# ---------------------------------------------------------------------------

# The rows of P_lin(k, 0) run from 1e-5 to 1e3 h/Mpc. The provider computes
# P_lin up to kmax_boltzmann. Its interpolator continues it about as a power
# law above, and below the first k it computed.
DEFAULT_BACKGROUND_NZ = 125       # background redshifts, 0 to the last z
DEFAULT_POWER_NK = 256            # rows of P_lin(k, 0), evenly in ln k
DEFAULT_POWER_LOG10K_MIN = -5.0   # log10 of the first row, k in h/Mpc
DEFAULT_POWER_LOG10K_MAX = 3.0    # log10 of the last row, k in h/Mpc
DEFAULT_KMAX_BOLTZMANN = 5.0      # largest k the provider computes [1/Mpc]
DEFAULT_GROWTH_K = 0.05           # k_g of the growth factor D(z) [1/Mpc]
EXTRAP_KMAX_MARGIN = 1.01         # extrap_kmax reaches 1.01 x the last k
HUBBLE_H_UNIT = 100.0             # H0 [km/s/Mpc] at h = 1


class cudeft_bispectrum(Theory):
    """Cobaya theory block of the tree-level matter bispectrum.

    Each class attribute below is an option of the YAML file, under
    theory: cudeft_bispectrum (README, the table of the section
    Configuration options of The tree-level bispectrum block,
    cudeft_bispectrum).

    The four axes default to the evenly spaced (49, 193, 97, 33) points of
    the block bihalofit of CosmoLike Core: z on [0, 3.1], ln r on
    [-18, 12], ln u on [-24, 0] and v on [0, 1]. An explicit axis, such as
    baseline_z, must be evenly spaced and replaces the count and the range
    of that axis.
    """

    baseline_z = None                    # explicit z axis [nz], or None
    baseline_logk = None                 # explicit ln r axis [nk], or None
    baseline_logu = None                 # explicit ln u axis [nu], or None
    baseline_v = None                    # explicit v axis [nv], or None
    baseline_nz = DEFAULT_BASELINE_NZ    # points of z
    baseline_nk = DEFAULT_BASELINE_NK    # points of ln r
    baseline_nu = DEFAULT_BASELINE_NU    # points of ln u
    baseline_nv = DEFAULT_BASELINE_NV    # points of v, from 0 to 1
    baseline_zmax = DEFAULT_BASELINE_ZMAX  # last z of the table; first 0
    baseline_logk_min = DEFAULT_BASELINE_LOGK_MIN  # first ln r, r in h/Mpc
    baseline_logk_max = DEFAULT_BASELINE_LOGK_MAX  # last ln r
    baseline_logu_min = DEFAULT_BASELINE_LOGU_MIN  # first ln u; last is 0
    background_nz = DEFAULT_BACKGROUND_NZ  # number of background redshifts
    power_nk = DEFAULT_POWER_NK          # number of rows of P_lin(k, 0)
    background_z = None                  # explicit background z, from 0
    power_k = None                       # explicit rows of P_lin [h/Mpc]
    baseline_boost = 1                   # "boost" of the table, >= 1
    baseline_domain = "error"            # "error" or "clamp" of the table
    block_size = DEFAULT_BLOCK_SIZE      # triangles per call of b_mmm
    lambda_cutoff = DEFAULT_LAMBDA_CUTOFF  # Lambda of b_mmm [h/Mpc]
    # "factorized": one slice at z = 0, then ln B(z) = ln B(0) + 4 ln D(z).
    # "evolving": each slice from P_lin(k, z) of the provider.
    growth_mode = "factorized"
    # True adds the SHA-256 digests of the output arrays to the metadata.
    # This costs a second pass over the table, 231 MiB with the defaults,
    # so the default skips it at each step of a chain.
    native_input_hash = False
    kmax_boltzmann = DEFAULT_KMAX_BOLTZMANN  # largest computed k [1/Mpc]
    # 0: CAMB, Omega_m(z) as the sum of the fractions of the provider;
    # 2: EMUL2, Omega_m(z) from omegam and the emulated H(z).
    use_emulator = 0
    # k_g [1/Mpc] of D(z) = sqrt(P(z, k_g)/P(0, k_g)), as in the block
    # bihalofit.
    growth_k = DEFAULT_GROWTH_K

    def initialize(self) -> None:
        """Check the options, and build the axes, the producer and the rows.

        Cobaya calls this method once, after it has set the options of the
        YAML file as attributes. The steps:

          1. Check the scalar options: use_emulator, growth_mode,
             native_input_hash, growth_k, kmax_boltzmann, lambda_cutoff,
             power_nk and background_nz.
          2. Build each axis of the table that the YAML file does not give,
             evenly spaced from its count and range: z from 0 to
             baseline_zmax, ln r from baseline_logk_min to
             baseline_logk_max, ln u from baseline_logu_min to 0, and v
             from 0 to 1. Each count must be at least 4.
          3. Build the producer, which checks the four axes.
          4. The background redshifts: background_nz points from 0 to the
             last z of the table, or background_z. They must start at 0,
             reach the last z of the table and have at least 4 points
             (MIN_AXIS_NODES); the interpolator of Cobaya also needs at
             least four redshifts. They need not be evenly spaced.
          5. The rows of P_lin: power_nk points evenly spaced in log10 k
             from 1e-5 to 1e3 h/Mpc, or power_k, positive, increasing and
             of at least 4 points.

        Side effects: sets baseline_z, baseline_logk, baseline_logu and
        baseline_v to arrays where they were None, and use_emulator,
        lambda_cutoff, power_nk and background_nz to their checked values.
        Sets _producer, _background_z [nz_bg], _omega_z (the redshifts of
        Omega_m(z), equal to _background_z) and _power_k [h/Mpc] [nk_pow].

        Raises:
          ValueError for an invalid option, axis or range.
        """
        # --- 1. THE SCALAR OPTIONS ---
        if (
            not _is_finite_real(self.use_emulator)
            or self.use_emulator not in (0, 2)
        ):
            raise ValueError(
                "cudeft_bispectrum use_emulator must be 0 (CAMB) or 2 (EMUL2)."
            )
        self.use_emulator = int(self.use_emulator)
        if self.growth_mode not in ("factorized", "evolving"):
            raise ValueError(
                "growth_mode must be 'factorized' or 'evolving'."
            )
        if not isinstance(self.native_input_hash, bool):
            raise ValueError("native_input_hash must be a boolean.")
        if not _is_finite_real(self.growth_k) or 0.0 >= self.growth_k:
            raise ValueError("growth_k must be finite and positive.")
        if (
            not _is_finite_real(self.kmax_boltzmann)
            or 0.0 >= self.kmax_boltzmann
        ):
            raise ValueError("kmax_boltzmann must be finite and positive.")
        self.lambda_cutoff = _validate_lambda_cutoff(self.lambda_cutoff)
        self.power_nk = _integer(
            value=self.power_nk,
            name="power_nk",
            minimum=MIN_AXIS_NODES,
        )
        self.background_nz = _integer(
            value=self.background_nz,
            name="background_nz",
            minimum=MIN_AXIS_NODES,
        )

        # --- 2. THE AXES OF THE TABLE THAT THE YAML FILE DOES NOT GIVE ---
        if self.baseline_z is None:
            if (
                not _is_finite_real(self.baseline_zmax)
                or 0.0 >= self.baseline_zmax
            ):
                raise ValueError("baseline_zmax must be finite and positive.")
            self.baseline_z = np.linspace(
                start=0.0,
                stop=self.baseline_zmax,
                num=_integer(
                    value=self.baseline_nz,
                    name="baseline_nz",
                    minimum=MIN_AXIS_NODES,
                ),
            )
        if self.baseline_logk is None:
            if (
                not _is_finite_real(self.baseline_logk_min)
                or not _is_finite_real(self.baseline_logk_max)
                or self.baseline_logk_min >= self.baseline_logk_max
            ):
                raise ValueError(
                    "baseline_logk_min/max must be finite and increasing."
                )
            self.baseline_logk = np.linspace(
                start=self.baseline_logk_min,
                stop=self.baseline_logk_max,
                num=_integer(
                    value=self.baseline_nk,
                    name="baseline_nk",
                    minimum=MIN_AXIS_NODES,
                ),
            )
        if self.baseline_logu is None:
            if (
                not _is_finite_real(self.baseline_logu_min)
                or 0.0 <= self.baseline_logu_min
            ):
                raise ValueError(
                    "baseline_logu_min must be finite and negative."
                )
            self.baseline_logu = np.linspace(
                start=self.baseline_logu_min,
                stop=0.0,
                num=_integer(
                    value=self.baseline_nu,
                    name="baseline_nu",
                    minimum=MIN_AXIS_NODES,
                ),
            )
        if self.baseline_v is None:
            self.baseline_v = np.linspace(
                start=0.0,
                stop=1.0,
                num=_integer(
                    value=self.baseline_nv,
                    name="baseline_nv",
                    minimum=MIN_AXIS_NODES,
                ),
            )

        # --- 3. THE PRODUCER ---
        self._producer = TreeBispectrumProducer(
            z=self.baseline_z,
            logk=self.baseline_logk,
            logu=self.baseline_logu,
            v=self.baseline_v,
            boost=self.baseline_boost,
            domain=self.baseline_domain,
            block_size=self.block_size,
            lambda_cutoff=self.lambda_cutoff,
            growth_mode=self.growth_mode,
        )

        # --- 4. THE BACKGROUND REDSHIFTS ---
        redshift = self.background_z
        if redshift is None:
            redshift = np.linspace(
                start=0.0,
                stop=self._producer.z[-1],
                num=self.background_nz,
            )
        self._background_z = _axis(values=redshift, name="background_z")
        if 0.0 != self._background_z[0]:
            raise ValueError(
                "cudeft_bispectrum background_z must begin at zero."
            )
        if self._background_z[-1] < self._producer.z[-1]:
            raise ValueError("Background must cover all baseline redshifts.")

        # --- 5. THE ROWS OF P_LIN ---
        if self.power_k is None:
            log10k = np.linspace(
                start=DEFAULT_POWER_LOG10K_MIN,
                stop=DEFAULT_POWER_LOG10K_MAX,
                num=self.power_nk,
            )
            self._power_k = 10.0 ** log10k
        else:
            self._power_k = _axis(values=self.power_k, name="power_k")
        if 0.0 >= self._power_k[0]:
            raise ValueError("cudeft_bispectrum power_k must be positive.")
        self._omega_z = self._background_z

    def get_requirements(self) -> dict:
        """Tell Cobaya which products of other blocks calculate reads.

        Cobaya calls this method when it builds the model, after
        initialize. It then runs the blocks that provide these products
        before this one, at every point.

        Both routes ask for Pk_interpolator: the linear spectrum of all
        matter ("delta_tot" with itself) on the background redshifts,
        computed up to kmax_boltzmann [1/Mpc].
          - use_emulator = 0 (CAMB): H(z) at z = 0, and Omega_b(z),
            Omega_cdm(z) and Omega_nu_massive(z) on the background
            redshifts.
          - use_emulator = 2 (EMUL2): the parameters H0, omegam, omegab
            and mnu, and H(z) on the background redshifts.

        Returns:
          dictionary in the form of Cobaya: the name of each product, with
          its options or None.
        """
        if 2 == self.use_emulator:
            return {
                "H0": None,
                "omegam": None,
                "omegab": None,
                "mnu": None,
                "Hubble": {"z": self._omega_z.tolist()},
                "Pk_interpolator": {
                    "z": self._background_z.tolist(),
                    "k_max": float(self.kmax_boltzmann),
                    "nonlinear": False,
                    "vars_pairs": [["delta_tot", "delta_tot"]],
                },
            }
        return {
            "Hubble": {"z": [0.0]},
            "Omega_b": {"z": self._omega_z.tolist()},
            "Omega_cdm": {"z": self._omega_z.tolist()},
            "Omega_nu_massive": {"z": self._omega_z.tolist()},
            "Pk_interpolator": {
                "z": self._background_z.tolist(),
                "k_max": float(self.kmax_boltzmann),
                "nonlinear": False,
                "vars_pairs": [["delta_tot", "delta_tot"]],
            },
        }

    def get_can_provide(self) -> list[str]:
        """Tell Cobaya the names of the products of this block.

        A likelihood that requests one of these names makes Cobaya run this
        block before the likelihood. get_result(name) of Cobaya then returns
        state[name] of the current state, the one that Cobaya last computed
        or reused.

        Returns:
          list of the two product names.
        """
        return ["matter_bispectrum", "matter_bispectrum_background"]

    def calculate(
        self,
        state: dict,              # dictionary of Cobaya for the results
        want_derived: bool = True,# whether Cobaya wants derived parameters
        **params_values_dict,     # parameters of this block: none
    ) -> bool:
        """Compute the table of ln B_tree at one point of parameter space.

        Cobaya calls this method when the inputs of a point match none of
        the few states that it keeps (check_cache_and_compute of
        cobaya/theory.py, 3 states by default). The steps, marked in the
        code:
          1. h, from H(z = 0) of the provider (CAMB) or from the parameter
             H0 (EMUL2), and H(z) on the background redshifts for EMUL2.
          2. P_lin(k, 0) on the rows power_k, and P_lin(k, z) on the
             background redshifts in the mode "evolving", in (Mpc/h)^3.
          3. Omega_m(z) on the background redshifts.
          4. D(z) = sqrt(P_lin(z, k_g)/P_lin(0, k_g)) at k_g = growth_k.
          5. TreeBispectrumProducer.prepare, which returns its cached
             table when the inputs repeat, and the two products.

        Side effects: writes state["matter_bispectrum"] and
        state["matter_bispectrum_background"]. Cobaya then makes the state
        its current_state, which get_result and the get_ methods read.

        Arguments:
          state              = the dictionary in which Cobaya keeps the
                               results of this point.
          want_derived       = whether Cobaya wants derived parameters;
                               this block has none.
          params_values_dict = the parameters of this block. It has none:
                               every input comes from the provider.

        Returns:
          True. An invalid input raises an error instead.

        Raises:
          ValueError if a product of the provider is not finite, not
          positive or of a wrong shape, if growth_k lies outside the range
          of k of the interpolator, or if the producer refuses an input.
          check_cache_and_compute of cobaya/theory.py catches this error:
          Cobaya then gives the point a likelihood of zero, goes on, and
          writes the message only at the level debug. With the option
          stop_at_error: True of the block, Cobaya stops with the error.
        """
        # --- 1. h, AND H(z) FOR EMUL2 ---
        # get_Hubble returns H(z) in km/s/Mpc; little_h = H(0)/100.
        if 2 == self.use_emulator:
            hubble = np.asarray(
                self.provider.get_Hubble(
                    z=self._omega_z,
                    units="km/s/Mpc",
                ),
                dtype=np.float64,
            )
            if (
                hubble.shape != self._omega_z.shape
                or np.any(~np.isfinite(hubble))
                or np.any(0.0 >= hubble)
            ):
                raise ValueError("The provider must supply positive H(z).")
            hubble0 = self.provider.get_param("H0")
            if not _is_finite_real(hubble0) or 0.0 >= hubble0:
                raise ValueError("The provider must supply one positive H0.")
            little_h = float(hubble0) / HUBBLE_H_UNIT
        else:
            hubble = np.asarray(
                self.provider.get_Hubble(
                    z=np.asarray([0.0]),
                    units="km/s/Mpc",
                ),
                dtype=np.float64,
            )
            if (
                1 != hubble.size
                or not np.isfinite(hubble[0])
                or 0.0 >= hubble[0]
            ):
                raise ValueError("The provider must supply one positive H0.")
            little_h = float(hubble[0]) / HUBBLE_H_UNIT

        # --- 2. THE LINEAR SPECTRUM ---
        # The units change once, here: k_phys = h k_h [1/Mpc] and
        # P_h = h^3 P_phys [(Mpc/h)^3]. get_Pk_interpolator of Cobaya returns
        # an interpolator of P(z, k) in 1/Mpc and Mpc^3, valid from
        # extrap_kmin to extrap_kmax. Beyond the k that the provider
        # computed, at both ends, it continues ln P about linearly in ln k, a
        # power law: its cubic spline passes through two extra points on the
        # line of the two outer computed points. Its method P(z, k) gives
        # [nk] for one z, and [len(z), len(k)] for an array of z.
        physical_k = little_h * self._power_k
        extrap_kmin = float(physical_k[0])
        extrap_kmax = max(
            float(self.kmax_boltzmann),
            EXTRAP_KMAX_MARGIN * float(physical_k[-1]),
        )
        if not extrap_kmin <= self.growth_k <= extrap_kmax:
            raise ValueError(
                "growth_k must lie within the requested provider k range."
            )
        interpolator = self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=False,
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
        )
        h_cubed = little_h ** 3
        linear0 = (
            np.asarray(
                interpolator.P(z=0.0, k=physical_k),
                dtype=np.float64,
            )
            * h_cubed
        )
        if (
            linear0.shape != self._power_k.shape
            or not np.all(np.isfinite(linear0))
            or np.any(0.0 >= linear0)
        ):
            raise ValueError(
                "The provider must supply positive finite linear P(k, 0)."
            )

        # In the mode "evolving": P_lin [(Mpc/h)^3] [nz_bg, nk_pow].
        p_linear_zk = None
        if "evolving" == self.growth_mode:
            p_linear_zk = (
                np.asarray(
                    interpolator.P(z=self._background_z, k=physical_k),
                    dtype=np.float64,
                )
                * h_cubed
            )
            expected_shape = (self._background_z.size, self._power_k.size)
            if (
                expected_shape != p_linear_zk.shape
                or not np.all(np.isfinite(p_linear_zk))
                or np.any(0.0 >= p_linear_zk)
            ):
                raise ValueError(
                    "The provider must supply positive finite linear P(z, k)."
                )

        # --- 3. OMEGA_M(z) ON THE BACKGROUND REDSHIFTS ---
        # EMUL2: hubble[0] is H(z = 0), because the background redshifts
        # start at 0 (initialize). omegab and mnu are checked, not used.
        if 2 == self.use_emulator:
            omega_m = self.provider.get_param("omegam")
            omega_b0 = self.provider.get_param("omegab")
            mnu = self.provider.get_param("mnu")
            if not _is_finite_real(omega_m) or 0.0 >= omega_m:
                raise ValueError("The provider must supply positive omegam.")
            if not _is_finite_real(omega_b0) or 0.0 > omega_b0:
                raise ValueError(
                    "The provider must supply nonnegative omegab."
                )
            if not _is_finite_real(mnu) or 0.0 > mnu:
                raise ValueError("The provider must supply nonnegative mnu.")
            matter = (
                float(omega_m)
                * (1.0 + self._omega_z) ** 3
                * (hubble[0] / hubble) ** 2
            )
        else:
            omega_b = np.asarray(
                self.provider.get_Omega_b(z=self._omega_z),
                dtype=np.float64,
            )
            omega_cdm = np.asarray(
                self.provider.get_Omega_cdm(z=self._omega_z),
                dtype=np.float64,
            )
            omega_nu = np.asarray(
                self.provider.get_Omega_nu_massive(z=self._omega_z),
                dtype=np.float64,
            )
            for name, fraction in (
                ("baryons", omega_b),
                ("CDM", omega_cdm),
                ("massive neutrinos", omega_nu),
            ):
                if (
                    fraction.shape != self._omega_z.shape
                    or np.any(~np.isfinite(fraction))
                    or np.any(0.0 > fraction)
                ):
                    raise ValueError(f"Invalid provider {name} fractions.")
            matter = omega_b + omega_cdm + omega_nu

        # --- 4. THE GROWTH FACTOR ---
        # D(z) = sqrt(P(z, k_g)/P(0, k_g)) at k_g = growth_k [1/Mpc], from
        # power [nz_bg, 1]. Row 0 is z = 0, so D(0) = 1.
        power = np.asarray(
            interpolator.P(
                z=self._background_z,
                k=np.array([self.growth_k]),
            ),
            dtype=np.float64,
        )
        if (
            power.shape != (self._background_z.size, 1)
            or not np.all(np.isfinite(power))
            or np.any(0.0 >= power)
        ):
            raise ValueError(
                "The provider must supply positive finite growth power."
            )
        growth = np.sqrt(power[:, 0] / power[0, 0])

        # --- 5. THE TABLE OF ln B_tree, AND THE PRODUCTS ---
        # The inputs of the producer, in h-units (TreeBispectrumProducer.
        # prepare lists them). growth serves only the mode "factorized".
        tables = {
            "k": self._power_k,
            "p_linear0": linear0,
            "z": self._background_z,
            "growth": growth,
            "omega_m_redshift": self._omega_z,
            "omega_m_z": matter,
        }
        baseline = self._producer.prepare(
            tables=tables,
            p_linear_zk=p_linear_zk,
            native_input_hash=self.native_input_hash,
        )

        # dict() copies the outer dictionary and the metadata, so the two
        # entries added here stay out of the cache of the producer. The
        # copies are shallow: the entry native, its arrays and the
        # background arrays are those of the cache, and a consumer must not
        # change them.
        baseline = dict(baseline)
        baseline["metadata"] = dict(baseline["metadata"])
        baseline["metadata"]["use_emulator"] = int(self.use_emulator)
        baseline["metadata"]["growth_k"] = float(self.growth_k)
        state["matter_bispectrum"] = baseline
        state["matter_bispectrum_background"] = {
            "z": baseline["background_z"],
            "omega_m_z": baseline["background_omega_m_z"],
        }
        return True

    def get_matter_bispectrum(self) -> dict:
        """Return the product matter_bispectrum of the current state.

        Cobaya calls this method for provider.get_matter_bispectrum() of a
        likelihood. The result is the dictionary of the state itself, not a
        copy. Its entry native and the arrays are shared with the cache of
        the producer, so a caller must not change them.

        Returns:
          the dictionary with the entries native, metadata, background_z
          and background_omega_m_z (README, section Products and
          CosmoLike 3PCF handoff).
        """
        return self.current_state["matter_bispectrum"]

    def get_matter_bispectrum_background(self) -> dict:
        """Return the product matter_bispectrum_background of the state.

        Cobaya calls this method for
        provider.get_matter_bispectrum_background() of a likelihood. The
        result is a new dictionary, but its two arrays are those of the
        state and of the cache of the producer, not copies.

        Returns:
          dictionary {"z": background redshifts [nz_bg], "omega_m_z":
          Omega_m(z) [nz_bg]}.
        """
        return dict(self.current_state["matter_bispectrum_background"])
