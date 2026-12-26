"""Optional Cobaya Theory adapter for the tree-level matter bispectrum.

The class ``cudeft_bispectrum`` is a Cobaya ``Theory`` modeled directly after
CosmoLike Core's ``bihalofit`` Theory block. At each cosmology it computes the
gravity-only tree-level matter bispectrum ``B_tree(k1, k2, k3; z)`` on the
uniform 4D triangle grid ``(z, ln r, ln u, v)`` and provides it to downstream
likelihoods as ``matter_bispectrum``, together with the matching background
density fraction as ``matter_bispectrum_background``.

The calculation itself is owned by ``TreeBispectrumProducer`` (``model.py``);
this adapter collects provider quantities and converts h-units exactly once at
the boundary (``k_physical = h * k``, ``P_h = h^3 * P_physical``).

Two provider routes fill ``Omega_m(z)`` for ``matter_bispectrum_background``:
  - ``use_emulator = 0`` (CAMB): sums the provider's ``Omega_b(z)``,
    ``Omega_cdm(z)`` and ``Omega_nu_massive(z)`` on ``background_z``.
  - ``use_emulator = 2`` (EMUL2, no CAMB): reads ``H0``, ``omegam``,
    ``omegab``, ``mnu`` and ``H(z)``, setting
    ``Omega_m(z) = omegam * (1 + z)^3 * (H(0) / H(z))^2``.

The linear growth factor sent to ``TreeBispectrumProducer`` in ``"factorized"``
mode is ``D(z) = sqrt(P_lin(z, growth_k) / P_lin(0, growth_k))`` with
``D(0) = 1``, matching the convention used by CosmoLike's 3PCF likelihoods.

Import note: this module uses only ``from .model import ...`` (no parent
relative imports) so it loads cleanly when symlinked directly under
``cobaya/cobaya/theories/cudeft_bispectrum``.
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

DEFAULT_BACKGROUND_NZ = 125       # default background redshift node count
DEFAULT_POWER_NK = 256            # default logarithmic k sample count
DEFAULT_POWER_LOG10K_MIN = -5.0   # smallest log10(k / (h/Mpc)) of power_k
DEFAULT_POWER_LOG10K_MAX = 3.0    # largest log10(k / (h/Mpc)) of power_k
DEFAULT_KMAX_BOLTZMANN = 5.0      # provider transfer k_max [1/Mpc]
DEFAULT_GROWTH_K = 0.05           # wavenumber [1/Mpc] for D(z)
EXTRAP_KMAX_MARGIN = 1.01         # margin above largest physical k [1/Mpc]
HUBBLE_H_UNIT = 100.0             # H0 [km/s/Mpc] = 100 * h


class cudeft_bispectrum(Theory):
    """Cobaya Theory providing the tree-level matter bispectrum via cudeft.

    Each class attribute below is a Cobaya YAML option under
    ``theory: cudeft_bispectrum``. The four baseline axes default to the
    uniform ``(49, 193, 97, 33)`` grid of CosmoLike Core's ``bihalofit`` block:
    ``z`` on ``[0.0, 3.1]``, ``ln(r)`` on ``[-18.0, 12.0]``, ``ln(u)`` on
    ``[-24.0, 0.0]``, and ``v`` on ``[0.0, 1.0]``.
    """

    baseline_z = None
    baseline_logk = None
    baseline_logu = None
    baseline_v = None
    baseline_nz = DEFAULT_BASELINE_NZ
    baseline_nk = DEFAULT_BASELINE_NK
    baseline_nu = DEFAULT_BASELINE_NU
    baseline_nv = DEFAULT_BASELINE_NV
    baseline_zmax = DEFAULT_BASELINE_ZMAX
    baseline_logk_min = DEFAULT_BASELINE_LOGK_MIN
    baseline_logk_max = DEFAULT_BASELINE_LOGK_MAX
    baseline_logu_min = DEFAULT_BASELINE_LOGU_MIN
    background_nz = DEFAULT_BACKGROUND_NZ
    power_nk = DEFAULT_POWER_NK
    background_z = None
    power_k = None
    baseline_boost = 1
    baseline_domain = "error"
    block_size = DEFAULT_BLOCK_SIZE
    lambda_cutoff = DEFAULT_LAMBDA_CUTOFF
    # "factorized": scale z = 0 ln B_tree by 4 ln D(z).
    # "evolving": evaluate ln B_tree slice by slice from P_lin(z, k).
    growth_mode = "factorized"
    # Skip a second pass over the 231 MiB table for output SHA-256 in MCMC
    # by default; set True when an exported hashed record is needed.
    native_input_hash = False
    kmax_boltzmann = DEFAULT_KMAX_BOLTZMANN
    # 0: CAMB provider fractions Omega_X(z);
    # 2: EMUL2 (no CAMB), Omega_m(z) from emulated H(z), omegam, omegab, mnu.
    use_emulator = 0
    # Wavenumber [1/Mpc] of D(z) = sqrt(P(z, k) / P(0, k)), matching
    # bihalofit and CosmoLike's 3PCF likelihoods.
    growth_k = DEFAULT_GROWTH_K

    def initialize(self) -> None:
        """Validate options and construct the 4D grid and producer.

        Raises:
          ValueError for invalid options, coordinate grids or bounds.
        """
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
        """Declare cosmology dependencies for Cobaya's dependency graph.

        Returns:
          dictionary of Cobaya provider requirements for either CAMB
          (use_emulator = 0) or EMUL2 (use_emulator = 2).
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
        """Name the baseline and background products supplied to consumers.

        Returns:
          list of Cobaya product names.
        """
        return ["matter_bispectrum", "matter_bispectrum_background"]

    def calculate(
        self,
        state: dict,              # Cobaya state receiving computed products
        want_derived: bool = True,# Cobaya derived-parameter flag (unused)
        **params_values_dict,     # sampled parameters (supplied via provider)
    ) -> bool:
        """Evaluate the tree-level bispectrum table from one provider state.

        Steps: read H0 (and H(z) in EMUL2 mode), convert linear P(k, z) from
        1/Mpc and Mpc^3 into h/Mpc and (Mpc/h)^3 once at the boundary, form
        Omega_m(z) and the growth factor D(z) = sqrt(P(z, k) / P(0, k)), and
        call ``TreeBispectrumProducer.prepare``.

        Arguments:
          state              = Cobaya state dict updated with
                               ``matter_bispectrum`` and
                               ``matter_bispectrum_background``.
          want_derived       = Cobaya flag; this theory defines no derived
                               parameters.
          params_values_dict = sampled parameters; unused because all inputs
                               come from the Cobaya provider.

        Returns:
          True on success.

        Raises:
          ValueError when any provider product is missing, non-finite,
          non-positive or has an unexpected shape.
        """
        # Step 1: H0 (and H(z) on background_z for EMUL2), in km/s/Mpc.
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

        # Step 2: linear total-matter power, converting units once at this
        # boundary: k_phys = h * k_h [1/Mpc], P_h = h^3 * P_phys [(Mpc/h)^3].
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

        # Step 3: matter density fraction Omega_m(z) for the background record.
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

        # Step 4: linear growth factor D(z) = sqrt(P(z, k) / P(0, k)) at
        # k = growth_k, matching bihalofit and the 3PCF likelihoods.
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

        # Step 5: prepare the 4D ln B_tree table (reused on cache hits).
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

        # Copy the outer dictionary and metadata before adding adapter fields
        # so the producer's cached entry stays unmodified.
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
        """Return the active state's baseline bispectrum dictionary."""
        return self.current_state["matter_bispectrum"]

    def get_matter_bispectrum_background(self) -> dict:
        """Return a shallow copy of the active state's background arrays."""
        return dict(self.current_state["matter_bispectrum_background"])
