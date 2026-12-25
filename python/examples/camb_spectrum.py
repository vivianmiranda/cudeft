"""The linear and nonlinear matter power spectrum and growth factor D(z) via CAMB.

Mirrors bias_2L/python/examples/camb_spectrum.py (same flat LCDM + massive
neutrino setup, HMCode2020 nonlinear reference, and 1200-row uniformly
ln(k)-spaced grid from 1e-4 to 10 h/Mpc).

How to run
----------
Install cudeft with the extra "examples" (CAMB and matplotlib):

    python -m pip install ".[examples]"

Then run:

    python camb_spectrum.py

to generate camb_spectrum.png, or import matter_spectra from matter_power.py.
"""

import camb
import numpy as np


def matter_spectra(
    redshifts=(0.0, 0.5, 1.0, 2.0),  # redshift(s) of the spectra (0.0 included for D(z))
    omegam=0.3,    # total matter density today
    omegab=0.048,  # baryon density today
    H0=67.0,       # expansion rate today [km/s/Mpc]
    ns=0.97,       # primordial scalar spectral index
    As_1e9=2.1,    # 10^9 * A_s at k_pivot = 0.05 / Mpc
    mnu=0.06,      # sum of neutrino masses [eV]
    kmin=1.0e-4,   # minimum wavenumber of the linear grid [h/Mpc]
    kmax=10.0,     # maximum wavenumber of the linear grid [h/Mpc]
    nk_grid=1200,  # number of evenly spaced ln(k) rows
    k_growth=5.0e-3,  # reference linear wavenumber for D(z) = sqrt(P(k,z)/P(k,0)) [h/Mpc]
):
    """Compute linear P(k, z), HMCode2020 P(k, z), and growth factor D(z) in one CAMB call.

    Arguments:
      redshifts = scalar redshift or sequence of redshifts (z >= 0).
                  z = 0.0 is always computed internally to normalize D(0) = 1.

    Returns a dictionary with keys:
      k         = wavenumbers from kmin to kmax [h/Mpc], evenly spaced in ln(k) [nk_grid]
      redshifts = requested redshifts as a 1D float64 array [nz]
      D         = linear growth factor D(z) normalized to D(0) = 1 [nz]
      linear_z0 = P_lin(k, z=0) of total matter [(Mpc/h)^3] [nk_grid]
      linear    = P_lin(k, z) of total matter [(Mpc/h)^3] [nz, nk_grid] (or [nk_grid] if scalar)
      linear_cb = P_lin(k, z) of CDM + baryons [(Mpc/h)^3] [nz, nk_grid] (or [nk_grid] if scalar)
      nonlinear = HMCode2020 nonlinear P(k, z) [(Mpc/h)^3] [nz, nk_grid] (or [nk_grid] if scalar)
    """
    is_scalar = np.ndim(redshifts) == 0
    z_req = np.atleast_1d(np.asarray(redshifts, dtype=np.float64))
    # CAMB expects redshifts in descending order; ensure z = 0.0 is present for D(z).
    z_camb = sorted(set(float(z) for z in z_req) | {0.0}, reverse=True)

    # --- 1. DENSITIES ---
    h = H0 / 100.0
    N_eff = 3.046
    neutrino_density = mnu * (N_eff / 3.0) ** 0.75 / 94.0708
    baryon_density = omegab * h**2
    cold_matter_density = (omegam - omegab) * h**2 - neutrino_density

    # --- 2. SETTINGS OF CAMB ---
    settings = camb.set_params(
        H0=H0,
        ombh2=baryon_density,
        omch2=cold_matter_density,
        mnu=mnu,
        num_massive_neutrinos=1,
        nnu=N_eff,
        standard_neutrino_neff=N_eff,
        neutrino_hierarchy="degenerate",
        omk=0.0,
        TCMB=2.7255,
        tau=0.06,
        As=1.0e-9 * As_1e9,
        ns=ns,
        halofit_version="mead2020",
        AccuracyBoost=1.0,
        lAccuracyBoost=1.0,
        WantCls=False,
    )
    settings.set_dark_energy(w=-1.0, wa=0.0, dark_energy_model="ppf")
    settings.set_matter_power(
        redshifts=z_camb,
        kmax=max(10.0, kmax * h * 1.1),
        k_per_logint=50,
        silent=True,
    )
    settings.NonLinear = camb.model.NonLinear_both
    results = camb.get_results(settings)

    # --- 3. SPECTRA AND GROWTH FACTOR D(z) ON THE GRID ---
    k = np.geomspace(kmin, kmax, nk_grid)
    spectra = {"k": k, "redshifts": z_req}

    choices = (
        ("linear", "delta_tot", False),
        ("linear_cb", "delta_nonu", False),
        ("nonlinear", "delta_tot", True),
    )
    lin_interp = None
    for name, matter, nonlinear in choices:
        interpolator = results.get_matter_power_interpolator(
            var1=matter,
            var2=matter,
            nonlinear=nonlinear,
            hubble_units=True,
            k_hunit=True,
        )
        if name == "linear":
            lin_interp = interpolator
            spectra["linear_z0"] = interpolator.P(0.0, k)
        arr = np.array([interpolator.P(float(z), k) for z in z_req], dtype=np.float64)
        spectra[name] = arr[0] if is_scalar else arr

    # Linear growth factor D(z) = sqrt(P_lin(k_growth, z) / P_lin(k_growth, 0))
    P0_ref = float(lin_interp.P(0.0, k_growth))
    D = np.array(
        [np.sqrt(float(lin_interp.P(float(z), k_growth)) / P0_ref) for z in z_req],
        dtype=np.float64,
    )
    spectra["D"] = float(D[0]) if is_scalar else D
    return spectra


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    spectra = matter_spectra(redshifts=0.0)
    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.figure(figsize=(6.0, 4.2))
    plt.loglog(
        spectra["k"], spectra["linear"], color="#0072B2", linewidth=2.4, label="linear"
    )
    plt.loglog(
        spectra["k"],
        spectra["nonlinear"],
        color="#E69F00",
        linewidth=1.8,
        linestyle="--",
        label="nonlinear (HMCode2020)",
    )
    plt.xlabel(r"$k$ [$h$/Mpc]", fontsize=14)
    plt.ylabel(r"$P(k)$ [(Mpc/$h$)$^3$]", fontsize=14)
    plt.legend(frameon=False, fontsize=12)
    plt.savefig("camb_spectrum.png", dpi=150, bbox_inches="tight")
    print("The figure is in camb_spectrum.png")
