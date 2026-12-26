"""The matter power spectrum and the growth factor D(z), computed with CAMB.

What this example shows
-----------------------
Every calculation of cudeft starts from the linear power spectrum of matter,
P_lin(k). This file computes it with CAMB for one cosmological model, at
several redshifts, and matter_power.py imports its function matter_spectra.
Run on its own, the file draws the linear and the nonlinear spectrum at
redshift 0.

The words and symbols of this file:
  delta(x) = density contrast of matter, rho(x)/rho_mean - 1, where rho(x)
             is the density at the position x and rho_mean its average.
  k        = wavenumber of a Fourier mode of delta, 2 pi over its
             wavelength, in h/Mpc.
  h        = H0/(100 km/s/Mpc), the expansion rate today H0 in units of
             100 km/s/Mpc. Distances in Mpc/h do not depend on the value of
             H0.
  P(k)     = power spectrum, the variance of the Fourier modes of delta:
             <delta(k) delta(k')> = (2 pi)^3 delta_D(k + k') P(k), with the
             Dirac delta function delta_D. Its unit is a volume, (Mpc/h)^3.
  P_lin(k) = the power spectrum of the linearized equations of motion. It
             is accurate while delta is small: at small k, or at early
             times.
  z        = redshift, z = 1/a - 1, where a is the size of the universe
             relative to today. A larger z is an earlier time.
  D(z)     = linear growth factor: a linear mode at the redshift z is D(z)
             times the same mode today, so P_lin(k, z) = D(z)^2 P_lin(k, 0)
             and D(0) = 1.
  Omega_X  = density of the component X today in units of the critical
             density 3 H0^2/(8 pi G), the density of a flat universe.

CAMB (arXiv:astro-ph/9911177) is a Boltzmann code: a program that follows the
photons, neutrinos, baryons and cold dark matter with their linearized
equations from the early universe to the redshifts asked for. It also
contains HMCode2020 (arXiv:2009.01858), a model of the nonlinear spectrum
that was adjusted to simulations. cudeft uses only the linear spectrum.
matter_power.py compares the loops with HMCode2020.

How to read this example
------------------------
matter_spectra works in three steps, marked in the code:
  1. DENSITIES. CAMB takes the physical densities omega = Omega h^2. The
     neutrinos are subtracted from the cold dark matter, so that baryons,
     cold dark matter and neutrinos add up to Omega_m.
  2. SETTINGS OF CAMB. The cosmological model, the neutrinos, the accuracy
     and the nonlinear model are written out, also where a value equals
     CAMB's default. A default can change from one CAMB release to the next,
     and the spectrum would then change without any change of this file.
  3. SPECTRA AND GROWTH FACTOR D(z) ON THE GRID. CAMB's spectra are read on
     1200 wavenumbers evenly spaced in ln k, the kind of table that cudeft
     requires, and D(z) follows from the linear spectrum at one wavenumber.
The block under `if __name__ == "__main__":` runs only when the file is
started as a program, not when another example imports it. It draws the
figure.

The grid of wavenumbers
-----------------------
cudeft requires a table evenly spaced in ln k. It then finds the row of a
momentum q from ln q with one multiplication, without a search
(source/README.md, section The linear spectrum as a table). The range from
1e-4 to 10 h/Mpc covers:
  - the wavenumbers k of the results;
  - the smallest loop momentum of cudeft, 1e-4 h/Mpc;
  - the loop momenta up to the cutoff, 10 h/Mpc in matter_power.py.
Momenta beyond the last row, such as k - q for a loop momentum q near the
cutoff, see ln P_lin continued as a straight line in ln k, a power law.
1200 rows give about 104 rows per unit of ln k (1199 intervals over
ln(10/1e-4) = 11.5). Each wiggle of the baryon acoustic oscillations then
spans many rows.

The figure
----------
camb_spectrum.png shows P(k) at redshift 0, both axes logarithmic.
  - linear (solid blue): P_lin(k) of all matter. It rises at small k and
    falls at large k. The maximum lies at the wavenumber of the horizon at
    the time when matter and radiation had the same density. The small
    wiggles near k = 0.1 h/Mpc are the baryon acoustic oscillations, sound
    waves of the early plasma of photons and baryons.
  - nonlinear (dashed orange): HMCode2020. It agrees with P_lin at small k
    and lies above it at large k, where matter has collapsed into halos.

How to run
----------
Install cudeft with the extra "examples" (CAMB, matplotlib and SciPy),
from the root of the repository:

    python -m pip install ".[examples]"

Then run, in this folder (python/examples),

    python camb_spectrum.py

which writes camb_spectrum.png into the folder where it starts.
"""

import camb
import numpy as np


def matter_spectra(
    redshifts=(0.0, 0.5, 1.0, 2.0),  # one redshift or several, z >= 0
    omegam=0.3,    # total matter density today, in units of the critical one
    omegab=0.048,  # baryon density today, same units
    H0=67.0,       # expansion rate today [km/s/Mpc]
    ns=0.97,       # primordial scalar spectral index
    As_1e9=2.1,    # 10^9 * A_s at k_pivot = 0.05 / Mpc
    mnu=0.06,      # sum of neutrino masses [eV]
    kmin=1.0e-4,   # minimum wavenumber of the linear grid [h/Mpc]
    kmax=10.0,     # maximum wavenumber of the linear grid [h/Mpc]
    nk_grid=1200,  # number of evenly spaced ln(k) rows
    k_growth=5.0e-3,  # wavenumber of D(z) [h/Mpc]
    accuracy_boost=1.5,  # accuracy of CAMB, such as its time steps
    k_per_logint=50,     # samples in k of the transfer functions per ln k
):
    """Compute P_lin(k, z), HMCode2020 P(k, z) and D(z) in one run of CAMB.

    The model is a flat universe with a cosmological constant, cold dark
    matter, baryons and massive neutrinos. CAMB runs once for all redshifts,
    and its spectra are read on the grid that cudeft needs. The module
    docstring explains the grid.

    The growth factor is D(z) = sqrt(P_lin(k_growth, z)/P_lin(k_growth, 0)).
    Massive neutrinos make the growth depend a little on k, so D(z) belongs
    to k_growth. CAMB computes the redshift 0 in any case, for D(0) = 1.

    Arguments:
      redshifts = one redshift z or a sequence of them, z >= 0.
      omegam    = Omega_m, density today of all matter: cold dark matter,
                  baryons and massive neutrinos, in units of the critical
                  density.
      omegab    = Omega_b, density today of the baryons, same units.
      H0        = expansion rate today, in km/s/Mpc.
      ns        = spectral index n_s. The primordial spectrum of the
                  curvature perturbations is A_s (k/k_pivot)^(n_s - 1), with
                  CAMB's pivot wavenumber k_pivot = 0.05/Mpc.
      As_1e9    = 10^9 A_s, the amplitude of the primordial spectrum at
                  k_pivot.
      mnu       = sum of the neutrino masses, in eV.
      kmin      = first wavenumber of the grid [h/Mpc].
      kmax      = last wavenumber of the grid [h/Mpc].
      nk_grid   = number of rows of the grid, evenly spaced in ln k.
      k_growth  = wavenumber at which D(z) is measured [h/Mpc].
      accuracy_boost = CAMB's AccuracyBoost, see step 2 below.
      k_per_logint   = CAMB's k_per_logint, see step 2 below. The defaults of
                       both are the choice of tests/settings/mcmc_settings.py:
                       the error of CAMB changes P(k) with its loops by less
                       than 0.1%.

    Returns:
      dictionary with the entries
        k         = wavenumbers from kmin to kmax [h/Mpc], evenly spaced in
                    ln k [nk_grid].
        redshifts = the requested redshifts, a float64 array [nz].
        D         = the growth factor D(z) of each requested redshift [nz].
        linear_z0 = P_lin(k, 0) of all matter [(Mpc/h)^3] [nk_grid].
        linear    = P_lin(k, z) of all matter [(Mpc/h)^3] [nz, nk_grid].
        linear_cb = P_lin(k, z) of cold dark matter and baryons only
                    [(Mpc/h)^3] [nz, nk_grid].
        nonlinear = the nonlinear spectrum of all matter from HMCode2020
                    [(Mpc/h)^3] [nz, nk_grid].
      With a single number as redshifts, D is a float, linear, linear_cb
      and nonlinear have the shape [nk_grid], and redshifts has the shape
      [1].

    Raises:
      the exceptions of CAMB (camb.CAMBError and the classes derived from
      it) for parameters that CAMB refuses.
    """
    # The requested redshifts as an array, and the list for CAMB: the same
    # redshifts and z = 0, which D(z) needs, each once (a set keeps one copy
    # of each number). The list is in decreasing order, the order in which
    # CAMB stores its redshifts. np.ndim of a single number is 0.
    is_scalar = np.ndim(redshifts) == 0
    z_req = np.atleast_1d(np.asarray(redshifts, dtype=np.float64))
    z_camb = sorted(set(float(z) for z in z_req) | {0.0}, reverse=True)

    # --- 1. DENSITIES ---
    # CAMB takes the physical densities omega = Omega h^2: ombh2 for the
    # baryons and omch2 for the cold dark matter. It derives the density of
    # the neutrinos from their mass.
    #
    # N_eff = 3.046 is the effective number of neutrino species. It is a
    # little above 3, because the neutrinos took a small part of the energy
    # when the electrons and positrons annihilated.
    #
    # Neutrinos with mass are matter today. Their physical density is
    # mnu/(94.07 eV) at the temperature (4/11)^(1/3) T_CMB that they would
    # have without that heating. The factor (N_eff/3)^(3/4) adds the larger
    # number density of N_eff species; CAMB uses the same rule.
    #
    # The cold dark matter gets the rest of Omega_m. CAMB uses its own value
    # of the constant 94.07 eV, so the total matter density of the run
    # differs from omegam only in the last digits.
    h = H0 / 100.0
    N_eff = 3.046
    neutrino_density = mnu * (N_eff / 3.0) ** 0.75 / 94.0708
    baryon_density = omegab * h**2
    cold_matter_density = (omegam - omegab) * h**2 - neutrino_density

    # --- 2. SETTINGS OF CAMB ---
    # camb.set_params fills one object of the class CAMBparams with every
    # setting given by name. The settings that are not given keep CAMB's
    # defaults. Among them is the helium fraction, which CAMB computes from
    # the baryon density with its table of big-bang nucleosynthesis.
    #
    # The settings, in their order below:
    #   - H0 and the physical densities of step 1;
    #   - the neutrinos. num_massive_neutrinos=1 gives the whole mass mnu to
    #     one species, and "degenerate" keeps that one mass. nnu = N_eff is
    #     the number of species, and standard_neutrino_neff = N_eff says
    #     that all of them are standard neutrinos, with no extra radiation;
    #   - a flat universe (omk is Omega_k, the curvature), and TCMB = 2.7255
    #     K, the temperature of the microwave background today
    #     (arXiv:0911.1955), which fixes the density of the photons;
    #   - tau, the optical depth to reionization. It matters for the spectra
    #     of the microwave background, which this run does not compute;
    #   - the primordial spectrum A_s (k/k_pivot)^(n_s - 1);
    #   - "mead2020", the name of HMCode2020 in CAMB, without the feedback
    #     of baryons;
    #   - accuracy: AccuracyBoost raises the accuracy of CAMB, for example
    #     the density of its time steps, and lAccuracyBoost the number of
    #     multipoles that CAMB keeps for the photons and the neutrinos. The
    #     value 1 is CAMB's standard accuracy. A small error of P_lin(k) grows
    #     in the loops, which contain products of two and three spectra, so
    #     AccuracyBoost is higher here. The samples in k do not depend on it:
    #     with k_per_logint above 0, CAMB takes exactly k_per_logint samples
    #     per unit of ln k (see the matter power spectrum below);
    #   - WantCls=False: no angular spectra of the microwave background.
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
        AccuracyBoost=accuracy_boost,
        lAccuracyBoost=1.0,
        WantCls=False,
    )
    # A cosmological constant: the equation of state w(a) = w + wa (1 - a)
    # of the dark energy is -1 at all times. "ppf" (parametrized
    # post-Friedmann, arXiv:0808.3125) is CAMB's model of the perturbations
    # of the dark energy. A cosmological constant has none, so the choice
    # matters only for other values of w and wa.
    settings.set_dark_energy(w=-1.0, wa=0.0, dark_energy_model="ppf")
    # The matter power spectrum:
    #   - redshifts = the list z_camb above;
    #   - kmax = the largest wavenumber of CAMB's calculation, in 1/Mpc (not
    #     h/Mpc): kmax*h converts the last row of the grid, and the factor
    #     1.1 adds a margin. It is at least 10/Mpc, which is 14.9 h/Mpc for
    #     the default h = 0.67;
    #   - k_per_logint samples in k per unit of ln k, evenly spaced. The
    #     baryon acoustic oscillations have a period of about 0.06 h/Mpc in
    #     k, which is only 0.24 in ln k at 0.25 h/Mpc. With 10 samples per
    #     unit, 2 or 3 fall in one period there, and the spline between them
    #     (a smooth curve of polynomial pieces) misses the wiggles. The
    #     value 0 is CAMB's own choice, an irregular and sparser sampling;
    #   - silent = True turns off CAMB's messages about these settings.
    settings.set_matter_power(
        redshifts=z_camb,
        kmax=max(10.0, kmax * h * 1.1),
        k_per_logint=k_per_logint,
        silent=True,
    )
    # NonLinear_both applies the nonlinear model to the matter spectrum and
    # to the lensing of the microwave background. Only the first one is
    # used here. The linear spectra stay available.
    settings.NonLinear = camb.model.NonLinear_both
    # The calculation itself. CAMB evolves every Fourier mode from the early
    # universe to each requested redshift.
    results = camb.get_results(settings)

    # --- 3. SPECTRA AND GROWTH FACTOR D(z) ON THE GRID ---
    # np.geomspace gives numbers with a constant ratio between neighbors, so
    # the nk_grid wavenumbers are evenly spaced in ln k.
    k = np.geomspace(kmin, kmax, nk_grid)
    spectra = {"k": k, "redshifts": z_req}  # the result, filled below

    # CAMB names a spectrum by the two fields it correlates:
    #   - delta_tot = the density contrast of all matter, including the
    #     massive neutrinos;
    #   - delta_nonu = the density contrast of cold dark matter and baryons,
    #     without the neutrinos.
    # var1 = var2 asks for the spectrum of one field with itself. Each entry
    # is (name, CAMB's name of the kind of matter, nonlinear).
    choices = (
        ("linear", "delta_tot", False),
        ("linear_cb", "delta_nonu", False),
        ("nonlinear", "delta_tot", True),
    )
    lin_interp = None  # the interpolator of "linear", set in the loop
    for name, matter, nonlinear in choices:
        # The interpolator is a spline of ln P in ln k and in z through
        # CAMB's samples. It is defined only between CAMB's first and last
        # wavenumber, which enclose the grid. interpolator.P(z, k) returns P
        # at the array k, in (Mpc/h)^3 for k in h/Mpc (hubble_units, k_hunit).
        interpolator = results.get_matter_power_interpolator(
            var1=matter,
            var2=matter,
            nonlinear=nonlinear,
            hubble_units=True,
            k_hunit=True,
        )
        # The linear spectrum of all matter is kept for D(z), and gives the
        # spectrum at z = 0 that the loops take.
        if name == "linear":
            lin_interp = interpolator
            spectra["linear_z0"] = interpolator.P(0.0, k)
        # One row for each requested redshift: [nz, nk_grid].
        arr = np.array([interpolator.P(float(z), k) for z in z_req], dtype=np.float64)
        spectra[name] = arr[0] if is_scalar else arr

    # Linear growth factor D(z) = sqrt(P_lin(k_growth, z) / P_lin(k_growth, 0))
    P0_ref = float(lin_interp.P(0.0, k_growth))  # P_lin(k_growth, 0)
    D = np.array(
        [np.sqrt(float(lin_interp.P(float(z), k_growth)) / P0_ref) for z in z_req],
        dtype=np.float64,
    )
    spectra["D"] = float(D[0]) if is_scalar else D
    return spectra


# The figure: linear and nonlinear P(k) of all matter at redshift 0
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # A single redshift, so every spectrum has the shape [1200].
    spectra = matter_spectra(redshifts=0.0)

    # STIX fonts for the text and the formulas of the labels. The two
    # curves differ in color, width and style, so they stay apart also in
    # gray print and for readers with color blindness.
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
