"""The survey, covariance, shear vector, scale cuts and Fisher tools of Roman.

How to read this module
-----------------------
The two scripts of this folder import the module:

  - fom_convergence_exercise.py tests, for several accuracy settings of
    CosmoLike and CAMB, that the numerical noise of the Fisher derivatives
    inflates the figure of merit by less than 0.5% (the prediction of
    eq86_fom_diagnostic);
  - roman_eft_pca.py fits the one- and two-loop EFT models to synthetic
    Roman data, as in arXiv:2603.13031 ("Towards the Two-Loop EFTofLSS in
    Galaxy Lensing Surveys"), and scans the scale cut k_UV.

The sections of the module, in order:

  1. The survey and the fiducial model: the constants, the tomographic
     pairs and the redshift distributions n(z) of the sources.
  2. The boost of EuclidEmulator2 and the baryon tables of cosmolike-core.
  3. The covariance of the data, and RomanShearEngine, which computes the
     shear vector of a given matter power spectrum.
  4. The UV-IR scale cuts.
  5. The finite differences of the Fisher matrix and the noise test of the
     figure of merit.

python/examples/roman_eft/README.md, "the README" below, explains the
method. Where a section of it explains a function, the docstring or the
comments name that section.

Terms
-----
  cosmic shear  = the distortion of the images of distant galaxies by the
                  matter along the line of sight (weak gravitational
                  lensing). The images are sheared: stretched along one
                  direction.
  xi_+, xi_-    = xi_plus and xi_minus, the shear correlation functions of
                  galaxy pairs at the angular separation theta. Relative
                  to the line between the two galaxies, the shear has a
                  tangential part gamma_t, which stretches the image
                  perpendicular to the line, and a cross part gamma_x, at
                  45 degrees to it. xi_+ = <gamma_t gamma_t> +
                  <gamma_x gamma_x> and xi_- = <gamma_t gamma_t> -
                  <gamma_x gamma_x>, averaged over the pairs. Both are
                  weighted sums of the angular spectra C_ell over the
                  multipoles ell (section "Roman Space Telescope and
                  cosmic shear" of arXiv:2603.13031).
  real space    = the correlation functions of the angle theta, not the
                  spectra C_ell of the multipole ell.
  Limber        = the Limber approximation: each multipole ell of C_ell
                  takes the single wavenumber k = (ell + 1/2)/chi at the
                  comoving distance chi, so C_ell is one integral of P_NL
                  along the line of sight, linear in P_NL.
  FKEM          = the non-Limber method of arXiv:1911.11947, which
                  CosmoLike uses for the shear below the multipole
                  lmax_nonlimber (225 in mcmc and fisher, 800 in post)
                  when adopt_limber_ss = 0.
  HMCode2020    = the halo-model fit of the nonlinear spectrum that CAMB
                  computes (halofit_version "mead2020", the default of
                  cosmolike-core).
  LCDM          = the model with a cosmological constant (w_0 = -1,
                  w_a = 0) and cold dark matter.
  TATT          = the tidal alignment and tidal torquing model of
                  intrinsic alignments, which adds one-loop terms to NLA
                  (amplitudes A2 and B_TA); the scripts keep them at 0.
  FAST-PT       = the code that computes the one-loop alignment terms of
                  TATT; ia_code=0 selects its C version.
  3x2pt         = the three two-point functions of a lensing survey: cosmic
                  shear, galaxy-galaxy lensing and galaxy clustering.
  native model  = the state of the compiled CosmoLike code inside
                  cosmolike-core (cl.raw, its extension module): the
                  survey, the cosmology, the nuisance parameters, the
                  accuracy controls and the cached tables. A process has
                  one; cl.initialize replaces it.
  source bin    = a tomographic bin: the galaxies of one range of
                  photometric redshift. Roman has eight. Each pair (i, j)
                  of bins with i <= j gives xi_+^{ij}(theta) and
                  xi_-^{ij}(theta).
  shear vector  = the 2 x 36 x 15 = 1080 values of xi_+ and xi_- of the
                  36 pairs, each averaged over one of the 15 angular bins
                  (RomanShearEngine).
  Sigma         = the 1080 x 1080 covariance of the shear vector.
  Fisher matrix = F = J^T Sigma^-1 J, with J the derivatives of the shear
                  vector with respect to the parameters. With the Gaussian
                  priors added, C = (F + F_prior)^-1 approximates the
                  covariance of the fitted parameters.
  figure of merit (FoM) = [det C_w]^(-1/2), with C_w the 2 x 2 block of C
                  of a pair of parameters. The area of the error ellipse
                  of the pair is proportional to [det C_w]^(1/2).
  scale cut     = the choice of the angular bins that a fit keeps.
  DMO           = dark matter only: a universe without baryonic feedback.

Units: wavenumbers k in h/Mpc, power spectra P in (Mpc/h)^3, angles in
arcminutes, survey area in deg^2, densities in arcmin^-2.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular


# ---------------------------------------------------------------------------
# 1. THE SURVEY AND THE FIDUCIAL MODEL
#
# The section "Roman Space Telescope and cosmic shear" of arXiv:2603.13031
# gives the eight source bins up to z = 4 and the 15 angular bins from 2.5
# to 250 arcmin. Its Table I (the fiducial parameters and priors) gives A_s,
# n_s, H_0, Omega_b, Omega_m and the nuisance parameters. The paper does not
# list the area, the shape noise, the galaxy density or the parameters of
# n(z); the constants hold the values of this code. The README section The
# survey and the parameters lists every value with its prior.
# ---------------------------------------------------------------------------

# CosmoLike measures lengths in units of the Hubble distance c/H0, so its
# wavenumbers are k[h/Mpc] times this number.
COVER_H0_MPCH = 2997.92458  # c / (100 km/s/Mpc) [Mpc/h]

# The fiducial cosmology. Table I of arXiv:2603.13031 gives A_s, n_s, H_0,
# Omega_b and Omega_m: the maximum a posteriori point (MAP, the point of
# highest posterior probability) of a prior from the first acoustic peak of
# the CMB. mnu = 0, w_0 = -1 and w_a = 0 are values of this code.
ROMAN_FIDUCIAL_COSMO = {
    "As_1e9": 2.08,  # 10^9 A_s, A_s the primordial scalar amplitude
    "omegam": 0.329,  # Omega_m, the matter density today / critical density
    "ns": 0.959,  # n_s, the scalar spectral index
    "H0": 66.2,  # the Hubble constant H_0 [km/s/Mpc]
    "omegab": 0.0504,  # Omega_b, the baryon density today / critical density
    "mnu": 0.0,  # the sum of the neutrino masses [eV]
    "w": -1.0,  # w_0, the equation of state of dark energy today
    "wa": 0.0,  # w_a, the slope in w(a) = w_0 + w_a (1 - a)
}

# The survey. The angular bins are evenly spaced in ln theta.
ROMAN_NSOURCE = 8  # number of source bins
ROMAN_NTHETA = 15  # number of angular bins
ROMAN_THETA_MIN_ARCMIN = 2.5  # lower edge of the first angular bin [arcmin]
ROMAN_THETA_MAX_ARCMIN = 250.0  # upper edge of the last angular bin [arcmin]
ROMAN_AREA_DEG2 = 2415.0  # survey area [deg^2]
ROMAN_SIGMA_E = 0.30  # shape noise, per shear component
ROMAN_SOURCE_DENSITY_ARCMIN2 = 41.3  # galaxies of all 8 bins [arcmin^-2]

# The nuisance parameters (Table I of arXiv:2603.13031).
#   - Intrinsic alignments (IA): the tidal field aligns the shapes of
#     galaxies, which mimics shear. The nonlinear alignment model (NLA)
#     gives them the amplitude a_1 [(1 + z)/(1 + z_0)]^eta_1, which
#     cosmolike-core multiplies by Omega_m C_1 rho_crit / D(z), the usual
#     normalization of linear alignments (C_1 rho_crit = 0.01389). The pivot
#     is z_0 = 0.62, so a_1 sets the amplitude at z_0. The paper writes the
#     power law (1 + z)^eta_1 and names no pivot.
#   - The photo-z shift Delta z_i moves the n(z) of source bin i.
#   - The shear calibration bias m_i multiplies xi^{ij} by (1 + m_i)(1 + m_j).
# The last two have Gaussian priors of mean 0; the constants give the widths.
ROMAN_FIDUCIAL_A1 = 0.6  # NLA amplitude a_1
ROMAN_FIDUCIAL_ETA1 = -1.5  # NLA exponent eta_1
ROMAN_SIGMA_DZ = 0.002  # prior width of each Delta z_i
ROMAN_SIGMA_M = 0.005  # prior width of each m_i

# The 11 hydrodynamical simulations whose tables of S = P_hydro/P_DMO
# cosmolike-core holds (fetch_baryon_ratios). roman_eft_pca.py sets the
# priors of the amplitudes of the principal components (PCs) of the
# counterterm deviations from all 11.
# BAHAMAS-1 and owls_AGN-1 also make the two contaminated data vectors
# (README, section The fit of each model to each data vector). Their
# feedback of active galactic nuclei (AGN) raises the temperature of the
# heated gas by Delta T_heat = 10^7.8 K and 10^8.0 K (the T_AGN of the
# paper).
BUILTIN_HYDRO_SIMS = (
    "TNG100-1",
    "HzAGN-1",
    "mb2-1",
    "illustris-1",
    "eagle-1",
    "owls_AGN-1",
    "owls_AGN-2",
    "owls_AGN-3",
    "BAHAMAS-1",
    "BAHAMAS-2",
    "BAHAMAS-3",
)

# The cuts k_UV at z = 0 of the scale cuts and of the chi^2 scan: 0.05,
# 0.10, ..., 0.70 h/Mpc, 14 values. The end 0.701 keeps 0.70 inside
# np.arange, and np.round to four decimals removes its rounding errors.
DEFAULT_K_UV_GRID = np.round(np.arange(0.05, 0.701, 0.05), 4)  # [h/Mpc]


def roman_pair_indices(nsource: int = ROMAN_NSOURCE):
    """Return the pairs (i, j) of source bins with i <= j, in data order.

    numpy.triu_indices lists the upper triangle of a square matrix, diagonal
    included, row by row. For 8 bins the order is (0,0), (0,1), ..., (0,7),
    (1,1), ..., (7,7): 36 pairs, the first bin runs slowest. The indices
    start at 0, so the pair (0, 0) is the pair (1, 1) of the README.

    Arguments:
      nsource = number of source bins.

    Returns:
      a tuple of two int arrays [npairs], npairs = nsource (nsource + 1)/2:
      the first and the second bin of each pair.
    """
    return np.triu_indices(int(nsource))


def build_roman_source_nz() -> np.ndarray:
    """Build the redshift distributions n(z) of the eight Roman source bins.

    smail_tomographic_nz of cosmolike-core computes them:
      - the parent density of the galaxies is proportional to
        z^2 exp[-(z/z0)^alpha], with z0 = 0.181 and alpha = 0.740;
      - the photometric redshift of a galaxy at true redshift z is Gaussian,
        with standard deviation 0.059 (1 + z);
      - the eight bins of photometric redshift hold equal numbers of
        galaxies, and each n_i(z) integrates to 1 over z.
    The table has 400 cells of width 0.01 on [0, 4]. Column 0 holds the cell
    centers z = 0.005, 0.015, ..., 3.995. CosmoLike reads them as sample
    points with zmid_convention=1 (nz_left_edges gives the other reading).

    Returns:
      float64 array [400, 9]: column 0 the redshifts, columns 1 to 8 the
      normalized n_i(z) of bins 1 to 8.

    Raises:
      ModuleNotFoundError without cosmolike-core.
    """
    import cosmolike_core as cl

    z_grid = np.arange(0.005, 4.0, 0.01, dtype=np.float64)
    return cl.analytic_nz.smail_tomographic_nz(
        z_grid=z_grid,
        z0=0.181,
        alpha=0.740,
        sigma_z0=0.059,
        n_equal_bins=ROMAN_NSOURCE,
    )


def nz_left_edges(nz_centers: np.ndarray) -> np.ndarray:
    """Copy an n(z) table and replace its cell centers by the left cell edges.

    CosmoLike reads the redshift column of an n(z) table in one of two ways,
    which init_photoz_conventions chooses:
      - zmid_convention=1: the column holds the sample points, here the
        cell centers;
      - zmid_convention=0: the column holds the left edge z of each cell,
        and CosmoLike puts the value of the row at z + dz/2.
    Both readings place the values at the same redshifts, so the copy does
    not move n(z); it changes only the format. RomanShearEngine uses the
    second reading, so it needs this copy. The function assumes evenly
    spaced cells, the first one starting at z = 0: the left edges are then
    0, dz, 2 dz, ... Example: the centers 0.005, 0.015, 0.025 (dz = 0.01)
    become 0, 0.01, 0.02.

    Arguments:
      nz_centers = n(z) table [nz, 1 + nbin]; column 0 holds evenly spaced
                   cell centers.

    Returns:
      a new float64 array [nz, 1 + nbin]: column 0 holds i dz for the rows
      i = 0, 1, ...; the other columns are copies.
    """
    out = np.array(nz_centers, dtype=np.float64, copy=True)
    dz = float(out[1, 0] - out[0, 0])
    out[:, 0] = np.arange(out.shape[0], dtype=np.float64) * dz
    return out


# ---------------------------------------------------------------------------
# 2. THE BOOST OF EUCLIDEMULATOR2 AND THE BARYON TABLES
# ---------------------------------------------------------------------------

def has_euclidemu2() -> bool:
    """Tell whether EuclidEmulator2 is installed with a usable boost API.

    Supports both Cocoa's euclidemu2 fork (get_boost2) and the upstream
    PyPI package (get_boost).

    Returns:
      True if euclidemu2 imports and exposes get_boost2 or get_boost,
      else False.
    """
    try:
        import euclidemu2 as ee2
    except ImportError:
        return False
    return bool(
        callable(getattr(ee2, "get_boost2", None))
        or callable(getattr(ee2, "get_boost", None))
    )


def compute_ee2_boost(
    cosmo: dict,          # cosmology: As_1e9, omegam, omegab, H0, ns, ...
    k_h: np.ndarray,      # wavenumbers [h/Mpc] [nk]
    z_grid: np.ndarray,   # redshifts [nz]
    emulator=None,        # optional ee2.PyEuclidEmulator to reuse
) -> np.ndarray:
    """Compute the nonlinear boost B = P_EE2/P_lin of EuclidEmulator2.

    EuclidEmulator2 (EE2) is a fit to N-body simulations of dark matter. It
    gives the boost B(k, z) = P_NL/P_lin, the ratio of the nonlinear matter
    spectrum of a universe without baryons to the linear one. The function
    asks EE2 for B at 512 wavenumbers, evenly spaced in log10 k from
    10^-2.0589 = 8.73e-3 to 10^0.973 = 9.40 h/Mpc, at every redshift below
    10. It interpolates ln B linearly in log10 k onto k_h. Outside this
    range:
      - below 8.73e-3 h/Mpc, B = 1 (ln B = 0): the linear regime;
      - above 9.40 h/Mpc, ln B continues the straight line of its last two
        samples in log10 k;
      - at z >= 10, B = 1.

    Both Cocoa's euclidemu2 fork (get_boost2 with a reusable PyEuclidEmulator)
    and the upstream PyPI euclidemu2 package (get_boost returning a dict or
    2D array) are supported.

    Arguments:
      cosmo    = cosmology dictionary with As_1e9 (10^9 A_s), omegam, omegab,
                 H0 [km/s/Mpc] and ns, and optionally mnu [eV], w and wa
                 (defaults 0, -1 and 0).
      k_h      = wavenumbers [h/Mpc] [nk], positive.
      z_grid   = redshifts [nz], 0 or larger.
      emulator = a euclidemu2.PyEuclidEmulator to reuse (used when get_boost2
                 is available), or None.

    Returns:
      float64 array [nz, nk] of the boost B, positive.

    Raises:
      ModuleNotFoundError without euclidemu2; AttributeError if the
      installed euclidemu2 provides neither get_boost2 nor get_boost; and
      ValueError from euclidemu2 for a cosmology outside its range (for
      example Omega_m outside [0.24, 0.40] or 10^9 A_s outside [1.7, 2.5]).
    """
    import euclidemu2 as ee2
    from scipy.interpolate import interp1d

    use_boost2 = callable(getattr(ee2, "get_boost2", None))
    use_boost1 = callable(getattr(ee2, "get_boost", None))
    if not use_boost2 and not use_boost1:
        raise AttributeError(
            "Installed euclidemu2 exposes neither get_boost2 nor get_boost."
        )
    if use_boost2 and emulator is None:
        emulator = ee2.PyEuclidEmulator()

    k = np.asarray(k_h, dtype=np.float64)
    z = np.asarray(z_grid, dtype=np.float64)
    # The cosmology in the names of EE2: A_s itself and h = H_0/100.
    params = {
        "Omm": float(cosmo["omegam"]),
        "As": float(cosmo["As_1e9"]) * 1.0e-9,
        "Omb": float(cosmo["omegab"]),
        "ns": float(cosmo["ns"]),
        "h": float(cosmo["H0"]) / 100.0,
        "mnu": float(cosmo.get("mnu", 0.0)),
        "w": float(cosmo.get("w", -1.0)),
        "wa": float(cosmo.get("wa", 0.0)),
    }
    # ln B [nz, nk] starts at 0 (B = 1), the value of the rows z >= 10.
    ln_boost = np.zeros((z.size, k.size), dtype=np.float64)
    below_10 = z < 10.0
    if np.any(below_10):
        z_sub = z[below_10]
        k_ee2_req = 10.0 ** np.linspace(-2.0589, 0.973, 512)
        if use_boost2:
            k_bt, bt_raw = ee2.get_boost2(
                params,
                z_sub,
                emulator,
                k_ee2_req,
            )
        else:
            k_bt, bt_raw = ee2.get_boost(
                params,
                z_sub,
                k_ee2_req,
            )
        k_bt_arr = np.asarray(k_bt, dtype=np.float64)
        if isinstance(bt_raw, dict):
            bt = np.vstack(
                [np.asarray(bt_raw[i], dtype=np.float64) for i in range(z_sub.size)]
            )
        else:
            bt = np.asarray(bt_raw, dtype=np.float64)
            if 1 == bt.ndim:
                bt = bt[None, :]
        interp_ln = interp1d(
            np.log10(k_bt_arr),
            np.log(bt),
            axis=1,
            kind="linear",
            fill_value="extrapolate",
            assume_sorted=True,
        )(np.log10(k))
        interp_ln[:, k < 8.73e-3] = 0.0
        ln_boost[below_10, :] = interp_ln
    return np.exp(ln_boost)


def fetch_baryon_ratios(
    sim_names: tuple[str, ...],   # scenario labels, e.g. BUILTIN_HYDRO_SIMS
    k_h: np.ndarray,              # wavenumbers [h/Mpc] [nk]
    z_grid: np.ndarray,           # redshifts [nz]
    allsims_hdf5: str | None = None,  # optional HDF5 library path
) -> dict[str, np.ndarray]:
    """Read the ratios S(k, z) = P_hydro/P_DMO of hydrodynamical simulations.

    A hydrodynamical simulation follows gas and stars besides dark matter.
    S is the ratio of its matter spectrum to that of the same universe with
    dark matter only: it shows how baryonic feedback changes the power.

    For each name, raw.init_baryons_contamination selects the table, and
    raw.baryon_ratio(k, a) reads it at the wavenumbers k and the scale
    factors a = 1/(1 + z). CosmoLike measures k in units of H0/c, so the
    function passes k_h times COVER_H0_MPCH. baryon_ratio returns [nk, nz];
    the function stores the transpose.

    Side effects: at the end, cl.initialize(n_threads=1) starts a new
    native model. It clears the baryon scenario, so later spectra are DMO
    again. It also clears the survey, the cosmology and the nuisance
    parameters, and sets the accuracy "mcmc" and one thread. Create a
    RomanShearEngine after this function, as main of roman_eft_pca.py does.

    Arguments:
      sim_names    = names of the simulations, such as BUILTIN_HYDRO_SIMS.
      k_h          = wavenumbers [h/Mpc] [nk].
      z_grid       = redshifts [nz].
      allsims_hdf5 = path of an HDF5 file with tables of S, read in place of
                     the tables of cosmolike-core, or None.

    Returns:
      dict {name: float64 array [nz, nk] of S}.

    Raises:
      ValueError from cosmolike-core for an unknown name or a bad file.
    """
    import cosmolike_core as cl

    k = np.asarray(k_h, dtype=np.float64)
    z = np.asarray(z_grid, dtype=np.float64)
    k_internal = k * COVER_H0_MPCH
    a_grid = 1.0 / (1.0 + z)

    raw = cl.raw
    ratios = {}
    # One iteration: select one simulation and read its table on the grid.
    for name in sim_names:
        if allsims_hdf5 is None:
            raw.init_baryons_contamination(name)
        else:
            raw.init_baryons_contamination(name, str(allsims_hdf5))
        # raw.baryon_ratio(k_vec, a_vec) returns shape (nk, na); transpose
        # to (nz, nk).
        mat = np.asarray(raw.baryon_ratio(k_internal, a_grid), dtype=np.float64)
        ratios[name] = np.ascontiguousarray(mat.T, dtype=np.float64)
    # A new native model: no baryon scenario, and no survey (docstring).
    cl.initialize(n_threads=1)
    return ratios


# ---------------------------------------------------------------------------
# 3. THE COVARIANCE AND THE SHEAR VECTOR
# ---------------------------------------------------------------------------

def compute_roman_shear_covariance(
    threads: int = 8,                      # number of CosmoLike threads
    cosmo: dict | None = None,             # cosmology; None: the fiducial
    nz_centers: np.ndarray | None = None,  # n(z) [400, 9]; None: built
    cache_path: str | Path | None = None,  # .npz cache, or None
) -> dict:
    """Compute the 1080 x 1080 covariance Sigma of the shear vector, or read it.

    compute_forecast of cosmolike-core computes three terms at the fiducial
    model:
      - Gaussian: the shape noise and the cosmic variance of the shear;
      - SSC, the super-sample covariance: the extra variance from density
        modes larger than the survey;
      - cNG, the connected non-Gaussian term: the coupling of modes inside
        the survey by nonlinear growth.
    The survey: 2415 deg^2, sigma_e = 0.30 per component, 41.3 galaxies per
    arcmin^2 shared equally by the 8 bins, and 15 angular bins evenly spaced
    in ln theta on [2.5, 250] arcmin. The covariance has no intrinsic
    alignments (a_1 = 0), unlike the model vectors of the fits.

    The cache. A SHA-256 fingerprint of the survey constants, cosmology and
    source n(z) is saved inside cache_path under key "cache_meta_sha256". If
    cache_path already exists, the function verifies that its fingerprint
    matches the requested configuration before loading; a missing or
    mismatched fingerprint raises ValueError rather than silently returning
    a stale covariance. Otherwise it computes the covariance and, with
    cache_path, writes it.

    Side effects: when it computes, it starts a new native model
    (cl.initialize) and leaves its own 3x2pt survey there (see Terms), with
    the IA model that compute_forecast installs, and it writes cache_path,
    creating its folder. A read of the cache leaves the native model as it
    was.

    Arguments:
      threads    = number of CosmoLike threads.
      cosmo      = cosmology dictionary, as ROMAN_FIDUCIAL_COSMO, or None
                   for it. The function sets mnu = 0 in a copy.
      nz_centers = n(z) table [400, 9] of build_roman_source_nz, or None to
                   build it.
      cache_path = path of the .npz cache, or None for no cache.

    Returns:
      dict of float64 arrays:
        covariance         [1080, 1080] = Gaussian + SSC + cNG;
        gaussian, ssc, cng [1080, 1080] = the three terms;
        theta_edges_arcmin [16]         = angular bin edges [arcmin];
        theta_arcmin       [15]         = area-weighted bin centers [arcmin];
        source_nz          [400, 9]     = the n(z) table;
        cache_meta_sha256  [scalar str] = configuration SHA-256 digest.
      Rows and columns follow the order of the shear vector
      (RomanShearEngine).

    Raises:
      ValueError if an existing cache file lacks a matching metadata digest.
      RuntimeError if the forecast does not give 1080 shear entries.
    """
    cdict = dict(ROMAN_FIDUCIAL_COSMO if cosmo is None else cosmo)
    cdict["mnu"] = 0.0
    nz = build_roman_source_nz() if nz_centers is None else np.ascontiguousarray(nz_centers, dtype=np.float64)

    meta_payload = {
        "cosmo": {k: float(v) for k, v in sorted(cdict.items())},
        "area_deg2": float(ROMAN_AREA_DEG2),
        "sigma_e": float(ROMAN_SIGMA_E),
        "source_density_arcmin2": float(ROMAN_SOURCE_DENSITY_ARCMIN2),
        "nsource": int(ROMAN_NSOURCE),
        "ntheta": int(ROMAN_NTHETA),
        "theta_min_arcmin": float(ROMAN_THETA_MIN_ARCMIN),
        "theta_max_arcmin": float(ROMAN_THETA_MAX_ARCMIN),
        "nz_shape": list(nz.shape),
        "nz_sha256": hashlib.sha256(nz.tobytes(order="C")).hexdigest(),
    }
    expected_sha = hashlib.sha256(
        json.dumps(meta_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    # The cache: verify metadata digest before accepting cached arrays.
    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path) as loaded:
            if "cache_meta_sha256" not in loaded.files:
                raise ValueError(
                    f"Covariance cache {cache_path} lacks configuration metadata "
                    "(cache_meta_sha256); remove it or choose a new --cov-cache path."
                )
            cached_sha = str(loaded["cache_meta_sha256"].item())
            if expected_sha != cached_sha:
                raise ValueError(
                    f"Covariance cache {cache_path} does not match the current "
                    f"cosmology/survey settings (cached {cached_sha[:12]} vs "
                    f"expected {expected_sha[:12]}); remove it or pass a new "
                    "--cov-cache path."
                )
            return {k: loaded[k] for k in loaded.files}

    import cosmolike_core as cl
    from cosmolike_notebook_utils.covariance.forecast import compute_forecast

    # np.geomspace gives the 16 edges of the angular bins, evenly spaced in ln theta.
    theta_edges = np.geomspace(
        ROMAN_THETA_MIN_ARCMIN,
        ROMAN_THETA_MAX_ARCMIN,
        ROMAN_NTHETA + 1,
    )
    # compute_forecast computes all of 3x2pt (shear, galaxy-galaxy lensing
    # and galaxy clustering), so it needs a lens sample. The lens bins take
    # the source n(z), with the placeholder linear biases bias_dummy, and
    # the galaxy-galaxy lensing rows leave out the (lens, source) pairs of
    # excluded, with indices from 0. Only the shear rows are kept below, and
    # the shear has no galaxy bias.
    bias_dummy = np.array([1.18, 1.40, 1.55, 1.71, 1.90, 2.15, 2.52, 2.44])
    excluded = [(6, 0), (7, 0), (7, 1)]

    # The numerical controls of the covariance. nonlimber_accuracyboost=2
    # doubles the density of the non-Limber distance grid. That grid and
    # nonlimber=True below serve only the galaxy-galaxy and galaxy-shear
    # spectra of the Gaussian term; the shear block kept here stays Limber.
    accuracy = cl.covariance.covariance_accuracy(nonlimber_accuracyboost=2)

    # The native model: the survey, the probes of 3x2pt, the nonlinear
    # spectrum, the n(z) read as sample points (zmid_convention=1) and
    # interpolated linearly (interpolation_type=1), NLA intrinsic alignments
    # with one power law in (1 + z)/1.62 for all bins (ia_redshift_evolution=3;
    # ia_code=0 selects the C version of FAST-PT), the bias model of the
    # lenses, and Limber projections. compute_forecast then installs its own
    # IA model, constant amplitudes per bin (ia_redshift_evolution=2) that
    # are all 0.
    cl.initialize(n_threads=int(threads))
    raw = cl.raw
    raw.init_survey_parameters(
        surveyname="Roman_EFT",
        area=ROMAN_AREA_DEG2,
        sigma_e=ROMAN_SIGMA_E,
    )
    raw.init_probes(possible_probes="3x2pt")
    raw.init_cosmo_runmode(is_linear=False)
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    raw.init_lens_sample_size(Ntomo=ROMAN_NSOURCE)
    raw.set_lens_sample(nofz=nz)
    raw.init_source_sample_size(Ntomo=ROMAN_NSOURCE)
    raw.set_source_sample(nofz=nz)
    raw.init_ntomo_powerspectra()
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias(bias_model=np.zeros(5, dtype=np.int32))
    raw.init_adopt_limber_gg(adopt_limber_gg=1)
    raw.init_adopt_limber_gs(adopt_limber_gs=1)
    raw.init_adopt_limber_ss(adopt_limber_ss=1)

    # CAMB with its default settings up to kmax = 20/Mpc, with 20 samples
    # per log interval of k. refine_power_tables then divides each ln k
    # interval of CAMB into power_refinement intervals (8 here), and
    # set_cosmology installs the tables.
    run = cl.run_camb(
        omegam=cdict["omegam"],
        omegab=cdict["omegab"],
        H0=cdict["H0"],
        ns=cdict["ns"],
        As_1e9=cdict["As_1e9"],
        w=cdict.get("w", -1.0),
        wa=cdict.get("wa", 0.0),
        mnu=0.0,
        settings=cl.CambSettings(),
        kmax=20.0,
        k_per_logint=20,
    )
    run = cl.covariance.refine_power_tables(run, refinement=accuracy["power_refinement"])
    cl.set_cosmology(run)

    # The nuisance parameters of the covariance: the placeholder biases, no
    # intrinsic alignments (A1 = [a_1, eta_1] = [0, 0]), and no photo-z
    # shifts or shear calibration.
    zero = np.zeros(ROMAN_NSOURCE, dtype=np.float64)
    raw.set_nuisance_bias(B1=bias_dummy, B2=zero, B_MAG=zero, B3nl=zero, BK=zero)
    raw.set_nuisance_ia(A1=np.array([0.0, 0.0]), A2=np.zeros(2), B_TA=np.zeros(1))
    raw.set_nuisance_clustering_photoz(bias=zero)
    raw.set_nuisance_shear_photoz(bias=zero)
    raw.set_nuisance_shear_calib(M=zero)

    # The settings of compute_forecast:
    #   - dens: 41.3/8 = 5.1625 galaxies per arcmin^2 in each bin, for the
    #     lenses and for the sources;
    #   - a_edges: the scale factors of the edges of the radial integration
    #     panels, at z = 4, 2, 1.5, 1, 0.7, 0.4, 0.2 and 1e-5;
    #   - lnm_edges: the panels of the integrals over halo mass;
    #   - gaussian: the Gaussian term with nonlimber=True (galaxy pairs
    #     only, see above), no intrinsic alignments and no redshift-space
    #     distortions (rsd).
    dens = np.full(ROMAN_NSOURCE, ROMAN_SOURCE_DENSITY_ARCMIN2 / ROMAN_NSOURCE)
    sigma_arr = np.full(ROMAN_NSOURCE, ROMAN_SIGMA_E)
    redshifts = np.array([4.0, 2.0, 1.5, 1.0, 0.7, 0.4, 0.2, 1.0e-5])
    cov_settings = dict(
        **accuracy,
        theta_edges_arcmin=theta_edges,
        cosmology=cdict,
        area_deg2=ROMAN_AREA_DEG2,
        bias=bias_dummy,
        lens_density_arcmin2=dens,
        source_density_arcmin2=dens,
        sigma_e_component=sigma_arr,
        excluded_gammat=excluded,
        a_edges=1.0 / (1.0 + redshifts),
        lnm_edges=cl.covariance.halo_mass_edges(),
        gaussian=dict(nonlimber=True, ia="none", rsd=False),
    )
    res = compute_forecast(interface=raw, settings=cov_settings, space="real")

    # res["rows"] [nobservable, 3] lists the observables as (probe, A, B),
    # one row per pair of fields; each row holds 15 consecutive entries, one
    # per angle. Probe 0 is xi_+ and probe 1 is xi_-. They come first, 36
    # rows each, so the shear entries are the first 72 x 15 = 1080, in the
    # order of RomanShearEngine. np.repeat gives each entry the flag of its
    # row.
    rows = res["rows"]
    shear_row_mask = np.isin(rows[:, 0], [0, 1])
    shear_idx = np.flatnonzero(np.repeat(shear_row_mask, ROMAN_NTHETA))
    if 1080 != shear_idx.size:
        raise RuntimeError(f"Expected 1080 cosmic-shear rows, got {shear_idx.size}.")

    # The bin centers: init_binning installs the 15 angular bins, and
    # get_binning_real_space returns their area-weighted centers [arcmin],
    # (2/3)(t_hi^3 - t_lo^3)/(t_hi^2 - t_lo^2) for the edges t_lo and t_hi:
    # the mean angle over the annulus of the bin.
    raw.init_binning(
        ntheta_bins=ROMAN_NTHETA,
        theta_min_arcmin=ROMAN_THETA_MIN_ARCMIN,
        theta_max_arcmin=ROMAN_THETA_MAX_ARCMIN,
    )
    theta_arcmin = np.asarray(raw.get_binning_real_space(), dtype=np.float64)

    # np.ix_ selects the shear rows and the shear columns of each term.
    # np.savez_compressed writes every array of out into one .npz file.
    out = {
        "covariance": np.ascontiguousarray(res["total"][np.ix_(shear_idx, shear_idx)]),
        "gaussian": np.ascontiguousarray(res["gaussian"][np.ix_(shear_idx, shear_idx)]),
        "ssc": np.ascontiguousarray(res["ssc"][np.ix_(shear_idx, shear_idx)]),
        "cng": np.ascontiguousarray(res["cng"][np.ix_(shear_idx, shear_idx)]),
        "theta_edges_arcmin": theta_edges,
        "theta_arcmin": theta_arcmin,
        "source_nz": nz,
        "cache_meta_sha256": np.array(expected_sha),
    }
    if cache_path is not None:
        parent_dir = Path(cache_path).parent
        if str(parent_dir) not in ("", "."):
            os.makedirs(parent_dir, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


class RomanShearEngine:
    """Compute the Roman shear vector [xi_+, xi_-] of a given P_NL(k, z).

    An engine configures the native model of cosmolike-core once: the
    survey, the angular bins, the source n(z), the model of the intrinsic
    alignments and the accuracy setting. For each model of the matter
    spectrum, install_cosmology_tables then puts the cosmology and the table
    of ln P_NL(k, z) into CosmoLike, and evaluate_xi projects them with the
    nuisance parameters of the call.

    The shear vector has 1080 entries: the 540 of xi_+ first, then the 540
    of xi_-. Within each half, the 36 pairs follow roman_pair_indices, and
    theta runs fastest. The entry of block b (0 for xi_+, 1 for xi_-), pair
    p and angle t has the index (36 b + p) 15 + t. Example: xi_- of the
    pair (0, 1), the second pair (p = 1), at the third angle (t = 2) has the
    index (36 + 1) 15 + 2 = 557.

    cosmolike-core holds one native model for the whole process. A new
    engine replaces it, and so do fetch_baryon_ratios,
    compute_uv_ir_scalecuts and compute_roman_shear_covariance when it
    computes. reset installs the survey of this engine again.

    Attributes:
      nz_centers         = n(z) table with cell centers [400, 9].
      threads            = number of CosmoLike threads.
      settings           = named accuracy setting: "mcmc", "fisher" or
                           "post" (cosmolike_core.accuracy).
      adopt_limber_ss    = 1: Limber shear; 0: FKEM, the non-Limber method
                           of arXiv:1911.11947, below the multipole
                           lmax_nonlimber of the setting.
      accuracy_overrides = further native controls for cl.initialize.
      theta_arcmin       = area-weighted angular bin centers [15] [arcmin].
    """

    def __init__(
        self,
        nz_centers: np.ndarray,      # n(z) with cell centers [400, 9]
        threads: int = 8,            # number of CosmoLike threads
        settings: str = "fisher",    # named accuracy setting
        adopt_limber_ss: int = 0,    # 1: Limber shear; 0: FKEM
        **accuracy_overrides,        # native controls by name
    ):
        """Store the settings and configure cosmolike-core (reset).

        Side effects: replaces the native model of the process (reset).

        Arguments:
          nz_centers         = n(z) table [nz, 1 + nsource] with the cell
                               centers in column 0 (build_roman_source_nz).
          threads            = number of CosmoLike threads.
          settings           = named accuracy setting of cosmolike-core.
          adopt_limber_ss    = 1 for Limber shear, 0 for FKEM below
                               lmax_nonlimber.
          accuracy_overrides = native controls by name, such as
                               accuracy_boost=3.0; each replaces the value
                               of settings.

        Raises:
          TypeError for an unknown control and ValueError for an invalid
          value (cl.initialize).
        """
        self.nz_centers = np.asarray(nz_centers, dtype=np.float64)
        self.threads = int(threads)
        self.settings = str(settings)
        self.adopt_limber_ss = int(adopt_limber_ss)
        self.accuracy_overrides = dict(accuracy_overrides)
        self._pairs_i, self._pairs_j = roman_pair_indices(ROMAN_NSOURCE)
        self.theta_arcmin = None
        self.reset()

    def reset(self):
        """Start a new native model and install the survey of this engine.

        cl.initialize clears the whole native model of the process (survey,
        cosmology, nuisance parameters and cached tables) and installs the
        accuracy controls. The steps after it install:
          - the probe "xi": cosmic shear only;
          - the survey area and the shape noise;
          - the nonlinear power spectrum (is_linear=False);
          - 15 angular bins on [2.5, 250] arcmin;
          - the source n(z), its z column read as left cell edges
            (zmid_convention=0, nz_left_edges) and interpolated by a cubic
            spline (interpolation_type=0);
          - NLA intrinsic alignments (ia_model=0) with one power law in
            (1 + z)/1.62 for all bins (ia_redshift_evolution=3); ia_code=0
            selects the C version of FAST-PT.
        The angular bin centers go to theta_arcmin.

        Side effects: replaces the native model of the process.

        Returns:
          None.

        Raises:
          TypeError or ValueError from cl.initialize.
        """
        import cosmolike_core as cl

        cl.initialize(
            n_threads=self.threads,
            settings=self.settings,
            adopt_limber_ss=self.adopt_limber_ss,
            **self.accuracy_overrides,
        )
        raw = cl.raw
        raw.init_probes(possible_probes="xi")
        raw.init_survey_parameters(
            surveyname="Roman_EFT",
            area=ROMAN_AREA_DEG2,
            sigma_e=ROMAN_SIGMA_E,
        )
        raw.init_cosmo_runmode(is_linear=False)
        raw.init_binning(
            ntheta_bins=ROMAN_NTHETA,
            theta_min_arcmin=ROMAN_THETA_MIN_ARCMIN,
            theta_max_arcmin=ROMAN_THETA_MAX_ARCMIN,
        )
        raw.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
        raw.init_source_sample_size(Ntomo=ROMAN_NSOURCE)
        raw.set_source_sample(nofz=nz_left_edges(self.nz_centers))
        raw.init_ntomo_powerspectra()
        raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
        self.theta_arcmin = np.asarray(raw.get_binning_real_space(), dtype=np.float64)

    def install_cosmology_tables(
        self,
        cosmo: dict,                                  # omegam, omegab, H0
        tables: dict,                                 # get_camb_cosmology
        ln_p_nonlinear_kz: np.ndarray | None = None,  # ln P_NL [nk, nz]
        ln_p_linear_kz: np.ndarray | None = None,     # ln P_L [nk, nz]
    ):
        """Install a cosmology and its tables of the power spectrum.

        raw.set_cosmology receives Omega_m, Omega_b, H_0 and the tables of
        cosmolike_core.get_camb_cosmology; the ** unpacks the dictionary
        into keyword arguments. ln_p_nonlinear_kz, when given, replaces the
        nonlinear table of CAMB: this is how a model of P_NL (EE2, an EFT
        model, the linear spectrum, a spectrum with baryons) enters the
        shear. raw.reset_cache then marks every cached table of CosmoLike
        out of date.

        The layout of a table. CosmoLike stores ln P on the grid of the
        tables, log10k_2D [nk] and z_2D [nz], flattened with z running
        fastest: entry iz + nz ik. An array [nk, nz] in C order has this
        layout once ravel(order="C") flattens it.

        Side effects: changes the cosmology of the native model. The
        dictionary tables is copied, not changed.

        Arguments:
          cosmo             = dictionary with omegam, omegab and H0
                              [km/s/Mpc].
          tables            = dictionary of cosmolike_core.get_camb_cosmology
                              (or dict(run.tables) of a CambRun).
          ln_p_nonlinear_kz = None, or ln P_NL [nk, nz] on the grid of
                              tables, with P in (Mpc/h)^3.
          ln_p_linear_kz    = None, or ln P_L [nk, nz] in the same layout.

        Returns:
          None.

        Raises:
          ValueError from raw.set_cosmology for tables that it refuses.
        """
        import cosmolike_core as cl

        payload = dict(tables)
        if ln_p_nonlinear_kz is not None:
            payload["lnP_nonlinear"] = np.ascontiguousarray(
                ln_p_nonlinear_kz, dtype=np.float64
            ).ravel(order="C")
        if ln_p_linear_kz is not None:
            payload["lnP_linear"] = np.ascontiguousarray(
                ln_p_linear_kz, dtype=np.float64
            ).ravel(order="C")
        cl.raw.set_cosmology(
            omegam=float(cosmo["omegam"]),
            omegab=float(cosmo["omegab"]),
            H0=float(cosmo["H0"]),
            **payload,
        )
        cl.raw.reset_cache()

    def evaluate_xi(
        self,
        a1: float = ROMAN_FIDUCIAL_A1,        # NLA amplitude a_1
        eta1: float = ROMAN_FIDUCIAL_ETA1,    # NLA exponent eta_1
        dz_source: np.ndarray | None = None,  # Delta z_i [8]; None: 0
        m_source: np.ndarray | None = None,   # m_i [8]; None: 0
    ) -> np.ndarray:
        """Compute the shear vector at the installed cosmology.

        The nuisance parameters of the call:
          - the intrinsic alignments: a_1 [(1 + z)/1.62]^eta_1 of the NLA
            model (set_nuisance_ia; the amplitudes A2 and B_TA of TATT
            stay 0);
          - the photo-z shifts Delta z_i of the source bins;
          - the shear calibration biases m_i.
        raw.xi_pm_tomo returns xi_+ and xi_- [ntheta, nsource, nsource]
        without the shear calibration: CosmoLike applies m only when it
        assembles a data vector, a step that this path skips. The function
        therefore multiplies each pair by (1 + m_i)(1 + m_j) itself.

        Side effects: installs a_1, eta_1, Delta z_i and m_i in the native
        model, which marks its cached tables out of date. m_i is stored for
        the record only: xi_pm_tomo does not read it.

        Arguments:
          a1        = NLA amplitude a_1.
          eta1      = NLA exponent eta_1.
          dz_source = photo-z shifts [8], or None for zeros.
          m_source  = shear calibration biases [8], or None for zeros.

        Returns:
          float64 array [1080], the shear vector in the order of the class
          docstring.
        """
        import cosmolike_core as cl

        raw = cl.raw
        dz = (
            np.zeros(ROMAN_NSOURCE, dtype=np.float64)
            if dz_source is None
            else np.asarray(dz_source, dtype=np.float64)
        )
        m_cal = (
            np.zeros(ROMAN_NSOURCE, dtype=np.float64)
            if m_source is None
            else np.asarray(m_source, dtype=np.float64)
        )
        raw.set_nuisance_ia(
            A1=np.array([float(a1), float(eta1)], dtype=np.float64),
            A2=np.zeros(2, dtype=np.float64),
            B_TA=np.zeros(1, dtype=np.float64),
        )
        raw.set_nuisance_shear_photoz(bias=dz)
        raw.set_nuisance_shear_calib(M=m_cal)

        xi_p, xi_m = raw.xi_pm_tomo()
        # xi_p, xi_m have shape (ntheta, nsource, nsource).
        # Pack in row order: all 36 pairs (i <= j) for xi_+, then 36 pairs
        # for xi_-, with theta varying fastest within each pair.
        # xi_p[:, pi, pj] picks the 36 pairs at every angle, [15, 36]; .T
        # gives [36, 15], cal[:, None] multiplies each pair by its factor,
        # and ravel lists the angles of one pair before the next pair.
        pi, pj = self._pairs_i, self._pairs_j
        cal = (1.0 + m_cal[pi]) * (1.0 + m_cal[pj])
        block_p = xi_p[:, pi, pj].T * cal[:, None]  # (36, 15)
        block_m = xi_m[:, pi, pj].T * cal[:, None]  # (36, 15)
        return np.concatenate((block_p.ravel(), block_m.ravel()))


def shear_calibration_jacobian(
    xi_fid: np.ndarray,               # fiducial shear vector [1080]
    m_fid: np.ndarray | None = None,  # fiducial m_i [nsource]; None: 0
    nsource: int = ROMAN_NSOURCE,     # number of source bins
    ntheta: int = ROMAN_NTHETA,       # number of angular bins
) -> np.ndarray:
    """Return the derivatives of the shear vector with respect to each m_k.

    Each pair obeys xi^{ij} = (1 + m_i)(1 + m_j) xi_0^{ij}, with xi_0 the
    shear without calibration. So d xi^{ij}/d m_i = xi^{ij}/(1 + m_i) for
    i != j, and 2 xi^{ii}/(1 + m_i) for i = j. The loop adds the term of
    the first bin and the term of the second bin of each pair; for i = j
    both land in the same column. The columns are exact, so they carry no
    numerical noise. Example: with m = 0, the column of m_1 (column 0) holds
    xi^{11} twice, xi^{1j} once for j != 1, and zero for the pairs without
    bin 1.

    Arguments:
      xi_fid  = shear vector at the fiducial model [2 npairs ntheta], with
                the calibration m_fid applied.
      m_fid   = fiducial m_i [nsource], or None for zeros.
      nsource = number of source bins.
      ntheta  = number of angular bins.

    Returns:
      float64 array [2 npairs ntheta, nsource] (1080 x 8 for Roman):
      column k holds d xi / d m_k.
    """
    m = np.zeros(nsource, dtype=np.float64) if m_fid is None else np.asarray(m_fid, dtype=np.float64)
    pi, pj = roman_pair_indices(nsource)
    npairs = len(pi)
    jac = np.zeros((2 * npairs * ntheta, nsource), dtype=np.float64)
    # One iteration: one pair (i_bin, j_bin), first in the xi_+ block
    # (block 0), then in the xi_- block (block 1). row0 is the first entry
    # of the pair in the block, and seg its ntheta values.
    for p_idx in range(npairs):
        i_bin = int(pi[p_idx])
        j_bin = int(pj[p_idx])
        for block in (0, 1):
            row0 = (block * npairs + p_idx) * ntheta
            row1 = row0 + ntheta
            seg = xi_fid[row0:row1]
            jac[row0:row1, i_bin] += seg / (1.0 + m[i_bin])
            jac[row0:row1, j_bin] += seg / (1.0 + m[j_bin])
    return jac


# ---------------------------------------------------------------------------
# 4. THE UV-IR SCALE CUTS
#
# The method of the section "IR-UV decomposition and scale cuts" of
# arXiv:2603.13031; the README section UV–IR scale cuts explains it.
# ---------------------------------------------------------------------------

def compute_uv_ir_scalecuts(
    cosmo: dict,                                # omegam, omegab, H0
    tables: dict,                               # get_camb_cosmology
    ln_p_nl_kz: np.ndarray,                     # ln P_NL [nk, nz]
    nz_centers: np.ndarray,                     # n(z) [400, 9]
    k_uv_grid: np.ndarray = DEFAULT_K_UV_GRID,  # cuts k_UV [h/Mpc]
    alphas: tuple[float, ...] = (0.01, 0.05),   # limits of the UV fraction
    threads: int = 8,                           # number of CosmoLike threads
    settings: str = "fisher",                   # named accuracy setting
    include_ia: bool = False,                   # True: NLA alignments
) -> dict:
    """Find the angular scale cuts of every k_UV and every alpha.

    The EFT holds only below some wavenumber, but each angle of xi_+ and
    xi_- mixes many wavenumbers and redshifts. The function therefore
    removes the angular bins on which the modes above the cut carry too
    much of the signal.

    The split. The cut at redshift z is k_UV/D(z), with D the linear growth
    factor, D(0) = 1: structure at higher redshift is less nonlinear. At
    each k_UV of the grid, P_NL splits into
      P_IR(k, z) = P_NL(k, z) Theta(k_UV/D(z) - k),
      P_UV(k, z) = P_NL(k, z) Theta(k - k_UV/D(z)),
    with the step function Theta.

    The floor. CosmoLike reads ln P, so the removed side gets ln P = -80
    (P = 1.8e-35 (Mpc/h)^3) in place of zero power.

    The sum. The shear is projected in the Limber approximation
    (adopt_limber_ss = 1), without intrinsic alignments unless include_ia.
    The Limber integral is linear in P, so xi_IR + xi_UV equals xi_tot,
    apart from the table cells next to the step. CosmoLike interpolates
    ln P between the rows of its table, and in a cell between a kept row
    and a removed row neither part holds the full power.

    The criterion of arXiv:2603.13031 (section "IR-UV decomposition and
    scale cuts"). An entry passes if
      |xi_UV| / (|xi_UV| + |xi_IR|) < alpha;
    the denominator has the floor 1e-300 against a division by zero.

    The rules of the paper. The paper keeps the angles above a minimum
    theta_UV, chosen so that "every angular bin we include" passes. It asks
    that a larger k_UV lead to a smaller theta_UV (monotonicity), and it
    avoids "sharp changes" of theta_UV between close values of k_UV. The
    sentence after its definition of monotonicity, read literally, states
    the converse; the code follows the definition.

    The rules of this code. They act on each row: one k_UV, one block (xi_+
    or xi_-) and one pair, with the bins 0 to 14 counted from the smallest
    angle.
      - Large angles only, the rule of the paper. first_keep is the bin
        after the last failure among the bins 0 to 11, or 0 if they all
        pass. theta_UV is the first passing bin at or above first_keep. The
        row keeps every bin from theta_UV to bin 14, and nothing if no bin
        passes there.
      - The three largest angles, a choice of this code that departs from
        the paper. The bins 12 to 14 never set first_keep. A failure there
        is kept if it lies above theta_UV, and dropped if it lies below:
        failures at the bins 11 and 12 keep only the bins 13 and 14. The
        xi_- rows follow the same rule.
      - The reason of the code for this choice: xi_+ can cross zero at
        large angles (the paper notes its zero crossing). Near a zero of
        xi_+ = xi_IR + xi_UV the two parts have about the same size, so the
        ratio is near 1/2, above every alpha, however little power the UV
        modes carry.
      - Monotonic in k_UV, the rule of the paper: an entry is kept at one
        k_UV only if it is also kept at every larger k_UV of the grid. A
        larger cut thus never keeps fewer entries.
    The code has no rule against sharp changes of theta_UV.

    Side effects: creates a RomanShearEngine, which replaces the native
    model of cosmolike-core.

    Arguments:
      cosmo      = cosmology dictionary with omegam, omegab and H0.
      tables     = dictionary of cosmolike_core.get_camb_cosmology; its
                   log10k_2D, z_2D, G and z_G give the grid and D(z).
      ln_p_nl_kz = ln P_NL [nk, nz] on the grid of tables, P in (Mpc/h)^3
                   (roman_eft_pca.py passes the EE2 spectrum).
      nz_centers = n(z) table with cell centers [400, 9].
      k_uv_grid  = the cuts k_UV at z = 0 [nk_uv] [h/Mpc].
      alphas     = the limits alpha of the UV fraction.
      threads    = number of CosmoLike threads.
      settings   = named accuracy setting of cosmolike-core.
      include_ia = True: NLA alignments at the fiducial a_1 and eta_1;
                   False: none.

    Returns:
      dict with
        k_uv_grid      [nk_uv]       = the cuts [h/Mpc];
        theta_arcmin   [15]          = angular bin centers [arcmin];
        xi_tot         [1080]        = shear of the whole P_NL;
        xi_ir, xi_uv   [nk_uv, 1080] = shear of P_IR and of P_UV;
        masks          = {alpha: bool [nk_uv, 1080]}, True for a kept
                         entry;
        theta_uv_plus  = {alpha: [nk_uv, 8, 8]}, the center
                         (theta_arcmin) of the first kept bin of xi_+ of
                         each pair [arcmin], symmetric in the two bins; 250
                         (ROMAN_THETA_MAX_ARCMIN) if the pair keeps no
                         entry;
        theta_uv_minus = the same for xi_-.

    Raises:
      TypeError or ValueError from cl.initialize (RomanShearEngine), and
      ValueError from raw.set_cosmology for tables that it refuses.
    """
    log10k = np.asarray(tables["log10k_2D"], dtype=np.float64)
    z_2d = np.asarray(tables["z_2D"], dtype=np.float64)
    k_2d = 10.0 ** log10k
    # Linear growth factor D(z) normalized to D(0) = 1.
    # The table G is D_*(z) (1 + z), with D_* the growth factor up to a
    # constant (get_camb_cosmology). G/(1 + z), divided by its value at the
    # first redshift of z_G, z = 0, gives D. np.interp moves D onto z_2D.
    g_raw = np.asarray(tables["G"], dtype=np.float64)
    z_g = np.asarray(tables["z_G"], dtype=np.float64)
    d_g = (g_raw / (1.0 + z_g)) / (g_raw[0] / (1.0 + z_g[0]))
    d_z2d = np.interp(z_2d, z_g, d_g)

    engine = RomanShearEngine(
        nz_centers=nz_centers,
        threads=threads,
        settings=settings,
        adopt_limber_ss=1,
    )
    a1_use = ROMAN_FIDUCIAL_A1 if include_ia else 0.0
    eta1_use = ROMAN_FIDUCIAL_ETA1 if include_ia else 0.0

    engine.install_cosmology_tables(cosmo, tables, ln_p_nonlinear_kz=ln_p_nl_kz)
    xi_tot = engine.evaluate_xi(a1=a1_use, eta1=eta1_use)

    k_uvs = np.asarray(k_uv_grid, dtype=np.float64)
    n_kuv = k_uvs.size
    xi_ir_all = np.zeros((n_kuv, 1080), dtype=np.float64)
    xi_uv_all = np.zeros((n_kuv, 1080), dtype=np.float64)
    floor_lnp = -80.0  # ln P of the removed side [ln (Mpc/h)^3]

    # One iteration: one k_UV. is_ir [nk, nz] is True where k <= k_UV/D(z).
    # ln_ir keeps ln P_NL there and the floor elsewhere; ln_uv does the
    # opposite. Each part is installed and projected.
    for ik, k_uv in enumerate(k_uvs):
        k_split = float(k_uv) / d_z2d[None, :]  # (1, nz)
        is_ir = k_2d[:, None] <= k_split
        ln_ir = np.where(is_ir, ln_p_nl_kz, floor_lnp)
        ln_uv = np.where(is_ir, floor_lnp, ln_p_nl_kz)

        engine.install_cosmology_tables(cosmo, tables, ln_p_nonlinear_kz=ln_ir)
        xi_ir_all[ik] = engine.evaluate_xi(a1=a1_use, eta1=eta1_use)

        engine.install_cosmology_tables(cosmo, tables, ln_p_nonlinear_kz=ln_uv)
        xi_uv_all[ik] = engine.evaluate_xi(a1=a1_use, eta1=eta1_use)

    theta_arcmin = engine.theta_arcmin
    pi, pj = roman_pair_indices(ROMAN_NSOURCE)
    npairs = len(pi)

    masks = {}
    theta_uv_plus = {}
    theta_uv_minus = {}
    # One iteration: one alpha. raw_pass [nk_uv, 1080] is the criterion of
    # each entry; contig applies the rule of large angles, mono the rule of
    # k_UV, and th_p, th_m read theta_UV of every pair.
    for alpha in alphas:
        raw_pass = (
            np.abs(xi_uv_all)
            / np.maximum(np.abs(xi_uv_all) + np.abs(xi_ir_all), 1.0e-300)
        ) < float(alpha)

        # The rule of large angles. One iteration of the inner loop is one
        # row (k_UV, block, pair) of 15 entries; row_ok holds their
        # criterion, and r0 is the first entry of the row.
        #   - No failure: keep all 15.
        #   - Else first_keep is the bin after the last failure among the
        #     bins 0 to 11, or 0 if they all pass. A failure among the bins
        #     12 to 14 does not move it, a choice of this code: xi_+ can
        #     cross zero there, and the ratio is then near 1/2.
        #   - Keep the bins from the first passing bin at or above
        #     first_keep up to bin 14. Below 12, bin first_keep always
        #     passes. At first_keep = 12, bin 12 can fail; the while loop
        #     then walks over the failing bins, which are dropped. If none
        #     passes, the row keeps nothing.
        # Examples: failures at the bins 3, 7 and 13 give first_keep = 8, and
        # the row keeps the bins 8 to 14, bin 13 included. Failures at the
        # bins 11 and 12 give first_keep = 12, and the row keeps 13 and 14.
        contig = np.zeros_like(raw_pass, dtype=bool)
        for ik in range(n_kuv):
            for block in (0, 1):
                for p_idx in range(npairs):
                    r0 = (block * npairs + p_idx) * ROMAN_NTHETA
                    r1 = r0 + ROMAN_NTHETA
                    row_ok = raw_pass[ik, r0:r1]
                    fail_idx = np.flatnonzero(~row_ok)
                    if 0 == fail_idx.size:
                        contig[ik, r0:r1] = True
                    else:
                        # The failures among the 12 smallest angles, the
                        # indices below ROMAN_NTHETA - 3.
                        small_fail = fail_idx[fail_idx < ROMAN_NTHETA - 3]
                        first_keep = int(small_fail[-1]) + 1 if 0 < small_fail.size else 0
                        # Nothing is kept if no bin from first_keep on passes.
                        if first_keep < ROMAN_NTHETA and np.any(row_ok[first_keep:]):
                            # first_true: the first passing bin at or above
                            # first_keep, the index of theta_UV.
                            first_true = first_keep
                            while first_true < ROMAN_NTHETA and not row_ok[first_true]:
                                first_true += 1
                            if first_true < ROMAN_NTHETA:
                                contig[ik, r0 + first_true:r1] = True

        # The rule of k_UV: an entry kept at k_UV[ik] must also be kept at
        # every larger k_UV, so a larger cut never keeps fewer entries.
        # mono[ik + 1] already holds the rule for every larger k_UV, so one
        # backward pass, from the largest k_UV to the smallest, applies it
        # to all of them.
        mono = contig.copy()
        for ik in range(n_kuv - 2, -1, -1):
            mono[ik] = mono[ik] & mono[ik + 1]

        # theta_UV of each pair: the angle of its first kept entry, written
        # for (i, j) and for (j, i). rp0 and rm0 are the first entries of the
        # pair in the xi_+ and the xi_- block. th_p and th_m start at
        # 250 arcmin, the value of a pair that keeps nothing.
        masks[alpha] = mono
        th_p = np.full((n_kuv, ROMAN_NSOURCE, ROMAN_NSOURCE), ROMAN_THETA_MAX_ARCMIN)
        th_m = np.full((n_kuv, ROMAN_NSOURCE, ROMAN_NSOURCE), ROMAN_THETA_MAX_ARCMIN)
        for ik in range(n_kuv):
            for p_idx in range(npairs):
                i_b, j_b = int(pi[p_idx]), int(pj[p_idx])
                rp0 = p_idx * ROMAN_NTHETA
                rm0 = (npairs + p_idx) * ROMAN_NTHETA
                kp = np.flatnonzero(mono[ik, rp0:rp0 + ROMAN_NTHETA])
                km = np.flatnonzero(mono[ik, rm0:rm0 + ROMAN_NTHETA])
                if 0 < kp.size:
                    val = float(theta_arcmin[kp[0]])
                    th_p[ik, i_b, j_b] = val
                    th_p[ik, j_b, i_b] = val
                if 0 < km.size:
                    val = float(theta_arcmin[km[0]])
                    th_m[ik, i_b, j_b] = val
                    th_m[ik, j_b, i_b] = val
        theta_uv_plus[alpha] = th_p
        theta_uv_minus[alpha] = th_m

    return {
        "k_uv_grid": k_uvs,
        "theta_arcmin": theta_arcmin,
        "xi_tot": xi_tot,
        "xi_ir": xi_ir_all,
        "xi_uv": xi_uv_all,
        "masks": masks,
        "theta_uv_plus": theta_uv_plus,
        "theta_uv_minus": theta_uv_minus,
    }


# ---------------------------------------------------------------------------
# 5. THE FISHER DERIVATIVES AND THE NOISE TEST OF THE FIGURE OF MERIT
#
# The README sections The Fisher matrix and the figure of merit and
# Estimating derivative noise and FoM inflation derive these formulas.
# ---------------------------------------------------------------------------

def five_point_derivative(
    m_m2: np.ndarray,  # model at -2h
    m_m1: np.ndarray,  # model at -h
    m_p1: np.ndarray,  # model at +h
    m_p2: np.ndarray,  # model at +2h
    step: float,       # step h, in the unit of the parameter
) -> np.ndarray:
    """Compute the five-point central difference of a model vector.

    With m(x) the model at the parameter p moved by x from its fiducial
    value and h the step,
      dm/dp ~= [m(-2h) - 8 m(-h) + 8 m(+h) - m(+2h)] / (12 h).
    The formula is exact for polynomials up to degree four, so its
    truncation error falls as h^4. The fiducial point m(0) has weight 0.

    Arguments:
      m_m2, m_m1, m_p1, m_p2 = the model at -2h, -h, +h and +2h: arrays of
                               one shape, or numbers.
      step                   = the step h, in the unit of the parameter.

    Returns:
      the derivative, with the shape of the inputs.
    """
    return (m_m2 - 8.0 * m_m1 + 8.0 * m_p1 - m_p2) / (12.0 * float(step))


def fourth_difference(
    m_m2: np.ndarray,  # model at -2h
    m_m1: np.ndarray,  # model at -h
    m_0: np.ndarray,   # model at the fiducial point
    m_p1: np.ndarray,  # model at +h
    m_p2: np.ndarray,  # model at +2h
) -> np.ndarray:
    """Compute the fourth difference of five evaluations of a model.

      Delta^4 m = m(-2h) - 4 m(-h) + 6 m(0) - 4 m(+h) + m(+2h).
    It removes every polynomial up to degree three, so a smooth model adds
    only about h^4 times its fourth derivative. Independent noise of
    variance s^2 in each evaluation passes with the variance
    (1 + 16 + 36 + 16 + 1) s^2 = 70 s^2. whitened_fourth_diff_noise uses
    this factor 70.

    Arguments:
      m_m2, m_m1, m_0, m_p1, m_p2 = the model at -2h, -h, 0, +h and +2h:
                                    arrays of one shape, or numbers.

    Returns:
      Delta^4 m, with the shape of the inputs.
    """
    return m_m2 - 4.0 * m_m1 + 6.0 * m_0 - 4.0 * m_p1 + m_p2


def whitened_fourth_diff_noise(
    delta4: np.ndarray,   # fourth difference vector [ndata]
    chol_l: np.ndarray,   # lower Cholesky factor L, Sigma = L L^T
) -> float:
    """Estimate the noise of one model evaluation, in whitened units.

    Whitening. The Cholesky factor of the covariance Sigma is the lower
    triangular matrix L with Sigma = L L^T. The whitened vector u = L^-1 v
    has u.u = v^T Sigma^-1 v: in whitened units the noise of the data has
    unit variance in every direction. solve_triangular computes L^-1 v by
    substitution, without the inverse; check_finite=False skips its scan
    for infinite and NaN values.

    The estimate is sigma_hat = |L^-1 Delta^4 m| / sqrt(70), with the
    variance factor 70 of the fourth difference. sigma_hat^2 estimates the
    expected value of |L^-1 n|^2 for the noise n of one evaluation. The
    smooth part of the model also enters Delta^4 m, so sigma_hat tends to
    overestimate the noise.

    Arguments:
      delta4 = fourth difference [ndata] (fourth_difference).
      chol_l = lower Cholesky factor L of the covariance [ndata, ndata].

    Returns:
      sigma_hat, a float.
    """
    w = solve_triangular(chol_l, delta4, lower=True, check_finite=False)
    return float(np.sqrt(np.dot(w, w) / 70.0))


def eq86_fom_diagnostic(
    fisher_data: np.ndarray,       # likelihood Fisher matrix [npar, npar]
    prior_diag: np.ndarray,        # diagonal Gaussian prior precisions [npar]
    sigma_hat: np.ndarray,         # noise of one evaluation [npar]
    eps_vec: np.ndarray,           # finite-difference step per column [npar]
    param_names: tuple[str, ...],  # parameter names [npar]
    pair_names: tuple[str, str],   # the pair of the FoM, e.g. ("w", "wa")
    stencil: str = "5pt",          # "5pt" (130/144) or "3pt" (1/2)
) -> dict:
    """Predict how much derivative noise inflates a figure of merit.

    The effect. Noise in column j of the Jacobian adds, on average, a_j to
    the diagonal element j of the Fisher matrix, and nothing to the other
    elements. With F_tot = fisher_data + diag(prior_diag), the priors
    included, the noise turns F_tot into F_tot + diag(a). It acts like a
    false Gaussian prior of variance 1/a_j on the parameter p_j, and the
    figure of merit (FoM) comes out too large.

    The terms. With C = F_tot^-1, the function computes for each column j:
      a_j     = W_st (sigma_hat_j / eps_j)^2, W_st the stencil weight;
      sigma_j = sqrt(C_jj), the marginalized error of p_j;
      R_j^2   = C_jw C_w^-1 C_wj / sigma_j^2, the squared multiple
                correlation of p_j with the pair w of the FoM, in [0, 1].
                C_jw is row j of C in the two columns of the pair, and C_w
                the 2 x 2 block of the pair.

    The test. To first order in a, the inflation is
      delta ln FoM ~= (1/2) sum_j R_j^2 a_j sigma_j^2.
    The test passes if sum_j R_j^2 a_j sigma_j^2 < 1e-2, which keeps the
    predicted inflation below 0.5%. The function also returns the exact
    ratio FoM(F_tot + diag(a)) / FoM(F_tot).

    The stencil weight W_st. A five-point derivative combines the noise of
    four evaluations with the weights 1, 8, 8 and 1 over 12 eps, so its
    whitened squared length is (1 + 64 + 64 + 1)/144 (sigma_hat/eps)^2 on
    average: W_st = 130/144. A three-point derivative,
    [m(+eps) - m(-eps)]/(2 eps), gives W_st = (1 + 1)/4 = 1/2.

    An analytic column has sigma_hat_j = 0 or eps_j = 0, and gets a_j = 0.

    The labels. eq86 in the name of the function and of the key
    dln_fom_eq86, and the "Eq. (86)" and "Table 16" that the scripts print,
    are the numbers of this test in a note outside the repository. They are
    not equations or tables of arXiv:2603.13031. The README section
    Estimating derivative noise and FoM inflation derives the formula.

    Arguments:
      fisher_data = likelihood Fisher matrix J^T Sigma^-1 J [npar, npar].
      prior_diag  = Gaussian prior precisions 1/sigma^2 [npar]; 0 for a
                    flat prior.
      sigma_hat   = whitened noise of one evaluation per column [npar]
                    (whitened_fourth_diff_noise); 0 for an analytic column.
      eps_vec     = finite-difference step per column [npar], in the unit
                    of the parameter; 0 for an analytic column.
      param_names = parameter names [npar], in the order of the columns.
      pair_names  = the two parameters of the FoM, such as
                    ("omegam", "As_1e9").
      stencil     = "5pt" for the weight 130/144; any other value gives the
                    three-point weight 1/2.

    Returns:
      dict with
        pair, stencil   = the inputs;
        fom             = FoM of F_tot, priors included;
        fom_noisy       = FoM of F_tot + diag(a);
        fom_ratio_exact = fom_noisy / fom;
        sum_R2_a_sigma2 = sum_j R_j^2 a_j sigma_j^2;
        dln_fom_eq86    = half that sum, the predicted delta ln FoM;
        pass_1e_2       = True if the sum is below 1e-2;
        columns         = {name: sigma_hat, eps, a_j, sigma_j, R2_j,
                          a_sigma2 = a_j sigma_j^2, R2_a_sigma2}.

    Raises:
      ValueError if a name of pair_names is not in param_names, and
      numpy.linalg.LinAlgError if F_tot is singular.
    """
    # F_tot with the priors, made symmetric against rounding, and
    # C = F_tot^-1.
    names = tuple(param_names)
    npar = len(names)
    f_tot = np.asarray(fisher_data, dtype=np.float64) + np.diag(
        np.asarray(prior_diag, dtype=np.float64)
    )
    f_tot = 0.5 * (f_tot + f_tot.T)
    cov = np.linalg.inv(f_tot)
    sig2 = np.diag(cov)

    # The block C_w of the pair, its inverse and the FoM [det C_w]^(-1/2).
    idx_w = [names.index(pair_names[0]), names.index(pair_names[1])]
    c_w = cov[np.ix_(idx_w, idx_w)]
    c_w_inv = np.linalg.inv(c_w)
    fom0 = float(1.0 / np.sqrt(np.linalg.det(c_w)))

    # a_j, only where both sigma_hat_j and eps_j are positive.
    w_fac = (130.0 / 144.0) if "5pt" == stencil else 0.5
    sig_hat = np.asarray(sigma_hat, dtype=np.float64)
    eps = np.asarray(eps_vec, dtype=np.float64)
    a_j = np.zeros(npar, dtype=np.float64)
    nonzero = (sig_hat > 0.0) & (eps > 0.0)
    a_j[nonzero] = w_fac * ((sig_hat[nonzero] / eps[nonzero]) ** 2)

    # R_j^2 of every column: vec = C_wj, column j of C in the rows of the
    # pair. Then the terms R_j^2 a_j sigma_j^2 and their sum.
    r2_j = np.zeros(npar, dtype=np.float64)
    for j in range(npar):
        vec = cov[idx_w, j]
        r2_j[j] = float((vec @ c_w_inv @ vec) / sig2[j])

    a_sig2 = a_j * sig2
    r2_a_sig2 = r2_j * a_sig2
    sum_x = float(np.sum(r2_a_sig2))
    dln_fom = 0.5 * sum_x

    # The exact effect: the FoM of F_tot + diag(a).
    cov_noisy = np.linalg.inv(f_tot + np.diag(a_j))
    fom_noisy = float(1.0 / np.sqrt(np.linalg.det(cov_noisy[np.ix_(idx_w, idx_w)])))

    return {
        "pair": [pair_names[0], pair_names[1]],
        "stencil": stencil,
        "fom": fom0,
        "fom_noisy": fom_noisy,
        "fom_ratio_exact": fom_noisy / fom0,
        "sum_R2_a_sigma2": sum_x,
        "dln_fom_eq86": dln_fom,
        "pass_1e_2": bool(sum_x < 1.0e-2),
        "columns": {
            names[j]: {
                "sigma_hat": float(sig_hat[j]),
                "eps": float(eps[j]),
                "a_j": float(a_j[j]),
                "sigma_j": float(np.sqrt(sig2[j])),
                "R2_j": float(r2_j[j]),
                "a_sigma2": float(a_sig2[j]),
                "R2_a_sigma2": float(r2_a_sig2[j]),
            }
            for j in range(npar)
        },
    }
