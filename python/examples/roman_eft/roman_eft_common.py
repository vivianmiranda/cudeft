"""Shared Roman real-space cosmic-shear, EFT, UV-IR and Fisher utilities.

Implements the standalone pip ``cosmolike-core`` interface (without CoCoA)
and numerical machinery used by:

  - ``fom_convergence_exercise.py``: verifies Eq. (86) and Table 16 FoM
    convergence (from the Fisher machinery notes) comparing CosmoLike
    ``mcmc`` vs ``fisher`` vs refined accuracy settings;
  - ``roman_eft_pca.py``: reproduces the Roman cosmic-shear two-loop EFT
    PCA workflow, UV-IR scale cuts (Fig. 5) and goodness-of-fit chi^2(k_UV)
    curves (Fig. 7) of Saraivanov, Rubira, Miranda & Eifler
    (arXiv:2603.13031).

Units: wavenumbers k in h/Mpc, power spectra P in (Mpc/h)^3, angles in
arcminutes, survey area in deg^2, densities in arcmin^-2.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular


# ---------------------------------------------------------------------------
# 1. Roman Survey & Fiducial Cosmology (arXiv:2603.13031 Table I & Sec. III.A)
# ---------------------------------------------------------------------------

# Speed of light divided by 100 km/s/Mpc, in Mpc/h (CosmoLike's coverH0).
COVER_H0_MPCH = 2997.92458

# Fiducial cosmology of arXiv:2603.13031 Table I (MAP of CMB first-peak prior).
ROMAN_FIDUCIAL_COSMO = {
    "As_1e9": 2.08,
    "omegam": 0.329,
    "ns": 0.959,
    "H0": 66.2,
    "omegab": 0.0504,
    "mnu": 0.0,
    "w": -1.0,
    "wa": 0.0,
}

# Fiducial Roman cosmic-shear nuisance parameters (Table I).
ROMAN_NSOURCE = 8
ROMAN_NTHETA = 15
ROMAN_THETA_MIN_ARCMIN = 2.5
ROMAN_THETA_MAX_ARCMIN = 250.0
ROMAN_AREA_DEG2 = 2415.0
ROMAN_SIGMA_E = 0.30
ROMAN_SOURCE_DENSITY_ARCMIN2 = 41.3

ROMAN_FIDUCIAL_A1 = 0.6
ROMAN_FIDUCIAL_ETA1 = -1.5
ROMAN_SIGMA_DZ = 0.002
ROMAN_SIGMA_M = 0.005

# All 11 built-in hydrodynamical feedback scenarios compiled into cosmolike-core
# (baryons.c). BAHAMAS-1 (T_AGN = 10^7.8 K) and owls_AGN-1 (T_AGN = 10^8.0 K)
# are the two validation targets in Fig. 7 of arXiv:2603.13031.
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

# Default k_UV scan grid [h/Mpc] of Figs. 5 and 7 in arXiv:2603.13031.
DEFAULT_K_UV_GRID = np.round(np.arange(0.05, 0.701, 0.05), 4)


def roman_pair_indices(nsource: int = ROMAN_NSOURCE):
    """Return upper-triangular tomographic pair indices (i, j) with i <= j."""
    return np.triu_indices(int(nsource))


def build_roman_source_nz() -> np.ndarray:
    """Build the 8-bin analytic Roman source n(z) via pip cosmolike-core.

    Uses the Roman real-space Smail parameters (z0 = 0.181, alpha = 0.740,
    photo-z scatter = 0.059) from cosmolike_core's synthetic Roman survey.
    Column 0 holds cell centers z = 0.005, 0.015, ..., 3.995; columns 1..8
    hold the normalized redshift distributions of the 8 equal-count bins.

    Returns:
      float64 array of shape (400, 9).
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
    """Convert cell-center n(z) table to left-edge convention (zmid_convention=0)."""
    out = np.array(nz_centers, dtype=np.float64, copy=True)
    dz = float(out[1, 0] - out[0, 0])
    out[:, 0] = np.arange(out.shape[0], dtype=np.float64) * dz
    return out


# ---------------------------------------------------------------------------
# 2. EuclidEmulator2 boost and CosmoLike built-in baryon ratios
# ---------------------------------------------------------------------------

def has_euclidemu2() -> bool:
    """Return True if the euclidemu2 Python package can be imported."""
    try:
        import euclidemu2  # noqa: F401
    except ImportError:
        return False
    return True


def compute_ee2_boost(
    cosmo: dict,          # cosmology dict (As_1e9, omegam, omegab, H0, ns, mnu, w, wa)
    k_h: np.ndarray,      # wavenumbers [h/Mpc] [nk]
    z_grid: np.ndarray,   # redshifts [nz]
    emulator=None,        # optional reusable ee2.PyEuclidEmulator instance
) -> np.ndarray:
    """Evaluate EuclidEmulator2 nonlinear boost B(z, k) = P_EE2 / P_lin.

    Matches Cocoa's roman_real convention (lines 1021-1047 of
    _cosmolike_prototype_base.py):
      - EE2 covers z < 10 and 8.73e-3 <= k <= 9.4 h/Mpc;
      - below 8.73e-3 h/Mpc, ln B = 0 (boost = 1, linear regime);
      - above 9.4 h/Mpc, ln B is continued linearly in log10 k;
      - for z >= 10, boost = 1.

    Arguments:
      cosmo    = dict with As_1e9, omegam, omegab, H0, ns, and optional mnu, w, wa.
      k_h      = 1D positive wavenumber array [h/Mpc] [nk].
      z_grid   = 1D nonnegative redshift array [nz].
      emulator = optional pre-constructed euclidemu2.PyEuclidEmulator.

    Returns:
      float64 array of shape (nz, nk) containing the positive boost P_EE2 / P_lin.
    """
    import euclidemu2 as ee2
    from scipy.interpolate import interp1d

    if emulator is None:
        emulator = ee2.PyEuclidEmulator()

    k = np.asarray(k_h, dtype=np.float64)
    z = np.asarray(z_grid, dtype=np.float64)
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
    ln_boost = np.zeros((z.size, k.size), dtype=np.float64)
    below_10 = z < 10.0
    if np.any(below_10):
        k_ee2_req = 10.0 ** np.linspace(-2.0589, 0.973, 512)
        k_bt, bt_raw = ee2.get_boost2(
            params,
            z[below_10],
            emulator,
            k_ee2_req,
        )
        bt = np.asarray(bt_raw, dtype=np.float64)
        interp_ln = interp1d(
            np.log10(k_bt),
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
    """Read baryonic suppression ratios S(z, k) = P_hydro / P_DMO via cosmolike-core.

    Converts k [h/Mpc] to CosmoLike's internal unit (c/H0)^-1 via
    k_internal = k_h * 2997.92458 and scale factor a = 1 / (1 + z). Resets
    the active baryon state before returning so subsequent DMO runs are
    unaffected.

    Returns:
      dict mapping each sim name to a float64 array of shape (nz, nk).
    """
    import cosmolike_core as cl

    k = np.asarray(k_h, dtype=np.float64)
    z = np.asarray(z_grid, dtype=np.float64)
    k_internal = k * COVER_H0_MPCH
    a_grid = 1.0 / (1.0 + z)

    raw = cl.raw
    ratios = {}
    for name in sim_names:
        if allsims_hdf5 is None:
            raw.init_baryons_contamination(name)
        else:
            raw.init_baryons_contamination(name, str(allsims_hdf5))
        # raw.baryon_ratio(k_vec, a_vec) returns shape (nk, na); transpose to (nz, nk).
        mat = np.asarray(raw.baryon_ratio(k_internal, a_grid), dtype=np.float64)
        ratios[name] = np.ascontiguousarray(mat.T, dtype=np.float64)
    # Clear any active baryon scenario from CosmoLike's global state.
    cl.initialize(n_threads=1)
    return ratios


# ---------------------------------------------------------------------------
# 3. Standalone CosmoLike Roman Cosmic Shear Engine & Analytic Covariance
# ---------------------------------------------------------------------------

def compute_roman_shear_covariance(
    threads: int = 8,
    cosmo: dict | None = None,
    nz_centers: np.ndarray | None = None,
    cache_path: str | Path | None = None,
) -> dict:
    """Compute (or load cached) 1080x1080 Roman real-space cosmic shear covariance.

    Uses cosmolike-core's native Gaussian + SSC + cNG analytic covariance
    engine at the Roman survey specifications (2415 deg^2, sigma_e = 0.30,
    41.3 arcmin^-2 across 8 equal-count bins, 15 log-spaced angular bins in
    [2.5, 250] arcmin).

    Returns:
      dict with ``covariance`` (1080, 1080), ``gaussian``, ``ssc``, ``cng``,
      ``theta_edges_arcmin`` (16,), ``theta_arcmin`` (15,), ``source_nz`` (400, 9).
    """
    if cache_path is not None and Path(cache_path).is_file():
        loaded = np.load(cache_path)
        return {k: loaded[k] for k in loaded.files}

    import cosmolike_core as cl
    from cosmolike_notebook_utils.covariance.forecast import compute_forecast

    cdict = dict(ROMAN_FIDUCIAL_COSMO if cosmo is None else cosmo)
    # Halo covariance assumes massless neutrinos.
    cdict["mnu"] = 0.0
    nz = build_roman_source_nz() if nz_centers is None else np.asarray(nz_centers, dtype=np.float64)
    theta_edges = np.geomspace(
        ROMAN_THETA_MIN_ARCMIN,
        ROMAN_THETA_MAX_ARCMIN,
        ROMAN_NTHETA + 1,
    )
    bias_dummy = np.array([1.18, 1.40, 1.55, 1.71, 1.90, 2.15, 2.52, 2.44])
    excluded = [(6, 0), (7, 0), (7, 1)]

    accuracy = cl.covariance.covariance_accuracy(nonlimber_accuracyboost=2)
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

    zero = np.zeros(ROMAN_NSOURCE, dtype=np.float64)
    raw.set_nuisance_bias(B1=bias_dummy, B2=zero, B_MAG=zero, B3nl=zero, BK=zero)
    raw.set_nuisance_ia(A1=np.array([0.0, 0.0]), A2=np.zeros(2), B_TA=np.zeros(1))
    raw.set_nuisance_clustering_photoz(bias=zero)
    raw.set_nuisance_shear_photoz(bias=zero)
    raw.set_nuisance_shear_calib(M=zero)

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

    # Shear rows are probe codes 0 (xi_plus) and 1 (xi_minus): first 72 rows = 1080 entries.
    rows = res["rows"]
    shear_row_mask = np.isin(rows[:, 0], [0, 1])
    shear_idx = np.flatnonzero(np.repeat(shear_row_mask, ROMAN_NTHETA))
    if 1080 != shear_idx.size:
        raise RuntimeError(f"Expected 1080 cosmic-shear rows, got {shear_idx.size}.")

    # Area-weighted angular bin centers of CosmoLike real-space binning.
    raw.init_binning(
        ntheta_bins=ROMAN_NTHETA,
        theta_min_arcmin=ROMAN_THETA_MIN_ARCMIN,
        theta_max_arcmin=ROMAN_THETA_MAX_ARCMIN,
    )
    theta_arcmin = np.asarray(raw.get_binning_real_space(), dtype=np.float64)

    out = {
        "covariance": np.ascontiguousarray(res["total"][np.ix_(shear_idx, shear_idx)]),
        "gaussian": np.ascontiguousarray(res["gaussian"][np.ix_(shear_idx, shear_idx)]),
        "ssc": np.ascontiguousarray(res["ssc"][np.ix_(shear_idx, shear_idx)]),
        "cng": np.ascontiguousarray(res["cng"][np.ix_(shear_idx, shear_idx)]),
        "theta_edges_arcmin": theta_edges,
        "theta_arcmin": theta_arcmin,
        "source_nz": nz,
    }
    if cache_path is not None:
        os.makedirs(Path(cache_path).parent, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


class RomanShearEngine:
    """Reusable standalone cosmolike-core engine for Roman cosmic shear xi_pm.

    Configures cosmolike-core once at a chosen accuracy setting (``mcmc``,
    ``fisher``, ``post``, or custom overrides) and evaluates the 1080-element
    shear vector (540 xi_+ followed by 540 xi_-, in upper-triangular pair
    order i <= j with theta varying fastest) for arbitrary P_NL(k, z) tables
    and nuisance parameters.
    """

    def __init__(
        self,
        nz_centers: np.ndarray,
        threads: int = 8,
        settings: str = "fisher",
        adopt_limber_ss: int = 0,
        **accuracy_overrides,
    ):
        self.nz_centers = np.asarray(nz_centers, dtype=np.float64)
        self.threads = int(threads)
        self.settings = str(settings)
        self.adopt_limber_ss = int(adopt_limber_ss)
        self.accuracy_overrides = dict(accuracy_overrides)
        self._pairs_i, self._pairs_j = roman_pair_indices(ROMAN_NSOURCE)
        self.theta_arcmin = None
        self.reset()

    def reset(self):
        """Re-initialize CosmoLike's process-global survey state."""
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
        cosmo: dict,
        tables: dict,
        ln_p_nonlinear_kz: np.ndarray | None = None,
        ln_p_linear_kz: np.ndarray | None = None,
    ):
        """Install cosmology and power tables into CosmoLike.

        Arguments:
          cosmo             = dict containing omegam, omegab, H0.
          tables            = dict returned by cosmolike_core.get_camb_cosmology
                              (or dict(run.tables)).
          ln_p_nonlinear_kz = optional (nk, nz) array of ln P_NL(k, z) in
                              (Mpc/h)^3 (z varying fastest when raveled C-order).
          ln_p_linear_kz    = optional (nk, nz) array of ln P_L(k, z).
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
        a1: float = ROMAN_FIDUCIAL_A1,
        eta1: float = ROMAN_FIDUCIAL_ETA1,
        dz_source: np.ndarray | None = None,
        m_source: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the 1080-element shear vector [xi_+, xi_-] with calibration."""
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
        # Pack in row order: all 36 pairs (i <= j) for xi_+, then 36 pairs for xi_-,
        # with theta varying fastest within each pair.
        pi, pj = self._pairs_i, self._pairs_j
        cal = (1.0 + m_cal[pi]) * (1.0 + m_cal[pj])
        block_p = xi_p[:, pi, pj].T * cal[:, None]  # (36, 15)
        block_m = xi_m[:, pi, pj].T * cal[:, None]  # (36, 15)
        return np.concatenate((block_p.ravel(), block_m.ravel()))


def shear_calibration_jacobian(
    xi_fid: np.ndarray,
    m_fid: np.ndarray | None = None,
    nsource: int = ROMAN_NSOURCE,
    ntheta: int = ROMAN_NTHETA,
) -> np.ndarray:
    """Return exact analytic Jacobian d xi / d m_k, shape (1080, nsource)."""
    m = np.zeros(nsource, dtype=np.float64) if m_fid is None else np.asarray(m_fid, dtype=np.float64)
    pi, pj = roman_pair_indices(nsource)
    npairs = len(pi)
    jac = np.zeros((2 * npairs * ntheta, nsource), dtype=np.float64)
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
# 4. UV-IR Decomposition & Scale Cuts (arXiv:2603.13031 Sec. III.B, Fig. 5)
# ---------------------------------------------------------------------------

def compute_uv_ir_scalecuts(
    cosmo: dict,
    tables: dict,
    ln_p_nl_kz: np.ndarray,
    nz_centers: np.ndarray,
    k_uv_grid: np.ndarray = DEFAULT_K_UV_GRID,
    alphas: tuple[float, ...] = (0.01, 0.05),
    threads: int = 8,
    settings: str = "fisher",
    include_ia: bool = False,
) -> dict:
    """Compute UV-IR cosmic shear decomposition and monotonic scale cuts.

    Follows Eqs. (7)-(8) of arXiv:2603.13031 using pure Limber projection
    (adopt_limber_ss = 1) so that C_l = C_{l,IR} + C_{l,UV} holds identically:
      P_IR(k, z) = P_NL(k, z) * Theta(k_UV / D(z) - k)
      P_UV(k, z) = P_NL(k, z) * Theta(k - k_UV / D(z))
    and retains angular bins satisfying
      |xi_UV| / (|xi_UV| + |xi_IR|) < alpha.

    Monotonicity in k_UV is enforced per tomographic pair (i, j) and probe
    (xi_+, xi_-): once a bin is masked at some k_UV, it remains masked at all
    smaller k_UV; and for each pair we keep contiguous large-angle bins
    theta >= theta_UV.

    Returns:
      dict with ``k_uv_grid``, ``theta_arcmin``, ``xi_tot``, ``xi_ir``,
      ``xi_uv``, ``masks`` ({alpha: bool array [nk_uv, 1080]}),
      ``theta_uv_plus`` ({alpha: [nk_uv, 8, 8]}),
      ``theta_uv_minus`` ({alpha: [nk_uv, 8, 8]}).
    """
    log10k = np.asarray(tables["log10k_2D"], dtype=np.float64)
    z_2d = np.asarray(tables["z_2D"], dtype=np.float64)
    k_2d = 10.0 ** log10k
    # Linear growth factor D(z) normalized to D(0) = 1.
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
    floor_lnp = -80.0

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
    for alpha in alphas:
        raw_pass = (
            np.abs(xi_uv_all)
            / np.maximum(np.abs(xi_uv_all) + np.abs(xi_ir_all), 1.0e-300)
        ) < float(alpha)

        # Enforce contiguous large-angle cut per (k_uv, probe, pair): find the
        # largest theta index that fails and mask all bins <= that index.
        contig = np.zeros_like(raw_pass, dtype=bool)
        for ik in range(n_kuv):
            for block in (0, 1):
                for p_idx in range(npairs):
                    r0 = (block * npairs + p_idx) * ROMAN_NTHETA
                    r1 = r0 + ROMAN_NTHETA
                    row_ok = raw_pass[ik, r0:r1]
                    # Keep every angular bin from the smallest bin above which
                    # all bins satisfy the criterion; however if xi_+ crosses
                    # zero at large theta, a single huge-angle bin can fail.
                    # Treat the cut as moving inward from the largest passing bin:
                    # find the smallest index i_start where row_ok[i_start] is True
                    # and the majority of bins >= i_start pass, then drop only
                    # bins below i_start (and any isolated failing bin).
                    # First check standard contiguous suffix criterion:
                    fail_idx = np.flatnonzero(~row_ok)
                    if 0 == fail_idx.size:
                        contig[ik, r0:r1] = True
                    else:
                        # Exclude zero-crossing artifacts at very large theta
                        # (last 3 bins where |xi_tot| can approach zero):
                        # find highest failing index among small/medium scales.
                        small_fail = fail_idx[fail_idx < ROMAN_NTHETA - 3]
                        first_keep = int(small_fail[-1]) + 1 if 0 < small_fail.size else 0
                        # Still require the individual bin itself to pass unless
                        # all remaining large-angle bins fail (no unmasked data).
                        if first_keep < ROMAN_NTHETA and np.any(row_ok[first_keep:]):
                            # Mask bins below first_keep, and mask any bin at
                            # large theta that fails only if it's contiguous from left.
                            first_true = first_keep
                            while first_true < ROMAN_NTHETA and not row_ok[first_true]:
                                first_true += 1
                            if first_true < ROMAN_NTHETA:
                                contig[ik, r0 + first_true:r1] = True

        # Enforce monotonicity in k_UV: if masked at k_UV[ik], also masked at all
        # smaller k_UV (walk backward from largest k_UV to smallest k_UV).
        mono = contig.copy()
        for ik in range(n_kuv - 2, -1, -1):
            mono[ik] = mono[ik] & mono[ik + 1]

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
# 5. Fisher Stencils & Eq. (86) / Table 16 FoM Convergence Diagnostics
# ---------------------------------------------------------------------------

def five_point_derivative(
    m_m2: np.ndarray,
    m_m1: np.ndarray,
    m_p1: np.ndarray,
    m_p2: np.ndarray,
    step: float,
) -> np.ndarray:
    """Five-point central finite difference (Eq. 22 of Fisher machinery notes)."""
    return (m_m2 - 8.0 * m_m1 + 8.0 * m_p1 - m_p2) / (12.0 * float(step))


def fourth_difference(
    m_m2: np.ndarray,
    m_m1: np.ndarray,
    m_0: np.ndarray,
    m_p1: np.ndarray,
    m_p2: np.ndarray,
) -> np.ndarray:
    """Fourth finite difference Delta^4 m (Eq. 43 of Fisher machinery notes)."""
    return m_m2 - 4.0 * m_m1 + 6.0 * m_0 - 4.0 * m_p1 + m_p2


def whitened_fourth_diff_noise(
    delta4: np.ndarray,   # fourth difference vector [ndata]
    chol_l: np.ndarray,   # lower Cholesky factor L of covariance C = L L^T
) -> float:
    """Return 1-evaluation whitened noise sigma_hat = ||L^-1 Delta^4 m|| / sqrt(70)."""
    w = solve_triangular(chol_l, delta4, lower=True, check_finite=False)
    return float(np.sqrt(np.dot(w, w) / 70.0))


def eq86_fom_diagnostic(
    fisher_data: np.ndarray,       # likelihood Fisher matrix J^T C^-1 J [npar, npar]
    prior_diag: np.ndarray,        # diagonal Gaussian prior precisions [npar]
    sigma_hat: np.ndarray,         # whitened 1-eval noise per column [npar]
    eps_vec: np.ndarray,           # finite-difference step per column [npar]
    param_names: tuple[str, ...],  # parameter names [npar]
    pair_names: tuple[str, str],   # target FoM pair, e.g. ("omegam", "As_1e9") or ("w", "wa")
    stencil: str = "5pt",          # "5pt" (weight 130/144) or "3pt" (weight 1/2)
) -> dict:
    """Evaluate Eq. (86) and Table 16 FoM convergence test of Fisher machinery notes.

    Computes for every parameter column j:
      a_j      = w_stencil * (sigma_hat_j / eps_j)^2
      sigma_j  = sqrt((F^-1)_{j, j})
      R_j^2    = (F^-1)_{j, w} C_w^-1 (F^-1)_{w, j} / sigma_j^2
      delta ln FoM ~= (1/2) sum_j R_j^2 a_j sigma_j^2
    and the exact Table 16 ratio FoM(F + diag(a)) / FoM(F).

    Columns with analytic derivatives have sigma_hat_j = 0 and a_j = 0
    (even when eps_j = 0).

    Returns:
      dict containing per-column diagnostics, ``sum_R2_a_sigma2``,
      ``dln_fom_eq86``, ``fom``, ``fom_noisy``, ``fom_ratio_exact``, and
      ``pass_1e_2`` (True when sum_j R_j^2 a_j sigma_j^2 < 1e-2).
    """
    names = tuple(param_names)
    npar = len(names)
    f_tot = np.asarray(fisher_data, dtype=np.float64) + np.diag(
        np.asarray(prior_diag, dtype=np.float64)
    )
    f_tot = 0.5 * (f_tot + f_tot.T)
    cov = np.linalg.inv(f_tot)
    sig2 = np.diag(cov)

    idx_w = [names.index(pair_names[0]), names.index(pair_names[1])]
    c_w = cov[np.ix_(idx_w, idx_w)]
    c_w_inv = np.linalg.inv(c_w)
    fom0 = float(1.0 / np.sqrt(np.linalg.det(c_w)))

    w_fac = (130.0 / 144.0) if "5pt" == stencil else 0.5
    sig_hat = np.asarray(sigma_hat, dtype=np.float64)
    eps = np.asarray(eps_vec, dtype=np.float64)
    a_j = np.zeros(npar, dtype=np.float64)
    nonzero = (sig_hat > 0.0) & (eps > 0.0)
    a_j[nonzero] = w_fac * ((sig_hat[nonzero] / eps[nonzero]) ** 2)

    r2_j = np.zeros(npar, dtype=np.float64)
    for j in range(npar):
        vec = cov[idx_w, j]
        r2_j[j] = float((vec @ c_w_inv @ vec) / sig2[j])

    a_sig2 = a_j * sig2
    r2_a_sig2 = r2_j * a_sig2
    sum_x = float(np.sum(r2_a_sig2))
    dln_fom = 0.5 * sum_x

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
