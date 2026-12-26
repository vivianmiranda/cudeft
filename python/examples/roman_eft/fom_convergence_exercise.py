"""Predict how derivative noise inflates the Fisher figure of merit of Roman.

A Fisher forecast needs the derivatives of the shear vector with respect to
every parameter. Each evaluation of the model carries small numerical
errors: the tolerances of integrals, the interpolation of tables, grids
that change with the parameters. A finite difference divides them by the
step, and the noise then inflates the figure of merit (FoM). The script
measures the noise of each column and predicts the inflation, for five
configurations of the accuracy of CosmoLike and CAMB:

  mcmc               = the named setting "mcmc" of cosmolike-core, the
                       fast one. With FKEM shear (the default of this
                       script) its early exit stops the FKEM calculation of
                       a pair of bins once FKEM and Limber agree within
                       2e-4, and uses Limber above. Two points of a stencil
                       can stop at different multipoles, which puts a step
                       into the derivative;
  fisher             = the named setting "fisher": denser tables and
                       quadrature, and every early exit off (tolerance 0);
  fisher_step_half   = fisher with half the steps;
  fisher_step_double = fisher with double the steps;
  refined_boost3     = fisher with higher accuracy, the reference.

For each one, it computes five-point derivatives of the 1080-entry shear
vector around the fiducial model (Table I of arXiv:2603.13031, with
w_0 = -1, w_a = 0 and mnu = 0 of this code), the noise of each column,
sigma_hat_j = |L^-1 Delta^4 m_j| / sqrt(70), and the predicted inflation

    delta ln FoM ~= (1/2) sum_j R_j^2 a_j sigma_j^2,
    R_j^2 = C_jw C_w^-1 C_wj / sigma_j^2,
    a_j   = (130 / 144) (sigma_hat_j / eps_j)^2.

L is the Cholesky factor of the covariance of the data, Delta^4 m_j the
fourth difference of the stencil of parameter j, eps_j its step, C the
inverse of the Fisher matrix with the priors, sigma_j^2 = C_jj, and w the
pair of the FoM (not w_0): C_w is the 2 x 2 block of C of the pair and C_jw
row j of C in its two columns. roman_eft_common.eq86_fom_diagnostic
explains each term.

Two pairs get a FoM: (Omega_m, A_s) with A_s, Omega_m and the nuisance
parameters free, and (w_0, w_a) with the seven cosmological parameters and
the nuisance parameters free. The test passes if
sum_j R_j^2 a_j sigma_j^2 < 1e-2: a predicted inflation below 0.5%.

The Terms of roman_eft_common.py define Limber, FKEM, HMCode2020 and LCDM.
python/examples/roman_eft/README.md, section Fisher FoM convergence test,
explains the method and gives the results.

Usage
-----
  python fom_convergence_exercise.py --threads 8 --out fom_convergence.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve_triangular

from roman_eft_common import (
    ROMAN_FIDUCIAL_A1,
    ROMAN_FIDUCIAL_COSMO,
    ROMAN_FIDUCIAL_ETA1,
    ROMAN_NSOURCE,
    ROMAN_SIGMA_DZ,
    ROMAN_SIGMA_M,
    RomanShearEngine,
    build_roman_source_nz,
    compute_ee2_boost,
    compute_roman_shear_covariance,
    eq86_fom_diagnostic,
    five_point_derivative,
    fourth_difference,
    has_euclidemu2,
    shear_calibration_jacobian,
    whitened_fourth_diff_noise,
)


# The steps of the five-point derivatives, in the units of the parameters;
# each configuration multiplies them by its step_scale. The steps of the
# cosmological parameters are 1.5 to 3 percent of their fiducial values; w_a,
# whose fiducial value is 0, takes 0.06.
FISHER_STEPS = {
    "As_1e9": 0.05,  # 10^9 A_s
    "omegam": 0.008,  # Omega_m
    "ns": 0.015,  # n_s
    "H0": 1.5,  # H_0 [km/s/Mpc]
    "omegab": 0.00125,  # Omega_b
    "w": 0.03,  # w_0
    "wa": 0.06,  # w_a
    "a1": 0.05,  # NLA amplitude a_1
    "eta1": 0.05,  # NLA exponent eta_1
    "dz": 0.002,  # each photo-z shift Delta z_i
}

# Gaussian prior widths on the three extra cosmological parameters varied in
# the w0-wa FoM convergence check (shear alone weakly constrains them).
PRIOR_SIGMA_NS = 0.04      # prior width on n_s
PRIOR_SIGMA_H0 = 5.0       # prior width on H_0 [km/s/Mpc]
PRIOR_SIGMA_OMEGAB = 0.005 # prior width on Omega_b


def _build_camb_tables(cosmo, camb_settings_obj, use_ee2=False, ee2_emu=None):
    """Run CAMB through cosmolike-core, and optionally build ln P_EE2.

    With use_ee2, the nonlinear spectrum is P_EE2 = P_L B_EE2, the linear
    spectrum of CAMB times the boost of EuclidEmulator2
    (roman_eft_common.compute_ee2_boost). Without it the engine keeps the
    nonlinear table of CAMB, HMCode2020.

    Arguments:
      cosmo             = cosmology dictionary with every key of
                          ROMAN_FIDUCIAL_COSMO.
      camb_settings_obj = CambSettings of the run.
      use_ee2           = True: also return ln P_EE2.
      ee2_emu           = a euclidemu2.PyEuclidEmulator for use_ee2, or None
                          to build one at each call.

    Returns:
      (tables, ln_p_nl): the dictionary of get_camb_cosmology, and
      ln P_EE2 [nk, nz] on its grid, or None without use_ee2.

    Raises:
      ModuleNotFoundError with use_ee2 and without euclidemu2.
    """
    import cosmolike_core as cl

    tables = cl.get_camb_cosmology(
        omegam=cosmo["omegam"],
        omegab=cosmo["omegab"],
        H0=cosmo["H0"],
        ns=cosmo["ns"],
        As_1e9=cosmo["As_1e9"],
        w=cosmo["w"],
        wa=cosmo["wa"],
        mnu=cosmo["mnu"],
        settings=camb_settings_obj,
    )
    # ln P_L of the tables is flat with z fastest: reshape gives [nk, nz].
    # The boost is [nz, nk], so its transpose matches.
    ln_p_nl = None
    if use_ee2:
        k_h = 10.0 ** tables["log10k_2D"]
        z_2d = tables["z_2D"]
        nk, nz = k_h.size, z_2d.size
        ln_p_lin = tables["lnP_linear"].reshape((nk, nz), order="C")
        boost_zk = compute_ee2_boost(cosmo, k_h, z_2d, emulator=ee2_emu)
        ln_p_nl = ln_p_lin + np.log(boost_zk.T)
    return tables, ln_p_nl


def run_setting_fisher(
    label: str,                      # name of the configuration
    cl_settings: str,                # named setting
    camb_overrides: dict,            # CambSettings fields to replace
    cl_overrides: dict,              # native CosmoLike controls
    nz_centers: np.ndarray,          # n(z) [400, 9]
    chol_l: np.ndarray,              # Cholesky factor [ndata, ndata]
    threads: int = 8,                # number of CosmoLike threads
    step_scale: float = 1.0,         # factor of every step
    include_w0wa: bool = True,       # True: seven cosmological parameters
    use_ee2: bool = False,           # True: P_EE2 as P_NL
    adopt_limber_ss: int = 0,        # 1: Limber shear; 0: FKEM
    mask: np.ndarray | None = None,  # kept entries [1080], or None
    camb_cache: dict | None = None,  # shared CAMB cache, or None
) -> dict:
    """Compute the Fisher matrix of one configuration and its noise tests.

    The steps:
      1. The CAMB settings of the named setting cl_settings, with the fields
         of camb_overrides replaced, and a RomanShearEngine with the native
         setting cl_settings and the controls cl_overrides.
      2. The shear vector at the fiducial model.
      3. The Jacobian [ndata, npar], column by column: the m_i analytic;
         a_1, eta_1 and Delta z_i by five-point stencils at the fiducial
         cosmology; the cosmological parameters by five-point stencils with
         a CAMB run at each point. Each stencil column also gets its noise
         sigma_hat_j.
      4. The Fisher matrix F = (L^-1 J)^T (L^-1 J), and the Gaussian priors
         of the README section The survey and the parameters.
      5. The noise test of the FoM of (Omega_m, A_s) on the LCDM block of
         F and, with include_w0wa, of the FoM of (w_0, w_a) on all of F.

    The CAMB cache. camb_cache maps (the CAMB settings, use_ee2, the
    cosmology rounded to 12 decimals) to the result of _build_camb_tables.
    Configurations with the same CAMB settings share the fiducial point,
    and their stencils share the points that coincide, such as +h of
    fisher and +2 (h/2) of fisher_step_half.

    Side effects: creates a RomanShearEngine, which replaces the native
    model of cosmolike-core, and adds every CAMB result it computes to
    camb_cache.

    Arguments:
      label           = name of the configuration in the results.
      cl_settings     = named setting: "mcmc", "fisher" or "post".
      camb_overrides  = CambSettings fields that replace those of
                        cl_settings.
      cl_overrides    = native CosmoLike controls of the engine, such as
                        accuracy_boost.
      nz_centers      = n(z) table [400, 9].
      chol_l          = lower Cholesky factor of the covariance of the kept
                        entries [ndata, ndata].
      threads         = number of CosmoLike threads.
      step_scale      = factor of every step of FISHER_STEPS.
      include_w0wa    = True: n_s, H_0, Omega_b, w_0 and w_a vary too, and
                        the FoM of (w_0, w_a) is computed.
      use_ee2         = True: P_EE2 as P_NL; False: HMCode2020.
      adopt_limber_ss = 1: Limber shear; 0: FKEM below lmax_nonlimber.
      mask            = bool [1080] of the kept entries, or None for all.
      camb_cache      = dictionary shared by the calls, or None for no
                        cache.

    Returns:
      dict with label, cl_settings, step_scale, adopt_limber_ss, use_ee2,
      elapsed_s (the time [s]), FoM_OmAs_LCDM (the dictionary of
      eq86_fom_diagnostic for (Omega_m, A_s)) and, with include_w0wa,
      FoM_w0wa (the same for (w_0, w_a)).

    Raises:
      ModuleNotFoundError with use_ee2 and without euclidemu2.
    """
    import cosmolike_core as cl

    # 1. The CAMB settings: every field of the named setting, then the
    # overrides. camb_cfg_key, a sorted tuple of the fields, enters the key
    # of the cache.
    t0 = time.perf_counter()
    base_camb = cl.camb_settings(cl_settings)
    camb_kw = {
        "explicit_accuracy": base_camb.explicit_accuracy,
        "AccuracyBoost": base_camb.AccuracyBoost,
        "CAMBAccuracyBoost": base_camb.CAMBAccuracyBoost,
        "CLAccuracyBoost": base_camb.CLAccuracyBoost,
        "lAccuracyBoost": base_camb.lAccuracyBoost,
        "lens_potential_accuracy": base_camb.lens_potential_accuracy,
        "kmax": base_camb.kmax,
        "k_per_logint": base_camb.k_per_logint,
        "pk_z_refinement": base_camb.pk_z_refinement,
    }
    camb_kw.update(camb_overrides)
    camb_cfg = cl.CambSettings(**camb_kw)
    camb_cfg_key = tuple(sorted(camb_kw.items()))

    ee2_emu = None
    if use_ee2:
        import euclidemu2 as ee2
        ee2_emu = ee2.PyEuclidEmulator() if hasattr(ee2, "get_boost2") else None

    def _get_camb_cached(c_dict):
        """Return the CAMB tables of a cosmology, from camb_cache if there.

        Arguments:
          c_dict = cosmology dictionary.

        Returns:
          (tables, ln_p_nl) of _build_camb_tables.
        """
        key = (
            camb_cfg_key,
            bool(use_ee2),
            tuple((k, round(float(c_dict[k]), 12)) for k in ("omegam", "omegab", "H0", "ns", "As_1e9", "w", "wa", "mnu")),
        )
        if camb_cache is not None and key in camb_cache:
            return camb_cache[key]
        res = _build_camb_tables(c_dict, camb_cfg, use_ee2=use_ee2, ee2_emu=ee2_emu)
        if camb_cache is not None:
            camb_cache[key] = res
        return res

    engine = RomanShearEngine(
        nz_centers=nz_centers,
        threads=threads,
        settings=cl_settings,
        adopt_limber_ss=adopt_limber_ss,
        **cl_overrides,
    )

    # The parameters, in the order of the columns: the cosmological ones,
    # a_1, eta_1, Delta z_1 to Delta z_8 and m_1 to m_8.
    cosmo_names = (
        ("As_1e9", "omegam", "ns", "H0", "omegab", "w", "wa")
        if include_w0wa
        else ("As_1e9", "omegam")
    )
    dz_names = tuple(f"dz_{i + 1}" for i in range(ROMAN_NSOURCE))
    m_names = tuple(f"m_{i + 1}" for i in range(ROMAN_NSOURCE))
    param_names = cosmo_names + ("a1", "eta1") + dz_names + m_names
    npar = len(param_names)

    # 2. The shear vector at the fiducial model. keep selects the entries of
    # the vector; ndata of them enter the Jacobian.
    fid_cosmo = dict(ROMAN_FIDUCIAL_COSMO)
    fid_tables, fid_lnpnl = _get_camb_cached(fid_cosmo)
    engine.install_cosmology_tables(fid_cosmo, fid_tables, ln_p_nonlinear_kz=fid_lnpnl)
    xi_fid = engine.evaluate_xi()

    keep = np.ones(1080, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    ndata = int(np.count_nonzero(keep))
    jac = np.zeros((ndata, npar), dtype=np.float64)
    sigma_hat = np.zeros(npar, dtype=np.float64)
    eps_vec = np.zeros(npar, dtype=np.float64)

    # 3. The Jacobian [ndata, npar], its noise sigma_hat and the steps eps.
    # Analytic shear calibration columns (zero numerical stencil noise).
    # They have no stencil, so sigma_hat = eps = 0.
    jac_m_full = shear_calibration_jacobian(xi_fid)
    for ib in range(ROMAN_NSOURCE):
        col = param_names.index(f"m_{ib + 1}")
        jac[:, col] = jac_m_full[keep, ib]
        sigma_hat[col] = 0.0
        eps_vec[col] = 0.0

    # The nuisance parameters at the fiducial cosmology: only the arguments
    # of evaluate_xi change, so CAMB does not run. One iteration fills one
    # column, from the points at -2h, -h, +h and +2h, and its noise.
    for pname in ("a1", "eta1") + dz_names:
        col = param_names.index(pname)
        base_step = FISHER_STEPS["dz"] if pname.startswith("dz_") else FISHER_STEPS[pname]
        h = float(base_step) * float(step_scale)
        eps_vec[col] = h
        evals = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            a1 = ROMAN_FIDUCIAL_A1 + (mult * h if "a1" == pname else 0.0)
            eta1 = ROMAN_FIDUCIAL_ETA1 + (mult * h if "eta1" == pname else 0.0)
            dz = np.zeros(ROMAN_NSOURCE, dtype=np.float64)
            if pname.startswith("dz_"):
                dz[int(pname.split("_")[1]) - 1] = mult * h
            evals.append(engine.evaluate_xi(a1=a1, eta1=eta1, dz_source=dz)[keep])
        jac[:, col] = five_point_derivative(evals[0], evals[1], evals[2], evals[3], h)
        d4 = fourth_difference(evals[0], evals[1], xi_fid[keep], evals[2], evals[3])
        sigma_hat[col] = whitened_fourth_diff_noise(d4, chol_l)

    # Cosmology parameters (five-point stencil around fiducial).
    # One iteration: one cosmological parameter. Each point has its own
    # CAMB run, or its entry of the cache.
    for pname in cosmo_names:
        col = param_names.index(pname)
        h = float(FISHER_STEPS[pname]) * float(step_scale)
        eps_vec[col] = h
        evals = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            c_shift = dict(fid_cosmo)
            c_shift[pname] = float(fid_cosmo[pname]) + mult * h
            t_s, lnp_s = _get_camb_cached(c_shift)
            engine.install_cosmology_tables(c_shift, t_s, ln_p_nonlinear_kz=lnp_s)
            evals.append(engine.evaluate_xi()[keep])
        jac[:, col] = five_point_derivative(evals[0], evals[1], evals[2], evals[3], h)
        d4 = fourth_difference(evals[0], evals[1], xi_fid[keep], evals[2], evals[3])
        sigma_hat[col] = whitened_fourth_diff_noise(d4, chol_l)

    # 4. Assemble Cholesky-whitened Fisher matrix.
    # w_jac = L^-1 J holds the whitened columns, so
    # F = w_jac^T w_jac = J^T Sigma^-1 J. The docstring of
    # whitened_fourth_diff_noise in roman_eft_common.py explains whitening.
    w_jac = solve_triangular(chol_l, jac, lower=True, check_finite=False)
    f_data = w_jac.T @ w_jac

    # The Gaussian priors, as precisions 1/sigma^2: sigma = 0.002 on each
    # Delta z_i and 0.005 on each m_i; with include_w0wa also PRIOR_SIGMA_NS
    # on n_s, PRIOR_SIGMA_H0 on H_0 and PRIOR_SIGMA_OMEGAB on Omega_b, three
    # parameters that cosmic shear alone barely constrains.
    prior_diag_full = np.zeros(npar, dtype=np.float64)
    for ib in range(ROMAN_NSOURCE):
        prior_diag_full[param_names.index(f"dz_{ib + 1}")] = 1.0 / (ROMAN_SIGMA_DZ ** 2)
        prior_diag_full[param_names.index(f"m_{ib + 1}")] = 1.0 / (ROMAN_SIGMA_M ** 2)
    if include_w0wa:
        prior_diag_full[param_names.index("ns")] = 1.0 / (PRIOR_SIGMA_NS ** 2)
        prior_diag_full[param_names.index("H0")] = 1.0 / (PRIOR_SIGMA_H0 ** 2)
        prior_diag_full[param_names.index("omegab")] = 1.0 / (PRIOR_SIGMA_OMEGAB ** 2)

    # 5. The FoM of (Omega_m, A_s) uses the LCDM block of F: A_s, Omega_m and
    # the nuisance parameters, the free parameters of the paper. Taking the
    # block of F fixes n_s, H_0, Omega_b, w_0 and w_a.
    lcdm_names = ("As_1e9", "omegam", "a1", "eta1") + dz_names + m_names
    lcdm_idx = [param_names.index(nm) for nm in lcdm_names]
    diag_omas = eq86_fom_diagnostic(
        f_data[np.ix_(lcdm_idx, lcdm_idx)],
        prior_diag_full[lcdm_idx],
        sigma_hat[lcdm_idx],
        eps_vec[lcdm_idx],
        lcdm_names,
        pair_names=("omegam", "As_1e9"),
        stencil="5pt",
    )

    result = {
        "label": label,
        "cl_settings": cl_settings,
        "step_scale": float(step_scale),
        "adopt_limber_ss": int(adopt_limber_ss),
        "use_ee2": bool(use_ee2),
        "elapsed_s": float(time.perf_counter() - t0),
        "FoM_OmAs_LCDM": diag_omas,
    }
    # The FoM of (w_0, w_a), with every parameter free.
    if include_w0wa:
        diag_w0wa = eq86_fom_diagnostic(
            f_data,
            prior_diag_full,
            sigma_hat,
            eps_vec,
            param_names,
            pair_names=("w", "wa"),
            stencil="5pt",
        )
        result["FoM_w0wa"] = diag_w0wa
    return result


def main():
    """Run the five configurations and write the results.

    The options:
      --threads         = number of CosmoLike threads;
      --cov-cache       = the covariance cache, read or written relative to
                          the working folder (roman_eft_pca.py reads a
                          relative path inside its --out-dir);
      --out             = the JSON file of the results;
      --adopt-limber-ss = 0: FKEM below lmax_nonlimber; 1: Limber;
      --use-ee2         = P_EE2 as P_NL, and only the FoM of
                          (Omega_m, A_s).

    Side effects: writes --out after each configuration and at the end,
    writes the covariance cache when it computes the covariance, and prints
    one line per configuration.

    Returns:
      None.
    """
    parser = argparse.ArgumentParser(
        description="Verify Fisher FoM derivative-noise convergence for Roman cosmic shear."
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cov-cache", default="roman_shear_cov.npz")
    parser.add_argument("--out", default="fom_convergence.json")
    parser.add_argument(
        "--adopt-limber-ss",
        type=int,
        default=0,
        choices=(0, 1),
        help="0 = FKEM non-Limber below lmax_nonlimber (default), 1 = Limber.",
    )
    parser.add_argument(
        "--use-ee2",
        action="store_true",
        help="Use EuclidEmulator2 instead of HMCode2020 (LambdaCDM Om, As only).",
    )
    args = parser.parse_args()

    # Refuse silent fallback if --use-ee2 was requested without euclidemu2.
    if args.use_ee2 and not has_euclidemu2():
        raise RuntimeError(
            "euclidemu2 is required when --use-ee2 is specified "
            "(no silent fallback to HMCode2020)."
        )
    use_ee2 = bool(args.use_ee2)
    include_w0wa = not use_ee2

    # The sources, the covariance (the cache path as given, relative to the
    # working folder) and its lower Cholesky factor L.
    nz = build_roman_source_nz()
    cov_data = compute_roman_shear_covariance(
        threads=args.threads,
        nz_centers=nz,
        cache_path=args.cov_cache,
    )
    cov = cov_data["covariance"]
    chol_l = np.linalg.cholesky(cov)

    # The configurations: (label, named setting, CAMB overrides, CosmoLike
    # overrides, step scale). refined_boost3, the reference, is fisher with
    # these controls raised (the value of fisher in brackets):
    #   - CAMBAccuracyBoost 2.5 (2.0): the accuracy boost of CAMB itself;
    #   - CLAccuracyBoost 3.0 (2.0): the number of k and z nodes of the
    #     power tables that CAMB fills for CosmoLike;
    #   - k_per_logint 75 (50): the CAMB samples per log interval of k;
    #   - kmax 22.5 1/Mpc (15): the largest k that CAMB computes;
    #   - accuracy_boost 3.0 (2.0): the sizes of the internal tables of
    #     CosmoLike;
    #   - integration_accuracy 2 (1): the quadrature level of CosmoLike.
    configs = [
        ("mcmc", "mcmc", {}, {}, 1.0),
        ("fisher", "fisher", {}, {}, 1.0),
        ("fisher_step_half", "fisher", {}, {}, 0.5),
        ("fisher_step_double", "fisher", {}, {}, 2.0),
        (
            "refined_boost3",
            "fisher",
            {"CAMBAccuracyBoost": 2.5, "CLAccuracyBoost": 3.0, "k_per_logint": 75, "kmax": 22.5},
            {"accuracy_boost": 3.0, "integration_accuracy": 2},
            1.0,
        ),
    ]

    # One iteration: one configuration. The CAMB cache is shared by all.
    # After each one the script prints one line and writes the JSON, so a
    # stopped run keeps the finished configurations. "Eq. 86" and
    # "Table 16" in the printed title name the noise test of
    # eq86_fom_diagnostic (its docstring explains the labels).
    results = []
    camb_cache = {}
    print("=== Roman Cosmic Shear FoM Derivative-Noise Convergence Exercise ===", flush=True)
    for label, preset, camb_ov, cl_ov, sscale in configs:
        res = run_setting_fisher(
            label=label,
            cl_settings=preset,
            camb_overrides=camb_ov,
            cl_overrides=cl_ov,
            nz_centers=nz,
            chol_l=chol_l,
            threads=args.threads,
            step_scale=sscale,
            include_w0wa=include_w0wa,
            use_ee2=use_ee2,
            adopt_limber_ss=args.adopt_limber_ss,
            camb_cache=camb_cache,
        )
        results.append(res)
        d_om = res["FoM_OmAs_LCDM"]
        line = (
            f"  {label:20s} ({res['elapsed_s']:5.1f}s) | "
            f"Om-As FoM={d_om['fom']:9.2f} sum={d_om['sum_R2_a_sigma2']:.2e} "
            f"dlnFoM={d_om['dln_fom_eq86']:.2e} ratio={d_om['fom_ratio_exact']:.6f} "
            f"[{'PASS' if d_om['pass_1e_2'] else 'FAIL'}]"
        )
        if include_w0wa:
            d_w = res["FoM_w0wa"]
            line += (
                f" | w0-wa FoM={d_w['fom']:7.2f} sum={d_w['sum_R2_a_sigma2']:.2e} "
                f"dlnFoM={d_w['dln_fom_eq86']:.2e} ratio={d_w['fom_ratio_exact']:.6f} "
                f"[{'PASS' if d_w['pass_1e_2'] else 'FAIL'}]"
            )
        print(line, flush=True)
        os.makedirs(Path(args.out).parent or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "adopt_limber_ss": int(args.adopt_limber_ss),
                    "use_ee2": use_ee2,
                    "runs": results,
                },
                fh,
                indent=2,
            )

    # Compare FoM drift relative to refined_boost3 reference.
    # relative_to_refined holds |FoM / FoM_ref - 1| of each configuration,
    # with refined_boost3, the last one, as the reference.
    ref = results[-1]
    summary = {
        "adopt_limber_ss": int(args.adopt_limber_ss),
        "use_ee2": use_ee2,
        "runs": results,
        "relative_to_refined": {},
    }
    for r in results:
        dr_om = abs(r["FoM_OmAs_LCDM"]["fom"] / ref["FoM_OmAs_LCDM"]["fom"] - 1.0)
        entry = {"OmAs_rel_diff": float(dr_om)}
        if include_w0wa:
            dr_w = abs(r["FoM_w0wa"]["fom"] / ref["FoM_w0wa"]["fom"] - 1.0)
            entry["w0wa_rel_diff"] = float(dr_w)
        summary["relative_to_refined"][r["label"]] = entry

    os.makedirs(Path(args.out).parent or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved FoM convergence results to {args.out}")


if __name__ == "__main__":
    main()
