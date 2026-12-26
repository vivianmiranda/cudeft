"""Roman cosmic-shear Fisher FoM convergence exercise (Eq. 86 & Table 16).

Demonstrates why Roman real-space cosmic shear Fisher forecasts adopt the
``roman_real`` Fisher numerical settings (``cosmolike_core`` preset
``"fisher"``) instead of the ``"mcmc"`` settings, and proves FoM stability
against a refined higher-accuracy setting and step-size halving/doubling.

For each setting, this script evaluates five-point central-difference
derivatives of the 1080-element Roman cosmic shear vector around the
fiducial cosmology of arXiv:2603.13031 Table I, computes the whitened
fourth-difference noise sigma_hat_j = ||L^-1 Delta^4 m_j|| / sqrt(70)
and the Eq. (86) / Table 16 FoM convergence budget:

    delta ln FoM ~= (1/2) sum_j R_j^2 a_j sigma_j^2,
    R_j^2 = (F^-1)_{j,w} C_w^-1 (F^-1)_{w,j} / sigma_j^2,
    a_j   = (130 / 144) (sigma_hat_j / eps_j)^2,

for both the LambdaCDM target (Omega_m, 10^9 A_s) (matching Table I of
arXiv:2603.13031) and the full w0waCDM dark-energy target (w_0, w_a).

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


# Step sizes for the 5-point finite-difference Fisher stencils (~2-3% relative
# steps matching roman_real/tests/check_fom_convergence.py).
FISHER_STEPS = {
    "As_1e9": 0.05,
    "omegam": 0.008,
    "ns": 0.015,
    "H0": 1.5,
    "omegab": 0.00125,
    "w": 0.03,
    "wa": 0.06,
    "a1": 0.05,
    "eta1": 0.05,
    "dz": 0.002,
}


def _build_camb_tables(cosmo, camb_settings_obj, use_ee2=False, ee2_emu=None):
    """Run CAMB via pip cosmolike-core and optionally apply EE2 nonlinear boost."""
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
    label: str,
    cl_settings: str,
    camb_overrides: dict,
    cl_overrides: dict,
    nz_centers: np.ndarray,
    chol_l: np.ndarray,
    threads: int = 8,
    step_scale: float = 1.0,
    include_w0wa: bool = True,
    use_ee2: bool = False,
    adopt_limber_ss: int = 0,
    mask: np.ndarray | None = None,
    camb_cache: dict | None = None,
) -> dict:
    """Compute the 5-point Fisher matrix and Eq. (86) diagnostics for one setting."""
    import cosmolike_core as cl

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
        ee2_emu = ee2.PyEuclidEmulator()

    def _get_camb_cached(c_dict):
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

    cosmo_names = (
        ("As_1e9", "omegam", "ns", "H0", "omegab", "w", "wa")
        if include_w0wa
        else ("As_1e9", "omegam")
    )
    dz_names = tuple(f"dz_{i + 1}" for i in range(ROMAN_NSOURCE))
    m_names = tuple(f"m_{i + 1}" for i in range(ROMAN_NSOURCE))
    param_names = cosmo_names + ("a1", "eta1") + dz_names + m_names
    npar = len(param_names)

    fid_cosmo = dict(ROMAN_FIDUCIAL_COSMO)
    fid_tables, fid_lnpnl = _get_camb_cached(fid_cosmo)
    engine.install_cosmology_tables(fid_cosmo, fid_tables, ln_p_nonlinear_kz=fid_lnpnl)
    xi_fid = engine.evaluate_xi()

    keep = np.ones(1080, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    ndata = int(np.count_nonzero(keep))
    jac = np.zeros((ndata, npar), dtype=np.float64)
    sigma_hat = np.zeros(npar, dtype=np.float64)
    eps_vec = np.zeros(npar, dtype=np.float64)

    # Analytic shear calibration columns (zero numerical stencil noise).
    jac_m_full = shear_calibration_jacobian(xi_fid)
    for ib in range(ROMAN_NSOURCE):
        col = param_names.index(f"m_{ib + 1}")
        jac[:, col] = jac_m_full[keep, ib]
        sigma_hat[col] = 0.0
        eps_vec[col] = 0.0

    # Nuisance parameters (fixed cosmology: no CAMB re-evaluation!).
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

    # Assemble Cholesky-whitened Fisher matrix.
    w_jac = solve_triangular(chol_l, jac, lower=True, check_finite=False)
    f_data = w_jac.T @ w_jac

    # Priors: photo-z N(0, 0.002), shear calibration N(0, 0.005);
    # weak physical prior on (ns, H0, omegab) in the w0wa exercise only
    # (cosmic shear alone is flat in H0, omegab, ns; Planck-like widths match
    # the lssty1xdesi / roman_real Fisher exercises).
    prior_diag_full = np.zeros(npar, dtype=np.float64)
    for ib in range(ROMAN_NSOURCE):
        prior_diag_full[param_names.index(f"dz_{ib + 1}")] = 1.0 / (ROMAN_SIGMA_DZ ** 2)
        prior_diag_full[param_names.index(f"m_{ib + 1}")] = 1.0 / (ROMAN_SIGMA_M ** 2)
    if include_w0wa:
        prior_diag_full[param_names.index("ns")] = 1.0 / (0.04 ** 2)
        prior_diag_full[param_names.index("H0")] = 1.0 / (5.0 ** 2)
        prior_diag_full[param_names.index("omegab")] = 1.0 / (0.005 ** 2)

    # 1. Roman Table I LambdaCDM subset (As_1e9, omegam, a1, eta1, dz_1..8, m_1..8).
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
    parser = argparse.ArgumentParser(
        description="Verify Eq. (86) / Table 16 FoM convergence for Roman cosmic shear."
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cov-cache", default="roman_shear_cov.npz")
    parser.add_argument("--out", default="fom_convergence.json")
    parser.add_argument(
        "--adopt-limber-ss",
        type=int,
        default=0,
        choices=(0, 1),
        help="0 = FKEM non-Limber below lmax_nonlimber (roman_real default), 1 = Limber.",
    )
    parser.add_argument(
        "--use-ee2",
        action="store_true",
        help="Use EuclidEmulator2 instead of HMCode2020 (LambdaCDM Om, As only).",
    )
    args = parser.parse_args()

    nz = build_roman_source_nz()
    cov_data = compute_roman_shear_covariance(
        threads=args.threads,
        nz_centers=nz,
        cache_path=args.cov_cache,
    )
    cov = cov_data["covariance"]
    chol_l = np.linalg.cholesky(cov)

    use_ee2 = bool(args.use_ee2 and has_euclidemu2())
    include_w0wa = not use_ee2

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

    results = []
    camb_cache = {}
    print("=== Roman Cosmic Shear FoM Convergence Exercise (Eq. 86 & Table 16) ===", flush=True)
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
