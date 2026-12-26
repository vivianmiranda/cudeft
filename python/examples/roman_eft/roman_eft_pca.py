"""Roman cosmic-shear 2-loop EFT PCA, scale cuts (Fig. 5) and chi^2 (Fig. 7).

Reproduces the core results of Saraivanov, Rubira, Miranda & Eifler
(arXiv:2603.13031, "Towards the Two-Loop EFTofLSS in Galaxy Lensing
Surveys") using ``cudeft`` for the one-loop, quadratic counterterm, and
two-loop matter power spectra and the standalone ``cosmolike-core`` pip
interface (without CoCoA) for Roman real-space cosmic shear projections,
analytic covariances, and built-in hydrodynamical baryon suppression ratios.

Pipeline stages
---------------
  1. Survey, analytic Roman 8-bin n(z), and 1080x1080 Gaussian+SSC+cNG
     cosmic shear covariance via ``cosmolike-core``.
  2. UV-IR decomposition and monotonic angular scale cuts theta_UV(k_UV)
     for alpha = 0.01 and alpha = 0.05 -> ``roman_scalecuts.png`` (Fig. 5).
  3. Real-space IR-resummed 1-loop and 2-loop EFT spectra with cudeft at
     the fiducial cosmology and 5-point (As_1e9, Omega_m) Fisher stencils,
     plus exact closed-form calibration of the DMO background counterterms
     c_EE2(z | Theta) -> ``roman_counterterms.png`` (Fig. 2 check).
  4. Smooth 9-node cubic B-spline counterterm basis (z = 0..4, dz = 0.5),
     per-(alpha, k_UV) Fisher PCA, and hydrodynamical simulation-based
     diagonal Gaussian priors (5x variance, zero mean across all 11 built-in
     hydro simulations in cosmolike-core).
  5. Eq. (86) / Table 16 FoM convergence verification on the adopted
     ``fisher`` settings, MAP chi^2(k_UV) for Dark Matter, BAHAMAS-1 and
     OWLS-AGN-1 across EE2, Linear, 1-loop (0/1/5 PCs) and 2-loop (0/1/5 PCs)
     -> ``roman_chi2_kuv.png`` (Fig. 7), plus S_8 forecast biases
     -> ``roman_s8_constraints.png`` (Figs. 8-9 check).

Usage
-----
  python roman_eft_pca.py --device auto --threads 8 --out-dir results
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular

import cudeft
from cudeft.theory.ir_resummation import (
    COUNTERTERM_NAMES_1LOOP,
    COUNTERTERM_NAMES_2LOOP,
    DEFAULT_K_NL,
    DEFAULT_SPLINE_NB,
    DEFAULT_SPLINE_ZMAX,
    DEFAULT_SPLINE_ZMIN,
    apply_uv_completion,
    assemble_eft_pk,
    bspline_basis,
    fit_background_counterterms,
    ir_damping_sigma2,
    ir_resum_piece,
    nowiggle_spectrum,
)

from roman_eft_common import (
    BUILTIN_HYDRO_SIMS,
    DEFAULT_K_UV_GRID,
    ROMAN_FIDUCIAL_A1,
    ROMAN_FIDUCIAL_COSMO,
    ROMAN_FIDUCIAL_ETA1,
    ROMAN_NSOURCE,
    ROMAN_SIGMA_DZ,
    ROMAN_SIGMA_M,
    ROMAN_THETA_MAX_ARCMIN,
    RomanShearEngine,
    build_roman_source_nz,
    compute_ee2_boost,
    compute_roman_shear_covariance,
    compute_uv_ir_scalecuts,
    eq86_fom_diagnostic,
    fetch_baryon_ratios,
    five_point_derivative,
    fourth_difference,
    has_euclidemu2,
    shear_calibration_jacobian,
    whitened_fourth_diff_noise,
)


# Five-point finite-difference step sizes matching Roman Fisher convergence settings.
STEP_AS = 0.02
STEP_OM = 0.004
STEP_A1 = 0.05
STEP_ETA1 = 0.05
STEP_DZ = 0.002

# Counterterm calibration cutoffs at z = 0 [h/Mpc] (arXiv:2603.13031 Sec. II.B).
K_FIT_1LOOP_Z0 = 0.15
K_FIT_2LOOP_Z0 = 0.70
FIT_LAMBDA = 0.01

# Principal component counts plotted in Fig. 7 of arXiv:2603.13031.
NPC_LIST = (0, 1, 5)


def _extend_linear_table(k_in: np.ndarray, p_in: np.ndarray, k_hi: float = 150.0, n_rows: int = 1024):
    """Interpolate P_lin onto a uniform ln k grid covering [1e-4, k_hi] h/Mpc."""
    lnk_in = np.log(k_in)
    lnp_in = np.log(p_in)
    lnk_lo = np.log(1.0e-4)
    lnk_hi = np.log(max(float(k_hi), float(k_in[-1])))
    log_klin = np.linspace(lnk_lo, lnk_hi, int(n_rows))
    slope_lo = (lnp_in[1] - lnp_in[0]) / (lnk_in[1] - lnk_in[0])
    slope_hi = (lnp_in[-1] - lnp_in[-2]) / (lnk_in[-1] - lnk_in[-2])
    log_plin = np.interp(log_klin, lnk_in, lnp_in)
    below = log_klin < lnk_in[0]
    above = log_klin > lnk_in[-1]
    if np.any(below):
        log_plin[below] = lnp_in[0] + slope_lo * (log_klin[below] - lnk_in[0])
    if np.any(above):
        log_plin[above] = lnp_in[-1] + slope_hi * (log_klin[above] - lnk_in[-1])
    return log_klin, log_plin


def _compute_sigma8_from_pk(k_h: np.ndarray, p_lin0_h: np.ndarray) -> float:
    """Compute sigma_8 from P_lin(k, z=0) [k in h/Mpc, P in (Mpc/h)^3]."""
    k_s = np.geomspace(max(1.0e-4, float(k_h[0])), min(10.0, float(k_h[-1])), 2048)
    p_s = np.exp(np.interp(np.log(k_s), np.log(k_h), np.log(p_lin0_h)))
    kr = k_s * 8.0
    w_th = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr ** 3)
    dlnk = np.diff(np.log(k_s))
    trap = np.zeros_like(k_s)
    trap[0] = 0.5 * dlnk[0]
    trap[-1] = 0.5 * dlnk[-1]
    trap[1:-1] = 0.5 * (dlnk[:-1] + dlnk[1:])
    sig2 = float(np.sum(trap * (k_s ** 3) * p_s * (w_th ** 2)) / (2.0 * np.pi * np.pi))
    return float(np.sqrt(sig2))


def compute_cosmo_eft_bundle(
    cosmo: dict,
    camb_settings_obj,
    ee2_emu,
    lambda_cutoff: float = 50.0,
    use_ir_resummation: bool = True,
    device: str = "auto",
    cudeft_epsrel: float = 1.0e-3,
    cudeft_epsabs: float = 5.0e-4,
    cudeft_ncalls_2l: int = 20_000_000,
    precomputed_base: dict | None = None,
) -> dict:
    """Compute CAMB tables, EE2 spectrum, and cudeft 1-loop/2-loop ingredients.

    If ``precomputed_base`` is supplied for an As-only shift from the fiducial
    cosmology, exact analytic scaling (P_L ~ As, P_1 ~ As^2, P_quad ~ As^2,
    P_2 ~ As^3, Sigma^2 ~ As) is used with zero extra cudeft loop evaluations.
    """
    import cosmolike_core as cl

    tables = cl.get_camb_cosmology(
        omegam=cosmo["omegam"],
        omegab=cosmo["omegab"],
        H0=cosmo["H0"],
        ns=cosmo["ns"],
        As_1e9=cosmo["As_1e9"],
        w=cosmo.get("w", -1.0),
        wa=cosmo.get("wa", 0.0),
        mnu=cosmo.get("mnu", 0.0),
        settings=camb_settings_obj,
    )
    k_2d = 10.0 ** np.asarray(tables["log10k_2D"], dtype=np.float64)
    z_2d = np.asarray(tables["z_2D"], dtype=np.float64)
    nk, nz = k_2d.size, z_2d.size

    # Linear spectrum table [nz, nk] in (Mpc/h)^3.
    p_lin_kz = np.exp(np.asarray(tables["lnP_linear"], dtype=np.float64).reshape((nk, nz), order="C"))
    p_lin_zk = np.ascontiguousarray(p_lin_kz.T)
    p_lin0 = p_lin_zk[0]

    # Growth factor D(z) normalized to D(0) = 1.
    g_raw = np.asarray(tables["G"], dtype=np.float64)
    z_g = np.asarray(tables["z_G"], dtype=np.float64)
    d_g = (g_raw / (1.0 + z_g)) / (g_raw[0] / (1.0 + z_g[0]))
    d_z = np.interp(z_2d, z_g, d_g)

    # Nonlinear reference spectrum: EuclidEmulator2 (or HMCode2020 if ee2_emu is None).
    if ee2_emu is not None:
        boost_ee2 = compute_ee2_boost(cosmo, k_2d, z_2d, emulator=ee2_emu)
        p_ee2_zk = p_lin_zk * boost_ee2
    else:
        p_ee2_zk = np.ascontiguousarray(
            np.exp(np.asarray(tables["lnP_nonlinear"], dtype=np.float64).reshape((nk, nz), order="C")).T
        )

    sigma8 = _compute_sigma8_from_pk(k_2d, p_lin0)
    s8_val = sigma8 * np.sqrt(float(cosmo["omegam"]) / 0.3)

    # Loop evaluation grid [h/Mpc]: evaluate loops on a compact 96-node log-k grid
    # spanning [1e-3, 6.0] h/Mpc (well above k_UV/D(z) at every lensing redshift),
    # then spline P_loop / P_lin smoothly onto k_2d. Below 1e-3 h/Mpc loops vanish
    # relative to P_lin; above 6.0 h/Mpc UV completion replaces the EFT spectrum.
    k_loop = np.geomspace(1.0e-3, 6.0, 96)
    lnk_loop = np.log(k_loop)
    lnk_2d = np.log(k_2d)

    if precomputed_base is not None:
        as_ratio = float(cosmo["As_1e9"]) / float(precomputed_base["cosmo"]["As_1e9"])
        p_nw0 = precomputed_base["p_nw0"] * as_ratio
        sigma2_0 = precomputed_base["sigma2_0"] * as_ratio
        loop_full = {
            "1": precomputed_base["loop_full"]["1"] * (as_ratio ** 2),
            "quad": precomputed_base["loop_full"]["quad"] * (as_ratio ** 2),
            "2": precomputed_base["loop_full"]["2"] * (as_ratio ** 3),
        }
        loop_nw = {
            "1": precomputed_base["loop_nw"]["1"] * (as_ratio ** 2),
            "quad": precomputed_base["loop_nw"]["quad"] * (as_ratio ** 2),
            "2": precomputed_base["loop_nw"]["2"] * (as_ratio ** 3),
        }
    else:
        p_nw0 = nowiggle_spectrum(
            k_2d,
            p_lin0,
            omegam=cosmo["omegam"],
            omegab=cosmo["omegab"],
            h=cosmo["H0"] / 100.0,
            ns=cosmo["ns"],
        )
        sigma2_0 = ir_damping_sigma2(k_2d, p_nw0) if use_ir_resummation else 0.0
        k_table_hi = max(150.0, float(k_loop[-1]) + 2.5 * float(lambda_cutoff))
        log_klin, log_plin_full = _extend_linear_table(k_2d, p_lin0, k_hi=k_table_hi, n_rows=1024)
        _, log_plin_nw = _extend_linear_table(k_2d, p_nw0, k_hi=k_table_hi, n_rows=1024)

        loop_full = {}
        loop_nw = {}
        for term in ("1", "quad", "2"):
            nc = cudeft_ncalls_2l if "2" == term else 100_000
            loop_full[term] = cudeft.p_mm(
                lnk_loop,
                log_plin_full,
                log_klin,
                lambda_=float(lambda_cutoff),
                term=term,
                epsrel=float(cudeft_epsrel),
                epsabs=float(cudeft_epsabs),
                epsabs_scale=True,
                n_calls=int(nc),
                device=device,
            )
            if use_ir_resummation:
                loop_nw[term] = cudeft.p_mm(
                    lnk_loop,
                    log_plin_nw,
                    log_klin,
                    lambda_=float(lambda_cutoff),
                    term=term,
                    epsrel=float(cudeft_epsrel),
                    epsabs=float(cudeft_epsabs),
                    epsabs_scale=True,
                    n_calls=int(nc),
                    device=device,
                )
            else:
                loop_nw[term] = loop_full[term].copy()

    # Interpolate each loop term smoothly onto k_2d (zero outside k_loop bounds
    # smoothly at low k where loop/P_lin -> 0; held cleanly in ratio above 6 h/Mpc).
    def _interp_loop(arr_loop):
        out = np.zeros(nk, dtype=np.float64)
        p_lin_on_loop = np.exp(np.interp(lnk_loop, lnk_2d, np.log(p_lin0)))
        ratio_loop = arr_loop / p_lin_on_loop
        in_rng = (k_2d >= k_loop[0]) & (k_2d <= k_loop[-1])
        out[in_rng] = CubicSpline(lnk_loop, ratio_loop)(lnk_2d[in_rng]) * p_lin0[in_rng]
        # Low-k tail: loop / P_lin scales as k^2 (1-loop/quad) or k^4 (2-loop) -> ~0.
        low = k_2d < k_loop[0]
        if np.any(low):
            out[low] = ratio_loop[0] * ((k_2d[low] / k_loop[0]) ** 2) * p_lin0[low]
        high = k_2d > k_loop[-1]
        if np.any(high):
            out[high] = ratio_loop[-1] * p_lin0[high]
        return out

    p1_f0 = _interp_loop(loop_full["1"])
    p1_n0 = _interp_loop(loop_nw["1"])
    pq_f0 = _interp_loop(loop_full["quad"])
    pq_n0 = _interp_loop(loop_nw["quad"])
    p2_f0 = _interp_loop(loop_full["2"])
    p2_n0 = _interp_loop(loop_nw["2"])

    # Redshift-evolved IR-resummed pieces [nz, nk].
    d2 = d_z ** 2
    d4 = d2 ** 2
    d6 = d4 * d2
    sigma2_z = sigma2_0 * d2

    p_nw_zk = p_nw0[None, :] * d2[:, None]
    if use_ir_resummation:
        p_lin_ir1 = ir_resum_piece(p_lin_zk, p_nw_zk, k_2d, sigma2_z, loop_order=1, piece_order=0)
        p_1_ir1 = ir_resum_piece(
            p1_f0[None, :] * d4[:, None], p1_n0[None, :] * d4[:, None],
            k_2d, sigma2_z, loop_order=1, piece_order=1,
        )
        p_lin_ir2 = ir_resum_piece(p_lin_zk, p_nw_zk, k_2d, sigma2_z, loop_order=2, piece_order=0)
        p_1_ir2 = ir_resum_piece(
            p1_f0[None, :] * d4[:, None], p1_n0[None, :] * d4[:, None],
            k_2d, sigma2_z, loop_order=2, piece_order=1,
        )
        p_2_ir2 = ir_resum_piece(
            p2_f0[None, :] * d6[:, None], p2_n0[None, :] * d6[:, None],
            k_2d, sigma2_z, loop_order=2, piece_order=2,
        )
        p_q_ir2 = ir_resum_piece(
            pq_f0[None, :] * d4[:, None], pq_n0[None, :] * d4[:, None],
            k_2d, sigma2_z, loop_order=2, piece_order=2,
        )
    else:
        p_lin_ir1 = p_lin_zk
        p_1_ir1 = p1_f0[None, :] * d4[:, None]
        p_lin_ir2 = p_lin_zk
        p_1_ir2 = p1_f0[None, :] * d4[:, None]
        p_2_ir2 = p2_f0[None, :] * d6[:, None]
        p_q_ir2 = pq_f0[None, :] * d4[:, None]

    # Calibrate DMO background counterterms c_EE2(z | Theta) via Eq. (4).
    c_bg_1l = fit_background_counterterms(
        k_h=k_2d,
        d_z=d_z,
        p_lin_zk=p_lin_ir1,
        p_1loop_zk=p_1_ir1,
        p_ref_zk=p_ee2_zk,
        loop_order=1,
        k_c0=K_FIT_1LOOP_Z0,
        lam=FIT_LAMBDA,
        k_nl=DEFAULT_K_NL,
    )
    c_bg_2l = fit_background_counterterms(
        k_h=k_2d,
        d_z=d_z,
        p_lin_zk=p_lin_ir2,
        p_1loop_zk=p_1_ir2,
        p_ref_zk=p_ee2_zk,
        p_2loop_zk=p_2_ir2,
        p_quad_zk=p_q_ir2,
        loop_order=2,
        k_c0=K_FIT_2LOOP_Z0,
        lam=FIT_LAMBDA,
        k_nl=DEFAULT_K_NL,
    )

    return {
        "cosmo": dict(cosmo),
        "tables": tables,
        "k_2d": k_2d,
        "z_2d": z_2d,
        "d_z": d_z,
        "sigma8": sigma8,
        "S8": float(s8_val),
        "p_lin_zk": p_lin_zk,
        "p_ee2_zk": p_ee2_zk,
        "p_nw0": p_nw0,
        "sigma2_0": sigma2_0,
        "loop_full": loop_full,
        "loop_nw": loop_nw,
        "p_lin_ir1": p_lin_ir1,
        "p_1_ir1": p_1_ir1,
        "p_lin_ir2": p_lin_ir2,
        "p_1_ir2": p_1_ir2,
        "p_2_ir2": p_2_ir2,
        "p_q_ir2": p_q_ir2,
        "c_bg_1l": c_bg_1l,
        "c_bg_2l": c_bg_2l,
    }


def build_eft_lnp_kz(
    bundle: dict,
    loop_order: int,
    k_uv: float,
    delta_c_zk: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble UV-completed ln P_EFT(k, z) in CosmoLike (nk, nz) layout."""
    k_2d = bundle["k_2d"]
    d_z = bundle["d_z"]
    p_ee2 = bundle["p_ee2_zk"]

    if 1 == int(loop_order):
        c_tot = bundle["c_bg_1l"] if delta_c_zk is None else (bundle["c_bg_1l"] + delta_c_zk)
        p_eft = assemble_eft_pk(
            k_2d, bundle["p_lin_ir1"], bundle["p_1_ir1"], c_tot, loop_order=1, k_nl=DEFAULT_K_NL,
        )
    elif 2 == int(loop_order):
        c_tot = bundle["c_bg_2l"] if delta_c_zk is None else (bundle["c_bg_2l"] + delta_c_zk)
        p_eft = assemble_eft_pk(
            k_2d,
            bundle["p_lin_ir2"],
            bundle["p_1_ir2"],
            c_tot,
            p_2loop=bundle["p_2_ir2"],
            p_quad_cudeft=bundle["p_q_ir2"],
            loop_order=2,
            k_nl=DEFAULT_K_NL,
        )
    else:
        raise ValueError(f"loop_order must be 1 or 2, got {loop_order!r}")

    p_uv_done = apply_uv_completion(k_2d, p_eft, p_ee2, float(k_uv) / d_z)
    # Guard strictly positive before log (tiny perturbations in finite diffs
    # never cross zero inside k <= k_UV/D(z) when calibrated to EE2).
    if np.any(0.0 >= p_uv_done):
        p_uv_done = np.maximum(p_uv_done, 1.0e-30)
    return np.ascontiguousarray(np.log(p_uv_done).T, dtype=np.float64)


def fit_hydro_spline_shifts(
    fid_bundle: dict,
    hydro_ratios: dict[str, np.ndarray],
    loop_order: int,
    n_b: int = DEFAULT_SPLINE_NB,
) -> np.ndarray:
    """Fit hydro-induced spline shifts c^B_s for every hydro simulation s.

    Fits counterterms to P_EE2 * S_s on fid_bundle['z_2d'], subtracts the DMO
    background c_EE2(z), evaluates the shift at the n_b spline control
    redshifts z_nodes = linspace(0, 4, n_b), and solves B(z_nodes) c^B = dc.

    Returns:
      float64 array of shape (n_sims, n_ct * n_b).
    """
    z_2d = fid_bundle["z_2d"]
    k_2d = fid_bundle["k_2d"]
    d_z = fid_bundle["d_z"]
    p_ee2 = fid_bundle["p_ee2_zk"]
    c_bg = fid_bundle["c_bg_1l"] if 1 == int(loop_order) else fid_bundle["c_bg_2l"]
    n_ct = c_bg.shape[1]

    z_nodes = np.linspace(DEFAULT_SPLINE_ZMIN, DEFAULT_SPLINE_ZMAX, int(n_b))
    b_nodes = bspline_basis(z_nodes, n_b=n_b, z_min=DEFAULT_SPLINE_ZMIN, z_max=DEFAULT_SPLINE_ZMAX)

    shifts = []
    for sim_name, ratio_zk in hydro_ratios.items():
        p_hydro = p_ee2 * ratio_zk
        if 1 == int(loop_order):
            c_sim = fit_background_counterterms(
                k_h=k_2d,
                d_z=d_z,
                p_lin_zk=fid_bundle["p_lin_ir1"],
                p_1loop_zk=fid_bundle["p_1_ir1"],
                p_ref_zk=p_hydro,
                loop_order=1,
                k_c0=K_FIT_1LOOP_Z0,
                lam=FIT_LAMBDA,
                k_nl=DEFAULT_K_NL,
            )
        else:
            c_sim = fit_background_counterterms(
                k_h=k_2d,
                d_z=d_z,
                p_lin_zk=fid_bundle["p_lin_ir2"],
                p_1loop_zk=fid_bundle["p_1_ir2"],
                p_ref_zk=p_hydro,
                p_2loop_zk=fid_bundle["p_2_ir2"],
                p_quad_zk=fid_bundle["p_q_ir2"],
                loop_order=2,
                k_c0=K_FIT_2LOOP_Z0,
                lam=FIT_LAMBDA,
                k_nl=DEFAULT_K_NL,
            )
        dc_z = c_sim - c_bg  # (nz, n_ct)
        # Interpolate dc(z) onto the 9 spline nodes and solve B_nodes @ c_B = dc_nodes.
        c_b_flat = np.zeros(n_ct * n_b, dtype=np.float64)
        for a in range(n_ct):
            dc_nodes = np.interp(z_nodes, z_2d, dc_z[:, a])
            c_b_a = np.linalg.solve(b_nodes, dc_nodes)
            c_b_flat[a * n_b:(a + 1) * n_b] = c_b_a
        shifts.append(c_b_flat)
    return np.asarray(shifts, dtype=np.float64)


# ---------------------------------------------------------------------------
# Plotting routines (STIX fonts, colorblind-safe palette, Fig. 5 & Fig. 7)
# ---------------------------------------------------------------------------

def plot_scalecuts_fig5(sc_res: dict, out_path: Path):
    """Draw Fig. 5: Roman UV-IR angular scale cuts theta_UV(k_UV) for i = j."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "stix"

    k_uvs = sc_res["k_uv_grid"]
    cmap = plt.get_cmap("viridis")
    colors = [cmap(x) for x in np.linspace(0.05, 0.78, ROMAN_NSOURCE)]
    linestyles = ["-", "--", ":", "-.", (0, (5, 2)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (3, 2, 1, 2))]

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True, sharey=True)
    for ax, alpha, label in zip(axes, (0.01, 0.05), (r"$\alpha_{0.01}$", r"$\alpha_{0.05}$")):
        th_p = sc_res["theta_uv_plus"][alpha]
        for ib in range(ROMAN_NSOURCE):
            ax.semilogy(
                k_uvs,
                th_p[:, ib, ib],
                color=colors[ib],
                linestyle=linestyles[ib],
                linewidth=1.7,
                label=f"({ib + 1},{ib + 1})",
            )
        ax.set_ylabel(r"$\theta_{\rm UV}$ [arcmin]", fontsize=13)
        ax.set_ylim(2.2, 270.0)
        ax.set_xlim(float(k_uvs[0]), float(k_uvs[-1]))
        ax.tick_params(labelsize=11)
        pos_y = 0.84 if 0.01 == alpha else 0.08
        ax.text(0.025, pos_y, label, transform=ax.transAxes, fontsize=14)
    axes[0].legend(ncol=4, frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0.02, 0.04))
    axes[1].set_xlabel(r"$k_{\rm UV}$ [$h$/Mpc]", fontsize=13)
    fig.subplots_adjust(hspace=0.06)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_chi2_fig7(chi2_table: dict, k_uv_grid: np.ndarray, out_path: Path):
    """Draw Fig. 7: Roman likelihood chi^2(k_UV) for DMO, BAHAMAS, and OWLS-AGN."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "stix"

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.6), sharex=True, sharey="row")
    datasets = (("dmo", "Dark Matter"), ("bahamas", "BAHAMAS"), ("owls_agn", "OWLS-AGN"))
    alphas = ((0.01, r"$\chi^2\,(\alpha_{0.01})$", 0.20), (0.05, r"$\chi^2\,(\alpha_{0.05})$", 3.0))

    col_ee2 = "#0072B2"
    col_lin = "#8856A7"
    col_1l = "#D62728"
    col_2l = "#FF7F0E"
    npc_ls = {0: "--", 1: ":", 5: "-"}

    for r_idx, (alpha, ylabel, ymax) in enumerate(alphas):
        akey = f"{alpha:.2f}"
        for c_idx, (dkey, dtitle) in enumerate(datasets):
            ax = axes[r_idx, c_idx]
            block = chi2_table[akey][dkey]

            def _plot_curve(series_dict, color, ls="-", lw=1.8):
                xs, ys = [], []
                for k_uv in k_uv_grid:
                    kk = f"{k_uv:.2f}"
                    if kk in series_dict and series_dict[kk] is not None:
                        xs.append(float(k_uv))
                        ys.append(float(series_dict[kk]))
                if xs:
                    ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw)

            _plot_curve(block["ee2"], col_ee2, "-", 2.0)
            _plot_curve(block["linear"], col_lin, "-", 1.3)
            for npc in NPC_LIST:
                _plot_curve(block[f"1loop_pc{npc}"], col_1l, npc_ls[npc], 1.5)
                _plot_curve(block[f"2loop_pc{npc}"], col_2l, npc_ls[npc], 2.4)

            if 0 == r_idx:
                ax.set_title(dtitle, fontsize=13)
            if 0 == c_idx:
                ax.set_ylabel(ylabel, fontsize=13)
            if 1 == r_idx:
                ax.set_xlabel(r"$k_{\rm UV}$ [$h$/Mpc]", fontsize=13)
            ax.set_xlim(0.15, float(k_uv_grid[-1]))
            ax.set_ylim(0.0, ymax)
            ax.tick_params(labelsize=11)

    model_handles = [
        Line2D([0], [0], color=col_ee2, lw=2.2, label="EE2"),
        Line2D([0], [0], color=col_lin, lw=1.5, label="Linear"),
        Line2D([0], [0], color=col_1l, lw=1.8, label="One-Loop"),
        Line2D([0], [0], color=col_2l, lw=2.8, label="Two-Loop"),
    ]
    pc_handles = [
        Line2D([0], [0], color="black", lw=1.6, ls="--", label="0 PCs"),
        Line2D([0], [0], color="black", lw=1.6, ls=":", label="1 PC"),
        Line2D([0], [0], color="black", lw=1.6, ls="-", label="5 PCs"),
    ]
    fig.legend(
        handles=model_handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, frameon=False, fontsize=12,
    )
    fig.legend(
        handles=pc_handles, loc="upper center", bbox_to_anchor=(0.5, 0.965),
        ncol=3, frameon=False, fontsize=12,
    )
    fig.subplots_adjust(top=0.87, hspace=0.09, wspace=0.08)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_counterterms_fig2(fid_bundle: dict, out_path: Path):
    """Draw Fig. 2 diagnostic: calibrated c_EE2(z) for 1-loop and 2-loop."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "stix"

    z = fid_bundle["z_2d"]
    mask = z <= 4.0
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 6.4), sharex=True)
    axes[0].plot(z[mask], fid_bundle["c_bg_1l"][mask, 0], color="#FF7F0E", lw=2.0)
    axes[0].set_ylabel(r"$c_{s,1,\mathrm{EE2}}^2$", fontsize=13)
    axes[0].text(0.75, 0.85, "One-Loop", transform=axes[0].transAxes, fontsize=12)

    styles = (
        (r"$\bar{c}_s^2$", "#0072B2", "-"),
        (r"$c_{s,1}^2$", "#FF7F0E", "--"),
        (r"$c_{\rm quad}$", "#D62728", ":"),
        (r"$\bar{c}_4$", "#8856A7", "-."),
        (r"$\bar{c}_{\rm stoch}$", "#17BECF", (0, (3, 1, 1, 1))),
    )
    for idx, (lab, col, ls) in enumerate(styles):
        axes[1].plot(z[mask], fid_bundle["c_bg_2l"][mask, idx], color=col, ls=ls, lw=1.8, label=lab)
    axes[1].set_ylabel(r"$\vec{c}_{\mathrm{EE2}}$", fontsize=13)
    axes[1].set_xlabel(r"$z$", fontsize=13)
    axes[1].text(0.75, 0.85, "Two-Loop", transform=axes[1].transAxes, fontsize=12)
    axes[1].legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(0.98, 0.78))
    axes[1].set_xlim(0.0, 4.0)
    fig.subplots_adjust(hspace=0.08)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce Roman 2-loop EFT PCA, Fig. 5, and Fig. 7 via pip cosmolike-core."
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--settings", default="fisher", choices=("mcmc", "fisher", "post"))
    parser.add_argument("--adopt-limber-ss", type=int, default=1, choices=(0, 1))
    parser.add_argument("--lambda-cutoff", type=float, default=50.0)
    parser.add_argument("--no-ir-resummation", action="store_true")
    parser.add_argument("--allsims-hdf5", default=None)
    parser.add_argument("--cov-cache", default="roman_shear_cov.npz")
    parser.add_argument("--out-dir", default="roman_eft_output")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_ir = not args.no_ir_resummation

    import cosmolike_core as cl

    nz = build_roman_source_nz()
    cov_cache = Path(args.cov_cache)
    if not cov_cache.is_absolute():
        cov_cache = out_dir / cov_cache
    cov_data = compute_roman_shear_covariance(
        threads=args.threads, nz_centers=nz, cache_path=cov_cache,
    )
    cov_full = cov_data["covariance"]

    ee2_emu = None
    if has_euclidemu2():
        import euclidemu2 as ee2
        ee2_emu = ee2.PyEuclidEmulator()
        print("Using EuclidEmulator2 (EE2) as dark-matter-only reference.", flush=True)
    else:
        print("WARNING: euclidemu2 not installed; falling back to HMCode2020 reference.", flush=True)

    camb_cfg = cl.camb_settings(args.settings)
    print(
        f"Computing fiducial and 5-point stencil EFT bundles (device={args.device}, "
        f"Lambda={args.lambda_cutoff:g} h/Mpc, IR={use_ir}, settings={args.settings})...",
        flush=True,
    )

    fid_bundle = compute_cosmo_eft_bundle(
        ROMAN_FIDUCIAL_COSMO,
        camb_cfg,
        ee2_emu,
        lambda_cutoff=args.lambda_cutoff,
        use_ir_resummation=use_ir,
        device=args.device,
    )
    print(
        f"  Fiducial S8 = {fid_bundle['S8']:.5f} (sigma8 = {fid_bundle['sigma8']:.5f}), "
        f"c_s1^2(z=0, 1L) = {fid_bundle['c_bg_1l'][0, 0]:.4f}, "
        f"c_2L(z=0) = {np.round(fid_bundle['c_bg_2l'][0], 4)}",
        flush=True,
    )

    # 5-point cosmology stencils for (As_1e9, omegam): As uses exact analytic scaling!
    stencil_bundles = {("fid", 0.0): fid_bundle}
    for mult in (-2.0, -1.0, 1.0, 2.0):
        c_as = dict(ROMAN_FIDUCIAL_COSMO, As_1e9=ROMAN_FIDUCIAL_COSMO["As_1e9"] + mult * STEP_AS)
        stencil_bundles[("As_1e9", mult)] = compute_cosmo_eft_bundle(
            c_as,
            camb_cfg,
            ee2_emu,
            lambda_cutoff=args.lambda_cutoff,
            use_ir_resummation=use_ir,
            device=args.device,
            precomputed_base=fid_bundle,
        )
        c_om = dict(ROMAN_FIDUCIAL_COSMO, omegam=ROMAN_FIDUCIAL_COSMO["omegam"] + mult * STEP_OM)
        stencil_bundles[("omegam", mult)] = compute_cosmo_eft_bundle(
            c_om,
            camb_cfg,
            ee2_emu,
            lambda_cutoff=args.lambda_cutoff,
            use_ir_resummation=use_ir,
            device=args.device,
        )

    # Analytic / 5-point gradient of S_8 = sigma_8 * sqrt(Omega_m / 0.3) w.r.t. (As_1e9, omegam).
    dS8_dAs = five_point_derivative(
        stencil_bundles[("As_1e9", -2.0)]["S8"],
        stencil_bundles[("As_1e9", -1.0)]["S8"],
        stencil_bundles[("As_1e9", +1.0)]["S8"],
        stencil_bundles[("As_1e9", +2.0)]["S8"],
        STEP_AS,
    )
    dS8_dOm = five_point_derivative(
        stencil_bundles[("omegam", -2.0)]["S8"],
        stencil_bundles[("omegam", -1.0)]["S8"],
        stencil_bundles[("omegam", +1.0)]["S8"],
        stencil_bundles[("omegam", +2.0)]["S8"],
        STEP_OM,
    )

    # --- Step 1: UV-IR scale cuts (Fig. 5) ---
    print("Computing UV-IR scale cuts (Fig. 5)...", flush=True)
    ln_p_ee2_fid_kz = np.ascontiguousarray(np.log(fid_bundle["p_ee2_zk"]).T, dtype=np.float64)
    sc_res = compute_uv_ir_scalecuts(
        cosmo=ROMAN_FIDUCIAL_COSMO,
        tables=fid_bundle["tables"],
        ln_p_nl_kz=ln_p_ee2_fid_kz,
        nz_centers=nz,
        k_uv_grid=DEFAULT_K_UV_GRID,
        alphas=(0.01, 0.05),
        threads=args.threads,
        settings=args.settings,
        include_ia=False,
    )
    for alpha in (0.01, 0.05):
        counts = [int(np.count_nonzero(sc_res["masks"][alpha][i])) for i in range(DEFAULT_K_UV_GRID.size)]
        print(f"  Unmasked entries alpha={alpha:.2f}: {list(zip(DEFAULT_K_UV_GRID.tolist(), counts))}", flush=True)

    # --- Step 2: Hydro simulation ratios & baryon-contaminated data vectors ---
    print("Loading 11 built-in hydrodynamical feedback ratios from cosmolike-core...", flush=True)
    hydro_ratios = fetch_baryon_ratios(
        BUILTIN_HYDRO_SIMS,
        fid_bundle["k_2d"],
        fid_bundle["z_2d"],
        allsims_hdf5=args.allsims_hdf5,
    )
    hydro_shifts_1l = fit_hydro_spline_shifts(fid_bundle, hydro_ratios, loop_order=1, n_b=DEFAULT_SPLINE_NB)
    hydro_shifts_2l = fit_hydro_spline_shifts(fid_bundle, hydro_ratios, loop_order=2, n_b=DEFAULT_SPLINE_NB)

    engine = RomanShearEngine(
        nz_centers=nz,
        threads=args.threads,
        settings=args.settings,
        adopt_limber_ss=args.adopt_limber_ss,
    )

    # Synthetic noiseless data vectors at fiducial cosmology (1080 entries each).
    engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=ln_p_ee2_fid_kz)
    d_dmo = engine.evaluate_xi()

    ln_p_bahamas_kz = np.ascontiguousarray(
        np.log(fid_bundle["p_ee2_zk"] * hydro_ratios["BAHAMAS-1"]).T, dtype=np.float64
    )
    engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=ln_p_bahamas_kz)
    d_bahamas = engine.evaluate_xi()

    ln_p_owls_kz = np.ascontiguousarray(
        np.log(fid_bundle["p_ee2_zk"] * hydro_ratios["owls_AGN-1"]).T, dtype=np.float64
    )
    engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=ln_p_owls_kz)
    d_owls = engine.evaluate_xi()

    data_vectors = {"dmo": d_dmo, "bahamas": d_bahamas, "owls_agn": d_owls}

    # --- Step 3: Base cosmology + nuisance Jacobians for EE2 and Linear ---
    base_names = (
        ("As_1e9", "omegam", "a1", "eta1")
        + tuple(f"dz_{i + 1}" for i in range(ROMAN_NSOURCE))
        + tuple(f"m_{i + 1}" for i in range(ROMAN_NSOURCE))
    )
    n_base = len(base_names)
    base_prior_diag = np.zeros(n_base, dtype=np.float64)
    for ib in range(ROMAN_NSOURCE):
        base_prior_diag[base_names.index(f"dz_{ib + 1}")] = 1.0 / (ROMAN_SIGMA_DZ ** 2)
        base_prior_diag[base_names.index(f"m_{ib + 1}")] = 1.0 / (ROMAN_SIGMA_M ** 2)
    base_eps = np.array(
        [STEP_AS, STEP_OM, STEP_A1, STEP_ETA1]
        + [STEP_DZ] * ROMAN_NSOURCE
        + [0.0] * ROMAN_NSOURCE,
        dtype=np.float64,
    )

    def _model_base_jacobian(lnp_getter):
        """Evaluate fiducial vector, 1080 x n_base Jacobian, and 4th differences."""
        lnp0 = lnp_getter(fid_bundle)
        engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=lnp0)
        m0 = engine.evaluate_xi()
        jac = np.zeros((1080, n_base), dtype=np.float64)
        d4_mat = np.zeros((1080, n_base), dtype=np.float64)

        # Analytic shear calibration columns.
        jac[:, n_base - ROMAN_NSOURCE:] = shear_calibration_jacobian(m0)

        # IA & photo-z stencils at fixed cosmology.
        for pname, step in [("a1", STEP_A1), ("eta1", STEP_ETA1)] + [
            (f"dz_{ib + 1}", STEP_DZ) for ib in range(ROMAN_NSOURCE)
        ]:
            col = base_names.index(pname)
            ev = []
            for mult in (-2.0, -1.0, 1.0, 2.0):
                a1 = ROMAN_FIDUCIAL_A1 + (mult * step if "a1" == pname else 0.0)
                eta1 = ROMAN_FIDUCIAL_ETA1 + (mult * step if "eta1" == pname else 0.0)
                dz = np.zeros(ROMAN_NSOURCE, dtype=np.float64)
                if pname.startswith("dz_"):
                    dz[int(pname.split("_")[1]) - 1] = mult * step
                ev.append(engine.evaluate_xi(a1=a1, eta1=eta1, dz_source=dz))
            jac[:, col] = five_point_derivative(ev[0], ev[1], ev[2], ev[3], step)
            d4_mat[:, col] = fourth_difference(ev[0], ev[1], m0, ev[2], ev[3])

        # Cosmology stencils (As_1e9, omegam).
        for pname, step in (("As_1e9", STEP_AS), ("omegam", STEP_OM)):
            col = base_names.index(pname)
            ev = []
            for mult in (-2.0, -1.0, 1.0, 2.0):
                bnd = stencil_bundles[(pname, mult)]
                engine.install_cosmology_tables(bnd["cosmo"], bnd["tables"], ln_p_nonlinear_kz=lnp_getter(bnd))
                ev.append(engine.evaluate_xi())
            jac[:, col] = five_point_derivative(ev[0], ev[1], ev[2], ev[3], step)
            d4_mat[:, col] = fourth_difference(ev[0], ev[1], m0, ev[2], ev[3])

        return m0, jac, d4_mat

    print("Computing EE2 and Linear base Jacobians...", flush=True)
    m0_ee2, jac_ee2, d4_ee2 = _model_base_jacobian(
        lambda b: np.ascontiguousarray(np.log(b["p_ee2_zk"]).T, dtype=np.float64)
    )
    m0_lin, jac_lin, d4_lin = _model_base_jacobian(
        lambda b: np.ascontiguousarray(np.log(b["p_lin_zk"]).T, dtype=np.float64)
    )

    # Precompute B-spline basis on z_2d [nz, n_B].
    b_z2d = bspline_basis(
        fid_bundle["z_2d"], n_b=DEFAULT_SPLINE_NB, z_min=DEFAULT_SPLINE_ZMIN, z_max=DEFAULT_SPLINE_ZMAX,
    )

    def _eft_spline_jacobian(loop_order: int, k_uv: float) -> np.ndarray:
        """Exact central-difference Jacobian d xi / d c^B_{a,j} at fixed (loop, k_UV)."""
        n_ct = 1 if 1 == loop_order else 5
        n_spl = n_ct * DEFAULT_SPLINE_NB
        jac_ct = np.zeros((1080, n_spl), dtype=np.float64)
        # Small step keeps P_EFT strictly positive everywhere while remaining
        # well above floating-point roundoff (P_EFT is linear in c^B!).
        step_ct = 1.0e-3
        for a in range(n_ct):
            for j in range(DEFAULT_SPLINE_NB):
                dc = np.zeros((fid_bundle["z_2d"].size, n_ct), dtype=np.float64)
                dc[:, a] = step_ct * b_z2d[:, j]
                lnp_p = build_eft_lnp_kz(fid_bundle, loop_order, k_uv, delta_c_zk=+dc)
                engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=lnp_p)
                xi_p = engine.evaluate_xi()

                lnp_m = build_eft_lnp_kz(fid_bundle, loop_order, k_uv, delta_c_zk=-dc)
                engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=lnp_m)
                xi_m = engine.evaluate_xi()

                jac_ct[:, a * DEFAULT_SPLINE_NB + j] = (xi_p - xi_m) / (2.0 * step_ct)
        return jac_ct

    # --- Step 4: Loop over k_UV, compute EFT Jacobians, PCA, priors, chi^2 & S_8 ---
    chi2_out = {f"{a:.2f}": {d: {} for d in data_vectors} for a in (0.01, 0.05)}
    s8_out = {f"{a:.2f}": {d: {} for d in data_vectors} for a in (0.01, 0.05)}
    eq86_out = {}

    for akey in chi2_out:
        for dkey in data_vectors:
            chi2_out[akey][dkey] = {
                "ee2": {},
                "linear": {},
                **{f"1loop_pc{n}": {} for n in NPC_LIST},
                **{f"2loop_pc{n}": {} for n in NPC_LIST},
            }
            s8_out[akey][dkey] = {
                "ee2": {},
                "linear": {},
                **{f"1loop_pc{n}": {} for n in NPC_LIST},
                **{f"2loop_pc{n}": {} for n in NPC_LIST},
            }

    print("Scanning k_UV for 1-loop and 2-loop EFT PCA, Eq. (86) check, and Fig. 7 chi^2...", flush=True)
    for ik, k_uv in enumerate(DEFAULT_K_UV_GRID):
        if float(k_uv) < 0.149:
            continue
        kk = f"{k_uv:.2f}"
        n_01 = int(np.count_nonzero(sc_res["masks"][0.01][ik]))
        n_05 = int(np.count_nonzero(sc_res["masks"][0.05][ik]))
        if 12 > n_01 and 12 > n_05:
            continue

        t_k = time.perf_counter()
        # Base cosmology + nuisance Jacobians for 1-loop and 2-loop at this k_UV.
        m0_1l, jac_1l_base, d4_1l = _model_base_jacobian(
            lambda b, ku=float(k_uv): build_eft_lnp_kz(b, 1, ku)
        )
        m0_2l, jac_2l_base, d4_2l = _model_base_jacobian(
            lambda b, ku=float(k_uv): build_eft_lnp_kz(b, 2, ku)
        )
        jac_1l_ct = _eft_spline_jacobian(1, float(k_uv))
        jac_2l_ct = _eft_spline_jacobian(2, float(k_uv))

        for alpha in (0.01, 0.05):
            mask = sc_res["masks"][alpha][ik]
            n_keep = int(np.count_nonzero(mask))
            if 12 > n_keep:
                continue
            akey = f"{alpha:.2f}"
            cov_cut = cov_full[np.ix_(mask, mask)]
            chol_cut = np.linalg.cholesky(cov_cut)

            def _fit_and_score(m0_full, jac_full, prior_diag_vec, d_full):
                """Solve linearized Fisher MAP Eq. (11) and evaluate Eq. (9) chi^2 and S8."""
                w_j = solve_triangular(chol_cut, jac_full[mask, :], lower=True, check_finite=False)
                f_like = w_j.T @ w_j
                f_post = f_like + np.diag(prior_diag_vec)
                f_post = 0.5 * (f_post + f_post.T)
                w_diff = solve_triangular(
                    chol_cut, d_full[mask] - m0_full[mask], lower=True, check_finite=False
                )
                rhs = w_j.T @ w_diff
                delta = np.linalg.solve(f_post, rhs)
                w_res = w_j @ delta - w_diff
                chi2_val = float(np.dot(w_res, w_res))
                cov_post = np.linalg.inv(f_post)
                g_s8 = np.zeros(jac_full.shape[1], dtype=np.float64)
                g_s8[0] = dS8_dAs
                g_s8[1] = dS8_dOm
                sig_s8 = float(np.sqrt(g_s8 @ cov_post @ g_s8))
                bias_s8 = float(g_s8 @ delta)
                return chi2_val, sig_s8, bias_s8, f_like

            # EE2 and Linear models.
            for mtag, m0_m, jac_m, d4_m in (
                ("ee2", m0_ee2, jac_ee2, d4_ee2),
                ("linear", m0_lin, jac_lin, d4_lin),
            ):
                for dkey, dvec in data_vectors.items():
                    c2, ss8, bs8, f_like = _fit_and_score(m0_m, jac_m, base_prior_diag, dvec)
                    chi2_out[akey][dkey][mtag][kk] = c2
                    s8_out[akey][dkey][mtag][kk] = {
                        "sigma_S8": ss8, "bias_S8": bs8, "bias_sigma": bs8 / ss8,
                    }
                    if "ee2" == mtag and "dmo" == dkey and abs(float(k_uv) - 0.50) < 1e-6:
                        sig_hat = np.array(
                            [
                                whitened_fourth_diff_noise(d4_m[mask, c], chol_cut)
                                if base_eps[c] > 0.0 else 0.0
                                for c in range(n_base)
                            ],
                            dtype=np.float64,
                        )
                        eq86_out[f"ee2_a{akey}_k0.50"] = eq86_fom_diagnostic(
                            f_like, base_prior_diag, sig_hat, base_eps, base_names, ("omegam", "As_1e9"),
                        )

            # 1-loop and 2-loop EFT models with PCA counterterms & 5x hydro-sim priors.
            for loop_order, m0_l, jac_b, d4_l, jac_ct, h_shifts in (
                (1, m0_1l, jac_1l_base, d4_1l, jac_1l_ct, hydro_shifts_1l),
                (2, m0_2l, jac_2l_base, d4_2l, jac_2l_ct, hydro_shifts_2l),
            ):
                # Counterterm-only Fisher PCA (arXiv:2603.13031 Sec. III.C).
                w_ct = solve_triangular(chol_cut, jac_ct[mask, :], lower=True, check_finite=False)
                f_ct = w_ct.T @ w_ct
                f_ct = 0.5 * (f_ct + f_ct.T)
                evals, evecs = np.linalg.eigh(f_ct)
                order = np.argsort(evals)[::-1]
                u_pca = evecs[:, order]  # (n_spl, n_spl), descending Fisher eigenvalues

                # Project hydro shifts onto PC basis -> diagonal zero-mean prior with 5x variance.
                gamma_sims = h_shifts @ u_pca  # (n_sims, n_spl)
                var_gamma = np.mean(gamma_sims ** 2, axis=0)
                prior_var_gamma = np.maximum(5.0 * var_gamma, 1.0e-12)
                jac_pc_all = jac_ct @ u_pca  # (1080, n_spl)

                for npc in NPC_LIST:
                    mtag = f"{loop_order}loop_pc{npc}"
                    if 0 == npc:
                        jac_tot = jac_b
                        pr_tot = base_prior_diag
                        names_tot = base_names
                        eps_tot = base_eps
                    else:
                        jac_tot = np.hstack((jac_b, jac_pc_all[:, :npc]))
                        pr_tot = np.concatenate((base_prior_diag, 1.0 / prior_var_gamma[:npc]))
                        names_tot = base_names + tuple(f"gamma_{i + 1}" for i in range(npc))
                        eps_tot = np.concatenate((base_eps, np.zeros(npc, dtype=np.float64)))

                    for dkey, dvec in data_vectors.items():
                        c2, ss8, bs8, f_like = _fit_and_score(m0_l, jac_tot, pr_tot, dvec)
                        chi2_out[akey][dkey][mtag][kk] = c2
                        s8_out[akey][dkey][mtag][kk] = {
                            "sigma_S8": ss8, "bias_S8": bs8, "bias_sigma": bs8 / ss8,
                        }
                        # Record Eq. (86) FoM convergence diagnostic at k_UV = 0.50 h/Mpc.
                        if (
                            "dmo" == dkey
                            and abs(float(k_uv) - 0.50) < 1e-6
                            and ((1 == loop_order and 1 == npc) or (2 == loop_order and 5 == npc))
                        ):
                            sig_hat_tot = np.zeros(len(names_tot), dtype=np.float64)
                            for c in range(n_base):
                                if base_eps[c] > 0.0:
                                    sig_hat_tot[c] = whitened_fourth_diff_noise(d4_l[mask, c], chol_cut)
                            eq86_out[f"{mtag}_a{akey}_k0.50"] = eq86_fom_diagnostic(
                                f_like, pr_tot, sig_hat_tot, eps_tot, names_tot, ("omegam", "As_1e9"),
                            )

        print(
            f"  k_UV = {k_uv:.2f} h/Mpc ({time.perf_counter() - t_k:.1f}s) | "
            f"n(a01)={n_01:3d} n(a05)={n_05:3d} | "
            f"a05 OWLS chi2: EE2={chi2_out['0.05']['owls_agn']['ee2'].get(kk, np.nan):.2f}, "
            f"1L(1PC)={chi2_out['0.05']['owls_agn']['1loop_pc1'].get(kk, np.nan):.2f}, "
            f"2L(0/1/5PC)={chi2_out['0.05']['owls_agn']['2loop_pc0'].get(kk, np.nan):.2f}/"
            f"{chi2_out['0.05']['owls_agn']['2loop_pc1'].get(kk, np.nan):.2f}/"
            f"{chi2_out['0.05']['owls_agn']['2loop_pc5'].get(kk, np.nan):.2f}",
            flush=True,
        )

    print("\n=== Eq. (86) / Table 16 FoM Convergence at k_UV = 0.50 h/Mpc ===", flush=True)
    for tag, diag in eq86_out.items():
        print(
            f"  {tag:24s} | FoM(Om,As)={diag['fom']:8.2f} | "
            f"sum={diag['sum_R2_a_sigma2']:.2e} | dlnFoM={diag['dln_fom_eq86']:.2e} | "
            f"ratio={diag['fom_ratio_exact']:.6f} [{'PASS' if diag['pass_1e_2'] else 'FAIL'}]",
            flush=True,
        )

    summary = {
        "fiducial_cosmo": ROMAN_FIDUCIAL_COSMO,
        "fiducial_S8": fid_bundle["S8"],
        "fiducial_sigma8": fid_bundle["sigma8"],
        "settings": {
            "cosmolike_settings": args.settings,
            "adopt_limber_ss": int(args.adopt_limber_ss),
            "lambda_cutoff": float(args.lambda_cutoff),
            "use_ir_resummation": bool(use_ir),
            "use_euclidemu2": bool(ee2_emu is not None),
            "hydro_sims": list(BUILTIN_HYDRO_SIMS),
            "n_spline": DEFAULT_SPLINE_NB,
        },
        "k_uv_grid": DEFAULT_K_UV_GRID.tolist(),
        "theta_arcmin": sc_res["theta_arcmin"].tolist(),
        "unmasked_counts": {
            f"{a:.2f}": [int(np.count_nonzero(sc_res["masks"][a][i])) for i in range(DEFAULT_K_UV_GRID.size)]
            for a in (0.01, 0.05)
        },
        "chi2": chi2_out,
        "s8": s8_out,
        "eq86_k0p50": eq86_out,
        "elapsed_s": float(time.perf_counter() - t_start),
    }
    json_path = out_dir / "roman_eft_results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved numerical results to {json_path} in {summary['elapsed_s']:.1f} s.", flush=True)

    if not args.no_plot:
        plot_scalecuts_fig5(sc_res, out_dir / "roman_scalecuts.png")
        plot_chi2_fig7(chi2_out, DEFAULT_K_UV_GRID, out_dir / "roman_chi2_kuv.png")
        plot_counterterms_fig2(fid_bundle, out_dir / "roman_counterterms.png")
        print(
            f"Saved figures: {out_dir / 'roman_scalecuts.png'}, "
            f"{out_dir / 'roman_chi2_kuv.png'}, {out_dir / 'roman_counterterms.png'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
