"""Roman cosmic shear: one- and two-loop EFT fits, scale cuts and S_8.

The script repeats the Roman forecast of arXiv:2603.13031, "Towards the
Two-Loop EFTofLSS in Galaxy Lensing Surveys". cudeft computes the loop
integrals of the matter power spectrum: the one-loop term, the two-loop term
and the shape of the counterterm c_quad. The pip package cosmolike-core
computes the shear correlation functions, their covariance and the baryon
tables. The script runs on its own, without a sampler framework or a
likelihood file.

python/examples/roman_eft/README.md explains the method and the results.
The Terms of roman_eft_common.py define the survey, the Fisher matrix,
Limber, FKEM, HMCode2020, LCDM and the native model of cosmolike-core.

Terms
-----
  EFT            = the effective field theory of large-scale structure. It
                   adds counterterms to the loops of perturbation theory:
                   terms of fixed shape in k with free coefficients. They
                   stand for the small-scale physics, baryonic feedback
                   included, and absorb the dependence of the loops on the
                   cutoff Lambda.
  EE2, DMO       = EuclidEmulator2, a fit to N-body simulations: it gives
                   the nonlinear spectrum of a universe with dark matter
                   only (DMO), without baryonic feedback.
  BAO            = the baryon acoustic oscillations, the wiggles of P(k).
  no-wiggle      = the linear spectrum with the BAO removed, P_nw.
  IR resummation = the damping of the BAO wiggles of each spectrum by the
                   large-scale flows. It acts only on X - X_nw, the
                   difference between a piece X and its no-wiggle version
                   (python/cudeft/theory/README.md, "the theory README"
                   below, section IR resummation).
  background counterterms = c_EE2(z): at each redshift, the coefficients
                   that fit the EFT spectrum to the DMO spectrum of EE2.
  UV completion  = above k_UV/D(z), the EE2 spectrum scaled to join P_EFT
                   continuously (theory README, section The UV completion).
  B-spline       = a cubic polynomial on each interval between two knots,
                   nonzero on at most four intervals. Nine of them give each
                   counterterm a smooth deviation in redshift.
  PCA            = principal component analysis: the eigenvectors of the
                   Fisher matrix of the spline coefficients, ordered by how
                   well the data measure them. A principal component (PC)
                   is one eigenvector; its amplitude gamma_i is a parameter.
  chi^2          = r^T Sigma^-1 r for the residual r of data minus model:
                   the squared distance in units of the noise.
  MAP            = maximum a posteriori, the point of highest posterior.
  S_8            = sigma_8 sqrt(Omega_m/0.3), with sigma_8 the
                   root-mean-square linear density contrast in spheres of
                   radius 8 Mpc/h at z = 0.

The stages of main
------------------
  1. The source n(z) and the 1080 x 1080 covariance (Gaussian + SSC + cNG).
  2. compute_cosmo_eft_bundle at the fiducial model and at the four points
     of the five-point stencils of A_s and Omega_m: the CAMB tables, the EE2
     spectrum, the loops of cudeft, IR resummation and the background
     counterterms. The S_8 of these points gives dS_8/d(10^9 A_s) and
     dS_8/dOmega_m.
  3. The UV-IR scale cuts theta_UV(k_UV) for alpha = 0.01 and 0.05.
  4. The ratios of the 11 hydrodynamical simulations, their counterterm
     shifts on the spline coefficients, and the three noiseless data
     vectors: Dark Matter (EE2), BAHAMAS and OWLS-AGN.
  5. The Jacobians of the EE2 model (P_NL = P_EE2) and of the Linear model
     (P_NL = P_L).
  6. For each k_UV from 0.15 h/Mpc: the Jacobians of the one- and two-loop
     models, the PCA, the priors from the simulations and, for each model
     and data vector, the linearized MAP fit, its chi^2, and the error and
     bias of S_8. At k_UV = 0.50 h/Mpc, the noise test of the figure of
     merit.
  7. roman_eft_results.json, the record of every chi^2 and S_8 value, and
     three figures:
       roman_scalecuts.png    = the scale cuts, the analogue of the figure
                                of the adopted scale cuts of the paper
                                (its Fig. 5);
       roman_chi2_kuv.png     = chi^2 versus k_UV (its Fig. 7);
       roman_counterterms.png = c_EE2(z), the analogue of the figure of the
                                best-fit counterterms versus redshift (its
                                Fig. 2).

Usage
-----
  python roman_eft_pca.py --device auto --threads 8 --out-dir results

The README section Running the scripts gives the full command.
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
    counterterm_templates,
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


# The steps of the five-point derivatives, in the units of the parameters.
# The steps of As_1e9 and omegam are smaller than FISHER_STEPS of
# fom_convergence_exercise.py (0.05 and 0.008); the other three are equal.
# The noise test of the figure of merit runs with these steps at
# k_UV = 0.50 h/Mpc (README, section Accuracy settings, step sizes, and EFT
# Fisher stability).
STEP_AS = 0.02  # step of As_1e9 = 10^9 A_s
STEP_OM = 0.004  # step of Omega_m
STEP_A1 = 0.05  # step of the NLA amplitude a_1
STEP_ETA1 = 0.05  # step of the NLA exponent eta_1
STEP_DZ = 0.002  # step of each photo-z shift Delta z_i

# The background fit of the counterterms uses k_min <= k <= k_fit(0)/D(z)
# (fit_background_counterterms). The limits k_fit(0) and the weight lambda
# of the smoothness term follow the section "Counterterms and their redshift
# evolution" of arXiv:2603.13031.
K_FIT_1LOOP_Z0 = 0.15  # k_fit(0) of the one-loop model [h/Mpc]
K_FIT_2LOOP_Z0 = 0.70  # k_fit(0) of the two-loop model [h/Mpc]
FIT_LAMBDA = 0.01  # weight lambda of |c(z_i) - c(z_{i-1})|^2

# Redshift ceiling for EFT evaluation, matching the EuclidEmulator2 domain
# z < 10.0 (compute_ee2_boost) and arXiv:2603.13031's [0, 10] calibration
# range. Roman's source galaxies end at z = 4.0 (n_i(z) = 0 for z > 4.0), so
# rows with z >= EFT_ZMAX carry zero lensing weight and keep the DMO reference.
EFT_ZMAX = 10.0

# Counterterm central-difference step bounds in _eft_spline_jacobian. Each
# column (a, j) caps its step so the peak fractional shift |step B_j T_a| /
# P_EFT0 across the EFT region stays <= CT_JAC_MAX_REL_SHIFT, keeping P_EFT
# strictly positive and avoiding nonlinear ln(P) distortion for high-z k^4
# counterterms. CT_JAC_KMATCH_PAD covers the upper grid node bracketing
# k_UV / D(z) in apply_uv_completion's linear interpolation.
CT_JAC_MAX_STEP = 1.0e-3
CT_JAC_MAX_REL_SHIFT = 1.0e-2
CT_JAC_KMATCH_PAD = 1.15

# The numbers N_PC of free PC amplitudes of each EFT model: the curves of the
# chi^2 figure of arXiv:2603.13031 (its Fig. 7).
NPC_LIST = (0, 1, 5)


def _extend_linear_table(k_in: np.ndarray, p_in: np.ndarray, k_hi: float = 150.0, n_rows: int = 1024):
    """Put ln P_lin on a table evenly spaced in ln k, for cudeft.p_mm.

    cudeft.p_mm needs a table whose rows are evenly spaced in ln k and that
    covers every momentum of its integrals: from 1e-4 h/Mpc up to
    k + 2 Lambda at two loops. The new table runs from 1e-4 h/Mpc to the
    larger of k_hi and k_in[-1], with n_rows rows:
      - inside the input range, ln P is interpolated linearly in ln k;
      - outside, ln P continues as a straight line in ln k with the slope
        of the first (or the last) two input points: P continues as a power
        law.

    The default CAMB grid of cosmolike-core spans 10^-4.99 to 100 1/Mpc,
    that is 10^-4.99/h to 100/h h/Mpc: 1.5e-5 to 151 h/Mpc at h = 0.662.
    With k_hi = 150 h/Mpc (Lambda = 50 h/Mpc) at the cosmologies of this
    script, all at h = 0.662, the table therefore ends at k_in[-1], and the
    function only resamples the input. The power law serves a narrower
    input or a larger k_hi.

    Arguments:
      k_in   = increasing wavenumbers of the input [nk] [h/Mpc].
      p_in   = P_lin at k_in [nk] [(Mpc/h)^3], positive.
      k_hi   = the table reaches at least this wavenumber [h/Mpc].
      n_rows = number of rows.

    Returns:
      (log_klin, log_plin): ln k and ln P_lin of the rows, float64 arrays
      [n_rows]. The names say log, but both hold natural logarithms, as
      p_mm expects.
    """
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
    """Compute sigma_8 from the linear spectrum at z = 0.

    sigma_8 is the root-mean-square linear density contrast in spheres of
    radius R = 8 Mpc/h:
      sigma_8^2 = 1/(2 pi^2) int dln k  k^3 P_lin(k) W(kR)^2,
      W(x) = 3 (sin x - x cos x) / x^3,
    with W the Fourier transform of a sphere of uniform density. The
    integral uses the trapezoid rule on 2048 wavenumbers evenly spaced in
    ln k, from the larger of 1e-4 and k_h[0] to the smaller of 10 and
    k_h[-1] h/Mpc. P is interpolated linearly in ln P against ln k.

    Arguments:
      k_h      = increasing wavenumbers [nk] [h/Mpc].
      p_lin0_h = P_lin(k, z = 0) [nk] [(Mpc/h)^3].

    Returns:
      sigma_8, a float.
    """
    k_s = np.geomspace(max(1.0e-4, float(k_h[0])), min(10.0, float(k_h[-1])), 2048)
    p_s = np.exp(np.interp(np.log(k_s), np.log(k_h), np.log(p_lin0_h)))
    kr = k_s * 8.0
    w_th = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr ** 3)
    # The trapezoid weights in ln k: half an interval at each end, and the
    # mean of the two neighboring intervals inside.
    dlnk = np.diff(np.log(k_s))
    trap = np.zeros_like(k_s)
    trap[0] = 0.5 * dlnk[0]
    trap[-1] = 0.5 * dlnk[-1]
    trap[1:-1] = 0.5 * (dlnk[:-1] + dlnk[1:])
    sig2 = float(np.sum(trap * (k_s ** 3) * p_s * (w_th ** 2)) / (2.0 * np.pi * np.pi))
    return float(np.sqrt(sig2))


def compute_cosmo_eft_bundle(
    cosmo: dict,                           # cosmology dictionary
    camb_settings_obj,                     # CambSettings of CAMB
    ee2_emu,                               # EE2 emulator, or None
    lambda_cutoff: float = 50.0,           # cutoff Lambda [h/Mpc]
    use_ir_resummation: bool = True,       # False: no IR resummation
    device: str = "auto",                  # "auto", "cpu" or "gpu"
    cudeft_epsrel: float = 1.0e-3,         # relative error of a loop
    cudeft_epsabs: float = 5.0e-4,         # absolute error of a loop
    cudeft_ncalls_2l: int = 20_000_000,    # n_calls of the two-loop term
    precomputed_base: dict | None = None,  # fiducial bundle for A_s points
) -> dict:
    """Prepare every spectrum of one cosmology that the forecast needs.

    The bundle holds, on the grid (k_2d, z_2d) of the CAMB tables:
      1. the linear spectrum P_L and the growth factor D(z) of CAMB, called
         through cosmolike-core;
      2. the DMO reference P_EE2 = P_L B_EE2 (compute_ee2_boost), or the
         HMCode2020 spectrum of the tables if ee2_emu is None;
      3. sigma_8 and S_8;
      4. the loops of cudeft at z = 0: the terms "1" (one loop), "quad" (the
         shape of the c_quad counterterm) and "2" (two loops), each from P_L
         and from its no-wiggle version P_nw;
      5. the loops at every redshift, IR-resummed for the one-loop and for
         the two-loop model;
      6. the background counterterms c_EE2(z) of both models, fitted to
         P_EE2 at each redshift.
    The README section The EFT spectra and the background counterterms
    explains each step.

    The points of the A_s stencil. At fixed other parameters, P_L is
    proportional to A_s. With precomputed_base, the bundle of the fiducial
    model, the function checks that every cosmology parameter other than
    As_1e9, as well as lambda_cutoff and use_ir_resummation, matches
    precomputed_base, and then scales the fiducial results instead of
    calling cudeft: P_nw and Sigma^2 by r = A_s/A_s,fid, the one loop and
    quad by r^2, and the two loops by r^3. CAMB, EE2 and the background
    fit still run at the new A_s.

    Arguments:
      cosmo              = cosmology dictionary, as ROMAN_FIDUCIAL_COSMO.
      camb_settings_obj  = CambSettings of CAMB (cl.camb_settings(name)).
      ee2_emu            = a euclidemu2.PyEuclidEmulator, or None for the
                           HMCode2020 spectrum of CAMB as the reference.
      lambda_cutoff      = cutoff Lambda of the loops [h/Mpc].
      use_ir_resummation = False: no IR resummation; the no-wiggle loops are
                           copies of the full ones, Sigma^2 = 0, and a
                           cosmology that calls cudeft calls it three times
                           instead of six.
      device             = "auto", "cpu" or "gpu", for cudeft.p_mm.
      cudeft_epsrel      = allowed relative error of each loop integral.
      cudeft_epsabs      = allowed absolute error, in units of the input
                           spectrum at k (epsabs_scale=True): P_L(k) for
                           the full loops, P_nw(k) for the no-wiggle loops.
      cudeft_ncalls_2l   = n_calls of the two-loop term. The one-loop and
                           quad terms use 100,000. With the defaults of
                           epsrel, epsabs and n_calls, the accuracy is the
                           default of cudeft.p_mm.
      precomputed_base   = the fiducial bundle, for a point of the A_s
                           stencil; None to call cudeft.

    Returns:
      dict with
        cosmo                 = a copy of cosmo;
        tables                = the CAMB tables (get_camb_cosmology);
        k_2d [nk], z_2d [nz]  = the grid: k [h/Mpc] and the redshifts;
        d_z [nz]              = D(z), D(0) = 1;
        sigma8, S8            = floats;
        p_lin_zk, p_ee2_zk    = P_L and the reference [nz, nk] [(Mpc/h)^3];
        p_nw0 [nk]            = P_nw at z = 0;
        sigma2_0              = Sigma^2(0), the IR damping scale
                                [(Mpc/h)^2];
        loop_full, loop_nw    = {"1", "quad", "2"}: the loops at z = 0 on
                                the 96 wavenumbers of k_loop [(Mpc/h)^3];
        p_lin_ir1, p_1_ir1    = P_L and the one loop, IR-resummed for the
                                one-loop model [nz, nk];
        p_lin_ir2, p_1_ir2, p_2_ir2, p_q_ir2
                              = P_L, the one loop, the two loops and quad,
                                IR-resummed for the two-loop model [nz, nk].
                                quad is the term of cudeft, twice P_quad
                                (theory README, section The EFT matter
                                power spectrum and counterterms);
        c_bg_1l [nz, 1], c_bg_2l [nz, 5]
                              = c_EE2(z), in the order of
                                COUNTERTERM_NAMES_1LOOP and _2LOOP.

    Raises:
      ValueError from cudeft.p_mm or from ir_resummation for invalid input.
    """
    import cosmolike_core as cl

    # 1. The CAMB tables of the cosmology.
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
    # lnP_linear is flat with z running fastest, so reshape((nk, nz)) gives
    # [k, z]; the transpose is [z, k]. z_2d[0] = 0, so p_lin0 is P_L(k, 0).
    p_lin_kz = np.exp(np.asarray(tables["lnP_linear"], dtype=np.float64).reshape((nk, nz), order="C"))
    p_lin_zk = np.ascontiguousarray(p_lin_kz.T)
    p_lin0 = p_lin_zk[0]

    # Growth factor D(z) normalized to D(0) = 1.
    # G of the tables is D(z) (1 + z) up to a constant; dividing G/(1 + z)
    # by its value at z_G[0] = 0 gives D, as in compute_uv_ir_scalecuts.
    g_raw = np.asarray(tables["G"], dtype=np.float64)
    z_g = np.asarray(tables["z_G"], dtype=np.float64)
    d_g = (g_raw / (1.0 + z_g)) / (g_raw[0] / (1.0 + z_g[0]))
    d_z = np.interp(z_2d, z_g, d_g)

    # 2. The DMO reference [nz, nk]: EuclidEmulator2, or HMCode2020 if
    # ee2_emu is None.
    if ee2_emu is not None:
        emu_obj = None if isinstance(ee2_emu, bool) else ee2_emu
        boost_ee2 = compute_ee2_boost(cosmo, k_2d, z_2d, emulator=emu_obj)
        p_ee2_zk = p_lin_zk * boost_ee2
    else:
        p_ee2_zk = np.ascontiguousarray(
            np.exp(np.asarray(tables["lnP_nonlinear"], dtype=np.float64).reshape((nk, nz), order="C")).T
        )

    # 3. sigma_8 from P_L(k, 0), and S_8 = sigma_8 sqrt(Omega_m/0.3).
    sigma8 = _compute_sigma8_from_pk(k_2d, p_lin0)
    s8_val = sigma8 * np.sqrt(float(cosmo["omegam"]) / 0.3)

    # 4. The loops at z = 0, on 96 wavenumbers k_loop evenly spaced in ln k
    # from 1e-3 to 6 h/Mpc. _interp_loop below carries them onto k_2d. The
    # upper end lies above k_UV/D(z) for every k_UV of the grid at the source
    # redshifts, z <= 4; above k_UV/D(z) the UV completion replaces the EFT
    # spectrum. The background fit reads the loops up to k_fit(0)/D(z) at
    # every redshift of the tables, so at high redshift above 6 h/Mpc, where
    # _interp_loop holds the ratio constant. The fit ties each redshift to
    # the one below it only, so these redshifts do not change c_EE2 at the
    # sources.
    k_loop = np.geomspace(1.0e-3, 6.0, 96)
    lnk_loop = np.log(k_loop)
    lnk_2d = np.log(k_2d)

    # A point of the A_s stencil scales the fiducial results by powers of
    # r = as_ratio (docstring); verify that only As_1e9 changed and that
    # lambda_cutoff and use_ir_resummation match before reusing the base.
    if precomputed_base is not None:
        base_cosmo = precomputed_base["cosmo"]
        all_keys = set(cosmo.keys()) | set(base_cosmo.keys())
        for key in sorted(all_keys):
            if "As_1e9" == key:
                continue
            val_new = float(cosmo.get(key, 0.0 if key in ("mnu", "wa") else -1.0 if "w" == key else np.nan))
            val_base = float(base_cosmo.get(key, 0.0 if key in ("mnu", "wa") else -1.0 if "w" == key else np.nan))
            if not np.isclose(val_new, val_base, rtol=0.0, atol=1.0e-12):
                raise ValueError(
                    f"precomputed_base requires identical cosmology except As_1e9 "
                    f"(mismatch in {key!r}: {val_new} vs {val_base})."
                )
        if bool(use_ir_resummation) != bool(precomputed_base.get("use_ir_resummation", use_ir_resummation)):
            raise ValueError(
                "precomputed_base use_ir_resummation does not match the requested value."
            )
        if not np.isclose(
            float(lambda_cutoff),
            float(precomputed_base.get("lambda_cutoff", lambda_cutoff)),
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError(
                "precomputed_base lambda_cutoff does not match the requested value."
            )
        as_ratio = float(cosmo["As_1e9"]) / float(base_cosmo["As_1e9"])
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
        # The tables of P_L and P_nw for p_mm. The two-loop integrand reads
        # P_L up to k + 2 Lambda; 2.5 Lambda gives a margin, and 150 h/Mpc is
        # the least. With Lambda = 50 h/Mpc, k_table_hi = 150 h/Mpc lies
        # below the end of the CAMB grid, 100 1/Mpc = 151 h/Mpc at
        # h = 0.662, so the table ends there and needs no extension. Above
        # the kmax of CAMB (15 1/Mpc for the setting fisher) the rows hold
        # the extrapolation of P(k) by CAMB.
        k_table_hi = max(150.0, float(k_loop[-1]) + 2.5 * float(lambda_cutoff))
        log_klin, log_plin_full = _extend_linear_table(k_2d, p_lin0, k_hi=k_table_hi, n_rows=1024)
        _, log_plin_nw = _extend_linear_table(k_2d, p_nw0, k_hi=k_table_hi, n_rows=1024)

        # One iteration: one term, from P_L and, with IR resummation, from
        # P_nw. nc is the n_calls of p_mm; epsabs_scale=True measures epsabs
        # in units of the spectrum of the table, P_L(k) or P_nw(k).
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

    # Carry each loop term onto k_2d as a ratio to P_L (_interp_loop).
    def _interp_loop(arr_loop, low_k_power: int = 2):
        """Carry one loop term from k_loop onto k_2d, as a ratio to P_L.

        P_L at k_loop comes from P_L(k, 0) of the tables, interpolated
        linearly in ln P against ln k. A cubic spline in ln k interpolates
        the ratio X/P_L, which is then multiplied by P_L of the tables.
        Outside k_loop:
          - below 1e-3 h/Mpc, the ratio continues as
            ratio(k_loop[0]) (k/k_loop[0])^low_k_power, with power 2 for
            one-loop and quad terms and power 4 for the two-loop term;
          - above 6 h/Mpc, the ratio keeps its last value.

        Arguments:
          arr_loop    = one loop term at k_loop, z = 0 [96] [(Mpc/h)^3].
          low_k_power = asymptotic power of X/P_L as k -> 0 (2 or 4).

        Returns:
          float64 array [nk]: the term on k_2d at z = 0 [(Mpc/h)^3].
        """
        out = np.zeros(nk, dtype=np.float64)
        p_lin_on_loop = np.exp(np.interp(lnk_loop, lnk_2d, np.log(p_lin0)))
        ratio_loop = arr_loop / p_lin_on_loop
        in_rng = (k_2d >= k_loop[0]) & (k_2d <= k_loop[-1])
        out[in_rng] = CubicSpline(lnk_loop, ratio_loop)(lnk_2d[in_rng]) * p_lin0[in_rng]
        low = k_2d < k_loop[0]
        if np.any(low):
            out[low] = ratio_loop[0] * ((k_2d[low] / k_loop[0]) ** low_k_power) * p_lin0[low]
        high = k_2d > k_loop[-1]
        if np.any(high):
            out[high] = ratio_loop[-1] * p_lin0[high]
        return out

    p1_f0 = _interp_loop(loop_full["1"], low_k_power=2)
    p1_n0 = _interp_loop(loop_nw["1"], low_k_power=2)
    pq_f0 = _interp_loop(loop_full["quad"], low_k_power=2)
    pq_n0 = _interp_loop(loop_nw["quad"], low_k_power=2)
    p2_f0 = _interp_loop(loop_full["2"], low_k_power=4)
    p2_n0 = _interp_loop(loop_nw["2"], low_k_power=4)

    # 5. The redshift-evolved IR-resummed pieces [nz, nk]. Each loop term
    # scales as D(z)^4 (one loop, quad) or D(z)^6 (two loops), the
    # Einstein-de Sitter approximation of the paper. P_nw scales as D(z)^2
    # and the damping scale as Sigma^2(z) = D(z)^2 Sigma^2(0), as in linear
    # theory.
    #
    # ir_resum_piece then gives each piece X of loop order L in a model of
    # loop order N the form
    #   X_IR = X_nw + (X - X_nw) e^{-S} sum_{m=0}^{N-L} S^m/m!,
    # with S = k^2 Sigma^2(z) (section IR resummation of
    # python/cudeft/theory/README.md). One-loop model (N = 1): P_L (L = 0)
    # and the one loop (L = 1). Two-loop model (N = 2): P_L, the one loop,
    # the two loops and quad (L = 0, 1, 2 and 2). [:, None] and [None, :]
    # make the [nz, nk] products of a function of z and one of k.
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

    # 6. The background counterterms c_EE2(z | Theta), Theta the cosmology:
    # at each redshift of z_2d, the coefficients that minimize the
    # calibration chi^2_MPS of P_EFT against P_EE2 (README, section The EFT
    # spectra and the background counterterms), with the IR-resummed pieces
    # of each model.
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
        "lambda_cutoff": float(lambda_cutoff),
        "use_ir_resummation": bool(use_ir_resummation),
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
    bundle: dict,                          # compute_cosmo_eft_bundle
    loop_order: int,                       # 1 or 2
    k_uv: float,                           # the cut at z = 0 [h/Mpc]
    delta_c_zk: np.ndarray | None = None,  # deviation [nz, n_ct], or None
) -> np.ndarray:
    """Assemble ln P(k, z) of one EFT model, in the layout of CosmoLike.

    The steps:
      1. P_EFT = P_SPT + sum_a c_a T_a (assemble_eft_pk), from the
         IR-resummed pieces of the bundle. P_SPT is P_L plus the loops, and
         T_a = dP_EFT/dc_a the shape of counterterm a. The coefficients are
         the background c_EE2(z) plus delta_c_zk.
      2. The UV completion (apply_uv_completion): above k_UV/D(z),
         P = A(z) P_EE2, with A(z) chosen so that the two agree at
         k_UV/D(z).
      3. ln P, transposed to the layout [nk, nz] of CosmoLike.
    python/cudeft/theory/README.md, sections The EFT matter power spectrum
    and counterterms and The UV completion, gives the formulas.

    A non-positive or non-finite P_EFT value has no real logarithm and
    raises ValueError immediately rather than being floored silently.

    Arguments:
      bundle     = dictionary of compute_cosmo_eft_bundle.
      loop_order = 1 or 2.
      k_uv       = the cut at z = 0 [h/Mpc].
      delta_c_zk = deviation of the counterterms [nz, n_ct], added to the
                   background, or None; n_ct = 1 at one loop, 5 at two.

    Returns:
      float64 array [nk, nz], C-contiguous: ln P, P in (Mpc/h)^3, on the
      grid of bundle["tables"].

    Raises:
      ValueError for a loop_order other than 1 or 2, or if P_EFT becomes
      non-finite or non-positive at any (z, k).
    """
    k_2d = bundle["k_2d"]
    z_2d = bundle["z_2d"]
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
    high_z = z_2d >= EFT_ZMAX
    if np.any(high_z):
        p_uv_done[high_z, :] = p_ee2[high_z, :]
    if not np.all(np.isfinite(p_uv_done)) or np.any(0.0 >= p_uv_done):
        min_idx = np.unravel_index(int(np.argmin(p_uv_done)), p_uv_done.shape)
        raise ValueError(
            f"build_eft_lnp_kz: non-positive or non-finite P_EFT "
            f"(min = {float(p_uv_done[min_idx]):.4e} (Mpc/h)^3 at "
            f"z = {float(z_2d[min_idx[0]]):.3f}, k = {float(k_2d[min_idx[1]]):.4f} h/Mpc)."
        )
    return np.ascontiguousarray(np.log(p_uv_done).T, dtype=np.float64)


def fit_hydro_spline_shifts(
    fid_bundle: dict,                     # bundle of the fiducial model
    hydro_ratios: dict[str, np.ndarray],  # {name: S [nz, nk]}
    loop_order: int,                      # 1 or 2
    n_b: int = DEFAULT_SPLINE_NB,         # B-splines per counterterm
) -> np.ndarray:
    """Fit the counterterm shift of each simulation on the spline coefficients.

    For each simulation s, at the fiducial model:
      1. fit the counterterms to P_EE2 S_s with the background fit
         (fit_background_counterterms, with the pieces and limits of
         c_EE2);
      2. subtract c_EE2: dc(z) = c_s(z) - c_EE2(z) [nz, n_ct];
      3. read dc at the n_b nodes z_k, evenly spaced on
         [DEFAULT_SPLINE_ZMIN, DEFAULT_SPLINE_ZMAX] (z = 0, 0.5, ..., 4
         for n_b = 9), by linear interpolation in z;
      4. solve sum_j B_j(z_k) c^B_j = dc(z_k) for the n_b spline
         coefficients of each counterterm: the spline sum_j c^B_j B_j(z)
         then passes through dc at the nodes.
    main projects these shifts onto the principal components to set the
    priors (README, section Smooth B-spline counterterm basis and PCA).

    Arguments:
      fid_bundle   = bundle of the fiducial model (compute_cosmo_eft_bundle).
      hydro_ratios = {name: S [nz, nk]} of fetch_baryon_ratios.
      loop_order   = 1 or 2.
      n_b          = number of B-splines per counterterm.

    Returns:
      float64 array [n_sims, n_ct n_b], one row per simulation in the order
      of hydro_ratios. Entry a n_b + j is the coefficient of B_j of
      counterterm a, both indices from 0.

    Raises:
      numpy.linalg.LinAlgError if the matrix B_j(z_k) is singular.
    """
    z_2d = fid_bundle["z_2d"]
    k_2d = fid_bundle["k_2d"]
    d_z = fid_bundle["d_z"]
    p_ee2 = fid_bundle["p_ee2_zk"]
    c_bg = fid_bundle["c_bg_1l"] if 1 == int(loop_order) else fid_bundle["c_bg_2l"]
    n_ct = c_bg.shape[1]

    # The nodes z_k and the matrix b_nodes[k, j] = B_j(z_k) [n_b, n_b].
    z_nodes = np.linspace(DEFAULT_SPLINE_ZMIN, DEFAULT_SPLINE_ZMAX, int(n_b))
    b_nodes = bspline_basis(z_nodes, n_b=n_b, z_min=DEFAULT_SPLINE_ZMIN, z_max=DEFAULT_SPLINE_ZMAX)

    # One iteration: one simulation, steps 1 to 4 of the docstring.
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
        # Interpolate dc(z) onto the n_b spline nodes and solve
        # B_nodes @ c_B = dc_nodes.
        # One iteration: counterterm a; its coefficients fill the slots
        # a n_b to (a + 1) n_b - 1 of c_b_flat.
        c_b_flat = np.zeros(n_ct * n_b, dtype=np.float64)
        for a in range(n_ct):
            dc_nodes = np.interp(z_nodes, z_2d, dc_z[:, a])
            c_b_a = np.linalg.solve(b_nodes, dc_nodes)
            c_b_flat[a * n_b:(a + 1) * n_b] = c_b_a
        shifts.append(c_b_flat)
    return np.asarray(shifts, dtype=np.float64)


# ---------------------------------------------------------------------------
# THE FIGURES
#
# The three functions draw the analogues of three figures of
# arXiv:2603.13031. Each sets the STIX fonts in the rcParams of matplotlib,
# which change for the rest of the process, and writes one PNG file at
# 180 dots per inch.
# ---------------------------------------------------------------------------

def plot_scalecuts_fig5(sc_res: dict, out_path: Path):
    """Draw the scale cuts theta_UV(k_UV) of xi_+ for the pairs (i, i).

    The analogue of the figure of the adopted scale cuts of arXiv:2603.13031
    (its Fig. 5): one panel for alpha = 0.01 (top) and one for alpha = 0.05
    (bottom), one curve per source bin, theta on a logarithmic axis. A curve
    at 250 arcmin means that the pair keeps no entry of xi_+.

    Side effects: changes the rcParams of matplotlib; writes out_path.

    Arguments:
      sc_res   = dictionary of compute_uv_ir_scalecuts, with the keys 0.01
                 and 0.05 in theta_uv_plus.
      out_path = file of the figure.

    Returns:
      None.
    """
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "STIXGeneral"
    plt.rcParams["mathtext.fontset"] = "stix"

    k_uvs = sc_res["k_uv_grid"]
    cmap = plt.get_cmap("viridis")
    colors = [cmap(x) for x in np.linspace(0.05, 0.78, ROMAN_NSOURCE)]
    linestyles = ["-", "--", ":", "-.", (0, (5, 2)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (3, 2, 1, 2))]

    # One iteration: one panel, one alpha; the inner loop draws one curve
    # per source bin i, theta_UV of the pair (i, i).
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
    """Draw chi^2(k_UV) of every model for the three data vectors.

    The analogue of the figure of the chi^2 of the Roman likelihood of
    arXiv:2603.13031 (its Fig. 7). The columns are the Dark Matter, BAHAMAS
    and OWLS-AGN data vectors; the rows are alpha = 0.01 (y from 0 to 0.20)
    and alpha = 0.05 (y from 0 to 3). The color names the model (EE2 blue,
    Linear purple, one loop red, two loops orange), the line style the
    number of PCs (0 dashed, 1 dotted, 5 solid). A curve joins the k_UV
    that have a value; the scan skips the others.

    Side effects: changes the rcParams of matplotlib; writes out_path.

    Arguments:
      chi2_table = chi2_out of main: chi2_table[alpha][data][model][k_UV],
                   with the keys as strings such as "0.05", "owls_agn",
                   "2loop_pc5" and "0.50".
      k_uv_grid  = the cuts k_UV [nk_uv] [h/Mpc].
      out_path   = file of the figure.

    Returns:
      None.
    """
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

    # One iteration of the two loops: one panel, row alpha and column data
    # vector; it draws EE2, Linear, and the EFT models with each N_PC.
    for r_idx, (alpha, ylabel, ymax) in enumerate(alphas):
        akey = f"{alpha:.2f}"
        for c_idx, (dkey, dtitle) in enumerate(datasets):
            ax = axes[r_idx, c_idx]
            block = chi2_table[akey][dkey]

            def _plot_curve(series_dict, color, ls="-", lw=1.8):
                """Draw one model on the panel ax of this iteration.

                Arguments:
                  series_dict = {k_UV as "%.2f": chi^2 or None}.
                  color       = line color.
                  ls          = line style.
                  lw          = line width.

                Returns:
                  None.
                """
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
        Line2D([0], [0], color=col_ee2, lw=2.0, label="EE2"),
        Line2D([0], [0], color=col_lin, lw=1.3, label="Linear"),
        Line2D([0], [0], color=col_1l, lw=1.5, label="One-Loop"),
        Line2D([0], [0], color=col_2l, lw=2.4, label="Two-Loop"),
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
    """Draw the background counterterms c_EE2(z) of the fiducial model.

    Top: c_{s,1}^2 of the one-loop model. Bottom: the five coefficients of
    the two-loop model, c_bar_s^2, c_{s,1}^2, c_quad, c_bar_4 and
    c_bar_stoch. Redshifts up to 4. The figure is the analogue of the figure
    of the best-fit counterterms versus redshift of arXiv:2603.13031 (its
    Fig. 2). The README appendix FAQ: Why can the fitted counterterms differ
    from those of the paper? explains why the two need not agree.

    Side effects: changes the rcParams of matplotlib; writes out_path.

    Arguments:
      fid_bundle = bundle of the fiducial model (compute_cosmo_eft_bundle).
      out_path   = file of the figure.

    Returns:
      None.
    """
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
    # One iteration: one of the five two-loop coefficients, column idx of
    # c_bg_2l.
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
    """Run the forecast: read the options, compute, write the results.

    The stages are those of the module docstring; banners in the code mark
    them. The comments above the options of the parser explain them.

    Side effects: writes into --out-dir (and the covariance cache), and
    prints the progress, the counts of the scale cuts, one line per k_UV
    and the noise tests.

    Returns:
      None.
    """
    # The options:
    #   --device            = where cudeft computes: "auto", "cpu" or "gpu";
    #   --threads           = number of CosmoLike threads;
    #   --settings          = named accuracy setting of CosmoLike and CAMB;
    #   --adopt-limber-ss   = 1: Limber shear, as the paper; 0: FKEM below
    #                         lmax_nonlimber;
    #   --lambda-cutoff     = cutoff Lambda of the loops [h/Mpc];
    #   --no-ir-resummation = keep the BAO wiggles of every piece undamped
    #                         (Sigma^2 = 0); a cosmology that calls cudeft
    #                         then calls it three times instead of six;
    #   --allsims-hdf5      = an HDF5 file with the tables of S, read in
    #                         place of the tables of cosmolike-core;
    #   --cov-cache         = the covariance cache, read and written at the
    #                         path as given (matching fom_convergence_exercise.py
    #                         so both scripts can share the same cache path);
    #   --out-dir           = folder of the results and figures;
    #   --no-plot           = no figures.
    parser = argparse.ArgumentParser(
        description="Run Roman 2-loop EFT PCA forecast, scale cuts, and chi^2 scan via pip cosmolike-core."
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--settings", default="fisher", choices=("mcmc", "fisher", "post"))
    parser.add_argument("--adopt-limber-ss", type=int, default=1, choices=(0, 1))
    parser.add_argument("--lambda-cutoff", type=float, default=50.0)
    parser.add_argument("--no-ir-resummation", action="store_true")
    parser.add_argument(
        "--reference",
        default="ee2",
        choices=("ee2", "hmcode"),
        help="Dark-matter-only reference spectrum: 'ee2' (EuclidEmulator2, default) or 'hmcode' (HMCode2020).",
    )
    parser.add_argument("--allsims-hdf5", default=None)
    parser.add_argument("--cov-cache", default="roman_shear_cov.npz")
    parser.add_argument("--out-dir", default="roman_eft_output")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_ir = not args.no_ir_resummation

    # Validate dark-matter-only reference upfront (refuse silent fallback).
    ee2_emu = None
    if "ee2" == args.reference:
        if not has_euclidemu2():
            raise RuntimeError(
                "euclidemu2 is required for --reference ee2; install euclidemu2 "
                "or pass --reference hmcode explicitly."
            )
        import euclidemu2 as ee2
        ee2_emu = ee2.PyEuclidEmulator() if hasattr(ee2, "get_boost2") else True
        print("Using EuclidEmulator2 (EE2) as dark-matter-only reference.", flush=True)
    else:
        print("Using HMCode2020 as dark-matter-only reference (--reference hmcode).", flush=True)

    import cosmolike_core as cl

    # --- STAGE 1. THE SOURCES AND THE COVARIANCE ---
    # The covariance cache is used directly at the path given by --cov-cache.
    nz = build_roman_source_nz()
    cov_cache = Path(args.cov_cache)
    cov_data = compute_roman_shear_covariance(
        threads=args.threads, nz_centers=nz, cache_path=cov_cache,
    )
    cov_full = cov_data["covariance"]

    # --- STAGE 2. THE SPECTRA OF THE FIDUCIAL MODEL AND OF THE STENCILS ---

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

    # The four points of each five-point stencil: A_s at +-1 and +-2 STEP_AS,
    # and Omega_m at +-1 and +-2 STEP_OM. The A_s points scale the fiducial
    # loops by powers of A_s (precomputed_base); the Omega_m points call
    # cudeft again. stencil_bundles maps (parameter, multiple of the step) to
    # a bundle, and ("fid", 0.0) to the fiducial one.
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

    # dS_8/d(10^9 A_s) and dS_8/dOmega_m: five-point derivatives of the S_8
    # of the stencil bundles. They are the only nonzero entries of the
    # gradient g of S_8 (README, section The fit of each model to each data
    # vector).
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

    # --- STAGE 3. THE UV-IR SCALE CUTS ---
    # The cuts come from the EE2 spectrum of the fiducial model (HMCode2020
    # without euclidemu2), in the layout [nk, nz] of CosmoLike. The loop
    # prints the number of kept entries at each k_UV (the lines "Unmasked
    # entries alpha=...").
    print("Computing UV-IR scale cuts...", flush=True)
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

    # --- STAGE 4. THE SIMULATIONS AND THE DATA VECTORS ---
    # The ratios S of the 11 simulations on the grid of the tables, and their
    # shifts on the spline coefficients [11, 9] and [11, 45].
    # fetch_baryon_ratios starts a new native model; the engine below
    # installs the survey again.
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

    # Synthetic noiseless data vectors at fiducial cosmology (1080 entries
    # each).
    # Dark Matter: P_EE2. BAHAMAS and OWLS-AGN: P_EE2 times S of BAHAMAS-1
    # and of owls_AGN-1. All three at the fiducial nuisance parameters, the
    # defaults of evaluate_xi.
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

    # --- STAGE 5. THE JACOBIANS OF THE EE2 AND THE LINEAR MODEL ---
    # The 20 base parameters, the first columns of every Jacobian: A_s,
    # Omega_m, a_1, eta_1, the eight Delta z_i and the eight m_i. Their
    # priors (precisions 1/sigma^2): Gaussian for Delta z_i and m_i, flat
    # (0) for the others. base_eps holds the steps; the m_i columns are
    # analytic (step 0).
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
        """Compute a model vector, its Jacobian and its fourth differences.

        lnp_getter(bundle) returns ln P [nk, nz] of one model of P_NL for a
        bundle: EE2, linear, or an EFT model at one k_UV. The columns:
          - m_i: analytic (shear_calibration_jacobian);
          - a_1, eta_1 and Delta z_i: five-point stencils at the fiducial
            cosmology, where only the nuisance parameters change;
          - A_s and Omega_m: five-point stencils over stencil_bundles, each
            point with its own CAMB tables, EE2 spectrum and background
            counterterms. The Omega_m points call cudeft; the A_s points
            scale the fiducial loops, so cudeft adds no noise to the A_s
            column.
        The fourth differences of the stencil columns feed the noise test
        of the figure of merit; the m_i columns of d4_mat stay 0.

        Side effects: installs tables into the engine of main. At the end
        the engine holds the point +2 STEP_OM of the Omega_m stencil.

        Arguments:
          lnp_getter = function of a bundle that returns ln P [nk, nz].

        Returns:
          (m0, jac, d4_mat): the model at the fiducial point [1080], the
          Jacobian [1080, 20] and the fourth differences [1080, 20], with
          the columns in the order of base_names.
        """
        lnp0 = lnp_getter(fid_bundle)
        engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=lnp0)
        m0 = engine.evaluate_xi()
        jac = np.zeros((1080, n_base), dtype=np.float64)
        d4_mat = np.zeros((1080, n_base), dtype=np.float64)

        # Analytic shear calibration columns.
        jac[:, n_base - ROMAN_NSOURCE:] = shear_calibration_jacobian(m0)

        # The stencils of a_1, eta_1 and Delta z_i, at the fiducial
        # cosmology.
        # One iteration: one nuisance parameter. The four evaluations move
        # it by -2, -1, +1 and +2 steps; the fiducial m0 is the fifth point
        # of the fourth difference.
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
        # One iteration: one parameter; each point installs the tables and
        # the model spectrum of its own bundle.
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

    # The EE2 and the Linear model do not depend on k_UV, so their Jacobians
    # are computed once. Each lambda is the lnp_getter of one model.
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
        """Compute J_ct, the derivatives of xi with respect to the coefficients.

        Column a n_B + j is d xi / d c^B_{a,j}, with c^B_{a,j} the
        coefficient of B_j(z) in the deviation of counterterm a. The function
        moves each coefficient by +-step_ct, so the counterterm changes by
        +-step_ct B_j(z) on the redshifts of the tables, and takes the
        central difference at the fiducial model.

        P_EFT and its UV completion are linear in the coefficients, and so
        is xi, up to the interpolation of ln P (not P) between the rows of
        the table of CosmoLike. Two points therefore suffice.

        Side effects: installs tables into the engine of main. At the end
        the engine holds the minus point of the last coefficient.

        Arguments:
          loop_order = 1 (one counterterm) or 2 (five counterterms).
          k_uv       = the cut at z = 0 [h/Mpc].

        Returns:
          float64 array [1080, n_ct n_B]: the counterterm Jacobian J_ct.
        """
        n_ct = 1 if 1 == loop_order else 5
        n_spl = n_ct * DEFAULT_SPLINE_NB
        jac_ct = np.zeros((1080, n_spl), dtype=np.float64)
        k_2d = fid_bundle["k_2d"]
        z_2d = fid_bundle["z_2d"]
        d_z = fid_bundle["d_z"]
        if 1 == loop_order:
            p_eft0 = assemble_eft_pk(
                k_2d,
                fid_bundle["p_lin_ir1"],
                fid_bundle["p_1_ir1"],
                fid_bundle["c_bg_1l"],
                loop_order=1,
                k_nl=DEFAULT_K_NL,
            )
            tpl = counterterm_templates(
                k_2d,
                fid_bundle["p_lin_ir1"],
                loop_order=1,
                k_nl=DEFAULT_K_NL,
            )
        else:
            p_eft0 = assemble_eft_pk(
                k_2d,
                fid_bundle["p_lin_ir2"],
                fid_bundle["p_1_ir2"],
                fid_bundle["c_bg_2l"],
                p_2loop=fid_bundle["p_2_ir2"],
                p_quad_cudeft=fid_bundle["p_q_ir2"],
                loop_order=2,
                k_nl=DEFAULT_K_NL,
            )
            tpl = counterterm_templates(
                k_2d,
                fid_bundle["p_lin_ir2"],
                p_1loop=fid_bundle["p_1_ir2"],
                p_quad_cudeft=fid_bundle["p_q_ir2"],
                loop_order=2,
                k_nl=DEFAULT_K_NL,
            )
        # Active EFT region inside the spline support (z <= DEFAULT_SPLINE_ZMAX
        # and k up to the upper interpolation bracket of k_UV / D(z)).
        k_match_pad = CT_JAC_KMATCH_PAD * (float(k_uv) / d_z)
        eft_mask = (z_2d[:, None] <= DEFAULT_SPLINE_ZMAX) & (k_2d[None, :] <= k_match_pad[:, None])
        denom = np.where(eft_mask & (p_eft0 > 0.0), p_eft0, np.inf)

        # One iteration: one coefficient (a, j); dc [nz, n_ct] is its change
        # on the redshifts of the tables, scaled so max |dc * T_a| / P_EFT0
        # stays <= CT_JAC_MAX_REL_SHIFT.
        for a in range(n_ct):
            for j in range(DEFAULT_SPLINE_NB):
                max_unit_rel = float(np.max(np.abs(b_z2d[:, j : j + 1] * tpl[a]) / denom))
                if 0.0 < max_unit_rel:
                    step_ct = min(CT_JAC_MAX_STEP, CT_JAC_MAX_REL_SHIFT / max_unit_rel)
                else:
                    step_ct = CT_JAC_MAX_STEP
                dc = np.zeros((z_2d.size, n_ct), dtype=np.float64)
                dc[:, a] = step_ct * b_z2d[:, j]
                lnp_p = build_eft_lnp_kz(fid_bundle, loop_order, k_uv, delta_c_zk=+dc)
                engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=lnp_p)
                xi_p = engine.evaluate_xi()

                lnp_m = build_eft_lnp_kz(fid_bundle, loop_order, k_uv, delta_c_zk=-dc)
                engine.install_cosmology_tables(ROMAN_FIDUCIAL_COSMO, fid_bundle["tables"], ln_p_nonlinear_kz=lnp_m)
                xi_m = engine.evaluate_xi()

                jac_ct[:, a * DEFAULT_SPLINE_NB + j] = (xi_p - xi_m) / (2.0 * step_ct)
        return jac_ct

    # --- STAGE 6. THE SCAN OF K_UV: EFT JACOBIANS, PCA, PRIORS, FITS ---
    # The records, with strings as keys:
    #   chi2_out[alpha][data][model][k_UV] = chi^2, for example
    #     chi2_out["0.05"]["owls_agn"]["2loop_pc5"]["0.50"];
    #   s8_out[alpha][data][model][k_UV] = {sigma_S8, bias_S8, bias_sigma},
    #     with bias_sigma = bias_S8 / sigma_S8;
    #   eq86_out[tag] = the noise tests of the figure of merit at
    #     k_UV = 0.50 h/Mpc (eq86_fom_diagnostic).
    # The models are "ee2", "linear", and "1loop_pc<N>" and "2loop_pc<N>"
    # for N in NPC_LIST.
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

    # One iteration: one k_UV of the grid. The scan skips k_UV below
    # 0.15 h/Mpc (0.149 lies safely below the grid value 0.15) and a k_UV
    # where both alphas keep fewer than 12 entries. "Eq. (86)" in the
    # printed line names the noise test of eq86_fom_diagnostic (its
    # docstring explains the label).
    print("Scanning k_UV for 1-loop and 2-loop EFT PCA, FoM noise check, and chi^2...", flush=True)
    for ik, k_uv in enumerate(DEFAULT_K_UV_GRID):
        if float(k_uv) < 0.149:
            continue
        kk = f"{k_uv:.2f}"
        n_01 = int(np.count_nonzero(sc_res["masks"][0.01][ik]))
        n_05 = int(np.count_nonzero(sc_res["masks"][0.05][ik]))
        if 12 > n_01 and 12 > n_05:
            continue

        t_k = time.perf_counter()
        # The base Jacobians of the one- and two-loop models at this k_UV.
        # The UV completion depends on k_UV, so the EFT Jacobians are
        # computed again at each one: the 20 base columns and the spline
        # columns J_ct. The default ku=float(k_uv) binds the k_UV of this
        # iteration to the lambda.
        m0_1l, jac_1l_base, d4_1l = _model_base_jacobian(
            lambda b, ku=float(k_uv): build_eft_lnp_kz(b, 1, ku)
        )
        m0_2l, jac_2l_base, d4_2l = _model_base_jacobian(
            lambda b, ku=float(k_uv): build_eft_lnp_kz(b, 2, ku)
        )
        jac_1l_ct = _eft_spline_jacobian(1, float(k_uv))
        jac_2l_ct = _eft_spline_jacobian(2, float(k_uv))

        # One iteration: one scale cut (alpha, k_UV). mask [1080] marks the
        # kept entries; cov_cut is their covariance and chol_cut its lower
        # Cholesky factor. A cut with fewer than 12 kept entries is skipped,
        # a choice of this script.
        for alpha in (0.01, 0.05):
            mask = sc_res["masks"][alpha][ik]
            n_keep = int(np.count_nonzero(mask))
            if 12 > n_keep:
                continue
            akey = f"{alpha:.2f}"
            cov_cut = cov_full[np.ix_(mask, mask)]
            chol_cut = np.linalg.cholesky(cov_cut)

            def _fit_and_score(m0_full, jac_full, prior_diag_vec, d_full):
                """Fit one model to one data vector and score the fit.

                On the kept entries, with J and d - m0 whitened by L^-1
                (L = chol_cut):
                  F_like = J^T Sigma^-1 J,  F_post = F_like + F_prior,
                  delta  = F_post^-1 J^T Sigma^-1 (d - m0),
                  chi^2  = |L^-1 (d - m0 - J delta)|^2,
                  sigma(S_8) = sqrt(g^T F_post^-1 g),  bias = g^T delta.
                delta is the linearized MAP shift of the parameters; the
                priors are centered on the fiducial values, so they add no
                term to it. chi^2 is that of the likelihood alone, without
                the priors. g is the gradient of S_8, nonzero for A_s and
                Omega_m only (columns 0 and 1).

                The README section The fit of each model to each data
                vector gives the formulas. The function reads mask and
                chol_cut of the current scale cut from the enclosing loop.

                Arguments:
                  m0_full        = model at the fiducial point [1080].
                  jac_full       = Jacobian [1080, npar]; columns 0 and 1
                                   are A_s and Omega_m.
                  prior_diag_vec = prior precisions [npar].
                  d_full         = data vector [1080].

                Returns:
                  (chi2, sigma_S8, bias_S8, F_like): three floats and the
                  likelihood Fisher matrix [npar, npar], without priors.
                """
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
            # Each has the 20 base parameters. At k_UV = 0.50 h/Mpc the noise
            # test of the FoM of (Omega_m, A_s) runs for EE2, once per alpha,
            # in the iteration of the Dark Matter vector: F_like does not
            # depend on the data. sig_hat is the whitened noise of each
            # stencil column, 0 for the analytic m_i.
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

            # The one- and two-loop EFT models, with PC amplitudes and their
            # priors from the simulations.
            for loop_order, m0_l, jac_b, d4_l, jac_ct, h_shifts in (
                (1, m0_1l, jac_1l_base, d4_1l, jac_1l_ct, hydro_shifts_1l),
                (2, m0_2l, jac_2l_base, d4_2l, jac_2l_ct, hydro_shifts_2l),
            ):
                # The PCA (section "Principal component analysis and priors"
                # of arXiv:2603.13031; README section Smooth B-spline
                # counterterm basis and PCA). F_ct = J_ct^T Sigma^-1 J_ct is
                # the Fisher matrix of the spline coefficients alone, on the
                # kept entries. np.linalg.eigh returns the eigenvalues of a
                # symmetric matrix in increasing order, with the eigenvectors
                # as columns; argsort()[::-1] puts them in decreasing order.
                # Column i of u_pca is the principal component u_i.
                w_ct = solve_triangular(chol_cut, jac_ct[mask, :], lower=True, check_finite=False)
                f_ct = w_ct.T @ w_ct
                f_ct = 0.5 * (f_ct + f_ct.T)
                evals, evecs = np.linalg.eigh(f_ct)
                order = np.argsort(evals)[::-1]
                # u_pca [n_spl, n_spl]: columns in descending eigenvalue.
                u_pca = evecs[:, order]

                # The prior: the shifts of the simulations on the PCs, a
                # Gaussian of mean 0, no correlations and five times their
                # variance. Row s of gamma_sims is gamma_s = U^T dc^B_s of
                # simulation s, and the prior variance of amplitude i is 5
                # times the mean of gamma_{s,i}^2 over the 11 simulations.
                # Every retained PC must have positive empirical variance.
                gamma_sims = h_shifts @ u_pca  # (n_sims, n_spl)
                var_gamma = np.mean(gamma_sims ** 2, axis=0)
                prior_var_gamma = 5.0 * var_gamma
                max_npc = max(NPC_LIST)
                if 0 < max_npc and np.any(0.0 >= prior_var_gamma[:max_npc]):
                    raise ValueError(
                        f"Non-positive empirical PC prior variance for loop_order={loop_order}, "
                        f"alpha={alpha}, k_uv={k_uv}."
                    )
                jac_pc_all = jac_ct @ u_pca  # (1080, n_spl)

                # One iteration: one N_PC. With N_PC = 0 the model has the 20
                # base parameters; otherwise the first N_PC amplitudes join
                # them, with their Gaussian priors and step 0. Step 0 makes
                # the noise test set a_j = 0 without a measurement: the two
                # points of a column share the tables, the EE2 spectrum and
                # the loops, and the model is linear in the coefficients.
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
                        # The noise test of the FoM at k_UV = 0.50 h/Mpc,
                        # for one loop with 1 PC and two loops with 5 PCs,
                        # with the Dark Matter vector.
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

        # One line per k_UV: its time, the kept entries and the OWLS-AGN
        # chi^2 of five models under alpha = 0.05.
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

    # --- STAGE 7. THE RESULTS ---
    # The FoM derivative-noise convergence checks at k_UV = 0.50 h/Mpc.
    print("\n=== FoM Derivative-Noise Convergence at k_UV = 0.50 h/Mpc ===", flush=True)
    for tag, diag in eq86_out.items():
        print(
            f"  {tag:24s} | FoM(Om,As)={diag['fom']:8.2f} | "
            f"sum={diag['sum_R2_a_sigma2']:.2e} | dlnFoM={diag['dln_fom_eq86']:.2e} | "
            f"ratio={diag['fom_ratio_exact']:.6f} [{'PASS' if diag['pass_1e_2'] else 'FAIL'}]",
            flush=True,
        )

    # The record of every result, roman_eft_results.json in out_dir.
    summary = {
        "fiducial_cosmo": ROMAN_FIDUCIAL_COSMO,
        "fiducial_S8": fid_bundle["S8"],
        "fiducial_sigma8": fid_bundle["sigma8"],
        "settings": {
            "cosmolike_settings": args.settings,
            "adopt_limber_ss": int(args.adopt_limber_ss),
            "lambda_cutoff": float(args.lambda_cutoff),
            "use_ir_resummation": bool(use_ir),
            "reference": args.reference,
            "use_euclidemu2": bool(ee2_emu is not None),
            "device_requested": args.device,
            "has_gpu": bool(cudeft.has_gpu()),
            "threads": int(args.threads),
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

    # The three figures, unless --no-plot.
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
