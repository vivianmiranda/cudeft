"""Unit tests for EFT IR resummation, B-splines, UV completion and Eq. (86) Fisher math.

Runs without compiled cudeft loop evaluations or cosmolike-core data files,
exercising the pure numerical building blocks shared by the Cobaya theory
blocks and the Roman cosmic-shear PCA example.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from cudeft.theory.ir_resummation import (
    apply_uv_completion,
    assemble_eft_pk,
    bspline_basis,
    counterterm_templates,
    eh_nowiggle,
    fit_background_counterterms,
    ir_damping_factor,
    ir_damping_sigma2,
    ir_resum_piece,
    nowiggle_spectrum,
)

ROMAN_DIR = Path(__file__).resolve().parents[1] / "python" / "examples" / "roman_eft"
if str(ROMAN_DIR) not in sys.path:
    sys.path.insert(0, str(ROMAN_DIR))

from roman_eft_common import (  # noqa: E402
    ROMAN_NSOURCE,
    ROMAN_NTHETA,
    eq86_fom_diagnostic,
    five_point_derivative,
    fourth_difference,
    roman_pair_indices,
    shear_calibration_jacobian,
    whitened_fourth_diff_noise,
)


def test_bspline_partition_of_unity_and_invertibility():
    """Clamped cubic B-splines sum to 1 inside [0, 4], vanish outside, and invert on knots."""
    z = np.linspace(0.0, 4.0, 201)
    basis = bspline_basis(z, n_b=9, z_min=0.0, z_max=4.0)
    assert (201, 9) == basis.shape
    assert np.all(basis >= -1.0e-15)
    np.testing.assert_allclose(np.sum(basis, axis=1), 1.0, rtol=0.0, atol=1.0e-13)

    z_out = np.array([-0.5, 4.1, 10.0])
    basis_out = bspline_basis(z_out, n_b=9, z_min=0.0, z_max=4.0)
    np.testing.assert_array_equal(basis_out, np.zeros((3, 9)))

    z_nodes = np.linspace(0.0, 4.0, 9)
    mat = bspline_basis(z_nodes, n_b=9, z_min=0.0, z_max=4.0)
    cond = np.linalg.cond(mat)
    assert cond < 100.0


def test_nowiggle_and_ir_damping_behavior():
    """DST no-wiggle filter damps synthetic BAO oscillations while preserving broadband."""
    k = np.geomspace(1.0e-4, 10.0, 800)
    p_smooth = 2.0e4 * eh_nowiggle(k, omegam=0.329, omegab=0.0504, h=0.662, ns=0.959)
    # Inject a 6% BAO oscillation at r_BAO = 105 Mpc/h in [0.03, 0.3] h/Mpc.
    env = np.exp(-0.5 * ((k / 0.18) ** 2)) * (1.0 - np.exp(-((k / 0.03) ** 4)))
    p_wig = p_smooth * (1.0 + 0.06 * env * np.sin(k * 105.0))

    p_nw = nowiggle_spectrum(k, p_wig, omegam=0.329, omegab=0.0504, h=0.662, ns=0.959)
    assert np.all(p_nw > 0.0)
    band = (k >= 0.04) & (k <= 0.25)
    err_in = np.max(np.abs(p_wig[band] / p_smooth[band] - 1.0))
    err_out = np.max(np.abs(p_nw[band] / p_smooth[band] - 1.0))
    assert err_out < 0.25 * err_in

    sig2 = ir_damping_sigma2(k, p_nw, r_bao_h=105.0, k_s=0.20)
    assert np.isfinite(sig2) and 0.0 < sig2 < 200.0

    # No-wiggle input is invariant under ir_resum_piece.
    res = ir_resum_piece(p_nw, p_nw, k, sig2, loop_order=2, piece_order=0)
    np.testing.assert_allclose(res, p_nw, rtol=1.0e-14, atol=0.0)

    # Order 2 damping factor exceeds order 1 and order 0 for S > 0.
    d0 = ir_damping_factor(k, sig2, 0)
    d1 = ir_damping_factor(k, sig2, 1)
    d2 = ir_damping_factor(k, sig2, 2)
    assert np.all((d0 <= d1 + 1e-15) & (d1 <= d2 + 1e-15))


def test_counterterm_exact_linear_recovery():
    """Exact closed-form fit_background_counterterms recovers ground-truth c(z)."""
    k = np.geomspace(1.0e-3, 2.0, 200)
    z = np.array([0.0, 0.5, 1.0, 2.0])
    d_z = 1.0 / (1.0 + 0.7 * z)
    p_l0 = 1.0e4 * eh_nowiggle(k, 0.329, 0.0504, 0.662, 0.959)
    p_lin = p_l0[None, :] * (d_z[:, None] ** 2)
    p_1l = (0.15 * (k ** 1.3) * p_l0)[None, :] * (d_z[:, None] ** 4)
    p_q = (0.08 * (k ** 0.9) * p_l0)[None, :] * (d_z[:, None] ** 4)
    p_2l = (-0.05 * (k ** 2.1) * p_l0)[None, :] * (d_z[:, None] ** 6)

    # 1-loop exact recovery with lam = 0.
    c1_true = np.array([[0.18], [0.10], [0.05], [0.01]])
    p1_ref = assemble_eft_pk(k, p_lin, p_1l, c1_true, loop_order=1)
    c1_fit = fit_background_counterterms(
        k, d_z, p_lin, p_1l, p1_ref, loop_order=1, k_c0=0.25, lam=0.0,
    )
    np.testing.assert_allclose(c1_fit, c1_true, rtol=1.0e-10, atol=1.0e-12)

    # 2-loop exact recovery of all 5 counterterms with lam = 0.
    c2_true = np.array([
        [-0.03, 0.045, 0.04, -0.06, 0.005],
        [-0.015, 0.030, 0.025, -0.04, 0.002],
        [-0.005, 0.012, 0.010, -0.015, 0.001],
        [-0.001, 0.003, 0.002, -0.003, 0.0002],
    ])
    p2_ref = assemble_eft_pk(
        k, p_lin, p_1l, c2_true, p_2loop=p_2l, p_quad_cudeft=p_q, loop_order=2,
    )
    c2_fit = fit_background_counterterms(
        k, d_z, p_lin, p_1l, p2_ref, p_2loop_zk=p_2l, p_quad_zk=p_q,
        loop_order=2, k_c0=0.70, lam=0.0,
    )
    np.testing.assert_allclose(c2_fit, c2_true, rtol=1.0e-8, atol=1.0e-10)

    # Check template factor 0.5 on cudeft "quad" matches assemble_eft_pk.
    tpl = counterterm_templates(k, p_lin, p_1loop=p_1l, p_quad_cudeft=p_q, loop_order=2)
    p2_check = p_lin + p_1l + p_2l + np.einsum("za,azk->zk", c2_true, tpl)
    np.testing.assert_allclose(p2_check, p2_ref, rtol=1.0e-14, atol=0.0)


def test_uv_completion_continuity():
    """apply_uv_completion leaves k <= k_UV/D(z) untouched and matches continuously."""
    k = np.geomspace(1.0e-3, 10.0, 300)
    z = np.array([0.0, 1.0])
    d_z = np.array([1.0, 0.6])
    p_uv = (1.0e3 / (1.0 + k ** 2))[None, :] * (d_z[:, None] ** 2)
    p_eft = p_uv * (1.0 + 0.1 * k[None, :])
    k_match = 0.5 / d_z
    out = apply_uv_completion(k, p_eft, p_uv, k_match)

    for iz in range(2):
        below = k <= k_match[iz]
        above = k > k_match[iz]
        np.testing.assert_array_equal(out[iz, below], p_eft[iz, below])
        # Above k_match, out / p_uv is a constant A(z) matching p_eft / p_uv at k_match.
        ratios = out[iz, above] / p_uv[iz, above]
        np.testing.assert_allclose(ratios, ratios[0], rtol=1.0e-14, atol=0.0)
        amp_expected = float(np.interp(np.log(k_match[iz]), np.log(k), p_eft[iz])) / float(
            np.exp(np.interp(np.log(k_match[iz]), np.log(k), np.log(p_uv[iz])))
        )
        np.testing.assert_allclose(ratios[0], amp_expected, rtol=1.0e-13)


def test_eq86_fom_diagnostic_exact_small_noise():
    """Eq. (86) linear expansion matches exact FoM(F + diag(a))/FoM(F) - 1 at small a."""
    # Construct a correlated 4x4 SPD Fisher matrix.
    mat = np.array([
        [4.0, 1.2, -0.5, 0.3],
        [1.2, 3.0, 0.8, -0.4],
        [-0.5, 0.8, 2.5, 0.6],
        [0.3, -0.4, 0.6, 2.0],
    ])
    f_data = mat.T @ mat
    prior_diag = np.array([0.0, 0.0, 0.5, 1.0])
    names = ("w", "wa", "nuis1", "m1")
    eps = np.array([0.02, 0.05, 0.01, 0.0])
    sig_hat = np.array([1.0e-4, 2.0e-4, 1.5e-4, 0.0])

    diag = eq86_fom_diagnostic(f_data, prior_diag, sig_hat, eps, names, ("w", "wa"), stencil="5pt")
    assert diag["pass_1e_2"] is True
    assert 0.0 == diag["columns"]["m1"]["a_j"]
    for nm in names:
        r2 = diag["columns"][nm]["R2_j"]
        assert -1.0e-12 <= r2 <= 1.0 + 1.0e-12
    # Target parameters themselves have R^2 = 1 identically.
    np.testing.assert_allclose(diag["columns"]["w"]["R2_j"], 1.0, atol=1.0e-12)
    np.testing.assert_allclose(diag["columns"]["wa"]["R2_j"], 1.0, atol=1.0e-12)
    # First-order Eq. (86) matches exact ln(FoM_noisy / FoM) to O((dln FoM)^2).
    exact_dln = np.log(diag["fom_ratio_exact"])
    np.testing.assert_allclose(diag["dln_fom_eq86"], exact_dln, rtol=1.0e-3)


def test_stencils_and_shear_calibration_jacobian():
    """Five-point derivative is exact on quartics, fourth diff kills cubics, and d xi/dm is exact."""
    h = 0.05
    xs = np.array([-2.0 * h, -h, 0.0, h, 2.0 * h])
    # Quartic polynomial f(x) = 1 + 2x + 3x^2 - 4x^3 + 5x^4 -> f'(0) = 2, Delta^4 f = 24 * 5 * h^4.
    f = 1.0 + 2.0 * xs + 3.0 * xs ** 2 - 4.0 * xs ** 3 + 5.0 * xs ** 4
    d1 = five_point_derivative(f[0], f[1], f[3], f[4], h)
    d4 = fourth_difference(f[0], f[1], f[2], f[3], f[4])
    np.testing.assert_allclose(d1, 2.0, atol=1.0e-12)
    np.testing.assert_allclose(d4, 24.0 * 5.0 * (h ** 4), rtol=1.0e-12)

    # Whitened noise scales linearly with white noise amplitude.
    chol = np.diag([2.0, 2.0])
    assert np.isclose(whitened_fourth_diff_noise(np.array([2.0, 0.0]), chol), 1.0 / np.sqrt(70.0))

    # Analytic shear calibration Jacobian matches finite difference of (1+m_i)(1+m_j) xi_raw.
    rng = np.random.default_rng(7)
    pi, pj = roman_pair_indices(ROMAN_NSOURCE)
    raw_p = rng.normal(1.0e-4, 2.0e-5, size=(len(pi), ROMAN_NTHETA))
    raw_m = rng.normal(5.0e-5, 1.0e-5, size=(len(pi), ROMAN_NTHETA))
    m0 = np.linspace(-0.01, 0.01, ROMAN_NSOURCE)

    def _eval_cal(m_vec):
        cal = (1.0 + m_vec[pi]) * (1.0 + m_vec[pj])
        return np.concatenate(((raw_p * cal[:, None]).ravel(), (raw_m * cal[:, None]).ravel()))

    xi0 = _eval_cal(m0)
    jac = shear_calibration_jacobian(xi0, m_fid=m0)
    dm = 1.0e-6
    for k_bin in range(ROMAN_NSOURCE):
        mp = m0.copy()
        mm = m0.copy()
        mp[k_bin] += dm
        mm[k_bin] -= dm
        fd = (_eval_cal(mp) - _eval_cal(mm)) / (2.0 * dm)
        np.testing.assert_allclose(jac[:, k_bin], fd, rtol=1.0e-9, atol=1.0e-14)
