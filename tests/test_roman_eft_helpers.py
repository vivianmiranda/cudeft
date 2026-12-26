"""The tests of the formulas that the theory blocks and the Roman example share.

The Roman example (python/examples/roman_eft/README.md) forecasts the cosmic
shear of the Roman Space Telescope with the two-loop EFT of arXiv:2603.13031.
Cosmic shear is the correlation of the shapes of galaxies, which weak
gravitational lensing by the matter along the line of sight distorts. This
file tests numerical building blocks with known answers:

  - of python/cudeft/theory/ir_resummation.py: the B-splines in redshift,
    the no-wiggle spectrum and the IR damping, the fit of the background
    counterterms, and the UV completion;
  - of python/examples/roman_eft/roman_eft_common.py: the estimate of the
    noise of the figure of merit of a Fisher matrix, the finite differences,
    and the derivatives with respect to the shear calibration.

The file calls no loop integral and needs no cosmolike-core. roman_eft_common
is not part of the installed package, so the file adds its folder of the
repository to the import path (ROMAN_DIR). Without SciPy,
pytest.importorskip below skips the whole file. The sections The Roman
helpers: test_roman_eft_helpers.py and The Fisher and shear helpers:
test_roman_eft_helpers.py of tests/README.md explain the tests.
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

# The folder of roman_eft_common.py in the repository: parents[1] of this
# file is the root. sys.path is the list of folders where import looks for
# modules, and the folder goes first, once.
ROMAN_DIR = Path(__file__).resolve().parents[1] / "python" / "examples" / "roman_eft"
if str(ROMAN_DIR) not in sys.path:
    sys.path.insert(0, str(ROMAN_DIR))

from roman_eft_common import (  # noqa: E402
    ROMAN_NSOURCE,
    ROMAN_NTHETA,
    compute_roman_shear_covariance,
    eq86_fom_diagnostic,
    five_point_derivative,
    fourth_difference,
    roman_pair_indices,
    shear_calibration_jacobian,
    whitened_fourth_diff_noise,
)


def test_bspline_partition_of_unity_and_invertibility():
    """Clamped cubic B-splines sum to 1 on [0, 4], vanish outside, invert.

    bspline_basis gives the 9 cubic B-splines B_j(z) on 0 <= z <= 4. A
    B-spline is a smooth function made of cubic pieces between knots, and
    nonzero on at most four neighboring intervals. "Clamped": the end knots
    0 and 4 repeat four times, and the 5 interior knots 2/3, 4/3, 2, 8/3 and
    10/3 lie evenly between them (python/cudeft/theory/README.md, section
    Counterterm modes and parameter names). The checks:
      - at 201 redshifts from 0 to 4, the sum over j is 1 within 1e-13 (a
        partition of unity), and no value is below -1e-15;
      - at z = -0.5, 4.1 and 10, outside the interval, every value is 0;
      - the 9 x 9 matrix B_j(z_i) at the 9 evenly spaced z_i = 0, 0.5, ...,
        4 (three of them, 0, 2 and 4, are knots) has a condition number
        below 100. So the values of a spline at these redshifts fix its 9
        coefficients. The condition number, the ratio of the largest to the
        smallest singular value, bounds how much a relative error of the
        values grows in the coefficients.
    """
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


def test_eh_nowiggle_independent_and_units():
    """eh_nowiggle matches Eisenstein & Hu (1998) Eqs. (26)-(31) with correct h units.

    Verifies that the sound horizon s [Mpc] is converted to Mpc/h before
    multiplying k [h/Mpc], placing the Gamma_eff bend at k = 0.0230 h/Mpc
    (rather than 0.0155 h/Mpc) for the defaults Omega_m=0.315, Omega_b=0.049,
    h=0.674, ns=0.965.
    """
    omegam, omegab, h, ns = 0.315, 0.049, 0.674, 0.965
    k_h = np.geomspace(1.0e-4, 10.0, 200)
    k_phys = k_h * h  # 1/Mpc
    omh2 = omegam * h * h
    obh2 = omegab * h * h
    fb = omegab / omegam
    s_mpc = 44.5 * np.log(9.83 / omh2) / np.sqrt(1.0 + 10.0 * (obh2 ** 0.75))
    # Verify bend position 0.43 * k_phys * s_mpc = 1 -> k_h = 1 / (0.43 * h * s_mpc).
    k_bend_h = 1.0 / (0.43 * h * s_mpc)
    assert np.isclose(k_bend_h, 0.0230, atol=2.0e-4)

    alpha_g = 1.0 - 0.328 * np.log(431.0 * omh2) * fb + 0.38 * np.log(22.3 * omh2) * fb * fb
    gamma_eff = omegam * h * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k_phys * s_mpc) ** 4))
    q = k_h * ((2.7255 / 2.7) ** 2) / gamma_eff
    l0 = np.log(2.0 * np.e + 1.8 * q)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    t0 = l0 / (l0 + c0 * q * q)
    expected = (k_h ** ns) * (t0 ** 2)
    actual = eh_nowiggle(k_h, omegam=omegam, omegab=omegab, h=h, ns=ns)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=0.0)


def test_nowiggle_and_ir_damping_behavior():
    """The no-wiggle filter removes BAO on non-EH spectra, joins smoothly, and j_2 is accurate.

    Tests:
      - BAO removal on both an eh_nowiggle baseline and an independent BBKS
        smooth spectrum whose broad shape differs from eh_nowiggle;
      - C^2 continuity across k = 1 h/Mpc (no step where the blend band ends);
      - Sigma^2 accuracy in the small-x cancellation regime (x ~ 1e-4 to 1e-3)
        compared against scipy.special.spherical_jn quadrature;
      - ir_resum_piece identity when X = X_nw and monotonic damping D_0 <= D_1 <= D_2.
    """
    from scipy.special import spherical_jn

    k = np.geomspace(1.0e-4, 10.0, 800)
    # Independent BBKS+Sugiyama smooth baseline (same baryon shape suppression
    # as Omega_b=0.0504, but a different functional form than eh_nowiggle).
    omegam_t, omegab_t, h_t, ns_t = 0.329, 0.0504, 0.662, 0.959
    gamma_sugi = omegam_t * h_t * np.exp(-omegab_t - np.sqrt(2.0 * h_t) * omegab_t / omegam_t)
    q_bbks = k / gamma_sugi
    t_bbks = (
        np.log(1.0 + 2.34 * q_bbks)
        / (2.34 * q_bbks)
        * (
            1.0
            + 3.89 * q_bbks
            + (16.1 * q_bbks) ** 2
            + (5.46 * q_bbks) ** 3
            + (6.71 * q_bbks) ** 4
        ) ** (-0.25)
    )
    p_bbks = 2.0e4 * (k ** ns_t) * (t_bbks ** 2)
    # Test EH baseline, a smoothly differing non-EH spectrum with matching k->0
    # primordial slope (like a Boltzmann spectrum), and BBKS+Sugiyama.
    p_eh = 2.0e4 * eh_nowiggle(k, omegam=omegam_t, omegab=omegab_t, h=h_t, ns=ns_t)
    p_warped = p_eh * (1.0 + 0.12 * (k / (0.15 + k)))
    env = np.exp(-0.5 * ((k / 0.18) ** 2)) * (1.0 - np.exp(-((k / 0.03) ** 4)))
    for p_smooth, max_frac in ((p_eh, 0.25), (p_warped, 0.25), (p_bbks, 0.40)):
        p_wig = p_smooth * (1.0 + 0.06 * env * np.sin(k * 105.0))
        p_nw = nowiggle_spectrum(k, p_wig, omegam=0.329, omegab=0.0504, h=0.662, ns=0.959)
        assert np.all(p_nw > 0.0)
        band = (k >= 0.04) & (k <= 0.25)
        err_in = np.max(np.abs(p_wig[band] / p_smooth[band] - 1.0))
        err_out = np.max(np.abs(p_nw[band] / p_smooth[band] - 1.0))
        assert err_out < max_frac * err_in

    # Continuity across the upper blend edge k = 1.0 h/Mpc: even with an
    # artificial residual wiggle at k = 1, P_nw must join P_lin without a step.
    k_edge = np.sort(np.unique(np.concatenate([k, [0.999, 1.0, 1.001]])))
    p_edge_s = 2.0e4 * eh_nowiggle(k_edge, omegam=0.329, omegab=0.0504, h=0.662, ns=0.959)
    p_edge_w = p_edge_s * (1.0 + 0.05 * np.sin(k_edge * 105.0))
    p_edge_nw = nowiggle_spectrum(k_edge, p_edge_w, omegam=0.329, omegab=0.0504, h=0.662, ns=0.959)
    idx_1 = int(np.searchsorted(k_edge, 1.0))
    np.testing.assert_allclose(p_edge_nw[idx_1], p_edge_w[idx_1], rtol=1.0e-13, atol=0.0)
    np.testing.assert_allclose(
        p_edge_nw[idx_1 - 1] / p_edge_w[idx_1 - 1],
        1.0,
        rtol=0.0,
        atol=1.0e-6,
    )

    # Sigma^2(0) [(Mpc/h)^2]: check against dense 50,000-point trapezoidal
    # quadrature at r_bao_h = 105 Mpc/h AND in the small-x cancellation regime.
    sig2 = ir_damping_sigma2(k, p_nw, r_bao_h=105.0, k_s=0.20)
    assert np.isfinite(sig2) and 0.0 < sig2 < 200.0

    from scipy.interpolate import CubicSpline
    q_dense = np.geomspace(1.0e-4, 0.20, 50_000)
    lnq_dense = np.log(q_dense)
    pq_dense = np.exp(CubicSpline(np.log(k), np.log(p_nw))(lnq_dense))
    x_dense = q_dense * 105.0
    integrand_dense = q_dense * pq_dense * (1.0 - spherical_jn(0, x_dense) + 2.0 * spherical_jn(2, x_dense))
    dlnq_dense = np.diff(lnq_dense)
    sig2_dense = float(
        np.sum(0.5 * (integrand_dense[:-1] + integrand_dense[1:]) * dlnq_dense)
        / (6.0 * np.pi * np.pi)
    )
    np.testing.assert_allclose(sig2, sig2_dense, rtol=1.0e-6, atol=0.0)

    # Small-x test (r_bao_h = 0.01 -> x in [1e-6, 2e-3]) against spherical_jn.
    sig2_small = ir_damping_sigma2(k, p_bbks, r_bao_h=0.01, k_s=0.20, n_q=192)
    u, w = np.polynomial.legendre.leggauss(192)
    ln_ratio = np.log(0.20 / 1.0e-4)
    lnq = 0.5 * ln_ratio * (u + 1.0) + np.log(1.0e-4)
    q_nodes = np.exp(lnq)
    w_q = 0.5 * ln_ratio * q_nodes * w
    pq = np.exp(CubicSpline(np.log(k), np.log(p_bbks))(lnq))
    x_small = q_nodes * 0.01
    bracket_ref = 1.0 - spherical_jn(0, x_small) + 2.0 * spherical_jn(2, x_small)
    sig2_small_ref = float(np.sum(pq * w_q * bracket_ref) / (6.0 * np.pi * np.pi))
    np.testing.assert_allclose(sig2_small, sig2_small_ref, rtol=1.0e-9, atol=0.0)

    # X = X_nw has no wiggles to damp, so ir_resum_piece returns X_nw.
    res = ir_resum_piece(p_nw, p_nw, k, sig2, loop_order=2, piece_order=0)
    np.testing.assert_allclose(res, p_nw, rtol=1.0e-14, atol=0.0)

    # The damping factors of orders 0, 1 and 2 at S = k^2 Sigma^2 >= 0 grow
    # with the order, up to 1e-15 of rounding.
    d0 = ir_damping_factor(k, sig2, 0)
    d1 = ir_damping_factor(k, sig2, 1)
    d2 = ir_damping_factor(k, sig2, 2)
    assert np.all((d0 <= d1 + 1e-15) & (d1 <= d2 + 1e-15))


def test_counterterm_exact_linear_recovery():
    """fit_background_counterterms recovers the coefficients of a known model.

    The fit (python/cudeft/theory/README.md, section The background
    counterterms) finds, at each redshift, the coefficients c(z) of the
    counterterms whose EFT spectrum comes closest to a reference spectrum
    P_ref, by least squares over 0.01 h/Mpc <= k <= k_c0/D(z). The inputs
    have 4 redshifts from 0 to 2, D(z) = 1/(1 + 0.7 z), and 200 wavenumbers
    from 1e-3 to 2 h/Mpc, with k in h/Mpc below:
      - P_lin = D^2 P_0, with P_0 from eh_nowiggle;
      - toy loops, each a power of k times P_0: P_1loop = 0.15 k^1.3 D^4 P_0,
        quad = 0.08 k^0.9 D^4 P_0 and P_2loop = -0.05 k^2.1 D^6 P_0.
    P_ref is the EFT spectrum of known coefficients, from assemble_eft_pk.
    The EFT spectrum is linear in the coefficients, so a fit without the
    penalty of smoothness (lam = 0) finds them exactly, up to rounding:
      - one loop, the coefficient c_s1_sq at each redshift, with
        k_c0 = 0.25 h/Mpc: within 1e-10 of the value, plus 1e-12;
      - two loops, the 5 coefficients at each redshift, with
        k_c0 = 0.70 h/Mpc: within 1e-8 of the value, plus 1e-10.

    Then the test checks that assemble_eft_pk forms
    P_lin + P_1loop + P_2loop + sum_a c_a(z) T_a(k, z), with the templates
    T_a of counterterm_templates, within 1e-14. What it does not cover: the
    reference, the fit and this last check all take the templates of
    counterterm_templates, so the test cannot see a wrong factor in a
    template, such as the factor 0.5 of the term quad.
    """
    # Toy spectra [4, 200]: P_lin grows as D^2, the one-loop terms as D^4
    # and the two-loop term as D^6, as the loops of p_mm do.
    k = np.geomspace(1.0e-3, 2.0, 200)
    z = np.array([0.0, 0.5, 1.0, 2.0])
    d_z = 1.0 / (1.0 + 0.7 * z)
    p_l0 = 1.0e4 * eh_nowiggle(k, 0.329, 0.0504, 0.662, 0.959)
    p_lin = p_l0[None, :] * (d_z[:, None] ** 2)
    p_1l = (0.15 * (k ** 1.3) * p_l0)[None, :] * (d_z[:, None] ** 4)
    p_q = (0.08 * (k ** 0.9) * p_l0)[None, :] * (d_z[:, None] ** 4)
    p_2l = (-0.05 * (k ** 2.1) * p_l0)[None, :] * (d_z[:, None] ** 6)

    # One loop: one coefficient c_s1_sq at each redshift, [4, 1], fitted up
    # to k_c0/D(z) with k_c0 = 0.25 h/Mpc, without the penalty (lam = 0).
    c1_true = np.array([[0.18], [0.10], [0.05], [0.01]])
    p1_ref = assemble_eft_pk(k, p_lin, p_1l, c1_true, loop_order=1)
    c1_fit = fit_background_counterterms(
        k, d_z, p_lin, p_1l, p1_ref, loop_order=1, k_c0=0.25, lam=0.0,
    )
    np.testing.assert_allclose(c1_fit, c1_true, rtol=1.0e-10, atol=1.0e-12)

    # Two loops: the 5 coefficients at each redshift, [4, 5], in the order of
    # COUNTERTERM_NAMES_2LOOP (c_bar_s_sq, c_s1_sq, c_quad, c_bar_4,
    # c_bar_stoch), fitted with k_c0 = 0.70 h/Mpc and lam = 0.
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

    # Independent check of every two-loop counterterm template against its
    # explicit closed-form definition (including the 0.5 factor on p_quad_cudeft
    # and the 10^3 scaling of c_bar_stoch).
    tpl = counterterm_templates(k, p_lin, p_1loop=p_1l, p_quad_cudeft=p_q, loop_order=2, k_nl=1.0)
    two_pi2 = 2.0 * (np.pi ** 2)
    pi4 = np.pi ** 4
    np.testing.assert_allclose(tpl[0], -two_pi2 * (k[None, :] ** 2) * p_lin, rtol=1.0e-14, atol=0.0)
    np.testing.assert_allclose(tpl[1], -two_pi2 * (k[None, :] ** 2) * p_1l, rtol=1.0e-14, atol=0.0)
    np.testing.assert_allclose(tpl[2], -two_pi2 * (k[None, :] ** 2) * (0.5 * p_q), rtol=1.0e-14, atol=0.0)
    np.testing.assert_allclose(tpl[3], -pi4 * (k[None, :] ** 4) * p_lin, rtol=1.0e-14, atol=0.0)
    np.testing.assert_allclose(
        tpl[4],
        np.broadcast_to(-pi4 * 1.0e3 * (k[None, :] ** 4), p_lin.shape),
        rtol=1.0e-14,
        atol=0.0,
    )
    p2_check = p_lin + p_1l + p_2l + np.einsum("za,azk->zk", c2_true, tpl)
    np.testing.assert_allclose(p2_check, p2_ref, rtol=1.0e-14, atol=0.0)


def test_uv_completion_continuity():
    """apply_uv_completion keeps the EFT spectrum up to k_UV/D(z), then joins.

    Above the join the result is A(z) P_UV, with the constant A(z) that
    joins the two spectra, P_EFT/P_UV at k_UV/D(z)
    (python/cudeft/theory/README.md, section The UV completion). Two
    redshifts have D = 1 and 0.6 and k_UV = 0.5 h/Mpc, so the joins are at
    0.5 and 0.833 h/Mpc. P_UV = 1e3 D^2/(1 + k^2) and P_EFT = P_UV (1 + 0.1 k),
    k in h/Mpc, at 300 wavenumbers from 1e-3 to 10 h/Mpc. At each redshift:
      - at and below the join, the result equals P_EFT bit for bit;
      - above it, the ratio to P_UV is one constant within 1e-14, equal
        within 1e-13 to the ratio of the two spectra at the join. There
        P_EFT is interpolated linearly in ln k, and P_UV in ln P against
        ln k, as the function does.
    """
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
        # Above k_match, out/p_uv is one constant A(z), equal to p_eft/p_uv
        # interpolated at k_match.
        ratios = out[iz, above] / p_uv[iz, above]
        np.testing.assert_allclose(ratios, ratios[0], rtol=1.0e-14, atol=0.0)
        amp_expected = float(np.interp(np.log(k_match[iz]), np.log(k), p_eft[iz])) / float(
            np.exp(np.interp(np.log(k_match[iz]), np.log(k), np.log(p_uv[iz])))
        )
        np.testing.assert_allclose(ratios[0], amp_expected, rtol=1.0e-13)


def test_eq86_fom_diagnostic_exact_small_noise():
    """The first-order estimate of eq86_fom_diagnostic matches the exact one.

    The Fisher matrix. For data m with covariance Sigma (not the damping
    scale Sigma^2 of the test above), it is F = J^T Sigma^-1 J, with
    J_ij = dm_i/dtheta_j the derivatives of the data with respect to the
    parameters theta. Its inverse approximates the covariance of the
    parameters.

    The figure of merit (FoM) of a pair of parameters is det(C_w)^(-1/2),
    with C_w the 2 x 2 block of F^-1 of the pair: the smaller the error
    ellipse of the pair, the larger the FoM.

    The noise (python/examples/roman_eft/README.md, section Estimating
    derivative noise and FoM inflation). The derivatives come from
    five-point differences: the model at p_j - 2 eps_j, p_j - eps_j,
    p_j + eps_j and p_j + 2 eps_j, the points of the stencil.

    With Sigma = L L^T, the vector L^-1 n gives the noise n of one
    evaluation in units of the errors of the data, without correlation:
    the whitened noise. sigma_hat_j^2 is the expected |L^-1 n|^2 over all
    the data.

    Such noise at the four points adds on average
    a_j = (130/144) (sigma_hat_j/eps_j)^2 to the diagonal element j of F,
    and so raises the FoM.

    The first-order estimate, equation (5) of that README section:
    delta ln FoM = (1/2) sum_j R_j^2 a_j sigma_j^2, with
    sigma_j^2 = (F^-1)_jj and R_j^2 the fraction of the variance of
    parameter j that the pair explains.

    The function asks for sum_j R_j^2 a_j sigma_j^2 < 1e-2, a predicted
    rise of the FoM below 0.5%. The 86 in the names is a label; the same
    README section says where it comes from.

    The test. F = M^T M of 4 parameters, from a fixed 4 x 4 matrix M. Their
    names only label the columns of this toy: w and wa (as the parameters
    w_0 and w_a of the equation of state of dark energy), nuis1 (a
    nuisance parameter) and m1 (as a shear calibration bias).

    Gaussian priors on nuis1 and m1 add the inverse variances 0.5 and 1 to
    the diagonal, and the pair of the FoM is (w, wa). The column of m1 has
    no noise and no step, as an analytic derivative has. The checks:
      - the criterion passes;
      - a_j = 0 for m1;
      - every R_j^2 lies in [0, 1], and R_j^2 = 1 for w and wa, within
        1e-12;
      - the first-order delta ln FoM equals the exact
        ln[FoM(F + diag(a))/FoM(F)] within 1e-3 relative.
    Example: for w, sigma_hat = 1e-4 and eps = 0.02 give
    a = (130/144) (1e-4/0.02)^2 = 2.26e-5.

    What it does not cover: the values of a_j other than 0. The exact ratio
    takes the same a_j as the estimate, so the test also passes with
    another weight of moderate size, such as 0.5 or 1, in place of the
    130/144 of the five-point derivative.
    """
    # F = M^T M is symmetric and positive definite: every row of M has a
    # diagonal element larger than the sum of the sizes of the others, so M
    # is invertible. The elements off the diagonal correlate the parameters.
    mat = np.array([
        [4.0, 1.2, -0.5, 0.3],
        [1.2, 3.0, 0.8, -0.4],
        [-0.5, 0.8, 2.5, 0.6],
        [0.3, -0.4, 0.6, 2.0],
    ])
    f_data = mat.T @ mat
    # For each parameter of names: the inverse variance of its prior (0 for
    # no prior), the step eps_j of its derivative, and the noise sigma_hat_j.
    prior_diag = np.array([0.0, 0.0, 0.5, 1.0])
    names = ("w", "wa", "nuis1", "m1")
    eps = np.array([0.02, 0.05, 0.01, 0.0])
    sig_hat = np.array([1.0e-4, 2.0e-4, 1.5e-4, 0.0])

    diag = eq86_fom_diagnostic(f_data, prior_diag, sig_hat, eps, names, ("w", "wa"), stencil="5pt")
    assert diag["pass_1e_2"] is True
    assert 0.0 == diag["columns"]["m1"]["a_j"]
    # Independently check the five-point stencil noise weight 130/144.
    for idx_col, nm in enumerate(names):
        expected_a = (130.0 / 144.0) * (sig_hat[idx_col] / eps[idx_col]) ** 2 if eps[idx_col] > 0.0 else 0.0
        np.testing.assert_allclose(diag["columns"][nm]["a_j"], expected_a, rtol=1.0e-13, atol=0.0)
        r2 = diag["columns"][nm]["R2_j"]
        assert -1.0e-12 <= r2 <= 1.0 + 1.0e-12
    # Independently check the three-point stencil noise weight 1/2.
    diag_3pt = eq86_fom_diagnostic(f_data, prior_diag, sig_hat, eps, names, ("w", "wa"), stencil="3pt")
    np.testing.assert_allclose(
        diag_3pt["columns"]["w"]["a_j"],
        0.5 * (sig_hat[0] / eps[0]) ** 2,
        rtol=1.0e-13,
        atol=0.0,
    )
    # For j in the pair, the vector (F^-1)_{w,j} is a column of C_w, so
    # R_j^2 = (C_w)_jj/sigma_j^2 = 1, up to rounding.
    np.testing.assert_allclose(diag["columns"]["w"]["R2_j"], 1.0, atol=1.0e-12)
    np.testing.assert_allclose(diag["columns"]["wa"]["R2_j"], 1.0, atol=1.0e-12)
    # The first-order estimate against the exact ln[FoM(F + diag(a))/FoM(F)].
    # The two differ at second order in a.
    exact_dln = np.log(diag["fom_ratio_exact"])
    np.testing.assert_allclose(diag["dln_fom_eq86"], exact_dln, rtol=1.0e-3)


def test_stencils_and_shear_calibration_jacobian():
    """The finite differences are exact where they should be, and dxi/dm too.

    The stencils, with the step h = 0.05 (a step, not the Hubble h) and the
    quartic f(x) = 1 + 2x + 3x^2 - 4x^3 + 5x^4:
      - five_point_derivative, [f(-2h) - 8 f(-h) + 8 f(h) - f(2h)]/(12 h),
        is exact for polynomials up to degree 4, so it must give f'(0) = 2
        within 1e-12;
      - fourth_difference, f(-2h) - 4 f(-h) + 6 f(0) - 4 f(h) + f(2h), is 0
        for a cubic and 24 h^4 times the coefficient of x^4, so it must give
        120 h^4 = 7.5e-4 within 1e-12 relative.

    Whitened noise. With the Cholesky factor L of the data covariance,
    Sigma = L L^T, a data vector v with this covariance gives L^-1 v, whose
    noise has variance 1 in every element and no correlation: it is
    whitened. whitened_fourth_diff_noise gives |L^-1 Delta^4 m|/sqrt(70),
    because the fourth difference multiplies the variance of independent
    noise by 1 + 16 + 36 + 16 + 1 = 70.

    With Delta^4 m = (2, 0) and L = diag(2, 2) it must give 1/sqrt(70),
    within the default tolerance of np.isclose: 1e-5 of the value plus
    1e-8.

    The shear calibration. The galaxies of the Roman example lie in 8 bins
    of redshift. The measured correlation of the shapes of bins i and j is
    (1 + m_i)(1 + m_j) xi_ij, with a bias m_i of each bin. The data hold the
    two correlation functions xi_+ and xi_- of the 36 pairs i <= j at 15
    angles, 1080 numbers; here xi_ij are seeded random numbers, and m_i
    runs from -0.01 to 0.01.

    shear_calibration_jacobian gives the derivatives with respect to the 8
    biases in closed form, [1080, 8]. They must agree within 1e-9 relative
    with central differences of step 1e-6. These are exact here up to
    rounding, because each datum is at most quadratic in each bias, and a
    central difference is exact for a quadratic.
    """
    h = 0.05
    xs = np.array([-2.0 * h, -h, 0.0, h, 2.0 * h])
    # f(x) = 1 + 2x + 3x^2 - 4x^3 + 5x^4 at x = -2h ... 2h: f'(0) = 2, and the
    # fourth difference is 24 h^4 times the coefficient 5 of x^4.
    f = 1.0 + 2.0 * xs + 3.0 * xs ** 2 - 4.0 * xs ** 3 + 5.0 * xs ** 4
    d1 = five_point_derivative(f[0], f[1], f[3], f[4], h)
    d4 = fourth_difference(f[0], f[1], f[2], f[3], f[4])
    np.testing.assert_allclose(d1, 2.0, atol=1.0e-12)
    np.testing.assert_allclose(d4, 24.0 * 5.0 * (h ** 4), rtol=1.0e-12)

    # With L = diag(2, 2), L^-1 (2, 0) = (1, 0), of length 1, so the noise is
    # 1/sqrt(70).
    chol = np.diag([2.0, 2.0])
    assert np.isclose(whitened_fourth_diff_noise(np.array([2.0, 0.0]), chol), 1.0 / np.sqrt(70.0))

    # The derivatives of (1 + m_i)(1 + m_j) xi_ij with respect to the biases.
    # pi and pj are the bins i and j of the 36 pairs i <= j (np.triu_indices),
    # and raw_p, raw_m hold xi_+ and xi_- [36, 15]: one row for each pair.
    rng = np.random.default_rng(7)
    pi, pj = roman_pair_indices(ROMAN_NSOURCE)
    raw_p = rng.normal(1.0e-4, 2.0e-5, size=(len(pi), ROMAN_NTHETA))
    raw_m = rng.normal(5.0e-5, 1.0e-5, size=(len(pi), ROMAN_NTHETA))
    m0 = np.linspace(-0.01, 0.01, ROMAN_NSOURCE)

    def _eval_cal(m_vec):
        """The calibrated data vector for the biases m_vec.

        Each pair gets the factor (1 + m_i)(1 + m_j). The vector holds xi_+
        of all pairs, then xi_- of all pairs; each pair has its 15 angles in
        a row, the layout of the data of the Roman example.

        Arguments:
          m_vec = the biases m_i of the 8 bins [8].

        Returns:
          the data [1080].
        """
        cal = (1.0 + m_vec[pi]) * (1.0 + m_vec[pj])
        return np.concatenate(((raw_p * cal[:, None]).ravel(), (raw_m * cal[:, None]).ravel()))

    xi0 = _eval_cal(m0)
    jac = shear_calibration_jacobian(xi0, m_fid=m0)
    # One iteration moves the bias of bin k_bin by +dm and by -dm, and
    # compares column k_bin of the Jacobian with the central difference.
    dm = 1.0e-6
    for k_bin in range(ROMAN_NSOURCE):
        mp = m0.copy()
        mm = m0.copy()
        mp[k_bin] += dm
        mm[k_bin] -= dm
        fd = (_eval_cal(mp) - _eval_cal(mm)) / (2.0 * dm)
        np.testing.assert_allclose(jac[:, k_bin], fd, rtol=1.0e-9, atol=1.0e-14)


def test_covariance_cache_rejects_stale_or_untagged_file(tmp_path):
    """compute_roman_shear_covariance refuses a cache lacking or mismatching metadata."""
    nz_dummy = np.zeros((400, 9), dtype=np.float64)
    nz_dummy[:, 0] = np.arange(0.005, 4.0, 0.01)

    untagged = tmp_path / "untagged.npz"
    np.savez(untagged, covariance=np.eye(2))
    with pytest.raises(ValueError, match="cache_meta_sha256"):
        compute_roman_shear_covariance(nz_centers=nz_dummy, cache_path=untagged)

    mismatched = tmp_path / "mismatched.npz"
    np.savez(mismatched, covariance=np.eye(2), cache_meta_sha256=np.array("0" * 64))
    with pytest.raises(ValueError, match="does not match"):
        compute_roman_shear_covariance(nz_centers=nz_dummy, cache_path=mismatched)
