"""No-wiggle spectrum, IR resummation, counterterms and UV completion.

How to read this module
-----------------------
This module holds the steps of the effective field theory (EFT) of the
matter power spectrum that come after the loop integrals of cudeft.p_mm.
EFTPowerProducer of cudeft_pk/model.py calls them, and so does the Roman
example (python/examples/roman_eft/roman_eft_pca.py). They depend on no
survey. The page python/cudeft/theory/README.md, called the theory README
below, explains each step with equations. Read the four parts of this
module, under the banners 1 to 4, in order:

  1. eh_nowiggle, nowiggle_spectrum, ir_damping_sigma2, ir_damping_factor
     and ir_resum_piece: the no-wiggle spectrum and IR resummation (theory
     README, section IR resummation).
  2. bspline_basis: the functions of redshift of the counterterms (section
     Counterterm modes and parameter names).
  3. counterterm_templates, assemble_eft_pk and fit_background_counterterms:
     the EFT spectrum and the fit of its coefficients (sections The EFT
     matter power spectrum and counterterms, and The background
     counterterms).
  4. apply_uv_completion: the spectrum above the scale where the EFT is not
     trusted (section The UV completion).

The EFT spectrum, its counterterms, the background fit and the UV
completion follow arXiv:2603.13031, for the matter power spectrum in real
space, that is, without the distortions of redshift space. The scheme of
IR resummation differs from that of the paper (theory README, section IR
resummation).

The terms
---------
  - EFT. The effective field theory of large-scale structure adds
    counterterms to the loops of perturbation theory.
  - Counterterm. A known shape in k, such as k^2 P_lin(k), times a free
    coefficient. The cutoff Lambda is a setting (10 h/Mpc by default) far
    above the scales that the theory describes. The loops include momenta
    up to Lambda, where perturbation theory fails, and the counterterms
    absorb this dependence on Lambda. They also describe the effect of
    small-scale physics on large scales. An analysis fits their
    coefficients to data.
  - IR and UV. Infrared (IR) means small k, or large scales. Ultraviolet
    (UV) means large k, or small scales.
  - BAO and the no-wiggle spectrum. The baryon acoustic oscillations (BAO)
    are wiggles of P_lin(k) with a period of about 2 pi/(105 Mpc/h) in k.
    The no-wiggle spectrum P_nw(k) has the broad shape of P_lin(k) without
    the wiggles.
  - IR resummation. Flows of matter on large scales damp the wiggles by
    about exp(-k^2 Sigma^2). A loop expansion of fixed order holds only the
    first terms of the series of this exponential. IR resummation keeps the
    whole exponential, for the wiggles only.
  - UV completion. Above k_UV/D(z) another nonlinear spectrum replaces the
    EFT, with a factor that makes the two meet.
  - B-spline. A polynomial of z on each interval between two knots, nonzero
    on a few neighboring intervals only (bspline_basis).

Units: k in h/Mpc, P in (Mpc/h)^3, distances in Mpc/h (including the sound
horizon sound_h in eh_nowiggle). The coefficients of the
counterterms are pure numbers, with the pivot k_NL = 1 h/Mpc.
"""

from __future__ import annotations

import numpy as np


# The names of the counterterm coefficients, in the order of the vector c of
# the theory README (section The EFT matter power spectrum and
# counterterms). counterterm_templates returns the shapes in this order.
#   c_s1_sq     = c_{s,1}^2, the square of the effective sound speed of the
#                 matter fluid. It multiplies k^2 P_lin at one loop, and
#                 k^2 P_1loop at two loops.
#   c_bar_s_sq  = c_{s,1}^2 + c_{s,2}^2. Both coefficients multiply
#                 k^2 P_lin at two loops, so the data see only their sum.
#   c_quad      = the coefficient of the counterterm of delta^2, with delta
#                 the density contrast. It multiplies k^2 P_quad. The term
#                 "quad" of cudeft.p_mm is 2 P_quad.
#   c_bar_4     = (c_{s,1}^2)^2 - 2 c_4. It multiplies k^4 P_lin.
#   c_bar_stoch = the coefficient of the shape k^4 alone. The code uses
#                 c_stoch = 10^3 c_bar_stoch (Mpc/h)^3, so c_bar_stoch is
#                 c_stoch in units of 10^3 (Mpc/h)^3 (T_4 of
#                 counterterm_templates). The text of arXiv:2603.13031
#                 writes the opposite relation, c_bar_stoch = 10^3 c_stoch.
# c_{s,2}^2, c_4, c_quad and c_stoch are the coefficients of the two-loop
# counterterms of arXiv:2603.13031.
COUNTERTERM_NAMES_1LOOP = ("c_s1_sq",)
COUNTERTERM_NAMES_2LOOP = (
    "c_bar_s_sq",
    "c_s1_sq",
    "c_quad",
    "c_bar_4",
    "c_bar_stoch",
)

# The pivot k_NL of the counterterms [h/Mpc]. It makes the coefficients pure
# numbers. It is not the scale where perturbation theory fails.
DEFAULT_K_NL = 1.0

# The defaults of the damping scale Sigma^2 (ir_damping_sigma2), the
# no-wiggle smoothstep blend band (nowiggle_spectrum), and the small-x
# spherical Bessel Taylor switches.
DEFAULT_IR_KS = 0.20     # k_IR [h/Mpc]: Sigma^2 integrates q < k_IR
DEFAULT_R_BAO_H = 105.0  # r_BAO [Mpc/h], the scale of the BAO peak
NOWIGGLE_BAND_KMIN = 0.003   # lower edge of P_nw blend band [h/Mpc]
NOWIGGLE_BAND_KMAX = 1.0     # upper edge of P_nw blend band [h/Mpc]
NOWIGGLE_RISE_KMAX = 0.020   # upper end of lower smoothstep ramp [h/Mpc]
NOWIGGLE_FALL_KMIN = 0.420   # lower end of upper smoothstep ramp [h/Mpc]
J0_SERIES_SWITCH = 1.0e-2    # x <= switch uses Taylor series for j_0(x)
J2_SERIES_SWITCH = 0.1       # x <= switch uses Taylor series for j_2(x)

# The default B-splines in redshift (bspline_basis): nine on [0, 4], the
# n_B = 9 of arXiv:2603.13031. The paper places nine spline points 0.5
# apart. The clamped knots of bspline_basis lie 2/3 apart instead: 2/3,
# 4/3, 2, 8/3 and 10/3 inside [0, 4].
DEFAULT_SPLINE_NB = 9      # number n_B of B-splines
DEFAULT_SPLINE_ZMIN = 0.0  # first knot, z_min
DEFAULT_SPLINE_ZMAX = 4.0  # last knot, z_max


def _require_scipy():
    """Import the two functions and the two classes of SciPy of this module.

    The functions are dst and idst, the classes BSpline and CubicSpline.

    The functions that need SciPy call this helper, so SciPy is imported
    when they run, not at the import of the module: `import cudeft` and
    `import cudeft.theory` need NumPy only.

    Returns:
      tuple (dst, idst, BSpline, CubicSpline) of scipy.fft and
      scipy.interpolate.

    Raises:
      ModuleNotFoundError if SciPy is not installed. The message says how
      to install it.
    """
    try:
        from scipy.fft import dst, idst
        from scipy.interpolate import BSpline, CubicSpline
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "cudeft.theory.ir_resummation requires SciPy "
            "(install with: pip install scipy)."
        ) from exc
    return dst, idst, BSpline, CubicSpline


# ---------------------------------------------------------------------------
# 1. The no-wiggle spectrum and IR resummation
# ---------------------------------------------------------------------------

def eh_nowiggle(
    k_h: np.ndarray,      # wavenumbers [h/Mpc]
    omegam: float,        # Omega_m, matter today
    omegab: float,        # Omega_b, baryons today
    h: float,             # H0/(100 km/s/Mpc)
    ns: float,            # n_s, the primordial spectral index
) -> np.ndarray:
    """Return the smooth spectrum without wiggles of arXiv:astro-ph/9709112.

    The fit is that of the section Effective Shape of the paper. T_0(q) is
    the transfer function of matter without baryons, and q = k Theta^2 /
    Gamma_eff(k), with Theta = T_CMB/(2.7 K) and T_CMB = 2.7255 K. The
    shape parameter Gamma_eff falls from Omega_m h at large scales to
    alpha_Gamma Omega_m h below the sound horizon s, because the baryons
    suppress the growth there. s is the distance that sound travels in the
    plasma of photons and baryons before the baryons decouple from the
    photons. The result is k^n_s T_0(q)^2.

    The amplitude has no normalization: nowiggle_spectrum uses only the
    ratio P_lin/P_EH.

    Units. q of the paper takes k in h/Mpc, as here. In Gamma_eff the paper
    writes 0.43 k_phys s_phys with k_phys in 1/Mpc and s_phys in Mpc. Here k
    is in h/Mpc, so k_phys s_phys = k (h s_phys) = k sound_h, where sound_h
    is the sound horizon in Mpc/h. With the defaults of nowiggle_spectrum
    (Omega_m = 0.315, Omega_b = 0.049, h = 0.674), s_phys = 149.9 Mpc,
    sound_h = 101.0 Mpc/h, and the bend 0.43 k sound_h = 1 sits at
    k = 0.0230 h/Mpc.

    Arguments:
      k_h    = wavenumbers [h/Mpc], positive, any shape.
      omegam = Omega_m, the density of matter today over the critical
               density.
      omegab = Omega_b, the same for the baryons.
      h      = H0/(100 km/s/Mpc).
      ns     = n_s, the spectral index of the primordial spectrum.

    Returns:
      P_EH(k) up to a constant factor, a float64 array of the shape of k_h.
    """
    k = np.asarray(k_h, dtype=np.float64)
    omh2 = float(omegam) * float(h) * float(h)  # Omega_m h^2
    fb = float(omegab) / float(omegam)  # baryon fraction Omega_b/Omega_m
    # alpha_Gamma: the suppression of Gamma_eff below the sound horizon
    alpha_g = (
        1.0
        - 0.328 * np.log(431.0 * omh2) * fb
        + 0.38 * np.log(22.3 * omh2) * fb * fb
    )
    # s_phys is the Eisenstein-Hu sound horizon fit in Mpc; multiplying by h
    # converts it to Mpc/h so that k [h/Mpc] * sound_h [Mpc/h] is dimensionless.
    sound_h = (
        44.5
        * np.log(9.83 / omh2)
        / np.sqrt(1.0 + 10.0 * ((float(omegab) * float(h) * float(h)) ** 0.75))
        * float(h)
    )
    # Gamma_eff(k), the shape parameter
    gamma_eff = float(omegam) * float(h) * (
        alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k * sound_h) ** 4)
    )
    # q, and T_0(q) = L_0/(L_0 + C_0 q^2)
    q0 = k * ((2.7255 / 2.7) ** 2) / gamma_eff
    l0 = np.log(2.0 * np.e + 1.8 * q0)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q0)
    t0 = l0 / (l0 + c0 * q0 * q0)
    return (k ** float(ns)) * (t0 * t0)


def nowiggle_spectrum(
    k_h: np.ndarray,                 # increasing wavenumbers [h/Mpc] [nk]
    pk_h: np.ndarray,                # P_lin [(Mpc/h)^3] [nk]
    omegam: float = 0.315,           # Omega_m of P_EH
    omegab: float = 0.049,           # Omega_b of P_EH
    h: float = 0.674,                # H0/(100 km/s/Mpc) of P_EH
    ns: float = 0.965,               # n_s of P_EH
    r_lo: float = 60.0,              # first distance of the cut [Mpc/h]
    r_hi: float = 220.0,             # last distance of the cut [Mpc/h]
    n_dst: int = 1024,               # points of the sine transform
) -> np.ndarray:
    """Remove the BAO wiggles from P_lin(k): the no-wiggle spectrum P_nw(k).

    The wiggles are oscillations in k with the period 2 pi/r_BAO, so a
    transform from k to its conjugate distance r puts them near
    r = r_BAO = 105 Mpc/h. The method removes the band [r_lo, r_hi] there
    (theory README, section IR resummation). Its six steps, marked in the
    code:

      1. Flatten. Divide P_lin by P_EH of eh_nowiggle. The ratio is nearly
         flat, apart from the wiggles.
      2. Resample. A cubic spline in ln k puts ln(P_lin/P_EH) on N = n_dst
         points evenly spaced in k (not in ln k), from k_lo to k_hi. The
         straight line through the two end values is subtracted, so the
         function is 0 at both ends.
      3. Transform. The discrete sine transform of type I (DST-I) writes
         the N values as a sum of sines of k. Coefficient n belongs to the
         distance r_n = pi (n + 1)/((N + 1) dk) [Mpc/h], with dk the step of
         the points. The wiggles give large coefficients near r_BAO.
      4. Cut. The coefficients with r_lo <= r_n <= r_hi get the values of a
         cubic spline in r through the coefficients outside the band,
         separately for even and odd n.
      5. Back. The inverse DST-I, plus the line and ln P_EH, gives ln P_nw
         on the N points.
      6. Join. On the rows inside [k_band_lo, k_band_hi] =
         [max(0.003, k_lo), min(1, k_hi)] h/Mpc,
         P_nw = w P_interp + (1 - w) P_lin, with P_interp the result of step
         5 at the rows and a C^2 quintic smoothstep weight
         w(k) = S_5(t_lo) S_5(t_hi), S_5(t) = t^3 (10 - 15 t + 6 t^2).
         w rises smoothly from 0 at k_band_lo to 1 at 0.02 h/Mpc, stays 1
         across the BAO band [0.02, 0.42] h/Mpc, and falls smoothly back to
         0 at k_band_hi. Both w and its first two derivatives vanish at the
         band edges, so P_nw joins P_lin without a step. Outside these rows
         P_nw = P_lin.

    P_EH divides P_lin in step 1 and multiplies the result in step 5. P_EH
    therefore cancels, except in the band that step 4 changes, so its four
    parameters need not be exact. The broad shape of P_nw is that of P_lin.

    Edge cases:
      - The transform covers k_lo = max(1e-4, 1.0001 k[0]) to
        k_hi = min(1.2, 0.9999 k[-1]) h/Mpc. If k_hi <= 2 k_lo, the
        function returns a copy of pk_h with its wiggles.
      - Rows outside [max(0.003, k_lo), min(1, k_hi)] h/Mpc keep P_lin.

    Arguments:
      k_h        = wavenumbers of the table, positive and strictly
                   increasing [h/Mpc] [nk], with nk >= 8.
      pk_h       = P_lin at k_h, positive [(Mpc/h)^3] [nk].
      omegam, omegab, h, ns
                 = the parameters of P_EH (eh_nowiggle).
      r_lo, r_hi = the band of distances that the cut removes [Mpc/h].
      n_dst      = the number N of points of the transform, evenly spaced
                   in k.

    Returns:
      P_nw at k_h [(Mpc/h)^3], a new float64 array [nk].

    Raises:
      ValueError if k_h and pk_h are not 1D arrays of the same length of at
      least 8, if k_h is not positive and strictly increasing, or if pk_h is
      not positive.
      ModuleNotFoundError if SciPy is not installed.
    """
    dst, idst, _, CubicSpline = _require_scipy()
    k = np.asarray(k_h, dtype=np.float64)
    p = np.asarray(pk_h, dtype=np.float64)
    if 1 != k.ndim or k.shape != p.shape or 8 > k.size:
        raise ValueError("k_h and pk_h must be 1D arrays of length at least 8.")
    if np.any(0.0 >= k) or np.any(0.0 >= np.diff(k)) or np.any(0.0 >= p):
        raise ValueError("k_h must be strictly increasing and positive, and pk_h positive.")

    # The range of the transform: from at least 1e-4 h/Mpc to at most
    # 1.2 h/Mpc, and just inside the rows of the table, so that the spline
    # of step 2 does not extrapolate. A table too short for the cut keeps
    # its wiggles.
    k_lo = max(1.0e-4, float(k[0]) * 1.0001)
    k_hi = min(1.2, float(k[-1]) * 0.9999)
    if k_hi <= k_lo * 2.0:
        return p.copy()

    # The points of the transform: k_lin holds N points evenly spaced in k,
    # as a series of sines needs, with the step dk [h/Mpc]. P_EH is needed
    # at the rows (p_eh_tab) and at these points (p_eh_lin).
    k_lin = np.linspace(k_lo, k_hi, int(n_dst))
    dk = k_lin[1] - k_lin[0]
    p_eh_tab = eh_nowiggle(k, omegam, omegab, h, ns)
    p_eh_lin = eh_nowiggle(k_lin, omegam, omegab, h, ns)

    # Step 1, flatten, and step 2, resample. ratio_log is ln(P_lin/P_EH) on
    # k_lin. CubicSpline(x, y) of SciPy builds the cubic spline through the
    # points (x, y), here in ln k through the rows, and a call of the spline
    # evaluates it. The chord is the straight line in k through the two end
    # values. After its subtraction the function is 0 at both ends, so its
    # odd continuation, which a series of sines assumes, has no jump.
    ratio_log = CubicSpline(np.log(k), np.log(p / p_eh_tab))(np.log(k_lin))
    chord = (
        ratio_log[0]
        + (ratio_log[-1] - ratio_log[0])
        * (k_lin - k_lin[0])
        / (k_lin[-1] - k_lin[0])
    )

    # Step 3, transform. dst(x, type=1) of SciPy is the discrete sine
    # transform of type I (DST-I) of N values:
    #   y_n = 2 sum_j x_j sin(pi (n + 1)(j + 1)/(N + 1)),  n, j = 0 ... N-1.
    # With k_j = k_lo + j dk, coefficient n holds the sine of k of frequency
    # r_grid[n] = pi (n + 1)/((N + 1) dk), a distance in Mpc/h, because
    # sin(r k) has the period 2 pi/r in k. Example: the table of cudeft_pk,
    # 1e-4 to 25 h/Mpc, with N = 1024, gives dk = 1.17e-3 h/Mpc and
    # r_grid[n] = 2.61 (n + 1) Mpc/h. The band from 60 to 220 Mpc/h then
    # holds the coefficients n + 1 = 23 to 84.
    y_dst = dst(ratio_log - chord, type=1)
    r_grid = np.pi * np.arange(1, int(n_dst) + 1) / ((int(n_dst) + 1) * dk)

    # Step 4, cut. The coefficients of even and odd n lie on two different
    # smooth curves, because the end of the range at k_hi adds to them with
    # a sign that alternates from one n to the next. Each set is therefore
    # interpolated alone. One iteration: one parity; idx holds its indices.
    # Its coefficients with r_lo <= r <= r_hi get the value of the cubic
    # spline in r through its other coefficients.
    y_nw = y_dst.copy()
    for parity in (0, 1):
        idx = np.arange(parity, int(n_dst), 2)
        r_p = r_grid[idx]
        keep = (r_p < float(r_lo)) | (r_p > float(r_hi))
        y_nw[idx[~keep]] = CubicSpline(r_p[keep], y_dst[idx[keep]])(r_p[~keep])

    # Step 5, back. idst(y, type=1) inverts dst(x, type=1). Adding the chord
    # and ln P_EH gives ln P_nw on k_lin.
    log_nw_lin = idst(y_nw, type=1) + chord + np.log(p_eh_lin)

    # Step 6, join. On the rows from k_band_lo = max(0.003, k_lo) to
    # k_band_hi = min(1, k_hi) h/Mpc, a cubic spline in k (not in ln k) of
    # ln P_nw gives P_interp. A C^2 quintic smoothstep S_5(t) = t^3 (10 -
    # 15 t + 6 t^2) in ln k rises from 0 at k_band_lo to 1 at 0.02 h/Mpc and
    # falls from 1 at 0.42 h/Mpc to 0 at k_band_hi, so P_nw meets P_lin with
    # zero step and continuous first and second derivatives at both edges.
    p_nw = p.copy()
    k_band_lo = max(NOWIGGLE_BAND_KMIN, k_lo)
    k_band_hi = min(NOWIGGLE_BAND_KMAX, k_hi)
    in_band = (k >= k_band_lo) & (k <= k_band_hi)
    if k_band_hi > k_band_lo and np.any(in_band):
        k_sub = k[in_band]
        lnk_sub = np.log(k_sub)
        lnk_band_lo = np.log(k_band_lo)
        lnk_band_hi = np.log(k_band_hi)
        lnk_mid = 0.5 * (lnk_band_lo + lnk_band_hi)
        lnk_rise_hi = min(np.log(NOWIGGLE_RISE_KMAX), lnk_mid)
        lnk_fall_lo = max(np.log(NOWIGGLE_FALL_KMIN), lnk_mid)
        t_lo = np.clip(
            (lnk_sub - lnk_band_lo) / max(lnk_rise_hi - lnk_band_lo, 1.0e-12),
            0.0,
            1.0,
        )
        t_hi = np.clip(
            (lnk_band_hi - lnk_sub) / max(lnk_band_hi - lnk_fall_lo, 1.0e-12),
            0.0,
            1.0,
        )
        w_lo = (t_lo ** 3) * (10.0 - 15.0 * t_lo + 6.0 * t_lo * t_lo)
        w_hi = (t_hi ** 3) * (10.0 - 15.0 * t_hi + 6.0 * t_hi * t_hi)
        weight = w_lo * w_hi
        p_interp = np.exp(CubicSpline(k_lin, log_nw_lin)(k_sub))
        p_nw[in_band] = weight * p_interp + (1.0 - weight) * p[in_band]
    return p_nw


def ir_damping_sigma2(
    k_h: np.ndarray,                 # increasing wavenumbers [h/Mpc] [nk]
    pk_nw: np.ndarray,               # P_nw at z = 0 [(Mpc/h)^3] [nk]
    r_bao_h: float = DEFAULT_R_BAO_H,  # r_BAO [Mpc/h]
    k_s: float = DEFAULT_IR_KS,        # largest q of the integral [h/Mpc]
    n_q: int = 192,                    # nodes of the quadrature
) -> float:
    """Compute Sigma^2(0), the damping scale of the BAO wiggles at z = 0.

    Sigma is the typical distance by which the flows of large scales move
    one point of a pair r_BAO apart relative to the other. The integral

      Sigma^2 = 1/(6 pi^2) int_{q_min}^{q_max} dq P_nw(q)
                [1 - j_0(q r_BAO) + 2 j_2(q r_BAO)]

    takes only the long flows, q < k_IR, the argument k_s (theory README,
    section IR resummation). j_0 and j_2 are spherical Bessel functions.
    At redshift z
    the scale is Sigma^2(z) = D(z)^2 Sigma^2(0).

    The bracket. It removes the motion that the two points share. A flow
    much longer than r_BAO moves both points together, and so does not
    smear the BAO peak. For x = q r_BAO << 1 the bracket is
    x^2/6 + 2 x^2/15 = 0.3 x^2, so such flows add little.

    Quadrature. numpy.polynomial.legendre.leggauss(n) gives the n nodes u_i
    and weights w_i of Gauss-Legendre quadrature on [-1, 1]: sum_i w_i f(u_i)
    is exact for a polynomial f of degree up to 2n - 1. The map
    ln q = ln q_min + (u + 1) ln(q_max/q_min)/2 puts the nodes in ln q, and
    dq = q d(ln q) gives the weights w_q [h/Mpc]. Between the rows, P_nw is
    a cubic spline of ln P in ln k.

    Small arguments. At x = 0, sin(x)/x divides by zero, and the closed
    formula for j_2(x) subtracts terms of size 3/x^2 that cancel to x^2/15.
    To avoid catastrophic cancellation for small x, the code uses Taylor
    series where they reach machine precision:
      - j_0(x) = 1 - x^2/6 + x^4/120 - x^6/5040 for x <= 1e-2;
      - j_2(x) = x^2/15 - x^4/210 + x^6/7560 - x^8/498960 + x^10/51891840
        for x <= 0.1.
    At x = 0.1 the omitted x^12 term of j_2 is below 1e-18 relative, and
    above x = 0.1 the closed formula keeps at least 10 significant digits.
    safe_x puts 1 in place of a small x so that the discarded branch of
    np.where never divides by zero.

    Edge cases: q_min = max(k_h[0], 1e-4) and q_max = min(k_s, k_h[-1]). If
    q_max <= q_min the result is 0. The result is never below 0.

    Arguments:
      k_h     = wavenumbers of the table, strictly increasing [h/Mpc] [nk].
      pk_nw   = P_nw at z = 0, positive [(Mpc/h)^3] [nk].
      r_bao_h = r_BAO, the scale of the BAO peak [Mpc/h].
      k_s     = k_IR, the largest q of the integral [h/Mpc].
      n_q     = the number of nodes of the quadrature.

    Returns:
      Sigma^2(0) [(Mpc/h)^2], a float.

    Raises:
      ModuleNotFoundError if SciPy is not installed.
      ValueError from CubicSpline of SciPy if k_h does not strictly
      increase, or if pk_nw holds a value <= 0, whose logarithm is not
      finite.
    """
    _, _, _, CubicSpline = _require_scipy()
    k = np.asarray(k_h, dtype=np.float64)
    p = np.asarray(pk_nw, dtype=np.float64)
    q_min = max(float(k[0]), 1.0e-4)
    q_max = min(float(k_s), float(k[-1]))
    if q_max <= q_min:
        return 0.0

    # The nodes q [h/Mpc] [n_q], their weights w_q [h/Mpc] and P_nw(q).
    u, w = np.polynomial.legendre.leggauss(int(n_q))
    ln_ratio = np.log(q_max / q_min)
    lnq = 0.5 * ln_ratio * (u + 1.0) + np.log(q_min)
    q = np.exp(lnq)
    w_q = 0.5 * ln_ratio * q * w
    pq = np.exp(CubicSpline(np.log(k), np.log(p))(lnq))

    # j_0(x) and j_2(x) at x = q r_BAO, using Taylor series for small x to
    # prevent catastrophic cancellation in j_2(x).
    x = q * float(r_bao_h)
    x2 = x * x
    safe_x = np.where(J0_SERIES_SWITCH < x, x, 1.0)
    j0_series = 1.0 - x2 / 6.0 + (x2 * x2) / 120.0 - (x2 * x2 * x2) / 5040.0
    j0 = np.where(J0_SERIES_SWITCH < x, np.sin(safe_x) / safe_x, j0_series)
    safe_x2 = np.where(J2_SERIES_SWITCH < x, x, 1.0)
    j2_series = x2 * (
        1.0 / 15.0
        + x2 * (
            -1.0 / 210.0
            + x2 * (
                1.0 / 7560.0
                + x2 * (-1.0 / 498960.0 + x2 / 51891840.0)
            )
        )
    )
    j2 = np.where(
        J2_SERIES_SWITCH < x,
        (3.0 / (safe_x2 ** 3) - 1.0 / safe_x2) * np.sin(safe_x2)
        - (3.0 / (safe_x2 * safe_x2)) * np.cos(safe_x2),
        j2_series,
    )
    sigma2 = float(np.sum(pq * w_q * (1.0 - j0 + 2.0 * j2)) / (6.0 * np.pi * np.pi))
    return max(0.0, sigma2)


def ir_damping_factor(
    k_h: np.ndarray,      # wavenumbers [h/Mpc] [nk]
    sigma2_z: np.ndarray, # Sigma^2(z) [(Mpc/h)^2]: one number, or [nz]
    delta_order: int,     # n = N - L: 0, 1 or 2
) -> np.ndarray:
    """Return D_n, the damping of the wiggles of a piece of loop order L.

      D_n(k, z) = exp(-y) sum_{m=0}^{n} y^m/m!,   y = k^2 Sigma^2(z),

    with n = N - L, where N is the loop order of the calculation (theory
    README, section IR resummation). The loops up to order N already hold
    the first terms of the series of the damping. The sum takes them out
    of the exponential, so that the damping is not counted twice.

    Example with y = 1: D_0 = 1/e = 0.368, D_1 = 2/e = 0.736 and
    D_2 = 2.5/e = 0.920.

    Arguments:
      k_h         = wavenumbers [h/Mpc] [nk].
      sigma2_z    = Sigma^2(z) [(Mpc/h)^2]: one number, or one per
                    redshift [nz].
      delta_order = n = N - L: 0, 1 or 2.

    Returns:
      D_n, float64: the shape of k_h for one number sigma2_z, [nz, nk] for
      an array [nz].

    Raises:
      ValueError if delta_order is not 0, 1 or 2.
    """
    k = np.asarray(k_h, dtype=np.float64)
    sig2 = np.asarray(sigma2_z, dtype=np.float64)
    if 0 == sig2.ndim:
        s_val = (k * k) * float(sig2)
    else:
        s_val = sig2[:, None] * (k * k)[None, :]
    exp_s = np.exp(-s_val)
    if 0 == delta_order:
        return exp_s
    if 1 == delta_order:
        return exp_s * (1.0 + s_val)
    if 2 == delta_order:
        return exp_s * (1.0 + s_val + 0.5 * s_val * s_val)
    raise ValueError(f"delta_order must be 0, 1, or 2 (got {delta_order!r}).")


def ir_resum_piece(
    x_full: np.ndarray,     # the piece X [(Mpc/h)^3]
    x_nw: np.ndarray,       # X_nw, the same piece from P_nw
    k_h: np.ndarray,        # wavenumbers [h/Mpc] [nk]
    sigma2_z: np.ndarray,   # Sigma^2(z) [(Mpc/h)^2]: one number, or [nz]
    loop_order: int,        # N, the loop order of the calculation, 1 or 2
    piece_order: int,       # L, the loop order of the piece, 0 to N
) -> np.ndarray:
    """IR-resum one piece X of loop order L: damp its wiggles only.

      X^IR = X_nw + (X - X_nw) D_{N-L}(k, z),

    where X_nw is the same piece computed from the no-wiggle spectrum, so
    X - X_nw holds the wiggles (theory README, section The EFT matter power
    spectrum and counterterms). In cudeft_pk, P_lin has L = 0, the one-loop
    term L = 1, and the two-loop term and P_quad L = 2.

    Arguments:
      x_full      = the piece X [(Mpc/h)^3]: [nk], or [nz, nk] for an array
                    sigma2_z.
      x_nw        = X_nw, the shape of x_full.
      k_h         = wavenumbers [h/Mpc] [nk].
      sigma2_z    = Sigma^2(z) [(Mpc/h)^2]: one number, or [nz].
      loop_order  = N, 1 or 2.
      piece_order = L, from 0 to N.

    Returns:
      X^IR [(Mpc/h)^3], float64: the shape of x_full and of D_{N-L}
      broadcast together.

    Raises:
      ValueError if N - L is not 0, 1 or 2.
    """
    delta_order = int(loop_order) - int(piece_order)
    damp = ir_damping_factor(k_h, sigma2_z, delta_order)
    return x_nw + (x_full - x_nw) * damp


# ---------------------------------------------------------------------------
# 2. The B-splines in redshift
# ---------------------------------------------------------------------------

def bspline_basis(
    z_eval: np.ndarray,              # redshifts [nz]
    n_b: int = DEFAULT_SPLINE_NB,    # number of B-splines
    z_min: float = DEFAULT_SPLINE_ZMIN,  # first knot
    z_max: float = DEFAULT_SPLINE_ZMAX,  # last knot
    degree: int = 3,                 # degree p, 3 for cubic
) -> np.ndarray:
    """Evaluate the n_b B-splines B_j(z) of the counterterms.

    A B-spline of degree p is a polynomial of degree p on each interval
    between two neighboring knots, and it is nonzero on at most p + 1
    neighboring intervals. A coefficient c_j of sum_j c_j B_j(z) therefore
    changes the sum only near the redshifts of B_j (theory README, section
    Counterterm modes and parameter names).

    The knots are clamped: z_min and z_max appear p + 1 times each, with
    n_b - p - 1 interior knots evenly spaced between them. The defaults,
    n_b = 9 and p = 3 on [0, 4], have the interior knots 2/3, 4/3, 2, 8/3
    and 10/3.

    On [z_min, z_max], with both ends included:
      - sum_j B_j(z) = 1, so equal coefficients give a constant;
      - only B_1 is nonzero at z_min, and only B_{n_b} at z_max, both 1;
      - example with the defaults, at the knot z = 2: B_4 = 1/6,
        B_5 = 2/3 and B_6 = 1/6, and the others are 0.

    Outside [z_min, z_max] the code sets every B_j to 0. The basis therefore
    jumps at z_max: B_{n_b} is 1 at z_max and 0 just above it, so a sum
    sum_j c_j B_j(z) drops from c_{n_b} to 0 there. cudeft_pk defaults to
    zmax = spline_zmax = 4.0 so this boundary lies at the top of the default
    redshift grid; if a user sets zmax > spline_zmax, the step at spline_zmax
    enters the redshift grid.

    Arguments:
      z_eval = redshifts, in any order [nz].
      n_b    = number of B-splines, at least 1.
      z_min, z_max
             = first and last knot, finite, with z_min < z_max.
      degree = degree p of the polynomials. A clamped basis of degree p
               needs at least p + 1 functions, so the code uses
               p = min(degree, n_b - 1).

    Returns:
      a float64 array [nz, n_b]: column j, counted from 0, holds
      B_{j+1}(z_eval[i]) in row i, so column 0 is B_1 and column n_b - 1 is
      B_{n_b}. With n_b = 1 the single function is 1 on [z_min, z_max].

    Raises:
      ValueError if z_eval is not 1D, if n_b < 1, or if z_min and z_max are
      not finite with z_min < z_max.
      ModuleNotFoundError if SciPy is not installed.
    """
    _, _, BSpline, _ = _require_scipy()
    z = np.asarray(z_eval, dtype=np.float64)
    if 1 != z.ndim:
        raise ValueError(f"z_eval must be 1D (got shape {z.shape}).")
    n_basis = int(n_b)
    if 1 > n_basis:
        raise ValueError(f"n_b must be at least 1 (got {n_b!r}).")
    if not np.isfinite(z_min) or not np.isfinite(z_max) or z_min >= z_max:
        raise ValueError("z_min and z_max must be finite with z_min < z_max.")

    # The rows of the redshifts outside [z_min, z_max] stay 0.
    out = np.zeros((z.size, n_basis), dtype=np.float64)
    inside = (z >= float(z_min)) & (z <= float(z_max))
    if not np.any(inside):
        return out
    z_in = z[inside]
    if 1 == n_basis:
        out[inside, 0] = 1.0
        return out

    # The knots: z_min p + 1 times, the n_int interior knots, z_max p + 1
    # times. Example with the defaults: [0, 0, 0, 0, 2/3, 4/3, 2, 8/3, 10/3,
    # 4, 4, 4, 4], 13 knots for 9 functions.
    p = min(int(degree), n_basis - 1)
    n_int = n_basis - p - 1
    inner = (
        np.linspace(float(z_min), float(z_max), n_int + 2)[1:-1]
        if 0 < n_int
        else np.array([], dtype=np.float64)
    )
    knots = np.concatenate([
        np.full(p + 1, float(z_min), dtype=np.float64),
        inner,
        np.full(p + 1, float(z_max), dtype=np.float64),
    ])

    # One iteration: one function, column j of out (B_{j+1} of the
    # docstring). BSpline(t, c, p) of SciPy is the spline sum_i c_i B_i(z)
    # of the knots t, so the unit vector c = e_j gives that function alone.
    # extrapolate=False would give NaN outside [z_min, z_max], but only the
    # redshifts inside reach it.
    for j in range(n_basis):
        coeff = np.zeros(n_basis, dtype=np.float64)
        coeff[j] = 1.0
        out[inside, j] = BSpline(knots, coeff, p, extrapolate=False)(z_in)
    return out


# ---------------------------------------------------------------------------
# 3. The counterterms, the EFT spectrum and the background fit
# ---------------------------------------------------------------------------

def counterterm_templates(
    k_h: np.ndarray,                 # wavenumbers [h/Mpc] [nk]
    p_lin: np.ndarray,               # P_L [(Mpc/h)^3] [..., nk]
    p_1loop: np.ndarray | None = None,  # term "1", two loops only [..., nk]
    p_quad_cudeft: np.ndarray | None = None,  # term "quad" [..., nk]
    loop_order: int = 2,             # 1 or 2
    k_nl: float = DEFAULT_K_NL,      # pivot k_NL [h/Mpc]
) -> np.ndarray:
    """Return the shapes T_a = dP_EFT/dc_a of the counterterms.

    P_EFT = P_SPT - P_ct, with P_SPT the spectrum of standard perturbation
    theory and P_ct the sum of the counterterms, is linear in the
    coefficients c_a, so P_EFT = P_SPT + sum_a c_a T_a.

    Each shape T_a carries the minus sign of P_ct: a positive coefficient
    lowers the power where the shape without the sign, such as x^2 P_L, is
    positive (theory README, section The EFT matter power spectrum and
    counterterms). With x = k/k_NL:

      one loop, one shape:
        T_0 = -2 pi^2 x^2 P_L
      two loops, five shapes, in the order of COUNTERTERM_NAMES_2LOOP:
        T_0 (c_bar_s_sq)  = -2 pi^2 x^2 P_L
        T_1 (c_s1_sq)     = -2 pi^2 x^2 P_1loop
        T_2 (c_quad)      = -2 pi^2 x^2 P_quad, P_quad = p_quad_cudeft/2
        T_3 (c_bar_4)     = -pi^4 x^4 P_L
        T_4 (c_bar_stoch) = -pi^4 10^3 x^4

    with 2 pi^2 = 19.74 and pi^4 = 97.41.

    The factor 1/2 of quad. cudeft.p_mm(..., term="quad") returns
    2 int d^3q/(2 pi)^3 F_2(q, k - q) P(q) P(|k - q|). P_quad of the theory
    README is this integral without the factor 2.

    The unit of T_4. c_bar_stoch is a pure number and P_EFT is in
    (Mpc/h)^3, so T_4 carries the unit: its factor 10^3 stands for
    10^3 (Mpc/h)^3. In P_ct the term is pi^4 c_stoch x^4, with
    c_stoch = 10^3 c_bar_stoch (Mpc/h)^3.

    Arguments:
      k_h           = wavenumbers [h/Mpc] [nk].
      p_lin         = P_L, the linear spectrum, IR-resummed if the caller
                      resums [(Mpc/h)^3] [..., nk].
      p_1loop       = the term "1" of cudeft.p_mm, the shape of p_lin. Two
                      loops need it.
      p_quad_cudeft = the term "quad" of cudeft.p_mm, with its factor 2, the
                      shape of p_lin. Two loops need it.
      loop_order    = 1 or 2.
      k_nl          = the pivot k_NL [h/Mpc].

    Returns:
      the shapes T_a, float64 [n_ct, ..., nk]: the axis of a, then the shape
      of p_lin. n_ct = 1 at one loop and 5 at two loops. T_a is in
      (Mpc/h)^3, T_4 through its factor 10^3.

    Raises:
      ValueError if loop_order is not 1 or 2, or at two loops if p_1loop or
      p_quad_cudeft is None.
    """
    k = np.asarray(k_h, dtype=np.float64)
    p_l = np.asarray(p_lin, dtype=np.float64)
    k_ratio2 = (k / float(k_nl)) ** 2  # x^2 [nk], broadcast on the last axis
    k_ratio4 = k_ratio2 * k_ratio2     # x^4 [nk]
    two_pi2 = 2.0 * np.pi * np.pi
    pi4 = (np.pi ** 4)

    if 1 == int(loop_order):
        t0 = -two_pi2 * k_ratio2 * p_l
        return t0[None, ...]

    # np.stack needs five arrays of one shape: p_1loop and p_quad_cudeft
    # must have the shape of p_lin. np.broadcast_to gives T_4 that shape as
    # a read-only view, and .copy() makes it a writable array of its own.
    if 2 == int(loop_order):
        if p_1loop is None or p_quad_cudeft is None:
            raise ValueError("2-loop counterterm templates require p_1loop and p_quad_cudeft.")
        p_1 = np.asarray(p_1loop, dtype=np.float64)
        p_q = 0.5 * np.asarray(p_quad_cudeft, dtype=np.float64)
        t_cs = -two_pi2 * k_ratio2 * p_l
        t_c1 = -two_pi2 * k_ratio2 * p_1
        t_cq = -two_pi2 * k_ratio2 * p_q
        t_c4 = -pi4 * k_ratio4 * p_l
        t_st = np.broadcast_to(-pi4 * 1.0e3 * k_ratio4, p_l.shape).copy()
        return np.stack((t_cs, t_c1, t_cq, t_c4, t_st), axis=0)

    raise ValueError(f"loop_order must be 1 or 2 (got {loop_order!r}).")


def assemble_eft_pk(
    k_h: np.ndarray,                 # wavenumbers [h/Mpc] [nk]
    p_lin: np.ndarray,               # P_L [(Mpc/h)^3] [..., nk]
    p_1loop: np.ndarray,             # term "1" [(Mpc/h)^3] [..., nk]
    counterterms: np.ndarray,        # c: [n_ct] or [..., n_ct]
    p_2loop: np.ndarray | None = None,      # term "2" [..., nk]
    p_quad_cudeft: np.ndarray | None = None,  # term "quad" [..., nk]
    loop_order: int = 2,             # 1 or 2
    k_nl: float = DEFAULT_K_NL,      # pivot k_NL [h/Mpc]
) -> np.ndarray:
    """Assemble the EFT spectrum P_EFT = P_SPT + sum_a c_a T_a(k, z).

    P_SPT is the spectrum of standard perturbation theory: P_L + P_1loop at
    one loop, and P_L + P_1loop + P_2loop at two loops. The T_a are the
    shapes of counterterm_templates, which carry the minus sign of the
    counterterms (theory README, section The EFT matter power spectrum and
    counterterms).

    The coefficients. A vector [n_ct] gives the same coefficients to every
    row of p_lin. An array [..., n_ct] gives each row its own, for example
    [nz, n_ct] for c(z); its leading axes must equal those of p_lin.

    Arguments:
      k_h           = wavenumbers [h/Mpc] [nk].
      p_lin         = P_L, IR-resummed if the caller resums [(Mpc/h)^3]
                      [..., nk].
      p_1loop       = the term "1" of cudeft.p_mm, the shape of p_lin.
      counterterms  = the coefficients c_a, in the order of
                      COUNTERTERM_NAMES_1LOOP or COUNTERTERM_NAMES_2LOOP:
                      [n_ct], or [..., n_ct].
      p_2loop       = the term "2", the shape of p_lin. Two loops need it.
      p_quad_cudeft = the term "quad", with its factor 2, the shape of
                      p_lin. Two loops need it.
      loop_order    = 1 or 2.
      k_nl          = the pivot k_NL [h/Mpc].

    Returns:
      P_EFT [(Mpc/h)^3], float64, the shape of p_lin.

    Raises:
      ValueError if loop_order is not 1 or 2, if a term of two loops is
      None, if a vector of coefficients does not have n_ct entries, or if
      the shape of an array of coefficients does not match p_lin.
      IndexError if counterterms is a single number, because the code reads
      its last axis.
    """
    p_l = np.asarray(p_lin, dtype=np.float64)
    p_1 = np.asarray(p_1loop, dtype=np.float64)
    c_arr = np.asarray(counterterms, dtype=np.float64)

    if 1 == int(loop_order):
        p_spt = p_l + p_1
        templates = counterterm_templates(k_h, p_l, loop_order=1, k_nl=k_nl)
    elif 2 == int(loop_order):
        if p_2loop is None or p_quad_cudeft is None:
            raise ValueError("2-loop EFT assembly requires p_2loop and p_quad_cudeft.")
        p_spt = p_l + p_1 + np.asarray(p_2loop, dtype=np.float64)
        templates = counterterm_templates(
            k_h, p_l, p_1loop=p_1, p_quad_cudeft=p_quad_cudeft, loop_order=2, k_nl=k_nl,
        )
    else:
        raise ValueError(f"loop_order must be 1 or 2 (got {loop_order!r}).")

    # The sum over a of c_a T_a. templates has the shape [n_ct, ..., nk].
    #   - One vector c [n_ct]: np.tensordot(c, T, axes=([0], [0])) sums the
    #     products over the first axis of both, which gives [..., nk].
    #   - An array c [..., n_ct]: np.einsum("...a,a...k->...k") sums
    #     c[..., a] T[a, ..., k] over a at each leading index.
    n_ct = templates.shape[0]
    if 1 == c_arr.ndim:
        if n_ct != c_arr.size:
            raise ValueError(f"Expected {n_ct} counterterms, got {c_arr.size}.")
        ct_sum = np.tensordot(c_arr, templates, axes=([0], [0]))
    else:
        if c_arr.shape[-1] != n_ct or c_arr.shape[:-1] != p_l.shape[:-1]:
            raise ValueError(
                f"counterterms shape {c_arr.shape} incompatible with spectrum shape {p_l.shape}."
            )
        ct_sum = np.einsum("...a,a...k->...k", c_arr, templates)
    return p_spt + ct_sum


def fit_background_counterterms(
    k_h: np.ndarray,                 # wavenumbers [h/Mpc] [nk]
    d_z: np.ndarray,                 # D(z), with D(0) = 1 [nz]
    p_lin_zk: np.ndarray,            # P_L [(Mpc/h)^3] [nz, nk]
    p_1loop_zk: np.ndarray,          # term "1" [(Mpc/h)^3] [nz, nk]
    p_ref_zk: np.ndarray,            # reference spectrum [nz, nk]
    p_2loop_zk: np.ndarray | None = None,    # term "2" [nz, nk]
    p_quad_zk: np.ndarray | None = None,     # term "quad" [nz, nk]
    loop_order: int = 2,             # 1 or 2
    k_c0: float | None = None,       # k_fit at z = 0 [h/Mpc]; None: default
    k_min_fit: float = 0.01,         # smallest k of the fit [h/Mpc]
    lam: float = 0.01,               # lambda, weight of the smoothness term
    k_nl: float = DEFAULT_K_NL,      # pivot k_NL [h/Mpc]
) -> np.ndarray:
    """Fit the background coefficients c_bg(z) to a reference spectrum.

    At each redshift z_i of the grid, the fit minimizes

      chi^2_MPS(z_i) = sum_j [(P_EFT(k_j, z_i) - P_ref(k_j, z_i))/P_ref]^2
                       + lam |c(z_i) - c(z_{i-1})|^2

    over the wavenumbers k_min_fit <= k_j <= k_c0/D(z_i) (theory README,
    section The background counterterms). MPS stands for matter power
    spectrum; the name is that of arXiv:2603.13031. The upper limit grows
    as 1/D(z), because the wavenumber where perturbation theory fails grows
    with redshift. The lower limit k_min_fit is a choice of this code: the
    sum of the paper has no lower limit.

    A chi-squared is a sum of squared residuals, each divided by its error.
    Here each residual is divided by P_ref instead, so all relative
    residuals weigh the same.

    The second term ties each redshift to the one before it, so that
    c_bg(z) changes smoothly. The first redshift has no such term.

    A linear problem. P_EFT is linear in c (assemble_eft_pk), so each
    redshift is a linear least-squares problem. The condition number of a
    matrix, the ratio of its largest to its smallest singular value,
    measures how much the solution amplifies rounding errors.
    np.linalg.lstsq solves the problem with a singular value decomposition.
    It does not form the normal equations, whose condition number is the
    square of that of the problem.

    Edge cases:
      - A redshift with fewer than n_ct wavenumbers in its range copies
        the coefficients of the redshift before it. At the first redshift
        they stay 0.
      - lam <= 0 removes the second term at every redshift.

    Arguments:
      k_h        = wavenumbers of the spectra [h/Mpc] [nk].
      d_z        = D(z_i), the growth factor with D(0) = 1 [nz]. The rows
                   follow increasing z, because the second term ties row i
                   to row i - 1.
      p_lin_zk   = P_L(k, z), IR-resummed if the caller resums [(Mpc/h)^3]
                   [nz, nk].
      p_1loop_zk = the term "1" of cudeft.p_mm at each z [(Mpc/h)^3]
                   [nz, nk].
      p_ref_zk   = P_ref, the reference nonlinear spectrum, positive
                   [(Mpc/h)^3] [nz, nk]. cudeft_pk passes the nonlinear
                   spectrum of its provider.
      p_2loop_zk = the term "2" [(Mpc/h)^3] [nz, nk]. Two loops need it.
      p_quad_zk  = the term "quad", with its factor 2 [(Mpc/h)^3] [nz, nk].
                   Two loops need it.
      loop_order = 1 or 2.
      k_c0       = k_fit, the limit of the fit at z = 0 [h/Mpc]. None gives
                   0.15 at one loop and 0.70 at two loops, the choices of
                   arXiv:2603.13031.
      k_min_fit  = the smallest wavenumber of the fit [h/Mpc].
      lam        = lambda, the weight of the second term.
      k_nl       = the pivot k_NL [h/Mpc].

    Returns:
      c_bg, float64 [nz, n_ct], in the order of COUNTERTERM_NAMES_1LOOP or
      COUNTERTERM_NAMES_2LOOP.

    Raises:
      ValueError if loop_order is not 1 or 2, or at two loops if p_2loop_zk
      or p_quad_zk is None.
    """
    k = np.asarray(k_h, dtype=np.float64)
    d = np.asarray(d_z, dtype=np.float64)
    p_l = np.asarray(p_lin_zk, dtype=np.float64)
    p_1 = np.asarray(p_1loop_zk, dtype=np.float64)
    p_ref = np.asarray(p_ref_zk, dtype=np.float64)
    nz, nk = p_l.shape
    if k_c0 is None:
        k_c0 = 0.15 if 1 == int(loop_order) else 0.70

    # The spectrum without counterterms, P_SPT [nz, nk], and the shapes T_a
    # [n_ct, nz, nk].
    if 1 == int(loop_order):
        p_spt = p_l + p_1
        templates = counterterm_templates(k, p_l, loop_order=1, k_nl=k_nl)
    elif 2 == int(loop_order):
        if p_2loop_zk is None or p_quad_zk is None:
            raise ValueError("2-loop fit requires p_2loop_zk and p_quad_zk.")
        p_spt = p_l + p_1 + np.asarray(p_2loop_zk, dtype=np.float64)
        templates = counterterm_templates(
            k, p_l, p_1loop=p_1, p_quad_cudeft=p_quad_zk, loop_order=2, k_nl=k_nl,
        )
    else:
        raise ValueError(f"loop_order must be 1 or 2 (got {loop_order!r}).")

    n_ct = templates.shape[0]
    c_fit = np.zeros((nz, n_ct), dtype=np.float64)
    eye = np.eye(n_ct, dtype=np.float64)

    # One iteration: one redshift z_i. It reads row iz of the spectra and of
    # the shapes, and writes row iz of c_fit. The rows go in order, because
    # the second term of chi^2_MPS needs the result of row iz - 1.
    for iz in range(nz):
        k_max_z = float(k_c0) / float(d[iz])
        mask = (k >= float(k_min_fit)) & (k <= k_max_z)
        if np.count_nonzero(mask) < n_ct:
            # Fewer wavenumbers than coefficients: keep the coefficients of
            # the redshift before, or 0 at the first redshift.
            if 0 < iz:
                c_fit[iz] = c_fit[iz - 1]
            continue
        inv_ref = 1.0 / p_ref[iz, mask]
        # The problem of one redshift, A c = b, on the n_fit wavenumbers of
        # the mask:
        #   A[j, a] = T_a(k_j, z_i)/P_ref(k_j, z_i)       [n_fit, n_ct]
        #   b[j]    = (P_ref - P_SPT)(k_j, z_i)/P_ref    [n_fit]
        # so |A c - b|^2 is the first term of chi^2_MPS.
        design = templates[:, iz, mask].T * inv_ref[:, None]
        rhs = (p_ref[iz, mask] - p_spt[iz, mask]) * inv_ref
        if 0 == iz or 0.0 >= float(lam):
            c_fit[iz] = np.linalg.lstsq(design, rhs, rcond=None)[0]
        else:
            # The second term as n_ct more rows of the same problem:
            # sqrt(lam) c = sqrt(lam) c(z_{i-1}). np.vstack puts sqrt(lam)
            # times the identity under A.
            sqrt_lam = np.sqrt(float(lam))
            aug_a = np.vstack((design, sqrt_lam * eye))
            aug_b = np.concatenate((rhs, sqrt_lam * c_fit[iz - 1]))
            c_fit[iz] = np.linalg.lstsq(aug_a, aug_b, rcond=None)[0]
    return c_fit


# ---------------------------------------------------------------------------
# 4. The UV completion
# ---------------------------------------------------------------------------

def apply_uv_completion(
    k_h: np.ndarray,                 # increasing wavenumbers [h/Mpc] [nk]
    p_eft_zk: np.ndarray,            # P_EFT [(Mpc/h)^3] [nz, nk]
    p_uv_zk: np.ndarray,             # P_UV, positive [(Mpc/h)^3] [nz, nk]
    k_uv_z: np.ndarray,              # k_match(z) = k_UV/D(z) [h/Mpc] [nz]
) -> np.ndarray:
    """Replace P_EFT above k_UV/D(z) by A(z) P_UV, continuous at k_UV/D(z).

    With the matching scale k_match(z) = k_UV/D(z) (theory README, section
    The UV completion):

      P(k, z) = P_EFT(k, z)       for k <= k_match(z),
      P(k, z) = A(z) P_UV(k, z)   for k >  k_match(z),
      A(z)    = P_EFT(k_match, z)/P_UV(k_match, z).

    The factor A makes P continuous at k_match. A needs both spectra at
    k_match, which lies between two wavenumbers of the table: P_EFT is
    interpolated linearly in ln k, and ln P_UV linearly in ln k. P_EFT can
    be zero or negative (theory README, FAQ: Why can the mode "constant"
    make P_EFT negative?). The linear interpolation stays defined there,
    and A is then zero or negative too.

    Edge cases, at each redshift:
      - k_match >= k_h[-1]: the row keeps P_EFT;
      - k_match <= k_h[0]: the whole row becomes A P_UV, with A at k_h[0].

    Arguments:
      k_h      = wavenumbers, strictly increasing [h/Mpc] [nk].
      p_eft_zk = P_EFT [(Mpc/h)^3] [nz, nk].
      p_uv_zk  = P_UV, the nonlinear spectrum that replaces P_EFT,
                 positive because the code takes its logarithm [(Mpc/h)^3]
                 [nz, nk].
      k_uv_z   = k_match(z) = k_UV/D(z) at each redshift [h/Mpc] [nz].

    Returns:
      P [(Mpc/h)^3], a new float64 array [nz, nk].
    """
    k = np.asarray(k_h, dtype=np.float64)
    p_eft = np.asarray(p_eft_zk, dtype=np.float64)
    p_uv = np.asarray(p_uv_zk, dtype=np.float64)
    k_match = np.asarray(k_uv_z, dtype=np.float64)
    lnk = np.log(k)
    nz = p_eft.shape[0]
    out = p_eft.copy()

    # One iteration: one redshift. It reads row iz of P_EFT and P_UV and
    # writes row iz of out. np.interp(x, xp, fp) interpolates linearly in
    # the table (xp, fp), whose xp must increase.
    for iz in range(nz):
        km = float(k_match[iz])
        if km >= float(k[-1]):
            continue
        if km <= float(k[0]):
            amp = float(p_eft[iz, 0] / p_uv[iz, 0])
            out[iz, :] = amp * p_uv[iz, :]
            continue
        lnkm = np.log(km)
        p_eft_m = float(np.interp(lnkm, lnk, p_eft[iz]))
        p_uv_m = float(np.exp(np.interp(lnkm, lnk, np.log(p_uv[iz]))))
        amp = p_eft_m / p_uv_m
        above = k > km
        out[iz, above] = amp * p_uv[iz, above]
    return out
