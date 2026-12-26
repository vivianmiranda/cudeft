"""Real-space IR resummation, EFT power assembly, splines and UV completion.

This module collects the cosmology- and survey-independent building blocks
shared by the ``cudeft_pk`` Cobaya Theory block and the Roman cosmic-shear
two-loop EFT example (arXiv:2603.13031):

  1. Real-space BAO wiggle/no-wiggle decomposition using an Eisenstein-Hu
     smooth broadband reference and a Discrete Sine Transform (DST-I) notch
     filter, plus isotropic IR displacement dispersion Sigma^2(z).
  2. Real-space IR resummation of the linear spectrum and the one-loop,
     two-loop and quadratic counterterm spectra following the Senatore &
     Zaldarriaga / Garny et al. real-space scheme.
  3. One-loop and two-loop EFT matter power spectrum assembly in the
     orthogonalized counterterm basis of arXiv:2603.13031 Eqs. (1)-(3):
       - 1-loop: c = {c_s1_sq}
       - 2-loop: c = {c_bar_s_sq, c_s1_sq, c_quad, c_bar_4, c_bar_stoch}
  4. Partition-of-unity cubic B-spline redshift basis (n_B = 9 on z in [0, 4]
     by default) and exact closed-form regularized least-squares calibration
     of the dark-matter-only background counterterms c_EE2(z) (Eq. 4 of
     arXiv:2603.13031).
  5. Continuity-matched UV completion above k_UV / D(z).

Units: wavenumbers k in h/Mpc, power spectra P in (Mpc/h)^3, distances in
Mpc/h, counterterms dimensionless at pivot k_NL = 1 h/Mpc.
"""

from __future__ import annotations

import numpy as np


# Names of the five 2-loop counterterms in the basis of arXiv:2603.13031
# Sec. II.B:
#   c_bar_s_sq  = c_{s,1}^2 + c_{s,2}^2
#   c_s1_sq     = c_{s,1}^2   (multiplies k^2 P_{1,SPT})
#   c_quad      = c_quad      (multiplies k^2 P_quad, where cudeft "quad" is 2 P_quad)
#   c_bar_4     = c_{s,1}^4 - 2 c_4
#   c_bar_stoch = 10^-3 c_stoch  (so c_stoch [in (Mpc/h)^3] = 10^3 c_bar_stoch,
#                                 putting all five counterterms at O(0.01-0.1))
COUNTERTERM_NAMES_1LOOP = ("c_s1_sq",)
COUNTERTERM_NAMES_2LOOP = (
    "c_bar_s_sq",
    "c_s1_sq",
    "c_quad",
    "c_bar_4",
    "c_bar_stoch",
)

# Pivot non-linear scale of Eqs. (2)-(3) in arXiv:2603.13031 [h/Mpc].
DEFAULT_K_NL = 1.0

# Default real-space IR-resummation separation scale [h/Mpc] and BAO scale [Mpc/h].
DEFAULT_IR_KS = 0.20
DEFAULT_R_BAO_H = 105.0

# Default cubic B-spline knot domain matching arXiv:2603.13031 Sec. II.B
# (n_B = 9 basis functions covering z = 0.0 to 4.0 with Delta z = 0.5).
DEFAULT_SPLINE_NB = 9
DEFAULT_SPLINE_ZMIN = 0.0
DEFAULT_SPLINE_ZMAX = 4.0


def _require_scipy():
    """Import scipy helpers lazily so importing cudeft requires NumPy only."""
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
# 1. Real-space BAO wiggle / no-wiggle decomposition and IR damping
# ---------------------------------------------------------------------------

def eh_nowiggle(
    k_h: np.ndarray,      # wavenumbers [h/Mpc]
    omegam: float,        # present total matter density fraction
    omegab: float,        # present baryon density fraction
    h: float,             # dimensionless Hubble parameter H0 / 100
    ns: float,            # scalar spectral index
) -> np.ndarray:
    """Return the Eisenstein & Hu (1998) Eqs. (29)-(31) smooth matter spectrum.

    The amplitude is unnormalized; callers only use ratios P_lin / P_EH to
    flatten the broadband before applying a Discrete Sine Transform notch.

    Arguments:
      k_h    = positive wavenumber array [h/Mpc].
      omegam = present total matter density fraction Omega_m.
      omegab = present baryon density fraction Omega_b.
      h      = H0 / (100 km/s/Mpc).
      ns     = primordial scalar spectral index n_s.

    Returns:
      positive float64 array with the same shape as k_h.
    """
    k = np.asarray(k_h, dtype=np.float64)
    omh2 = float(omegam) * float(h) * float(h)
    fb = float(omegab) / float(omegam)
    alpha_g = (
        1.0
        - 0.328 * np.log(431.0 * omh2) * fb
        + 0.38 * np.log(22.3 * omh2) * fb * fb
    )
    sound_h = (
        44.5
        * np.log(9.83 / omh2)
        / np.sqrt(1.0 + 10.0 * ((float(omegab) * float(h) * float(h)) ** 0.75))
    )
    gamma_eff = float(omegam) * float(h) * (
        alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * k * sound_h) ** 4)
    )
    q0 = k * ((2.7255 / 2.7) ** 2) / gamma_eff
    l0 = np.log(2.0 * np.e + 1.8 * q0)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q0)
    t0 = l0 / (l0 + c0 * q0 * q0)
    return (k ** float(ns)) * (t0 * t0)


def nowiggle_spectrum(
    k_h: np.ndarray,                 # strictly increasing wavenumbers [h/Mpc]
    pk_h: np.ndarray,                # linear matter power spectrum [(Mpc/h)^3]
    omegam: float = 0.315,           # total matter density fraction for EH baseline
    omegab: float = 0.049,           # baryon density fraction for EH baseline
    h: float = 0.674,                # dimensionless Hubble parameter for EH baseline
    ns: float = 0.965,               # scalar spectral index for EH baseline
    r_lo: float = 60.0,              # lower BAO notch bound [Mpc/h]
    r_hi: float = 220.0,             # upper BAO notch bound [Mpc/h]
    n_dst: int = 1024,               # uniform DST grid length
) -> np.ndarray:
    """Remove BAO wiggles from P_lin(k) via DST-I filtering of ln(P / P_EH).

    The filter flattens the broadband by dividing by the Eisenstein-Hu
    no-wiggle transfer function, subtracts the endpoint chord so the DST-I
    boundary conditions are exact, replaces the BAO separation band
    [r_lo, r_hi] Mpc/h in even/odd sine modes with cubic-spline interpolation,
    and smoothly blends back to P_lin outside [0.003, 1.0] h/Mpc where BAO
    oscillations are negligible.

    Arguments:
      k_h, pk_h             = 1D positive arrays of matching length.
      omegam, omegab, h, ns = approximate cosmology for the smooth baseline
                              (the broadband is restored from P_lin itself, so
                              approximate values work accurately).
      r_lo, r_hi            = conjugate-space BAO notch bounds [Mpc/h].
      n_dst                 = uniform DST-I grid count.

    Returns:
      1D float64 array of the smooth no-wiggle spectrum P_nw(k) [(Mpc/h)^3].

    Raises:
      ValueError if inputs are not positive 1D arrays of matching length.
    """
    dst, idst, _, CubicSpline = _require_scipy()
    k = np.asarray(k_h, dtype=np.float64)
    p = np.asarray(pk_h, dtype=np.float64)
    if 1 != k.ndim or k.shape != p.shape or 8 > k.size:
        raise ValueError("k_h and pk_h must be 1D arrays of length at least 8.")
    if np.any(0.0 >= k) or np.any(0.0 >= np.diff(k)) or np.any(0.0 >= p):
        raise ValueError("k_h must be strictly increasing and positive, and pk_h positive.")

    k_lo = max(1.0e-4, float(k[0]) * 1.0001)
    k_hi = min(1.2, float(k[-1]) * 0.9999)
    if k_hi <= k_lo * 2.0:
        return p.copy()

    k_lin = np.linspace(k_lo, k_hi, int(n_dst))
    dk = k_lin[1] - k_lin[0]
    p_eh_tab = eh_nowiggle(k, omegam, omegab, h, ns)
    p_eh_lin = eh_nowiggle(k_lin, omegam, omegab, h, ns)

    ratio_log = CubicSpline(np.log(k), np.log(p / p_eh_tab))(np.log(k_lin))
    chord = (
        ratio_log[0]
        + (ratio_log[-1] - ratio_log[0])
        * (k_lin - k_lin[0])
        / (k_lin[-1] - k_lin[0])
    )
    y_dst = dst(ratio_log - chord, type=1)
    r_grid = np.pi * np.arange(1, int(n_dst) + 1) / ((int(n_dst) + 1) * dk)
    y_nw = y_dst.copy()
    for parity in (0, 1):
        idx = np.arange(parity, int(n_dst), 2)
        r_p = r_grid[idx]
        keep = (r_p < float(r_lo)) | (r_p > float(r_hi))
        y_nw[idx[~keep]] = CubicSpline(r_p[keep], y_dst[idx[keep]])(r_p[~keep])

    log_nw_lin = idst(y_nw, type=1) + chord + np.log(p_eh_lin)
    p_nw = p.copy()
    in_band = (k >= max(0.003, k_lo)) & (k <= min(1.0, k_hi))
    if np.any(in_band):
        p_interp = np.exp(CubicSpline(k_lin, log_nw_lin)(k[in_band]))
        w_lo = 0.5 * (1.0 + np.tanh(np.log(k[in_band] / 0.008) / 0.25))
        w_hi = 0.5 * (1.0 - np.tanh(np.log(k[in_band] / 0.65) / 0.20))
        weight = w_lo * w_hi
        p_nw[in_band] = weight * p_interp + (1.0 - weight) * p[in_band]
    return p_nw


def ir_damping_sigma2(
    k_h: np.ndarray,                 # wavenumber grid [h/Mpc]
    pk_nw: np.ndarray,               # smooth no-wiggle linear spectrum at z=0 [(Mpc/h)^3]
    r_bao_h: float = DEFAULT_R_BAO_H,  # BAO scale r_d * h [Mpc/h]
    k_s: float = DEFAULT_IR_KS,        # IR separation scale [h/Mpc]
    n_q: int = 192,                    # Gauss-Legendre quadrature nodes
) -> float:
    """Compute the isotropic real-space BAO damping variance Sigma^2(z=0).

    Evaluates
      Sigma^2 = (1 / (6 pi^2)) int_{q_min}^{k_s} dq P_nw(q) [1 - j_0(q r_BAO) + 2 j_2(q r_BAO)]
    using Gauss-Legendre quadrature in ln q.

    Arguments:
      k_h     = strictly increasing wavenumber grid [h/Mpc].
      pk_nw   = smooth linear matter power spectrum at z = 0 [(Mpc/h)^3].
      r_bao_h = BAO peak scale in Mpc/h (default 105 Mpc/h).
      k_s     = UV cutoff of the soft displacement integral [h/Mpc] (default 0.20).
      n_q     = number of Gauss-Legendre nodes.

    Returns:
      scalar float Sigma^2(0) in (Mpc/h)^2.
    """
    _, _, _, CubicSpline = _require_scipy()
    k = np.asarray(k_h, dtype=np.float64)
    p = np.asarray(pk_nw, dtype=np.float64)
    q_min = max(float(k[0]), 1.0e-4)
    q_max = min(float(k_s), float(k[-1]))
    if q_max <= q_min:
        return 0.0

    u, w = np.polynomial.legendre.leggauss(int(n_q))
    ln_ratio = np.log(q_max / q_min)
    lnq = 0.5 * ln_ratio * (u + 1.0) + np.log(q_min)
    q = np.exp(lnq)
    w_q = 0.5 * ln_ratio * q * w
    pq = np.exp(CubicSpline(np.log(k), np.log(p))(lnq))

    x = q * float(r_bao_h)
    safe_x = np.where(1.0e-5 < x, x, 1.0)
    j0 = np.where(1.0e-5 < x, np.sin(safe_x) / safe_x, 1.0 - x * x / 6.0)
    safe_x2 = np.where(1.0e-4 < x, x, 1.0)
    j2 = np.where(
        1.0e-4 < x,
        (3.0 / (safe_x2 ** 3) - 1.0 / safe_x2) * np.sin(safe_x2)
        - (3.0 / (safe_x2 * safe_x2)) * np.cos(safe_x2),
        (x * x) / 15.0 - (x ** 4) / 210.0,
    )
    sigma2 = float(np.sum(pq * w_q * (1.0 - j0 + 2.0 * j2)) / (6.0 * np.pi * np.pi))
    return max(0.0, sigma2)


def ir_damping_factor(
    k_h: np.ndarray,      # wavenumbers [h/Mpc]
    sigma2_z: np.ndarray, # Sigma^2(z) = D(z)^2 Sigma^2(0) [(Mpc/h)^2], scalar or [nz]
    delta_order: int,     # N - L: 0 -> exp(-S), 1 -> exp(-S)(1+S), 2 -> exp(-S)(1+S+S^2/2)
) -> np.ndarray:
    """Return real-space IR damping factor exp(-k^2 Sigma^2) * sum_{m=0}^{N-L} S^m / m!."""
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
    x_full: np.ndarray,     # full spectrum (linear or loop piece)
    x_nw: np.ndarray,       # no-wiggle counterpart
    k_h: np.ndarray,        # wavenumbers [h/Mpc]
    sigma2_z: np.ndarray,   # Sigma^2(z) [(Mpc/h)^2], scalar or [nz]
    loop_order: int,        # total EFT loop order N (1 or 2)
    piece_order: int,       # loop order L of this piece (0, 1, or 2)
) -> np.ndarray:
    """Apply real-space IR resummation to one perturbative piece of order L.

    Computes X_nw + (X_full - X_nw) * damp(N - L, k^2 Sigma^2(z)).
    """
    delta_order = int(loop_order) - int(piece_order)
    damp = ir_damping_factor(k_h, sigma2_z, delta_order)
    return x_nw + (x_full - x_nw) * damp


# ---------------------------------------------------------------------------
# 2. Cubic B-spline basis in redshift (arXiv:2603.13031 Sec. II.B)
# ---------------------------------------------------------------------------

def bspline_basis(
    z_eval: np.ndarray,              # redshifts where basis is evaluated [nz]
    n_b: int = DEFAULT_SPLINE_NB,    # number of basis functions (default 9)
    z_min: float = DEFAULT_SPLINE_ZMIN,  # lower domain bound (default 0.0)
    z_max: float = DEFAULT_SPLINE_ZMAX,  # upper domain bound (default 4.0)
    degree: int = 3,                 # polynomial degree (default 3 = cubic)
) -> np.ndarray:
    """Evaluate clamped partition-of-unity B-spline basis B_j(z), shape (nz, n_b).

    For z > z_max, the basis decays smoothly to zero (clamped to 0 outside
    [z_min, z_max], because counterterm deviations vanish at high redshift
    where clustering is linear). Within [z_min, z_max], sum_j B_j(z) = 1.

    Arguments:
      z_eval = 1D array of redshifts.
      n_b    = number of basis functions (must be >= 1; default 9 for
               Delta z = 0.5 on [0, 4]).
      z_min, z_max = spline domain endpoints with z_min < z_max.
      degree = spline degree (capped at n_b - 1 when n_b <= degree).

    Returns:
      float64 array of shape (len(z_eval), n_b).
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

    out = np.zeros((z.size, n_basis), dtype=np.float64)
    inside = (z >= float(z_min)) & (z <= float(z_max))
    if not np.any(inside):
        return out
    z_in = z[inside]
    if 1 == n_basis:
        out[inside, 0] = 1.0
        return out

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
    for j in range(n_basis):
        coeff = np.zeros(n_basis, dtype=np.float64)
        coeff[j] = 1.0
        out[inside, j] = BSpline(knots, coeff, p, extrapolate=False)(z_in)
    return out


# ---------------------------------------------------------------------------
# 3. EFT counterterm design matrix and assembly (arXiv:2603.13031 Eqs. 1-4)
# ---------------------------------------------------------------------------

def counterterm_templates(
    k_h: np.ndarray,                 # wavenumbers [h/Mpc] [nk]
    p_lin: np.ndarray,               # linear spectrum (IR-resummed if enabled) [..., nk]
    p_1loop: np.ndarray | None = None,  # 1-loop SPT spectrum [..., nk] (needed for 2-loop)
    p_quad_cudeft: np.ndarray | None = None,  # cudeft "quad" term [..., nk] (needed for 2-loop)
    loop_order: int = 2,             # 1 or 2
    k_nl: float = DEFAULT_K_NL,      # pivot scale [h/Mpc]
) -> np.ndarray:
    """Return the signed counterterm response templates dP_EFT / dc_a.

    Following arXiv:2603.13031 Eqs. (1)-(3) and Sec. II.B:
      P_EFT = P_SPT - P_ct = P_SPT + sum_a c_a T_a(k, z),
    so every template T_a carries the minus sign of Eq. (1):
      - 1-loop (1 template):
          T_0 = -2 pi^2 (k / k_NL)^2 P_L
      - 2-loop (5 templates in the order COUNTERTERM_NAMES_2LOOP):
          T_0 (c_bar_s_sq)  = -2 pi^2 (k / k_NL)^2 P_L
          T_1 (c_s1_sq)     = -2 pi^2 (k / k_NL)^2 P_{1,SPT}
          T_2 (c_quad)      = -2 pi^2 (k / k_NL)^2 * (0.5 * P_quad_cudeft)
          T_3 (c_bar_4)     = -pi^4   (k / k_NL)^4 P_L
          T_4 (c_bar_stoch) = -pi^4 * 10^3 * (k / k_NL)^4

    Note on P_quad: cudeft.p_mm(..., term="quad") returns
      2 * int d^3q/(2 pi)^3 F_2(q, k-q) P(q) P(|k-q|),
    whereas arXiv:2603.13031 defines P_quad without the factor of 2. The
    factor 0.5 aligns c_quad directly with arXiv:2603.13031 Fig. 2.

    Returns:
      float64 array of shape (n_ct, *p_lin.shape), where n_ct is 1 (1-loop)
      or 5 (2-loop).
    """
    k = np.asarray(k_h, dtype=np.float64)
    p_l = np.asarray(p_lin, dtype=np.float64)
    k_ratio2 = (k / float(k_nl)) ** 2
    k_ratio4 = k_ratio2 * k_ratio2
    two_pi2 = 2.0 * np.pi * np.pi
    pi4 = (np.pi ** 4)

    if 1 == int(loop_order):
        t0 = -two_pi2 * k_ratio2 * p_l
        return t0[None, ...]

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
    p_lin: np.ndarray,               # linear spectrum [..., nk]
    p_1loop: np.ndarray,             # 1-loop SPT spectrum [..., nk]
    counterterms: np.ndarray,        # [n_ct] or [..., n_ct]
    p_2loop: np.ndarray | None = None,      # 2-loop SPT spectrum [..., nk]
    p_quad_cudeft: np.ndarray | None = None,  # cudeft "quad" term [..., nk]
    loop_order: int = 2,             # 1 or 2
    k_nl: float = DEFAULT_K_NL,      # pivot scale [h/Mpc]
) -> np.ndarray:
    """Assemble the EFT matter power spectrum P_EFT = P_SPT + sum_a c_a T_a."""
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
        # templates has shape (n_ct, ..., nk); contract axis 0 with c_arr[..., a].
        ct_sum = np.einsum("...a,a...k->...k", c_arr, templates)
    return p_spt + ct_sum


def fit_background_counterterms(
    k_h: np.ndarray,                 # wavenumbers [h/Mpc] [nk]
    d_z: np.ndarray,                 # linear growth factor D(z) [nz], D(0)=1
    p_lin_zk: np.ndarray,            # linear spectrum (IR-resummed) [nz, nk]
    p_1loop_zk: np.ndarray,          # 1-loop SPT spectrum [nz, nk]
    p_ref_zk: np.ndarray,            # reference nonlinear spectrum (e.g. EE2) [nz, nk]
    p_2loop_zk: np.ndarray | None = None,    # 2-loop SPT spectrum [nz, nk]
    p_quad_zk: np.ndarray | None = None,     # cudeft "quad" term [nz, nk]
    loop_order: int = 2,             # 1 or 2
    k_c0: float | None = None,       # max k at z=0 [h/Mpc]: default 0.15 (1L) or 0.70 (2L)
    k_min_fit: float = 0.01,         # minimum k included in fit [h/Mpc]
    lam: float = 0.01,               # continuity penalty lambda of Eq. (4)
    k_nl: float = DEFAULT_K_NL,      # pivot scale [h/Mpc]
) -> np.ndarray:
    """Fit background counterterms c_EE2(z) via Eq. (4) of arXiv:2603.13031.

    Because P_EFT(k, z) is strictly linear in the orthogonalized counterterm
    vector c(z), minimizing
      chi^2_MPS(z_i) = sum_{k_min <= k_j <= k_c0/D(z_i)} [(P_EFT - P_ref) / P_ref]^2
                       + lambda * |c(z_i) - c(z_{i-1})|^2
    (with lambda = 0 at i = 0) reduces at every redshift to an exact,
    deterministic n_ct x n_ct symmetric positive-definite linear system.

    Arguments:
      k_h        = wavenumber grid [h/Mpc] [nk].
      d_z        = linear growth factor D(z) [nz], ordered from lowest z to highest z.
      p_lin_zk   = linear spectrum [nz, nk].
      p_1loop_zk = 1-loop SPT spectrum [nz, nk].
      p_ref_zk   = target nonlinear spectrum (e.g. EE2 or hydro) [nz, nk].
      p_2loop_zk = 2-loop SPT spectrum [nz, nk] (required when loop_order == 2).
      p_quad_zk  = cudeft "quad" spectrum [nz, nk] (required when loop_order == 2).
      loop_order = 1 or 2.
      k_c0       = z = 0 fit cutoff [h/Mpc]; defaults to 0.15 (1-loop) or 0.70 (2-loop).
      k_min_fit  = minimum wavenumber included in the fit [h/Mpc].
      lam        = sequential smoothing regularization lambda (default 0.01).
      k_nl       = pivot scale [h/Mpc].

    Returns:
      float64 array c_fit of shape (nz, n_ct), where n_ct = 1 or 5.
    """
    k = np.asarray(k_h, dtype=np.float64)
    d = np.asarray(d_z, dtype=np.float64)
    p_l = np.asarray(p_lin_zk, dtype=np.float64)
    p_1 = np.asarray(p_1loop_zk, dtype=np.float64)
    p_ref = np.asarray(p_ref_zk, dtype=np.float64)
    nz, nk = p_l.shape
    if k_c0 is None:
        k_c0 = 0.15 if 1 == int(loop_order) else 0.70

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

    for iz in range(nz):
        k_max_z = float(k_c0) / float(d[iz])
        mask = (k >= float(k_min_fit)) & (k <= k_max_z)
        if np.count_nonzero(mask) < n_ct:
            # Fall back to the previous redshift's solution if k grid ends early.
            if 0 < iz:
                c_fit[iz] = c_fit[iz - 1]
            continue
        inv_ref = 1.0 / p_ref[iz, mask]
        # Design matrix A[j, a] = T_a(k_j, z_i) / P_ref(k_j, z_i).
        # Solve via SVD/QR least squares rather than normal equations so the
        # condition number of the k^2 / k^4 columns is never squared.
        design = templates[:, iz, mask].T * inv_ref[:, None]
        rhs = (p_ref[iz, mask] - p_spt[iz, mask]) * inv_ref
        if 0 == iz or 0.0 >= float(lam):
            c_fit[iz] = np.linalg.lstsq(design, rhs, rcond=None)[0]
        else:
            sqrt_lam = np.sqrt(float(lam))
            aug_a = np.vstack((design, sqrt_lam * eye))
            aug_b = np.concatenate((rhs, sqrt_lam * c_fit[iz - 1]))
            c_fit[iz] = np.linalg.lstsq(aug_a, aug_b, rcond=None)[0]
    return c_fit


# ---------------------------------------------------------------------------
# 4. Continuity-matched UV completion (arXiv:2603.13031 Sec. III.B)
# ---------------------------------------------------------------------------

def apply_uv_completion(
    k_h: np.ndarray,                 # strictly increasing wavenumbers [h/Mpc] [nk]
    p_eft_zk: np.ndarray,            # EFT spectrum [nz, nk]
    p_uv_zk: np.ndarray,             # UV completion spectrum (e.g. EE2 or HMCode) [nz, nk]
    k_uv_z: np.ndarray,              # matching scale k_UV / D(z) at each redshift [nz]
) -> np.ndarray:
    """Attach continuity-matched UV completion above k_uv_z at each redshift.

    Implements Sec. III.B of arXiv:2603.13031:
      P(k, z) = P_EFT(k, z)                       for k <= k_uv(z),
      P(k, z) = A(z) * P_UV(k, z)                 for k >  k_uv(z),
    with A(z) = P_EFT(k_uv(z), z) / P_UV(k_uv(z), z) interpolated at k_uv(z).

    Arguments:
      k_h      = strictly increasing wavenumbers [h/Mpc] [nk].
      p_eft_zk = EFT matter power spectrum [nz, nk].
      p_uv_zk  = UV reference matter power spectrum [nz, nk], strictly positive.
      k_uv_z   = matching wavenumber at each redshift [h/Mpc] [nz].

    Returns:
      float64 array of shape (nz, nk).
    """
    k = np.asarray(k_h, dtype=np.float64)
    p_eft = np.asarray(p_eft_zk, dtype=np.float64)
    p_uv = np.asarray(p_uv_zk, dtype=np.float64)
    k_match = np.asarray(k_uv_z, dtype=np.float64)
    lnk = np.log(k)
    nz = p_eft.shape[0]
    out = p_eft.copy()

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
