"""The tests of the bispectrum block cudeft_bispectrum of python/cudeft/theory.

cudeft_bispectrum is a Cobaya theory block (the module docstring of
test_theory_eft_pk.py explains the words). It fills a table of ln B_tree, the
matter bispectrum at tree level, on a grid of four coordinates: the layout
that the three-point code of cosmolike-core reads
(python/cudeft/theory/README.md, section The tree-level formula and
four-dimensional table).

With the sides k_s <= k_m <= k_l of a triangle (short, middle, long), the
coordinates are:

  z      the redshift;
  ln r   with r = k_m in h/Mpc;
  ln u   with u = k_s/k_m, above 0 and at most 1;
  v      = (k_l - k_m)/k_s, from 0 to 1.

The flat array log_bispectrum holds the table in C order, v fastest: the
point (iz, ik, iu, iv) is at ((iz nk + ik) nu + iu) nv + iv, with nk, nu and
nv the sizes of the axes of ln r, ln u and v.

The class TreeBispectrumProducer of cudeft_bispectrum/model.py computes the
table without Cobaya, and its method prepare computes the table of one
cosmology.

For ordinary triangles the producer calls cudeft.b_mmm(..., term="0") with
k1 = k_m, k2 = k_s and the angle theta between the two vectors,
cos(theta) = v + u (v^2 - 1)/2. For squeezed and extreme triangles it uses
a formula in logarithms (python/cudeft/theory/README.md, section FAQ: How
does cudeft_bispectrum handle ultra-squeezed triangles?).

The tests:

  test_tree_bispectrum_matches_cudeft_and_caches
      the table against b_mmm, the growth as D(z)^4, and the cache;
  test_tree_bispectrum_evolving_matches_factorized
      the two growth modes agree when P_lin grows as D(z)^2;
  test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf
      Cobaya runs CAMB and cudeft_bispectrum, and a likelihood reads the
      products matter_bispectrum and matter_bispectrum_background. pytest
      skips it without Cobaya or CAMB. If cosmolike_core is installed, the
      test also builds a model of its three-point code from the table, with
      cosmolike_core.raw.threepcf.physics_model_notebook_with_bispectrum.
      Without cosmolike_core the test returns before that part, and pytest
      reports it as passed, not as skipped.

The first two tests need NumPy and cudeft only. The section The bispectrum
block: test_theory_bispectrum.py of tests/README.md explains each test.
"""

from __future__ import annotations

import numpy as np
import pytest

import cudeft
from cudeft.theory.cudeft_bispectrum import TreeBispectrumProducer


def _toy_linear_spectrum(k_h: np.ndarray, amp: float = 2.0e4) -> np.ndarray:
    """A smooth linear spectrum without BAO, a formula with fixed numbers.

    The same formula as _toy_linear_spectrum of test_theory_eft_pk.py:
    P(k) = amp k^0.965 T(k)^2, with the fitting formula of the transfer
    function T of ApJ 304, 15 (1986) and the variable q = k/(0.02 h/Mpc).

    Arguments:
      k_h = wavenumbers [h/Mpc], an array.
      amp = the factor in front (default 2e4).

    Returns:
      P(k) [(Mpc/h)^3], of the shape of k_h.
    """
    q = k_h / 0.02
    t = np.log(1.0 + 2.34 * q) / (2.34 * q) * (
        1.0 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4
    ) ** (-0.25)
    return amp * (k_h ** 0.965) * (t ** 2)


def test_tree_bispectrum_matches_cudeft_and_caches():
    """The table equals b_mmm(..., term="0"), grows as D(z)^4, and caches.

    The grid: 6 redshifts from 0 to 2, 32 values of ln r from -18 to 12, 25
    of ln u from -24 to 0, and 9 of v from 0 to 1, with the default growth
    mode "factorized": B(z) = D(z)^4 B(0), with ln D interpolated linearly
    in z between the background redshifts.

    The background has 25 redshifts from 0 to 2, D(z) = 1/(1 + 0.6 z), and
    Omega_m(z) of a flat universe with Omega_m = 0.3 and a cosmological
    constant. The checks:
      - log_bispectrum is one C-ordered float64 array of
        6 x 32 x 25 x 9 = 43,200 finite numbers;
      - at z = 0, the 315 triangles with -5 <= ln r <= 2 and
        -4 <= ln u <= 0 (7 x 5 x 9) agree with b_mmm within 1e-11
        relative. The producer sends these triangles to b_mmm itself, so
        the check tests the triangles, their angles and the layout of the
        table, not the formula in logarithms;
      - ln B(z) - ln B(0) = 4 ln D(z) within 1e-12;
      - the cache: A again returns the same object. B, with 1.25 P_lin, is
        another object and gives ln B larger by 2 ln 1.25 within 1e-11,
        because B_tree is quadratic in P_lin. A again must give the bits
        of the first A. The cache keeps the last result only, so this A is
        computed anew; the test does not check that it is a new object.

    The rest of the grid is not compared with b_mmm. There the test checks
    that the values are finite, that they follow the two rules of scale
    above (4 ln D(z) in z, and 2 ln 1.25 for 1.25 P_lin), and that A again
    repeats their bits. Part of it also goes to b_mmm; the producer
    computes the squeezed and extreme triangles with the formula in
    logarithms, which no test compares with b_mmm.
    """
    # The linear spectrum at z = 0 on 256 rows evenly spaced in ln k from
    # 1e-5 to 1e3 h/Mpc, and the background: D(z) and Omega_m(z) on 25
    # redshifts.
    k_lin = np.geomspace(1.0e-5, 1.0e3, 256)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_bg = np.linspace(0.0, 2.0, 25)
    growth = 1.0 / (1.0 + 0.6 * z_bg)
    omega_m = 0.3 * ((1.0 + z_bg) ** 3) / (0.3 * ((1.0 + z_bg) ** 3) + 0.7)

    # The four axes of the table.
    z_out = np.linspace(0.0, 2.0, 6)
    logk_out = np.linspace(-18.0, 12.0, 32)
    logu_out = np.linspace(-24.0, 0.0, 25)
    v_out = np.linspace(0.0, 1.0, 9)

    # boost and domain go into the table for the reader of cosmolike-core:
    # boost is the factor by which that reader refines the table, here 1,
    # and "error" refuses a point outside the table. native_input_hash=True
    # adds the SHA-256 digests of the output arrays to the metadata, and is
    # part of the key of the cache.
    producer = TreeBispectrumProducer(
        z=z_out, logk=logk_out, logu=logu_out, v=v_out, boost=1, domain="error",
    )
    tables_a = {
        "k": k_lin,
        "p_linear0": p_lin0,
        "z": z_bg,
        "growth": growth,
        "omega_m_z": omega_m,
    }
    res_a1 = producer.prepare(tables=tables_a, native_input_hash=True)
    native = res_a1["native"]
    log_b = native["log_bispectrum"]
    assert log_b.dtype == np.float64
    assert log_b.flags.c_contiguous
    assert log_b.shape == (z_out.size * logk_out.size * logu_out.size * v_out.size,)
    assert np.all(np.isfinite(log_b))

    # The table against cudeft.b_mmm(..., term="0") at z = 0. reshape gives
    # the flat array the four axes [nz, nk, nu, nv], without a copy. One
    # iteration of the inner loop builds the triangle (ik, iu, iv):
    # ln k1 = ln r, ln k2 = ln r + ln u, and the angle theta from
    # cos(theta) = v + u (v^2 - 1)/2, clipped to [-1, 1] against rounding.
    # ref_l takes the value of the table at z = 0.
    log_b_4d = log_b.reshape(z_out.size, logk_out.size, logu_out.size, v_out.size)
    log_klin = np.log(k_lin)
    log_plin = np.log(p_lin0)
    ik_list = [i for i, lk in enumerate(logk_out) if -5.0 <= lk <= 2.0]
    iu_list = [i for i, lu in enumerate(logu_out) if -4.0 <= lu <= 0.0]
    k1_l, k2_l, th_l, ref_l = [], [], [], []
    for ik in ik_list:
        for iu in iu_list:
            u = float(np.exp(logu_out[iu]))
            for iv, v in enumerate(v_out):
                cos_t = np.clip(v + 0.5 * u * (v * v - 1.0), -1.0, 1.0)
                k1_l.append(logk_out[ik])
                k2_l.append(logk_out[ik] + logu_out[iu])
                th_l.append(float(np.arccos(cos_t)))
                ref_l.append(float(log_b_4d[0, ik, iu, iv]))
    b_direct = cudeft.b_mmm(k1_l, k2_l, th_l, log_plin, log_klin, lambda_=10.0, term="0")
    np.testing.assert_allclose(np.exp(ref_l), b_direct, rtol=1.0e-11, atol=0.0)

    # The mode "factorized": ln B(z) - ln B(0) = 4 ln D(z) at every point of
    # a slice, with ln D interpolated linearly in z, as the producer does.
    log_d_out = np.interp(z_out, z_bg, np.log(growth))
    for iz in range(1, z_out.size):
        np.testing.assert_allclose(
            log_b_4d[iz] - log_b_4d[0], 4.0 * log_d_out[iz], rtol=0.0, atol=1.0e-12,
        )

    # The cache keeps the last result only. A again is a hit: the same
    # object, not a copy.
    res_a2 = producer.prepare(tables=tables_a, native_input_hash=True)
    assert res_a2 is res_a1

    # B, with 1.25 P_lin, is a miss and replaces A in the cache. B_tree is
    # quadratic in P_lin, so ln B grows by 2 ln 1.25 everywhere.
    tables_b = dict(tables_a, p_linear0=1.25 * p_lin0)
    res_b = producer.prepare(tables=tables_b, native_input_hash=True)
    assert res_b is not res_a1
    np.testing.assert_allclose(
        res_b["native"]["log_bispectrum"] - log_b,
        2.0 * np.log(1.25),
        rtol=0.0,
        atol=1.0e-11,
    )

    # A again must give the bits of the first A. The cache holds B only, so
    # this A is computed anew; the test does not check that it is a new
    # object.
    res_a3 = producer.prepare(tables=tables_a, native_input_hash=True)
    np.testing.assert_array_equal(res_a3["native"]["log_bispectrum"], log_b)


def test_tree_bispectrum_evolving_matches_factorized():
    """The modes "evolving" and "factorized" agree for P_lin(z) = D^2 P_lin(0).

    "factorized" computes B at z = 0 and multiplies it by D(z)^4, with ln D
    interpolated linearly in z. "evolving" computes each redshift of the
    table from P_lin(z, k), with ln P interpolated linearly in z between the
    background redshifts.

    The tables hold P_lin(z, k) = D(z)^2 P_lin(0, k) at 16 redshifts from 0
    to 1.5, with D(z) = 1/(1 + 0.5 z). Then ln P(z) = ln P(0) + 2 ln D(z),
    its interpolation in z is that of ln D, and both modes give
    ln B(z) = ln B(0) + 4 ln D(z), up to rounding.

    The grid has 5 redshifts from 0 to 1.5, 16 values of ln r from -10 to
    5, 13 of ln u from -12 to 0 and 5 of v. The two tables of ln B must
    agree within 1e-11.
    """
    k_lin = np.geomspace(1.0e-5, 1.0e3, 128)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_bg = np.linspace(0.0, 1.5, 16)
    growth = 1.0 / (1.0 + 0.5 * z_bg)
    omega_m = np.full_like(z_bg, 0.3)

    z_out = np.linspace(0.0, 1.5, 5)
    logk_out = np.linspace(-10.0, 5.0, 16)
    logu_out = np.linspace(-12.0, 0.0, 13)
    v_out = np.linspace(0.0, 1.0, 5)

    p_fact = TreeBispectrumProducer(
        z=z_out, logk=logk_out, logu=logu_out, v=v_out, growth_mode="factorized",
    )
    p_evol = TreeBispectrumProducer(
        z=z_out, logk=logk_out, logu=logu_out, v=v_out, growth_mode="evolving",
    )
    tables = {
        "k": k_lin,
        "p_linear0": p_lin0,
        "p_linear_zk": p_lin0[None, :] * (growth[:, None] ** 2),
        "z": z_bg,
        "growth": growth,
        "omega_m_z": omega_m,
    }
    rf = p_fact.prepare(tables=tables)
    re = p_evol.prepare(tables=tables)
    np.testing.assert_allclose(
        re["native"]["log_bispectrum"],
        rf["native"]["log_bispectrum"],
        rtol=0.0,
        atol=1.0e-11,
    )


def test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf():
    """Cobaya runs cudeft_bispectrum with CAMB, and its products are finite.

    get_model builds CAMB, cudeft_bispectrum on a grid of 8 redshifts from 0
    to 2, 24 values of ln r, 16 of ln u and 9 of v, and the likelihood
    _Consumer, at one point of flat LambdaCDM with one massive neutrino of
    0.06 eV.

    _Consumer checks that matter_bispectrum holds the table
    native["log_bispectrum"] with finite values, and that
    matter_bispectrum_background has finite values of Omega_m(z)
    (omega_m_z).

    Cobaya catches a failed assert inside logp and gives the point zero
    likelihood, so the test asserts that the log-likelihood is finite (the
    docstring of test_cobaya_cudeft_pk_eft_power_and_baryon_suppression
    explains this).

    The last part runs only if import cosmolike_core works. Without the
    package the function returns early: the test passes without this part,
    and pytest shows no skip. The part builds a model of the three-point
    code of cosmolike-core with physics_model_notebook_with_bispectrum of
    cosmolike_core.raw.threepcf. The model takes the table native as its
    bispectrum (the argument baseline). The other inputs:
      - P_lin of CAMB at 64 wavenumbers from 1e-4 to 5 h/Mpc, in
        (Mpc/h)^3, at z = 0 and at every background redshift; the test
        passes the linear spectrum also as p_nonlinear;
      - D(z) = sqrt(P_lin(z, k)/P_lin(0, k)) at k = 0.05 h/Mpc;
      - the distances of a flat universe with matter and a cosmological
        constant, with Omega_m = omega_m_z at z = 0;
      - one bin of sources with n(z) proportional to
        z^2 exp(-(z - 0.8)^2/(2 x 0.25^2)), and sigma8 = 0.81, a fixed
        number.
    matter_notebook with component=0, the bispectrum supplied to the model,
    then gives B of two triangles: sides (0.1, 0.1, 0.1) h/Mpc at z = 0,
    and (0.05, 0.12, 0.15) h/Mpc at z = 0.5. They must be two finite
    positive numbers.
    """
    cobaya = pytest.importorskip("cobaya")
    pytest.importorskip("camb")
    from cobaya.likelihood import Likelihood
    from cobaya.model import get_model
    from cudeft.theory.cudeft_bispectrum import cudeft_bispectrum

    class _Consumer(Likelihood):
        """A likelihood that checks the products of cudeft_bispectrum.

        self.provider is the object of Cobaya that hands the results of all
        blocks to the others; get_result(name) returns one product.
        """

        def get_requirements(self):
            """Tell Cobaya the two products that this likelihood needs.

            Returns:
              dictionary: matter_bispectrum and matter_bispectrum_background,
              both without options.
            """
            return {"matter_bispectrum": None, "matter_bispectrum_background": None}

        def logp(self, **params):
            """Check the two products, and return the log-likelihood 0.

            Arguments:
              params = the input parameters of the likelihood, none here,
                       and _derived, the dictionary of derived parameters
                       that Cobaya passes; all unused.

            Returns:
              0.0.

            Raises:
              AssertionError if a product fails a check. Cobaya catches it
              and gives the point zero likelihood.
            """
            mb = self.provider.get_result("matter_bispectrum")
            bg = self.provider.get_result("matter_bispectrum_background")
            assert "native" in mb and "log_bispectrum" in mb["native"]
            assert np.all(np.isfinite(mb["native"]["log_bispectrum"]))
            assert np.all(np.isfinite(bg["omega_m_z"]))
            return 0.0

    # The settings of Cobaya. "external" takes the class of a block itself.
    #
    # The grid of the table has baseline_nz x baseline_nk x baseline_nu x
    # baseline_nv = 8 x 24 x 16 x 9 points, up to baseline_zmax = 2; the
    # background has 25 redshifts, and the table of P_lin(k, 0) 128 rows
    # (python/cudeft/theory/README.md, section Configuration options of The
    # tree-level bispectrum block, cudeft_bispectrum). The parameters are
    # fixed values.
    info = {
        "theory": {
            "camb": {"extra_args": {"halofit_version": "mead2020", "num_massive_neutrinos": 1}},
            "cudeft_bispectrum": {
                "external": cudeft_bispectrum,
                "baseline_nz": 8,
                "baseline_nk": 24,
                "baseline_nu": 16,
                "baseline_nv": 9,
                "baseline_zmax": 2.0,
                "background_nz": 25,
                "power_nk": 128,
            },
        },
        "likelihood": {"check": {"external": _Consumer}},
        "params": {
            "H0": 67.4,
            "ombh2": 0.0224,
            "omch2": 0.120,
            "As": 2.1e-9,
            "ns": 0.965,
            "mnu": 0.06,
            "tau": 0.06,
        },
    }
    # Every parameter is fixed, so the point is empty. model.loglike returns
    # a tuple: the sum of the log-likelihoods, here that of the one
    # likelihood, and the derived parameters. logp[0] is that sum.
    model = get_model(info)
    logp = model.loglike({})
    assert np.isfinite(logp[0])

    # The part with cosmolike-core. Without the package the test returns
    # here and passes; pytest shows no skip.
    try:
        import cosmolike_core as cl
    except ImportError:
        return
    # native must hold the four axes, the table, and the integers boost and
    # clamp that the table reader of cosmolike-core reads.
    mb = model.provider.get_result("matter_bispectrum")
    bg = model.provider.get_result("matter_bispectrum_background")
    native = mb["native"]
    assert {"z", "logk", "logu", "v", "log_bispectrum", "boost", "clamp"} <= set(native)
    # A flat universe with matter and a cosmological constant, at the
    # background redshifts: E(z) = H(z)/H0, dz/dchi = E(z)/(c/H0) [h/Mpc]
    # with c/H0 = 2997.92458 Mpc/h, and the comoving distance chi [Mpc/h],
    # the integral of dchi/dz by the trapezoidal rule.
    h = 67.4 / 100.0
    z_bg = np.asarray(bg["z"], dtype=np.float64)
    om0 = float(bg["omega_m_z"][0])
    ez = np.sqrt(om0 * ((1.0 + z_bg) ** 3) + (1.0 - om0))
    dz_dchi = ez / 2997.92458
    chi_h = np.zeros_like(z_bg)
    chi_h[1:] = np.cumsum(0.5 * (1.0 / dz_dchi[:-1] + 1.0 / dz_dchi[1:]) * np.diff(z_bg))
    # P_lin of CAMB in h-units: the interpolator of the provider takes k in
    # 1/Mpc, k_h h, and returns Mpc^3, so the factor h^3 gives (Mpc/h)^3.
    # p_lin0 [64] at z = 0, p_lin_zk [nz_bg, 64], and D(z) from P_lin at
    # k = 0.05 h/Mpc.
    k_h = np.geomspace(1.0e-4, 5.0, 64)
    pk_lin_interp = model.provider.get_Pk_interpolator(("delta_tot", "delta_tot"), nonlinear=False)
    p_lin0 = pk_lin_interp.P(0.0, k_h * h) * (h ** 3)
    p_lin_zk = pk_lin_interp.P(z_bg, k_h * h) * (h ** 3)
    p_lin_k0 = pk_lin_interp.P(z_bg, np.array([0.05 * h]))[:, 0] * (h ** 3)
    growth_z = np.sqrt(p_lin_k0 / p_lin_k0[0])
    # One bin of sources [1, nz_bg]: n(z) proportional to
    # z^2 exp(-(z - 0.8)^2/(2 x 0.25^2)), divided by its integral, by the
    # trapezoidal rule, so that it integrates to 1.
    sources = ((z_bg ** 2) * np.exp(-0.5 * ((z_bg - 0.8) / 0.25) ** 2))[None, :]
    norm = float(0.5 * np.sum((sources[0, :-1] + sources[0, 1:]) * np.diff(z_bg)))
    sources = sources / norm
    # The model takes the table native as its bispectrum (baseline). The
    # linear spectrum stands also as p_nonlinear, and sigma8 is a fixed
    # number.
    phys = cl.raw.threepcf.physics_model_notebook_with_bispectrum(
        k=k_h,
        p_linear0=p_lin0,
        z=z_bg,
        p_nonlinear=p_lin_zk,
        chi=chi_h,
        dz_dchi=dz_dchi,
        growth=growth_z,
        sources=sources,
        omega_m=om0,
        sigma8=0.81,
        baseline=native,
        omega_m_z=np.asarray(bg["omega_m_z"], dtype=np.float64),
        los_zmin=0.05,
        nlos=32,
        table_boost=1,
    )
    # B of two triangles [h/Mpc], each at its own redshift. component=0
    # selects the bispectrum supplied to the model, 1 would be the tree level
    # that cosmolike-core computes from P_lin.
    sides = np.array([[0.10, 0.10, 0.10], [0.05, 0.12, 0.15]], dtype=np.float64)
    b_eval = phys.matter_notebook(
        sides=sides,
        redshifts=np.array([0.0, 0.5], dtype=np.float64),
        component=0,
    )
    assert (2,) == b_eval.shape
    assert np.all(np.isfinite(b_eval)) and np.all(b_eval > 0.0)
