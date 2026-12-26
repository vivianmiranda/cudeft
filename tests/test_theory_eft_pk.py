"""The tests of the power spectrum block cudeft_pk of python/cudeft/theory.

cudeft_pk is a Cobaya theory block. Cobaya is a Python framework that
samples cosmological parameters: a theory block computes a prediction from
the parameters, and a likelihood reads it. cudeft_pk builds the matter power
spectrum of the effective field theory of large-scale structure (EFT) from
the terms of cudeft.p_mm (python/cudeft/theory/README.md, section The EFT
matter power spectrum and counterterms):

  - the counterterms: known shapes in k times free coefficients, such as
    the one-loop counterterm -2 pi^2 c_s1_sq (k/k_NL)^2 P_lin(k) with the
    pivot k_NL = 1 h/Mpc. At two loops c_s1_sq multiplies P_1loop in its
    place, and c_bar_s_sq multiplies P_lin;
  - the IR resummation: the damping of the baryon acoustic oscillations
    (BAO), the wiggles of P_lin(k), by the large-scale flows of matter. The
    no-wiggle spectrum is P_lin without the wiggles;
  - the UV completion: above k_UV/D(z), with D(z) the growth factor, the
    spectrum follows a given nonlinear spectrum P_UV, times the factor that
    joins it to the EFT spectrum.

The class EFTPowerProducer of cudeft_pk/model.py computes these spectra
without Cobaya, and its method prepare computes the spectra of one
cosmology, in h/Mpc and (Mpc/h)^3. PowerSpectrumInterpolator turns a table
of them into a function of z and k. The tests:

  test_eft_power_producer_1loop_2loop_and_two_level_cache
      one loop only, despite its name: positive spectra, the two caches
      and NonPositivePowerError;
  test_eft_power_producer_2loop_spline_and_pca
      two loops with IR resummation and the counterterm mode "pca" only,
      despite its name. It runs the fit of the background counterterms
      but checks only the sign of the result, and it checks
      PowerSpectrumInterpolator;
  test_cobaya_cudeft_pk_eft_power_and_baryon_suppression
      Cobaya runs CAMB and cudeft_pk, and a likelihood reads the products
      eft_matter_power and baryon_suppression. pytest skips it without
      Cobaya or CAMB.

No test runs the counterterm mode "spline", and no test compares the loops
of EFTPowerProducer with direct calls of cudeft.p_mm
(python/cudeft/theory/README.md, section Verification tests). The section
The power spectrum block: test_theory_eft_pk.py of tests/README.md explains
each test. Without SciPy, pytest.importorskip below skips the whole file.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

import cudeft
from cudeft.theory.cudeft_pk import (
    EFTPowerProducer,
    NonPositivePowerError,
    PowerSpectrumInterpolator,
)


def _toy_linear_spectrum(k_h: np.ndarray, amp: float = 2.0e4) -> np.ndarray:
    """A smooth linear spectrum without BAO, a formula with fixed numbers.

    P(k) = amp k^0.965 T(k)^2, with the fitting formula of the transfer
    function T of ApJ 304, 15 (1986), as in smooth_spectrum of
    test_cudeft.py, but with the variable q = k/(0.02 h/Mpc) and other
    constants.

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


def test_eft_power_producer_1loop_2loop_and_two_level_cache():
    """The one-loop producer gives positive spectra, and its two caches work.

    Despite its name, the test runs one loop only; the next test runs two
    loops. The producer has the counterterm mode "constant" (one
    coefficient c_s1_sq, the same at every redshift), no IR resummation,
    and the UV completion above k_UV/D(z) with k_UV = 0.25 h/Mpc.

    It computes 24 wavenumbers from 1e-3 to 1 h/Mpc at 6 redshifts from 0
    to 2, with D(z) = 1/(1 + 0.6 z) and P_UV = D^2 P_lin (1 + 0.5 k^2), k
    in h/Mpc.

    The two caches (python/cudeft/theory/README.md, section Two-level
    caching and negative-power rejection). A cache keeps recent results
    under a SHA-256 hash of their inputs, a fingerprint of the bytes that
    changes when any input changes. A call with the inputs of a kept result
    is a hit and returns a copy of it without a calculation; otherwise it
    is a miss.
      - The loop cache keeps the results of cudeft.p_mm at z = 0, under the
        linear spectrum, the wavenumbers and the settings of the loops.
      - The output cache keeps the final spectra, under all inputs.
    metadata["loop_cache_hit"] and metadata["output_cache_hit"] of a result
    tell whether the call found its key in each cache.

    The steps, with A and B two sets of inputs:
      - A, c_s1_sq = 0.03: an array [6, 24] of positive values, and no hit;
      - the test writes -999 into the result and calls A again: a hit of the
        output cache with a positive value, so the caller got a copy;
      - B, c_s1_sq = 0.05: a hit of the loop cache, because the loops do
        not depend on the counterterm, a miss of the output cache, and other
        values;
      - A again: the bits of the second A. The output cache holds up to 8
        results, so this call should be a hit, but the test does not read
        its metadata: a new calculation on the processor, from the loops
        of the loop cache, would give the same bits;
      - c_s1_sq = 500 makes the spectrum negative, and prepare must raise
        NonPositivePowerError, a ValueError with which a sampler can reject
        the point.
    The second A is a copy of the kept first A. The test does not show
    whether the last A is a copy or a new calculation, and it checks the
    sign of the spectra, not their values.
    """
    # The linear spectrum at z = 0 on 256 rows evenly spaced in ln k, the
    # growth factor D(z) on 6 redshifts, and the 24 wavenumbers [h/Mpc] of
    # the results.
    k_lin = np.geomspace(1.0e-4, 40.0, 256)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_grid = np.linspace(0.0, 2.0, 6)
    growth = 1.0 / (1.0 + 0.6 * z_grid)
    k_eval = np.geomspace(1.0e-3, 1.0, 24)
    # P_UV [6, 24]: P_lin at the 24 wavenumbers, interpolated in ln P
    # against ln k, times D^2 (1 + 0.5 k^2).
    p_lin_eval0 = np.exp(np.interp(np.log(k_eval), np.log(k_lin), np.log(p_lin0)))
    p_uv_zk = p_lin_eval0[None, :] * (growth[:, None] ** 2) * (1.0 + 0.5 * (k_eval[None, :] ** 2))

    # A one-loop producer of the mode "constant", without IR resummation,
    # with the UV completion. epsrel = 1e-2 and epsabs = 1e-3 are larger
    # than the defaults of p_mm, so the loops take less time.
    prod_1l = EFTPowerProducer(
        k_eval_h=k_eval,
        loop_order=1,
        lambda_cutoff=10.0,
        use_ir_resummation=False,
        counterterm_mode="constant",
        k_uv=0.25,
        epsrel=1.0e-2,
        epsabs=1.0e-3,
        device="cpu",
    )
    res_a = prod_1l.prepare(
        k_lin_h=k_lin,
        p_linear0=p_lin0,
        z=z_grid,
        growth=growth,
        counterterms={"c_s1_sq": 0.03},
        p_uv_zk=p_uv_zk,
    )
    assert res_a["p_eft"].shape == (z_grid.size, k_eval.size)
    assert np.all(res_a["p_eft"] > 0.0)
    assert res_a["metadata"]["loop_cache_hit"] is False
    assert res_a["metadata"]["output_cache_hit"] is False

    # A again, after the test changed its result: a hit of the output cache
    # with a positive value, so the cache handed out a copy.
    res_a["p_eft"][0, 0] = -999.0
    res_a2 = prod_1l.prepare(
        k_lin_h=k_lin,
        p_linear0=p_lin0,
        z=z_grid,
        growth=growth,
        counterterms={"c_s1_sq": 0.03},
        p_uv_zk=p_uv_zk,
    )
    assert res_a2["metadata"]["output_cache_hit"] is True
    assert res_a2["p_eft"][0, 0] > 0.0

    # B, another counterterm with the same linear spectrum: a hit of the loop
    # cache, so no call of cudeft.p_mm, and a miss of the output cache.
    res_b = prod_1l.prepare(
        k_lin_h=k_lin,
        p_linear0=p_lin0,
        z=z_grid,
        growth=growth,
        counterterms={"c_s1_sq": 0.05},
        p_uv_zk=p_uv_zk,
    )
    assert res_b["metadata"]["loop_cache_hit"] is True
    assert res_b["metadata"]["output_cache_hit"] is False
    assert not np.allclose(res_b["p_eft"], res_a2["p_eft"])

    # A again must give the bits of the second A. The output cache holds up
    # to 8 results, so A should still be in it; the test does not check that
    # this call is a hit.
    res_a3 = prod_1l.prepare(
        k_lin_h=k_lin,
        p_linear0=p_lin0,
        z=z_grid,
        growth=growth,
        counterterms={"c_s1_sq": 0.03},
        p_uv_zk=p_uv_zk,
    )
    np.testing.assert_array_equal(res_a3["p_eft"], res_a2["p_eft"])

    # c_s1_sq = 500: the counterterm -2 pi^2 c_s1_sq k^2 P_lin, k in h/Mpc,
    # is larger than P_lin above k = 0.01 h/Mpc. P_EFT turns negative, and
    # prepare must raise NonPositivePowerError.
    with pytest.raises(NonPositivePowerError):
        prod_1l.prepare(
            k_lin_h=k_lin,
            p_linear0=p_lin0,
            z=z_grid,
            growth=growth,
            counterterms={"c_s1_sq": 500.0},
            p_uv_zk=p_uv_zk,
        )


def test_eft_power_producer_2loop_spline_and_pca():
    """The two-loop producer in the mode "pca" gives positive spectra.

    Despite its name, the test runs the counterterm mode "pca" only; no
    test runs the mode "spline". The producer computes two loops with IR
    resummation, the fit of the background counterterms to P_UV
    (calibrate_background=True), and the UV completion above k_UV/D(z)
    with k_UV = 0.5 h/Mpc.

    It computes 16 wavenumbers from 5e-3 to 0.8 h/Mpc at 6 redshifts from 0
    to 3, with D(z) = 1/(1 + 0.55 z) and P_UV = D^2 P_lin (1 + 0.4 k^2), k
    in h/Mpc. device="auto" takes the GPU if cudeft.has_gpu() is True, and
    n_calls is 200,000.

    The mode "pca" (python/cudeft/theory/README.md, section Counterterm
    modes and parameter names). Each of the 5 two-loop counterterms is its
    background value plus a sum of 9 B-splines in redshift: smooth
    functions made of cubic pieces. A matrix U of 45 = 5 x 9 rows and a few
    columns gives the 45 coefficients of the B-splines, and one free
    amplitude multiplies each column.

    In the Roman example a principal component analysis (PCA) chooses the
    columns. Here U has 3 orthonormal columns from seeded random numbers,
    and the 3 amplitudes are 0. The deviation from the background is
    therefore 0: the test checks that the mode runs and gives positive
    spectra, not the values of the spectra or of the deviation.

    PowerSpectrumInterpolator. Built from the result in 1/Mpc and Mpc^3,
    with h = 0.662, it must return its table at the nodes within 1e-10
    relative, and finite positive values at k = 1e-4 and 20 1/Mpc. These
    lie outside the table and inside the limits of its continuation as a
    power law, extrap_kmin = 1e-5 and extrap_kmax = 50 1/Mpc.
    """
    # The linear spectrum at z = 0, D(z) on 6 redshifts from 0 to 3, the 16
    # wavenumbers [h/Mpc] of the results, and P_UV [6, 16].
    k_lin = np.geomspace(1.0e-4, 40.0, 256)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_grid = np.linspace(0.0, 3.0, 6)
    growth = 1.0 / (1.0 + 0.55 * z_grid)
    k_eval = np.geomspace(5.0e-3, 0.8, 16)
    p_lin_eval0 = np.exp(np.interp(np.log(k_eval), np.log(k_lin), np.log(p_lin0)))
    p_uv_zk = p_lin_eval0[None, :] * (growth[:, None] ** 2) * (1.0 + 0.4 * (k_eval[None, :] ** 2))

    # U [45, 3]: one row for each pair of a counterterm and a B-spline, and
    # 3 orthonormal columns. np.linalg.qr writes a matrix as Q R with
    # orthonormal columns in Q; the test keeps Q of seeded normal numbers.
    q_mat, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(45, 3)))
    prod_pca = EFTPowerProducer(
        k_eval_h=k_eval,
        loop_order=2,
        lambda_cutoff=10.0,
        use_ir_resummation=True,
        counterterm_mode="pca",
        n_spline=9,
        pca_basis=q_mat,
        calibrate_background=True,
        k_uv=0.5,
        epsrel=1.0e-2,
        epsabs=5.0e-3,
        n_calls=200_000,
        device="auto",
    )
    # The 3 amplitudes are 0. cosmo_ir gives Omega_m, Omega_b, h and n_s to
    # the smooth fit without BAO (eh_nowiggle) that the no-wiggle spectrum of
    # the IR resummation starts from.
    res0 = prod_pca.prepare(
        k_lin_h=k_lin,
        p_linear0=p_lin0,
        z=z_grid,
        growth=growth,
        counterterms=np.zeros(3, dtype=np.float64),
        p_uv_zk=p_uv_zk,
        cosmo_ir={"omegam": 0.329, "omegab": 0.0504, "h": 0.662, "ns": 0.959},
    )
    assert res0["p_eft"].shape == (z_grid.size, k_eval.size)
    assert np.all(res0["p_eft"] > 0.0)

    # The interpolator in the units of Cobaya: k [1/Mpc] = h k [h/Mpc] and
    # P [Mpc^3] = P [(Mpc/h)^3]/h^3. Beyond the table it continues ln P as a
    # straight line in ln k, down to extrap_kmin and up to extrap_kmax.
    # interp.P(z, k) of two arrays returns the grid [len(z), len(k)].
    h = 0.662
    interp = PowerSpectrumInterpolator(
        z=z_grid,
        k=k_eval * h,
        pk=res0["p_eft"] / (h ** 3),
        extrap_kmin=1.0e-5,
        extrap_kmax=50.0,
    )
    np.testing.assert_allclose(interp.P(z_grid, k_eval * h), res0["p_eft"] / (h ** 3), rtol=1.0e-10)
    ext = interp.P(z_grid, np.array([1.0e-4, 20.0]))
    assert ext.shape == (z_grid.size, 2) and np.all(np.isfinite(ext)) and np.all(ext > 0.0)


def test_cobaya_cudeft_pk_eft_power_and_baryon_suppression():
    """Cobaya runs cudeft_pk with CAMB, and a likelihood reads both products.

    get_model of Cobaya builds the blocks from the dictionary info: CAMB,
    which computes the linear spectrum and the nonlinear one of HMCode2020
    (halofit_version mead2020), cudeft_pk, and the likelihood _Consumer.
    model.loglike runs them at one point of the parameters: flat LambdaCDM
    with one massive neutrino of 0.06 eV.

    cudeft_pk runs one loop on the processor, with IR resummation, the fit
    of the background counterterm c_bg(z), and the UV completion with
    k_UV = 0.25 h/Mpc. The parameter cudeft_c_s1_sq = 0.005 is the constant
    deviation that the block adds to c_bg(z).

    _Consumer reads two products at 12 redshifts from 0 to 2 and 48
    wavenumbers from 1e-4 to 10 1/Mpc:
      - eft_matter_power, whose Pk_interpolator must give an array [12, 48]
        of finite positive values. The wavenumbers reach beyond the 24 of
        the block, 1e-3 to 5 h/Mpc, so there the interpolator continues the
        table as a power law;
      - baryon_suppression, the ratio S of the EFT spectrum to the nonlinear
        spectrum of CAMB: one array [48] for each requested redshift, which
        must be finite and positive. At z = 0 and k = 1e-4 1/Mpc it must be
        1 within 1e-3. This wavenumber lies below eval_kmin = 1e-3 h/Mpc,
        where the block sets S = 1 (_compute_baryon_suppression of
        cudeft_pk/cudeft_pk.py), so this check tests that rule.

    Cobaya catches most exceptions of a block or of a likelihood, such as a
    failed assert inside logp, and gives the point zero likelihood,
    ln L = -inf, unless the component sets stop_at_error: True. A few
    kinds, such as KeyError, TypeError and AttributeError, still stop the
    run (tests/README.md, section The tests of the theory blocks and of the
    Roman helpers, entry Errors inside Cobaya).

    The test therefore asserts at the end that the log-likelihood is
    finite. pytest skips the test without Cobaya or CAMB.
    """
    pytest.importorskip("cobaya")
    pytest.importorskip("camb")
    from cobaya.likelihood import Likelihood
    from cobaya.model import get_model
    from cudeft.theory.cudeft_pk import cudeft_pk

    z_req = np.linspace(0.0, 2.0, 12)  # redshifts of the checks
    k_req = np.geomspace(1.0e-4, 10.0, 48)  # wavenumbers of the checks [1/Mpc]

    class _Consumer(Likelihood):
        """A likelihood that checks the products of cudeft_pk, with ln L = 0.

        self.provider is the object of Cobaya that hands the results of all
        blocks to the others; get_result(name) returns one product.
        """

        def get_requirements(self):
            """Tell Cobaya the products that this likelihood needs.

            Returns:
              dictionary: eft_matter_power without options, and
              baryon_suppression at z_req and k_req [1/Mpc].
            """
            return {
                "eft_matter_power": None,
                "baryon_suppression": {"z": z_req, "k": k_req},
            }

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
              and gives the point zero likelihood (see the test).
            """
            eft = self.provider.get_result("eft_matter_power")
            supp = self.provider.get_result("baryon_suppression")
            pk_interp = eft["Pk_interpolator"]
            vals = pk_interp.P(z_req, k_req)
            assert vals.shape == (z_req.size, k_req.size)
            assert np.all(np.isfinite(vals)) and np.all(vals > 0.0)
            # supp has one entry for each requested redshift: S at k_req.
            for z_val in z_req:
                row = supp[float(z_val)]
                assert row.shape == (k_req.size,)
                assert np.all(np.isfinite(row)) and np.all(row > 0.0)
            # S at z = 0 and k = 1e-4 1/Mpc, below eval_kmin, where the
            # block sets S = 1.
            np.testing.assert_allclose(supp[float(z_req[0])][0], 1.0, atol=1.0e-3)
            return 0.0

    # The settings of Cobaya. "external" takes the class of a block itself.
    # cudeft_pk computes one loop on nz = 16 redshifts up to zmax = 2.5 and
    # eval_nk = 24 wavenumbers, from a table of power_nk = 256 rows of
    # P_lin(k, 0) (python/cudeft/theory/README.md, section Configuration
    # options of The matter power spectrum block, cudeft_pk). The parameters
    # are fixed values.
    info = {
        "theory": {
            "camb": {"extra_args": {"halofit_version": "mead2020", "num_massive_neutrinos": 1}},
            "cudeft_pk": {
                "external": cudeft_pk,
                "loop_order": 1,
                "counterterm_mode": "constant",
                "use_ir_resummation": True,
                "calibrate_background": True,
                "k_uv": 0.25,
                "zmax": 2.5,
                "nz": 16,
                "power_nk": 256,
                "eval_nk": 24,
                "epsrel": 1.0e-2,
                "epsabs": 1.0e-3,
                "device": "cpu",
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
            "cudeft_c_s1_sq": 0.005,
        },
    }
    # Every parameter is fixed, so the point is empty. model.loglike returns
    # a tuple: the sum of the log-likelihoods, here that of the one
    # likelihood, and the derived parameters. logp[0] is that sum.
    model = get_model(info)
    logp = model.loglike({})
    assert np.isfinite(logp[0])
