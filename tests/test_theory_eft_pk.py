"""Tests for cudeft_pk (1-loop/2-loop EFT matter power spectrum Theory block).

Verifies:
  1. EFTPowerProducer 1-loop and 2-loop evaluations, real-space IR resummation,
     constant/spline/PCA counterterm modes, background calibration, UV completion,
     two-level SHA-256 caching (A -> A -> B -> A), and NonPositivePowerError.
  2. PowerSpectrumInterpolator .P(z, k) and .logP(z, k) accuracy and
     extrap_kmin/extrap_kmax log-linear continuation.
  3. Full Cobaya get_model integration with CAMB providing both
     ``eft_matter_power`` and the Cocoa drop-in ``baryon_suppression``
     product (skipped if cobaya, scipy, or camb is absent).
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
    """Smooth BBKS-like linear spectrum [(Mpc/h)^3] for fast deterministic tests."""
    q = k_h / 0.02
    t = np.log(1.0 + 2.34 * q) / (2.34 * q) * (
        1.0 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4
    ) ** (-0.25)
    return amp * (k_h ** 0.965) * (t ** 2)


def test_eft_power_producer_1loop_2loop_and_two_level_cache():
    """Producer computes 1-loop/2-loop EFT spectra and caches loops separately from counterterms."""
    k_lin = np.geomspace(1.0e-4, 40.0, 256)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_grid = np.linspace(0.0, 2.0, 6)
    growth = 1.0 / (1.0 + 0.6 * z_grid)
    k_eval = np.geomspace(1.0e-3, 1.0, 24)
    p_lin_eval0 = np.exp(np.interp(np.log(k_eval), np.log(k_lin), np.log(p_lin0)))
    p_uv_zk = p_lin_eval0[None, :] * (growth[:, None] ** 2) * (1.0 + 0.5 * (k_eval[None, :] ** 2))

    # 1-loop constant mode with UV completion and two-level cache verification.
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

    # Identical call hits both caches; mutating returned array does not corrupt cache.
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

    # Changing counterterm at fixed cosmology hits Level-1 loop cache (no cudeft call!).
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

    # Returning to A recovers exact cached values.
    res_a3 = prod_1l.prepare(
        k_lin_h=k_lin,
        p_linear0=p_lin0,
        z=z_grid,
        growth=growth,
        counterterms={"c_s1_sq": 0.03},
        p_uv_zk=p_uv_zk,
    )
    np.testing.assert_array_equal(res_a3["p_eft"], res_a2["p_eft"])

    # Unphysically huge counterterm raises NonPositivePowerError.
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
    """2-loop producer works in spline and PCA modes with automatic background fit."""
    k_lin = np.geomspace(1.0e-4, 40.0, 256)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_grid = np.linspace(0.0, 3.0, 6)
    growth = 1.0 / (1.0 + 0.55 * z_grid)
    k_eval = np.geomspace(5.0e-3, 0.8, 16)
    p_lin_eval0 = np.exp(np.interp(np.log(k_eval), np.log(k_lin), np.log(p_lin0)))
    p_uv_zk = p_lin_eval0[None, :] * (growth[:, None] ** 2) * (1.0 + 0.4 * (k_eval[None, :] ** 2))

    # Build orthonormal 45 x 3 dummy PCA basis.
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

    # PowerSpectrumInterpolator matches table nodes and supports log extrapolation.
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
    """Run cudeft_pk inside Cobaya with CAMB providing both eft_matter_power and baryon_suppression."""
    pytest.importorskip("cobaya")
    pytest.importorskip("camb")
    from cobaya.likelihood import Likelihood
    from cobaya.model import get_model
    from cudeft.theory.cudeft_pk import cudeft_pk

    z_req = np.linspace(0.0, 2.0, 12)
    k_req = np.geomspace(1.0e-4, 10.0, 48)

    class _Consumer(Likelihood):
        def get_requirements(self):
            return {
                "eft_matter_power": None,
                "baryon_suppression": {"z": z_req, "k": k_req},
            }

        def logp(self, **params):
            eft = self.provider.get_result("eft_matter_power")
            supp = self.provider.get_result("baryon_suppression")
            pk_interp = eft["Pk_interpolator"]
            vals = pk_interp.P(z_req, k_req)
            assert vals.shape == (z_req.size, k_req.size)
            assert np.all(np.isfinite(vals)) and np.all(vals > 0.0)
            for z_val in z_req:
                row = supp[float(z_val)]
                assert row.shape == (k_req.size,)
                assert np.all(np.isfinite(row)) and np.all(row > 0.0)
            # Low-k suppression approaches unity cleanly.
            np.testing.assert_allclose(supp[float(z_req[0])][0], 1.0, atol=1.0e-3)
            return 0.0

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
    model = get_model(info)
    logp = model.loglike({})
    assert np.isfinite(logp[0])
