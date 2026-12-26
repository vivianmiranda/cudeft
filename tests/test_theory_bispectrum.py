"""Tests for cudeft_bispectrum (tree-level matter bispectrum Theory block).

Verifies:
  1. TreeBispectrumProducer exact agreement with cudeft.b_mmm(..., term="0")
     on physical triangles and smooth cancellation-free behavior down to
     u = exp(-24) and r = exp(-18).
  2. Factorized vs evolving growth consistency and SHA-256 A->A->B->A caching.
  3. Full Cobaya get_model integration with CAMB providing
     ``matter_bispectrum`` and ``matter_bispectrum_background`` (skipped when
     cobaya or camb is absent).
  4. Direct native handoff into ``cosmolike_core.raw.threepcf.PhysicsModel``
     when cosmolike-core is installed.
"""

from __future__ import annotations

import numpy as np
import pytest

import cudeft
from cudeft.theory.cudeft_bispectrum import TreeBispectrumProducer


def _toy_linear_spectrum(k_h: np.ndarray, amp: float = 2.0e4) -> np.ndarray:
    """Smooth BBKS-like linear matter power spectrum [(Mpc/h)^3] for tests."""
    q = k_h / 0.02
    t = np.log(1.0 + 2.34 * q) / (2.34 * q) * (
        1.0 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4
    ) ** (-0.25)
    return amp * (k_h ** 0.965) * (t ** 2)


def test_tree_bispectrum_matches_cudeft_and_caches():
    """Producer matches cudeft.b_mmm term='0' and obeys A->A->B->A cache semantics."""
    k_lin = np.geomspace(1.0e-5, 1.0e3, 256)
    p_lin0 = _toy_linear_spectrum(k_lin)
    z_bg = np.linspace(0.0, 2.0, 25)
    growth = 1.0 / (1.0 + 0.6 * z_bg)
    omega_m = 0.3 * ((1.0 + z_bg) ** 3) / (0.3 * ((1.0 + z_bg) ** 3) + 0.7)

    z_out = np.linspace(0.0, 2.0, 6)
    logk_out = np.linspace(-18.0, 12.0, 32)
    logu_out = np.linspace(-24.0, 0.0, 25)
    v_out = np.linspace(0.0, 1.0, 9)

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

    # Cross-check physical triangles directly against cudeft.b_mmm(..., term="0").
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

    # Check exact D(z)^4 growth scaling in factorized mode (interpolated in ln D).
    log_d_out = np.interp(z_out, z_bg, np.log(growth))
    for iz in range(1, z_out.size):
        np.testing.assert_allclose(
            log_b_4d[iz] - log_b_4d[0], 4.0 * log_d_out[iz], rtol=0.0, atol=1.0e-12,
        )

    # Cache hit A -> A, miss on B, recompute on A matches bit-for-bit.
    res_a2 = producer.prepare(tables=tables_a, native_input_hash=True)
    assert res_a2 is res_a1

    tables_b = dict(tables_a, p_linear0=1.25 * p_lin0)
    res_b = producer.prepare(tables=tables_b, native_input_hash=True)
    assert res_b is not res_a1
    np.testing.assert_allclose(
        res_b["native"]["log_bispectrum"] - log_b,
        2.0 * np.log(1.25),
        rtol=0.0,
        atol=1.0e-11,
    )

    res_a3 = producer.prepare(tables=tables_a, native_input_hash=True)
    np.testing.assert_array_equal(res_a3["native"]["log_bispectrum"], log_b)


def test_tree_bispectrum_evolving_matches_factorized():
    """Evolving growth_mode matches factorized mode when P_lin(z, k) = D(z)^2 P_lin(0, k)."""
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
    """Run cudeft_bispectrum inside Cobaya with CAMB and verify matter_bispectrum."""
    cobaya = pytest.importorskip("cobaya")
    pytest.importorskip("camb")
    from cobaya.likelihood import Likelihood
    from cobaya.model import get_model
    from cudeft.theory.cudeft_bispectrum import cudeft_bispectrum

    class _Consumer(Likelihood):
        def get_requirements(self):
            return {"matter_bispectrum": None, "matter_bispectrum_background": None}

        def logp(self, **params):
            mb = self.provider.get_result("matter_bispectrum")
            bg = self.provider.get_result("matter_bispectrum_background")
            assert "native" in mb and "log_bispectrum" in mb["native"]
            assert np.all(np.isfinite(mb["native"]["log_bispectrum"]))
            assert np.all(np.isfinite(bg["omega_m_z"]))
            return 0.0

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
    model = get_model(info)
    logp = model.loglike({})
    assert np.isfinite(logp[0])

    # Optional: verify the produced native table constructs a live CosmoLike 3PCF PhysicsModel.
    try:
        import cosmolike_core as cl
    except ImportError:
        return
    mb = model.provider.get_result("matter_bispectrum")
    bg = model.provider.get_result("matter_bispectrum_background")
    native = mb["native"]
    assert {"z", "logk", "logu", "v", "log_bispectrum", "boost", "clamp"} <= set(native)
    h = 67.4 / 100.0
    z_bg = np.asarray(bg["z"], dtype=np.float64)
    om0 = float(bg["omega_m_z"][0])
    ez = np.sqrt(om0 * ((1.0 + z_bg) ** 3) + (1.0 - om0))
    dz_dchi = ez / 2997.92458
    chi_h = np.zeros_like(z_bg)
    chi_h[1:] = np.cumsum(0.5 * (1.0 / dz_dchi[:-1] + 1.0 / dz_dchi[1:]) * np.diff(z_bg))
    k_h = np.geomspace(1.0e-4, 5.0, 64)
    pk_lin_interp = model.provider.get_Pk_interpolator(("delta_tot", "delta_tot"), nonlinear=False)
    p_lin0 = pk_lin_interp.P(0.0, k_h * h) * (h ** 3)
    p_lin_zk = pk_lin_interp.P(z_bg, k_h * h) * (h ** 3)
    p_lin_k0 = pk_lin_interp.P(z_bg, np.array([0.05 * h]))[:, 0] * (h ** 3)
    growth_z = np.sqrt(p_lin_k0 / p_lin_k0[0])
    sources = ((z_bg ** 2) * np.exp(-0.5 * ((z_bg - 0.8) / 0.25) ** 2))[None, :]
    norm = float(0.5 * np.sum((sources[0, :-1] + sources[0, 1:]) * np.diff(z_bg)))
    sources = sources / norm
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
    sides = np.array([[0.10, 0.10, 0.10], [0.05, 0.12, 0.15]], dtype=np.float64)
    b_eval = phys.matter_notebook(
        sides=sides,
        redshifts=np.array([0.0, 0.5], dtype=np.float64),
        component=0,
    )
    assert (2,) == b_eval.shape
    assert np.all(np.isfinite(b_eval)) and np.all(b_eval > 0.0)
