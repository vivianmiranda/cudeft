import numpy as np
import pytest
import cudeft
import pycudeft


def _make_powerlaw(size=100):
    step = (np.log(1e4) - np.log(1e-5)) / size
    lk = np.log(1e-5) + np.arange(size, dtype=np.float64) * step
    lp = -2.2 * lk
    return lk, lp


def _make_smooth_cdm(size=512):
    # Smooth BBKS-like LCDM spectrum (zero external data file dependency)
    k = np.geomspace(1e-5, 1e2, size)
    q = k / (0.20)
    T = np.log(1.0 + 2.34 * q) / (2.34 * q) * (
        1.0 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4
    ) ** (-0.25)
    P = 2.0e6 * (k ** 0.96) * (T ** 2)
    return np.log(k), np.log(P)


def test_import_and_compat_alias():
    assert pycudeft.p_mm is cudeft.p_mm
    assert pycudeft.b_mmm is cudeft.b_mmm
    assert isinstance(cudeft.has_gpu(), bool)


def test_pmm_cpu_powerlaw():
    lk, lp = _make_powerlaw()
    ke = np.log(np.array([0.01, 0.1, 1.0, 10.0]))
    r1 = cudeft.p_mm(ke, len(ke), lp, lk, len(lk), 50.0, "1", epsrel=1e-3, device="cpu")
    rq = cudeft.p_mm(ke, len(ke), lp, lk, len(lk), 50.0, "quad", epsrel=1e-3, device="cpu")
    assert r1.shape == (4,) and np.all(np.isfinite(r1))
    assert rq.shape == (4,) and np.all(np.isfinite(rq))
    assert r1[0] > 0.0 and rq[0] > 0.0


def test_pmm_2loop_and_bispectrum_cpu():
    lk, lp = _make_smooth_cdm()
    ke = np.log(np.array([0.05, 0.10, 0.20]))
    r2 = cudeft.p_mm(ke, len(ke), lp, lk, len(lk), 10.0, "2", epsrel=5e-3, device="cpu")
    assert r2.shape == (3,) and np.all(np.isfinite(r2))

    k1 = np.log(np.array([0.08, 0.12]))
    k2 = np.log(np.array([0.08, 0.15]))
    th = np.array([2.0 * np.pi / 3.0, 1.8])
    for term in ["0", "soundspeed", "quad1", "quad2", "quad3"]:
        bt = cudeft.b_mmm(k1, k2, th, 2, lp, lk, len(lk), 10.0, term, device="cpu")
        assert bt.shape == (2,) and np.all(np.isfinite(bt))

    b1 = cudeft.b_mmm(k1, k2, th, 2, lp, lk, len(lk), 10.0, "1", epsrel=5e-3, device="cpu")
    assert b1.shape == (2,) and np.all(np.isfinite(b1))


@pytest.mark.skipif(not cudeft.has_gpu(), reason="CUDA GPU not enabled/available")
def test_cpu_vs_gpu_agreement():
    lk, lp = _make_smooth_cdm()
    ke = np.log(np.array([0.05, 0.10, 0.20]))
    for term in ["1", "quad", "2"]:
        rc = cudeft.p_mm(ke, len(ke), lp, lk, len(lk), 10.0, term, epsrel=2e-3, device="cpu")
        rg = cudeft.p_mm(ke, len(ke), lp, lk, len(lk), 10.0, term, epsrel=2e-3, device="gpu")
        rel = np.max(np.abs(rc - rg) / np.maximum(np.abs(rc), 1e-30))
        assert rel < 1e-2, f"term={term}: CPU vs GPU max_rel={rel:.3e}"

    k1 = np.log(np.array([0.08, 0.12]))
    k2 = np.log(np.array([0.08, 0.15]))
    th = np.array([2.0 * np.pi / 3.0, 1.8])
    bc = cudeft.b_mmm(k1, k2, th, 2, lp, lk, len(lk), 10.0, "1", epsrel=2e-3, device="cpu")
    bg = cudeft.b_mmm(k1, k2, th, 2, lp, lk, len(lk), 10.0, "1", epsrel=2e-3, device="gpu")
    rel = np.max(np.abs(bc - bg) / np.maximum(np.abs(bc), 1e-30))
    assert rel < 1e-2, f"bispec 1-loop CPU vs GPU max_rel={rel:.3e}"
