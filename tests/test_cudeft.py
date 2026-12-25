"""Checks of cudeft. Run them with python -m pytest from the root folder.

A check passes if its function returns, and fails at the first assert that is
false. The checks of the GPU are skipped if there is none.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

import cudeft

CUTOFF = 10.0  # largest loop momentum [h/Mpc]
K_MIN = 1.0e-4  # smallest loop momentum of the engine [h/Mpc]
REFERENCE = os.path.join(os.path.dirname(__file__), "data", "reference.txt")
needs_gpu = pytest.mark.skipif(not cudeft.has_gpu(), reason="no GPU")


def smooth_spectrum(nrows=512):
    # Linear spectrum without baryon oscillations: k^0.96 times the squared
    # transfer function of Bardeen, Bond, Kaiser and Szalay (1986).
    k = np.geomspace(1.0e-5, 1.0e2, nrows)
    q = k/0.20
    transfer = np.log(1.0 + 2.34*q)/(2.34*q)*(
        1.0 + 3.89*q + (16.1*q)**2 + (5.46*q)**3 + (6.71*q)**4)**(-0.25)
    return np.log(k), np.log(2.0e6*k**0.96*transfer**2)


LOG_K, LOG_P = smooth_spectrum()


def linear(k):
    return np.exp(np.interp(np.log(k), LOG_K, LOG_P))


def F2(a2, b2, ab):
    return 5.0/7.0 + 0.5*ab*(1.0/a2 + 1.0/b2) + 2.0/7.0*ab**2/(a2*b2)


def one_loop(k, power_of_F2):
    # The one-loop integrals with the formulas of a textbook, at one k. The
    # part of P22 with |k - q| > q counts twice. power_of_F2 = 2 gives
    # P22 + P13, and 1 the term quad.
    nodes, weights = np.polynomial.legendre.leggauss(300)
    x, wx = np.polynomial.legendre.leggauss(200)
    edges = np.log([K_MIN/k, 0.1, 0.5, 1.0, 2.0, CUTOFF/k])
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        r = np.exp(0.5*(high - low)*nodes + 0.5*(high + low))
        wr = 0.5*(high - low)*weights*r
        mu_max = np.minimum(1.0, 0.5/r)
        mu = 0.5*(mu_max + 1.0)[:, None]*(x + 1.0) - 1.0
        s2 = 1.0 + r[:, None]**2 - 2.0*r[:, None]*mu
        kernel = F2(r[:, None]**2, s2, r[:, None]*mu - r[:, None]**2)
        inner = np.sum(wx*0.5*(mu_max + 1.0)[:, None]*kernel**power_of_F2*linear(k*np.sqrt(s2)),
                       axis=1)
        total += np.sum(wr*r**2*linear(k*r)*2.0*2.0*inner)*k**3/(4.0*np.pi**2)
        if 2 == power_of_F2:
            log = 2.0*np.arctanh(np.minimum(r, 1.0/r))
            P13 = (12.0/r**2 - 158.0 + 100.0*r**2 - 42.0*r**4
                   + 3.0/r**3*(r**2 - 1.0)**3*(7.0*r**2 + 2.0)*log)
            total += np.sum(wr*linear(k*r)*P13)*k**3*linear(k)/(252.0*4.0*np.pi**2)
    return total


@pytest.mark.parametrize("k", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("term, power_of_F2", [("1", 2), ("quad", 1)])
def test_one_loop_against_the_textbook(term, power_of_F2, k):
    value = cudeft.p_mm(np.log([k]), LOG_P, LOG_K, CUTOFF, term, epsrel=1.0e-4, device="cpu")
    expected = one_loop(k, power_of_F2)
    scale = one_loop(k, 1)  # P22 + P13 is a small difference of large terms
    assert abs(value[0] - expected) < 2.0e-3*scale


def test_bispectrum_at_tree_level():
    k1 = 0.08
    k2 = 0.15
    angle = 1.8
    ab = k1*k2*np.cos(angle)
    k3 = np.sqrt(k1**2 + k2**2 + 2.0*ab)
    P1, P2, P3 = linear(k1), linear(k2), linear(k3)
    F12 = F2(k1**2, k2**2, ab)
    F13 = F2(k1**2, k3**2, -k1**2 - ab)
    F23 = F2(k2**2, k3**2, -k2**2 - ab)
    pairs = F12*P1*P2 + F13*P1*P3 + F23*P2*P3
    arguments = (np.log([k1]), np.log([k2]), [angle], LOG_P, LOG_K, CUTOFF)
    tree = cudeft.b_mmm(*arguments, "0")
    sound = cudeft.b_mmm(*arguments, "soundspeed")
    np.testing.assert_allclose(tree, 2.0*pairs, rtol=1.0e-4)
    np.testing.assert_allclose(sound, (k1**2 + k2**2 + k3**2)*pairs, rtol=1.0e-4)


def reference_cases():
    cases = {}
    for line in open(REFERENCE):
        if line.startswith("#"):
            continue
        name, term, a, b, c, value, epsrel = line.split()
        cases.setdefault((name, term), []).append((a, b, c, float(value), float(epsrel)))
    return cases


def assert_reference(name, term, rows, epsrel, device):
    if "p_mm" == name:
        k = np.log([float(row[0]) for row in rows])
        value = cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, term, epsrel=epsrel, device=device)
    else:
        logk1 = np.log([float(row[0]) for row in rows])
        logk2 = np.log([float(row[1]) for row in rows])
        angle = [float(row[2]) for row in rows]
        value = cudeft.b_mmm(logk1, logk2, angle, LOG_P, LOG_K, CUTOFF, term,
                             epsrel=epsrel, device=device)
    expected = np.array([row[3] for row in rows])
    allowed = 5.0*(epsrel + rows[0][4])*np.abs(expected) if rows[0][4] > 0.0 else 1.0e-9*np.abs(expected)
    assert np.all(np.abs(value - expected) <= allowed), (value, expected)


@pytest.mark.parametrize("case", list(reference_cases()), ids="-".join)
def test_reference_values(case):
    assert_reference(*case, reference_cases()[case], 2.0e-3, "cpu")


@needs_gpu
@pytest.mark.parametrize("case", [("p_mm", "1"), ("p_mm", "quad"), ("p_mm", "2"), ("b_mmm", "1")],
                         ids="-".join)
def test_reference_values_on_the_gpu(case):
    assert_reference(*case, reference_cases()[case], 2.0e-3, "gpu")


# One program for several processes: it saves two integrals, A, a request with
# other sizes, and A again, and exits while it still holds the results.
PROGRAM = """
import sys
import numpy as np
import cudeft
from test_cudeft import CUTOFF, LOG_K, LOG_P, smooth_spectrum
k = np.log(np.geomspace(0.02, 0.4, 31))
angle = [2.0, 1.8]
def two():
    return [cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, "2", epsrel=5.0e-2, device="cpu"),
            cudeft.b_mmm(np.log([0.08, 0.12]), np.log([0.08, 0.15]), angle, LOG_P, LOG_K,
                         CUTOFF, "1", epsrel=1.0e-2, device="cpu")]
first = two()
small_k, small_P = smooth_spectrum(64)
other = cudeft.p_mm(k[:3], small_P, small_k, 5.0, "1", device="cpu")
again = two()
np.savez(sys.argv[1], first_0=first[0], first_1=first[1], again_0=again[0], again_1=again[1])
"""


def run_program(path, threads):
    environment = dict(os.environ, OMP_NUM_THREADS=str(threads),
                       PYTHONPATH=os.path.dirname(__file__))
    process = subprocess.run([sys.executable, "-c", PROGRAM, path], env=environment,
                             capture_output=True, text=True)
    assert 0 == process.returncode, process.stderr
    return np.load(path)


def test_threads_and_repeated_calls(tmp_path):
    runs = [run_program(str(tmp_path/f"{threads}.npz"), threads) for threads in (1, 3, 8)]
    for run in runs:
        for name in ("0", "1"):
            assert np.array_equal(run["first_" + name], run["again_" + name])
            assert np.array_equal(run["first_" + name], runs[0]["first_" + name])


def test_order_and_types_of_the_inputs():
    k = [0.3, 0.02, 0.1, 0.05]
    value = cudeft.p_mm(np.log(k), LOG_P, LOG_K, CUTOFF, "quad", device="cpu")
    order = np.argsort(k)
    sorted_value = cudeft.p_mm(list(np.log(k)[order]), list(LOG_P), LOG_K.astype(np.float64),
                               CUTOFF, "quad", device="cpu")
    assert np.array_equal(value[order], sorted_value)
    assert value.flags.owndata
    assert 0 == cudeft.p_mm([], LOG_P, LOG_K, CUTOFF, "quad", device="cpu").size


@pytest.mark.parametrize("changes, message", [
    ({"term": "3"}, "unknown p_mm term"),
    ({"log_plin": LOG_P[:50]}, "equal length"),
    ({"logk_eval": [[0.1]]}, "1D"),
    ({"device": "tpu"}, "is not 'auto', 'cpu' or 'gpu'"),
    ({"lambda_": 1.0e-6}, "lambda"),
    ({"epsrel": 0.0, "epsabs": 0.0}, "both 0"),
    ({"n_calls": 0}, "n_calls"),
])
def test_wrong_arguments(changes, message, capfd):
    arguments = dict(logk_eval=[-2.0], log_plin=LOG_P, log_klin=LOG_K, lambda_=CUTOFF,
                     term="1", device="cpu")
    arguments.update(changes)
    with pytest.raises(ValueError) as error:
        cudeft.p_mm(**arguments)
    assert message in str(error.value) + capfd.readouterr().err
