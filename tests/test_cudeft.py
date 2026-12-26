"""Checks of the installed package cudeft.

Install the package with the test tools, and run the checks from the root of
the repository:

    python -m pip install ".[test]"
    python -m pytest

pytest finds every function whose name starts with test_ and runs it. A check
passes if its function returns, and fails at the first assert that is false.
tests/README.md explains every check, its tolerance and its data.

How to read this file
---------------------
The checks are grouped by the property that they protect:

  Known values     one loop against a quadrature of the formulas of the
                   review arXiv:astro-ph/0112551 (one_loop), the tree-level
                   bispectrum against F_2, and every term against the values
                   of tests/data/reference.txt.
  Digit by digit   results that must agree in every bit: different numbers of
                   threads, repeated calls, and the order and the types of
                   the inputs.
  Arguments        a wrong argument gives a ValueError that names it, and a
                   missing n_calls takes the default of its term.
  GPU              the GPU against the reference values. These checks run
                   only if cudeft.has_gpu() is True, and pytest skips them
                   otherwise.

The calculation averages over samples of the loop momenta, so a loop integral
has a statistical error, which the requested relative error epsrel bounds.
Two kinds of comparison follow from this:

  - A loop integral and an independent value agree only within the errors.
    These checks allow a few requested errors (assert_reference), or a
    fraction of the size of the integral (test_one_loop_against_the_textbook).
  - Two calculations with the same samples must give the same bits. The
    samples of cudeft come from fixed seeds, so every run on the processor
    computes the same numbers, and a check that passes once passes always
    on the same installation.

The linear spectrum of all checks is smooth_spectrum(): a formula, not a
file, evaluated on 512 rows evenly spaced in ln k.
"""
import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

import cudeft

CUTOFF = 10.0  # largest loop momentum [h/Mpc]
K_MIN = 1.0e-4  # smallest loop momentum of the engine [h/Mpc]
# The reference values: one row for each integral (tests/README.md, section
# The reference values reference.txt).
REFERENCE = os.path.join(os.path.dirname(__file__), "data", "reference.txt")
FIXED_SAMPLES = os.path.join(os.path.dirname(__file__), "data", "fixed_samples.txt")
# The test of the default accuracy (README.md, section How the default accuracy
# was chosen).
CANDIDATES = os.path.join(os.path.dirname(__file__), "settings", "candidates.txt")
K_ZERO = 0.5672  # a zero of the two-loop term of smooth_spectrum() [h/Mpc]
# A mark for the checks of the GPU: pytest skips them, with the reason
# "no GPU", if the package has no GPU code or CUDA finds no GPU.
needs_gpu = pytest.mark.skipif(not cudeft.has_gpu(), reason="no GPU")


def smooth_spectrum(nrows=512):
    """A linear spectrum without baryon oscillations, as ln k and ln P.

    P(k) = A k^0.96 T(k)^2 with the fitting formula of the transfer function
    T of ApJ 304, 15, its variable q = k/(Gamma h/Mpc) with the shape
    parameter Gamma = 0.2, and A = 2e6. The spectrum is smooth, so the
    quadrature of one_loop converges fast. The rows run from 1e-5 to
    100 h/Mpc, beyond every momentum of the checks, evenly spaced in ln k.

    Arguments:
      nrows = number of rows (default 512).

    Returns:
      tuple (ln k, ln P) of two arrays [nrows], k in h/Mpc and P in
      (Mpc/h)^3.
    """
    k = np.geomspace(1.0e-5, 1.0e2, nrows)
    q = k/0.20
    transfer = np.log(1.0 + 2.34*q)/(2.34*q)*(
        1.0 + 3.89*q + (16.1*q)**2 + (5.46*q)**3 + (6.71*q)**4)**(-0.25)
    return np.log(k), np.log(2.0e6*k**0.96*transfer**2)


# The table of every check, read by p_mm and b_mmm.
LOG_K, LOG_P = smooth_spectrum()


def linear(k):
    """The linear spectrum at k with the rule of cudeft.

    np.interp draws straight lines of ln P against ln k between the rows,
    the interpolation of the package, so this function and the package see
    the same P(k) inside the table.

    Arguments:
      k = wavenumbers [h/Mpc], a number or an array.

    Returns:
      P(k) [(Mpc/h)^3], of the shape of k.
    """
    return np.exp(np.interp(np.log(k), LOG_K, LOG_P))


def F2(a2, b2, ab):
    """The kernel F_2(a, b) of perturbation theory.

    F_2(a, b) = 5/7 + (a.b/2) (1/a^2 + 1/b^2) + (2/7) (a.b)^2/(a^2 b^2).

    Arguments:
      a2, b2 = the squared lengths a^2 and b^2 of the two momenta.
      ab     = their dot product a.b.

    Returns:
      F_2, of the shape of the arguments.
    """
    return 5.0/7.0 + 0.5*ab*(1.0/a2 + 1.0/b2) + 2.0/7.0*ab**2/(a2*b2)


def one_loop(k, power_of_F2, cutoff=CUTOFF):
    """The one-loop integrals at one k, by Gauss-Legendre quadrature.

    The formulas of the review arXiv:astro-ph/0112551, independent of the
    method of the package:
      - power_of_F2 = 2: P22 + P13, the term "1" of p_mm;
      - power_of_F2 = 1: the term "quad", 2 int_q F_2(q, k - q) P P.

    The variables are r = q/k and mu, the cosine of the angle between q and
    k. The angle around k gives 2 pi, so d^3q/(2 pi)^3 becomes
    k^3 r^2 dr dmu/(4 pi^2). The integrand of P22 does not change under
    q <-> k - q, so the region |k - q| > q counts twice. There
    1 - 2 r mu > 0, and mu runs from -1 to mu_max = min(1, 1/(2r)). The
    factor 2.0*2.0 below is the 2 of P22 times this doubling.

    P13 uses the closed form of its angular integral (the review
    arXiv:astro-ph/0112551), where 2 artanh(min(r, 1/r)) is
    ln|(1 + r)/(1 - r)|.

    Quadrature. leggauss(n) returns n nodes in [-1, 1] and their weights. The
    integral over ln r runs from ln(K_MIN/k) to ln(cutoff/k), the momenta of
    the package, in five pieces split at r = 0.1, 0.5, 1 and 2, with 300 nodes
    each. The splits put the kinks of the integrand at the ends of the
    pieces: mu_max bends at r = 1/2, and the kernel of P13 has a logarithm at
    r = 1. dr = r d(ln r) gives the factor r in wr. mu has 200 nodes.

    Arguments:
      k           = the wavenumber [h/Mpc]. The splits above must lie
                    inside the range of ln r: K_MIN/k < 0.1 and cutoff/k > 2,
                    so 1e-3 < k < cutoff/2. The checks call it at 0.05, 0.1
                    and 0.2.
      power_of_F2 = 2 for P22 + P13, 1 for quad.
      cutoff      = the largest loop momentum [h/Mpc].

    Returns:
      the integral [(Mpc/h)^3].
    """
    nodes, weights = np.polynomial.legendre.leggauss(300)
    x, wx = np.polynomial.legendre.leggauss(200)
    edges = np.log([K_MIN/k, 0.1, 0.5, 1.0, 2.0, cutoff/k])
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        # The nodes of one piece in r, and their weights in dr.
        r = np.exp(0.5*(high - low)*nodes + 0.5*(high + low))
        wr = 0.5*(high - low)*weights*r
        # mu from -1 to mu_max, one row for each r: [300, 200]. s2 is
        # |k - q|^2/k^2, and q.(k - q)/k^2 = r mu - r^2.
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


# ---------------------------------------------------------------------------
# Known values
# ---------------------------------------------------------------------------

# Two parametrize lines: pytest runs every combination, 3 wavenumbers times
# 2 terms, 6 cases.
@pytest.mark.parametrize("k", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("term, power_of_F2", [("1", 2), ("quad", 1)])
def test_one_loop_against_the_textbook(term, power_of_F2, k):
    """p_mm at one loop agrees with the quadrature of one_loop.

    p_mm asks for the relative error 1e-4. The tolerance is 2e-3 of quad,
    which has the size of P22, for both terms. P22 + P13 is a small
    difference of large terms (at k = 0.1 h/Mpc it is about 4% of quad).
    one_loop computes P22 and P13 separately, so the error of its
    quadrature follows their size, and a tolerance relative to the sum
    would be smaller than that error. A wrong factor or kernel moves the
    result by much more.
    """
    value = cudeft.p_mm(np.log([k]), LOG_P, LOG_K, CUTOFF, term, epsrel=1.0e-4, epsabs=0.0,
                        device="cpu")
    expected = one_loop(k, power_of_F2)
    scale = one_loop(k, 1)  # P22 + P13 is a small difference of large terms
    assert abs(value[0] - expected) < 2.0e-3*scale


def test_cutoff_against_the_textbook():
    """p_mm uses the cutoff of the request.

    The other tests of values have the cutoff 10 h/Mpc. With 1 h/Mpc, the
    term "1" at k = 0.1 h/Mpc changes by 4% of quad, because P13 has no
    momenta between 1 and 10 h/Mpc. The tolerance is 2e-3 of quad, as in
    test_one_loop_against_the_textbook.
    """
    k = 0.1
    value = cudeft.p_mm(np.log([k]), LOG_P, LOG_K, 1.0, "1", epsrel=1.0e-3, epsabs=0.0,
                        device="cpu")
    assert abs(value[0] - one_loop(k, 2, cutoff=1.0)) < 2.0e-3*one_loop(k, 1, cutoff=1.0)


def test_bispectrum_at_tree_level():
    """The terms "0" and "soundspeed" of b_mmm agree with F_2.

    The triangle of k1 = 0.08 and k2 = 0.15 h/Mpc at the angle 1.8 rad has
    k3 = |k1 + k2| = 0.153 h/Mpc. pairs is F_2(k1, k2) P1 P2 + 2 perms, with
    the dot products k1.k3 = -k1^2 - k1.k2 and k2.k3 = -k2^2 - k1.k2. The
    tree level is 2 pairs, and soundspeed is (k1^2 + k2^2 + k3^2) pairs.

    Both sides use the same P(k), so only rounding differs. The relative
    tolerance 1e-4 is far above the rounding: the check tests the formula,
    the factor 2 and the triangle, not the last digits.
    """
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


def reference_cases(path=REFERENCE):
    """Read a file of tests/data, grouped by function and term.

    A line that starts with # is a comment. Every other line has 7 columns:
    the function, the term, three columns of the wavenumbers and the angle,
    the value, and a number that says how it was computed: the requested
    relative error in reference.txt, n_calls in fixed_samples.txt.

    Arguments:
      path = the file, reference.txt by default.

    Returns:
      dictionary: (function, term) -> list of rows (a, b, c, value, epsrel),
      with n_calls in place of epsrel for fixed_samples.txt. a, b and c stay
      text, "-" for an unused column; value and the last number are floats.
    """
    cases = {}
    for line in open(path):
        if line.startswith("#"):
            continue
        name, term, a, b, c, value, epsrel = line.split()
        # setdefault creates the list of a new case and appends to it.
        cases.setdefault((name, term), []).append((a, b, c, float(value), float(epsrel)))
    return cases


def assert_reference(name, term, rows, epsrel, device):
    """Compute the rows of one case in one call and compare them.

    The tolerance of an integral (reference epsrel above 0) is
    5 (epsrel + epsrel_ref) |expected|. When both calculations reach their
    allowed errors, the sum of the two bounds the standard error of the
    difference, so 5 of these sums leave a wide margin. A term without an
    integral (epsrel_ref 0) must agree within 1e-9 of its value, rounding
    only.

    Arguments:
      name   = "p_mm" or "b_mmm".
      term   = the term, such as "1" or "quad1".
      rows   = the rows of the case, from reference_cases.
      epsrel = the relative error that the check requests.
      device = "cpu" or "gpu".

    Returns:
      None.

    Raises:
      AssertionError with the computed and the expected values.
    """
    if "p_mm" == name:
        k = np.log([float(row[0]) for row in rows])
        value = cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, term, epsrel=epsrel, epsabs=0.0,
                            device=device)
    else:
        logk1 = np.log([float(row[0]) for row in rows])
        logk2 = np.log([float(row[1]) for row in rows])
        angle = [float(row[2]) for row in rows]
        value = cudeft.b_mmm(logk1, logk2, angle, LOG_P, LOG_K, CUTOFF, term,
                             epsrel=epsrel, epsabs=0.0, device=device)
    expected = np.array([row[3] for row in rows])
    allowed = 5.0*(epsrel + rows[0][4])*np.abs(expected) if rows[0][4] > 0.0 else 1.0e-9*np.abs(expected)
    assert np.all(np.abs(value - expected) <= allowed), (value, expected)


# One case for each (function, term) of reference.txt: 9 cases. ids="-".join
# names a case by its key, such as p_mm-quad.
@pytest.mark.parametrize("case", list(reference_cases()), ids="-".join)
def test_reference_values(case):
    """The processor reproduces every row of reference.txt.

    The check requests the relative error 2e-3. The reference values were
    computed with requested errors 10 to 200 times smaller (their column
    epsrel).
    """
    assert_reference(*case, reference_cases()[case], 2.0e-3, "cpu")


@pytest.mark.parametrize("case", list(reference_cases(FIXED_SAMPLES)), ids="-".join)
def test_values_at_a_fixed_number_of_samples(case):
    """The same samples give the values of fixed_samples.txt, up to rounding.

    No integral reaches the relative error 1e-12, so every call runs to its
    largest number of samples, which n_calls sets. The samples are then
    fixed, and their statistical error is the same in both values. A
    difference is a change of the samples or of the arithmetic, even if it
    is far smaller than the errors that the other tests allow.

    The limit is 1e-9 of the value, and 1e-6 for two loops, whose kernels
    lose more digits. The two-loop rows form two buckets:
      - the five k up to 0.03 h/Mpc have a cutoff above 250 k, where every
        sample is computed in 64 bits;
      - the nine k from 0.05 h/Mpc use the mixed sum of 32 and 64 bits. Its
        values depend on the rounding of the 32-bit numbers, so their limit
        is 1e-5.
    Five k fill one vector of four 64-bit numbers, and nine k one vector of
    eight 32-bit numbers. One k is left in each bucket, so the rows test both
    loops over the wavenumbers, add_block and add_last.

    The n_calls of the other rows are no multiple of 16. The 4 n_calls points
    of a replicate then do not divide into 16 parts of whole vectors, so the
    last vector of some blocks is not full.
    """
    name, term = case
    rows = reference_cases(FIXED_SAMPLES)[case]
    options = {"epsrel": 1.0e-12, "epsabs": 0.0, "n_calls": int(rows[0][4]), "device": "cpu"}
    logk = np.log([float(row[0]) for row in rows])
    if "p_mm" == name:
        value = cudeft.p_mm(logk, LOG_P, LOG_K, CUTOFF, term, **options)
    else:
        logk2 = np.log([float(row[1]) for row in rows])
        angle = [float(row[2]) for row in rows]
        value = cudeft.b_mmm(logk, logk2, angle, LOG_P, LOG_K, CUTOFF, term, **options)
    expected = np.array([row[3] for row in rows])
    limit = np.full(len(rows), 1.0e-9)
    if "2" == term:
        limit = np.where(CUTOFF > 250.0*np.exp(logk), 1.0e-6, 1.0e-5)
    assert np.all(np.abs(value/expected - 1.0) <= limit), (value, expected)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

@needs_gpu
@pytest.mark.parametrize("case", [("p_mm", "1"), ("p_mm", "quad"), ("p_mm", "2"), ("b_mmm", "1")],
                         ids="-".join)
def test_reference_values_on_the_gpu(case):
    """The GPU reproduces the rows of the four integrals of reference.txt.

    The same tolerance as test_reference_values. The other terms of b_mmm
    have no integral and always run on the processor.
    """
    assert_reference(*case, reference_cases()[case], 2.0e-3, "gpu")


# ---------------------------------------------------------------------------
# Digit by digit
# ---------------------------------------------------------------------------

# One program for several processes. The program computes A (two
# integrals), then a request with other sizes, then A again, and saves both
# copies of A. It exits while it still holds the results, which tests the
# exit of Python (source/loops_wrapper.hpp).
#
# A is a two-loop p_mm at 31 wavenumbers from 0.02 to 0.4 h/Mpc, three
# buckets of 14, 14 and 3 wavenumbers, and a one-loop b_mmm of two
# triangles. The request in between has a table of 64 rows, 3 wavenumbers
# and the cutoff 5 h/Mpc: memory or a value kept from it would change the
# second A. The program imports this
# file as a module (PYTHONPATH in run_program) for the table and the
# cutoff. A crash at the exit of Python gives a return code other than 0,
# which run_program reports.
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
    """Run PROGRAM in a new Python process with a number of threads.

    OpenMP reads OMP_NUM_THREADS once in a process, at the latest when it
    first starts its threads, so each number of threads needs a new process.
    PYTHONPATH lets the program import this file. subprocess.run waits for
    the process and collects its stderr.

    Arguments:
      path    = the file of the results, an .npz file in a temporary folder.
      threads = the number of OpenMP threads.

    Returns:
      the arrays of the file: first_0, first_1, again_0 and again_1.

    Raises:
      AssertionError with the stderr of the process if it fails.
    """
    environment = dict(os.environ, OMP_NUM_THREADS=str(threads),
                       PYTHONPATH=os.path.dirname(__file__))
    process = subprocess.run([sys.executable, "-c", PROGRAM, path], env=environment,
                             capture_output=True, text=True)
    assert 0 == process.returncode, process.stderr
    return np.load(path)


def test_threads_and_repeated_calls(tmp_path):
    """1, 3 and 8 threads and repeated calls give the same bits.

    The processor divides the samples of each replicate into a fixed number
    of parts and adds the parts in a fixed order (source/README.md, section
    How the bits stay reproducible). In every run, A after the other request
    must equal the first A, and every run must equal the run on one thread.
    np.array_equal compares every element exactly. tmp_path is a temporary
    folder that pytest fills in.
    """
    runs = [run_program(str(tmp_path/f"{threads}.npz"), threads) for threads in (1, 3, 8)]
    for run in runs:
        for name in ("0", "1"):
            assert np.array_equal(run["first_" + name], run["again_" + name])
            assert np.array_equal(run["first_" + name], runs[0]["first_" + name])


def test_order_and_types_of_the_inputs():
    """The order of the wavenumbers and the types of the inputs change no bit.

    p_mm sorts the wavenumbers into buckets itself, so the same wavenumbers
    in another order meet the same samples. Lists and arrays become the same
    float64 copies (_as_1d_f64). The result must own its memory: it is a
    copy, not an array of the compiled module. An empty logk_eval gives an
    empty result.
    """
    k = [0.3, 0.02, 0.1, 0.05]
    value = cudeft.p_mm(np.log(k), LOG_P, LOG_K, CUTOFF, "quad", device="cpu")
    order = np.argsort(k)
    sorted_value = cudeft.p_mm(list(np.log(k)[order]), list(LOG_P), LOG_K.astype(np.float64),
                               CUTOFF, "quad", device="cpu")
    assert np.array_equal(value[order], sorted_value)
    assert value.flags.owndata
    assert 0 == cudeft.p_mm([], LOG_P, LOG_K, CUTOFF, "quad", device="cpu").size


def test_more_wavenumbers_than_one_bucket_holds():
    """The wavenumbers of the second bucket have the values of their own call.

    A bucket holds at most 64 wavenumbers (CUDEFT_MAX_BATCH_K). The 100
    wavenumbers here lie within a factor of 2, so the first 64 make one
    bucket and the last 36 another one. A call with these 36 alone makes the
    same bucket, with the same samples, so every digit must agree.
    """
    logk = np.log(np.geomspace(0.1, 0.2, 100))
    together = cudeft.p_mm(logk, LOG_P, LOG_K, CUTOFF, "quad", device="cpu")
    alone = cudeft.p_mm(logk[64:], LOG_P, LOG_K, CUTOFF, "quad", device="cpu")
    assert np.array_equal(together[64:], alone)


# A program for a new Python process. It imports the packages in the order of
# its arguments. Then it prints, for each OpenMP library of the process, the
# number of places that it can use: cores, with OMP_PLACES=cores.
PLACES = """
import ctypes, importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
files = set(line.split(maxsplit=5)[-1].strip() for line in open("/proc/self/maps"))
for file in files:
    if file.split("/")[-1].startswith("libgomp"):
        print(ctypes.CDLL(file).omp_get_num_places())
"""


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="threads are not bound here")
@pytest.mark.parametrize("order", [["cudeft", "camb"], ["camb", "cudeft"]], ids="-".join)
def test_bound_threads_next_to_camb(order):
    """With OMP_PROC_BIND, cudeft and CAMB can both use all cores.

    The pip package of CAMB brings its own OpenMP library. The library that
    loads first binds the main thread to one core. Without the step of
    _load_compiled_module, the library that loads second sees this core only
    and prints 1. The right number is that of cudeft alone.
    """
    pytest.importorskip("camb")

    def cores(names):
        environment = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close")
        process = subprocess.run([sys.executable, "-c", PLACES, *names], env=environment,
                                 capture_output=True, text=True, check=True)
        return set(process.stdout.split())

    assert cores(order) == cores(["cudeft"])


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

# The first three cases and the string as epsabs_scale are refused in
# python/cudeft/__init__.py, the others in the C code (source/structs.c and
# source/batch.c), which writes the text to stderr. The uneven table has
# ln k = sinh(x/5) at even steps of x: it increases, in unequal steps.
@pytest.mark.parametrize("changes, message", [
    ({"term": "3"}, "unknown p_mm term"),
    ({"log_plin": LOG_P[:50]}, "equal length"),
    ({"logk_eval": [[0.1]]}, "1D"),
    ({"device": "tpu"}, "is not 'auto', 'cpu' or 'gpu'"),
    ({"lambda_": 1.0e-6}, "lambda"),
    ({"epsrel": 0.0, "epsabs": 0.0}, "both 0"),
    ({"n_calls": 0}, "n_calls"),
    ({"logk_eval": [-2.0, np.nan]}, "logk_eval[1]"),
    ({"log_klin": np.sinh(LOG_K/5.0)}, "equal steps"),
    ({"lambda_": np.inf}, "lambda"),
    ({"epsrel": np.nan}, "epsrel"),
    ({"epsabs_scale": "False"}, "epsabs_scale"),
    ({"log_plin": np.where(np.arange(len(LOG_P)) == 300, -np.inf, LOG_P)}, "log_plin[300]"),
    ({"logk_eval": [], "device": "tpu"}, "is not 'auto', 'cpu' or 'gpu'"),
])
def test_wrong_arguments(changes, message, capfd):
    """A wrong argument gives a ValueError, and its text names the argument.

    Each case changes one or two arguments of a valid call. pytest.raises
    fails if no ValueError comes. The text must be in the message of the
    error (Python) or on stderr (C). capfd is an argument that pytest fills
    in: it collects what the process writes to stdout and stderr, also from
    C code, which writes there directly and not through Python.
    """
    arguments = dict(logk_eval=[-2.0], log_plin=LOG_P, log_klin=LOG_K, lambda_=CUTOFF,
                     term="1", device="cpu")
    arguments.update(changes)
    with pytest.raises(ValueError) as error:
        cudeft.p_mm(**arguments)
    assert message in str(error.value) + capfd.readouterr().err


def test_tables_with_steep_rows():
    """Tables with large steps of ln P are valid, and give the right values.

    A power law is a straight line of ln P against ln k, so 2 rows define it:
    its results must agree with those of 64 rows. A spectrum with a cutoff,
    P exp(-(k/3 h/Mpc)^2), falls to P = 0 at the end of the table. Beyond
    k = 25 h/Mpc it adds nothing to the integrals, so a table that stops
    falling at ln P = -49 must give the same results.

    The two tables of a pair have other rows, so their 32-bit numbers round
    differently. At one loop, in 64 bits only, the results agree to 1e-8. At
    two loops the limit is 1e-4, 1% of the requested error.
    """
    k = np.log([0.05, 0.2])

    def p_mm(log_plin, log_klin, term):
        return cudeft.p_mm(k, log_plin, log_klin, CUTOFF, term, epsrel=1.0e-2, device="cpu")

    many = np.linspace(np.log(1.0e-5), np.log(100.0), 64)
    few = many[[0, -1]]
    cutoff = LOG_P - (np.exp(LOG_K)/3.0)**2
    for term, limit in (("1", 1.0e-8), ("2", 1.0e-4)):
        np.testing.assert_allclose(p_mm(5.0 - 1.5*few, few, term),
                                   p_mm(5.0 - 1.5*many, many, term), rtol=limit)
        np.testing.assert_allclose(p_mm(cutoff, LOG_K, term),
                                   p_mm(np.maximum(cutoff, -49.0), LOG_K, term), rtol=limit)


def test_spectrum_that_climbs_beyond_its_rows(capfd):
    """A table whose first or last line climbs too high is refused.

    Outside the rows, the straight lines of ln P against ln k continue. The
    table "falls" drops by 100 from ln k = 0 to 1, so its first line gives
    ln P = 971 at the smallest loop momentum, where P is infinite for a
    64-bit number. The table "rises" does the same at large k. Without the
    check, the calls return infinite numbers or NaN.

    The tree level reads the spectrum at the three sides only. A triangle
    inside the rows is therefore valid, also for the table "falls". If its
    third side is short and lies below the rows, it is refused. An empty list
    reads nothing and gives an empty result.

    The last table has one long interval, 40 in ln k. Its line reaches
    ln P = 49 at the smallest momentum of the calculation, so it is valid. The
    table of the code must stop there: a whole interval lower, ln P is 776.
    """
    falls = dict(log_klin=[0.0, 1.0], log_plin=[50.0, -50.0])
    rises = dict(log_klin=[-9.0, -8.0], log_plin=[-50.0, 0.0])
    k = np.log([0.1])
    for table, message in ((falls, "first two rows"), (rises, "last two rows")):
        for term in ("1", "quad", "2"):
            with pytest.raises(ValueError):
                cudeft.p_mm(k, lambda_=CUTOFF, term=term, device="cpu", **table)
            assert message in capfd.readouterr().err, term
        for term in ("0", "1"):
            with pytest.raises(ValueError):
                cudeft.b_mmm(k, k, [2.0], lambda_=CUTOFF, term=term, device="cpu", **table)
            assert message in capfd.readouterr().err, term
    side = np.log([1.2])
    assert np.isfinite(cudeft.b_mmm(side, side, [2.0*np.pi/3.0], term="0", **falls)).all()
    with pytest.raises(ValueError):
        cudeft.b_mmm(side, side, [np.pi - 1.0e-5], term="0", **falls)
    assert 0 == cudeft.p_mm([], term="1", device="cpu", **falls).size
    assert 0 == cudeft.b_mmm([], [], [], term="1", device="cpu", **falls).size
    value = cudeft.p_mm(k, [38.0, -700.0], [-10.0, 30.0], CUTOFF, "2", epsrel=1.0e-2,
                        n_calls=1000, device="cpu")
    assert np.isfinite(value).all(), value


def test_compiled_module_checks_the_lengths():
    """The compiled module refuses arrays that are shorter than their group.

    p_mm and b_mmm check the lengths in Python. A program that calls the
    compiled module directly passes them by, and the C code would read past
    the end of a short array. The calls repeat those of p_mm and b_mmm, with
    log_plin and logk2_eval too short.
    """
    options = dict(log_klin=LOG_K, lambda_=CUTOFF, term=1, epsrel=1.0e-3, epsabs=0.0,
                   epsabs_scale=False, n_calls=100000, device="cpu")
    with pytest.raises(ValueError, match="log_plin has 50 elements"):
        cudeft._cudeft.p_mm_batch(logk_eval=np.array([-2.0]), log_plin=LOG_P[:50].copy(),
                                  **options)
    k = np.log([0.08, 0.12])
    with pytest.raises(ValueError, match="logk2_eval has 1 elements"):
        cudeft._cudeft.b_mmm_batch(logk1_eval=k, logk2_eval=k[:1].copy(),
                                   k2_theta_eval=np.array([2.0, 1.8]), log_plin=LOG_P, **options)


def test_warning_above_the_allowed_error(capfd):
    """One line on stderr counts the integrals above their allowed error.

    The first call asks for the relative error 1e-9, which the largest
    number of samples cannot reach, at two wavenumbers of two buckets. Its
    line names the n_calls of the request, 300000, which is above the least
    limit of samples of one loop (262144). The second call asks for 1e-3 and
    must stay silent.
    """
    k = np.log([0.05, 0.4])
    cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, "1", epsrel=1.0e-9, epsabs=0.0, n_calls=300000,
                device="cpu")
    lines = capfd.readouterr().err.splitlines()
    assert 1 == len(lines) and "2 of 2 integrals" in lines[0], lines
    assert "Raise n_calls above 300000" in lines[0], lines
    cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, "1", epsrel=1.0e-3, device="cpu")
    assert "" == capfd.readouterr().err


def test_default_number_of_samples():
    """The default n_calls: 20,000,000 for the term "2" of p_mm, and 100,000
    for "1", "quad" and b_mmm.

    In each case the largest number of samples, which n_calls sets, decides
    the result, because epsabs = 0 leaves only the relative error. A call
    without n_calls must give the bits of the call with the default, and
    other bits than a call with another limit:
      - "2" at k = 0.3 h/Mpc with epsrel = 1e-3 reaches its error with
        20,000,000, but not with 1,000,000 (nor with 100,000);
      - "1" and "quad" at k = 0.1 h/Mpc with epsrel = 1e-6, and the
        equilateral triangle of k = 0.1 h/Mpc with epsrel = 1e-5, reach no
        error before their limit, which 300,000 and 600,000 raise above
        the least limits (262,144 and 524,288).
    """
    k = np.log([0.3])

    def two_loops(**options):
        return cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, "2", epsrel=1.0e-3, epsabs=0.0,
                           device="cpu", **options)

    default = two_loops()
    assert np.array_equal(default, two_loops(n_calls=20000000))
    assert not np.array_equal(default, two_loops(n_calls=1000000))

    k = np.log([0.1])
    for term in ("1", "quad"):
        def one_loop(**options):
            return cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, term, epsrel=1.0e-6, epsabs=0.0,
                               device="cpu", **options)

        default = one_loop()
        assert np.array_equal(default, one_loop(n_calls=100000)), term
        assert not np.array_equal(default, one_loop(n_calls=300000)), term

    def bispectrum(**options):
        return cudeft.b_mmm(k, k, [2.0*np.pi/3.0], LOG_P, LOG_K, CUTOFF, "1",
                            epsrel=1.0e-5, epsabs=0.0, device="cpu", **options)

    default = bispectrum()
    assert np.array_equal(default, bispectrum(n_calls=100000))
    assert not np.array_equal(default, bispectrum(n_calls=600000))


def test_defaults_are_the_chosen_settings():
    """The default accuracy is the choice of tests/settings/mcmc_settings.py.

    That program tests candidates on many cosmologies and writes its choice
    to candidates.txt, the rows whose last column is 1. The defaults of p_mm
    and b_mmm must be the numbers of these rows. The test fails if a default
    changes without a new run of the program.
    """
    chosen = {}
    with open(CANDIDATES) as file:
        for line in file:
            fields = line.split()
            if fields[0] in ("p_mm", "b_mmm") and "1" == fields[-1]:
                chosen[fields[0]] = (float(fields[1]), float(fields[2]), int(fields[3]))

    p_mm = inspect.signature(cudeft.p_mm).parameters
    assert None is p_mm["n_calls"].default
    assert chosen["p_mm"] == (p_mm["epsrel"].default, p_mm["epsabs"].default,
                              cudeft._N_CALLS_2LOOP)
    b_mmm = inspect.signature(cudeft.b_mmm).parameters
    assert chosen["b_mmm"] == (b_mmm["epsrel"].default, b_mmm["epsabs"].default,
                               b_mmm["n_calls"].default)


def test_default_accuracy_at_a_zero(capfd):
    """A call with the defaults reaches its error where two loops vanish.

    The two-loop term of smooth_spectrum() crosses zero near K_ZERO. There a
    relative error is out of reach, and the default epsabs decides. The call
    must write nothing on stderr. The same call with epsabs = 1e-12, which
    leaves only the relative error, must warn about the integral.
    """
    k = np.log([K_ZERO])
    value = cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, device="cpu")
    assert "" == capfd.readouterr().err
    assert np.abs(value[0]) < 0.01*linear(K_ZERO), value
    cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, epsabs=1.0e-12, n_calls=1000000, device="cpu")
    assert "1 of 1 integrals" in capfd.readouterr().err


@needs_gpu
def test_squeezed_triangle_on_the_gpu():
    """The GPU agrees with the processor for a triangle with a short side.

    With k2 100 times shorter than k1, most samples are too hard for 32
    bits: the kernels with the short side cancel to a tiny rest. The test
    fails if the GPU computes them in 32 bits, which gives an error of 0.7%.
    Both devices run to the largest number of samples of n_calls, so both
    use the same samples.
    """
    triangle = (np.log([0.1]), np.log([1.0e-3]), [2.0], LOG_P, LOG_K, CUTOFF, "1")
    gpu = cudeft.b_mmm(*triangle, epsabs=0.0, device="gpu")
    cpu = cudeft.b_mmm(*triangle, epsabs=0.0, device="cpu")
    np.testing.assert_allclose(gpu, cpu, rtol=2.0e-3)
