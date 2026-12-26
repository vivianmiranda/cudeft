"""The tests of the functions p_mm and b_mmm of the installed package cudeft.

Install the package with pytest, and run the tests from the root of the
repository:

    python -m pip install ".[test]"
    python -m pytest

The first command builds the package again. On a computer with a GPU, put
CUDEFT_GPU=ON in front of it: without it the new build has no GPU code, and
pytest skips the GPU tests.

pytest finds every function whose name starts with test_ and calls it. A
test passes if its function returns. It fails at the first assert whose
condition is false, or at an exception that it does not expect.
tests/README.md explains every test, its limit and its data (section The
tests, group by group).

How to read this file
---------------------
The tests stand in four groups, each under a banner, by the property that
they protect:

  Known values     the one-loop terms against a quadrature of the formulas
                   of the review arXiv:astro-ph/0112551 (one_loop), also
                   with another cutoff; the tree-level bispectrum against
                   F_2; every row of tests/data/reference.txt; and the
                   values of fixed samples, tests/data/fixed_samples.txt.
  GPU              the GPU against reference.txt. pytest skips these tests
                   unless cudeft.has_gpu() is True.
  Digit by digit   results that must agree in every bit: other numbers of
                   threads, repeated calls, another order and other types
                   of the inputs, and more wavenumbers than one bucket
                   holds. The group also checks that cudeft and CAMB both
                   see every core.
  Arguments        a wrong argument gives a ValueError that names it;
                   tables with steep rows and tables that climb beyond
                   their rows; arrays too short for the compiled module;
                   the warning about integrals above their allowed error;
                   the default n_calls and the default accuracy.

The last test of the file, test_squeezed_triangle_on_the_gpu, stands under
the banner Arguments, but belongs to the group GPU.

Three kinds of comparison
-------------------------
The package computes a loop integral as an average over samples of the loop
momenta, so the integral has a statistical error. The requested relative
error epsrel bounds it. The tests therefore compare numbers in three ways
(tests/README.md, section How the tests compare numbers):

  - A loop integral and a value of reference.txt, which cudeft computed
    with a smaller requested error, agree within a few requested errors
    (assert_reference). A loop integral and an independent quadrature
    agree within a fraction of the size of the integral
    (test_one_loop_against_the_textbook).
  - A term without an integral, such as the tree level, agrees up to
    rounding: within 1e-9 with its value of reference.txt
    (assert_reference), and within 1e-4, far above the rounding, with the
    formula of this file (test_bispectrum_at_tree_level).
  - Two calculations with the same samples give the same bits. The samples
    come from fixed seeds, so every run on the processor computes the same
    numbers, and a test on the processor that passes once passes in every
    run on the same installation.

The linear spectrum of most tests is smooth_spectrum(): a formula, not a
file, evaluated once on 512 rows evenly spaced in ln k (LOG_K and LOG_P).

Words of the file
-----------------
  - epsabs: the allowed absolute error, with epsabs_scale=True (the
    default) in units of P_lin(k) for p_mm and of |B_tree| for b_mmm. An
    integral of p_mm is finished when its error is below the larger of
    epsrel |I| and epsabs P_lin(k); epsabs = 0 leaves epsrel alone.
  - n_calls: sets the largest number of samples, summed over the
    replicates: 64 n_calls at one loop and for the bispectrum, 32 n_calls
    at two loops, but never less than a least limit (source/README.md,
    section FAQ: Why does n_calls not change a small request?).
  - Replicate: one of 16 sets of samples. The scatter of their 16
    estimates gives the error of an integral.
  - Bucket: up to 64 wavenumbers, within a factor 4 in k, that share their
    samples (source/README.md, section Buckets of wavenumbers).
  - Lattice and importance grid: the samples are points of a lattice,
    which the importance grid moves to where the integrand is large
    (source/README.md, sections The lattice rule and The importance grid).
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
# The reference values: 21 values of p_mm and b_mmm, one in each row
# (tests/README.md, section The reference values reference.txt).
REFERENCE = os.path.join(os.path.dirname(__file__), "data", "reference.txt")
# The values of 4 calls at a fixed number of samples, one in each of its 25
# rows (tests/README.md, section The values of fixed samples
# fixed_samples.txt).
FIXED_SAMPLES = os.path.join(os.path.dirname(__file__), "data", "fixed_samples.txt")
# The candidates of the default accuracy, with the chosen ones marked by 1 in
# the last column (README.md, section How the default accuracy was chosen).
CANDIDATES = os.path.join(os.path.dirname(__file__), "settings", "candidates.txt")
K_ZERO = 0.5672  # a zero of the two-loop term of smooth_spectrum() [h/Mpc]
# A mark for the checks of the GPU: pytest skips them, with the reason
# "no GPU", if the package has no GPU code or CUDA finds no GPU.
needs_gpu = pytest.mark.skipif(not cudeft.has_gpu(), reason="no GPU")


def smooth_spectrum(nrows=512):
    """A linear spectrum without baryon oscillations, as ln k and ln P.

    P(k) = A k^0.96 T(k)^2 with A = 2e6 and the fitting formula of the
    transfer function T of cold dark matter without baryons of ApJ 304, 15
    (1986). Its variable is q = k/(Gamma h/Mpc), with the shape parameter
    Gamma = 0.2. The spectrum has no baryon oscillations, so the quadrature
    of one_loop converges fast.

    The rows run from 1e-5 to 100 h/Mpc, evenly spaced in ln k: with 512
    rows the step is ln(1e7)/511 = 0.0315. They reach beyond every momentum
    that the checks of the code read in these tests, from 2.5e-5 to about
    83 h/Mpc. The one-loop bispectrum also reads some open momenta below
    1e-5 h/Mpc, where the first line of the table continues (the comment of
    cudeft_check_bispec_request in source/structs.c).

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
    the same P(k) inside the table. Outside the rows np.interp keeps the end
    values, while the package continues the end lines; the tests call this
    function inside the rows only.

    Arguments:
      k = wavenumbers [h/Mpc], a number or an array.

    Returns:
      P(k) [(Mpc/h)^3], of the shape of k.
    """
    return np.exp(np.interp(np.log(k), LOG_K, LOG_P))


def F2(a2, b2, ab):
    """The kernel F_2(a, b) of perturbation theory.

    F_2(a, b) = 5/7 + (a.b/2) (1/a^2 + 1/b^2) + (2/7) (a.b)^2/(a^2 b^2).

    F_2 depends on ratios of the momenta only, so any unit serves, as long
    as the three arguments share it.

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
    k^3 r^2 dr dmu/(4 pi^2).

    The doubling. The integrands of P22 and of quad do not change under
    q <-> k - q, so the region |k - q| > q counts twice. There
    1 - 2 r mu > 0, and mu runs from -1 to mu_max = min(1, 1/(2r)). The
    factor 2.0*2.0 below is the 2 in front of both integrals times this
    doubling.

    P13 uses the closed form of its angular integral (the review
    arXiv:astro-ph/0112551), where 2 artanh(min(r, 1/r)) is
    ln|(1 + r)/(1 - r)|.

    Quadrature. leggauss(n) returns n nodes in [-1, 1] and their weights. The
    integral over ln r runs from ln(K_MIN/k) to ln(cutoff/k), the momenta of
    the package, in five pieces split at r = 0.1, 0.5, 1 and 2, with 300 nodes
    each. dr = r d(ln r) gives the factor r in wr. mu has 200 nodes.

    The splits put the kinks of the integrand at the ends of the pieces:
    mu_max bends at r = 1/2, and the kernel of P13 has a logarithm at r = 1.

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

    The cases are the terms "1" and "quad" at k = 0.05, 0.1 and 0.2 h/Mpc.
    p_mm asks for the relative error 1e-4 on the processor. The limit is
    2e-3 of quad at the same k, for both terms, and quad has the size of
    P22.

    Why quad. P22 + P13 is a small difference of large terms (at
    k = 0.1 h/Mpc it is about 4% of quad). one_loop computes P22 and P13
    separately, so the error of its quadrature follows their size, and a
    limit relative to the sum would be smaller than that error. A wrong
    factor or kernel moves the result by much more (tests/README.md,
    section Agreement within the requested errors).

    Arguments:
      term        = "1" or "quad".
      power_of_F2 = 2 or 1, the matching argument of one_loop.
      k           = the wavenumber [h/Mpc].
    """
    value = cudeft.p_mm(np.log([k]), LOG_P, LOG_K, CUTOFF, term, epsrel=1.0e-4, epsabs=0.0,
                        device="cpu")
    expected = one_loop(k, power_of_F2)
    # The limit follows quad, because P22 + P13 is a small difference of
    # large terms.
    scale = one_loop(k, 1)
    assert abs(value[0] - expected) < 2.0e-3*scale


def test_cutoff_against_the_textbook():
    """p_mm uses the cutoff of the request.

    The other tests of values have the cutoff 10 h/Mpc. Here p_mm computes
    the term "1" at k = 0.1 h/Mpc with the cutoff 1 h/Mpc and the relative
    error 1e-3, and one_loop the same integral with the same cutoff. The
    loop momenta from 1 to 10 h/Mpc drop out, and the value changes by 4%
    of quad, 20 times the limit. The limit is 2e-3 of quad with the same
    cutoff, as in test_one_loop_against_the_textbook.
    """
    k = 0.1
    value = cudeft.p_mm(np.log([k]), LOG_P, LOG_K, 1.0, "1", epsrel=1.0e-3, epsabs=0.0,
                        device="cpu")
    assert abs(value[0] - one_loop(k, 2, cutoff=1.0)) < 2.0e-3*one_loop(k, 1, cutoff=1.0)


def test_bispectrum_at_tree_level():
    """The terms "0", "soundspeed" and "quad1".."quad3" of b_mmm agree with closed forms.

    The triangle of k1 = 0.08 and k2 = 0.15 h/Mpc at the angle 1.8 rad has
    k3 = |k1 + k2| = 0.153 h/Mpc. pairs is F_2(k1, k2) P1 P2 + 2 perms, with
    the dot products k1.k3 = -k1^2 - k1.k2 and k2.k3 = -k2^2 - k1.k2. The
    tree level is 2 pairs, and soundspeed is (k1^2 + k2^2 + k3^2) pairs.
    quad1, quad2 and quad3 are checked independently from the 3D triangle
    vectors and unit-vector projections:
      - quad1: |a + b|^2;
      - quad2: [(a^.(a+b))^2 + (b^.(a+b))^2] / 2;
      - quad3: (a^.(a+b)) (b^.(a+b)) (a^.b^).

    Both sides use the same P(k), so only rounding differs.
    """
    k1 = 0.08
    k2 = 0.15
    angle = 1.8
    v1 = np.array([0.0, 0.0, k1])
    v2 = np.array([k2*np.sin(angle), 0.0, k2*np.cos(angle)])
    v3 = -(v1 + v2)
    ab = float(np.dot(v1, v2))
    k3 = float(np.linalg.norm(v3))
    P1, P2, P3 = linear(k1), linear(k2), linear(k3)
    F12 = F2(k1**2, k2**2, ab)
    F13 = F2(k1**2, k3**2, float(np.dot(v1, v3)))
    F23 = F2(k2**2, k3**2, float(np.dot(v2, v3)))
    pairs = F12*P1*P2 + F13*P1*P3 + F23*P2*P3

    def _pair_sum(shape_fn):
        return 2.0*(
            shape_fn(v1, v2)*P1*P2
            + shape_fn(v1, v3)*P1*P3
            + shape_fn(v2, v3)*P2*P3
        )

    def _q1(a, b):
        s = a + b
        return float(np.dot(s, s))

    def _q2(a, b):
        s = a + b
        ah = a / np.linalg.norm(a)
        bh = b / np.linalg.norm(b)
        return 0.5*(float(np.dot(ah, s))**2 + float(np.dot(bh, s))**2)

    def _q3(a, b):
        s = a + b
        ah = a / np.linalg.norm(a)
        bh = b / np.linalg.norm(b)
        return float(np.dot(ah, s)*np.dot(bh, s)*np.dot(ah, bh))

    arguments = (np.log([k1]), np.log([k2]), [angle], LOG_P, LOG_K, CUTOFF)
    tree = cudeft.b_mmm(*arguments, "0")
    sound = cudeft.b_mmm(*arguments, "soundspeed")
    q1 = cudeft.b_mmm(*arguments, "quad1")
    q2 = cudeft.b_mmm(*arguments, "quad2")
    q3 = cudeft.b_mmm(*arguments, "quad3")
    np.testing.assert_allclose(tree, 2.0*pairs, rtol=1.0e-4)
    np.testing.assert_allclose(sound, (k1**2 + k2**2 + k3**2)*pairs, rtol=1.0e-4)
    np.testing.assert_allclose(q1, _pair_sum(_q1), rtol=1.0e-12)
    np.testing.assert_allclose(q2, _pair_sum(_q2), rtol=1.0e-12)
    np.testing.assert_allclose(q3, _pair_sum(_q3), rtol=1.0e-12)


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
    with open(path) as file:
        for line in file:
            if line.startswith("#"):
                continue
            name, term, a, b, c, value, epsrel = line.split()
            # setdefault returns the list of the case, after it stores an empty
            # list for a new case; append adds the row to it.
            cases.setdefault((name, term), []).append((a, b, c, float(value), float(epsrel)))
    return cases


def assert_reference(name, term, rows, epsrel, device):
    """Compute the rows of one case in one call and compare them.

    The tolerance of an integral (reference epsrel above 0) is
    5 (epsrel + epsrel_ref) |expected|. When both calculations reach their
    allowed errors, the sum of the two bounds the standard error of the
    difference, so 5 of these sums leave a wide margin.

    A term without an integral (epsrel_ref 0) must agree within 1e-9 of its
    value, rounding only. Every row of a case has the same epsrel_ref in
    reference.txt, so the code reads it from the first row.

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

    One case is one function and term, such as ("p_mm", "quad"). Its rows
    are computed in one call of p_mm or b_mmm on the processor, with the
    relative error 2e-3 and epsabs = 0, so that epsrel decides.

    The reference values were computed with requested errors 10 to 200
    times smaller (their column epsrel). assert_reference compares an
    integral with 5 (epsrel + epsrel_ref) of the value, and a term without
    an integral with 1e-9 of the value.

    cudeft itself computed the reference values, on the processor
    (tests/README.md, section Known values). So the test detects a change
    of the results, but not an error that was in the code when the values
    were computed.

    The two-loop spectrum, the one-loop bispectrum and the shapes quad1,
    quad2 and quad3 have no test against an independent calculation;
    test_bispectrum_at_tree_level checks "0" and "soundspeed" only.

    Arguments:
      case = (function, term), a key of reference_cases().
    """
    assert_reference(*case, reference_cases()[case], 2.0e-3, "cpu")


@pytest.mark.parametrize("case", list(reference_cases(FIXED_SAMPLES)), ids="-".join)
def test_values_at_a_fixed_number_of_samples(case):
    """The same samples give the values of fixed_samples.txt, up to rounding.

    The 4 cases are the terms "1", "quad" and "2" of p_mm and "1" of b_mmm.
    No integral reaches the relative error 1e-12, so every call runs to its
    largest number of samples, which n_calls of the file sets. The samples
    are then fixed, and their statistical error is the same in both values.
    A difference is a change of the samples or of the arithmetic, even if
    it is far smaller than the errors that the other tests allow.

    The limit is 1e-9 of the value, and 1e-6 or 1e-5 at two loops, whose
    kernels lose more digits. The two-loop rows form two buckets
    (source/README.md, section Buckets of wavenumbers). The engine chooses
    the precision of a bucket at its largest k:
      - the bucket of the five k up to 0.03 h/Mpc has lambda/k above 250
        even at its largest k (MAX_CUTOFF_F32 of source/batch.c), so every
        sample is computed in 64 bits, with the limit 1e-6. The test sets
        the limit per k, which gives the same split here;
      - the nine k from 0.05 h/Mpc use the mixed sum of 32 and 64 bits. Its
        values depend on the rounding of the 32-bit numbers, so their limit
        is 1e-5 (source/README.md, section The mixed 32-bit and 64-bit
        calculation).
    Of the five k, four fill one vector of four 64-bit numbers, and of the
    nine k, eight fill one vector of eight 32-bit numbers. One k is left in
    each bucket, so the rows test both loops over the wavenumbers,
    add_block and add_last of source/batch_samples.h.

    The rows of one loop and of the bispectrum have the n_calls 262,147 and
    524,291: 3 above 262,144 and 524,288, the largest n_calls that keep the
    least limit of samples, so n_calls sets their samples.

    These n_calls are no multiples of 16. A replicate then ends at 4 n_calls
    points, no multiple of 64, so its last round does not divide into 16
    parts of whole vectors of four samples (add_round of source/batch.c),
    and the last vector of some parts is not full.

    Arguments:
      case = (function, term), a key of reference_cases(FIXED_SAMPLES).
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

    The 4 cases are the terms "1", "quad" and "2" of p_mm and "1" of b_mmm.
    The same calls and limits as test_reference_values, with device="gpu".
    The other terms of b_mmm have no integral and always run on the
    processor. The mark needs_gpu skips the test unless cudeft.has_gpu() is
    True.

    The GPU adds its sums in an order that changes from run to run. The
    edges of its importance grid then change in their last bits, which can
    move a sample into another cell, so its results change by more than
    rounding, but far below the limit (source/cuda/README.md, section
    Reproducibility).

    Arguments:
      case = (function, term), one of the four integrals.
    """
    assert_reference(*case, reference_cases()[case], 2.0e-3, "gpu")


# ---------------------------------------------------------------------------
# Digit by digit
# ---------------------------------------------------------------------------

# One program for several processes. The program computes A (two
# calculations), then a request with other sizes, then A again, and saves
# both copies of A into the .npz file of its first argument. It exits while
# it still holds the results, which tests the exit of Python
# (source/loops_wrapper.hpp).
#
# A is a two-loop p_mm at 31 wavenumbers from 0.02 to 0.4 h/Mpc, three
# buckets of 14, 14 and 3 wavenumbers, and a one-loop b_mmm of two
# triangles. The request in between, the term "1", has a table of 64 rows,
# 3 wavenumbers and the cutoff 5 h/Mpc: memory or a value kept from it
# would change the second A.
#
# The program imports this file as a module (PYTHONPATH in run_program) for
# the table and the cutoff. The import runs the top-level code of this file:
# it computes LOG_K and LOG_P, reads the data files for the parametrize
# lines and calls cudeft.has_gpu(), so the process needs pytest as well. A
# crash at the exit of Python gives a return code other than 0, which
# run_program reports.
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
    np.array_equal compares every element exactly.

    Arguments:
      tmp_path = a temporary folder (pathlib.Path) that pytest makes for
                 the test.
    """
    runs = [run_program(str(tmp_path/f"{threads}.npz"), threads) for threads in (1, 3, 8)]
    for run in runs:
        for name in ("0", "1"):
            assert np.array_equal(run["first_" + name], run["again_" + name])
            assert np.array_equal(run["first_" + name], runs[0]["first_" + name])


def test_order_and_types_of_the_inputs():
    """The order of the wavenumbers and the types of the inputs change no bit.

    The term "quad" at k = 0.3, 0.02, 0.1 and 0.05 h/Mpc, and again with
    the wavenumbers sorted, ln k of the results and ln P as Python lists,
    and the table of ln k as a new float64 array (astype). p_mm sorts the
    wavenumbers into buckets itself, so the same wavenumbers in another
    order meet the same samples.

    Lists and arrays become the same float64 copies (_as_1d_f64). The
    result must own its memory (flags.owndata): it is a copy, not an array
    of the compiled module. An empty logk_eval gives an empty result.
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

    A bucket holds at most 64 wavenumbers (CUDEFT_MAX_BATCH_K), within a
    factor 4 in k (BUCKET_DLNK of source/batch.c). The 100 wavenumbers here
    lie within a factor of 2, so only the limit of 64 splits them: the
    first 64 make one bucket and the last 36 another one. A call with these
    36 alone makes the same bucket, with the same samples, so every digit
    must agree.
    """
    logk = np.log(np.geomspace(0.1, 0.2, 100))
    together = cudeft.p_mm(logk, LOG_P, LOG_K, CUTOFF, "quad", device="cpu")
    alone = cudeft.p_mm(logk[64:], LOG_P, LOG_K, CUTOFF, "quad", device="cpu")
    assert np.array_equal(together[64:], alone)


# A program for a new Python process. It imports the packages in the order of
# its arguments. Then it prints, for each copy of libgomp, the OpenMP library
# of GCC, that the process has loaded, the number of places that it can use:
# cores, with OMP_PLACES=cores.
#
# /proc/self/maps of Linux lists the memory regions of the process, one in
# each line; the sixth column, where a line has one, is the file of the
# region. ctypes.CDLL of a loaded file gives access to its functions, and
# omp_get_num_places is a function of the OpenMP standard.
PLACES = """
import ctypes, importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
pattern = sys.modules["cudeft"]._OPENMP_FILE
with open("/proc/self/maps") as maps:
    files = set(line.split(maxsplit=5)[-1].strip() for line in maps)
for file in files:
    if pattern.search(file):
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

    The 2 cases import cudeft first or CAMB first, in a new process with
    OMP_PLACES=cores and OMP_PROC_BIND=close (README.md, section FAQ: How
    does cudeft share the cores with CAMB?). The set of the numbers that
    PLACES prints must equal the set of cudeft alone, so every copy of
    libgomp must see all cores.

    The test assumes that cudeft uses libgomp, the OpenMP library of GCC,
    because PLACES reports copies of libgomp only. With another OpenMP
    library, cudeft alone prints nothing while the libgomp of CAMB still
    prints its number, so the test fails even if both see every core.
    pytest skips the test without CAMB, and where os.sched_getaffinity is
    missing, as on a Mac, which does not bind threads.

    Arguments:
      order = the names of the packages, in the order of the imports.
    """
    pytest.importorskip("camb")

    def cores(names):
        """Run PLACES in a new process and collect what it prints.

        Arguments:
          names = the packages to import, in this order.

        Returns:
          set of the printed numbers of places, as strings.

        Raises:
          subprocess.CalledProcessError if the process fails (check=True).
        """
        environment = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close")
        process = subprocess.run([sys.executable, "-c", PLACES, *names], env=environment,
                                 capture_output=True, text=True, check=True)
        return set(process.stdout.split())

    alone = cores(["cudeft"])
    if 0 == len(alone):
        pytest.skip("libgomp is not loaded by cudeft on this platform")
    assert cores(order) == alone


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

# The first three cases and the string as epsabs_scale are refused in
# python/cudeft/__init__.py, the others in the C code (source/structs.c and
# source/batch.c), which writes the text to stderr. The uneven table has
# ln k = sinh(x/5) at even steps of x: it increases, in unequal steps. The
# section Arguments of tests/README.md gives the reason of each case.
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

    Each case changes one or two arguments of a valid call: changes is the
    dictionary of the new arguments, and message the text that must come.
    pytest.raises fails if no ValueError comes. The text must be in the
    message of the error (Python) or on stderr (C).

    capfd is an argument that pytest fills in: it collects what the process
    writes to stdout and stderr, also from C code, which writes there
    directly and not through Python.

    Arguments:
      changes = the arguments that replace those of the valid call.
      message = the text that the error or stderr must contain.
      capfd   = the fixture of pytest that collects stdout and stderr.
    """
    arguments = dict(logk_eval=[-2.0], log_plin=LOG_P, log_klin=LOG_K, lambda_=CUTOFF,
                     term="1", device="cpu")
    arguments.update(changes)
    with pytest.raises(ValueError) as error:
        cudeft.p_mm(**arguments)
    assert message in str(error.value) + capfd.readouterr().err


def test_tables_with_steep_rows():
    """Tables with large steps of ln P are valid, and give the right values.

    Two pairs of tables, each at k = 0.05 and 0.2 h/Mpc, for the terms "1"
    and "2":
      - the power law ln P = 5 - 1.5 ln k is a straight line of ln P
        against ln k, so 2 rows define it: its results must agree with
        those of 64 rows;
      - the spectrum with a cutoff, P exp(-(k/3 h/Mpc)^2) on the rows of
        smooth_spectrum, falls to ln P = -1119 at the end of the table,
        k = 100 h/Mpc. A copy that stops falling at ln P = -49 differs from
        it only above k = 20 h/Mpc, where P is below 1e-20 (Mpc/h)^3 and
        adds nothing measurable, so both must give the same results.

    The code builds a finer table from each input (table_init of
    source/batch.c), and the two finer tables of a pair have other rows. At
    one loop, in 64 bits only, the results agree within 1e-8. At two loops
    the 32-bit numbers of the two tables round differently, and the limit
    is 1e-4, 1% of the requested error.
    """
    k = np.log([0.05, 0.2])

    def p_mm(log_plin, log_klin, term):
        """One call of p_mm at the two k, with epsrel = 1e-2 on the processor.

        Arguments:
          log_plin = ln P of the rows, P in (Mpc/h)^3 [nrows].
          log_klin = ln k of the rows, k in h/Mpc [nrows].
          term     = "1" or "2".

        Returns:
          array [2] [(Mpc/h)^3].
        """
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
    ln P = 971 at the smallest loop momentum, 1e-4 h/Mpc, where P is
    infinite for a 64-bit number.

    The table "rises" climbs by 50 for each unit of ln k past its last row:
    ln P = 515 at the cutoff 10 h/Mpc. P is finite there, but a product of
    two spectra is not. Without the check (check_continuation of
    source/structs.c), the calls return infinite numbers or NaN.

    Every loop term, and the tree level at sides outside the rows, must
    raise a ValueError, and stderr must name the first or the last two
    rows.

    The tree level reads the spectrum at the three sides only. The
    equilateral triangle of sides 1.2 h/Mpc lies inside the rows of "falls"
    and is therefore valid. With the angle pi - 1e-5 between the two
    vectors, the third side is 1.2e-5 h/Mpc, below the rows, and the call
    is refused. An empty list reads nothing and gives an empty result.

    The last table has one interval of 40 in ln k, from ln P = 38 to -700.
    The lowest momentum that the check reads is a quarter of the smallest
    loop momentum, 2.5e-5 h/Mpc (LN_REACH of source/structs.c). There the
    line gives ln P = 49, so the table is valid, and its two-loop term must
    be finite.

    The finer table of the code (table_init of source/batch.c) must start
    just below this momentum: a whole interval lower, at ln k = -50, the
    line gives ln P = 776, and P is infinite for a 64-bit number.

    Arguments:
      capfd = the fixture of pytest that collects stdout and stderr
              (test_wrong_arguments explains it).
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
    # Nearly closed triangle (angle = pi): true k3 ~ 1.2e-16 * 1.2 lies far
    # below SPT_MIN_NORM2; check_continuation must test unfloored k3 too.
    steep_near_closed = dict(log_klin=[-13.0, -12.0], log_plin=[10.0, -20.0])
    with pytest.raises(ValueError):
        cudeft.b_mmm(side, side, [np.pi], term="quad1", **steep_near_closed)
    assert 0 == cudeft.p_mm([], term="1", device="cpu", **falls).size
    assert 0 == cudeft.b_mmm([], [], [], term="1", device="cpu", **falls).size
    value = cudeft.p_mm(k, [38.0, -700.0], [-10.0, 30.0], CUTOFF, "2", epsrel=1.0e-2,
                        n_calls=1000, device="cpu")
    assert np.isfinite(value).all(), value


def test_compiled_module_checks_the_lengths():
    """The compiled module refuses arrays that are shorter than their group.

    p_mm and b_mmm check the lengths in Python. A program that calls the
    compiled module directly passes them by, and the C code would read past
    the end of a short array.

    The calls repeat those of p_mm and b_mmm, with log_plin and logk2_eval
    too short, and the message must give the length (check_length of
    source/loops_wrapper.cpp). term=1 is the number of the term "1" in the
    C code (_PMM_TERMS and _BISPEC_TERMS of python/cudeft/__init__.py).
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
    line names the n_calls of the request, 300000. An n_calls of 262,144 or
    less gives the smallest limit of samples at one loop, and the line
    would name 262144 instead (cudeft_make_rounds of source/batch.c).

    The second call asks for 1e-3 and must stay silent.

    Arguments:
      capfd = the fixture of pytest that collects stdout and stderr
              (test_wrong_arguments explains it).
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
    """A call without n_calls uses the default n_calls of its term.

    The defaults are n_calls = 20,000,000 for the term "2" of p_mm, a limit
    of 640 million samples, and 100,000 for "1", "quad" and b_mmm, whose
    limits are then the least ones (16.8 and 33.6 million samples).

    Each call sets epsabs = 0, so the relative error alone decides when an
    integral is finished. A call without n_calls must give the bits of the
    call with the default, and other bits than a call with another n_calls:
      - "2" at k = 0.3 h/Mpc with epsrel = 1e-3: the bits of
        n_calls = 20,000,000, and other bits than n_calls = 1,000,000,
        which stops the integral before its error;
      - "1" and "quad" at k = 0.1 h/Mpc with epsrel = 1e-6, and the
        equilateral triangle of sides 0.1 h/Mpc with epsrel = 1e-5: these
        integrals stop at the limit before their error. They must give the
        bits of n_calls = 100,000, and other bits than 300,000 (one loop)
        and 600,000 (the triangle).

    The least limit. n_calls changes the limit of samples only above
    262,144 at one loop and 524,288 for the bispectrum (source/README.md,
    section FAQ: Why does n_calls not change a small request?). So 300,000
    and 600,000 raise the limit, but every n_calls up to these bounds gives
    the bits of 100,000, and the test cannot tell 100,000 from them.

    The term "2". The goals of the rounds do not depend on n_calls below
    the limit (cudeft_next_goal of source/batch.c). If "2" reaches its
    error before the limit of n_calls = 20,000,000, every n_calls that lets
    it finish gives the same bits, and the test cannot tell 20,000,000 from
    them either.

    test_defaults_are_the_chosen_settings checks _N_CALLS_2LOOP and the
    100,000 of b_mmm exactly; no test checks the 100,000 of "1" and "quad"
    exactly.
    """
    k = np.log([0.3])

    def two_loops(**options):
        """The term "2" at k = 0.3 h/Mpc, epsrel = 1e-3 and epsabs = 0.

        Arguments:
          options = further arguments of p_mm, here n_calls.

        Returns:
          array [1] [(Mpc/h)^3].
        """
        return cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, "2", epsrel=1.0e-3, epsabs=0.0,
                           device="cpu", **options)

    default = two_loops()
    assert np.array_equal(default, two_loops(n_calls=20000000))
    assert not np.array_equal(default, two_loops(n_calls=1000000))

    k = np.log([0.1])
    for term in ("1", "quad"):
        def one_loop(**options):
            """The term "1" or "quad" at k = 0.1 h/Mpc with epsrel = 1e-6.

            The call sets epsabs = 0, on the processor. Inside this test the
            local name one_loop hides the function one_loop of the module.
            The function reads the variable term of the for loop when it is
            called, so it computes the term of the current iteration.

            Arguments:
              options = further arguments of p_mm, here n_calls.

            Returns:
              array [1] [(Mpc/h)^3].
            """
            return cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, term, epsrel=1.0e-6, epsabs=0.0,
                               device="cpu", **options)

        default = one_loop()
        assert np.array_equal(default, one_loop(n_calls=100000)), term
        assert not np.array_equal(default, one_loop(n_calls=300000)), term

    def bispectrum(**options):
        """The one-loop term of the equilateral triangle of sides 0.1 h/Mpc.

        The angle 2 pi/3 between k1 and k2 closes the equilateral triangle.
        The call asks for epsrel = 1e-5 and epsabs = 0 on the processor.

        Arguments:
          options = further arguments of b_mmm, here n_calls.

        Returns:
          array [1] [(Mpc/h)^6].
        """
        return cudeft.b_mmm(k, k, [2.0*np.pi/3.0], LOG_P, LOG_K, CUTOFF, "1",
                            epsrel=1.0e-5, epsabs=0.0, device="cpu", **options)

    default = bispectrum()
    assert np.array_equal(default, bispectrum(n_calls=100000))
    assert not np.array_equal(default, bispectrum(n_calls=600000))


def test_defaults_are_the_chosen_settings():
    """The default accuracy is the choice of tests/settings/mcmc_settings.py.

    That program tests candidates on many cosmologies and writes its choice
    to candidates.txt, the rows whose last column is 1. In a row of p_mm or
    b_mmm, the columns 2 to 4 are epsrel, epsabs and n_calls. The defaults
    of p_mm and b_mmm must be the numbers of these rows.

    inspect.signature reads the defaults of a signature. The signature of
    p_mm has n_calls=None, so the test compares _N_CALLS_2LOOP of
    python/cudeft/__init__.py, the default of the term "2". The test fails
    if a default changes without a new run of the program. It does not
    check the chosen settings of CAMB.
    """
    chosen = {}
    with open(CANDIDATES) as file:
        for line in file:
            fields = line.split()
            if fields[0] in ("p_mm", "b_mmm") and "1" == fields[-1]:
                chosen[fields[0]] = (float(fields[1]), float(fields[2]), int(fields[3]))

    p_mm = inspect.signature(cudeft.p_mm).parameters
    assert None is p_mm["n_calls"].default
    assert 100000 == cudeft._N_CALLS_1LOOP
    assert chosen["p_mm"] == (p_mm["epsrel"].default, p_mm["epsabs"].default,
                              cudeft._N_CALLS_2LOOP)
    b_mmm = inspect.signature(cudeft.b_mmm).parameters
    assert chosen["b_mmm"] == (b_mmm["epsrel"].default, b_mmm["epsabs"].default,
                               b_mmm["n_calls"].default)


def test_default_accuracy_at_a_zero(capfd):
    """A call with the defaults reaches its error where two loops vanish.

    The two-loop term of smooth_spectrum() crosses zero near K_ZERO. There a
    relative error is out of reach, and the default epsabs decides. The call
    of the default term "2" on the processor, with the default accuracy and
    n_calls, must write nothing on stderr, and its value must be small,
    below 0.01 P_lin(K_ZERO).

    A second call with epsabs = 1e-12, which leaves only the relative
    error, must warn about its integral. It also sets n_calls = 1,000,000,
    so it stops at 32 million samples in place of the 640 million of the
    default.

    Arguments:
      capfd = the fixture of pytest that collects stdout and stderr
              (test_wrong_arguments explains it).
    """
    k = np.log([K_ZERO])
    value = cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, device="cpu")
    assert "" == capfd.readouterr().err
    assert np.abs(value[0]) < 0.01*linear(K_ZERO), value
    cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, epsabs=1.0e-12, n_calls=1000000, device="cpu")
    assert "1 of 1 integrals" in capfd.readouterr().err


# This test belongs to the group GPU (tests/README.md, section The GPU).
@needs_gpu
def test_squeezed_triangle_on_the_gpu():
    """The GPU agrees with the processor for a triangle with a short side.

    The triangle has k1 = 0.1 and k2 = 1e-3 h/Mpc at the angle 2 rad. b_mmm
    of the term "1", with epsabs = 0 and the other defaults, must agree on
    both devices within 2e-3 relative.

    The hard samples (source/cuda/README.md, section The hard samples and
    their list). A GPU that is slow in 64 bits computes the main rounds of
    the one-loop bispectrum in 32 bits, except the hard samples and the
    points of the 64-bit correction, which go to 64 bits.

    With k_min and k_max the shortest and the longest side, a sample q is
    hard if q < 0.015 k_min or q > 45 k_max (HARD_MIN_Q, HARD_MAX_Q),
    q > 200 k_min (HARD_MAX_Q_SHORT), or a squared length |k_i +- q|^2 lies
    below 5e-5 max(q^2, k_max^2) (HARD_MIN_SIDE2 of
    source/cuda/structs_cuda.h). Here k_min = 1e-3 h/Mpc, so every sample
    with q > 0.2 h/Mpc is hard.

    A change of these limits that moves this triangle by more than 2e-3
    fails the test; a smaller bias passes unseen. On a GPU that is fast in
    64 bits, every sample is computed in 64 bits, and the limits play no
    part.

    The two devices use the same points of the lattice, but not the same
    bits: the importance grid of the GPU changes in its last bits from run
    to run, and the two devices round differently (source/cuda/README.md,
    section Reproducibility).
    """
    triangle = (np.log([0.1]), np.log([1.0e-3]), [2.0], LOG_P, LOG_K, CUTOFF, "1")
    gpu = cudeft.b_mmm(*triangle, epsabs=0.0, device="gpu")
    cpu = cudeft.b_mmm(*triangle, epsabs=0.0, device="cpu")
    np.testing.assert_allclose(gpu, cpu, rtol=2.0e-3)
