"""Choose the default accuracy settings of cudeft: those of an MCMC.

A Markov chain Monte Carlo (MCMC) draws cosmological parameters, here called
cosmologies, with a frequency proportional to their posterior probability,
and evaluates the loops at thousands of them.

This program finds, in a fixed order of candidates, the first settings with
which every loop integral is accurate in the whole region that such a chain
explores. Its choice is the default of cudeft.p_mm, cudeft.b_mmm and
matter_spectra (python/examples/camb_spectrum.py). README.md explains the
choice (section How the default accuracy was chosen).

The program works in five steps, marked in main():
  1. REGION. A forecast of LSST Y1 (fisher_lsst_y1.txt), times priors from
     Planck, 5 times wider than the errors of Planck, and from big-bang
     nucleosynthesis (BBN), gives a Gaussian posterior of five cosmological
     parameters. Its 95% region is the ellipsoid around the center that
     holds 95% of the probability.
  2. COSMOLOGIES. 100 cosmologies inside the 95% region of the posterior,
     half of them on its surface, and 25 broad ones: A_s, n_s, H0 and
     Omega_m uniform in the range of the priors of the LSST Y1 analysis,
     Omega_b h^2 from the prior of BBN, each kept only if its sigma_8 lies
     between 0.6 and 1 (region.py).
  3. CAMB. The settings of CAMB, tested with the loops themselves.
  4. POWER SPECTRUM. The settings of p_mm for the terms "1", "quad" and "2".
  5. BISPECTRUM. The settings of b_mmm for the term "1".

The rule of steps 3 to 5. The program tests the candidates of each step in
the fixed order of its lists CAMB_CANDIDATES, P_CANDIDATES and
B_CANDIDATES. Down the list of CAMB, k_per_logint and then AccuracyBoost
grow. Down that of p_mm, epsabs never grows and n_calls never falls. That
of b_mmm lowers epsabs at epsrel = 1e-3, and then epsrel.

The order is not one of cost: in candidates.txt the fifth candidate of
b_mmm has a shorter median time than the fourth.

The program computes each candidate at the cosmologies of the step and
compares it with a reference that has much smaller errors. It chooses the
first candidate for which, at each cosmology of the 95% region that the
step computes,
  - the largest error of any wavenumber or triangle (error_p and error_b)
    is below TOLERANCE;
  - no integral stops at the largest number of samples.

Steps 4 and 5 compute all 100 cosmologies of the 95% region. Step 3
computes every tenth of them (CAMB_EVERY), and it counts no missed
integrals, so only its first condition can fail. The broad cosmologies and
the times are written down, but they choose nothing.

How to run
----------
The program needs cudeft with the extra "examples" (CAMB). It runs on the
GPU by default, because it computes about 1,050 two-loop spectra of 31
wavenumbers; --device cpu runs it on the processor. In this folder,
tests/settings,

    python mcmc_settings.py

writes candidates.txt (one row for each candidate) and points.txt (one row
for each cosmology), and prints its choice next to the defaults of the
installed package. It opens the two files by their bare names, so they go
into the working folder, the folder where the program starts.

plot_mcmc_settings.py draws the figures from the two files of its own
folder, tests/settings. Started in another folder, this program writes its
two files there and leaves those of tests/settings as they are, so the
figures show the files of the repository.
"""

import argparse
import inspect
import os
import re
import sys
import tempfile
import time

import numpy as np

import cudeft

# The folder of this file, tests/settings. matter_spectra lives in
# python/examples of the repository, which is not part of the package, so
# its folder goes first in sys.path, the list of folders where import looks.
# region.py lies next to this file, in the folder that Python puts first in
# sys.path when it runs the program.
FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(FOLDER, "..", "..", "python", "examples"))
from camb_spectrum import matter_spectra  # noqa: E402 (needs the path above)
from region import (  # noqa: E402
    N_BROAD,
    N_REGION,
    NAMES,
    SEED,
    SIGMA8_BROAD,
    draw_broad,
    draw_region,
    posterior,
    read_forecast,
)


# --- SETTINGS OF THE TEST ---
# The integrals. p_mm: the 31 wavenumbers of the main example. b_mmm: every
# pair k1 >= k2 of SIDES with four angles between k1 and k2, from almost
# parallel over equilateral (2 pi/3 for k1 = k2) to almost opposite.
K_EVAL = np.geomspace(0.005, 0.5, 31)             # [h/Mpc]
SIDES = (0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3)   # [h/Mpc]
ANGLES = (0.3, 1.2, 2.0*np.pi/3.0, 2.8)           # [rad]
CUTOFF = 10.0                                     # Lambda [h/Mpc]

TOLERANCE = 0.1  # largest error [%], see error_p and error_b

# The candidates, in the order of the test.
# CAMB: (AccuracyBoost, k_per_logint).
CAMB_CANDIDATES = (
    (1.05, 10),
    (1.05, 20),
    (1.05, 50),
    (1.5, 50),
)
CAMB_REFERENCE = (2.0, 100)  # the reference of step 3, the same pair
# p_mm and b_mmm: (epsrel, epsabs, n_calls), with epsabs in units of
# P_lin(k) or |B_tree| (epsabs_scale=True). The n_calls of p_mm is that of
# the term "2"; the terms "1" and "quad" keep the default of 100,000.
P_CANDIDATES = (
    (1.0e-3, 5.0e-3, 10000000),
    (1.0e-3, 2.0e-3, 10000000),
    (1.0e-3, 1.0e-3, 10000000),
    (1.0e-3, 5.0e-4, 10000000),
    (1.0e-3, 5.0e-4, 20000000),
    (1.0e-3, 2.0e-4, 20000000),
    (1.0e-3, 2.0e-4, 80000000),
)
B_CANDIDATES = (
    (1.0e-3, 2.0e-3, 100000),
    (1.0e-3, 1.0e-3, 100000),
    (1.0e-3, 5.0e-4, 100000),
    (1.0e-3, 2.0e-4, 100000),
    (5.0e-4, 5.0e-4, 100000),
    (5.0e-4, 2.0e-4, 100000),
    (2.0e-4, 2.0e-4, 1000000),
)
# The references, as arguments of p_mm and b_mmm. They ask for errors at
# least 5 times smaller than the chosen settings: epsrel and epsabs 5 times
# smaller for p_mm, and epsrel 5 and epsabs 25 times smaller for b_mmm.
# Near the zero of the two-loop term, some integrals of P_REFERENCE stop at
# its largest number of samples, 1.3 billion (32 times its n_calls);
# count_missed keeps the warnings about them off the screen.
P_REFERENCE = {"epsrel": 2.0e-4, "epsabs": 1.0e-4, "n_calls": 40000000}
B_REFERENCE = {"epsrel": 1.0e-4, "epsabs": 2.0e-5, "n_calls": 8000000}
CAMB_EVERY = 10  # step 3 uses every 10th cosmology of the 95% region


# ---------------------------------------------------------------------------
# The linear spectrum
# ---------------------------------------------------------------------------

def spectra_of(x, camb_settings):
    """Run CAMB for one cosmology at redshift 0.

    matter_spectra takes the sum of the neutrino masses of its default,
    0.06 eV, and returns 1200 rows from 1e-4 to 10 h/Mpc, evenly spaced in
    ln k.

    Arguments:
      x             = the cosmology [5], in the order of NAMES: As_1e9, ns,
                      H0, omegab, omegam.
      camb_settings = (AccuracyBoost, k_per_logint).

    Returns:
      dictionary with
        log_k, log_p = the table of the linear spectrum at z = 0 for cudeft:
                       ln k, k in h/Mpc, and ln P, P in (Mpc/h)^3 [1200];
        nonlinear    = P(k) of HMCode2020 at K_EVAL, interpolated linearly
                       in k [31] [(Mpc/h)^3];
        sigma8       = the standard deviation of the linear density contrast
                       in spheres of the radius 8 Mpc/h at z = 0;
        seconds      = the time of the call of CAMB [s].
    """
    start = time.perf_counter()
    spectra = matter_spectra(
        redshifts=0.0,
        As_1e9=x[0],
        ns=x[1],
        H0=x[2],
        omegab=x[3],
        omegam=x[4],
        accuracy_boost=camb_settings[0],
        k_per_logint=camb_settings[1],
    )
    seconds = time.perf_counter() - start
    k = spectra["k"]
    log_k = np.log(k)
    # sigma_8^2 = integral of d ln k k^3 P(k)/(2 pi^2) W(8 k)^2, k in h/Mpc,
    # with W(y) = 3 (sin y - y cos y)/y^3, the Fourier transform of the
    # sphere. The rows are evenly spaced in ln k, and the integrand nearly
    # vanishes at both ends, so the sum of the rows times the step is the
    # trapezoidal rule.
    y = 8.0*k
    window = 3.0*(np.sin(y) - y*np.cos(y))/y**3
    integrand = k**3*spectra["linear"]/(2.0*np.pi**2)*window**2
    return {
        "log_k": log_k,
        "log_p": np.log(spectra["linear"]),
        "nonlinear": np.interp(K_EVAL, k, spectra["nonlinear"]),
        "sigma8": np.sqrt(np.sum(integrand)*(log_k[1] - log_k[0])),
        "seconds": seconds,
    }


# ---------------------------------------------------------------------------
# The calls of cudeft
# ---------------------------------------------------------------------------

def count_missed(calculate):
    """Call a function and count the integrals that missed their error.

    cudeft writes one line on stderr if integrals of a call reached the
    largest number of samples before their allowed error: "cudeft: 2 of 31
    integrals reached ...". The compiled code writes it, so the function
    points the file descriptor 2, stderr, to a temporary file during the
    call, and reads the numbers from there.

    os.dup(2) keeps a copy of the descriptor of stderr, os.dup2(a, 2) makes
    descriptor 2 point where a points, and the block finally puts stderr
    back, also after an error. The numbers of all lines of the call are
    added.

    Arguments:
      calculate = a function without arguments, such as a lambda that wraps
                  a call of loops_p or loop_b.

    Returns:
      tuple (its result, the seconds of the call, the missed integrals).
    """
    with tempfile.TemporaryFile() as file:
        stderr = os.dup(2)
        os.dup2(file.fileno(), 2)
        try:
            start = time.perf_counter()
            result = calculate()
            seconds = time.perf_counter() - start
        finally:
            os.dup2(stderr, 2)
            os.close(stderr)
        file.seek(0)
        lines = file.read().decode()
    missed = sum(int(n) for n in re.findall(r"cudeft: (\d+) of \d+ integrals", lines))
    return result, seconds, missed


def loops_p(spectra, device, epsrel, epsabs, n_calls):
    """The terms of p_mm at K_EVAL for one linear spectrum.

    n_calls applies to the term "2"; "1" and "quad" take the default
    100,000 (n_calls=None). epsabs is in units of P_lin(k)
    (epsabs_scale=True).

    Arguments:
      spectra = a dictionary of spectra_of, for its table log_k, log_p.
      device  = "gpu" or "cpu".
      epsrel  = the allowed relative error.
      epsabs  = the allowed absolute error, in units of P_lin(k).
      n_calls = the limit of samples of the term "2".

    Returns:
      dictionary term -> array [31] [(Mpc/h)^3], for "1", "quad" and "2".
    """
    loops = {}
    for term in ("1", "quad", "2"):
        loops[term] = cudeft.p_mm(
            np.log(K_EVAL),
            spectra["log_p"],
            spectra["log_k"],
            CUTOFF,
            term,
            epsrel=epsrel,
            epsabs=epsabs,
            epsabs_scale=True,
            n_calls=n_calls if "2" == term else None,
            device=device,
        )
    return loops


def error_p(loops, reference, nonlinear):
    """The largest error of the power spectrum, in percent of P(k).

    Two sums enter a model: P_1loop + P_2loop, and the shape quad of a
    counterterm, which a fit gives its own coefficient. The error of each is
    divided by the nonlinear spectrum of HMCode2020, because with their
    counterterms the loops describe this spectrum. The sum of the loops
    alone is no useful scale: without counterterms it can vanish.

    The result is the error e of README.md (section The rule and the
    choice):

        e = max_k max(|dP_1loop + dP_2loop|, |dP_quad|)/P_HMCode2020(k),

    with d the candidate minus the reference. In step 3 the term "1" of both
    holds the linear spectrum as well, because CAMB changes it too.

    Arguments:
      loops     = the terms of the candidate, a dictionary of loops_p.
      reference = the terms of the reference, the same form.
      nonlinear = P(k) of HMCode2020 at K_EVAL [31] [(Mpc/h)^3].

    Returns:
      the largest error over both sums and all wavenumbers [%].
    """
    both = loops["1"] + loops["2"] - reference["1"] - reference["2"]
    quad = loops["quad"] - reference["quad"]
    return 100.0*np.max(np.maximum(np.abs(both), np.abs(quad))/nonlinear)


def triangles():
    """The triangles of the bispectrum test.

    Every pair k1 >= k2 of the 7 SIDES, 28 pairs, with each of the 4
    ANGLES between the vectors k1 and k2: 112 triangles. The order: k1 as
    the outer loop, then k2, then the angle.

    Returns:
      tuple (ln k1, ln k2, angle between k1 and k2) of arrays [112], k in
      h/Mpc and the angle in rad.
    """
    rows = []
    for k1 in SIDES:
        for k2 in SIDES:
            if k2 > k1:
                continue
            for angle in ANGLES:
                rows.append((np.log(k1), np.log(k2), angle))
    return tuple(np.array(rows).T)


def loop_b(spectra, device, epsrel, epsabs, n_calls):
    """The one-loop term of b_mmm at every triangle for one linear spectrum.

    epsabs is in units of |B_tree| of each triangle (epsabs_scale=True).

    Arguments:
      spectra = a dictionary of spectra_of, for its table log_k, log_p.
      device  = "gpu" or "cpu".
      epsrel  = the allowed relative error.
      epsabs  = the allowed absolute error, in units of |B_tree|.
      n_calls = the limit of samples.

    Returns:
      B_1loop at the triangles of triangles() [112] [(Mpc/h)^6].
    """
    return cudeft.b_mmm(
        *triangles(),
        spectra["log_p"],
        spectra["log_k"],
        CUTOFF,
        "1",
        epsrel=epsrel,
        epsabs=epsabs,
        epsabs_scale=True,
        n_calls=n_calls,
        device=device,
    )


def error_b(loop, reference, tree):
    """The largest error of the bispectrum, in percent of B_tree + B_1loop.

    The error of a triangle is |B_1loop - B_1loop,ref|/|B_tree + B_1loop,ref|,
    with the reference as B_1loop in the scale.

    Arguments:
      loop      = B_1loop of the candidate [112] [(Mpc/h)^6].
      reference = B_1loop of the reference [112] [(Mpc/h)^6].
      tree      = B_tree of the triangles [112] [(Mpc/h)^6].

    Returns:
      the largest error over the triangles [%].
    """
    return 100.0*np.max(np.abs(loop - reference)/np.abs(tree + reference))


# ---------------------------------------------------------------------------
# The choice
# ---------------------------------------------------------------------------

def choose(candidates, errors, missed):
    """Choose the first candidate that passes in the whole 95% region.

    Arguments:
      candidates = the settings, in the order of the test.
      errors     = the largest error [%] [candidates, cosmologies].
      missed     = the missed integrals [candidates, cosmologies].

    Returns:
      the index of the chosen candidate, or -1 if none passes.
    """
    for i in range(len(candidates)):
        if np.max(errors[i]) < TOLERANCE and 0 == np.sum(missed[i]):
            return i
    return -1


def report(rows, name, candidates, errors, missed, seconds, nregion):
    """Choose a candidate, print the table, and keep its rows for the file.

    One row of the table: the test, the three settings ("-" for the
    missing third one of CAMB), the largest and the median error of the
    95% region and its number of cosmologies with a missed integral, the
    largest error and the number of such cosmologies of the broad ones
    ("-" without broad ones), the median and the largest time of the 95%
    region [ms], and 1 for the chosen candidate.

    Arguments:
      rows       = list of the rows of candidates.txt, extended here.
      name       = "camb", "p_mm" or "b_mmm".
      candidates = the settings, in the order of the test.
      errors, missed, seconds = arrays [candidates, cosmologies]. The first
                   nregion cosmologies lie in the 95% region, the others are
                   the broad ones. For CAMB, seconds holds the time of CAMB.
      nregion    = the number of cosmologies of the 95% region.

    Returns:
      the chosen settings.

    Raises:
      SystemExit if no candidate passes, after the table is printed.
    """
    chosen = choose(candidates, errors[:, :nregion], missed[:, :nregion])
    print(f"\n{name}: largest error [%], cosmologies with a missed integral, time [ms]")
    for i, settings in enumerate(candidates):
        region = errors[i, :nregion]
        broad = errors[i, nregion:]
        milliseconds = 1.0e3*seconds[i, :nregion]
        row = (
            name,
            f"{settings[0]:g}",
            f"{settings[1]:g}",
            f"{settings[2]:d}" if 3 == len(settings) else "-",
            f"{np.max(region):.4f}",
            f"{np.median(region):.4f}",
            f"{np.count_nonzero(missed[i, :nregion]):d}",
            f"{np.max(broad):.4f}" if len(broad) else "-",
            f"{np.count_nonzero(missed[i, nregion:]):d}" if len(broad) else "-",
            f"{np.median(milliseconds):.1f}",
            f"{np.max(milliseconds):.1f}",
            f"{1 if chosen == i else 0:d}",
        )
        rows.append(row)
        print("  " + " ".join(f"{entry:>9s}" for entry in row[1:]))
    if -1 == chosen:
        sys.exit(f"No candidate of {name} reaches {TOLERANCE}% without missed integrals")
    print(f"  chosen: {candidates[chosen]}", flush=True)
    return candidates[chosen]


def main():
    """Run the five steps of the module docstring and write the two files.

    The files candidates.txt and points.txt go into the working folder.

    Raises:
      SystemExit if no candidate of a step passes (report), or if the
      choice of CAMB is not CAMB_CANDIDATES[-1], whose spectra the other
      steps use.
    """
    # The option --device; argparse takes the first line of the module
    # docstring as the description of the program.
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    device = parser.parse_args().device
    rng = np.random.default_rng(SEED)
    rows = []  # the rows of candidates.txt, filled by report

    # --- 1. REGION ---
    # The center [5] and the covariance [5, 5] of the Gaussian posterior.
    # The loop prints the center and the standard deviation of each
    # parameter.
    forecast = read_forecast()
    center, covariance = posterior(forecast)
    for i, name in enumerate(NAMES):
        print(f"{name:7s} {center[i]:8.5f} +- {np.sqrt(covariance[i, i]):.5f}")

    # --- 2. COSMOLOGIES ---
    # CAMB runs once for each cosmology of the 95% region. A broad one counts
    # only if its sigma_8 lies in SIGMA8_BROAD, so it needs CAMB first. The
    # while loop draws broad cosmologies until N_BROAD of them count.
    #
    # The list cosmologies then holds the N_REGION cosmologies of the 95%
    # region first and the broad ones after them, and spectra their tables.
    # Steps 2, 4 and 5 use the last CAMB candidate; step 3 checks that it is
    # the choice.
    camb_settings = CAMB_CANDIDATES[-1]
    cosmologies, distances = draw_region(center, covariance, forecast, rng)
    cosmologies = list(cosmologies)
    spectra = [spectra_of(x, camb_settings) for x in cosmologies]
    while len(cosmologies) < N_REGION + N_BROAD:
        x = draw_broad(forecast, rng)
        candidate = spectra_of(x, camb_settings)
        if SIGMA8_BROAD[0] <= candidate["sigma8"] <= SIGMA8_BROAD[1]:
            cosmologies.append(x)
            spectra.append(candidate)
    ncosmo = len(cosmologies)
    print(f"{ncosmo} cosmologies, {N_REGION} of them in the 95% region", flush=True)
    # The first calculation on a GPU also starts CUDA. This call keeps the
    # start out of the times.
    loops_p(spectra[0], device, 1.0e-2, 1.0e-2, 100000)

    # --- 3. CAMB ---
    # The loops of each candidate and of CAMB_REFERENCE use the settings of
    # P_REFERENCE. Every spectrum meets the same lattice points of cudeft,
    # and two almost equal spectra get almost the same importance grid, so
    # the difference of their loops contains little noise of the
    # integration.
    #
    # One iteration of the outer loop is one cosmology of the subset: the
    # spectra of CAMB_REFERENCE and their loops, then those of each CAMB
    # candidate. count_missed takes a function without arguments: the
    # lambda wraps the call, and count_missed calls it at once, so it sees
    # the current exact or table. This step runs CAMB again for each
    # setting; it does not use the spectra of step 2.
    subset = range(0, N_REGION, CAMB_EVERY)
    shape = (len(CAMB_CANDIDATES), len(subset))
    errors = np.zeros(shape)
    seconds = np.zeros(shape)
    for j, n in enumerate(subset):
        exact = spectra_of(cosmologies[n], CAMB_REFERENCE)
        p_exact = np.exp(np.interp(np.log(K_EVAL), exact["log_k"], exact["log_p"]))
        exact_loops, _, _ = count_missed(lambda: loops_p(exact, device, **P_REFERENCE))
        exact_loops["1"] += p_exact
        for i, settings in enumerate(CAMB_CANDIDATES):
            table = spectra_of(cosmologies[n], settings)
            loops, _, _ = count_missed(lambda: loops_p(table, device, **P_REFERENCE))
            # The linear spectrum joins the sum, because CAMB changes it too.
            loops["1"] += np.exp(
                np.interp(np.log(K_EVAL), table["log_k"], table["log_p"])
            )
            errors[i, j] = error_p(loops, exact_loops, exact["nonlinear"])
            seconds[i, j] = table["seconds"]
    chosen = report(rows, "camb", CAMB_CANDIDATES, errors, np.zeros(shape, dtype=int),
                    seconds, len(subset))
    if chosen != camb_settings:
        sys.exit("The other steps used CAMB_CANDIDATES[-1], not the chosen settings")

    # --- 4. POWER SPECTRUM ---
    # Arrays [candidates, cosmologies]. One iteration of the outer loop is
    # one cosmology, the region first and the broad ones after: the loops of
    # P_REFERENCE, then every candidate with its time and its missed
    # integrals. *settings unpacks (epsrel, epsabs, n_calls) into the
    # arguments of loops_p.
    shape = (len(P_CANDIDATES), ncosmo)
    p_errors = np.zeros(shape)
    p_missed = np.zeros(shape, dtype=int)
    p_seconds = np.zeros(shape)
    for j, table in enumerate(spectra):
        reference, _, _ = count_missed(lambda: loops_p(table, device, **P_REFERENCE))
        for i, settings in enumerate(P_CANDIDATES):
            loops, p_seconds[i, j], p_missed[i, j] = count_missed(
                lambda: loops_p(table, device, *settings)
            )
            p_errors[i, j] = error_p(loops, reference, table["nonlinear"])
    p_chosen = report(rows, "p_mm", P_CANDIDATES, p_errors, p_missed, p_seconds,
                      N_REGION)

    # --- 5. BISPECTRUM ---
    # As step 4, for the one-loop term at the 112 triangles. The tree level,
    # a formula without an integral, sets the scale of error_b.
    shape = (len(B_CANDIDATES), ncosmo)
    b_errors = np.zeros(shape)
    b_missed = np.zeros(shape, dtype=int)
    b_seconds = np.zeros(shape)
    for j, table in enumerate(spectra):
        tree = cudeft.b_mmm(*triangles(), table["log_p"], table["log_k"], CUTOFF, "0")
        reference, _, _ = count_missed(lambda: loop_b(table, device, **B_REFERENCE))
        for i, settings in enumerate(B_CANDIDATES):
            loop, b_seconds[i, j], b_missed[i, j] = count_missed(
                lambda: loop_b(table, device, *settings)
            )
            b_errors[i, j] = error_b(loop, reference, tree)
    b_chosen = report(rows, "b_mmm", B_CANDIDATES, b_errors, b_missed, b_seconds,
                      N_REGION)

    # --- THE FILES ---
    # A bare file name opens the file in the working folder, the folder
    # where the program started (the module docstring, How to run).
    # candidates.txt: one row for each candidate of the three steps, in the
    # columns of its header.
    with open("candidates.txt", "w") as file:
        file.write(
            "# The candidates of mcmc_settings.py, in the order of the test.\n"
            "# setting1 to setting3: AccuracyBoost and k_per_logint (camb), or epsrel,\n"
            "# epsabs and n_calls (p_mm, where n_calls is that of the term 2, and\n"
            "# b_mmm). region: the cosmologies of the 95% region; broad: those of the\n"
            "# whole range of the priors. missed: the number of cosmologies with an\n"
            "# integral that reached the largest number of samples. The times are\n"
            "# those of one cosmology in the 95% region.\n"
            "# test setting1 setting2 setting3 region_max_error[%] region_median_error[%] "
            "region_missed broad_max_error[%] broad_missed median_time[ms] "
            "max_time[ms] chosen\n"
        )
        for row in rows:
            file.write(" ".join(row) + "\n")
    # points.txt: one row for each cosmology. np.column_stack puts the
    # arrays side by side, one column for a 1D array and one for each column
    # of a 2D array: broad (0 or 1), r2 (NaN for the broad cosmologies), the
    # 5 parameters, sigma_8, the errors of the chosen settings, then the
    # errors of the 7 candidates of p_mm, their missed integrals and their
    # times [ms], each group in the order of candidates.txt.
    p_index = P_CANDIDATES.index(p_chosen)
    b_index = B_CANDIDATES.index(b_chosen)
    distances = np.append(distances, np.full(ncosmo - N_REGION, np.nan))
    columns = np.column_stack((
        np.arange(ncosmo) >= N_REGION,
        distances,
        np.array(cosmologies),
        [table["sigma8"] for table in spectra],
        p_errors[p_index],
        b_errors[b_index],
        p_errors.T,
        p_missed.T,
        1.0e3*p_seconds.T,
    ))
    np.savetxt(
        "points.txt",
        columns,
        fmt="%.6g",
        header="The cosmologies of mcmc_settings.py, one in each row.\n"
        "broad = 0 inside the 95% region, 1 from the whole range of the priors.\n"
        "r2 = squared distance from the center of the posterior in standard\n"
        "deviations. p_error and b_error = largest errors [%] of p_mm and b_mmm\n"
        "with the chosen settings. Then, for each candidate of p_mm in the order\n"
        "of candidates.txt: the largest error [%], the number of missed integrals,\n"
        "and the time [ms].\n"
        "broad r2 " + " ".join(NAMES) + " sigma8 p_error b_error "
        + " ".join(f"error{i}" for i in range(len(P_CANDIDATES))) + " "
        + " ".join(f"missed{i}" for i in range(len(P_CANDIDATES))) + " "
        + " ".join(f"ms{i}" for i in range(len(P_CANDIDATES))),
    )

    # The choice against the defaults of the installed package.
    p_arguments = inspect.signature(cudeft.p_mm).parameters
    p_default = (p_arguments["epsrel"].default, p_arguments["epsabs"].default,
                 cudeft._N_CALLS_2LOOP)
    b_arguments = inspect.signature(cudeft.b_mmm).parameters
    b_default = (b_arguments["epsrel"].default, b_arguments["epsabs"].default,
                 b_arguments["n_calls"].default)
    print(f"\np_mm : chosen {p_chosen}, default of the package {p_default}")
    print(f"b_mmm: chosen {b_chosen}, default of the package {b_default}")


if __name__ == "__main__":
    main()
