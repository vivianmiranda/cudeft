"""Choose the default accuracy settings of cudeft: those of an MCMC.

An MCMC evaluates the loops at thousands of cosmologies. This program finds
the cheapest settings with which every loop integral is accurate in the whole
region that such a chain explores. Its choice is the default of cudeft.p_mm,
cudeft.b_mmm and matter_spectra (python/examples/camb_spectrum.py).

The program works in five steps, marked in main():
  1. REGION. A forecast of LSST Y1 (fisher_lsst_y1.txt), times wide priors
     from Planck and from big-bang nucleosynthesis (BBN), gives a Gaussian
     posterior of five cosmological parameters.
  2. COSMOLOGIES. 100 cosmologies inside the 95% region of the posterior,
     half of them on its surface, and 25 broad ones, drawn from the whole
     range of the priors.
  3. CAMB. The settings of CAMB, tested with the loops themselves.
  4. POWER SPECTRUM. The settings of p_mm for the terms "1", "quad" and "2".
  5. BISPECTRUM. The settings of b_mmm for the term "1".

The rule of steps 3 to 5. The candidates stand in a fixed order, from the
fewest to the most samples. The program computes each candidate at every
cosmology and compares it with a reference that has much smaller errors. It
chooses the first candidate for which, at each of the 100 cosmologies of the
95% region,
  - the largest error of any wavenumber or triangle is below TOLERANCE;
  - no integral stops at the largest number of samples.
The broad cosmologies and the times are written down, but they choose
nothing.

How to run
----------
The program needs cudeft with the extra "examples" (CAMB) and an NVIDIA GPU,
because it computes about 1500 two-loop spectra. In this folder,

    python mcmc_settings.py

writes candidates.txt (one row for each candidate) and points.txt (one row
for each cosmology) into the folder where it starts. plot_mcmc_settings.py
draws the figures from these two files. --device cpu runs it on the
processor.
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
CAMB_REFERENCE = (2.0, 100)
# p_mm and b_mmm: (epsrel, epsabs, n_calls). The n_calls of p_mm is that of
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
# The references, as arguments of p_mm and b_mmm. They allow 5 times
# smaller errors than the choice, or less. Near the zero of the two-loop
# term, some of their integrals stop at the largest number of samples, 1.3
# billion; count_missed keeps the warnings about them off the screen.
P_REFERENCE = {"epsrel": 2.0e-4, "epsabs": 1.0e-4, "n_calls": 40000000}
B_REFERENCE = {"epsrel": 1.0e-4, "epsabs": 2.0e-5, "n_calls": 8000000}
CAMB_EVERY = 10  # step 3 uses one of 10 cosmologies of the 95% region


# ---------------------------------------------------------------------------
# The linear spectrum
# ---------------------------------------------------------------------------

def spectra_of(x, camb_settings):
    """Run CAMB for one cosmology at redshift 0.

    Arguments:
      x             = the cosmology [5].
      camb_settings = (AccuracyBoost, k_per_logint).

    Returns:
      dictionary with
        log_k, log_p = the table of the linear spectrum for cudeft;
        nonlinear    = P(k) of HMCode2020 at K_EVAL [(Mpc/h)^3];
        sigma8       = the standard deviation of the linear density contrast
                       in spheres of the radius 8 Mpc/h;
        seconds      = the time of the call.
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
    # sigma_8^2 = integral of d ln k k^3 P(k)/(2 pi^2) W(8 k)^2 with the
    # Fourier transform W of the sphere. The rows are evenly spaced in ln k,
    # and the integrand vanishes at both ends, so the sum of the rows times
    # the step is the trapezoidal rule.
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

    Arguments:
      calculate = a function without arguments.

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

    n_calls applies to the term "2".

    Returns:
      dictionary term -> array [31].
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
    counterterm. The error of each is divided by the nonlinear spectrum of
    HMCode2020, because with their counterterms the loops describe this
    spectrum. The sum of the loops alone is no useful scale: without
    counterterms it can vanish.

    Returns:
      the largest error over both sums and all wavenumbers [%].
    """
    both = loops["1"] + loops["2"] - reference["1"] - reference["2"]
    quad = loops["quad"] - reference["quad"]
    return 100.0*np.max(np.maximum(np.abs(both), np.abs(quad))/nonlinear)


def triangles():
    """The triangles of the bispectrum test.

    Returns:
      tuple (ln k1, ln k2, angle between k1 and k2) of arrays [112].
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
    """The one-loop term of b_mmm at every triangle for one linear spectrum."""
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
    """The largest error of the bispectrum, in percent of B_tree + B_1loop."""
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

    Arguments:
      rows       = list of the rows of candidates.txt, extended here.
      name       = "camb", "p_mm" or "b_mmm".
      candidates = the settings, in the order of the test.
      errors, missed, seconds = arrays [candidates, cosmologies]. The first
                   nregion cosmologies lie in the 95% region, the others are
                   the broad ones.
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
    """Run the five steps of the module docstring and write the two files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    device = parser.parse_args().device
    rng = np.random.default_rng(SEED)
    rows = []

    # --- 1. REGION ---
    forecast = read_forecast()
    center, covariance = posterior(forecast)
    for i, name in enumerate(NAMES):
        print(f"{name:7s} {center[i]:8.5f} +- {np.sqrt(covariance[i, i]):.5f}")

    # --- 2. COSMOLOGIES ---
    # CAMB runs once for each cosmology of the 95% region. A broad one counts
    # only if its sigma_8 lies in SIGMA8_BROAD, so it needs CAMB first.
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
    # P_REFERENCE. The samples of cudeft are the same for every spectrum, so
    # the difference of two almost equal spectra contains little noise.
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
