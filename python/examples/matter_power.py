"""Tables of the boost P/P_lin of the matter power spectrum at two loops.

What this example computes
--------------------------
Perturbation theory writes the matter power spectrum as a series in the
linear power spectrum:

    P(k, z) = P_lin(k, z) + P_1loop(k, z) + P_2loop(k, z) + counterterms.

  k        = wavenumber in h/Mpc, with h = H0/(100 km/s/Mpc).
  z        = redshift.
  P_lin    = the linear power spectrum in (Mpc/h)^3, from CAMB, a program
             that computes it from the cosmological parameters
             (camb_spectrum.py).
  P_1loop  = the one-loop correction, the term "1" of cudeft.p_mm: the
             integrals P22 + P13, with two factors P_lin.
  P_2loop  = the two-loop correction, the term "2": four integrals with
             three factors P_lin.

The boost is the ratio B(k, z) = P(k, z)/P_lin(k, z). The likelihood code of
a galaxy survey, the program that compares a model with the data, often
tabulates a boost on a coarse grid of wavenumbers and interpolates it with
splines, smooth curves made of polynomial pieces. One such survey is LSST Y1,
the first year of the Legacy Survey of Space and Time. This example writes
such tables: 31 wavenumbers, 15 per decade from 0.005 to 0.5 h/Mpc, at the
redshifts 0, 0.5, 1 and 2.

One calculation for every redshift
----------------------------------
The kernels F_n of cudeft do not depend on time. With them, the density of
order n at the redshift z is D(z)^n times its value today, where D(z) is the
linear growth factor, with D(0) = 1. A term with m factors P_lin therefore
scales as D(z)^(2m):

    P_1loop(k, z) = D(z)^4 P_1loop(k, 0),
    P_2loop(k, z) = D(z)^6 P_2loop(k, 0).

Two approximations enter. First, the kernels F_n of cudeft are those of a
universe of matter alone, which is good with a cosmological constant.
Second, the growth must not depend on k; massive neutrinos break this a
little, and the example takes D(z) at k_g = 0.005 h/Mpc. With these two,
P_1loop scales as D^4 and P_2loop as D^6, so the example calls p_mm once
for each term, with P_lin(k, 0), and rescales the results to each
redshift. D(z) comes from CAMB: D(z)^2 = P_lin(k_g, z)/P_lin(k_g, 0).

What is left out: the counterterms
----------------------------------
The loop integrals include loop momenta up to the cutoff Lambda = 10 h/Mpc.
There matter forms halos and perturbation theory fails. The counterterms of
the effective field theory (EFT) remove the effect of these momenta, with
free coefficients that an analysis fits to data (arXiv:1310.0464). The first one
adds c k^2 P_lin(k, z) with a free constant c.

The boosts of this example contain no counterterm. The term "quad" of p_mm
is P22 with one F_2 replaced by 1. Times k^2 and a free coefficient, it is
a counterterm of two loops. The example writes the term itself into the
tables, D(z)^4 times its value at z = 0, but leaves it out of the boosts.
The boosts therefore need not agree with HMCode2020, a model of the
nonlinear spectrum (see Output), and their difference can grow with k.

How to read this example
------------------------
The steps are marked in the code, with these banners:
  1. SETTINGS. The redshifts, the wavenumbers and the cutoff. The accuracy is
     the default of cudeft.p_mm.
  2. WAVENUMBERS (15 POINTS PER DECADE, 0.005 TO 0.5 h/Mpc). 31 wavenumbers
     evenly spaced in ln k.
  3. LINEAR SPECTRUM AND GROWTH FACTOR D(z) FROM CAMB. One run of CAMB.
  4. EFT LOOP TERMS AT z = 0 (EVALUATED ONCE). A short warm-up call, then
     one call of p_mm for each of the terms "1", "quad" and "2". The
     program prints the time of each call.
  5. RESCALE BY D(z)^4, D(z)^6 AND SAVE BOOST TABLES. The boosts, one table
     for each redshift.
  6. FIGURE.

Output
------
matter_boost_tables/matter_boost_z0p0.dat ... matter_boost_z2p0.dat, one
table for each redshift (z0p5 is z = 0.5). Each row holds 8 numbers:

    k [h/Mpc], P_lin, P_1loop, P_quad, P_2loop [(Mpc/h)^3],
    boost_1loop  = (P_lin + P_1loop)/P_lin,
    boost_2loop  = (P_lin + P_1loop + P_2loop)/P_lin,
    boost_hmcode = P_HMCode2020/P_lin.

P_quad is the term "quad" of p_mm, which source/README.md (section The
power spectrum at one loop) writes as 2 P_quad.

matter_power.png shows boost_2loop (solid) and boost_hmcode (dashed) at the
four redshifts, one color for each redshift. The gray line marks the boost
1, the linear spectrum. HMCode2020 (arXiv:2009.01858) is a model of the
nonlinear spectrum that was adjusted to simulations.

How to run
----------
Install cudeft with the extra "examples" (CAMB, matplotlib and SciPy).
Then, from the root of the repository:

    cd python/examples
    python matter_power.py

--device cpu or --device gpu chooses the device; the default "auto" takes
the GPU if cudeft.has_gpu() is True. --no-plot skips the figure.
"""

import argparse
import os
import time

import numpy as np

import cudeft
from camb_spectrum import matter_spectra


# --- 1. SETTINGS ---
# The loops are computed once, at z = 0, and rescaled to every redshift of
# REDSHIFTS. The wavenumbers run from K_MIN to K_MAX with POINTS_PER_DECADE
# per factor 10 of k. The accuracy of the loops, epsrel, epsabs and n_calls,
# is not set here: the defaults of cudeft.p_mm are those of a Markov chain
# Monte Carlo (MCMC), a sampler that computes the loops at thousands of
# cosmologies (README.md, section How the default accuracy was chosen).
REDSHIFTS = (0.0, 0.5, 1.0, 2.0)  # redshifts of the tables, via D(z)
K_MIN = 0.005                     # smallest output wavenumber [h/Mpc]
K_MAX = 0.5                       # largest output wavenumber [h/Mpc]
POINTS_PER_DECADE = 15            # 2.0 decades * 15 + 1 = 31 wavenumbers
LAMBDA_CUTOFF = 10.0              # cutoff Lambda: the largest loop
                                  # momentum [h/Mpc]
OUTPUT_FOLDER = "matter_boost_tables"  # the tables, in the working folder


def main():
    """Compute the loops, write the tables of the boosts and draw the figure.

    The module docstring explains the steps. The two options of the command
    line are --device (auto, cpu or gpu) and --no-plot.

    Returns:
      None. The tables go into OUTPUT_FOLDER, the figure into
      matter_power.png.

    Raises:
      the exceptions of cudeft.p_mm and of CAMB, and SystemExit from
      argparse for an unknown option.
    """
    # argparse reads the options of the command line. choices refuses any
    # other device with a message, and store_true makes --no-plot a switch:
    # args.no_plot, with the dash of the option written as an underscore, is
    # True if the option is given.
    parser = argparse.ArgumentParser(
        description="Compute LSST Y1 matter EFT boost (15 pts/decade, 0.005..0.5 h/Mpc)."
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "gpu"),
        help="Execution device (default: auto).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip writing matter_power.png.",
    )
    args = parser.parse_args()

    # --- 2. WAVENUMBERS (15 POINTS PER DECADE, 0.005 TO 0.5 h/Mpc) ---
    # K_MAX/K_MIN = 100 spans 2 decades, so nk = 2*15 + 1 = 31: both ends
    # are included. np.geomspace gives numbers with a constant ratio, here
    # 10^(1/15) = 1.166, so they are evenly spaced in ln k. p_mm takes ln k.
    n_decades = np.log10(K_MAX / K_MIN)
    nk = int(round(n_decades * POINTS_PER_DECADE)) + 1
    k = np.geomspace(K_MIN, K_MAX, nk)
    logk_eval = np.log(k)

    # --- 3. LINEAR SPECTRUM AND GROWTH FACTOR D(z) FROM CAMB ---
    # One run of CAMB gives the spectra at all redshifts on 1200 wavenumbers
    # from 1e-4 to 10 h/Mpc, evenly spaced in ln k: the kind of table that
    # p_mm requires. The table covers the smallest loop momentum, 1e-4
    # h/Mpc. Above its last row, 10 h/Mpc, p_mm continues ln P_lin as a
    # straight line in ln k, a power law. 10 h/Mpc is below k + Lambda =
    # 10.5 h/Mpc (one loop) and k + 2 Lambda = 20.5 h/Mpc (two loops), which
    # the docstring of cudeft.p_mm asks the table to cover. Above 10 h/Mpc
    # the example accepts the power law of the last row.
    #
    # The loops take P_lin of all matter at z = 0, "linear_z0", because
    # HMCode2020 also describes all matter, neutrinos included. D holds
    # D(z) for each redshift of REDSHIFTS.
    t_camb0 = time.perf_counter()
    spectra = matter_spectra(redshifts=REDSHIFTS)
    t_camb = time.perf_counter() - t_camb0

    log_klin = np.log(spectra["k"])
    log_plin_z0 = np.log(spectra["linear_z0"])
    D = spectra["D"]

    # The device that "auto" picks, for the printout only. The calls below
    # pass args.device, and p_mm makes the same choice.
    active_device = (
        ("gpu" if cudeft.has_gpu() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print(
        f"cudeft main example: {nk} wavenumbers ({POINTS_PER_DECADE}/decade, "
        f"{K_MIN:g}..{K_MAX:g} h/Mpc), device={active_device}"
    )
    print(
        f"  CAMB    : {t_camb:7.3f} s  | D(z) = "
        + ", ".join(f"D({z:g})={dz:.4f}" for z, dz in zip(REDSHIFTS, D))
    )

    # --- 4. EFT LOOP TERMS AT z = 0 (EVALUATED ONCE) ---
    # The warm-up call. On the processor, the first call of a process starts
    # the threads of OpenMP; on a GPU, it creates the CUDA context and loads
    # the GPU code. This costs time once, which the times printed below
    # should not contain. The call computes one wavenumber, the first, of
    # the one-loop term "1", so it is short. epsrel=1.0e-2 raises only the
    # relative part of the allowed error, and n_calls=10000 does not change
    # the cap of the samples: at one loop, n_calls changes it only above
    # 262,144 (README.md, FAQ What are the known limits?). Neither changes
    # what the warm-up is for: the threads and the GPU start the same way at
    # any accuracy. Its result is not used: the name _ says so.
    _ = cudeft.p_mm(
        logk_eval[:1],
        log_plin_z0,
        log_klin,
        LAMBDA_CUTOFF,
        "1",
        epsrel=1.0e-2,
        n_calls=10000,
        device=args.device,
    )

    # One call for each term, all 31 wavenumbers at once: the wavenumbers of
    # a bucket share the samples of the loop momenta (source/README.md,
    # section Buckets of wavenumbers). P0_loop[term] is the term at z = 0 at
    # each k [(Mpc/h)^3].
    P0_loop = {}
    cudeft_time = 0.0  # the time of the three calls together [s]
    for term in ("1", "quad", "2"):
        t0 = time.perf_counter()
        P0_loop[term] = cudeft.p_mm(
            logk_eval,
            log_plin_z0,
            log_klin,
            LAMBDA_CUTOFF,
            term,
            device=args.device,
        )
        dt = time.perf_counter() - t0
        cudeft_time += dt
        print(f"  term {term:4s}: {dt:7.3f} s")

    print(f"  cudeft  : {cudeft_time:7.3f} s  (1-loop + quad + 2-loop)")

    # --- 5. RESCALE BY D(z)^4, D(z)^6 AND SAVE BOOST TABLES ---
    # For each redshift:
    #   - P_lin_z: CAMB's P_lin(k, z) at the 31 wavenumbers. np.interp
    #     interpolates ln P between the rows of CAMB's table, the rule of
    #     cudeft;
    #   - P_hmc_z: HMCode2020 at the same wavenumbers, interpolated linearly
    #     in P against k; the 1200 rows are dense enough for both;
    #   - the loop terms: one loop and quad scale as D(z)^4, two loops as
    #     D(z)^6 (the module docstring);
    #   - the boosts, which contain no counterterm. boost_2loop contains the
    #     one-loop term as well.
    # np.savetxt writes the header as a first line that starts with "# ".
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    header = (
        "k[h/Mpc]  P_lin[(Mpc/h)^3]  P_1loop  P_quad  P_2loop  "
        "boost_1loop  boost_2loop  boost_hmcode"
    )
    boosts = {}  # z -> (boost_1loop, boost_2loop, boost_hmcode), for step 6
    for iz, z in enumerate(REDSHIFTS):
        dz = D[iz]
        P_lin_z = np.exp(np.interp(logk_eval, log_klin, np.log(spectra["linear"][iz])))
        P_hmc_z = np.interp(k, spectra["k"], spectra["nonlinear"][iz])

        P_1l_z = (dz**4) * P0_loop["1"]
        P_q_z = (dz**4) * P0_loop["quad"]
        P_2l_z = (dz**6) * P0_loop["2"]

        b_1l = (P_lin_z + P_1l_z) / P_lin_z
        b_2l = (P_lin_z + P_1l_z + P_2l_z) / P_lin_z
        b_hmc = P_hmc_z / P_lin_z
        boosts[z] = (b_1l, b_2l, b_hmc)

        # The name of the table: z = 0.5 gives "0p5", so the file name has a
        # single dot, before its extension.
        tag = f"{z:.1f}".replace(".", "p")
        table_path = os.path.join(OUTPUT_FOLDER, f"matter_boost_z{tag}.dat")
        table = np.column_stack(
            (k, P_lin_z, P_1l_z, P_q_z, P_2l_z, b_1l, b_2l, b_hmc)
        )
        np.savetxt(table_path, table, fmt="%.10e", header=header)

    print(f"The boost tables are in {OUTPUT_FOLDER}/")

    # --- 6. FIGURE ---
    # For each redshift, one color: the two-loop boost as a thick solid
    # line and HMCode2020 as a thin dashed line. Only the first dashed line
    # gets a legend entry, which stands for all four. matplotlib is imported
    # here, so --no-plot runs without it.
    #
    # The legend and the title say "EFT", but the curves are the loops
    # without counterterms (the module docstring, section What is left out:
    # the counterterms).
    if not args.no_plot:
        import matplotlib.pyplot as plt

        colors = ["#0072B2", "#E69F00", "#CC79A7", "#56B4E9"]
        plt.rcParams["font.family"] = "STIXGeneral"
        plt.rcParams["mathtext.fontset"] = "stix"
        plt.figure(figsize=(6.4, 4.4))
        plt.axhline(1.0, color="gray", linewidth=0.8)
        for iz, z in enumerate(REDSHIFTS):
            b_1l, b_2l, b_hmc = boosts[z]
            c = colors[iz % len(colors)]
            plt.semilogx(
                k, b_2l, color=c, linewidth=2.2, label=f"2-loop EFT (z = {z:g})"
            )
            plt.semilogx(
                k,
                b_hmc,
                color=c,
                linewidth=1.2,
                linestyle="--",
                label="HMCode2020 (dashed)" if iz == 0 else None,
            )
        plt.xlabel(r"$k$ [$h$/Mpc]", fontsize=14)
        plt.ylabel(r"$P(k, z)\,/\,P_\mathrm{linear}(k, z)$", fontsize=14)
        plt.title(
            f"LSST Y1 EFT boost ({POINTS_PER_DECADE} pts/decade, 0.005..0.5 h/Mpc)",
            fontsize=12,
        )
        plt.xlim(K_MIN, K_MAX)
        plt.ylim(0.7, 3.1)
        plt.legend(frameon=False, fontsize=10, ncol=2)
        plt.savefig("matter_power.png", dpi=150, bbox_inches="tight")
        print("The figure is in matter_power.png")


# The block runs only when the file is started as a program, not when another
# file imports it.
if __name__ == "__main__":
    main()
