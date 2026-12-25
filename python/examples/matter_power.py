"""Main example: LSST Y1 matter power spectrum EFT boost at 15 points per decade.

What this example computes
--------------------------
In the effective field theory of large-scale structure (EFTofLSS), the nonlinear
matter power spectrum is expanded as

    P(k, z) = P_lin(k, z) + D(z)^4 P_1loop(k, 0) + D(z)^6 P_2loop(k, 0) + counterterms,

and cosmological likelihood pipelines (such as Cocoa / CosmoLike for LSST Y1)
upsample the nonlinear boost factor B(k, z) = P(k, z) / P_lin(k, z) from a
coarse log-spaced k grid using splines.

This example mirrors bias_2L/python/examples/matter_power.py & all_pairs.py:
  - Runs CAMB once (camb_spectrum.py) to obtain the z = 0 linear matter power
    spectrum P_lin(k, 0), the linear growth factor D(z) = sqrt(P(k_ref,z)/P(k_ref,0))
    at REDSHIFTS = [0.0, 0.5, 1.0, 2.0], and HMCode2020 nonlinear references.
  - Calls cudeft.p_mm ONCE at z = 0 on a 15-points-per-decade grid from
    k = 0.005 to 0.5 h/Mpc (31 wavenumbers) for terms "1", "quad", and "2"
    at epsrel = 1e-3 and cutoff lambda = 10.0 h/Mpc.
  - Rescales the loop spectra to every redshift using D(z)^4 (1-loop, quad)
    and D(z)^6 (2-loop) to build the LSST Y1 boost tables B(k, z).

Output
------
  - matter_boost_tables/matter_boost_z<z>.dat  (one table per redshift)
      Columns: k [h/Mpc], P_lin, P_1loop, P_quad, P_2loop,
               boost_1loop, boost_2loop, boost_hmcode
  - matter_power.png
      Boost P(k, z) / P_lin(k, z) across redshifts compared with HMCode2020.

How to run
----------
Install cudeft with the "examples" extra (CAMB and matplotlib), then run from
this folder:

    cd python/examples
    python matter_power.py

Pass --device cpu or --device gpu to override automatic device selection.
"""

import argparse
import os
import time

import numpy as np

import cudeft
from camb_spectrum import matter_spectra


# --- 1. SETTINGS ---
REDSHIFTS = (0.0, 0.5, 1.0, 2.0)  # redshifts for D(z) rescaling and boost tables
K_MIN = 0.005                     # smallest output wavenumber [h/Mpc]
K_MAX = 0.5                       # largest output wavenumber [h/Mpc]
POINTS_PER_DECADE = 15            # 2.0 decades * 15 + 1 = 31 wavenumbers
LAMBDA_CUTOFF = 10.0              # UV cutoff Lambda [h/Mpc]
EPSREL = 1.0e-3                   # 0.1% relative accuracy
NCALLS_1LOOP = 100000
NCALLS_2LOOP = 1000000
OUTPUT_FOLDER = "matter_boost_tables"


def main():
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
    n_decades = np.log10(K_MAX / K_MIN)
    nk = int(round(n_decades * POINTS_PER_DECADE)) + 1
    k = np.geomspace(K_MIN, K_MAX, nk)
    logk_eval = np.log(k)

    # --- 3. LINEAR SPECTRUM AND GROWTH FACTOR D(z) FROM CAMB ---
    t_camb0 = time.perf_counter()
    spectra = matter_spectra(redshifts=REDSHIFTS)
    t_camb = time.perf_counter() - t_camb0

    log_klin = np.log(spectra["k"])
    log_plin_z0 = np.log(spectra["linear_z0"])
    D = spectra["D"]

    active_device = (
        ("gpu" if cudeft.has_gpu() else "cpu")
        if args.device == "auto"
        else args.device
    )
    print(
        f"cudeft main example: {nk} wavenumbers ({POINTS_PER_DECADE}/decade, "
        f"{K_MIN:g}..{K_MAX:g} h/Mpc), epsrel={EPSREL:.0e}, device={active_device}"
    )
    print(
        f"  CAMB    : {t_camb:7.3f} s  | D(z) = "
        + ", ".join(f"D({z:g})={dz:.4f}" for z, dz in zip(REDSHIFTS, D))
    )

    # --- 4. EFT LOOP TERMS AT z = 0 (EVALUATED ONCE) ---
    # Warm up the CUDA context / OpenMP thread pool before timing.
    _ = cudeft.p_mm(
        logk_eval[:1],
        1,
        log_plin_z0,
        log_klin,
        len(log_klin),
        LAMBDA_CUTOFF,
        "1",
        epsrel=1.0e-2,
        n_calls=10000,
        device=args.device,
    )

    terms = (
        ("1", NCALLS_1LOOP),
        ("quad", NCALLS_1LOOP),
        ("2", NCALLS_2LOOP),
    )
    P0_loop = {}
    cudeft_time = 0.0
    for term, ncalls in terms:
        t0 = time.perf_counter()
        P0_loop[term] = cudeft.p_mm(
            logk_eval,
            len(logk_eval),
            log_plin_z0,
            log_klin,
            len(log_klin),
            LAMBDA_CUTOFF,
            term,
            epsrel=EPSREL,
            epsabs=1.0e-12,
            epsabs_scale=True,
            n_calls=ncalls,
            device=args.device,
        )
        dt = time.perf_counter() - t0
        cudeft_time += dt
        print(f"  term {term:4s}: {dt:7.3f} s")

    print(f"  cudeft  : {cudeft_time:7.3f} s  (1-loop + quad + 2-loop)")

    # --- 5. RESCALE BY D(z)^4, D(z)^6 AND SAVE BOOST TABLES ---
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    header = (
        "k[h/Mpc]  P_lin[(Mpc/h)^3]  P_1loop  P_quad  P_2loop  "
        "boost_1loop  boost_2loop  boost_hmcode"
    )
    boosts = {}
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

        tag = f"{z:.1f}".replace(".", "p")
        table_path = os.path.join(OUTPUT_FOLDER, f"matter_boost_z{tag}.dat")
        table = np.column_stack(
            (k, P_lin_z, P_1l_z, P_q_z, P_2l_z, b_1l, b_2l, b_hmc)
        )
        np.savetxt(table_path, table, fmt="%.10e", header=header)

    print(f"The boost tables are in {OUTPUT_FOLDER}/")

    # --- 6. FIGURE ---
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
                label=f"HMCode2020 (z = {z:g})" if iz == 0 else None,
            )
        plt.xlabel(r"$k$ [$h$/Mpc]", fontsize=14)
        plt.ylabel(r"$P(k, z)\,/\,P_\mathrm{linear}(k, z)$", fontsize=14)
        plt.title(
            f"LSST Y1 EFT boost ({POINTS_PER_DECADE} pts/decade, 0.005..0.5 h/Mpc)",
            fontsize=12,
        )
        plt.xlim(K_MIN, K_MAX)
        plt.ylim(0.7, 2.2)
        plt.legend(frameon=False, fontsize=10, ncol=2)
        plt.savefig("matter_power.png", dpi=150, bbox_inches="tight")
        print("The figure is in matter_power.png")


if __name__ == "__main__":
    main()
