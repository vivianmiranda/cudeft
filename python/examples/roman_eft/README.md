# Roman cosmic-shear two-loop EFT PCA forecast

This folder reproduces the main weak-lensing results of Saraivanov, Rubira,
Miranda & Eifler ([arXiv:2603.13031](https://arxiv.org/abs/2603.13031),
*"Towards the Two-Loop EFTofLSS in Galaxy Lensing Surveys"*) using `cudeft` for
the one-loop, quadratic counterterm, and two-loop matter power spectra together
with the standalone pip interface of `cosmolike-core` — without CoCoA.

The scripts construct a smooth nine-node cubic B-spline counterterm basis in
redshift, project it onto data-driven principal components (PCs) per
$`(\alpha, k_{\mathrm{UV}})`$ scale cut, calibrate conservative simulation-based
priors from the 11 hydrodynamical feedback tables compiled into
`cosmolike-core`, verify Fisher figure-of-merit (FoM) convergence using Eq. (86)
and Table 16 of the Fisher machinery notes, and reproduce Fig. 5 (UV–IR angular
scale cuts) and Fig. 7 (Roman cosmic-shear $`\chi^2(k_{\mathrm{UV}})`$ across
Dark Matter, BAHAMAS, and OWLS-AGN).

# Table of contents
1. [Overview](#overview)
2. [Prerequisites and standalone pip setup](#install)
3. [Running the scripts](#run)
4. [Fisher FoM convergence exercise (Eq. 86 and Table 16)](#fom_exercise)
    1. [The Eq. (86) noise budget](#eq86_formula)
    2. [Roman accuracy ladder and step-size stability](#fom_ladder)
    3. [Per-column Table 16 breakdown](#table16_columns)
    4. [Verification on the EFT Fisher matrices](#eft_eq86)
5. [UV–IR scale cuts (Fig. 5)](#fig5)
6. [Two-loop EFT PCA, baryonic priors, and Roman chi-squared (Fig. 7)](#fig7)
    1. [Smooth B-spline counterterm basis and PCA](#pca_method)
    2. [Dark Matter, BAHAMAS, and OWLS-AGN results](#chi2_results)
    3. [Forecasted S8 precision and bias](#s8_results)

### Common questions raised by developers

7. [Appendices about the Roman EFT example](#appendix_roman)
    1. [FAQ: Why does this example use cosmolike-core directly instead of CoCoA?](#faq_pip)
    2. [FAQ: Why do bare counterterm values differ slightly from Fig. 2 of arXiv:2603.13031 while chi-squared and S8 match?](#faq_renorm)
    3. [FAQ: Which thread environment variables prevent OpenMP oversubscription?](#faq_omp)

# Overview <a name="overview"></a>

The folder holds three Python files and the verified figures generated on an
NVIDIA RTX 3090 server (12 CPU threads + CUDA `sm_86`):

```text
python/examples/roman_eft/
├── roman_eft_common.py           # Roman Table I cosmology, analytic 8-bin n(z), 1080x1080 covariance, UV-IR cuts, Eq. (86) math
├── fom_convergence_exercise.py   # Eq. (86) / Table 16 FoM stabilization across mcmc, fisher, 0.5x/2x steps, and refined_boost3
├── roman_eft_pca.py              # Full 1-loop & 2-loop EFT PCA, Fig. 5 scale cuts, Fig. 7 chi^2(k_UV), and S_8 bias tables
└── figures/
    ├── roman_scalecuts.png       # Fig. 5 reproduction (UV-IR scale cuts for alpha = 0.01 and 0.05)
    └── roman_chi2_kuv.png        # Fig. 7 reproduction (Roman chi^2 vs k_UV for DMO, BAHAMAS, and OWLS-AGN)
```

Survey configuration matches Sec. III.A and Table I of
[arXiv:2603.13031](https://arxiv.org/abs/2603.13031):

- **Footprint and galaxies:** Roman Space Telescope High Latitude Imaging
  Survey, $`2415\,\mathrm{deg}^2`$, shape noise $`\sigma_e = 0.30`$ per
  component, total source density $`41.3\,\mathrm{arcmin}^{-2}`$ split into
  8 equal-count tomographic bins via `cosmolike_core.analytic_nz.smail_tomographic_nz`
  ($`z_0 = 0.181`$, $`\alpha = 0.740`$, $`\sigma_{z0} = 0.059`$, $`z \in [0, 4]`$).
- **Data vector and covariance:** 15 logarithmically spaced angular bins in
  $`[2.5, 250]\,\mathrm{arcmin}`$ across all 36 tomographic pairs
  $`(i \le j)`$ for both $`\xi_+`$ and $`\xi_-`$ (1080 entries total), with a
  1080×1080 Gaussian + super-sample covariance (SSC) + connected non-Gaussian
  (cNG) analytic covariance computed directly by `cosmolike-core`.
- **Fiducial cosmology (Table I):** $`10^9 A_s = 2.08`$, $`\Omega_m = 0.329`$,
  $`\Omega_b = 0.0504`$, $`H_0 = 66.2\,\mathrm{km\,s^{-1}\,Mpc^{-1}}`$,
  $`n_s = 0.959`$, $`w_0 = -1`$, $`w_a = 0`$, $`m_\nu = 0`$, yielding
  $`\sigma_8 = 0.82435`$ and $`S_8 = \sigma_8 \sqrt{\Omega_m / 0.3} = 0.86328`$.
- **Nuisance parameters:** NLA intrinsic alignments ($`a_1 = 0.6`$,
  $`\eta_1 = -1.5`$), 8 source photo-$`z`$ shifts
  $`\Delta z_{S,i} \sim \mathcal{N}(0, 0.002)`$, and 8 analytic shear
  calibration biases $`m_i \sim \mathcal{N}(0, 0.005)`$.

# Prerequisites and standalone pip setup <a name="install"></a>

**Step :one:** Install `cudeft` with its example extras, plus the standalone
pip packages `cosmolike-core` and `euclidemu2`:

```bash
python -m pip install ".[examples]"
python -m pip install cosmolike-core euclidemu2
```

If `euclidemu2` is absent, both scripts fall back automatically to CAMB's
HMCode2020 dark-matter nonlinear spectrum; `euclidemu2` is required for exact
EE2 dark-matter reference spectra matching `arXiv:2603.13031`.

# Running the scripts <a name="run"></a>

Open a terminal in `python/examples/roman_eft`. Set `OMP_WAIT_POLICY=PASSIVE`,
`OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS` equal to `--threads` (never
larger than your physical core or container CPU quota).

**Step :one:** Run the Eq. (86) / Table 16 Fisher FoM convergence exercise.
This builds and caches the 1080×1080 Roman cosmic-shear covariance
(`roman_shear_cov.npz`) and evaluates all five accuracy and step-size settings:

```bash
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 \
  python fom_convergence_exercise.py \
    --threads 12 \
    --cov-cache roman_shear_cov.npz \
    --out fom_convergence.json
```

**Step :two:** Run the full Roman two-loop EFT PCA pipeline, reusing the
cached covariance:

```bash
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 \
  python roman_eft_pca.py \
    --device auto \
    --threads 10 \
    --settings fisher \
    --adopt-limber-ss 1 \
    --cov-cache roman_shear_cov.npz \
    --out-dir roman_eft_output
```

On the RTX 3090 server (AMD EPYC 7452, 10–12 CPU threads + RTX 3090 `sm_86`),
`roman_eft_pca.py` completes the full 1-loop and 2-loop scan across all
$`k_{\mathrm{UV}} \in [0.05, 0.70]\,h/\mathrm{Mpc}`$ in **398.9 s** and writes
`roman_scalecuts.png`, `roman_chi2_kuv.png`, `roman_counterterms.png`, and
`roman_eft_results.json`.

# Fisher FoM convergence exercise (Eq. 86 and Table 16) <a name="fom_exercise"></a>

## The Eq. (86) noise budget <a name="eq86_formula"></a>

Numerical noise in finite-difference Fisher derivatives acts like an artificial
diagonal prior $`A = \mathrm{diag}(a_1, \dots, a_p)`$ added to the true Fisher
matrix $`F`$, systematically inflating the reported Figure of Merit
$`\mathrm{FoM} = [\det C_w]^{-1/2}`$ (where $`C_w`$ is the marginalized
$`2\times 2`$ covariance of the target parameter pair $`w`$). Following Eq. (86)
and Table 16 of the Fisher machinery notes (derived in the LSST Y1 × DESI
forecast framework and adopted by `roman_real`), each five-point stencil column
$`j`$ with step size $`\varepsilon_j`$ has fourth-difference whitened noise

```math
\hat{\sigma}_j = \frac{\bigl\| L^{-1} \Delta^4 \boldsymbol{m}_j \bigr\|_2}{\sqrt{70}} ,
\qquad
a_j = \frac{130}{144} \left(\frac{\hat{\sigma}_j}{\varepsilon_j}\right)^2 ,
\qquad (1)
```

where $`\Sigma = L L^T`$ is the Cholesky factor of the data covariance and
$`\Delta^4 \boldsymbol{m}_j = \boldsymbol{m}(-2\varepsilon_j) - 4\boldsymbol{m}(-\varepsilon_j) + 6\boldsymbol{m}(0) - 4\boldsymbol{m}(+\varepsilon_j) + \boldsymbol{m}(+2\varepsilon_j)`$.
Analytic columns (here the 8 shear calibration biases $`m_i`$) have
$`a_j = 0`$ identically. Collecting the first-order FoM inflation across all
columns gives Eq. (86):

```math
\delta \ln \mathrm{FoM}
\approx \frac{1}{2} \sum_j R_j^2\, a_j\, \sigma_j^2 ,
\qquad
R_j^2 = \frac{(F^{-1})_{j,w}\, C_w^{-1}\, (F^{-1})_{w,j}}{\sigma_j^2} \in [0, 1] ,
\qquad (2)
```

where $`\sigma_j^2 = (F^{-1})_{jj}`$ is the marginalized variance of parameter
$`j`$ and $`R_j^2`$ is its squared multiple correlation with the target pair
$`w`$ ($`R_j^2 = 1`$ for the target parameters themselves). A Fisher forecast
passes the Eq. (86) convergence gate when

```math
\sum_j R_j^2\, a_j\, \sigma_j^2 < 10^{-2} ,
\qquad (3)
```

checked alongside the exact nonlinear matrix ratio
$`\mathrm{FoM}(F + \mathrm{diag}(a)) / \mathrm{FoM}(F)`$.

## Roman accuracy ladder and step-size stability <a name="fom_ladder"></a>

`cosmolike-core` ships the `roman_real` `tests/data_vector` Fisher controls as
the named preset `settings="fisher"` (`accuracy_boost=2.0`,
`integration_accuracy=1`, `nonlimber_accuracyboost=4.0`, all non-Limber early
exits disabled with tolerance `0`, `CAMBAccuracyBoost=2.0`, `k_per_logint=50`,
`kmax=15.0` 1/Mpc). `fom_convergence_exercise.py` runs five configurations on
the full 1080-element Roman cosmic shear vector (`adopt_limber_ss=0`, FKEM
non-Limber shear) with ~2–3% five-point steps
(`As_1e9=0.05`, `omegam=0.008`, `ns=0.015`, `H0=1.5`, `omegab=0.00125`,
`w=0.03`, `wa=0.06`, `a1=0.05`, `eta1=0.05`, `dz=0.002`) for both the
Table I $`\Lambda\mathrm{CDM}`$ target $`(\Omega_m, 10^9 A_s)`$ and the full
$`w_0 w_a\mathrm{CDM}`$ dark-energy target $`(w_0, w_a)`$.

**Table 1.** Roman cosmic-shear Eq. (86) FoM convergence exercise for the ΛCDM target (Ωm, 10⁹ As) (`fom_convergence_exercise.py`, 12 threads, FKEM shear). `Rel. diff` is measured against `refined_boost3` (`accuracy_boost=3.0`, `integration_accuracy=2`, `CAMBAccuracyBoost=2.5`, `CLAccuracyBoost=3.0`, `k_per_logint=75`, `kmax=22.5` 1/Mpc).

| Setting | Step | FoM(Ωm, As) | Σ R² a σ² | δ ln FoM | Exact ratio | Rel. diff | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `mcmc` | `1.0` | `11166.89` | `1.43e-04` | `7.17e-05` | `1.000072` | `0.052%` | PASS |
| **`fisher`** | **`1.0`** | **`11174.99`** | **`1.87e-04`** | **`9.34e-05`** | **`1.000093`** | **`0.021%`** | **PASS** |
| `fisher_step_half` | `0.5` | `11176.51` | `5.11e-04` | `2.56e-04` | `1.000256` | `0.035%` | PASS |
| `fisher_step_double` | `2.0` | `11176.42` | `4.90e-05` | `2.45e-05` | `1.000024` | `0.034%` | PASS |
| `refined_boost3` | `1.0` | `11172.66` | `1.42e-04` | `7.10e-05` | `1.000071` | `0.000%` | PASS |

**Table 2.** Same Roman cosmic-shear Eq. (86) FoM convergence exercise for the w₀wₐCDM dark-energy target (w₀, wₐ).

| Setting | Step | FoM(w₀, wₐ) | Σ R² a σ² | δ ln FoM | Exact ratio | Rel. diff | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `mcmc` | `1.0` | `11.25` | `3.17e-03` | `1.59e-03` | `1.001584` | `0.021%` | PASS |
| **`fisher`** | **`1.0`** | **`11.26`** | **`4.24e-03`** | **`2.12e-03`** | **`1.002115`** | **`0.073%`** | **PASS** |
| `fisher_step_half` | `0.5` | `11.20` | `1.13e-02` | `5.65e-03` | `1.005630` | `0.543%` | FAIL |
| `fisher_step_double` | `2.0` | `11.26` | `3.15e-03` | `1.58e-03` | `1.001575` | `0.032%` | PASS |
| `refined_boost3` | `1.0` | `11.26` | `2.72e-03` | `1.36e-03` | `1.001361` | `0.000%` | PASS |

Three conclusions stand out:

1. **Stabilization against higher numerical accuracy:** `settings="fisher"`
   agrees with `refined_boost3` to **0.021%** on $`\mathrm{FoM}(\Omega_m, A_s)`$
   and **0.073%** on $`\mathrm{FoM}(w_0, w_a)`$ — well inside the 1% threshold
   of `roman_real` — while keeping every non-Limber early exit off so no
   multipole-transition step enters any stencil.
2. **Step-size stability:** Across a factor of 4 in finite-difference step
   size (`0.5x` to `2.0x`), $`\mathrm{FoM}(\Omega_m, A_s)`$ varies by only
   **0.014%**, and `fisher` (`1.0x`) and `fisher_step_double` (`2.0x`) yield
   identical $`\mathrm{FoM}(w_0, w_a) = 11.26`$.
3. **Diagnostic sensitivity of Eq. (86):** Halving the step (`0.5x`) pushes
   $`(\hat{\sigma}_j / \varepsilon_j)^2`$ up by nearly $`3\times`$ on
   $`(w_0, w_a)`$, flagging `sum = 1.13e-02 > 1e-2` (`FAIL`) right as the FoM
   begins to drift (`0.54%`).

## Per-column Table 16 breakdown <a name="table16_columns"></a>

**Table 3.** Leading column contributions to Eq. (86) for `settings="fisher"` on the $`(w_0, w_a)`$ target (`fom_convergence.json`). Columns not shown (`a1`, `eta1`, remaining `dz_i`, and analytic `m_i`) each contribute below $`4 \times 10^{-9}`$.

| Parameter | Noise σ̂ | Step ε | Prior a | Marg. σ | Weight R² | R² a σ² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `omegam` | `1.57e-02` | `0.008` | `3.47e+00` | `0.0287` | `0.8793` | `2.51e-03` |
| `wa` | `1.95e-03` | `0.06` | `9.52e-04` | `0.7950` | `1.0000` | `6.01e-04` |
| `H0` | `1.44e-02` | `1.5` | `8.28e-05` | `4.3501` | `0.3487` | `5.46e-04` |
| `w` | `1.80e-03` | `0.03` | `3.24e-03` | `0.2949` | `1.0000` | `2.82e-04` |
| `omegab` | `1.23e-02` | `0.00125` | `8.80e+01` | `0.0048` | `0.0855` | `1.77e-04` |
| `ns` | `7.49e-03` | `0.015` | `2.25e-01` | `0.0301` | `0.5612` | `1.15e-04` |
| `As_1e9` | `1.73e-03` | `0.05` | `1.08e-03` | `0.2198` | `0.1315` | `6.84e-06` |
| `dz_2` | `2.93e-04` | `0.002` | `1.94e-02` | `0.0018` | `0.0546` | `3.53e-09` |

## Verification on the EFT Fisher matrices <a name="eft_eq86"></a>

`roman_eft_pca.py` also evaluates the Eq. (86) convergence gate directly on the
masked EE2, one-loop (1 PC), and two-loop (5 PCs) EFT Fisher matrices at
$`k_{\mathrm{UV}} = 0.50\,h/\mathrm{Mpc}`$ for both $`\alpha_{0.01}`$ and
$`\alpha_{0.05}`$. Because $`A_s`$ scales loop spectra analytically
($`P_{\mathrm{L}} \propto A_s`$, $`P_{1}, P_{\mathrm{quad}} \propto A_s^2`$,
$`P_2 \propto A_s^3`$, $`\Sigma^2 \propto A_s`$) and `cudeft` runs with
`epsrel = 1e-3, epsabs = 5e-4`, every EFT Fisher matrix clears the $`10^{-2}`$
gate by three to four orders of magnitude:

**Table 4.** Eq. (86) convergence check on the Roman EFT Fisher matrices at $`k_{\mathrm{UV}} = 0.50\,h/\mathrm{Mpc}`$ (`roman_eft_results.json`).

| Model and cut | FoM(Ωm, As) | Σ R² a σ² | δ ln FoM | Exact ratio | Gate |
| --- | ---: | ---: | ---: | ---: | :---: |
| EE2, α = 0.01 | `1298.38` | `3.42e-07` | `1.71e-07` | `1.0000002` | PASS |
| 1-loop (1 PC), α = 0.01 | `950.98` | `2.11e-06` | `1.06e-06` | `1.0000011` | PASS |
| 2-loop (5 PCs), α = 0.01 | `988.27` | `8.71e-06` | `4.35e-06` | `1.0000044` | PASS |
| EE2, α = 0.05 | `3319.00` | `1.51e-06` | `7.55e-07` | `1.0000008` | PASS |
| 1-loop (1 PC), α = 0.05 | `2120.17` | `7.32e-06` | `3.66e-06` | `1.0000037` | PASS |
| 2-loop (5 PCs), α = 0.05 | `2397.82` | `1.57e-05` | `7.84e-06` | `1.0000078` | PASS |

# UV–IR scale cuts (Fig. 5) <a name="fig5"></a>

Following Sec. III.B of [arXiv:2603.13031](https://arxiv.org/abs/2603.13031),
`compute_uv_ir_scalecuts` splits the nonlinear matter power spectrum at
$`k_{\mathrm{UV}} / D(z)`$ into an IR spectrum
$`P_{\mathrm{IR}}(k, z) = P_{\mathrm{EE2}}(k, z)\,\Theta(k_{\mathrm{UV}}/D(z) - k)`$
and a UV spectrum
$`P_{\mathrm{UV}}(k, z) = P_{\mathrm{EE2}}(k, z)\,\Theta(k - k_{\mathrm{UV}}/D(z))`$,
projects both through `cosmolike-core` to obtain $`\xi_{\pm,\mathrm{IR}}^{ij}`$
and $`\xi_{\pm,\mathrm{UV}}^{ij}`$, and retains every angular bin satisfying

```math
\frac{\bigl|\xi_{\pm,\mathrm{UV}}^{ij}(\theta)\bigr|}{\bigl|\xi_{\pm,\mathrm{UV}}^{ij}(\theta)\bigr| + \bigl|\xi_{\pm,\mathrm{IR}}^{ij}(\theta)\bigr|} < \alpha ,
\qquad (4)
```

with monotonicity in $`k_{\mathrm{UV}}`$ enforced across the scan.

![Roman UV-IR angular scale cuts](figures/roman_scalecuts.png)

**Figure 1.** Reproduction of Fig. 5 of
[arXiv:2603.13031](https://arxiv.org/abs/2603.13031): adopted angular scale
cuts $`\theta_{\mathrm{UV}}(k_{\mathrm{UV}})`$ for the eight diagonal Roman
tomographic shear bins $`(i = j)`$ under $`\alpha_{0.01}`$ (top) and
$`\alpha_{0.05}`$ (bottom). Consistent with the paper, $`\alpha_{0.01}`$ has
zero unmasked entries until $`k_{\mathrm{UV}} = 0.25\,h/\mathrm{Mpc}`$ (37
points, growing monotonically to 251 at $`0.70\,h/\mathrm{Mpc}`$), while
$`\alpha_{0.05}`$ opens cleanly at $`k_{\mathrm{UV}} = 0.15\,h/\mathrm{Mpc}`$
(118 points, growing monotonically to 475 at $`0.70\,h/\mathrm{Mpc}`$).

# Two-loop EFT PCA, baryonic priors, and Roman chi-squared (Fig. 7) <a name="fig7"></a>

## Smooth B-spline counterterm basis and PCA <a name="pca_method"></a>

At every cosmology on the five-point stencil, `roman_eft_pca.py` computes the
real-space IR-resummed one-loop, quadratic counterterm, and two-loop spectra
with `cudeft.p_mm` ($`\Lambda = 50\,h/\mathrm{Mpc}`$), calibrates the
dark-matter-only background counterterms $`\vec{c}_{\mathrm{EE2}}(z \mid \Theta)`$
via exact SVD/QR least squares of $`\chi^2_{\mathrm{MPS}}`$
(`k_c(0) = 0.15` h/Mpc at 1-loop, `0.70` h/Mpc at 2-loop, $`\lambda = 0.01`$),
and expands deviations on a clamped partition-of-unity cubic B-spline basis
($`n_B = 9`$ nodes spanning $`z \in [0, 4]`$ with $`\Delta z = 0.5`$):

```math
\vec{c}(z \mid \Theta)
= \vec{c}_{\mathrm{EE2}}(z \mid \Theta)
+ \sum_{j=1}^{9} \vec{c}_j^B\, B_j(z) .
\qquad (5)
```

For every $`(\alpha, k_{\mathrm{UV}})`$ scale cut:

1. `roman_eft_pca.py` forms the counterterm-only Fisher matrix
   $`F_{\mathrm{ct}} = J_{\mathrm{ct}}^T \Sigma_{\mathrm{cut}}^{-1} J_{\mathrm{ct}}`$
   (9×9 at one loop, 45×45 at two loops) and diagonalizes it to obtain
   eigenmodes $`U_{\mathrm{PCA}}`$ ranked by decreasing data sensitivity.
2. All 11 built-in hydrodynamical feedback ratios in `cosmolike-core`
   (`TNG100-1`, `HzAGN-1`, `mb2-1`, `illustris-1`, `eagle-1`, `owls_AGN-1/2/3`,
   `BAHAMAS-1/2/3`) are fitted for counterterm shifts
   $`\Delta\vec{c}_s^B`$, projected into PC amplitudes
   $`\vec{\gamma}_s = U_{\mathrm{PCA}}^T \Delta\vec{c}_s^B`$, and converted
   into conservative diagonal zero-mean Gaussian priors with 5× the ensemble
   variance.
3. Linearized maximum-a-posteriori (MAP) shifts
   $`\boldsymbol{\delta} = (F + F_\Pi)^{-1} J^T \Sigma_{\mathrm{cut}}^{-1}(\boldsymbol{d} - \boldsymbol{m}_{\mathrm{fid}})`$
   yield the Roman likelihood $`\chi^2`$ and marginalized $`S_8`$ precision and
   bias for noiseless Dark Matter (EE2), BAHAMAS (`BAHAMAS-1`,
   $`\log_{10}[T_{\mathrm{AGN}}/\mathrm{K}] = 7.8`$), and OWLS-AGN
   (`owls_AGN-1`, $`\log_{10}[T_{\mathrm{AGN}}/\mathrm{K}] = 8.0`$) data
   vectors.

## Dark Matter, BAHAMAS, and OWLS-AGN results <a name="chi2_results"></a>

![Roman chi-squared versus k_UV](figures/roman_chi2_kuv.png)

**Figure 2.** Reproduction of Fig. 7 of
[arXiv:2603.13031](https://arxiv.org/abs/2603.13031): Roman cosmic-shear
likelihood $`\chi^2(k_{\mathrm{UV}})`$ for Dark Matter (left), BAHAMAS
(middle), and OWLS-AGN (right) under $`\alpha_{0.01}`$ (top) and
$`\alpha_{0.05}`$ (bottom). Curves show EE2 (blue, $`\chi^2 = 0`$ on Dark
Matter by construction), Linear (purple), One-Loop EFT (red), and Two-Loop EFT
(orange) for 0 PCs (dashed), 1 PC (dotted), and 5 PCs (solid).

**Table 5.** Selected Roman cosmic-shear $`\chi^2`$ values under $`\alpha_{0.05}`$ (`roman_eft_results.json`).

| Dataset | k_UV [h/Mpc] | EE2 | Linear | 1-loop (0 / 1 / 5 PCs) | 2-loop (0 / 1 / 5 PCs) |
| --- | ---: | ---: | ---: | --- | --- |
| Dark Matter | `0.25` | `0.000` | `119.45` | `0.152 / 0.099 / 0.099` | `0.009 / 0.009 / 0.008` |
| Dark Matter | `0.50` | `0.000` | `633.29` | `7.826 / 2.973 / 2.797` | `0.007 / 0.007 / 0.006` |
| Dark Matter | `0.70` | `0.000` | `1117.91` | `42.788 / 8.504 / 8.060` | `0.041 / 0.041 / 0.007` |
| BAHAMAS | `0.25` | `0.459` | `106.00` | `0.663 / 0.357 / 0.355` | `0.438 / 0.347 / 0.189` |
| BAHAMAS | `0.50` | `3.375` | `547.12` | `2.271 / 1.320 / 1.264` | `3.469 / 2.538 / 0.263` |
| BAHAMAS | `0.70` | `6.347` | `953.97` | `21.641 / 4.389 / 4.283` | `7.176 / 5.359 / 0.197` |
| OWLS-AGN | `0.25` | `0.605` | `100.92` | `0.846 / 0.423 / 0.422` | `0.587 / 0.499 / 0.260` |
| OWLS-AGN | `0.50` | `4.501` | `521.19` | `2.256 / 1.530 / 1.500` | `4.613 / 3.339 / 0.481` |
| OWLS-AGN | `0.70` | `8.568` | `905.64` | `19.715 / 4.366 / 4.337` | `9.497 / 6.936 / 0.414` |

Key features matching Fig. 7 of `arXiv:2603.13031`:

- Linear theory fails rapidly across all panels ($`\chi^2 > 100`$ by
  $`k_{\mathrm{UV}} = 0.25\,h/\mathrm{Mpc}`$ under $`\alpha_{0.05}`$).
- One-loop EFT curves with 1 PC and 5 PCs overlap closely across every dataset
  and fail beyond $`k_{\mathrm{UV}} \approx 0.35\text{–}0.40\,h/\mathrm{Mpc}`$
  (showing the characteristic temporary cancellation dip near
  $`k_{\mathrm{UV}} \approx 0.35\text{–}0.40\,h/\mathrm{Mpc}`$ on BAHAMAS and
  OWLS-AGN before diverging).
- Dark-matter-only EE2 and two-loop EFT with 0 PCs track each other closely on
  baryon-contaminated data and exceed $`\chi^2 = 3`$ above
  $`k_{\mathrm{UV}} \approx 0.42\text{–}0.48\,h/\mathrm{Mpc}`$ under
  $`\alpha_{0.05}`$.
- Adding 5 PCs to the two-loop EFT absorbs baryonic suppression across the
  entire range, holding $`\chi^2 \le 0.34`$ on BAHAMAS and $`\chi^2 \le 0.52`$
  on OWLS-AGN all the way to $`k_{\mathrm{UV}} = 0.70\,h/\mathrm{Mpc}`$.

## Forecasted S8 precision and bias <a name="s8_results"></a>

**Table 6.** Marginalized $`S_8`$ relative precision $`\sigma(S_8)/S_8`$ and bias $`\Delta S_8 / \sigma(S_8)`$ at $`k_{\mathrm{UV}} = 0.50\,h/\mathrm{Mpc}`$ (pure Roman cosmic shear without external CMB prior, `roman_eft_results.json`).

| Scale cut | Dataset | EE2 | 1-loop (1 PC) | 2-loop (0 PCs) | 2-loop (5 PCs) |
| --- | --- | --- | --- | --- | --- |
| α = 0.01 | Dark Matter | `1.33% (+0.00σ)` | `1.78% (-0.12σ)` | `1.33% (-0.01σ)` | `1.73% (-0.00σ)` |
| α = 0.01 | BAHAMAS | `1.33% (-0.18σ)` | `1.78% (-0.22σ)` | `1.33% (-0.19σ)` | `1.73% (-0.11σ)` |
| α = 0.01 | OWLS-AGN | `1.33% (-0.53σ)` | `1.78% (-0.44σ)` | `1.33% (-0.54σ)` | `1.73% (-0.34σ)` |
| α = 0.05 | Dark Matter | `0.65% (+0.00σ)` | `1.04% (-1.83σ)` | `0.65% (-0.02σ)` | `0.90% (-0.00σ)` |
| α = 0.05 | BAHAMAS | `0.65% (-0.89σ)` | `1.04% (-1.28σ)` | `0.65% (-0.92σ)` | `0.90% (-0.28σ)` |
| α = 0.05 | OWLS-AGN | `0.65% (-1.76σ)` | `1.04% (-1.65σ)` | `0.65% (-1.78σ)` | `0.90% (-0.87σ)` |

At $`k_{\mathrm{UV}} = 0.50\,h/\mathrm{Mpc}`$ under $`\alpha_{0.05}`$, two-loop
EFT with 5 PCs achieves **0.90%** $`S_8`$ precision (matching the 0.9% headline
constraint of `arXiv:2603.13031`), zero bias on Dark Matter, and keeps BAHAMAS
within the $`0.3\sigma`$ DES threshold (`-0.28σ`, versus `-0.89σ` for EE2 and
`-1.28σ` for one-loop).

# Appendices about the Roman EFT example <a name="appendix_roman"></a>

## :interrobang: FAQ: Why does this example use cosmolike-core directly instead of CoCoA? <a name="faq_pip"></a>

The standalone pip package `cosmolike-core` compiles CosmoLike's C/C++ shear
projections, analytic Gaussian+SSC+cNG covariance engine, `roman_real` named
accuracy presets (`mcmc`, `fisher`, `post`), analytic Roman 8-bin $`n(z)`$, and
all 11 hydrodynamical baryon suppression tables into a single pip wheel. Users
can therefore reproduce Figs. 5 and 7 and the Eq. (86) FoM convergence tests in
a lightweight Python environment without installing or activating a full CoCoA
tree.

## :interrobang: FAQ: Why do bare counterterm values differ slightly from Fig. 2 of arXiv:2603.13031 while chi-squared and S8 match? <a name="faq_renorm"></a>

Bare EFT counterterms depend on the loop regularization and IR-resummation
implementation because the cutoff-dependent UV parts of $`P_{1,\mathrm{SPT}}`$
and $`P_{2,\mathrm{SPT}}`$ shift the fitted bare coefficients
$`\vec{c}_{\mathrm{EE2}}(z)`$ (as noted in Sec. II.B of
[arXiv:2603.13031](https://arxiv.org/abs/2603.13031)). Here `cudeft.p_mm`
evaluates the exact 1-loop and 2-loop integrals directly at
$`\Lambda = 50\,h/\mathrm{Mpc}`$, achieving **0.50% RMS** residual against
EuclidEmulator2 across $`k \in [0.01, 0.70]\,h/\mathrm{Mpc}`$ at $`z = 0`$. The
renormalized observable $`P_{\mathrm{EFT}}(k, z)`$, the baryon-induced shifts
$`\Delta\vec{c}(z)`$, the Roman $`\chi^2(k_{\mathrm{UV}})`$ curves, and the
$`S_8`$ constraints are therefore invariant to the bare convention.

## :interrobang: FAQ: Which thread environment variables prevent OpenMP oversubscription? <a name="faq_omp"></a>

CAMB's Fortran transfer integrator uses OpenMP threads controlled by
`OMP_NUM_THREADS`, while `cosmolike-core` uses `--threads` and NumPy/SciPy use
`OPENBLAS_NUM_THREADS`. On many-core or containerized Linux servers where
`nproc` exceeds the container's CPU quota, leaving `OMP_NUM_THREADS` unset
spawns one CAMB thread per host hardware thread and causes severe OpenMP
spin-wait contention. Setting `OMP_WAIT_POLICY=PASSIVE`,
`OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=<N>` matching `--threads <N>`
keeps both CAMB and CosmoLike scaling cleanly.
