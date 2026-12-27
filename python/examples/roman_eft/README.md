# Roman cosmic-shear two-loop EFT PCA forecast

This folder repeats the Roman cosmic-shear forecast of Saraivanov, Rubira,
Miranda & Eifler, [arXiv:2603.13031](https://arxiv.org/abs/2603.13031),
*"Towards the Two-Loop EFTofLSS in Galaxy Lensing Surveys"*. `cudeft` computes
the loop integrals of the matter power spectrum, and the pip package
`cosmolike-core` the shear correlation functions and their covariance.
Neither Cobaya nor Cocoa is needed.

`fom_convergence_exercise.py` checks that numerical noise in the derivatives
of the Fisher forecast is negligible. `roman_eft_pca.py` fits four models of
the matter power spectrum to three synthetic data vectors, one without and two
with baryonic feedback, and draws the analogues of three figures of the paper,
two of them in `figures/`.

# Table of contents
1. [Overview](#overview)
    1. [The physics in brief](#physics)
    2. [The survey and the parameters](#survey)
    3. [What differs from the paper](#differences)
2. [Prerequisites and standalone pip setup](#install)
3. [Running the scripts](#run)
4. [Fisher FoM convergence test](#fom_exercise)
    1. [The Fisher matrix and the figure of merit](#fisher)
    2. [Estimating derivative noise and FoM inflation](#fom_math)
    3. [Accuracy settings, step sizes, and EFT Fisher stability](#fom_results)
5. [UV–IR scale cuts](#fig5)
6. [Two-loop EFT PCA, baryonic priors, and Roman chi-squared](#fig7)
    1. [The EFT spectra and the background counterterms](#eft_spectra)
    2. [Smooth B-spline counterterm basis and PCA](#pca_method)
    3. [The fit of each model to each data vector](#fit)
    4. [Dark Matter, BAHAMAS, and OWLS-AGN results](#chi2_results)
    5. [Forecasted S8 precision and bias](#s8_results)

### Common questions raised by developers

7. [Appendices about the Roman EFT example](#appendix_roman)
    1. [FAQ: Why does this example use cosmolike-core directly instead of Cocoa?](#faq_pip)
    2. [FAQ: Why can the fitted counterterms differ from those of the paper?](#faq_renorm)
    3. [FAQ: Which thread environment variables prevent OpenMP oversubscription?](#faq_omp)
    4. [FAQ: Which tests check the code of this example?](#faq_tests)

# Overview <a name="overview"></a>

The folder holds three Python files, two figures and three verified JSON run
records:

```text
python/examples/roman_eft/
├── roman_eft_common.py           # survey constants, n(z), covariance, shear vector, UV-IR cuts, noise test
├── fom_convergence_exercise.py   # Fisher FoM convergence over five accuracy settings and step sizes
├── roman_eft_pca.py              # one- and two-loop EFT spectra, PCA, priors, chi-squared and S8 scan
├── figures/
│   ├── roman_scalecuts.png       # angular scale cuts theta_UV(k_UV) for alpha = 0.01 and 0.05
│   └── roman_chi2_kuv.png        # chi-squared versus k_UV for Dark Matter, BAHAMAS and OWLS-AGN
└── results/
    ├── fom_convergence.json      # verified record behind Table 3
    ├── roman_eft_results.json    # verified record behind Figures 1–2 and Tables 4–5
    └── roman_lambda50_accuracy.json  # RTX 3090 loop accuracy check at Lambda = 50 h/Mpc, k <= 6 h/Mpc
```

`roman_eft_common.py` holds the parts that both scripts use. The figures and
`results/roman_eft_results.json` come from the same GPU run of
`roman_eft_pca.py` (Figures 1 and 2 below).

## The physics in brief <a name="physics"></a>

- **Cosmic shear.** Matter along the line of sight shears the images of
  distant galaxies. A survey measures the correlation of the shears of galaxy
  pairs at an angle $`\theta`$, in two combinations $`\xi_\pm^{ij}(\theta)`$,
  for each pair $`i \le j`$ of 8 tomographic bins: groups of galaxies split by
  photometric redshift.
- **From P(k) to ξ.** The angular power spectrum $`C_\ell^{ij}`$ describes the
  shear at the multipole $`\ell`$; a large $`\ell`$ belongs to a small angle. In
  the Limber approximation each $`\ell`$ takes the wavenumber
  $`k = (\ell + 1/2)/\chi`$ at the comoving distance $`\chi`$, so $`C_\ell^{ij}`$
  is an integral of $`P_\mathrm{NL}(k, z)`$ along the line of sight. $`\xi_\pm`$
  is a sum of $`C_\ell`$ over $`\ell`$, so each angle mixes many $`k`$ and $`z`$.
- **IR and UV.** IR (infrared) means small $`k`$ [h/Mpc], where perturbation
  theory holds; UV (ultraviolet) means large $`k`$.
- **Two-loop EFT.** Perturbation theory writes the spectrum as
  $`P_\mathrm{L} + P_\text{1-loop} + P_\text{2-loop}`$, loop integrals over the
  linear spectrum $`P_\mathrm{L}`$ [(Mpc/h)³] that `cudeft.p_mm` computes.
- **Counterterms.** The effective field theory (EFT) adds shapes in $`k`$ with
  free coefficients for the small-scale physics, baryonic feedback included,
  and for the dependence of the loops on their cutoff $`\Lambda`$: one
  coefficient $`c_{s,1}^2(z)`$ at one loop, five at two loops
  ([The EFT matter power spectrum and counterterms](../../cudeft/theory/README.md#eft_equations)).
- **Baryonic feedback.** Gas cooling, star formation and active galactic
  nuclei (AGN) move matter on small scales. A hydrodynamical simulation gives
  the ratio $`S(k, z) = P_\mathrm{hydro}/P_\mathrm{DMO}`$ to the spectrum with
  dark matter only (DMO).
- **EE2 and HMCode2020.** EuclidEmulator2 gives the DMO nonlinear spectrum
  $`P_\mathrm{EE2}(k, z)`$ of N-body simulations. HMCode2020 is the halo-model
  fit to the DMO nonlinear spectrum that CAMB computes (`mead2020`).
- **BAO.** The baryon acoustic oscillations are wiggles in
  $`P_\mathrm{L}(k)`$; the no-wiggle spectrum $`P_\mathrm{nw}`$ has them removed.
- **S8.** $`S_8 = \sigma_8 \sqrt{\Omega_m/0.3}`$, with $`\sigma_8`$ the
  root-mean-square linear density contrast in spheres of 8 Mpc/h at $`z = 0`$:
  the combination that cosmic shear measures best.
- **PCA.** A principal component analysis orders combinations of counterterm
  coefficients by how well the data measure them; the amplitudes of the first
  ones (the PCs) become free parameters ([Smooth B-spline counterterm basis and PCA](#pca_method)).

The forecast asks which model of $`P_\mathrm{NL}`$ (linear, EE2, EFT at one or
two loops) fits the shear of a universe with baryonic feedback, down to which
scale $`k_\mathrm{UV}`$ ([UV–IR scale cuts](#fig5)), and with which error and
bias on $`S_8`$ ([The fit of each model to each data vector](#fit)). A Fisher
forecast answers this without sampling ([The Fisher matrix and the figure of merit](#fisher)).

## The survey and the parameters <a name="survey"></a>

The constants are in the first banner block of `roman_eft_common.py`. The
angular bins, the eight source bins up to $`z = 4`$, the fiducial model and the
priors of $`A_s`$, $`\Omega_m`$ and the nuisance parameters follow the section
"Roman Space Telescope and cosmic shear" and Table I of arXiv:2603.13031. The
paper does not list the parameters of the redshift distribution, the area, the
shape noise or the galaxy density; the values below are those of the code.

Table I also gives flat priors, [1.7, 2.5] on $`10^9 A_s`$, [0.24, 0.40] on
$`\Omega_m`$ and [−5, 5] on $`a_1`$ and $`\eta_1`$, which a Fisher matrix ignores.

- **Sources.** `smail_tomographic_nz` of `cosmolike-core` gives a parent
  density proportional to $`z^2 \exp[-(z/z_0)^{0.740}]`$, $`z_0 = 0.181`$, a
  Gaussian photo-z error $`0.059\,(1+z)`$, and eight bins of equal galaxy
  number, on 400 cells of width 0.01 on [0, 4].
- **Survey.** 2415 deg², shape noise $`\sigma_e = 0.30`$ per shear component,
  41.3 galaxies per arcmin² in total (5.1625 per bin).
- **Data vector.** 15 angular bins, evenly spaced in $`\ln\theta`$ from 2.5 to
  250 arcmin, for 36 pairs and both $`\xi_\pm`$: 1080 entries. The 540 of
  $`\xi_+`$ come first; within each half the pairs run (1,1), (1,2), …, (8,8),
  and $`\theta`$ runs fastest.
- **Covariance.** `compute_roman_shear_covariance` gives the Gaussian term,
  the super-sample covariance (SSC, from modes larger than the survey) and the
  connected non-Gaussian term (cNG, from nonlinear coupling), at the fiducial
  model. It uses HMCode2020 with its own CAMB settings (`kmax=20` [1/Mpc],
  `k_per_logint=20`) and no intrinsic alignments, whatever the options say.
- **Nuisance parameters.** Intrinsic alignments (IA) of galaxy shapes follow
  the nonlinear alignment model (NLA), with the amplitude
  $`a_1 [(1 + z)/1.62]^{\eta_1}`$. `cosmolike-core` divides by $`1 + z_0`$
  with the pivot $`z_0 = 0.62`$, so $`a_1`$ is the amplitude at $`z = 0.62`$;
  the paper writes $`(1 + z)^{\eta_1}`$ and names no pivot.
- A photo-z shift $`\Delta z_i`$ moves bin $`i`$. A shear calibration bias
  multiplies $`\xi_\pm^{ij}`$ by $`(1 + m_i)(1 + m_j)`$.

The fiducial model gives $`\sigma_8 = 0.82435`$ and $`S_8 = 0.86328`$, which
`roman_eft_pca.py` prints in its first line of results.

**Table 1.** The parameters. "Prior" is the Gaussian prior of the Fisher
matrices; "none" is a flat prior, which a Fisher matrix ignores. The steps are
those of the five-point derivatives (`FISHER_STEPS` of
`fom_convergence_exercise.py`, `STEP_*` of `roman_eft_pca.py`).

| Parameter | Code name | Fiducial | Prior | Step, convergence test | Step, roman_eft_pca.py |
| --- | --- | ---: | --- | ---: | ---: |
| 10⁹ A_s | `As_1e9` | 2.08 | none | 0.05 | 0.02 |
| Ω_m | `omegam` | 0.329 | none | 0.008 | 0.004 |
| n_s | `ns` | 0.959 | σ = 0.04 | 0.015 | fixed |
| H_0 [km/s/Mpc] | `H0` | 66.2 | σ = 5 | 1.5 | fixed |
| Ω_b | `omegab` | 0.0504 | σ = 0.005 | 0.00125 | fixed |
| w_0 | `w` | −1 | none | 0.03 | fixed |
| w_a | `wa` | 0 | none | 0.06 | fixed |
| sum of neutrino masses [eV] | `mnu` | 0 | – | fixed | fixed |
| a_1 | `a1` | 0.6 | none | 0.05 | 0.05 |
| η_1 | `eta1` | −1.5 | none | 0.05 | 0.05 |
| Δz_1 … Δz_8 | `dz_1` … `dz_8` | 0 | σ = 0.002 | 0.002 | 0.002 |
| m_1 … m_8 | `m_1` … `m_8` | 0 | σ = 0.005 | analytic | analytic |

$`n_s`$, $`H_0`$, $`\Omega_b`$, $`w_0`$ and $`w_a`$ vary only in the FoM of
$`(w_0, w_a)`$ of the convergence test. Its priors on $`n_s`$, $`H_0`$ and
$`\Omega_b`$ are a choice of `run_setting_fisher`; the paper fixes these three,
as every other Fisher matrix here does.

## What differs from the paper <a name="differences"></a>

The example follows the method of the paper with other tools at several steps
(Table 2), so its numbers need not equal those of the paper.

**Table 2.** The steps where the example differs from arXiv:2603.13031.

| Step | arXiv:2603.13031 | This example |
| --- | --- | --- |
| Loop integrals | neural-network emulators, trained on numerical integrals (appendix "Loop Integral Emulator") | `cudeft.p_mm` at the fiducial model and the four Ω_m points; the A_s points scale the fiducial loops |
| IR resummation | IR-resummed linear spectra inside the loop integrals | loops of the full and of the no-wiggle linear spectrum, with their difference damped (`ir_resum_piece`) |
| Background counterterms | fitted at 899 cosmologies and 513 redshifts, then interpolated by a neural network | fitted at each cosmology that a derivative needs, on the redshift grid of the CAMB tables; the λ term of equation (7) links neighbors of that grid, so its effect depends on the spacing |
| Priors of the PC amplitudes | fits to the simulations (Antilles among them) at the 899 cosmologies | fits to the 11 tables of `cosmolike-core`, without Antilles, at the fiducial model only |
| Scale cuts | the angles above θ_UV, with θ_UV smaller for a larger k_UV and without sharp changes | the same two rules but no rule against sharp changes; a failure at the three largest angles does not move θ_UV ([UV–IR scale cuts](#fig5)) |
| Prior on cosmology | Gaussian prior from the first acoustic peak of the CMB | none in `roman_eft_pca.py`; the convergence test puts priors on n_s, H_0 and Ω_b (Table 1) |
| Error of S8 | MCMC over the Fisher-approximated likelihood; S8 from an approximation formula | the Fisher matrix itself; σ8 from the top-hat integral of the linear spectrum |

# Prerequisites and standalone pip setup <a name="install"></a>

The scripts need `cudeft` and `cosmolike-core` in one Python environment, with
Python 3.10 to 3.12 and NumPy 1, the bounds of both packages. The section
"Install a local wheel" of `STANDALONE.md` sets three conditions: a fresh
CPython environment (its example is a venv), separate from Cocoa (not
`cocoapy311`, not its `.local`), made in a clean shell with no active conda
environment and without `start_cocoa.sh`.

The conda environment of the [Installation](../../../README.md#install) of the
main README does not meet "no active conda environment", and no program of the
repository tests the two packages in one environment. The section "OpenMP in
Python" of `STANDALONE.md` warns that two OpenMP runtimes in one process can
crash or compete for cores; CAMB, `cudeft` and the wheel of `cosmolike-core`
can each bring one.

**Step :one:** Install `cudeft` with its extra `examples` (CAMB, matplotlib and
SciPy) at the root of this repository, as in that Installation.

```bash
python -m pip install ".[examples]"
```

**Step :two:** Install `cosmolike-core` with its extra `camb`. It is not on
PyPI, and a fresh clone of
[its repository](https://github.com/SBU-COSMOLIKE/cocoa-cosmolike-core/blob/lowrank_fftlog/STANDALONE.md)
holds no wheel. Build one as in its section "Build from source", which needs a
native SDK (FFTW3, GSL, Armadillo, OpenBLAS, ARPACK, HDF5, Boost, spdlog, CARMA,
SIMDe), or copy a wheel for your Python and machine into its `wheelhouse/`.

Then, at the root of that checkout:

```bash
python -m pip install --find-links ./wheelhouse 'cosmolike-core[camb]==0.1.0'
```

**Step :three:** (optional) EuclidEmulator2. `compute_ee2_boost` supports both
Cocoa's pinned fork (`get_boost2`, which reuses a `PyEuclidEmulator` instance
for faster repeated calls:
`https://github.com/vivianmiranda/EuclidEmulator2.git` at commit
`77084311ef6ce94b44f731281b157be75260c8ad`, `EE2_URL` and `EE2_GIT_COMMIT` of
Cocoa's `set_installation_options.sh`) and the upstream PyPI `euclidemu2`
package (`get_boost`, unpacking either a dictionary or a 2D array).

Neither script silently falls back to HMCode2020 when `euclidemu2` is missing:

- `roman_eft_pca.py` defaults to `--reference ee2` and raises a `RuntimeError`
  if `euclidemu2` is not installed. Pass `--reference hmcode` to use CAMB's
  HMCode2020 spectrum explicitly as the DMO reference.
- `fom_convergence_exercise.py` uses HMCode2020 by default, and raises a
  `RuntimeError` if `--use-ee2` is passed without `euclidemu2` installed.

# Running the scripts <a name="run"></a>

Open a terminal in `python/examples/roman_eft`. The appendix
[FAQ: Which thread environment variables prevent OpenMP oversubscription?](#faq_omp)
explains the three variables of each command. Any number of threads up to the
number of cores works; the commands use 12 and 10.

**Step :one:** Run the Fisher FoM convergence test.

```bash
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 \
  python fom_convergence_exercise.py \
    --threads 12 \
    --cov-cache roman_shear_cov.npz \
    --out fom_convergence.json
```

It writes the covariance to `roman_shear_cov.npz`, computes the Fisher matrix
with five settings (Table 3), prints for each one the FoM, the noise sum of
equation (5), the exact ratio and PASS or FAIL, and writes every result to
`fom_convergence.json`.

**Step :two:** Run the EFT forecast. Both scripts resolve relative `--cov-cache`
paths from the current working directory, so `roman_shear_cov.npz` directly
reuses the covariance written in Step :one:.

```bash
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 \
  python roman_eft_pca.py \
    --device auto \
    --threads 10 \
    --settings fisher \
    --adopt-limber-ss 1 \
    --reference ee2 \
    --cov-cache roman_shear_cov.npz \
    --out-dir roman_eft_output
```

- `--device auto` uses the GPU if `cudeft` was installed with
  `CUDEFT_GPU=ON` and CUDA sees a GPU
  ([Accuracy, threads and the GPU](../../../README.md#accuracy) of the main
  README), else the processor; `cpu` and `gpu` choose one.
- `--threads` sets the number of threads of CosmoLike.
- `--settings fisher` selects the named accuracy setting
  ([Accuracy settings, step sizes, and EFT Fisher stability](#fom_results)).
- `--adopt-limber-ss 1` projects the shear with Limber, as the paper does;
  `0` selects FKEM, a method without the Limber approximation, of the same
  section.
- `--reference {ee2,hmcode}` selects the DMO reference spectrum (default
  `ee2`; raises `RuntimeError` if `euclidemu2` is absent).
- `--lambda-cutoff` sets $`\Lambda`$ (default 50 h/Mpc).
- `--no-ir-resummation` turns the IR resummation off.
- `--allsims-hdf5` reads the baryon ratios from an HDF5 library.
- `--no-plot` skips the figures.

The script writes into `roman_eft_output` the files `roman_scalecuts.png`
(Figure 1), `roman_chi2_kuv.png` (Figure 2), `roman_counterterms.png` (the
background counterterms of [The EFT spectra and the background counterterms](#eft_spectra))
and `roman_eft_results.json` (every χ² and $`S_8`$ value plus the run metadata
in `settings`).

Figures 1 and 2 and Tables 4 and 5 come from the committed run record
[results/roman_eft_results.json](results/roman_eft_results.json): 400.8 s
(excluding figure rendering) on an AMD EPYC 7452 host with an NVIDIA RTX 3090
GPU (`sm_86`, `cudeft` built with `CUDEFT_GPU=ON`, `device=gpu`, `threads=10`,
`settings=fisher`, `adopt_limber_ss=1`, `reference=ee2` with Cocoa-fork
`euclidemu2`). Table 3 comes from
[results/fom_convergence.json](results/fom_convergence.json). On the GPU the
sums of `cudeft` change from run to run by much less than the requested error
([Reproducibility](../../../source/cuda/README.md#reproducible) of the GPU
README), so another run need not repeat the last digits.

> [!NOTE]
> `compute_roman_shear_covariance` stores a SHA-256 digest (`cache_meta_sha256`)
> covering the fiducial cosmology, survey constants, angular binning and
> `source_nz` inside `roman_shear_cov.npz`, and raises a `ValueError` if an
> existing cache file lacks the digest or was created with different settings.

# Fisher FoM convergence test <a name="fom_exercise"></a>

Numerical noise in the derivatives of a Fisher forecast inflates its figure of
merit. This section defines both, and shows how the scripts measure the noise
and predict the inflation from it.

## The Fisher matrix and the figure of merit <a name="fisher"></a>

Let $`\boldsymbol{p}`$ be the parameters (Table 1), $`\boldsymbol{m}(\boldsymbol{p})`$
the model vector of 1080 entries, $`\boldsymbol{d}`$ the data vector and
$`\Sigma`$ the covariance of the data. The misfit is
$`\chi^2 = (\boldsymbol{d} - \boldsymbol{m})^T \Sigma^{-1} (\boldsymbol{d} - \boldsymbol{m})`$,
and the Gaussian likelihood is proportional to $`e^{-\chi^2/2}`$.

Near the fiducial point the model is almost linear,
$`\boldsymbol{m}(\boldsymbol{p}) \approx \boldsymbol{m}_\mathrm{fid} + J\,(\boldsymbol{p} - \boldsymbol{p}_\mathrm{fid})`$,
where column $`j`$ of the Jacobian $`J`$ is $`\partial \boldsymbol{m}/\partial p_j`$.
The $`\chi^2`$ is then quadratic, and half the matrix of its second derivatives
is the Fisher matrix $`F`$:

```math
F = J^T \Sigma^{-1} J ,
\qquad
C = \left(F + F_\Pi\right)^{-1} .
\qquad (1)
```

The diagonal $`F_\Pi`$ holds the Gaussian priors, $`1/\sigma^2`$ for a prior of
width $`\sigma`$. $`C`$ is the forecast covariance of the parameters, and
$`\sigma_j = \sqrt{C_{jj}}`$ the marginalized error of $`p_j`$, its error when
every other parameter is free. The figure of merit (FoM) of a pair $`w`$, such
as $`(\Omega_m, 10^9 A_s)`$ or $`(w_0, w_a)`$, uses the 2 × 2 block $`C_w`$:

```math
\mathrm{FoM} = \left[\det C_w\right]^{-1/2} .
\qquad (2)
```

The area of the error ellipse of the pair is proportional to
$`\sqrt{\det C_w}`$, so a FoM twice as large means half the area.

**Whitening.** With the Cholesky factor $`L`$, the lower-triangular matrix with
$`\Sigma = L L^T`$, the code whitens each vector,
$`\boldsymbol{v} \to L^{-1}\boldsymbol{v}`$ (SciPy's `solve_triangular`), so
that $`\boldsymbol{v}^T \Sigma^{-1} \boldsymbol{v} = |L^{-1}\boldsymbol{v}|^2`$.
Whitened noise has unit variance in every direction; $`F`$ holds the dot
products of the whitened columns of $`J`$.

**Derivatives.** A parameter that needs another model evaluation gets a
five-point central difference with the step $`\varepsilon_j`$ of Table 1. The
four shifted points form the stencil:

```math
\frac{\partial \boldsymbol{m}}{\partial p_j}
\approx \frac{\boldsymbol{m}(-2\varepsilon_j) - 8\,\boldsymbol{m}(-\varepsilon_j) + 8\,\boldsymbol{m}(+\varepsilon_j) - \boldsymbol{m}(+2\varepsilon_j)}{12\,\varepsilon_j} .
\qquad (3)
```

$`\boldsymbol{m}(x)`$ is the model with $`p_j`$ moved by $`x`$. The formula is
exact up to fourth-degree polynomials, so its error falls as
$`\varepsilon_j^4`$. The shear calibration columns are analytic,
$`\partial \xi_\pm^{ij}/\partial m_i = \xi_\pm^{ij}/(1 + m_i)`$ for $`i \ne j`$
and twice that for $`i = j`$ (`shear_calibration_jacobian`).

## Estimating derivative noise and FoM inflation <a name="fom_math"></a>

**Derivative noise.** Each model evaluation carries small numerical errors
(tolerances of integrals, interpolation of tables, grids that change with the
parameters) that change irregularly from one parameter value to the next.
Equation (3) divides them by $`12\,\varepsilon_j`$, so a smaller step lowers the
truncation error but raises the noise. Let $`\hat{\sigma}_j^2`$ be the expected
$`|L^{-1}\boldsymbol{n}|^2`$ of the noise vector $`\boldsymbol{n}`$ of one evaluation.

**Measuring it.** The fourth difference of the stencil and the fiducial point,

```math
\Delta^4 \boldsymbol{m}_j
= \boldsymbol{m}(-2\varepsilon_j) - 4\,\boldsymbol{m}(-\varepsilon_j)
+ 6\,\boldsymbol{m}(0) - 4\,\boldsymbol{m}(+\varepsilon_j) + \boldsymbol{m}(+2\varepsilon_j) ,
\qquad (4)
```

removes every polynomial up to the third degree; a smooth model adds only
$`\varepsilon_j^4`$ times its fourth derivative, which makes the estimate an
overestimate. Independent noise passes with the factor
$`1^2 + 4^2 + 6^2 + 4^2 + 1^2 = 70`$, so
$`\hat{\sigma}_j = |L^{-1} \Delta^4 \boldsymbol{m}_j| / \sqrt{70}`$.

**The effect on the FoM.** With independent noise at the four points, the
weights of equation (3) give the column a noise of expected whitened squared
length $`a_j = (130/144)(\hat{\sigma}_j/\varepsilon_j)^2`$, with
$`130/144 = (1^2 + 8^2 + 8^2 + 1^2)/12^2`$ (not the IA amplitude $`a_1`$).
$`F_{jj}`$ grows by $`a_j`$ on average; the other elements do not, because two
columns use different evaluations.

So $`F \to F + \mathrm{diag}(a)`$, a false Gaussian prior of variance
$`1/a_j`$ on $`p_j`$. To first order $`C`$ changes by
$`-C\,\mathrm{diag}(a)\,C`$, and $`\ln \mathrm{FoM} = -\tfrac{1}{2} \ln \det C_w`$
grows by one term per column:

```math
\delta \ln \mathrm{FoM}
\approx \frac{1}{2} \sum_j R_j^2\, a_j\, \sigma_j^2 ,
\qquad
R_j^2 = \frac{C_{jw}\, C_w^{-1}\, C_{wj}}{\sigma_j^2} .
\qquad (5)
```

$`C_{jw}`$ is row $`j`$ of $`C`$ in the columns of the pair.
$`R_j^2 \in [0, 1]`$ is the squared multiple correlation of $`p_j`$ with the
pair, the share of its variance that a linear function of the pair explains:
1 for the pair itself, and a parameter with $`R_j^2 = 0`$ cannot change the FoM.

For example, $`\hat{\sigma}_j/\varepsilon_j = 0.1`$ gives
$`a_j = (130/144) \times 0.01 \approx 0.0090`$. With $`\sigma_j = 1`$ and
$`R_j^2 = 0.5`$ the term $`R_j^2 a_j \sigma_j^2`$ is 0.0045: the FoM rises by
about 0.23%.

The scripts test the limit $`\sum_j R_j^2 a_j \sigma_j^2 < 10^{-2}`$ (a
predicted inflation below 0.5%), print PASS or FAIL, and compute the exact
ratio $`\mathrm{FoM}(F + \mathrm{diag}(a)) / \mathrm{FoM}(F)`$. For backward
compatibility, the helper function and JSON key keep the internal names
`eq86_fom_diagnostic` and `eq86_k0p50`; the test itself is defined completely
by equation (5) and Table 3 above.

## Accuracy settings, step sizes, and EFT Fisher stability <a name="fom_results"></a>

`cosmolike-core` has three named accuracy settings, `mcmc`, `post` and
`fisher`, each a full set of controls of CosmoLike and CAMB (`accuracy.py` of
`cosmolike-core`). `fisher` has denser tables and quadrature than `mcmc` and
no non-Limber early exit; `configs` of `fom_convergence_exercise.py` lists the
five configurations of the test.

**The early exit.** With `--adopt-limber-ss 0`, the shear spectra below the
multipole 225 (800 in `post`) use FKEM, a projection without the Limber
approximation, named after the authors of
[arXiv:1911.11947](https://arxiv.org/abs/1911.11947), *"Beyond Limber:
efficient computation of angular power spectra for galaxy clustering and weak
lensing"* (Fang, Krause, Eifler & MacCrann).

`mcmc` switches a pair of bins to Limber once the two agree within
`nonlimber_tolerance_ss=0.0002`. Two points of a stencil can switch at
different multipoles, which puts a step into the derivative.

The test uses all 1080 entries, FKEM shear (the default) and HMCode2020.
`refined_boost3` is `fisher` with `accuracy_boost=3.0`,
`integration_accuracy=2`, `CAMBAccuracyBoost=2.5`, `CLAccuracyBoost=3.0`,
`k_per_logint=75` and `kmax=22.5` [1/Mpc].

The FoM of $`(\Omega_m, 10^9 A_s)`$ frees $`A_s`$, $`\Omega_m`$ and the
nuisance parameters ($`a_1`$, $`\eta_1`$, $`\Delta z_i`$ and $`m_i`$), and
fixes $`n_s`$, $`H_0`$, $`\Omega_b`$, $`w_0`$ and $`w_a`$. That of
$`(w_0, w_a)`$ frees these five as well: all seven cosmological parameters
that Table 1 varies, and the nuisance parameters.

**Table 3.** FoM convergence, with 12 threads. The step scale multiplies the
steps of Table 1. "Sum" is the sum of equation (5); "Diff." is the absolute
relative difference from `refined_boost3`. The script prints the FoM, the sums
and PASS or FAIL (last column); the differences are `relative_to_refined` in
`fom_convergence.json`.

| Setting | Step scale | FoM(Ωm, 10⁹As) | Sum R²aσ² | Diff. | FoM(w₀, wₐ) | Sum R²aσ² | Diff. | Both sums below 10⁻² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `mcmc` | 1.0 | 11166.89 | 1.43e-04 | 0.052% | 11.25 | 3.17e-03 | 0.021% | yes |
| `fisher` | 1.0 | 11174.99 | 1.87e-04 | 0.021% | 11.26 | 4.24e-03 | 0.073% | yes |
| `fisher_step_half` | 0.5 | 11176.51 | 5.11e-04 | 0.035% | 11.20 | 1.13e-02 | 0.543% | no |
| `fisher_step_double` | 2.0 | 11176.42 | 4.90e-05 | 0.034% | 11.26 | 3.15e-03 | 0.032% | yes |
| `refined_boost3` | 1.0 | 11172.66 | 1.42e-04 | 0.000% | 11.26 | 2.72e-03 | 0.000% | yes |

- **Settings.** `fisher` and `mcmc` both pass and agree with `refined_boost3`
  within 0.073%. With FKEM shear `fisher` keeps switches of multipole out of a
  stencil; `roman_eft_pca.py` projects with Limber by default, where no switch
  occurs, and there `fisher` gives the denser tables.
- **Steps.** Among the three steps, $`\mathrm{FoM}(\Omega_m, 10^9 A_s)`$
  changes by at most 0.014% (half step against `fisher`). At fixed noise
  $`a_j`$ grows as $`1/\varepsilon_j^2`$: at half step the $`(w_0, w_a)`$ sum is
  1.13e-02, above the limit, with a predicted ratio of 1.005630.
- **The half step.** Its $`\mathrm{FoM}(w_0, w_a)`$, 11.20, is 0.543% below
  that of `refined_boost3`, 11.26, while noise can only raise a FoM. The check
  flags a risk of inflation; it does not measure one.
- **EFT Fisher matrices.** `roman_eft_pca.py` runs the test at
  $`k_\mathrm{UV} = 0.50\,h/\mathrm{Mpc}`$ for EE2, one loop with 1 PC and two
  loops with 5 PCs, at both $`\alpha`$, for $`(\Omega_m, 10^9 A_s)`$ (sections
  [UV–IR scale cuts](#fig5) and [Smooth B-spline counterterm basis and PCA](#pca_method)).
  The sums run from 3.42e-07 to 1.23e-05, about 810 to 29,000 times below the limit.
- **What it leaves out.** The script sets $`a_j = 0`$ for the PC columns
  without measuring their noise: the model is linear in the counterterms, and
  both points of a column use the same tables, EE2 spectrum and loops. Nor
  does `cudeft` add noise to the $`A_s`$ column, whose loops are scaled
  (step 5 of [The EFT spectra and the background counterterms](#eft_spectra)).

# UV–IR scale cuts <a name="fig5"></a>

Each angle mixes many wavenumbers and redshifts, so a cut in $`k`$ cannot drop
data directly. `compute_uv_ir_scalecuts` removes the angular bins on which the
modes above the cut weigh too much, after the section "IR-UV decomposition and
scale cuts" of arXiv:2603.13031.

$`k_\mathrm{UV}`$ is the cut at $`z = 0`$; at redshift $`z`$ it is
$`k_\mathrm{UV}/D(z)`$, with the linear growth factor $`D(0) = 1`$, because
structure at higher redshift is less nonlinear. The scan takes
$`k_\mathrm{UV} = 0.05, 0.10, \dots, 0.70\,h/\mathrm{Mpc}`$ (`DEFAULT_K_UV_GRID`).

At each $`k_\mathrm{UV}`$ the EE2 spectrum splits into an IR part, equal to
$`P_\mathrm{EE2}`$ for $`k \le k_\mathrm{UV}/D(z)`$ and zero above, and a UV
part, the rest. CosmoLike projects each part with Limber, without IA. The
Limber integral is linear in $`P`$, so the two parts add up to the total,
apart from the table cells next to the split. CosmoLike reads $`\ln P`$, so the
removed side gets $`\ln P = -80`$. A bin passes the criterion of the paper if

```math
\frac{\bigl|\xi_{\pm,\mathrm{UV}}^{ij}(\theta)\bigr|}{\bigl|\xi_{\pm,\mathrm{UV}}^{ij}(\theta)\bigr| + \bigl|\xi_{\pm,\mathrm{IR}}^{ij}(\theta)\bigr|} < \alpha .
\qquad (6)
```

The scripts use $`\alpha = 0.01`$ ($`\alpha_{0.01}`$, conservative) and
$`\alpha = 0.05`$ ($`\alpha_{0.05}`$, aggressive). The code applies two more
rules of the paper and one of its own:

- **Large angles only.** The paper keeps the angles above
  $`\theta_\mathrm{UV}`$. In each row (one pair, $`\xi_+`$ or $`\xi_-`$, bins
  0 to 14 counted from the smallest angle), the script sets `first_keep` to the
  bin after the last failure among bins 0 to 11, or to 0 if they all pass.
  $`\theta_\mathrm{UV}`$ is the first passing bin at or above `first_keep`;
  the row keeps every bin from there to bin 14, and nothing if none passes.
- **The three largest angles** (a choice of this code, not of the paper).
  Bins 12 to 14 never set `first_keep`, so a failure there is kept if it lies
  above $`\theta_\mathrm{UV}`$. A failure below it is dropped: if bin 11
  fails, `first_keep` is 12, and a failing bin 12 is skipped. The $`\xi_-`$
  rows follow the same rule.
- **Why this choice.** $`\xi_+`$ can cross zero at large angles. Near a zero
  of $`\xi_+ = \xi_{+,\mathrm{IR}} + \xi_{+,\mathrm{UV}}`$ the two parts have
  about the same size, so the ratio of equation (6) is near 1/2, above every
  $`\alpha`$, however little power the UV modes carry.
- **Example.** Failures at the bins 3, 7 and 13 keep the bins 8 to 14, bin 13
  included (the comment of `compute_uv_ir_scalecuts`).
- **Monotonic in k_UV** (the rule of the paper). A bin is kept at one
  $`k_\mathrm{UV}`$ only if the rules above keep it at every larger one, so a
  larger cut never keeps fewer entries.
- **Sharp changes.** The paper also avoids sharp changes of
  $`\theta_\mathrm{UV}`$ between close values of $`k_\mathrm{UV}`$. The code
  has no such rule.

![Roman UV-IR angular scale cuts](figures/roman_scalecuts.png)

**Figure 1.** The angular scale cuts, analogue of the figure of the adopted
scale cuts of arXiv:2603.13031 (its Fig. 5): $`\theta_\mathrm{UV}(k_\mathrm{UV})`$
for $`\xi_+`$ of each pair $`(i, i)`$, under $`\alpha_{0.01}`$ (top) and
$`\alpha_{0.05}`$ (bottom). A curve at 250 arcmin, near the top edge, means
that the pair keeps no $`\xi_+`$ entry.

$`\alpha_{0.01}`$ keeps no entry below $`k_\mathrm{UV} = 0.25\,h/\mathrm{Mpc}`$,
37 of the 1080 at 0.25 and 251 at 0.70 h/Mpc; $`\alpha_{0.05}`$ keeps 118 at
0.15 and 475 at 0.70 h/Mpc. `roman_eft_pca.py` prints these counts (lines
`Unmasked entries alpha=...`) and stores them as `unmasked_counts`.

# Two-loop EFT PCA, baryonic priors, and Roman chi-squared <a name="fig7"></a>

For each scale cut $`(\alpha, k_\mathrm{UV})`$, `roman_eft_pca.py` fits four
models to three data vectors and records the $`\chi^2`$ and the error and bias
of $`S_8`$.

## The EFT spectra and the background counterterms <a name="eft_spectra"></a>

`compute_cosmo_eft_bundle` prepares the spectra at each cosmology that a
derivative needs: the fiducial model and four points each of $`A_s`$ and
$`\Omega_m`$ (Table 1).

1. **CAMB and EE2.** CAMB, with the CAMB part of `--settings`, gives
   $`P_\mathrm{L}(k, z)`$, $`D(z)`$ and HMCode2020; EuclidEmulator2 gives
   $`P_\mathrm{EE2} = P_\mathrm{L} \times`$ its boost (`compute_ee2_boost`).
   $`\sigma_8`$ comes from $`P_\mathrm{L}(k, 0)`$ with a top-hat of 8 Mpc/h.
2. **Loops at z = 0.** `cudeft.p_mm` computes `"1"` (one loop), `"quad"`
   (twice the $`P_\mathrm{quad}`$ of the counterterm $`c_\mathrm{quad}`$) and
   `"2"` (two loops) at 96 wavenumbers from $`10^{-3}`$ to 6 h/Mpc, with
   $`\Lambda = 50\,h/\mathrm{Mpc}`$. The two-loop integrand reads
   $`P_\mathrm{L}`$ up to $`k + 2\Lambda = 106\,h/\mathrm{Mpc}`$.
3. **The table of P_L.** `_extend_linear_table` puts $`\ln P_\mathrm{L}`$ on
   1024 rows evenly spaced in $`\ln k`$, from $`10^{-4}`$ h/Mpc to the larger of
   150 h/Mpc and the end of the CAMB table, and continues it as a power law
   beyond that end. The CAMB table ends at 100 1/Mpc, $`100/h \approx 151`$
   h/Mpc for $`h = 0.662`$, so here the function only resamples the CAMB rows.
4. **Accuracy of the loops.** The default accuracy of `cudeft`
   (`epsrel=1e-3`, `epsabs=5e-4`, `n_calls=20000000` for two loops) was chosen
   at $`\Lambda = 10\,h/\mathrm{Mpc}`$ and $`0.005 \le k \le 0.5\,h/\mathrm{Mpc}`$
   ([How the default accuracy was chosen](../../../README.md#default_accuracy)).
   A dedicated RTX 3090 benchmark at the Roman settings
   ($`\Lambda = 50\,h/\mathrm{Mpc}`$, 96 wavenumbers from $`10^{-3}`$ to
   6 h/Mpc, fiducial cosmology,
   [results/roman_lambda50_accuracy.json](results/roman_lambda50_accuracy.json))
   compares the defaults against a 10× tighter reference
   (`epsrel=1e-4`, `epsabs=5e-5`, `n_calls=200000000`): all six calls (`"1"`,
   `"quad"`, `"2"` on both $`P_\mathrm{L}`$ and $`P_\mathrm{nw}`$) finish with
   zero sample-cap warnings and stay below 0.10% of $`P_\mathrm{EE2}(k, z = 0)`$
   (0.038% for `"1"`, 0.052% for `"quad"`, 0.050% for full `"2"`, and 0.096%
   for no-wiggle `"2"`).
5. **The A_s points.** $`P_\mathrm{L} \propto A_s`$, so the fiducial loops times
   $`(A_s/A_{s,\mathrm{fid}})^2`$ (one loop, quad) or $`(\dots)^3`$ (two loops)
   serve there. `cudeft` runs at five cosmologies, six calls each: every term
   with $`P_\mathrm{L}`$ and with its no-wiggle version $`P_\mathrm{nw}`$.
6. **Redshift.** The ratio of each loop to $`P_\mathrm{L}`$ goes onto the CAMB
   wavenumbers by a cubic spline in $`\ln k`$; below $`10^{-3}`$ h/Mpc the
   ratio falls as $`k^2`$ for one loop and quad and as $`k^4`$ for two loops,
   and stays constant above 6 h/Mpc. The loops scale as $`D(z)^4`$ and
   $`D(z)^6`$, with $`D(z)`$ of CAMB for the actual cosmology: the
   Einstein–de Sitter approximation of the paper, in which the kernels of the
   loops keep the form they have in a universe of matter alone.
7. **IR resummation.** Equation (2) of the theory README damps the BAO wiggles
   of each term
   ([The EFT matter power spectrum and counterterms](../../cudeft/theory/README.md#eft_equations));
   its section [IR resummation](../../cudeft/theory/README.md#ir_resummation)
   explains the damping.
8. **Background counterterms.** `fit_background_counterterms` finds
   $`\vec{c}_\mathrm{EE2}(z \mid \boldsymbol{\Theta})`$ at each redshift $`z_i`$
   of the CAMB table, for the cosmological parameters $`\boldsymbol{\Theta}`$,
   by minimizing equation (7).

```math
\chi^2_\mathrm{MPS}(z_i)
= \sum_{0.01 \le k_j \le k_\mathrm{fit}(0)/D(z_i)}
\left[\frac{P_\mathrm{EFT}(k_j, z_i) - P_\mathrm{EE2}(k_j, z_i)}{P_\mathrm{EE2}(k_j, z_i)}\right]^2
+ \lambda \bigl|\vec{c}(z_i) - \vec{c}(z_{i-1})\bigr|^2 .
\qquad (7)
```

The fit reaches $`k_\mathrm{fit}(0) = 0.15\,h/\mathrm{Mpc}`$ at one loop and
0.70 h/Mpc at two loops, as in the paper, with $`\lambda = 0.01`$. The lower
limit 0.01 h/Mpc is `k_min_fit`; the paper writes none.
[The background counterterms](../../cudeft/theory/README.md#background) of the
theory README explains the solver and the $`\lambda`$ term.

The model spectrum at a given $`k_\mathrm{UV}`$ (`build_eft_lnp_kz`) is
$`P_\mathrm{EFT}`$ below $`k_\mathrm{UV}/D(z)`$ and $`A(z)\,P_\mathrm{EE2}`$
above, continuous at the joint: equation (5) of the theory README
([The UV completion](../../cudeft/theory/README.md#uv_completion)). Rows at
$`z \ge 10`$ (outside EuclidEmulator2's redshift range and far beyond Roman's
$`z \le 4`$ source support) keep the DMO reference spectrum. Any non-positive
or non-finite value raises a `ValueError` immediately rather than being floored
silently.

## Smooth B-spline counterterm basis and PCA <a name="pca_method"></a>

The background holds the counterterms of a universe without baryons. To let
the data move them, equation (8) adds a smooth function of redshift:

```math
\vec{c}(z \mid \boldsymbol{\Theta})
= \vec{c}_\mathrm{EE2}(z \mid \boldsymbol{\Theta})
+ \sum_{j=1}^{9} \vec{c}^{\,B}_j\, B_j(z) .
\qquad (8)
```

The coefficients $`\vec{c}^{\,B}_j`$ (the notation of the paper) are the
$`c_{a,j}`$ of equation (8) of the theory README
([Counterterm modes and parameter names](../../cudeft/theory/README.md#pk_modes)),
one per counterterm $`a`$.

The $`B_j`$ are nine clamped cubic B-splines on [0, 4] (`bspline_basis`), with
the interior knots 2/3, 4/3, 2, 8/3 and 10/3: they sum to 1 on [0, 4], vanish
above $`z = 4`$, and at $`z = 2`$ give $`B_4 = 1/6`$, $`B_5 = 2/3`$,
$`B_6 = 1/6`$ ([Counterterm modes and parameter names](../../cudeft/theory/README.md#pk_modes)).
That makes 9 coefficients at one loop and 45 at two loops.

The paper describes its basis as nine spline points every $`\Delta z = 0.5`$
from 0 to 4 and does not list its knots. The script uses the redshifts
$`z = 0, 0.5, \dots, 4`$ only to fit the simulations (step 3 below).

For each scale cut with at least 12 kept entries (a choice of the script):

1. **Counterterm Jacobian.** `_eft_spline_jacobian` takes a central difference
   of the 1080 entries for each spline coefficient: $`J_\mathrm{ct}`$, with 9
   or 45 columns. The step is capped at $`10^{-3}`$ and scaled per column so
   that the peak fractional perturbation $`|\Delta c\, T_a| / P_\mathrm{EFT}`$
   inside the EFT region stays at most 1%, keeping $`P_\mathrm{EFT}`$ strictly
   positive and linear in $`\ln P`$ even for high-redshift $`k^4`$ stochastic
   templates. Two points suffice, because $`P_\mathrm{EFT}`$ is linear in the
   coefficients.
2. **PCA.** On the kept entries, $`F_\mathrm{ct} = J_\mathrm{ct}^T \Sigma_\mathrm{cut}^{-1} J_\mathrm{ct}`$.
   `numpy.linalg.eigh` writes $`F_\mathrm{ct} = U\,\mathrm{diag}(\mu_1, \mu_2, \dots)\,U^T`$,
   and the script orders the eigenvalues as $`\mu_1 \ge \mu_2 \ge \dots`$.
   Column $`\boldsymbol{u}_i`$ of $`U`$ is a principal component (PC).
3. **Priors from simulations.** Once, before the scan,
   `fit_hydro_spline_shifts` fits equation (7) to $`P_\mathrm{EE2} \times S_s`$
   of each of the 11 simulations $`s`$ at the fiducial model, subtracts
   $`\vec{c}_\mathrm{EE2}`$ at $`z = 0, 0.5, \dots, 4`$, and solves
   $`B_j(z_k)\,\vec{c}^{\,B} = \Delta\vec{c}(z_k)`$ for $`\Delta\vec{c}^{\,B}_s`$.

With $`\vec{c}^{\,B} = U \vec{\gamma}`$ and every other parameter fixed, the
data measure the amplitude $`\gamma_i`$ with the error $`1/\sqrt{\mu_i}`$. The
fit varies the first $`N_\mathrm{PC} = 0`$, 1 or 5 amplitudes with the prior of
equation (9) and fixes the others at zero:

```math
\vec{\gamma}_s = U^T \Delta\vec{c}^{\,B}_s ,
\qquad
\sigma^2(\gamma_i) = 5 \times \frac{1}{11} \sum_{s=1}^{11} \gamma_{s,i}^2 .
\qquad (9)
```

Each prior is Gaussian, with mean zero and no correlations: conservative, as
in the section "Principal component analysis and priors" of the paper. The
simulations are `TNG100-1`, `HzAGN-1`, `mb2-1`, `illustris-1`, `eagle-1`,
`owls_AGN-1` to `-3` and `BAHAMAS-1` to `-3`; as in the paper, `BAHAMAS-1` and
`owls_AGN-1` also make the contaminated data vectors.

## The fit of each model to each data vector <a name="fit"></a>

The data vectors are noiseless, each a model prediction at the fiducial model,
so any $`\chi^2`$ above zero is model error: **Dark Matter** from
$`P_\mathrm{EE2}`$; **BAHAMAS** from $`P_\mathrm{EE2}`$ times $`S`$ of
`BAHAMAS-1`, whose AGN heat the gas by $`10^{7.8}`$ K; **OWLS-AGN** the same
with `owls_AGN-1`, at $`10^{8.0}`$ K, a stronger feedback.

The models are **EE2** ($`P_\mathrm{EE2}`$ at every $`k`$), **Linear**
($`P_\mathrm{L}`$), and the **one-loop** and **two-loop** EFT with the UV
completion and $`N_\mathrm{PC} = 0`$, 1 or 5 amplitudes. Each has the 20
parameters $`A_s`$, $`\Omega_m`$, $`a_1`$, $`\eta_1`$, $`\Delta z_i`$, $`m_i`$,
plus its $`N_\mathrm{PC}`$ amplitudes, whose Jacobian columns are
$`J_\mathrm{ct}\boldsymbol{u}_i`$.

The other columns use equation (3): each point of $`A_s`$ and $`\Omega_m`$ has
its own CAMB tables, EE2 and background counterterms, with loops computed
($`\Omega_m`$) or scaled ($`A_s`$); $`a_1`$, $`\eta_1`$, $`\Delta z_i`$ vary
at the fiducial cosmology. On the kept entries,
the linearized maximum a posteriori (MAP) fit is

```math
\boldsymbol{\delta} = \left(F + F_\Pi\right)^{-1} J^T \Sigma^{-1} \left(\boldsymbol{d} - \boldsymbol{m}_\mathrm{fid}\right) ,
\qquad
\chi^2 = \boldsymbol{r}^T \Sigma^{-1} \boldsymbol{r} ,
\qquad
\boldsymbol{r} = \boldsymbol{d} - \boldsymbol{m}_\mathrm{fid} - J \boldsymbol{\delta} .
\qquad (10)
```

$`\boldsymbol{\delta} = \boldsymbol{p}_\mathrm{MAP} - \boldsymbol{p}_\mathrm{fid}`$
is the linearized MAP shift of the section "Fisher forecast and parameter bias
estimation" of the paper, without its prior term, because every prior is
centred on the fiducial value. The $`\chi^2`$ leaves out the prior; a value far
below 1 means a model error far below the noise of the survey.

The gradient $`\boldsymbol{g} = \partial S_8/\partial\boldsymbol{p}`$, nonzero
for $`A_s`$ and $`\Omega_m`$ only, comes from equation (3) over the stencil,
and $`C`$ from equation (1) with the priors of the model:

```math
\sigma(S_8) = \sqrt{\boldsymbol{g}^T C\, \boldsymbol{g}} ,
\qquad
\Delta S_8 = \boldsymbol{g}^T \boldsymbol{\delta} .
\qquad (11)
```

The scan starts at $`k_\mathrm{UV} = 0.15\,h/\mathrm{Mpc}`$.

## Dark Matter, BAHAMAS, and OWLS-AGN results <a name="chi2_results"></a>

![Roman chi-squared versus k_UV](figures/roman_chi2_kuv.png)

**Figure 2.** The $`\chi^2`$ of equation (10) versus $`k_\mathrm{UV}`$,
analogue of the figure of the $`\chi^2`$ of the Roman likelihood of
arXiv:2603.13031 (its Fig. 7). Columns: Dark Matter, BAHAMAS, OWLS-AGN. Rows:
$`\alpha_{0.01}`$ (axis 0 to 0.20) and $`\alpha_{0.05}`$ (axis 0 to 3). EE2 blue
($`\chi^2 = 0`$ on Dark Matter, whose data are EE2), linear purple, one loop
red, two loops orange; 0 PCs dashed, 1 PC dotted, 5 PCs solid.

**Table 4.** Selected $`\chi^2`$ values under $`\alpha_{0.05}`$, from `chi2` in
[results/roman_eft_results.json](results/roman_eft_results.json). For each
$`k_\mathrm{UV}`$ the script prints only the OWLS-AGN values of EE2, one loop
with 1 PC and two loops with 0, 1 and 5 PCs.

| Dataset | k_UV [h/Mpc] | EE2 | Linear | 1-loop (0 / 1 / 5 PCs) | 2-loop (0 / 1 / 5 PCs) |
| --- | ---: | ---: | ---: | --- | --- |
| Dark Matter | 0.25 | 0.000 | 119.45 | 0.152 / 0.099 / 0.099 | 0.009 / 0.009 / 0.008 |
| Dark Matter | 0.50 | 0.000 | 633.29 | 7.842 / 2.972 / 2.797 | 0.007 / 0.007 / 0.006 |
| Dark Matter | 0.70 | 0.000 | 1117.91 | 42.823 / 8.504 / 8.061 | 0.042 / 0.042 / 0.007 |
| BAHAMAS | 0.25 | 0.459 | 106.00 | 0.662 / 0.356 / 0.355 | 0.437 / 0.347 / 0.189 |
| BAHAMAS | 0.50 | 3.375 | 547.12 | 2.279 / 1.320 / 1.264 | 3.470 / 2.448 / 0.344 |
| BAHAMAS | 0.70 | 6.347 | 953.97 | 21.675 / 4.389 / 4.284 | 7.185 / 6.066 / 0.270 |
| OWLS-AGN | 0.25 | 0.605 | 100.92 | 0.845 / 0.423 / 0.422 | 0.586 / 0.498 / 0.260 |
| OWLS-AGN | 0.50 | 4.501 | 521.19 | 2.263 / 1.529 / 1.500 | 4.614 / 3.215 / 0.602 |
| OWLS-AGN | 0.70 | 8.568 | 905.64 | 19.750 / 4.368 / 4.340 | 9.509 / 7.907 / 0.520 |

On BAHAMAS and OWLS-AGN, EE2 and two loops with 0 PCs track each other (3.375
and 3.470, 4.501 and 4.614 at 0.50 h/Mpc). With 0 PCs the two-loop
counterterms are the background fitted to EE2.

**As in the paper.**

- Linear gives $`\chi^2 > 100`$ under $`\alpha_{0.05}`$ at
  $`k_\mathrm{UV} = 0.25\,h/\mathrm{Mpc}`$ on every data vector (100.92 to
  119.45); the paper finds that linear "almost never produces a good fit".
- Two loops with 5 PCs give the smallest $`\chi^2`$ on the contaminated
  vectors: 0.189 to 0.344 on BAHAMAS and 0.260 to 0.602 on OWLS-AGN at the
  three $`k_\mathrm{UV}`$ of Table 4.

**Unlike the paper.**

- One loop with 0 PCs departs from 1 and 5 PCs (7.842 against 2.972 and 2.797
  on Dark Matter at 0.50 h/Mpc); in the paper the one-loop curves of every
  number of PCs overlap.
- On Dark Matter under $`\alpha_{0.05}`$, two loops give $`\chi^2 \le 0.042`$
  with 0, 1 or 5 PCs at the three $`k_\mathrm{UV}`$ of Table 4. The paper finds
  them "very sensitive to the number of PCs" and names two possible causes:
  PCs that correct interpolation errors of the background fit, which the
  script does not have (Table 2), and PCs that overfit beyond 0.5 h/Mpc.
- Under $`\alpha_{0.05}`$ the paper finds $`\chi^2 \sim 1`$ for the one loop at
  0.2 h/Mpc on BAHAMAS and OWLS-AGN. Here one loop with 1 PC gives 0.356 and
  0.423 at 0.25 h/Mpc, and 1.320 and 1.529 at 0.50 h/Mpc.

## Forecasted S8 precision and bias <a name="s8_results"></a>

**Table 5.** $`\sigma(S_8)/S_8`$ and, in brackets, $`\Delta S_8/\sigma(S_8)`$ at
$`k_\mathrm{UV} = 0.50\,h/\mathrm{Mpc}`$, from Roman cosmic shear alone: the
entries `sigma_S8` (divided by `fiducial_S8`) and `bias_sigma` of `s8` in
[results/roman_eft_results.json](results/roman_eft_results.json), which the
script does not print. A negative bias means a MAP value of $`S_8`$ below the
truth.

| Scale cut | Dataset | EE2 | 1-loop (1 PC) | 2-loop (0 PCs) | 2-loop (5 PCs) |
| --- | --- | --- | --- | --- | --- |
| α = 0.01 | Dark Matter | 1.33% (+0.00σ) | 1.78% (−0.12σ) | 1.33% (−0.01σ) | 1.74% (−0.00σ) |
| α = 0.01 | BAHAMAS | 1.33% (−0.18σ) | 1.78% (−0.22σ) | 1.33% (−0.19σ) | 1.74% (−0.11σ) |
| α = 0.01 | OWLS-AGN | 1.33% (−0.53σ) | 1.78% (−0.44σ) | 1.33% (−0.54σ) | 1.74% (−0.34σ) |
| α = 0.05 | Dark Matter | 0.65% (+0.00σ) | 1.04% (−1.83σ) | 0.65% (−0.02σ) | 0.92% (−0.00σ) |
| α = 0.05 | BAHAMAS | 0.65% (−0.89σ) | 1.04% (−1.28σ) | 0.65% (−0.92σ) | 0.92% (−0.27σ) |
| α = 0.05 | OWLS-AGN | 0.65% (−1.76σ) | 1.04% (−1.65σ) | 0.65% (−1.78σ) | 0.92% (−0.86σ) |

- The error does not depend on the data vector, because the Fisher matrix
  depends only on the model and the scale cut. Under $`\alpha_{0.05}`$ the five
  amplitudes of two loops raise it from 0.65% to 0.92%.
- Under $`\alpha_{0.05}`$, two loops with 5 PCs give −0.27σ on BAHAMAS, inside
  the 0.3σ limit that the paper takes from DES, and −0.86σ on OWLS-AGN, where
  their $`\chi^2`$ is 0.602: a small $`\chi^2`$ does not mean a small bias.

**As in the paper.**

- On BAHAMAS under $`\alpha_{0.01}`$ every model stays inside 0.3σ (−0.11σ to
  −0.22σ).
- On Dark Matter under $`\alpha_{0.05}`$ two loops with 5 PCs give −0.00σ.

**Unlike the paper.**

- For two loops with 5 PCs at 0.5 h/Mpc the paper gives 0.9% for
  $`\alpha_{0.05}`$ and 1.4% for $`\alpha_{0.01}`$ (section "Conclusion"); this
  example gives 0.92% and 1.74%.
- The paper finds two loops unbiased on OWLS-AGN under $`\alpha_{0.01}`$ up to
  0.7 h/Mpc; this example gives −0.34σ at 0.50 h/Mpc.
- The paper finds the one loop unbiased up to 0.5 h/Mpc under
  $`\alpha_{0.05}`$ on Dark Matter; this example gives −1.83σ there.
- The paper finds the one-loop error comparable to that of EE2, and that of
  two loops with 5 PCs about 30% larger than both. Here one loop with 1 PC has
  the largest error: 1.04% against 0.65% (EE2) and 0.92% (two loops) under
  $`\alpha_{0.05}`$, and 1.78% against 1.33% and 1.74% under $`\alpha_{0.01}`$.

# Appendices about the Roman EFT example <a name="appendix_roman"></a>

## :interrobang: FAQ: Why does this example use cosmolike-core directly instead of Cocoa? <a name="faq_pip"></a>

`cosmolike-core` packs the parts of CosmoLike that the example needs into one
pip wheel: the shear correlation functions, the covariance code, the named
accuracy settings, the Smail redshift distributions and the 11 baryon tables.
An environment with `cudeft` and this wheel runs both scripts, without a Cocoa
installation, Cobaya or a likelihood file.

## :interrobang: FAQ: Why can the fitted counterterms differ from those of the paper? <a name="faq_renorm"></a>

The counterterms of `roman_counterterms.png` need not match the figure of the
best-fit counterterms versus redshift of arXiv:2603.13031 (its Fig. 2), for
these reasons:

- The figure of the paper shows the median and the 67% band over 899
  cosmologies; the script fits the fiducial model only.
- The paper emulates the loops and puts IR-resummed spectra into the
  integrals; the script computes the loops with `cudeft` and damps the wiggles
  of each loop (Table 2).
- The fit of equation (7) differs in two settings: the λ term ties neighbors of
  the CAMB redshift grid, not of the 513 redshifts of the paper, and the sum
  starts at 0.01 h/Mpc.
- Without EuclidEmulator2 the fit uses HMCode2020 in place of EE2.

The loops also depend on the cutoff $`\Lambda`$ through terms with the shape of
a counterterm, such as $`k^2 P_\mathrm{L}`$ at one loop, which the fit absorbs.
So the one-loop and two-loop values of $`c_{s,1}^2`$ need not agree (paper,
section "Counterterms and their redshift evolution"). This does not separate
the example from the paper: `cudeft` integrates over the same range, from
$`10^{-4}`$ to 50 h/Mpc, with the infrared-safe integrands the paper uses.

## :interrobang: FAQ: Which thread environment variables prevent OpenMP oversubscription? <a name="faq_omp"></a>

Oversubscription means more running threads than cores, which then take turns
and slow the run down. Three kinds of threads share the cores:

- CAMB and `cudeft` use OpenMP and read `OMP_NUM_THREADS`. Without it, OpenMP
  may start one thread per hardware thread, also in a container that may use
  fewer cores.
- CosmoLike takes its number from `--threads`, which the scripts pass to
  `cosmolike_core.initialize`.
- NumPy and SciPy call a BLAS library (OpenBLAS in the pip wheels of NumPy 1
  and in conda-forge), which reads `OPENBLAS_NUM_THREADS`; 1 keeps it from
  starting threads of its own.

Set `OMP_NUM_THREADS` equal to `--threads`, at most the number of cores that
the job may use. `OMP_WAIT_POLICY=PASSIVE` makes a waiting OpenMP thread sleep
instead of spinning on its core. The appendix
[FAQ: How many threads does a calculation use?](../../../README.md#threads) of
the main README explains the threads of `cudeft`.

## :interrobang: FAQ: Which tests check the code of this example? <a name="faq_tests"></a>

`tests/test_roman_eft_helpers.py` tests the parts that need neither
`cosmolike-core` nor a loop integral (8 tests):

- the B-splines (partition of unity, vanishing outside [0, 4], invertibility);
- `eh_nowiggle` against an independent implementation of Eisenstein & Hu (1998)
  with the sound-horizon $`h`$ unit factor;
- `nowiggle_spectrum` on three distinct smooth baselines (EH, warped non-EH,
  and BBKS+Sugiyama) plus $`C^2`$ continuity at $`k = 1`$ h/Mpc;
- `ir_damping_sigma2` against a 50,000-point trapezoidal quadrature with
  `scipy.special.spherical_jn` (both at $`r_\mathrm{BAO} = 105`$ Mpc/h and in
  the small-$`x`$ cancellation regime);
- all five counterterm templates against their explicit closed-form definitions
  (including the 0.5 factor on `p_quad_cudeft` and the $`10^3`$ scaling of
  `c_bar_stoch`), plus `fit_background_counterterms` with $`\lambda = 0`$;
- continuity of the UV completion (`apply_uv_completion`);
- equation (5) against the exact ratio and the explicit stencil noise weights
  (130/144 for five-point and 1/2 for three-point), equations (3) and (4) on
  polynomials, and the analytic shear calibration columns;
- rejection of untagged or mismatched covariance caches by
  `compute_roman_shear_covariance` (`cache_meta_sha256`).

No unit test checks the $`\lambda`$ term of equation (7), the scale-cut rules,
the PCA, the priors of equation (9) or the fit of equation (10).

Run it at the root of the repository, with the package installed as in
[Running the tests](../../../tests/README.md#running) of the tests README;
pytest skips it without SciPy.

```bash
python -m pytest tests/test_roman_eft_helpers.py
```
