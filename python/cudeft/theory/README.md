# Cobaya theory blocks of cudeft

This folder provides two optional Cobaya `Theory` blocks that plug `cudeft`
directly into Cobaya and Cocoa cosmological pipelines without altering the core
NumPy-only `cudeft` installation:

- `cudeft_pk` computes the one-loop and two-loop effective field theory (EFT)
  matter power spectrum with real-space infrared (IR) resummation,
  redshift-dependent counterterms, optional dark-matter background calibration,
  and continuity-matched ultraviolet (UV) completion.
- `cudeft_bispectrum` computes the tree-level matter bispectrum on the uniform
  four-dimensional triangle table expected by CosmoLike Core's three-point
  correlation function (3PCF) engine and Cocoa 3PCF likelihoods.

Both packages share `ir_resummation.py` and keep the calculation engine
(`model.py`) independent of Cobaya so the producers can also be called directly
from standalone Python scripts.

# Table of contents
1. [Overview](#overview)
2. [Installing the optional dependencies](#install)
3. [Using the theory blocks in Cobaya and Cocoa](#discovery)
4. [The matter power spectrum block, cudeft_pk](#cudeft_pk)
    1. [The EFT matter power spectrum and counterterms](#eft_equations)
    2. [Products and unit conventions](#pk_products)
    3. [Counterterm modes and parameter names](#pk_modes)
    4. [Configuration options](#pk_options)
    5. [Two-level caching and negative-power rejection](#pk_cache)
    6. [Cobaya YAML examples](#pk_yaml)
5. [The tree-level bispectrum block, cudeft_bispectrum](#cudeft_bispectrum)
    1. [The tree-level formula and four-dimensional table](#bisp_equations)
    2. [Products and CosmoLike 3PCF handoff](#bisp_products)
    3. [Configuration options](#bisp_options)
    4. [Cobaya YAML example](#bisp_yaml)
6. [Verification tests](#tests)

### Common questions raised by developers

7. [Appendices about the theory blocks](#appendix_theory)
    1. [FAQ: How does baryon_suppression drop into existing Cocoa likelihoods?](#faq_baryon_suppression)
    2. [FAQ: Why does cudeft_pk use two SHA-256 caches?](#faq_two_level_cache)
    3. [FAQ: How does cudeft_bispectrum handle ultra-squeezed triangles?](#faq_squeezed)
    4. [FAQ: How do the blocks work with EMUL2 instead of CAMB?](#faq_emul2)

# Overview <a name="overview"></a>

Importing `cudeft` requires only NumPy. The theory blocks live in the optional
subpackage `cudeft.theory` and import Cobaya and SciPy lazily when a theory
block is instantiated.

```text
python/cudeft/theory/
├── __init__.py
├── ir_resummation.py          # DST no-wiggle filter, IR damping, B-splines, EFT assembly, UV completion
├── cudeft_pk/
│   ├── __init__.py            # lazy exports of cudeft_pk, EFTPowerProducer, PowerSpectrumInterpolator
│   ├── model.py               # Cobaya-free EFTPowerProducer with two-level SHA-256 cache
│   └── cudeft_pk.py           # Cobaya Theory class cudeft_pk
└── cudeft_bispectrum/
    ├── __init__.py            # lazy exports of cudeft_bispectrum, TreeBispectrumProducer
    ├── model.py               # Cobaya-free TreeBispectrumProducer matching bihalofit's 4D table
    └── cudeft_bispectrum.py   # Cobaya Theory class cudeft_bispectrum
```

Both adapters convert units once at the Cobaya boundary. Cobaya providers
supply wavenumbers in $`1/\mathrm{Mpc}`$ and power spectra in $`\mathrm{Mpc}^3`$.
Inside each producer, `cudeft` runs in $`h`$-units ($`k_h = k / h`$ in
$`h/\mathrm{Mpc}`$, $`P_h = h^3 P`$ in $`(\mathrm{Mpc}/h)^3`$, where
$`h = H_0 / (100\,\mathrm{km\,s^{-1}\,Mpc^{-1}})`$). Output products convert
back to the exact unit contract of downstream Cobaya and CosmoLike consumers.

# Installing the optional dependencies <a name="install"></a>

**Step :one:** Install `cudeft` with the `theory` extra from the repository
root.

```bash
python -m pip install ".[theory]"
```

This adds `cobaya>=3.5,<4` and `scipy>=1.10,<1.18`. To run a Cobaya model with
CAMB as the Boltzmann provider, also install `camb>=1.5,<2`.

# Using the theory blocks in Cobaya and Cocoa <a name="discovery"></a>

There are two ways to load `cudeft_pk` and `cudeft_bispectrum` in Cobaya.

**Step :one (Standalone Cobaya Python or YAML).** Pass the class through
Cobaya's `external` option or by dotted import path:

```yaml
theory:
  cudeft_pk:
    external: cudeft.theory.cudeft_pk.cudeft_pk
    loop_order: 2
  cudeft_bispectrum:
    external: cudeft.theory.cudeft_bispectrum.cudeft_bispectrum
```

**Step :two (Cocoa symlink discovery).** Cobaya discovers built-in theory
blocks by directory name under `cobaya/cobaya/theories/<name>/<name>.py`
defining `class <name>(Theory)` at top level. Neither `cudeft_pk.py` nor
`cudeft_bispectrum.py` uses parent relative imports (`from ..`), so symlinking
each package directory into a Cocoa checkout enables bare YAML keys
(`cudeft_pk:` and `cudeft_bispectrum:`):

```bash
ln -s /path/to/cudeft/python/cudeft/theory/cudeft_pk \
      /path/to/Cocoa/external_modules/code/cobaya/cobaya/theories/cudeft_pk
ln -s /path/to/cudeft/python/cudeft/theory/cudeft_bispectrum \
      /path/to/Cocoa/external_modules/code/cobaya/cobaya/theories/cudeft_bispectrum
```

# The matter power spectrum block, cudeft_pk <a name="cudeft_pk"></a>

## The EFT matter power spectrum and counterterms <a name="eft_equations"></a>

`cudeft_pk` assembles the one-loop or two-loop EFT matter power spectrum
following Saraivanov, Rubira, Miranda & Eifler
([arXiv:2603.13031](https://arxiv.org/abs/2603.13031), Eqs. 1–4):

```math
P_{\mathrm{EFT}}(k, z)
= P_{\mathrm{L}}(k, z)
+ \bigl(P_{1,\mathrm{SPT}}(k, z) - P_{1,\mathrm{ct}}(k, z)\bigr)
+ \bigl(P_{2,\mathrm{SPT}}(k, z) - P_{2,\mathrm{ct}}(k, z)\bigr) .
\qquad (1)
```

Loop integrals are evaluated once at $`z = 0`$ with `cudeft.p_mm` and rescaled
in the Einstein–de Sitter approximation by $`D(z)^4`$ (one-loop and
$`P_{\mathrm{quad}}`$) and $`D(z)^6`$ (two-loop), where $`D(z)`$ is normalized
to $`D(0) = 1`$. When `use_ir_resummation: true`, real-space BAO damping splits
$`P_{\mathrm{L}}`$ into wiggle and no-wiggle components using an Eisenstein–Hu
broadband reference and a Discrete Sine Transform (DST-I) notch filter
(`ir_resummation.py`), then damps each $`L`$-loop wiggle component by

```math
\mathcal{D}_{N-L}(k, z)
= \exp\!\bigl[-k^2 \Sigma^2(z)\bigr]
  \sum_{m=0}^{N-L} \frac{\bigl[k^2 \Sigma^2(z)\bigr]^m}{m!} ,
\qquad (2)
```

where $`N \in \{1, 2\}`$ is the EFT loop order and $`\Sigma^2(z) = D(z)^2 \Sigma^2(0)`$
is the isotropic IR displacement dispersion.

In the orthogonalized counterterm basis of `arXiv:2603.13031`, the one-loop
counterterm has one coefficient $`\vec{c} = \{c_{s,1}^2\}`$:

```math
P_{1,\mathrm{ct}}(k, z)
= 2\pi^2 c_{s,1}^2(z) \left(\frac{k}{k_{\mathrm{NL}}}\right)^2 P_{\mathrm{L}}(k, z) ,
\qquad (3)
```

and the two-loop model has five coefficients
$`\vec{c} = \{\bar{c}_s^2,\, c_{s,1}^2,\, c_{\mathrm{quad}},\, \bar{c}_4,\, \bar{c}_{\mathrm{stoch}}\}`$:

```math
P_{1,\mathrm{ct}} + P_{2,\mathrm{ct}}
= 2\pi^2 \bar{c}_s^2 \frac{k^2}{k_{\mathrm{NL}}^2} P_{\mathrm{L}}
+ 2\pi^2 c_{s,1}^2 \frac{k^2}{k_{\mathrm{NL}}^2} P_{1,\mathrm{SPT}}
+ 2\pi^2 c_{\mathrm{quad}} \frac{k^2}{k_{\mathrm{NL}}^2} P_{\mathrm{quad}}
+ \pi^4 \bar{c}_4 \frac{k^4}{k_{\mathrm{NL}}^4} P_{\mathrm{L}}
+ \pi^4 \bigl(10^3 \bar{c}_{\mathrm{stoch}}\bigr) \frac{k^4}{k_{\mathrm{NL}}^4} ,
\qquad (4)
```

with pivot $`k_{\mathrm{NL}} = 1\,h/\mathrm{Mpc}`$,
$`\bar{c}_s^2 = c_{s,1}^2 + c_{s,2}^2`$,
$`\bar{c}_4 = (c_{s,1}^2)^2 - 2 c_4`$, and
$`c_{\mathrm{stoch}} = 10^3 \bar{c}_{\mathrm{stoch}}`$ in
$`(\mathrm{Mpc}/h)^3`$ so all five parameters are $`\mathcal{O}(0.01\text{–}0.1)`$.
Because `cudeft.p_mm(..., term="quad")` returns
$`2 \int_{\mathbf{q}} F_2(\mathbf{q}, \mathbf{k}-\mathbf{q}) P(q) P(|\mathbf{k}-\mathbf{q}|)`$,
`counterterm_templates` multiplies it by $`0.5`$ to match the definition of
$`P_{\mathrm{quad}}`$ without the factor of 2.

When `k_uv` is set, continuity-matched UV completion joins the EFT spectrum to
the provider's nonlinear spectrum $`P_{\mathrm{UV}}`$ above $`k_{\mathrm{UV}}/D(z)`$:

```math
P(k, z) =
\begin{cases}
P_{\mathrm{EFT}}(k, z), & k \le k_{\mathrm{UV}} / D(z), \\
A(z)\, P_{\mathrm{UV}}(k, z), & k > k_{\mathrm{UV}} / D(z),
\end{cases}
\qquad
A(z) = \frac{P_{\mathrm{EFT}}\bigl(k_{\mathrm{UV}}/D(z),\, z\bigr)}{P_{\mathrm{UV}}\bigl(k_{\mathrm{UV}}/D(z),\, z\bigr)} .
\qquad (5)
```

## Products and unit conventions <a name="pk_products"></a>

**Table 1.** Products provided by `cudeft_pk`.

| Product | Units | Contents |
| --- | --- | --- |
| `eft_matter_power` | $`k`$ in $`1/\mathrm{Mpc}`$, $`P`$ in $`\mathrm{Mpc}^3`$ (interpolator); raw tables in $`h`$-units | `Pk_interpolator` (`.P(z, k)` and `.logP(z, k)`), `z`, `k_h`, `p_eft`, `p_linear`, `p_linear_ir`, `growth`, `counterterms`, `c_bg`, `metadata` |
| `baryon_suppression` | requested $`k`$ in $`1/\mathrm{Mpc}`$, dimensionless ratio | Dictionary `{float(z_i): S(k_req, z_i)}` where $`S(k, z) = P_{\mathrm{EFT}}(k, z) / P_{\mathrm{NL,base}}(k, z)`$ on the exact `(z, k)` grid requested in `must_provide` |

## Counterterm modes and parameter names <a name="pk_modes"></a>

Counterterms split into an optional dark-matter-only background fit plus a
sampled deviation:

```math
\vec{c}(z \mid \Theta) = \vec{c}_{\mathrm{bg}}(z \mid \Theta) + \Delta\vec{c}(z) .
\qquad (6)
```

When `calibrate_background: true`, `fit_background_counterterms` solves the
exact linear least-squares minimization of $`\chi^2_{\mathrm{MPS}}`$ against
the provider's nonlinear spectrum up to $`k_{\vec{c}}(0)/D(z)`$ (`0.15` at one
loop, `0.70` at two loops) with sequential smoothing penalty `fit_lambda`
(default `0.01`) via SVD/QR (`np.linalg.lstsq`).

**Table 2.** Counterterm parameterization modes and Cobaya input parameters.

| `counterterm_mode` | Form of $`\Delta\vec{c}(z)`$ | Cobaya parameter names (1-loop / 2-loop) |
| --- | --- | --- |
| `"constant"` | Redshift-independent $`\Delta\vec{c}`$ | `cudeft_c_s1_sq` (1 param) / `cudeft_c_bar_s_sq`, `cudeft_c_s1_sq`, `cudeft_c_quad`, `cudeft_c_bar_4`, `cudeft_c_bar_stoch` (5 params) |
| `"spline"` | $`\sum_{j=1}^{n_B} \vec{c}_j^B B_j(z)`$ on clamped cubic B-splines | `cudeft_<name>_b1` … `cudeft_<name>_b<n_spline>` (9 params / 45 params for `n_spline: 9`) |
| `"pca"` | $`\Delta\vec{c}^B = U_{\mathrm{PCA}} \vec{\gamma}`$ projected through the B-spline basis | `cudeft_gamma_1` … `cudeft_gamma_<n_pca>` |

In `"constant"` mode with `calibrate_background: false`, keep in mind that
$`2\pi^2 \approx 19.74`$ multiplies $`c_{s,1}^2 (k/k_{\mathrm{NL}})^2 P_{\mathrm{L}}`$:
a large redshift-constant value can drive $`P_{\mathrm{EFT}} \le 0`$ at high
$`z`$ where $`k_{\mathrm{UV}}/D(z)`$ is large while $`P_{1,\mathrm{SPT}}/P_{\mathrm{L}}`$
is small. For multi-redshift photometric lensing analyses, use
`calibrate_background: true` with `"spline"` or `"pca"` mode.

## Configuration options <a name="pk_options"></a>

**Table 3.** YAML options of `cudeft_pk`.

| Option | Default | Meaning |
| --- | --- | --- |
| `loop_order` | `2` | EFT loop order (`1` or `2`) |
| `lambda_cutoff` | `10.0` | Loop-momentum UV cutoff $`\Lambda`$ in $`h/\mathrm{Mpc}`$ |
| `use_ir_resummation` | `true` | Apply real-space BAO IR resummation |
| `counterterm_mode` | `"constant"` | `"constant"`, `"spline"`, or `"pca"` |
| `n_spline`, `spline_zmin`, `spline_zmax` | `9`, `0.0`, `4.0` | Cubic B-spline count and redshift support |
| `n_pca`, `pca_basis_file`, `pca_basis` | `5`, `None`, `None` | Number of PCs and `.npy`/`.npz`/`.txt` orthonormal basis $`U`$ |
| `calibrate_background` | `false` | Fit $`\vec{c}_{\mathrm{bg}}(z \mid \Theta)`$ to the provider's nonlinear spectrum |
| `k_fit_z0`, `fit_lambda` | `None` (`0.15`/`0.70`), `0.01` | Background fit $`z=0`$ cutoff and continuity penalty $`\lambda`$ |
| `k_uv`, `k_nl` | `None`, `1.0` | Continuity-matched UV matching scale $`k_{\mathrm{UV}}`$ and pivot $`k_{\mathrm{NL}}`$ in $`h/\mathrm{Mpc}`$ |
| `zmax`, `nz` | `4.5`, `64` | Internal redshift grid `[0, zmax]` |
| `power_nk`, `eval_nk`, `eval_kmin`, `eval_kmax` | `512`, `64`, `1e-3`, `2.0` | Linear table and loop evaluation $`k`$ grids in $`h/\mathrm{Mpc}`$ |
| `kmax_boltzmann`, `growth_k` | `10.0`, `0.05` | Provider $`k_{\max}`$ and growth-factor wavenumber in $`1/\mathrm{Mpc}`$ |
| `use_emulator` | `0` | `0` for CAMB (`Omega_b`/`cdm`/`nu_massive`), `2` for EMUL2 |
| `epsrel`, `epsabs`, `epsabs_scale`, `n_calls`, `device` | `1e-3`, `5e-4`, `true`, `None`, `"auto"` | `cudeft.p_mm` quadrature controls and device (`"auto"`, `"cpu"`, `"gpu"`) |
| `reject_negative_pk` | `true` | Return `False` from `calculate()` when $`P_{\mathrm{EFT}} \le 0`$ |

## Two-level caching and negative-power rejection <a name="pk_cache"></a>

`EFTPowerProducer` maintains two independent SHA-256 LRU caches:

1. **Level 1 (loop cache):** keyed by `(k_lin_h, p_linear0, k_eval_h)` and
   `cudeft` loop controls. Fast-parameter MCMC steps that vary only
   counterterms, spline coefficients, or PCA amplitudes hit Level 1 and perform
   zero `cudeft.p_mm` calls.
2. **Level 2 (output cache):** keyed by the Level-1 digest plus redshift growth,
   counterterms, UV spectrum, and assembly controls. Repeated identical states
   return fresh array copies without re-running IR resummation or spline
   assembly.

If unphysical counterterm draws produce any non-positive or non-finite value of
$`P_{\mathrm{EFT}}`$, `EFTPowerProducer` raises `NonPositivePowerError`. With
`reject_negative_pk: true`, `cudeft_pk.calculate()` catches it and returns
`False`, causing Cobaya to assign $`\log \mathcal{L} = -\infty`$ cleanly
instead of terminating the chain.

## Cobaya YAML examples <a name="pk_yaml"></a>

Two-loop EFT in PCA mode dropping into an unmodified CosmoLike likelihood via
`baryon_suppression`:

```yaml
theory:
  camb:
    extra_args:
      halofit_version: mead2020
      num_massive_neutrinos: 1
  cudeft_pk:
    external: cudeft.theory.cudeft_pk.cudeft_pk
    loop_order: 2
    lambda_cutoff: 50.0
    use_ir_resummation: true
    counterterm_mode: pca
    n_spline: 9
    n_pca: 5
    pca_basis_file: path/to/roman_2loop_pca_u.npy
    calibrate_background: true
    k_uv: 0.50
    device: auto

params:
  cudeft_gamma_1:
    prior: {dist: norm, loc: 0.0, scale: 0.01}
  cudeft_gamma_2:
    prior: {dist: norm, loc: 0.0, scale: 0.01}
  cudeft_gamma_3:
    prior: {dist: norm, loc: 0.0, scale: 0.01}
  cudeft_gamma_4:
    prior: {dist: norm, loc: 0.0, scale: 0.01}
  cudeft_gamma_5:
    prior: {dist: norm, loc: 0.0, scale: 0.01}
```

# The tree-level bispectrum block, cudeft_bispectrum <a name="cudeft_bispectrum"></a>

## The tree-level formula and four-dimensional table <a name="bisp_equations"></a>

`cudeft_bispectrum` is modeled directly after CosmoLike Core's `bihalofit`
theory block and supplies the gravity-only tree-level matter bispectrum:

```math
B_{\mathrm{tree}}(k_1, k_2, k_3; z)
= 2 F_2(\mathbf{k}_1, \mathbf{k}_2) P_{\mathrm{L}}(k_1, z) P_{\mathrm{L}}(k_2, z)
+ 2\ \text{cyclic permutations} ,
\qquad (7)
```

tabulated as $`\ln B_{\mathrm{tree}}`$ on the exact uniform 4D CosmoLike
triangle grid $`(z, \ln r, \ln u, v)`$, where the ordered triangle sides satisfy
$`k_s \le k_m \le k_\ell`$ with $`r = k_m`$, $`u = k_s / k_m \in (0, 1]`$, and
$`v = (k_\ell - k_m) / k_s \in [0, 1]`$:

```math
k_m = r , \qquad k_s = u r , \qquad k_\ell = (1 + u v) r , \qquad
\cos\theta_{12} = v + \tfrac{1}{2} u (v^2 - 1) .
\qquad (8)
```

The default table shape is $`49 \times 193 \times 97 \times 33`$
(`z` on `[0.0, 3.1]`, `ln r` on `[-18.0, 12.0]`, `ln u` on `[-24.0, 0.0]`,
`v` on `[0.0, 1.0]`). On physical triangles (`u >= 1e-4` and `k_s > 1e-5`
h/Mpc), `TreeBispectrumProducer` evaluates `cudeft.b_mmm(..., term="0")` in
contiguous chunks. On ultra-squeezed and extreme IR/UV corners where
`cudeft`'s `SPT_MIN_NORM2 = 1e-12` guard zeroes $`F_2`$ or raw products
$`P_i P_j`$ would underflow `double`, it evaluates the exact algebraically
equivalent formula in cancellation-free log space (see
[FAQ: How does cudeft_bispectrum handle ultra-squeezed triangles?](#faq_squeezed)).

In `"factorized"` mode (default), `TreeBispectrumProducer` computes the
$`z = 0`$ slice once and shifts every redshift slice by $`4 \ln D(z)`$,
interpolated linearly in $`\ln D(z)`$. In `"evolving"` mode, it evaluates each
redshift slice directly from $`P_{\mathrm{L}}(z, k)`$ so scale-dependent growth
(such as massive neutrinos) is preserved exactly.

## Products and CosmoLike 3PCF handoff <a name="bisp_products"></a>

**Table 4.** Products provided by `cudeft_bispectrum`.

| Product | Contents |
| --- | --- |
| `matter_bispectrum` | `native` (`z`, `logk`, `logu`, `v`, C-contiguous flat `log_bispectrum`, `boost`, `clamp`), `metadata` (grid counts, `growth_mode`, SHA-256 digests), `background_z`, `background_omega_m_z` |
| `matter_bispectrum_background` | `z`, `omega_m_z`, `growth` (in factorized mode), `metadata` |

The `native` dictionary can be passed directly as `baseline=mb["native"]` into
`cosmolike_core.raw.threepcf.physics_model_notebook_with_bispectrum` (verified
in `tests/test_theory_bispectrum.py`) and into Cocoa's `des_3pcf` likelihoods.

## Configuration options <a name="bisp_options"></a>

**Table 5.** YAML options of `cudeft_bispectrum`.

| Option | Default | Meaning |
| --- | --- | --- |
| `baseline_nz`, `baseline_nk`, `baseline_nu`, `baseline_nv` | `49`, `193`, `97`, `33` | 4D table dimensions |
| `baseline_zmax`, `baseline_logk_min`, `baseline_logk_max`, `baseline_logu_min` | `3.1`, `-18.0`, `12.0`, `-24.0` | Uniform 4D grid limits |
| `baseline_z`, `baseline_logk`, `baseline_logu`, `baseline_v` | `None` | Optional explicit uniform 1D axes overriding the counts and bounds |
| `background_nz`, `power_nk` | `125`, `256` | Provider redshift and log-$`k`$ sampling counts |
| `baseline_boost`, `baseline_domain` | `1`, `"error"` | CosmoLike table refinement boost and domain policy (`"error"` or `"clamp"`) |
| `growth_mode` | `"factorized"` | `"factorized"` ($`D(z)^4`$) or `"evolving"` (per-$`z`$ linear spectra) |
| `block_size`, `lambda_cutoff` | `65536`, `10.0` | Chunk size per `cudeft.b_mmm` call and passthrough cutoff |
| `native_input_hash` | `false` | Compute output SHA-256 over the full table (disabled by default in MCMC) |
| `use_emulator`, `kmax_boltzmann`, `growth_k` | `0`, `5.0`, `0.05` | Provider route (`0` CAMB, `2` EMUL2), transfer $`k_{\max}`$, growth $`k_*`$ |

## Cobaya YAML example <a name="bisp_yaml"></a>

```yaml
theory:
  camb:
    extra_args:
      halofit_version: mead2020
      num_massive_neutrinos: 1
  cudeft_bispectrum:
    external: cudeft.theory.cudeft_bispectrum.cudeft_bispectrum
    growth_mode: factorized
    baseline_boost: 1
    baseline_domain: error
```

# Verification tests <a name="tests"></a>

Run the unit and Cobaya integration suites from the repository root:

```bash
pytest -v tests/test_theory_eft_pk.py tests/test_theory_bispectrum.py
```

The suites verify:

- exact agreement between `EFTPowerProducer` and `cudeft.p_mm`, two-level
  SHA-256 cache hit/miss semantics, spline and PCA counterterm modes,
  `PowerSpectrumInterpolator` continuation, `NonPositivePowerError`, and live
  Cobaya + CAMB provision of both `eft_matter_power` and `baryon_suppression`;
- exact agreement (`rtol = 1e-11`) between `TreeBispectrumProducer` and
  `cudeft.b_mmm(..., term="0")`, consistency between `"factorized"` and
  `"evolving"` growth modes, SHA-256 cache semantics, live Cobaya + CAMB
  provision of `matter_bispectrum` and `matter_bispectrum_background`, and
  live ingestion by `cosmolike_core.raw.threepcf.PhysicsModel`.

# Appendices about the theory blocks <a name="appendix_theory"></a>

## :interrobang: FAQ: How does baryon_suppression drop into existing Cocoa likelihoods? <a name="faq_baryon_suppression"></a>

Cocoa weak-lensing and 3×2pt likelihoods with `external_baryon_suppression`
request a dictionary `{z_i: S(k_req, z_i)}` from a Cobaya theory block and
multiply the base nonlinear matter power spectrum by $`S(k, z)`$ before
computing angular projections. Because `cudeft_pk` sets
$`S(k, z) = P_{\mathrm{EFT}}(k, z) / P_{\mathrm{NL,base}}(k, z)`$ on the
exact requested grid, any Cocoa likelihood that supports
`baryon_suppression` automatically projects $`P_{\mathrm{EFT}}(k, z)`$ without
modifying the likelihood's C++ or Python code.

## :interrobang: FAQ: Why does cudeft_pk use two SHA-256 caches? <a name="faq_two_level_cache"></a>

In an MCMC chain with fast/slow parameter blocking, counterterm and PCA
parameters are updated many times at a fixed cosmological point. Separating the
expensive `cudeft.p_mm` two-loop integration (Level 1, keyed only by the linear
spectrum and loop settings) from counterterm assembly and UV matching (Level 2)
reduces fast-parameter steps to millisecond NumPy operations while keeping
exact reproducibility on every cosmology change.

## :interrobang: FAQ: How does cudeft_bispectrum handle ultra-squeezed triangles? <a name="faq_squeezed"></a>

CosmoLike's 4D bispectrum table extends down to $`\ln r = -18`$ and
$`\ln u = -24`$ ($`u \approx 3.8 \times 10^{-11}`$). At those corners,
`cudeft`'s `SPT_MIN_NORM2 = 1e-12` guard zeroes $`F_2`$ and floating-point
evaluation of $`1 - \cos\theta`$ loses digits. `TreeBispectrumProducer` routes
triangles with $`u < 10^{-4}`$ or $`k_s \le 10^{-5}\,h/\mathrm{Mpc}`$ (or
underflowing $`P_i P_j`$) to an algebraically identical log-space form using
exact $`(u, v)`$ dot-product identities (`cos_12`, `cos_13`, `cos_23`),
matching `cudeft.b_mmm(..., term="0")` to better than $`10^{-11}`$ at the
boundary while remaining finite and strictly positive across the full 4D box.

## :interrobang: FAQ: How do the blocks work with EMUL2 instead of CAMB? <a name="faq_emul2"></a>

Set `use_emulator: 2` in either theory block. Both blocks then request `H0`,
`omegam`, `omegab`, `mnu`, and `Hubble` from the Cobaya provider instead of
CAMB's `Omega_b`, `Omega_cdm`, and `Omega_nu_massive`, computing
$`\Omega_m(z) = \Omega_m (1 + z)^3 [H(0) / H(z)]^2`$ for the bispectrum
background and using `(omegam, omegab, H0, ns)` directly for the Eisenstein–Hu
IR-resummation baseline in `cudeft_pk`.
