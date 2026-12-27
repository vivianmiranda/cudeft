# Cobaya theory blocks of cudeft

The subpackage `cudeft.theory` connects `cudeft` to Cobaya, the Python framework
for Bayesian analyses that Cocoa uses. It has two theory blocks. `cudeft_pk`
computes the nonlinear matter power spectrum of the effective field theory at one
or two loops. `cudeft_bispectrum` computes the matter bispectrum at tree level,
on the table that the three-point code of CosmoLike reads. Both calculations
also run without Cobaya, as plain Python classes.

# Table of contents
1. [Overview](#overview)
2. [Installing the optional dependencies](#install)
3. [Using the theory blocks in Cobaya and Cocoa](#discovery)
4. [The matter power spectrum block, cudeft_pk](#cudeft_pk)
    1. [The EFT matter power spectrum and counterterms](#eft_equations)
    2. [The UV completion](#uv_completion)
    3. [IR resummation](#ir_resummation)
    4. [Counterterm modes and parameter names](#pk_modes)
    5. [The background counterterms](#background)
    6. [Products and unit conventions](#pk_products)
    7. [Configuration options](#pk_options)
    8. [Two-level caching and negative-power rejection](#pk_cache)
    9. [Cobaya YAML examples](#pk_yaml)
5. [The tree-level bispectrum block, cudeft_bispectrum](#cudeft_bispectrum)
    1. [The tree-level formula and four-dimensional table](#bisp_equations)
    2. [How the table is filled](#bisp_fill)
    3. [Products and CosmoLike 3PCF handoff](#bisp_products)
    4. [Configuration options](#bisp_options)
    5. [Cobaya YAML example](#bisp_yaml)
6. [Verification tests](#tests)

### Common questions raised by developers

7. [Appendices about the theory blocks](#appendix_theory)
    1. [FAQ: How does baryon_suppression drop into existing Cocoa likelihoods?](#faq_baryon_suppression)
    2. [FAQ: Why does cudeft_pk use two SHA-256 caches?](#faq_two_level_cache)
    3. [FAQ: Why can the mode "constant" make P_EFT negative?](#faq_constant)
    4. [FAQ: How does cudeft_bispectrum handle ultra-squeezed triangles?](#faq_squeezed)
    5. [FAQ: How do the blocks work with EMUL2 instead of CAMB?](#faq_emul2)

# Overview <a name="overview"></a>

This page uses the terms below. The [Overview](../../../README.md#overview) of
the main README and [source/README.md](../../../source/README.md) explain
perturbation theory and the loop integrals.

- **SPT and EFT.** Standard perturbation theory (SPT) writes the matter power
  spectrum as the linear spectrum plus loop integrals, which `cudeft.p_mm`
  computes. The effective field theory of large-scale structure (EFT, or
  EFTofLSS) adds counterterms to them.
- **Counterterm.** A known shape in $`k`$, such as $`k^2 P_\mathrm{lin}`$, times
  a free coefficient. The cutoff $`\Lambda`$ is a setting (10 h/Mpc by default)
  far above the scales that the theory describes. The loops include momenta up
  to $`\Lambda`$, where perturbation theory fails, and the counterterms absorb
  this dependence on $`\Lambda`$. They also describe the effect of small-scale
  physics, such as the pressure of gas, on large scales.
- **IR and UV.** Infrared (IR) means small $`k`$, or large scales. Ultraviolet
  (UV) means large $`k`$, or small scales.
- **BAO and the no-wiggle spectrum.** The baryon acoustic oscillations (BAO)
  are wiggles of $`P_\mathrm{lin}(k)`$ with a period of about
  $`2\pi/(105\ \mathrm{Mpc}/h) = 0.06\ h/\mathrm{Mpc}`$. Sound waves in the
  early plasma of photons and baryons made them. The no-wiggle spectrum
  $`P_\mathrm{nw}(k)`$ has the broad shape of $`P_\mathrm{lin}(k)`$ without the
  wiggles.
- **IR resummation.** Flows of matter move matter by a few Mpc/h and wash out
  the BAO. IR resummation describes this damping of the wiggles to all orders,
  which a loop expansion of fixed order does not
  ([IR resummation](#ir_resummation)).
- **UV completion.** Above the wavenumber $`k_\mathrm{UV}/D(z)`$, with $`D(z)`$
  the linear growth factor and $`D(0) = 1`$, the EFT is not trusted. The UV
  completion replaces it there by another nonlinear spectrum, with a factor
  that makes the two meet ([The UV completion](#uv_completion)).
- **Cobaya theory block.** A Python class derived from `cobaya.theory.Theory`.
  Its class attributes are the options of a YAML file. Cobaya calls
  `initialize` once, asks `get_requirements` and `must_provide` what the block
  needs, and then calls `calculate` at each point of parameter space.
- **Product, provider and state.** A product is a named result of a block, such
  as `eft_matter_power`. A block reads the products of other blocks, such as the
  linear spectrum of CAMB, through its `provider`. `calculate` writes its
  products into the state, the dictionary that Cobaya keeps for the point; a
  likelihood reads one with `self.provider.get_result("eft_matter_power")`.

The files of the folder:

```text
python/cudeft/theory/
├── __init__.py
├── ir_resummation.py          # no-wiggle split, IR damping, B-splines, counterterms, background fit, UV completion
├── cudeft_pk/
│   ├── __init__.py            # exports EFTPowerProducer, PowerSpectrumInterpolator, NonPositivePowerError, load_pca_basis
│   ├── model.py               # EFTPowerProducer and PowerSpectrumInterpolator, without Cobaya
│   └── cudeft_pk.py           # the Cobaya class cudeft_pk
└── cudeft_bispectrum/
    ├── __init__.py            # exports TreeBispectrumProducer
    ├── model.py               # TreeBispectrumProducer, without Cobaya
    └── cudeft_bispectrum.py   # the Cobaya class cudeft_bispectrum
```

**Producer and adapter.** Each block has two parts. A producer class without
Cobaya does the calculation: `EFTPowerProducer` or `TreeBispectrumProducer`.
A thin Cobaya class reads the provider, computes $`D(z)`$, converts the units
and calls the producer. The ratio `baryon_suppression` is computed by the
Cobaya class of `cudeft_pk` itself, not by the producer.

The tests `test_eft_power_producer_1loop_2loop_and_two_level_cache` of
`tests/test_theory_eft_pk.py` and `test_tree_bispectrum_matches_cudeft_and_caches`
of `tests/test_theory_bispectrum.py` call the two producers without Cobaya. The
docstrings of `EFTPowerProducer.prepare` and `TreeBispectrumProducer.prepare`
list their inputs.

**Units.** Cobaya providers give wavenumbers in 1/Mpc and spectra in Mpc³.
`cudeft` works in h/Mpc and (Mpc/h)³, with $`h = H_0/(100\ \mathrm{km/s/Mpc})`$.
The Cobaya classes convert once, when they read the provider:
$`k_h = k/h`$ and $`P_h = h^3 P`$. Only the interpolator of `cudeft_pk` is
converted back to 1/Mpc and Mpc³; the arrays of the products stay in h-units
(Tables 2 and 4).

**Imports.** `import cudeft` and `import cudeft.theory` need NumPy only. The
packages `cudeft_pk` and `cudeft_bispectrum` import their Cobaya class, and so
Cobaya, only when a program first asks for the class. SciPy is imported by the
functions that need it: the no-wiggle split, the damping scale of IR
resummation, the B-splines and the interpolators.

# Installing the optional dependencies <a name="install"></a>

The blocks need Cobaya and SciPy, which `pyproject.toml` lists as the extra
`theory`. A Cobaya run with CAMB as the provider also needs CAMB, which the
extra `examples` lists
([python/examples/README.md](../../examples/README.md#install)). The tests of
[Verification tests](#tests) need pytest, the extra `test`.

**Step :one:** In a terminal at the root of the repository, in the active
environment of the [Installation](../../../README.md#install) of the main
README, run one of the three commands.

- the processor only. pip builds the package again.

  ```bash
  python -m pip install ".[theory,test]"
  ```

- with GPU code. A build has GPU code only with `CUDEFT_GPU=ON` in front of
  the command, even if the installed package had GPU code.

  ```bash
  CUDEFT_GPU=ON python -m pip install ".[theory,test]"
  ```

- the packages alone, with the bounds of `pyproject.toml`, if `cudeft` is
  already installed. Nothing is built again.

  ```bash
  python -m pip install "cobaya>=3.5,<4" "scipy>=1.10,<1.18" "camb>=1.5,<2" "pytest>=8,<10"
  ```

# Using the theory blocks in Cobaya and Cocoa <a name="discovery"></a>

Cobaya finds the class of a theory block in one of three ways.

**In Python**, the key `external` takes the class itself. The tests use this
form.

```python
from cudeft.theory.cudeft_pk import cudeft_pk
from cudeft.theory.cudeft_bispectrum import cudeft_bispectrum

theory = {
    "camb": {"extra_args": {"halofit_version": "mead2020"}},
    "cudeft_pk": {"external": cudeft_pk, "loop_order": 2},
    "cudeft_bispectrum": {"external": cudeft_bispectrum},
}
```

For a theory block, `external` refuses a string (the class `TheoryCollection`
of `cobaya/theory.py`). A YAML file therefore uses the next form.

**In a YAML file**, the key `class` takes the import path of the class:

```yaml
theory:
  cudeft_pk:
    class: cudeft.theory.cudeft_pk.cudeft_pk
    loop_order: 2
  cudeft_bispectrum:
    class: cudeft.theory.cudeft_bispectrum.cudeft_bispectrum
```

Cobaya imports the module `cudeft.theory.cudeft_pk` and takes the class
`cudeft_pk` from it (`get_component_class` of `cobaya/component.py`).

**In Cocoa, with a link**, the bare names `cudeft_pk:` and `cudeft_bispectrum:`
work without `class`. Cobaya looks up a bare name as the package
`cobaya.theories.<name>` and takes from it the class of the same name.
`cudeft_pk/__init__.py` gives Cobaya the class with `get_cobaya_class`, and
`cudeft_bispectrum/__init__.py` loads it when Cobaya asks for the name. Calling
`get_cobaya_class` also binds the package attribute to the class, so later
imports by name in the same process still return the class.

**Installing into Cocoa's environment.** Cocoa's Cobaya runs in Cocoa's own
Python environment, `${ROOTDIR}/.local`, which `source start_cocoa.sh`
activates, and carries its own changes (for example in `cobaya/model.py`). Do
not run `pip install ".[theory]"` inside Cocoa's environment, because that extra
pulls Cobaya from PyPI over Cocoa's copy. Instead, install `cudeft` alone with
`--no-deps` so Cocoa's Cobaya, CAMB, SciPy and NumPy stay as they are:

**Step :one:** Activate Cocoa's conda environment and `start_cocoa.sh`, then go
to the root of this repository.

```bash
conda activate cocoa
source "${ROOTDIR}/start_cocoa.sh"
cd /path/to/cudeft
```

**Step :two:** Build and install `cudeft` into `${ROOTDIR}/.local` without
installing dependencies. Put `CUDEFT_GPU=ON` in front for GPU code.

```bash
python -m pip install --no-deps .
```

**Step :three:** Create the two links in Cocoa's `theories` folder:

```bash
ln -s "$(pwd)/python/cudeft/theory/cudeft_pk" "${ROOTDIR}/cobaya/cobaya/theories/cudeft_pk"
ln -s "$(pwd)/python/cudeft/theory/cudeft_bispectrum" "${ROOTDIR}/cobaya/cobaya/theories/cudeft_bispectrum"
```

- [FAQ: How can users install cudeft with the libraries of Cocoa?](../../../README.md#install_cocoa)
  of the main README installs `cudeft` into a separate virtual environment for
  standalone runs; Cocoa's Cobaya does not see that virtual environment.
- The links read `cudeft_pk.py`, `cudeft_bispectrum.py` and their `model.py`
  from the repository, while `ir_resummation.py` and the compiled engine come
  from the installed package in `${ROOTDIR}/.local`. After editing the
  repository, run Step :two: again so both copies stay in sync.
- Both modules import their neighbor with `from .model import ...` and all
  other code with absolute imports (`cudeft.theory.ir_resummation`), so they
  work through the links.

# The matter power spectrum block, cudeft_pk <a name="cudeft_pk"></a>

At each point of parameter space, `cudeft_pk.calculate` runs the steps below.
`EFTPowerProducer.prepare` of `cudeft_pk/model.py` does steps 2 to 7 of this
list. Table 3 gives the default of each option.

1. Read from the provider $`H(z = 0)`$, $`\Omega_m`$, $`\Omega_b`$, $`n_s`$, the
   linear spectrum $`P_\mathrm{lin}(k, z)`$ of all matter, and the nonlinear
   spectrum when an option needs it. The growth factor follows from
   $`D(z)^2 = P_\mathrm{lin}(k_g, z)/P_\mathrm{lin}(k_g, 0)`$ at $`k_g`$ =
   `growth_k` = 0.05/Mpc (in 1/Mpc, as `kmax_boltzmann`; the other wavenumber
   options are in h/Mpc), on `nz` redshifts from 0 to `zmax`.
2. Call `cudeft.p_mm` at $`z = 0`$ on `eval_nk` wavenumbers from `eval_kmin`
   to `eval_kmax`, evenly spaced in $`\ln k`$: the term `"1"` at one loop, and
   `"1"`, `"2"` and `"quad"` at two loops. With IR resummation each term is
   computed a second time, from $`P_\mathrm{nw}`$.
3. Rescale the loops to every redshift: $`D(z)^4`$ for one loop and quad,
   $`D(z)^6`$ for two loops
   ([python/examples/README.md](../../examples/README.md#tables), section The
   rescaling and the tables).
4. Apply IR resummation, equation (2).
5. Form the counterterm coefficients $`\vec{c}(z)`$
   ([Counterterm modes and parameter names](#pk_modes) and
   [The background counterterms](#background)).
6. Assemble $`P_\mathrm{EFT}`$, equation (1), and apply the UV completion,
   equation (5).
7. Refuse a $`P_\mathrm{EFT}`$ that is not positive
   ([Two-level caching and negative-power rejection](#pk_cache)).
8. Write the products (Table 2): the interpolator in 1/Mpc and Mpc³, the
   arrays in h/Mpc and (Mpc/h)³.

**The stages of prepare.** The banners of `prepare` number seven stages of
their own. Stage 1 checks the inputs, stage 2 computes both cache keys and
consults the output cache (returning at once on a hit), stage 3 consults the
loop cache (step 2 above on a miss), stage 4 runs steps 3 and 4, and stages 5
to 7 run steps 5 to 7. A comment of `model.py` that names a stage uses this
numbering.

**The table of the linear spectrum.** `p_mm` reads $`P_\mathrm{lin}`$ up to
$`k + 2\Lambda`$ at two loops, so the block reads $`P_\mathrm{lin}(k, 0)`$ on
`power_nk` rows up to `eval_kmax` + 2 `lambda_cutoff`, at least 25 h/Mpc (the
docstring of `cudeft_pk.initialize`). With the defaults these are 512 rows from
$`10^{-4}`$ to 25 h/Mpc. Above `kmax_boltzmann`, 10/Mpc, the provider continues
its spectrum as a power law.

## The EFT matter power spectrum and counterterms <a name="eft_equations"></a>

`cudeft_pk` follows [arXiv:2603.13031](https://arxiv.org/abs/2603.13031),
"Towards the Two-Loop EFTofLSS in Galaxy Lensing Surveys". With the loop order
$`N`$ = `loop_order`, the spectrum is

```math
P_\mathrm{EFT}(k, z)
= P_\mathrm{L}(k, z)
+ \bigl(P_{1,\mathrm{SPT}}(k, z) - P_{1,\mathrm{ct}}(k, z)\bigr)
+ \bigl(P_{2,\mathrm{SPT}}(k, z) - P_{2,\mathrm{ct}}(k, z)\bigr) .
\qquad (1)
```

Here $`P_\mathrm{L} = P_\mathrm{lin}`$, $`P_{1,\mathrm{SPT}}`$ is the term `"1"`
of `p_mm` ($`P_{22} + P_{13}`$) and $`P_{2,\mathrm{SPT}}`$ the term `"2"`
([source/README.md](../../../source/README.md#one_loop), sections The power
spectrum at one loop and The power spectrum at two loops). $`P_{1,\mathrm{ct}}`$
and $`P_{2,\mathrm{ct}}`$ are the counterterms of one and of two loops; at one
loop the second bracket is absent.

**The IR damping.** With `use_ir_resummation: true`, each piece $`X`$ of loop
order $`L`$ in equations (1) and (4) is replaced by its resummed version:
$`P_\mathrm{L}`$ has $`L = 0`$, $`P_{1,\mathrm{SPT}}`$ has $`L = 1`$, and
$`P_{2,\mathrm{SPT}}`$ and $`P_\mathrm{quad}`$ have $`L = 2`$. $`P_\mathrm{quad}`$
counts as two loops because it enters only the two-loop counterterm. Only the
wiggles $`X - X_\mathrm{nw}`$ are damped:

```math
X^\mathrm{IR} = X_\mathrm{nw} + \left(X - X_\mathrm{nw}\right) \mathcal{D}_{N-L}(k, z) ,
\qquad
\mathcal{D}_n = e^{-y} \sum_{m=0}^{n} \frac{y^m}{m!} ,
\qquad
y = k^2 \Sigma^2(z) .
\qquad (2)
```

$`X_\mathrm{nw}`$ is the same piece computed from the no-wiggle spectrum, and
$`\Sigma^2(z)`$ in (Mpc/h)² is the damping scale. The section
[IR resummation](#ir_resummation) explains the formula, $`\Sigma^2`$ and
$`P_\mathrm{nw}`$.

**The counterterms.** At one loop the counterterm is

```math
P_{1,\mathrm{ct}}(k, z)
= 2\pi^2\, c_{s,1}^2(z) \left(\frac{k}{k_\mathrm{NL}}\right)^2 P_\mathrm{L}(k, z) .
\qquad (3)
```

$`c_{s,1}^2`$ is the square of the effective sound speed of the matter fluid,
a pure number. $`k_\mathrm{NL}`$ = `k_nl` = 1 h/Mpc is a fixed pivot that makes
the coefficients pure numbers; it is not the scale where perturbation theory
fails. The factor $`2\pi^2 = 19.74`$ is the convention of the paper.

At two loops the paper has five coefficients: $`c_{s,1}^2`$, $`c_{s,2}^2`$,
$`c_4`$, $`c_\mathrm{quad}`$ and $`c_\mathrm{stoch}`$. The block samples
$`c_{s,1}^2`$ and $`c_\mathrm{quad}`$ as they are, two combinations and one
rescaling:

- $`\bar{c}_s^2 = c_{s,1}^2 + c_{s,2}^2`$;
- $`\bar{c}_4 = (c_{s,1}^2)^2 - 2 c_4`$;
- $`\bar{c}_\mathrm{stoch}`$, with $`c_\mathrm{stoch} = 10^3\, \bar{c}_\mathrm{stoch}\ (\mathrm{Mpc}/h)^3`$.

With them the two counterterms add up to a sum that is linear in the vector
$`\vec{c} = (\bar{c}_s^2, c_{s,1}^2, c_\mathrm{quad}, \bar{c}_4, \bar{c}_\mathrm{stoch})`$:

```math
\begin{aligned}
P_{1,\mathrm{ct}} + P_{2,\mathrm{ct}}
={}& 2\pi^2 \bar{c}_s^2 \frac{k^2}{k_\mathrm{NL}^2} P_\mathrm{L}
+ 2\pi^2 c_{s,1}^2 \frac{k^2}{k_\mathrm{NL}^2} P_{1,\mathrm{SPT}}
+ 2\pi^2 c_\mathrm{quad} \frac{k^2}{k_\mathrm{NL}^2} P_\mathrm{quad} \\
&+ \pi^4 \bar{c}_4 \frac{k^4}{k_\mathrm{NL}^4} P_\mathrm{L}
+ \pi^4\, 10^3\, \bar{c}_\mathrm{stoch} \frac{k^4}{k_\mathrm{NL}^4} .
\end{aligned}
\qquad (4)
```

$`P_\mathrm{quad} = \int d^3q/(2\pi)^3\, F_2(\mathbf{q}, \mathbf{k}-\mathbf{q})\, P_\mathrm{L}(q)\, P_\mathrm{L}(|\mathbf{k}-\mathbf{q}|)`$
is the counterterm of the square of the density contrast.

- **Why the combinations.** $`c_{s,1}^2`$ and $`c_{s,2}^2`$ both multiply
  $`k^2 P_\mathrm{L}`$, so the data see only their sum $`\bar{c}_s^2`$. The
  square of $`c_{s,1}^2`$ in the term of $`k^4`$ goes into $`\bar{c}_4`$. Then
  equation (4) is linear in $`\vec{c}`$, and the fit of the background is a
  linear least-squares problem ([The background counterterms](#background)).
- **The factor 0.5 of quad.** The term `"quad"` of `cudeft.p_mm` is
  $`2 P_\mathrm{quad}`$ (equation (7) of
  [source/README.md](../../../source/README.md#one_loop)), and so is the column
  `P_quad` of the tables of the main example. `counterterm_templates` of
  `ir_resummation.py` multiplies the term by 0.5.
- **The factor $`10^3`$.** The code uses
  $`c_\mathrm{stoch} = 10^3\, \bar{c}_\mathrm{stoch}\ (\mathrm{Mpc}/h)^3`$, so
  $`\bar{c}_\mathrm{stoch}`$ is $`c_\mathrm{stoch}`$ in units of $`10^3`$ (Mpc/h)³
  (`counterterm_templates` of `ir_resummation.py`). This convention gives
  $`\bar{c}_\mathrm{stoch} \sim \mathcal{O}(10^{-2})`$ as shown in the figures
  of arXiv:2603.13031; the prose text of the paper prints the inverse relation,
  $`\bar{c}_\mathrm{stoch} = 10^3\, c_\mathrm{stoch}`$.
- **The signs.** Equation (1) subtracts the counterterms, so a positive
  coefficient lowers the power where its shape is positive. The shape of
  $`c_{s,1}^2`$ at two loops contains $`P_{1,\mathrm{SPT}}`$, which changes
  sign: for the test spectrum of `tests/data/reference.txt` it is −302 (Mpc/h)³
  at $`k = 0.05`$ h/Mpc and +696 (Mpc/h)³ at 0.2 h/Mpc. Where a shape is
  negative, a positive coefficient raises the power.
- **The names.** The code names are those of Table 1 without the prefix
  `cudeft_`, in the order of $`\vec{c}`$. `counterterm_templates` returns each
  shape with the minus sign of equation (1).

## The UV completion <a name="uv_completion"></a>

With `k_uv` set, `apply_uv_completion` of `ir_resummation.py` replaces the
spectrum above $`k_\mathrm{UV}/D(z)`$ by the nonlinear spectrum of the provider,
$`P_\mathrm{UV}`$, times a factor $`A(z)`$ that makes it continuous, as
arXiv:2603.13031 does:

```math
P(k, z) =
\begin{cases}
P_\mathrm{EFT}(k, z), & k \le k_\mathrm{UV}/D(z), \\
A(z)\, P_\mathrm{UV}(k, z), & k > k_\mathrm{UV}/D(z),
\end{cases}
\qquad
A(z) = \frac{P_\mathrm{EFT}\bigl(k_\mathrm{UV}/D(z), z\bigr)}{P_\mathrm{UV}\bigl(k_\mathrm{UV}/D(z), z\bigr)} .
\qquad (5)
```

In the products, $`P_\mathrm{EFT}`$ means the spectrum of equation (5): with
`k_uv` set, it includes the UV completion.

- $`A(z)`$ takes $`P_\mathrm{EFT}`$ interpolated linearly in $`\ln k`$, and
  $`P_\mathrm{UV}`$ interpolated in $`\ln P`$ against $`\ln k`$, at
  $`k_\mathrm{UV}/D(z)`$.
- If $`k_\mathrm{UV}/D(z)`$ is at or above `eval_kmax`, nothing changes at that
  redshift. If it is at or below `eval_kmin`, the whole row becomes
  $`A P_\mathrm{UV}`$, with $`A`$ from the first wavenumber.
- The matching scale grows as $`1/D(z)`$ for the reason of
  [The background counterterms](#background).
- Setting `k_uv` without passing `p_uv_zk` to `EFTPowerProducer.prepare` raises
  a `ValueError` rather than skipping the UV completion.
- The completion comes after the counterterms, so the check of positivity
  covers it.

## IR resummation <a name="ir_resummation"></a>

**Why.** Flows of matter move the two ends of a pair of points separated by
$`r_\mathrm{BAO}`$ = 105 Mpc/h by different amounts, a few Mpc/h, and so smear
the peak of the BAO in the correlation function. A flow much longer than
$`r_\mathrm{BAO}`$ moves both ends together and smears nothing; the factor
$`1 - j_0 + 2 j_2`$ of equation (6) removes it. The smearing damps the wiggles
of $`P(k)`$ by $`e^{-k^2\Sigma^2}`$.

A loop expansion of order $`N`$ holds only the first terms of the series of
this exponential, which fails where $`k^2\Sigma^2`$ comes near 1. IR
resummation keeps the whole exponential, for the wiggles only.

**What the code does.** The block damps the wiggles of each computed piece
(equation (2), `ir_resum_piece` and `ir_damping_factor` of
`ir_resummation.py`). It computes each loop twice with `cudeft.p_mm`, from
$`P_\mathrm{lin}`$ and from $`P_\mathrm{nw}`$, and multiplies their difference
by $`\mathcal{D}_{N-L}`$.

arXiv:2603.13031 instead evaluates each loop on an IR-resummed linear spectrum:
its appendix "Loop Integral Emulator" lists
$`P_{1,\mathrm{SPT}}[P_\mathrm{L}^{\mathrm{IR},1}]`$,
$`P_{1,\mathrm{SPT}}[P_\mathrm{L}^{\mathrm{IR},0}]`$,
$`P_{2,\mathrm{SPT}}[P_\mathrm{L}^{\mathrm{IR},0}]`$ and
$`P_\mathrm{quad}[P_\mathrm{L}^{\mathrm{IR},0}]`$. Because
$`P_\mathrm{L}^{\mathrm{IR},n}(k, z)`$ depends on $`z`$ through $`\Sigma^2(z)`$,
putting it inside the loop integrals would require re-evaluating `cudeft.p_mm`
at every redshift instead of rescaling the $`z = 0`$ loops by $`D(z)^4`$ and
$`D(z)^6`$. `cudeft_pk` keeps piece-by-piece damping so one set of $`z = 0`$
calls serves all `nz` redshifts.

**The damping of the counterterm shapes.** `EFTPowerProducer.prepare` hands the
resummed pieces to `assemble_eft_pk`, which builds every shape of equations (3)
and (4) from them (`counterterm_templates`):

- $`k^2 P_\mathrm{L}`$ ($`c_{s,1}^2`$ at one loop, $`\bar{c}_s^2`$ at two loops)
  and $`k^4 P_\mathrm{L}`$ ($`\bar{c}_4`$): the wiggles of $`P_\mathrm{L}`$ get
  $`\mathcal{D}_N`$;
- $`k^2 P_{1,\mathrm{SPT}}`$ ($`c_{s,1}^2`$ at two loops): those of
  $`P_{1,\mathrm{SPT}}`$ get $`\mathcal{D}_{N-1} = \mathcal{D}_1`$;
- $`k^2 P_\mathrm{quad}`$ ($`c_\mathrm{quad}`$): those of $`P_\mathrm{quad}`$ get
  $`\mathcal{D}_0`$;
- $`k^4`$ ($`\bar{c}_\mathrm{stoch}`$): no wiggles, so no damping.

**The cost.** The calls from $`P_\mathrm{nw}`$ double the calls of `p_mm`, to
six at two loops. The no-wiggle linear spectrum at $`z`$ is
$`P_\mathrm{lin}(k, z)\, P_\mathrm{nw}(k, 0)/P_\mathrm{lin}(k, 0)`$.

**Why the sum in $`\mathcal{D}_n`$.** The loops up to order $`N`$ already hold
the first terms of the series of the damping. For example, the one-loop term
holds $`-k^2\Sigma^2`$ times the wiggles of $`P_\mathrm{L}`$. The sum takes
these terms out of the exponential, so that the damping is not counted twice.
An example with $`y = 1`$ at two loops: $`\mathcal{D}_2 = 2.5/e = 0.920`$,
$`\mathcal{D}_1 = 2/e = 0.736`$ and $`\mathcal{D}_0 = 1/e = 0.368`$.

**The damping scale.** `ir_damping_sigma2` computes

```math
\Sigma^2(0) = \frac{1}{6\pi^2} \int_{q_\mathrm{min}}^{k_\mathrm{IR}} dq\, P_\mathrm{nw}(q, 0)
\left[1 - j_0(q\, r_\mathrm{BAO}) + 2 j_2(q\, r_\mathrm{BAO})\right] ,
\qquad
\Sigma^2(z) = D(z)^2\, \Sigma^2(0) ,
\qquad (6)
```

in (Mpc/h)², with 192 Gauss–Legendre points in $`\ln q`$: the nodes of a
weighted sum that integrates a polynomial of degree up to 383 exactly. $`j_0`$
and $`j_2`$ are spherical Bessel functions. For $`x = q\, r_\mathrm{BAO} \ll 1`$
the bracket is about $`0.3\, x^2`$, so flows with $`q`$ well below
$`1/r_\mathrm{BAO} \approx 0.01`$ h/Mpc add little.

$`k_\mathrm{IR}`$ = `ir_k_s` = 0.2 h/Mpc ends the integral, and
$`q_\mathrm{min}`$ is the larger of the first row of the table of
$`P_\mathrm{lin}`$ and $`10^{-4}`$ h/Mpc. The metadata of the product holds
$`\Sigma^2(0)`$ as `sigma2_0`.

**The no-wiggle spectrum.** `nowiggle_spectrum` divides $`P_\mathrm{lin}`$ by
the smooth fit without wiggles of
[arXiv:astro-ph/9709112](https://arxiv.org/abs/astro-ph/9709112), "Baryonic
Features in the Matter Transfer Function", with $`\Omega_m`$, $`\Omega_b`$,
$`h`$ and $`n_s`$ of the provider (converting the Eisenstein–Hu sound horizon
$`s`$ from Mpc to Mpc/h via $`h s`$ before forming $`0.43\, k\, h s`$).

A discrete sine transform of the logarithm of the ratio maps the wiggles to
distances near $`r_\mathrm{BAO}`$. The code replaces the coefficients from 60
to 220 Mpc/h by a smooth interpolation of their neighbors and transforms back.

From 0.003 to 1 h/Mpc the result joins $`P_\mathrm{lin}`$ with a $`C^2`$
quintic smoothstep window (weight 1 across [0.020, 0.420] h/Mpc, reaching
exact zero with zero first and second derivatives at 0.003 and 1 h/Mpc);
outside, $`P_\mathrm{nw} = P_\mathrm{lin}`$. The docstring of
`nowiggle_spectrum` gives the steps. These settings, $`r_\mathrm{BAO}`$,
$`k_\mathrm{IR}`$ and the 192 nodes are arguments of `EFTPowerProducer`
(`ir_r_bao_h`, `ir_k_s`, `ir_r_lo`, `ir_r_hi`, `ir_n_dst`, `ir_n_q`); the Cobaya
class keeps their defaults.

## Counterterm modes and parameter names <a name="pk_modes"></a>

The coefficients of equations (3) and (4) change with redshift and cosmology.
The block writes them as a background plus a sampled deviation:

```math
\vec{c}(z \mid \Theta) = \vec{c}_\mathrm{bg}(z \mid \Theta) + \Delta\vec{c}(z) .
\qquad (7)
```

$`\Theta`$ stands for the cosmological parameters. $`\vec{c}_\mathrm{bg}`$ is a
fit to the nonlinear spectrum of the provider
([The background counterterms](#background)), or zero if `calibrate_background`
is false. $`\Delta\vec{c}`$ follows the option `counterterm_mode` (Table 1).

The block declares its Cobaya parameters itself, so a YAML file lists each of
them under `params`, with a prior (the allowed range or distribution of the
parameter) or a fixed value.

**Table 1.** The modes of the counterterms and their Cobaya parameters, for
`n_spline` = 9.

| `counterterm_mode` | Δc(z) | Parameters at one loop | Parameters at two loops |
| --- | --- | --- | --- |
| `"constant"` | the same at every z | `cudeft_c_s1_sq` | `cudeft_c_bar_s_sq`, `cudeft_c_s1_sq`, `cudeft_c_quad`, `cudeft_c_bar_4`, `cudeft_c_bar_stoch` |
| `"spline"` | B-splines in z, equation (8) | `cudeft_c_s1_sq_b1` … `cudeft_c_s1_sq_b9` (9) | `cudeft_<name>_b1` … `cudeft_<name>_b9` for each of the five names (45) |
| `"pca"` | principal components, equation (9) | `cudeft_gamma_1` … `cudeft_gamma_<n_pca>` | `cudeft_gamma_1` … `cudeft_gamma_<n_pca>` |

**B-splines.** In the mode `"spline"`, each coefficient $`a`$ is a sum of
$`n_B`$ = `n_spline` cubic B-splines $`B_j(z)`$ (`bspline_basis` of
`ir_resummation.py`):

```math
\Delta c_a(z) = \sum_{j=1}^{n_B} c_{a,j}\, B_j(z) .
\qquad (8)
```

A B-spline is a cubic polynomial on each interval between two knots, the
redshifts where the cubic pieces join. It is nonzero on at most four
neighboring intervals, so a coefficient $`c_{a,j}`$ changes $`\Delta c_a`$
only near the redshifts of $`B_j`$.

The knots are clamped: `spline_zmin` and `spline_zmax` appear four times each,
with $`n_B - 4`$ interior knots evenly spaced between them. The defaults, 9
splines on [0, 4], have the interior knots 2/3, 4/3, 2, 8/3 and 10/3.

- $`\sum_j B_j(z) = 1`$ from `spline_zmin` to `spline_zmax`, so equal
  coefficients give a constant. At the knot $`z = 2`$, $`B_4 = 1/6`$,
  $`B_5 = 2/3`$ and $`B_6 = 1/6`$, and the others are 0.
- At `spline_zmin` only $`B_1`$ is nonzero, and at `spline_zmax` only
  $`B_{n_B}`$: with the defaults, $`\Delta c_a(0) = c_{a,1}`$ and
  $`\Delta c_a(4) = c_{a,9}`$.
- Outside [`spline_zmin`, `spline_zmax`] every $`B_j`$ is 0. The default
  `zmax` of `cudeft_pk` is 4.0, matching `spline_zmax`, and in the modes
  `"spline"` and `"pca"` `initialize` refuses `zmax > spline_zmax` with a
  `LoggedError` so $`\Delta\vec{c}(z)`$ never drops to 0 inside the block's
  redshift grid.
- The $`c_{a,j}`$ are coefficients of the B-splines, not values of
  $`\Delta c_a`$ at fixed redshifts: at $`z = 0.5`$, for example, $`B_2`$ and
  $`B_3`$ both equal 0.457. arXiv:2603.13031 places its spline points every
  $`\Delta z = 0.5`$; the Roman example converts values at these nine
  redshifts into coefficients
  ([python/examples/roman_eft/README.md](../../examples/roman_eft/README.md#pca_method)).

**Principal components.** At two loops the spline mode has 45 coefficients,
and the data constrain only a few combinations of them. A principal component
analysis (PCA) finds these combinations: the eigenvectors of the Fisher matrix
of the coefficients, in the order of decreasing eigenvalue.

An eigenvector of large eigenvalue is a combination that the data measure well
([python/examples/roman_eft/README.md](../../examples/roman_eft/README.md#fisher),
section The Fisher matrix and the figure of merit, defines the Fisher matrix).
The mode `"pca"` samples the amplitudes $`\gamma_i`$ of the first `n_pca`
columns of a matrix $`U`$:

```math
c_{a,j} = \sum_{i=1}^{n_\mathrm{pca}} U_{(a-1) n_B + j,\; i}\; \gamma_i ,
\qquad a = 1, \dots, n_\mathrm{ct} , \quad j = 1, \dots, n_B .
\qquad (9)
```

$`n_\mathrm{ct}`$ is the number of coefficients: 1 at one loop, 5 at two
loops. The rows of $`U`$ are ordered by coefficient, then by spline. Example
at two loops with $`n_B = 9`$: rows 1 to 9 hold $`\bar{c}_s^2`$ at $`B_1`$ to
$`B_9`$, rows 10 to 18 hold $`c_{s,1}^2`$, and rows 37 to 45 hold
$`\bar{c}_\mathrm{stoch}`$. In Python, with indices from 0, the row is
`a*n_spline + j`.

$`U`$ needs $`n_\mathrm{ct} n_B`$ rows (9 at one loop, 45 at two loops) and at
least `n_pca` columns; the block keeps the first `n_pca` columns. Give it as
`pca_basis_file` (`.npy` or `.npz`) or as `pca_basis`, not both;
`load_pca_basis` of `cudeft_pk/model.py` lists the accepted files. No program
of the repository writes this file: the Roman example computes its PCA inside
its scripts.

In the mode `"constant"` the coefficients are the same at every redshift, and
large ones can make $`P_\mathrm{EFT}`$ negative
([FAQ: Why can the mode "constant" make P_EFT negative?](#faq_constant)).

## The background counterterms <a name="background"></a>

With `calibrate_background: true`, the block fits $`\vec{c}_\mathrm{bg}`$ at
each redshift $`z_i`$ of its grid to the nonlinear spectrum $`P_\mathrm{ref}`$
of the provider. With CAMB and `halofit_version: mead2020`, this is HMCode2020,
a fit of the nonlinear spectrum built on the halo model, without the feedback
of baryons.

arXiv:2603.13031 fits in a similar way to an emulator of simulations of dark
matter alone. `fit_background_counterterms` of `ir_resummation.py` minimizes

```math
\chi^2_\mathrm{MPS}(z_i)
= \sum_{k_\mathrm{min} \le k_j \le k_\mathrm{fit}/D(z_i)}
\left[\frac{P_\mathrm{EFT}(k_j, z_i) - P_\mathrm{ref}(k_j, z_i)}{P_\mathrm{ref}(k_j, z_i)}\right]^2
+ \lambda \left\lvert \vec{c}_\mathrm{bg}(z_i) - \vec{c}_\mathrm{bg}(z_{i-1}) \right\rvert^2 .
\qquad (10)
```

- MPS stands for matter power spectrum. $`P_\mathrm{EFT}`$ here has
  $`\vec{c} = \vec{c}_\mathrm{bg}`$. The $`k_j`$ are the wavenumbers of the
  results. $`k_\mathrm{fit}`$ = `k_fit_z0` is the limit at $`z = 0`$: by default
  0.15 h/Mpc at one loop and 0.70 h/Mpc at two loops, the choices of the paper.
- $`k_\mathrm{min}`$ = 0.01 h/Mpc is a choice of the block; the sum of the
  paper has no lower limit.
- The limit grows as $`1/D(z)`$, because the scale where perturbation theory
  fails grows with redshift. For $`P_\mathrm{L} \propto k^n`$ it grows as
  $`D(z)^{-2/(3+n)}`$, and $`1/D(z)`$ is the case $`n = -1`$
  (arXiv:2603.13031, which writes this scale $`k_\mathrm{NL}(z)`$; in this README
  $`k_\mathrm{NL}`$ is the fixed pivot).
- $`\lambda`$ = `fit_lambda` = 0.01 ties each redshift to the one before it, so
  that $`\vec{c}_\mathrm{bg}`$ changes smoothly. The first redshift, $`z = 0`$,
  has no such term. arXiv:2603.13031 uses $`\lambda = 0.01`$ on 513 redshifts
  from 0 to 10, the block on `nz` = 64 from 0 to 4.0, a mean step 3.25 times
  larger.
- For a given slope of $`\vec{c}_\mathrm{bg}`$ in $`z`$, the difference between
  neighbors grows with the step, so the same $`\lambda`$ ties a coarser grid
  more strongly.
- Equation (4) is linear in $`\vec{c}`$, so the minimum is the exact solution of
  a linear least-squares problem, which `np.linalg.lstsq` solves. A redshift
  with fewer than $`n_\mathrm{ct}`$ wavenumbers in its range copies
  $`\vec{c}_\mathrm{bg}(z_{i-1})`$; at $`z = 0`$ it keeps 0. The docstring of
  `fit_background_counterterms` explains the solver.

The fit uses the IR-resummed spectra, and its result enters equation (7).
Without Cobaya, `EFTPowerProducer.prepare` also takes a fixed background, the
argument `c_bg`; it refuses `c_bg` together with `calibrate_background`.

## Products and unit conventions <a name="pk_products"></a>

`cudeft_pk` provides two products. A likelihood asks for
`eft_matter_power` (Table 2) in its `get_requirements` and reads it with
`get_result`.

A likelihood that needs only the interpolator can request
`eft_Pk_interpolator` and read it with `self.provider.get_eft_Pk_interpolator()`,
with `self.provider.get_result("eft_Pk_interpolator")`, or with
`get_eft_Pk_interpolator(extrap_kmin, extrap_kmax)` for custom continuation
limits in 1/Mpc; give both limits, because a limit left out gives no power law
on its side.

**Table 2.** The entries of `eft_matter_power`.

| Entry | Shape and units | Content |
| --- | --- | --- |
| `Pk_interpolator` | k in 1/Mpc, P in Mpc³ | P_EFT(z, k): a `PowerSpectrumInterpolator` of `cudeft_pk/model.py` with the methods `.P(z, k)` and `.logP(z, k)` of Cobaya's interpolator, not a subclass of it |
| `z` | [nz] | the redshifts of the grid |
| `k_h` | [eval_nk], h/Mpc | the wavenumbers of the results |
| `p_eft` | [nz, eval_nk], (Mpc/h)³ | P of equation (5): P_EFT, and above k_UV/D(z) the UV completion when `k_uv` is set |
| `p_linear` | [nz, eval_nk], (Mpc/h)³ | P_lin of the provider, without IR resummation |
| `growth` | [nz] | D(z) |
| `counterterms` | [nz, n_ct] | c(z) of equation (7) |
| `metadata` | dictionary | the settings, `sigma2_0`, the hits of the caches, the SHA-256 digests, h and the units |

**The interpolator.** A cubic spline of $`\ln P`$ in $`z`$ and $`\ln k`$ on the
grid of the block. Outside the wavenumbers of the results, $`\ln P`$ continues
as a straight line in $`\ln k`$, a power law, down to the smaller of
$`10^{-6}`$/Mpc and $`0.1\, h`$ `eval_kmin`, and up to the larger of 250/Mpc
and $`10\, h`$ `eval_kmax`. A redshift outside [0, `zmax`] raises a ValueError.
With arrays `z` and `k`, `.P(z, k)` returns the grid [len(z), len(k)].

**`baryon_suppression`.** The product that Cocoa's likelihoods multiply into
their nonlinear spectrum
([FAQ: How does baryon_suppression drop into existing Cocoa likelihoods?](#faq_baryon_suppression)).
A likelihood asks for it with `{"z": [...], "k": [...]}`, with $`k`$ in 1/Mpc.

The block returns a dictionary with one entry for each requested redshift: the
array of $`S(k, z) = P_\mathrm{EFT}(k, z)/P_\mathrm{NL,base}(k, z)`$ at the
requested $`k`$. $`P_\mathrm{NL,base}`$ is the nonlinear spectrum of the
provider. $`S`$ comes from a cubic spline of $`\ln S`$ in $`z`$ and $`\ln k`$
on the grid of the block, with these rules:

- below `eval_kmin`, $`\ln S`$ tapers linearly in $`\ln k`$ from its value at
  `eval_kmin` to 0 ($`S = 1`$) at $`0.1 \times`$ `eval_kmin`, and $`S = 1`$ at
  and below $`0.1 \times`$ `eval_kmin` and above `zmax`;
- above `eval_kmax`, $`S`$ keeps its value at `eval_kmax`;
- with `k_uv`, $`S = A(z)`$ from $`k_\mathrm{UV}/D(z)`$ on, if
  $`k_\mathrm{UV}/D(z)`$ is below `eval_kmax`.

When more than one likelihood requests `baryon_suppression` on the same `k`
grid, `must_provide` computes the union of their requested `z` values. If two
likelihoods request different `k` grids, `must_provide` raises a `LoggedError`
rather than overwriting the earlier request.

Above `eval_kmax` the two products differ: the interpolator continues
$`P_\mathrm{EFT}`$ as a power law, while $`S`$ keeps its last value and so
follows the likelihood's own spectrum. The block asks the provider for its
nonlinear spectrum when a likelihood requests `baryon_suppression`, and also
when `k_uv` is set or `calibrate_background` is true.

## Configuration options <a name="pk_options"></a>

Table 3 lists the YAML options of `cudeft_pk`, in YAML spelling.

**Table 3.** The options of `cudeft_pk`.

| Option | Default | Meaning |
| --- | --- | --- |
| `loop_order` | `2` | the loop order N, 1 or 2 |
| `lambda_cutoff` | `10.0` | the cutoff Λ of the loops [h/Mpc] |
| `use_ir_resummation` | `true` | IR resummation, equation (2) |
| `counterterm_mode` | `"constant"` | `"constant"`, `"spline"` or `"pca"` (Table 1) |
| `n_spline`, `spline_zmin`, `spline_zmax` | `9`, `0.0`, `4.0` | the number of B-splines and their redshift range |
| `n_pca` | `5` | the columns of U that the mode `"pca"` keeps |
| `pca_basis_file`, `pca_basis` | `null`, `null` | U as a `.npy` or `.npz` file, or as a matrix; one of them in the mode `"pca"` |
| `calibrate_background` | `false` | fit c_bg(z) ([The background counterterms](#background)) |
| `k_fit_z0` | `null` | k_fit of equation (10) [h/Mpc]; `null` gives 0.15 at one loop and 0.70 at two loops |
| `fit_lambda` | `0.01` | λ of equation (10) |
| `k_uv` | `null` | k_UV of equation (5) [h/Mpc]; `null` gives no UV completion |
| `k_nl` | `1.0` | the pivot k_NL [h/Mpc] |
| `zmax`, `nz` | `4.0`, `64` | the grid of redshifts: nz points from 0 to zmax, evenly spaced; nz at least 4 |
| `power_nk` | `512` | the rows of the table of P_lin(k, 0), at least 4 |
| `eval_nk`, `eval_kmin`, `eval_kmax` | `96`, `0.001`, `5.0` | the wavenumbers of the results [h/Mpc], evenly spaced in ln k; eval_nk at least 4 |
| `kmax_boltzmann` | `10.0` | k_max of the provider [1/Mpc] |
| `growth_k` | `0.05` | the wavenumber of D(z) [1/Mpc] |
| `use_emulator` | `0` | 0: CAMB; 2: EMUL2 ([FAQ: How do the blocks work with EMUL2 instead of CAMB?](#faq_emul2)) |
| `epsrel`, `epsabs`, `epsabs_scale`, `n_calls`, `device` | `0.001`, `0.0005`, `true`, `null`, `"auto"` | the accuracy and the device of `cudeft.p_mm` |
| `reject_negative_pk` | `true` | refuse a point with P_EFT ≤ 0 ([Two-level caching and negative-power rejection](#pk_cache)) |

The section [The functions p_mm and b_mmm](../../../README.md#functions) of the
main README explains the options of `p_mm`. Their defaults were chosen with
$`\Lambda`$ = 10 h/Mpc and $`0.005 \le k \le 0.5`$ h/Mpc
([How the default accuracy was chosen](../../../README.md#default_accuracy) of
the main README).

The block evaluates from `eval_kmin` = 0.001 to `eval_kmax` = 5 h/Mpc, and the
YAML example below uses $`\Lambda`$ = 50 h/Mpc. A dedicated RTX 3090 accuracy
check at $`\Lambda = 50`$ h/Mpc across 96 wavenumbers from 0.001 to 6 h/Mpc
([roman_lambda50_accuracy.json](../../examples/roman_eft/results/roman_lambda50_accuracy.json))
confirms that the defaults stay below 0.10% of $`P_\mathrm{EE2}(k, z = 0)`$ for
all six calls (`"1"`, `"quad"`, `"2"` on both $`P_\mathrm{lin}`$ and
$`P_\mathrm{nw}`$) with zero sample-cap warnings.

The settings of IR resummation, $`k_\mathrm{min}`$ of the fit (0.01 h/Mpc) and
the sizes of the caches (8 each) are not options of the Cobaya class; it keeps
the defaults of `EFTPowerProducer`.

## Two-level caching and negative-power rejection <a name="pk_cache"></a>

`EFTPowerProducer` keeps two caches of results. The key of a result is a short
code computed from every input of its calculation, here a SHA-256 digest:
SHA-256 maps any sequence of bytes to 256 bits, and different inputs give
different digests in practice. A call with the key of a kept result returns
that result. Each cache holds at most 8 entries; when it is full, the entry
used least recently leaves it (LRU).

1. **The loop cache.** Its key covers the bytes of the table of $`k`$, of
   $`P_\mathrm{lin}(k, 0)`$ and of the wavenumbers of the results, and the
   settings of the loops. With IR resummation they include its settings and the
   four parameters of the smooth fit of arXiv:astro-ph/9709112. It keeps the
   results of `cudeft.p_mm` at $`z = 0`$, from $`P_\mathrm{lin}`$ and, with IR
   resummation, from $`P_\mathrm{nw}`$, and $`\Sigma^2(0)`$.
2. **The output cache.** Its key adds to the loop key the redshifts,
   $`D(z)`$, the counterterm parameters, $`P_\mathrm{lin}(k, z)`$,
   $`P_\mathrm{UV}`$, $`U`$, and the settings of the counterterms, of the fit
   and of the UV completion. It keeps the final arrays.

`prepare` computes both SHA-256 keys up front and checks the output cache first,
before consulting the loop cache or calling `p_mm`. An output hit therefore
never triggers a needless loop calculation even when `output_cache_size`
exceeds `loop_cache_size` or earlier points failed the positivity check. A call
that changes only counterterm parameters misses the output cache, hits the loop
cache, and repeats only the background fit (if any) and array operations on
`nz` × `eval_nk` = 64 × 96 = 6,144 numbers. A change of cosmology changes the
bytes of the table, and with them both keys, so the block never returns loops
from another cosmology. Every returned array and nested metadata dictionary is
a fresh copy, so caller writes cannot change the cache.

**Negative power.** After the assembly and the UV completion, `prepare` raises
`NonPositivePowerError`, a subclass of ValueError, if a value of
$`P_\mathrm{EFT}`$ is not finite, or is zero or negative. `calculate` raises it
as well if a ratio of `baryon_suppression` is not positive. Large counterterms
cause it ([FAQ: Why can the mode "constant" make P_EFT negative?](#faq_constant)).

- With `reject_negative_pk: true`, `calculate` catches the error and returns
  `False`. Cobaya then gives the point zero likelihood, $`\ln L = -\infty`$, and
  the chain goes on.
- With `false`, the error reaches Cobaya. Cobaya stops if the option
  `stop_at_error` of the block is true, and else also gives the point zero
  likelihood (`Theory.check_cache_and_compute` of `cobaya/theory.py`).

## Cobaya YAML examples <a name="pk_yaml"></a>

The example below sets two loops in the mode `"pca"`, with the background fit,
the UV completion at $`k_\mathrm{UV}`$ = 0.5 h/Mpc and the cutoff
$`\Lambda`$ = 50 h/Mpc of arXiv:2603.13031. The likelihood and the
cosmological parameters of CAMB are left out.

```yaml
theory:
  camb:
    extra_args:
      halofit_version: mead2020
      num_massive_neutrinos: 1
  cudeft_pk:
    class: cudeft.theory.cudeft_pk.cudeft_pk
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

- `pca_basis_file` names a matrix of the user with 45 rows and at least 5
  columns (equation (9)).
- The priors are an example. arXiv:2603.13031 derives its priors on the
  amplitudes from hydrodynamical simulations.
- With $`\Lambda`$ = 50 h/Mpc the table of $`P_\mathrm{lin}(k, 0)`$ reaches
  `eval_kmax` + 2Λ = 105 h/Mpc. Above `kmax_boltzmann`, 10/Mpc, the provider
  continues $`P_\mathrm{lin}`$ as a power law.

# The tree-level bispectrum block, cudeft_bispectrum <a name="cudeft_bispectrum"></a>

`cudeft_bispectrum` computes the matter bispectrum at tree level on the
four-dimensional table that the 3PCF code of CosmoLike reads. The 3PCF, the
three-point correlation function, is the average product of a field at the
three corners of a triangle: the counterpart of the bispectrum in position
space.

The block `bihalofit` of CosmoLike Core gives the nonlinear matter bispectrum
of a fitting formula. In its mode `baseline_mode: table`, its products and
table have the names and the layout of this block, so a likelihood that reads
such a native table can take either block.

## The tree-level formula and four-dimensional table <a name="bisp_equations"></a>

With $`P_i = P_\mathrm{L}(k_i, z)`$, the bispectrum at tree level is

```math
B_\mathrm{tree}(k_1, k_2, k_3; z)
= 2 F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2
+ 2 F_2(\mathbf{k}_1, \mathbf{k}_3) P_1 P_3
+ 2 F_2(\mathbf{k}_2, \mathbf{k}_3) P_2 P_3 ,
\qquad (11)
```

with $`F_2(\mathbf{a}, \mathbf{b}) = 5/7 + (\mu/2)(a/b + b/a) + (2/7)\mu^2`$ and
$`\mu`$ the cosine of the angle between the vectors $`\mathbf{a}`$ and
$`\mathbf{b}`$ ([source/README.md](../../../source/README.md#kernels), section
The kernels F_n and G_n). It describes gravity alone: no counterterm and no
baryons.

**The coordinates.** Sort the sides: $`k_s \le k_m \le k_\ell`$, the short, the
middle and the long side. The table uses $`r = k_m`$, $`u = k_s/k_m`$ and
$`v = (k_\ell - k_m)/k_s`$:

```math
k_m = r , \qquad k_s = u\, r , \qquad k_\ell = (1 + u v)\, r ,
\qquad 0 < u \le 1 , \quad 0 \le v \le 1 .
\qquad (12)
```

$`v \le 1`$ follows from the triangle inequality $`k_\ell \le k_m + k_s`$, and
$`v \ge 0`$ from $`k_\ell \ge k_m`$. One point of the table is one value of
$`(z, \ln r, \ln u, v)`$.

**The angle for b_mmm.** `cudeft.b_mmm` takes $`k_1`$, $`k_2`$ and the angle
`k2_theta` between the vectors $`\mathbf{k}_1`$ and $`\mathbf{k}_2`$; then
$`\mathbf{k}_3 = -\mathbf{k}_1 - \mathbf{k}_2`$ closes the triangle. The
producer sets $`k_1 = k_m`$ and $`k_2 = k_s`$. From
$`k_\ell^2 = k_m^2 + k_s^2 + 2 k_m k_s \cos\theta`$:

```math
\cos\theta = v + \tfrac{1}{2}\, u\, (v^2 - 1) .
\qquad (13)
```

Examples:

- equilateral, $`u = 1`$ and $`v = 0`$: $`\cos\theta = -1/2`$, so
  $`\theta = 2\pi/3`$, the angle of 120° between the two vectors;
- isosceles with $`k_\ell = k_m`$, $`v = 0`$: $`\cos\theta = -u/2`$;
- folded, $`v = 1`$ for any $`u`$: $`\cos\theta = 1`$, so $`\mathbf{k}_s`$
  points along $`\mathbf{k}_m`$ and $`k_\ell = k_m + k_s`$;
- squeezed, $`u \to 0`$: $`\cos\theta \to v`$, so there $`v`$ is the cosine of
  the angle between the short and the middle side.

**The table.** By default it has 49 × 193 × 97 × 33 = 30,271,857 values, 231
MiB, on evenly spaced axes:

- $`z`$ from 0 to 3.1;
- $`\ln r`$ from −18 to 12, with $`r`$ in h/Mpc, so $`r`$ from
  $`1.5 \times 10^{-8}`$ to $`1.6 \times 10^{5}`$ h/Mpc;
- $`\ln u`$ from −24 to 0, so $`u`$ down to $`3.8 \times 10^{-11}`$;
- $`v`$ from 0 to 1.

`log_bispectrum` holds $`\ln B_\mathrm{tree}`$, with $`B`$ in (Mpc/h)⁶, as one
flat array in C order: $`v`$ runs fastest, and the point
$`(i_z, i_k, i_u, i_v)`$ is at $`((i_z n_k + i_k) n_u + i_u) n_v + i_v`$.
Example with the defaults: $`(1, 0, 0, 2)`$ is at
$`193 \times 97 \times 33 + 2 = 617{,}795`$.

## How the table is filled <a name="bisp_fill"></a>

**Two regions.** The producer computes each triangle in one of two ways.

- With `cudeft.b_mmm(..., term="0")`, on the processor, in chunks of
  `block_size` triangles: the triangles with $`u \ge 10^{-4}`$,
  $`k_s > 10^{-5}`$ h/Mpc, $`\lvert\ln k\rvert \le 40`$ for each side and for
  $`k_m + k_s`$, $`\ln P`$ of each side from −300 to 48, and $`\ln P`$ at most
  48 at $`k_m + k_s`$.
- With the same formula in a form without cancellation
  ([FAQ: How does cudeft_bispectrum handle ultra-squeezed triangles?](#faq_squeezed)):
  all other triangles. These are all triangles if the table of
  $`P_\mathrm{lin}`$ has $`\lvert\ln k\rvert > 48`$ or $`\ln P > 48`$ in a row.

With the default axes, the conditions on $`u`$, $`k_s`$ and $`\ln k`$ keep
149,193 of the 617,793 triangles of a slice, 24%, in the first region; the
conditions on $`\ln P`$ can only move more to the second. The metadata entries
`cudeft_triangles` and `corner_triangles` give the counts of a run.

The bounds keep a margin from the limits of `b_mmm`: it refuses a $`\ln k`$ or
a $`\ln P`$ beyond 50, counts a side of $`10^{-6}`$ h/Mpc or less as zero, and
loses digits at small $`u`$. The comments of the constants of
`cudeft_bispectrum/model.py` give each reason.

**The redshifts.** The option `growth_mode` chooses one of two ways.

- `"factorized"`, the default: one slice at $`z = 0`$, then
  $`\ln B(z) = \ln B(0) + 4 \ln D(z)`$, with $`\ln D`$ interpolated linearly in
  $`z`$ between the background redshifts. It is exact when the growth does not
  depend on $`k`$.
- `"evolving"`: each slice from $`P_\mathrm{lin}(k, z)`$ of the provider, with
  $`\ln P`$ interpolated linearly in $`z`$ between the background redshifts. It
  keeps the dependence of the growth on $`k`$ that massive neutrinos cause, and
  it computes 49 slices instead of one.

**The linear spectrum.** The block reads $`P_\mathrm{lin}(k, 0)`$ on
`power_nk` = 256 rows, evenly spaced in $`\ln k`$ from $`10^{-5}`$ to
$`10^{3}`$ h/Mpc. Above `kmax_boltzmann` = 5/Mpc the provider continues its
spectrum as a power law. A table that is not evenly spaced in $`\ln k`$, from
the option `power_k`, is interpolated linearly in $`\ln P`$ onto the larger of
its length and 256 even rows.

Between rows the producer uses the rule of `cudeft`: a straight line of
$`\ln P`$ against $`\ln k`$, continued beyond the first and the last row. With
the defaults, the nodes with $`\ln r`$ below −11.5 or above 6.9, and all short
sides below $`10^{-5}`$ h/Mpc, lie outside the rows: there $`P_\mathrm{lin}`$,
and so $`B_\mathrm{tree}`$, is this power-law continuation.

**The cache.** The producer keeps the last table with its cached arrays frozen
read-only. A call with the same inputs, and so the same SHA-256 key, returns a
fresh deep copy with writable arrays without recomputing; caller writes cannot
change the cache. `cache_stats()` reports cumulative hits and misses.

## Products and CosmoLike 3PCF handoff <a name="bisp_products"></a>

`cudeft_bispectrum` provides the two products of Table 4. The native table is
in h-units: $`r`$ in h/Mpc and $`B`$ in (Mpc/h)⁶.

**Table 4.** The products of `cudeft_bispectrum`.

| Product | Entry | Content |
| --- | --- | --- |
| `matter_bispectrum` | `native` | the axes `z`, `logk` (ln r), `logu`, `v`; `log_bispectrum`, the flat array of ln B; the integers `boost` and `clamp` |
| | `metadata` | `growth_mode`, the units, the counts `cudeft_triangles` and `corner_triangles` of the two regions, the digests `input_sha256` and, with `native_input_hash`, `native_input_sha256`, `use_emulator`, `growth_k` |
| | `background_z`, `background_omega_m_z` | the background redshifts and Ω_m(z) |
| `matter_bispectrum_background` | `z`, `omega_m_z` | the same two arrays |

- `boost` and `clamp` are for the table reader of CosmoLike. `boost` is
  `baseline_boost`, a factor that refines the table. `clamp` is 0 for
  `baseline_domain: error`, which refuses a point outside the table, and 1 for
  `baseline_domain: clamp`, which takes the value at the edge.
  `cudeft_bispectrum` does not use them itself.
- The background has `background_nz` = 125 redshifts from 0 to the last
  redshift of the table. With CAMB, $`\Omega_m(z)`$ is the sum of
  $`\Omega_b(z)`$, $`\Omega_\mathrm{cdm}(z)`$ and
  $`\Omega_{\nu,\mathrm{massive}}(z)`$ of the provider. With EMUL2 it comes from
  equation (15)
  ([FAQ: How do the blocks work with EMUL2 instead of CAMB?](#faq_emul2)).
- Cocoa's likelihood `des_3pcf` requests `matter_bispectrum` and passes its
  `native` table to CosmoLike. The test
  `test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf` passes `native` as
  `baseline` to
  `cosmolike_core.raw.threepcf.physics_model_notebook_with_bispectrum`, if
  `cosmolike_core` is installed ([Verification tests](#tests)).

## Configuration options <a name="bisp_options"></a>

Table 5 lists the YAML options of `cudeft_bispectrum`, in YAML spelling.

**Table 5.** The options of `cudeft_bispectrum`.

| Option | Default | Meaning |
| --- | --- | --- |
| `baseline_nz`, `baseline_nk`, `baseline_nu`, `baseline_nv` | `49`, `193`, `97`, `33` | the points of the four axes, at least 4 each |
| `baseline_zmax` | `3.1` | the last redshift of the table; the first is 0 |
| `baseline_logk_min`, `baseline_logk_max` | `-18.0`, `12.0` | the range of ln r, with r in h/Mpc |
| `baseline_logu_min` | `-24.0` | the first ln u, below 0; the last is 0 |
| `baseline_z`, `baseline_logk`, `baseline_logu`, `baseline_v` | `null` | explicit axes, evenly spaced, in place of the counts and ranges |
| `background_nz`, `background_z` | `125`, `null` | the background redshifts, or an explicit axis from 0 |
| `power_nk`, `power_k` | `256`, `null` | the rows of P_lin(k, 0) from 10⁻⁵ to 10³ h/Mpc, or an explicit axis [h/Mpc] |
| `baseline_boost` | `1` | `boost` of the native table |
| `baseline_domain` | `"error"` | `"error"` or `"clamp"`: `clamp` of the native table |
| `growth_mode` | `"factorized"` | `"factorized"` or `"evolving"` |
| `block_size` | `65536` | the triangles of one call of `cudeft.b_mmm` |
| `lambda_cutoff` | `10.0` | Λ [h/Mpc]; `b_mmm` checks it for every term, also without an integral |
| `native_input_hash` | `false` | add the SHA-256 digests of the output arrays to the metadata, at the cost of a second pass over the table |
| `kmax_boltzmann` | `5.0` | k_max of the provider [1/Mpc] |
| `growth_k` | `0.05` | the wavenumber of D(z) [1/Mpc] |
| `use_emulator` | `0` | 0: CAMB; 2: EMUL2 |

## Cobaya YAML example <a name="bisp_yaml"></a>

The example below computes the default table with the growth factor of CAMB.
The likelihood and the cosmological parameters of CAMB are left out.

```yaml
theory:
  camb:
    extra_args:
      halofit_version: mead2020
      num_massive_neutrinos: 1
  cudeft_bispectrum:
    class: cudeft.theory.cudeft_bispectrum.cudeft_bispectrum
    growth_mode: factorized
    baseline_boost: 1
    baseline_domain: error
```

# Verification tests <a name="tests"></a>

**Step :one:** Run the tests of the two blocks and of the functions of
`ir_resummation.py` at the root of the repository, in the environment of
[Installing the optional dependencies](#install).

```bash
python -m pytest -v tests/test_theory_eft_pk.py tests/test_theory_bispectrum.py tests/test_roman_eft_helpers.py
```

[FAQ: Why does pytest skip some tests?](../../../tests/README.md#skipped) of
tests/README.md lists what pytest skips without SciPy, Cobaya, CAMB or
`cosmolike_core`. The CosmoLike 3PCF handoff test
`test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf` is its own test function
and skips cleanly via `pytest.importorskip("cosmolike_core")` when
`cosmolike_core` is absent.

The section
[The tests of the theory blocks and of the Roman helpers](../../../tests/README.md#theory_tests)
of tests/README.md says what each test proves and how. What the tests cover and
what they leave out:

- `EFTPowerProducer`: tests both one-loop and two-loop paths, direct parity
  with `cudeft.p_mm` on non-uniform `k_eval_h`, cosmology-change cache misses,
  output-before-loop cache ordering, nested metadata isolation, cumulative
  `k_lin_h` step-drift rejection, `k_uv` without `p_uv_zk` rejection, all three
  counterterm modes (`"constant"`, `"spline"` in array and dict forms, and
  `"pca"` with non-zero amplitudes verified against `bspline_basis` and
  `"spline"`), and `build_interpolator` unit conversion (`h=None` vs physical
  `1/Mpc` and `Mpc^3`).
- `cudeft_pk` inside Cobaya: runs with `stop_at_error: True` at one loop
  (`external:`) and at two loops (`class:`), verifies exact `< 1e-8` node
  parity of `baryon_suppression` against $`P_\mathrm{EFT}/P_\mathrm{NL,base}`$,
  `get_eft_Pk_interpolator()` (default and custom limits),
  `get_result("eft_Pk_interpolator")`, multi-likelihood `baryon_suppression`
  `z`-union merging, conflicting `k`-grid rejection, `zmax > spline_zmax`
  rejection, and `get_cobaya_class()` import safety.
- `cudeft_bispectrum`: checks the table against `b_mmm`, checks the log-space
  corner evaluator `_eval_corner_chunk` directly against `b_mmm` on moderate
  triangles, checks cache hit/miss counters and mutation isolation, compares
  `"evolving"` against `"factorized"`, checks `get_cobaya_class()` import
  safety, runs Cobaya via `class:` with `stop_at_error: True`, and checks the
  `cosmolike_core` 3PCF handoff in its own skippable test.
- Still outside the automated test suite: the EMUL2 route (`use_emulator: 2`)
  of either block, loading `pca_basis_file` from disk, `reject_negative_pk`
  rejection inside Cobaya, `growth_mode: evolving` inside Cobaya, and the Cocoa
  symlink discovery route.

# Appendices about the theory blocks <a name="appendix_theory"></a>

## :interrobang: FAQ: How does baryon_suppression drop into existing Cocoa likelihoods? <a name="faq_baryon_suppression"></a>

Cocoa's likelihoods of cosmic shear and 3×2pt (shear, galaxy-galaxy lensing and
galaxy clustering), such as those of the project `lsst_y1`, have the YAML option
`external_baryon_suppression`. With it, the likelihood requests the product
`baryon_suppression` on its own nodes of $`z`$ and of $`k`$ (in 1/Mpc), and
multiplies its nonlinear spectrum by $`S`$ at each node: it adds $`\ln S`$ to
$`\ln P`$.

`lsst_y1` then turns off its own baryon options `use_baryon_pca` and
`add_baryons_on_dv`. The name says what the product usually holds, a ratio of
spectra with and without baryons; the likelihood takes any positive ratio.

With `cudeft_pk`, $`S = P_\mathrm{EFT}/P_\mathrm{NL,base}`$, so the likelihood
uses $`P_\mathrm{lik}\, P_\mathrm{EFT}/P_\mathrm{NL,base}`$, where
$`P_\mathrm{lik}`$ is its own nonlinear spectrum.

- This is $`P_\mathrm{EFT}`$, up to the interpolation of $`S`$ and inside the
  grid of the block ([Products and unit conventions](#pk_products)), if the
  likelihood takes the nonlinear spectrum of the same provider: in `lsst_y1`,
  `non_linear_emul: 2`, the nonlinear spectrum of CAMB.
- It is not $`P_\mathrm{EFT}`$ if the likelihood uses another model: in
  `lsst_y1`, `non_linear_emul: 1`, EuclidEmulator2, an emulator of simulations
  of dark matter.

No code of the likelihood changes.

## :interrobang: FAQ: Why does cudeft_pk use two SHA-256 caches? <a name="faq_two_level_cache"></a>

The loop cache serves calls that change only the counterterm parameters
([Two-level caching and negative-power rejection](#pk_cache)). Cobaya makes
such calls when its MCMC sampler (Markov chain Monte Carlo) changes the
counterterm parameters at a fixed cosmology.

The counterterm parameters enter only `cudeft_pk`, while the cosmological
parameters also enter CAMB. Cobaya then keeps the result of CAMB and runs
`cudeft_pk` again, and the loop cache returns the loops.

Cobaya itself keeps the last three states of each block, so a state that comes
back after one or two steps never reaches `calculate`. The output cache serves
older states, states after `must_provide` cleared Cobaya's cache, and scripts
that call `prepare` directly.

At the start of an MCMC, Cobaya measures the speed of each block at new
cosmologies (option `measure_speeds`, true by default). There `cudeft_pk`
computes its loops, so Cobaya counts it as slow and oversamples the counterterm
parameters little. To use the cheap counterterm steps, give the MCMC the
option `blocking`, the parameter blocks and their oversampling factors, or the
speeds of the blocks.

## :interrobang: FAQ: Why can the mode "constant" make P_EFT negative? <a name="faq_constant"></a>

In the mode `"constant"` without a background, the coefficients are the same at
every redshift. Relative to $`P_\mathrm{L}`$, the loops shrink as $`D(z)^2`$,
but the counterterm $`2\pi^2 c\, (k/k_\mathrm{NL})^2 P_\mathrm{L}`$ does not.

- Without `k_uv`, $`P_\mathrm{EFT}`$ is used, and checked, up to `eval_kmax` =
  5 h/Mpc at every redshift; with `k_uv`, up to $`k_\mathrm{UV}/D(z)`$, which
  grows with redshift.
- The counterterm can then exceed $`P_\mathrm{L}`$ and make
  $`P_\mathrm{EFT} \le 0`$: $`c = 0.05`$ at $`k = 2`$ h/Mpc gives
  $`2\pi^2 \times 0.05 \times 4 = 3.9`$ times $`P_\mathrm{L}`$.
- arXiv:2603.13031 uses a background fit at every redshift with deviations in
  B-splines and a PCA: the modes `"spline"` or `"pca"` with
  `calibrate_background: true`.

## :interrobang: FAQ: How does cudeft_bispectrum handle ultra-squeezed triangles? <a name="faq_squeezed"></a>

The table reaches $`\ln r = -18`$ and $`\ln u = -24`$, so
$`u \approx 3.8 \times 10^{-11}`$. There `b_mmm` fails in two ways: a side of
$`10^{-6}`$ h/Mpc or less counts as zero, and two terms of equation (11)
cancel. The second region therefore uses another form of the same formula
(`_eval_corner_chunk` and `_triangle_geometry` of
`cudeft_bispectrum/model.py`):

```math
\ln B_\mathrm{tree} = \ln 2 + \ln P_s + \ln P_m
+ \ln\!\left[ r_{sm} + r_{s\ell}\, e^{\Delta}
- \frac{v}{2u}\left(e^{\Delta} - 1\right)
+ \frac{F_2(\mathbf{k}_m, \mathbf{k}_\ell)}{u^2}\, e^{2\ln u + \ln P_\ell - \ln P_s} \right] ,
\qquad
\Delta = \ln P_\ell - \ln P_m .
\qquad (14)
```

**The cancellation.** $`F_2(\mathbf{k}_s, \mathbf{k}_m) = r_{sm} + v/(2u)`$ and
$`F_2(\mathbf{k}_s, \mathbf{k}_\ell) = r_{s\ell} - v/(2u)`$, where $`r_{sm}`$
and $`r_{s\ell}`$ (`reg_sm` and `reg_sl`) stay finite as $`u \to 0`$. The two
terms $`\pm v/(2u)`$ cancel into $`(v/2u)\, P_s (P_m - P_\ell)`$, which
equation (14) writes with $`e^{\Delta} - 1`$.

The comments of `_triangle_geometry` and `_eval_corner_chunk` give the other
steps. `test_tree_bispectrum_matches_cudeft_and_caches` compares
`_eval_corner_chunk` directly against `b_mmm` on moderate triangles within
$`10^{-11}`$, and checks on the full grid that the values are finite, follow
the scaling with $`D(z)`$ and $`P_\mathrm{lin}`$, agree between the two growth
modes, and repeat their bits ([Verification tests](#tests)).

## :interrobang: FAQ: How do the blocks work with EMUL2 instead of CAMB? <a name="faq_emul2"></a>

Set `use_emulator: 2` in the block. EMUL2 is the hybrid mode of Cocoa: emulators
replace CAMB for $`P(k, z)`$ and the distances, and the densities come as the
parameters `omegam` and `omegab`. The two blocks then request other inputs from
the provider.

- `cudeft_pk` requests `omegam` and `omegab` in place of CAMB's `Omega_b`,
  `Omega_cdm` and `Omega_nu_massive` at $`z = 0`$. In both modes it also
  requests `ns`, $`H(z = 0)`$ and the spectra. $`\Omega_m`$, $`\Omega_b`$ and
  $`n_s`$ serve only the smooth fit of arXiv:astro-ph/9709112 in the no-wiggle
  spectrum; $`h = H(0)/100`$ also converts the units of the spectra.
- `cudeft_bispectrum` requests `H0`, `omegam`, `omegab`, `mnu`, $`H(z)`$ on the
  background redshifts and the linear spectrum, in place of $`\Omega_b(z)`$,
  $`\Omega_\mathrm{cdm}(z)`$, $`\Omega_{\nu,\mathrm{massive}}(z)`$ and $`H(0)`$.
  It computes

  ```math
  \Omega_m(z) = \Omega_m (1 + z)^3 \left[\frac{H(0)}{H(z)}\right]^2 ,
  \qquad (15)
  ```

  which counts all of $`\Omega_m`$ as matter that dilutes as $`(1 + z)^3`$. It
  checks `omegab` and `mnu` (finite, not negative) but does not use them.
