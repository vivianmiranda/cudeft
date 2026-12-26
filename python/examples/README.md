# The examples of cudeft

The main example, `matter_power.py`, is written to be read from top to bottom.
It takes the linear matter power spectrum of a cosmological model from CAMB, a
program that computes it from the cosmological parameters. It computes loop
integrals with `cudeft`, and saves tables and a figure in the folder where it
runs. The helper `camb_spectrum.py` runs CAMB.

The tables hold what a likelihood code, the program that compares a model with
the data, needs for the nonlinear matter power spectrum: the loop terms up to
two loops and the counterterm shape quad, on a coarse grid of wavenumbers, at
four redshifts.

# Table of contents
1. [Overview](#overview)
2. [Installing the extra packages](#install)
3. [Running an example](#run)
4. [The main example, matter_power.py, step by step](#matter_power)
    1. [The settings](#settings)
    2. [The wavenumbers](#wavenumbers)
    3. [The linear spectrum and the growth factor](#spectrum)
    4. [The loops at z = 0](#loops)
    5. [The rescaling and the tables](#tables)
    6. [The figure](#figure)
5. [The linear spectrum, camb_spectrum.py](#camb_spectrum)
6. [The call of the main example, in short](#call)

### Common questions raised by developers

7. [Appendices about the examples](#appendix_examples)
    1. [FAQ: How can users change the cosmological model?](#change_model)
    2. [FAQ: How can users run an example on the GPU?](#gpu)
    3. [FAQ: Why does matter_power.py make a warm-up call?](#warm_up)

# Overview <a name="overview"></a>

Perturbation theory writes the matter power spectrum as a series in the
linear power spectrum $`P_\mathrm{lin}(k, z)`$:

```math
P_{mm}(k, z) = P_\mathrm{lin}(k, z) + P_\text{1-loop}(k, z)
+ P_\text{2-loop}(k, z) + \text{counterterms} .
\qquad (1)
```

Here $`k`$ is the wavenumber in h/Mpc, with $`h = H_0/(100\ \mathrm{km/s/Mpc})`$
and $`H_0`$ the expansion rate today, and $`z`$ is the redshift. The subscript
$`mm`$ says that both fields of the spectrum are the matter. The columns
`P_1loop` and `P_2loop` of the tables hold $`P_\text{1-loop}`$ and
$`P_\text{2-loop}`$.

A loop term is an integral over a loop momentum $`\mathbf{q}`$, a momentum
that the wavenumber $`k`$ of the result does not fix: one at one loop, two at
two loops. The integrand holds linear spectra and the kernels $`F_n`$:
fractions of polynomials in the momenta that give the density of order $`n`$
from $`n`$ linear densities. The digits of $`P_{22}`$ and $`P_{13}`$ are the
orders of the two densities that they correlate.

- $`P_\text{1-loop} = P_{22} + P_{13}`$ has two factors $`P_\mathrm{lin}`$
  in its integrands, and $`P_\text{2-loop}`$ has three.
- The effective field theory (EFT) of large-scale structure adds the
  counterterms: shapes in $`k`$ with free coefficients, which an analysis fits
  to data.

`cudeft.p_mm` computes the loop terms, and the shape `"quad"`: a free
coefficient times $`k^2`$ times this shape is a counterterm. The
[Overview](../../README.md#overview) of the main README explains the terms.

The folder holds two programs and one subfolder:

- `camb_spectrum.py`, whose function `matter_spectra` runs CAMB and returns
  the linear and the nonlinear spectra and the growth factor $`D(z)`$;
- `matter_power.py`, the main example, which imports `matter_spectra`;
- [roman_eft/](roman_eft/README.md), a forecast, the expected precision of a
  future survey, for the cosmic shear of the Roman Space Telescope with the
  EFT at two loops. Cosmic shear is the distortion of galaxy images by the
  matter along the line of sight. The example uses the EFT functions of
  `cudeft.theory` ([python/cudeft/theory/README.md](../cudeft/theory/README.md))
  and the package `cosmolike-core`.

The Roman example repeats three calculations of
[arXiv:2603.13031](https://arxiv.org/abs/2603.13031), "Towards the Two-Loop
EFTofLSS in Galaxy Lensing Surveys": the scale cuts, the smallest angular
scales that a model may describe; the fits of four models of the power
spectrum; and the forecast of $`S_8`$, a measure of the amplitude of the
matter fluctuations. Its page lists where it differs from the paper.

Python finds `camb_spectrum.py` next to `matter_power.py`. Run the program in
this folder all the same: it writes its tables and its figure into the working
folder, and the lines of section
[The call of the main example, in short](#call) import the helper from there.

Each file has a docstring at the top, which explains the physics, the symbols,
the steps of the code and the output. Banners such as `# --- 1. SETTINGS ---`
mark the steps.

# Installing the extra packages <a name="install"></a>

The examples need three more packages. CAMB computes the linear spectrum of a
cosmological model, matplotlib draws the figures, and SciPy provides the
splines of CAMB and the fits of the Roman example. The file `pyproject.toml`
lists the three as the extra `examples`.

The Roman example needs one more package, `cosmolike-core`, and uses
EuclidEmulator2 if it is installed. Its page installs both
([Prerequisites and standalone pip setup](roman_eft/README.md#install)).

The [Installation](../../README.md#install) of the main README can install
the three with the package. Skip this section if it did.

**Step :one:** If `cudeft` was installed without the extra `examples`, add
the three packages alone, with the bounds of `pyproject.toml`. Run the command
in the active environment of the installation. Nothing is built again. The
last requirement keeps NumPy 1, for which `cudeft` is built.

```bash
python -m pip install "camb>=1.5,<2" "matplotlib>=3.7,<3.11" "scipy>=1.10,<1.18" "numpy>=1.26,<2"
```

# Running an example <a name="run"></a>

The steps below assume the active environment of the
[Installation](../../README.md#install) of the main README, in a terminal at
the root of this repository.

**Step :one:** Go to this folder from the root of the repository.

```bash
cd python/examples
```

**Step :two:** Use one thread for each core of the processor. Set
`OMP_NUM_THREADS` to the number of cores: Step one of
[Accuracy, threads and the GPU](../../README.md#accuracy) of the main README
shows how to find it. The line below is for 24 cores.

```bash
export OMP_NUM_THREADS=24
```

Without this step, OpenMP, the library that divides the loops of `cudeft`
among threads, starts one thread for each hardware thread, the unit that the
processor schedules: two on each core with hyperthreading, which share the
arithmetic units of the core. The times
of the main README use one thread for each core. On the processor, the
results have the same digits for any number of threads.

**Step :three:** Run the main example. Choose one of the three commands.

- the device that `cudeft` chooses: the GPU if `cudeft.has_gpu()` is `True`,
  else the processor.

  ```bash
  python matter_power.py
  ```

- the processor, or the GPU. The command with `--device gpu` needs an
  installation with GPU code and a GPU that CUDA can see
  ([FAQ: How can users run an example on the GPU?](#gpu)); without them,
  `p_mm` raises a ValueError.

  ```bash
  python matter_power.py --device cpu
  python matter_power.py --device gpu
  ```

The program prints the growth factors, the time of each term, and its last
line, `The figure is in matter_power.png`. It leaves the tables in the folder
`matter_boost_tables` and the figure in this folder. The option `--no-plot`
skips the figure.

The three terms take 0.13 seconds on an NVIDIA H200 NVL, and 0.7, 1.4, 3.9
and 30 seconds with 64, 24, 8 and 1 OpenMP threads, one for each core, on the
processors of the same computer, two Intel Xeon Platinum 8592+
([The times](../../README.md#times) of the main README). The two-loop term
takes almost all of this time. The times leave out CAMB, which runs first and
prints its own time.

**Step :four:** Draw the linear and the nonlinear spectrum of the model. The
program writes `camb_spectrum.png`.

```bash
python camb_spectrum.py
```

# The main example, matter_power.py, step by step <a name="matter_power"></a>

The likelihood code of a galaxy survey, such as one for the first year of the
Legacy Survey of Space and Time (LSST Y1), often needs the nonlinear boost, the
ratio $`P_{mm}(k, z)/P_\mathrm{lin}(k, z)`$, at a few redshifts. It tabulates
the boost on a coarse grid of wavenumbers and interpolates it with splines.

`matter_power.py` computes such tables with the loop terms of equation (1), and
compares them with HMCode2020
([arXiv:2009.01858](https://arxiv.org/abs/2009.01858)), a model of the
nonlinear spectrum that was adjusted to simulations.

The program has six steps, marked with banners in the code. The subsections
below show the code of each step without its comment paragraphs, and explain
its choices.

## The settings <a name="settings"></a>

```python
# --- 1. SETTINGS ---
REDSHIFTS = (0.0, 0.5, 1.0, 2.0)  # redshifts of the tables, via D(z)
K_MIN = 0.005                     # smallest output wavenumber [h/Mpc]
K_MAX = 0.5                       # largest output wavenumber [h/Mpc]
POINTS_PER_DECADE = 15            # 2.0 decades * 15 + 1 = 31 wavenumbers
LAMBDA_CUTOFF = 10.0              # cutoff Lambda: the largest loop
                                  # momentum [h/Mpc]
OUTPUT_FOLDER = "matter_boost_tables"  # the tables, in the working folder
```

- The redshifts are those of the tables. The loops are computed once, at
  $`z = 0`$, and rescaled ([The rescaling and the tables](#tables)).
- The cutoff $`\Lambda`$ is the largest loop momentum. The loops depend on
  it, and the counterterms absorb this dependence.
- The accuracy is not among the settings: the example uses the defaults of
  `p_mm`. An integral $`I`$ is finished when its error is below the larger of
  $`10^{-3} \lvert I \rvert`$ (`epsrel`) and
  $`5 \times 10^{-4} P_\mathrm{lin}(k)`$ (`epsabs`). An integral also stops at
  a cap of samples. It then returns the value it has, and the call writes one
  line on the standard error stream that counts such integrals.
- The error comes from 16 independent estimates of the integral, the
  replicates. The samples are the points of a lattice, a regular set of points
  in the space of the loop momenta, and a replicate is a copy of it moved by
  its own shift ([source/README.md](../../source/README.md#errors), section
  Replicates and errors).
- The absolute limit decides wherever a term is smaller than half of
  $`P_\mathrm{lin}`$, because $`5 \times 10^{-4}/10^{-3} = 1/2`$. At small
  $`k`$ every loop term is small, so the absolute limit decides there. Near a
  zero of a term, 0.1% of its value is out of reach.
- The requested error of the columns `P_1loop`, `P_quad` and `P_2loop` of the
  tables is therefore $`5 \times 10^{-4} P_\mathrm{lin}`$ at $`z = 0`$, not 0.1%
  of their own values. Their relative error can be large at small $`k`$, and
  near a zero, such as that of $`P_\text{2-loop}`$ near $`k = 0.5`$ h/Mpc.
- The boost is safe: an error of $`5 \times 10^{-4} P_\mathrm{lin}`$ in a loop
  term moves the boost by $`5 \times 10^{-4}`$ at $`z = 0`$, and by less at
  higher redshift.
- These defaults come from a test on 100 cosmologies
  ([How the default accuracy was chosen](../../README.md#default_accuracy) of
  the main README).

## The wavenumbers <a name="wavenumbers"></a>

```python
# --- 2. WAVENUMBERS (15 POINTS PER DECADE, 0.005 TO 0.5 h/Mpc) ---
n_decades = np.log10(K_MAX / K_MIN)
nk = int(round(n_decades * POINTS_PER_DECADE)) + 1
k = np.geomspace(K_MIN, K_MAX, nk)
logk_eval = np.log(k)
```

`K_MAX/K_MIN` = 100 spans two decades, so `nk` = 2 × 15 + 1 = 31, with both
ends included.
`np.geomspace(a, b, n)` returns `n` numbers from `a` to `b` with a constant
ratio, here $`10^{1/15} = 1.166`$, so they are evenly spaced in $`\ln k`$:
0.005, 0.00583, 0.00680, ..., 0.5 h/Mpc. `p_mm` takes $`\ln k`$, the array
`logk_eval`.

The wavenumbers of one bucket share the samples of the loop momenta. `p_mm`
groups the 31 into buckets of wavenumbers that differ by at most a factor 4,
here four buckets of 10, 10, 10 and 1 wavenumbers, and evaluates the kernels
once for each sample of a bucket
([source/README.md](../../source/README.md#buckets), section Buckets of
wavenumbers).

## The linear spectrum and the growth factor <a name="spectrum"></a>

```python
# --- 3. LINEAR SPECTRUM AND GROWTH FACTOR D(z) FROM CAMB ---
spectra = matter_spectra(redshifts=REDSHIFTS)
log_klin = np.log(spectra["k"])
log_plin_z0 = np.log(spectra["linear_z0"])
D = spectra["D"]
```

`matter_spectra` runs CAMB once and returns a dictionary of arrays on 1200
wavenumbers from $`10^{-4}`$ to 10 h/Mpc, evenly spaced in $`\ln k`$, the
kind of table that `p_mm` requires
([The linear spectrum, camb_spectrum.py](#camb_spectrum)). The lines above
leave out the timing of the call.

- `linear_z0` is $`P_\mathrm{lin}(k, 0)`$ of all matter, neutrinos included,
  because HMCode2020 also describes all matter.
- `D` holds the growth factor $`D(z)`$ of each redshift, with $`D(0) = 1`$.
  `matter_spectra` computes it from the linear spectrum at
  $`k_g = 0.005`$ h/Mpc:
  $`D(z)^2 = P_\mathrm{lin}(k_g, z)/P_\mathrm{lin}(k_g, 0)`$. Massive
  neutrinos make the growth depend a little on $`k`$, and $`D(z)`$ is its
  value at $`k_g`$.

The table starts at the smallest loop momentum of `cudeft`, $`10^{-4}`$ h/Mpc,
and ends at the cutoff, 10 h/Mpc. The docstring of `cudeft.p_mm` asks a table
to reach $`k + \Lambda = 10.5`$ h/Mpc at one loop and
$`k + 2\Lambda = 20.5`$ h/Mpc at two loops, for the largest $`k = 0.5`$ h/Mpc.

The momenta above 10 h/Mpc are open momenta: the arguments of
$`P_\mathrm{lin}`$ that are not loop momenta, such as
$`\mathbf{k} - \mathbf{q}`$ and $`\mathbf{k} - \mathbf{q}_1 - \mathbf{q}_2`$
([source/README.md](../../source/README.md#regions), section Open momenta and
their regions).

Above 10 h/Mpc, `cudeft` continues $`\ln P_\mathrm{lin}`$ as the straight line
of the last interval, a power law, and this example accepts it. The test of the
default accuracy uses the same end of the table in its candidates and in its
reference, so no program of the repository measures this effect.

To follow the docstring, pass `kmax=20.5` to `matter_spectra`. It then asks
CAMB for wavenumbers up to 1.1 × 20.5 h/Mpc, so the grid stays inside the range
of CAMB. With the default `kmax=10`, CAMB stops at 10/Mpc, which is 14.9 h/Mpc
for h = 0.67.

## The loops at z = 0 <a name="loops"></a>

```python
# --- 4. EFT LOOP TERMS AT z = 0 (EVALUATED ONCE) ---
P0_loop = {}
for term in ("1", "quad", "2"):
    P0_loop[term] = cudeft.p_mm(
        logk_eval,
        log_plin_z0,
        log_klin,
        LAMBDA_CUTOFF,
        term,
        device=args.device,
    )
```

One call of `p_mm` for each term computes all 31 wavenumbers. The lines
above leave out the warm-up call before the loop
([FAQ: Why does matter_power.py make a warm-up call?](#warm_up)) and the
timing. The arguments:

- the positional arguments are $`\ln k`$ of the results, the table
  ($`\ln P_\mathrm{lin}`$ at $`z = 0`$, $`\ln k`$ of its rows), the cutoff and
  the term;
- the terms are `"1"`, $`P_{22} + P_{13}`$; `"quad"`, $`P_{22}`$ with one
  $`F_2`$ replaced by 1, which times $`k^2`$ and a free coefficient is a
  counterterm; and `"2"`, the two-loop term
  $`P_{15} + P_{24} + P_{33a} + P_{33b}`$ (source/README.md, sections
  [The power spectrum at one loop](../../source/README.md#one_loop) and
  [The power spectrum at two loops](../../source/README.md#two_loops));
- `epsrel`, `epsabs` and `n_calls` are not given, so `p_mm` takes its
  defaults ([The settings](#settings));
- `device=args.device` passes the option of the command line.

`P0_loop[term]` is an array of 31 numbers in (Mpc/h)³: the term at each
wavenumber, at $`z = 0`$, with every factor of the integral included.

## The rescaling and the tables <a name="tables"></a>

The kernels $`F_n`$ of `cudeft` do not depend on time. With them, the
density of order $`n`$ at the redshift $`z`$ is $`D(z)^n`$ times its value
today. A term with $`m`$ factors $`P_\mathrm{lin}`$ therefore scales as
$`D(z)^{2m}`$:

```math
P_\text{1-loop}(k, z) = D(z)^4\, P_\text{1-loop}(k, 0) , \qquad
P_\text{2-loop}(k, z) = D(z)^6\, P_\text{2-loop}(k, 0) .
\qquad (2)
```

Two approximations enter.

- The kernels $`F_n`$ of `cudeft` are those of a universe of matter alone,
  the Einstein–de Sitter universe. They are a good approximation with a
  cosmological constant.
- The growth does not depend on $`k`$. Massive neutrinos make it depend on
  $`k`$ a little, and $`D(z)`$ is its value at $`k_g = 0.005`$ h/Mpc.

The shape quad has two factors $`P_\mathrm{lin}`$, so it scales as $`D(z)^4`$
as well.

```python
# --- 5. RESCALE BY D(z)^4, D(z)^6 AND SAVE BOOST TABLES ---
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
```

`P_lin_z` is CAMB's linear spectrum at the redshift, interpolated in
$`\ln P`$ against $`\ln k`$, the rule of `cudeft`. `P_hmc_z` is HMCode2020 at
the same wavenumbers, interpolated linearly in $`P`$. The 1200 rows are dense
enough for both. The lines above leave out the writing of the tables.

The program writes one table for each redshift, `matter_boost_z0p0.dat`,
`matter_boost_z0p5.dat`, `matter_boost_z1p0.dat` and `matter_boost_z2p0.dat`,
in the folder `matter_boost_tables`. Each has a header line that starts with
`#` and 31 rows of 8 numbers (Table 1).

**Table 1.** The columns of `matter_boost_z*.dat`, with D = D(z).

| Column | Name | Content |
| --- | --- | --- |
| 0 | `k[h/Mpc]` | the wavenumber k [h/Mpc] |
| 1 | `P_lin[(Mpc/h)^3]` | P_lin(k, z) [(Mpc/h)³] |
| 2 | `P_1loop` | D⁴ × P_1-loop(k, 0) [(Mpc/h)³] |
| 3 | `P_quad` | D⁴ × the term `"quad"` at z = 0, which is 2 P_quad in the notation of python/cudeft/theory/README.md [(Mpc/h)³] |
| 4 | `P_2loop` | D⁶ × P_2-loop(k, 0) [(Mpc/h)³] |
| 5 | `boost_1loop` | (P_lin + P_1loop)/P_lin |
| 6 | `boost_2loop` | (P_lin + P_1loop + P_2loop)/P_lin |
| 7 | `boost_hmcode` | P_HMCode2020/P_lin |

**No counterterm.** The boosts of columns 5 and 6 contain no counterterm. The
counterterm of quad is a free coefficient times $`k^2`$ times the shape, so
the program writes the shape into column 3 but leaves it out of the boosts.
The loops contain no IR resummation, the damping of the baryon acoustic
oscillations by large-scale flows ([IR resummation](../cudeft/theory/README.md#ir_resummation)
of python/cudeft/theory/README.md).

A likelihood adds the counterterms with coefficients from simulations or
data, for example $`c\, k^2 P_\mathrm{lin}`$ with a free coefficient $`c`$,
and a coefficient times $`k^2`$ times column 3
([Running the main example: the matter power spectrum at two loops](../../README.md#main_example)
of the main README).

The theory block `cudeft_pk`, a Cobaya class that computes one part of the
model, connects `cudeft` to Cobaya, a Python framework that samples
cosmological parameters. It assembles such a model with the counterterms of the
EFT
([python/cudeft/theory/README.md](../cudeft/theory/README.md)).

`np.loadtxt` reads a table and skips its header line:

```python
import numpy as np

table = np.loadtxt("matter_boost_tables/matter_boost_z0p5.dat")
k = table[:, 0]            # [h/Mpc]
boost_2loop = table[:, 6]  # (P_lin + P_1loop + P_2loop)/P_lin at z = 0.5
```

## The figure <a name="figure"></a>

`matter_power.png` shows the boost against $`k`$, with a logarithmic axis of
$`k`$ from 0.005 to 0.5 h/Mpc:

- the two-loop boost, column 6, as a thick solid line for each redshift;
- HMCode2020, column 7, as a thin dashed line of the same color. The legend
  has one entry, "HMCode2020 (dashed)", for all four dashed lines;
- a gray line at 1, the linear spectrum.

The legend names the solid lines "2-loop EFT (z = ...)": they are the loops
of the EFT at two loops, without its counterterms.

All curves start at 1 at small $`k`$, where the loops are small. The boosts
contain no counterterm ([The rescaling and the tables](#tables), paragraph No
counterterm), so the loops and HMCode2020 need not agree, and their difference
can grow with $`k`$.

Relative to $`P_\mathrm{lin}`$, the one-loop term carries the factor $`D(z)^2`$
and the two-loop term the factor $`D(z)^4`$, so both shrink with redshift.

# The linear spectrum, camb_spectrum.py <a name="camb_spectrum"></a>

Every calculation of `cudeft` starts from the linear power spectrum
$`P_\mathrm{lin}(k)`$. The function `matter_spectra` computes it with CAMB for
a flat universe with a cosmological constant, cold dark matter, baryons and
massive neutrinos: one species carries the sum of the masses, 0.06 eV. It
computes several redshifts in one run and returns a dictionary (Table 2).

**Table 2.** The entries of `matter_spectra`, for `nz` redshifts.

| Entry | Shape | Content |
| --- | --- | --- |
| `k` | [1200] | wavenumbers from 10⁻⁴ to 10 h/Mpc, evenly spaced in ln k |
| `redshifts` | [nz] | the requested redshifts |
| `D` | [nz] | the growth factor D(z) at k = 0.005 h/Mpc, with D(0) = 1 |
| `linear_z0` | [1200] | P_lin(k, 0) of all matter [(Mpc/h)³] |
| `linear` | [nz, 1200] | P_lin(k, z) of all matter [(Mpc/h)³] |
| `linear_cb` | [nz, 1200] | P_lin(k, z) of cold dark matter and baryons [(Mpc/h)³] |
| `nonlinear` | [nz, 1200] | the nonlinear spectrum of all matter from HMCode2020, without baryonic feedback [(Mpc/h)³] |

With a single number as `redshifts`, `D` is a number, the spectra have the
shape [1200], and the entry `redshifts` has the shape [1]. CAMB always
computes $`z = 0`$ as well, for $`D(0) = 1`$.

The function sets the cosmological model, the neutrinos, the accuracy and the
nonlinear model by name in its code, also where a value equals the default of
CAMB: a default can change from one release to the next. Some settings keep
the defaults of CAMB, among them the helium fraction, which CAMB computes from
the baryon density, and the pivot wavenumber 0.05/Mpc, at which $`A_s`$, the
amplitude of the primordial spectrum, is given.

The docstring of the file explains the grid of wavenumbers: why it is evenly
spaced in $`\ln k`$, and why it covers $`10^{-4}`$ to 10 h/Mpc.

Two settings decide the accuracy of CAMB, the arguments `accuracy_boost=1.5`
(CAMB's `AccuracyBoost`) and `k_per_logint=50`, the number of wavenumbers per
unit of $`\ln k`$. The loops contain products of two and three linear spectra,
so an error of CAMB grows in them. The test of the default accuracy chose these
two settings as well (main README,
[How the default accuracy was chosen](../../README.md#default_accuracy)).

Run on its own, the file draws the linear and the nonlinear spectrum at
redshift 0 into `camb_spectrum.png`.

# The call of the main example, in short <a name="call"></a>

The lines below repeat the calls of `matter_power.py` in a short form, at 20
wavenumbers from 0.01 to 0.3 h/Mpc: the one-loop and the two-loop terms at
$`z = 0`$, and their sum rescaled to $`z = 0.5`$. They run in this folder.

```python
import numpy as np

import cudeft
from camb_spectrum import matter_spectra

# ln k [h/Mpc] and ln P_lin [(Mpc/h)^3] at z = 0, and D(0.5), from CAMB
spectra = matter_spectra(redshifts=[0.5])
log_klin = np.log(spectra["k"])
log_plin = np.log(spectra["linear_z0"])
D = spectra["D"][0]

# The wavenumbers of the results [h/Mpc], as ln k
logk = np.log(np.geomspace(0.01, 0.3, 20))

# One call for each term, at z = 0, with the cutoff 10 h/Mpc and the
# default accuracy, that of a Markov chain Monte Carlo (MCMC)
P_1loop = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "1")
P_2loop = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "2")

# The loops at z = 0.5 at the three largest wavenumbers [(Mpc/h)^3]
print(D**4*P_1loop[-3:] + D**6*P_2loop[-3:])
```

The section [The functions p_mm and b_mmm](../../README.md#functions) of the
main README explains every argument and the result. `help(cudeft.p_mm)`
prints the same explanations.

# Appendices about the examples <a name="appendix_examples"></a>

## :interrobang: FAQ: How can users change the cosmological model? <a name="change_model"></a>

`matter_spectra` of `camb_spectrum.py` takes the parameters of the model as
keyword arguments: `omegam`, `omegab`, `H0`, `ns`, `As_1e9` and `mnu`. Its
docstring gives their meaning and units. Pass the values in the step
`3. LINEAR SPECTRUM AND GROWTH FACTOR D(z) FROM CAMB` of `matter_power.py`,
for example

```python
spectra = matter_spectra(redshifts=REDSHIFTS, omegam=0.31, H0=68.0)
```

The other parameters keep their defaults: `omegab=0.048`, `ns=0.97`,
`As_1e9=2.1` and `mnu=0.06`. The loops follow the linear spectrum of the
changed model, and so does $`D(z)`$.

## :interrobang: FAQ: How can users run an example on the GPU? <a name="gpu"></a>

**Step :one:** Install the package with GPU code, as in the
[Installation](../../README.md#install) of the main README. Run the command at
the root of the repository. The computer needs the CUDA toolkit, the compiler
and libraries of NVIDIA for its GPUs
([FAQ: How can users prepare a computer with an NVIDIA GPU?](../../README.md#nvidia_gpu)
of the main README).

```bash
CUDEFT_GPU=ON python -m pip install ".[examples]"
```

**Step :two:** Check that the package finds a GPU. The command prints `True`
if the package has GPU code and CUDA finds a GPU.

```bash
python -c "import cudeft; print(cudeft.has_gpu())"
```

**Step :three:** Go back to this folder and run the example on the GPU.

```bash
cd python/examples
python matter_power.py --device gpu
```

Without `--device`, the example takes the GPU whenever `cudeft.has_gpu()` is
`True`. The GPU adds its sums in an order that changes from run to run, so its
tables change as well, by much less than the requested errors.
[source/cuda/README.md](../../source/cuda/README.md) explains the GPU code.

## :interrobang: FAQ: Why does matter_power.py make a warm-up call? <a name="warm_up"></a>

The first call of `p_mm` in a process does work that later calls do not
repeat. On the processor it starts the threads of OpenMP; on a GPU it creates
the CUDA context, the state that the CUDA library keeps for the GPU, and loads
the GPU code that the call launches. `matter_power.py` prints the time of each
term, and these times should not contain this work.

The warm-up call therefore computes one wavenumber, the first (k = 0.005
h/Mpc), of the one-loop term `"1"` before the timed calls, and the program
discards its result. The call is short because a one-loop term is cheap: `"1"`
takes 0.004 seconds for all 31 wavenumbers with 64 threads, and 0.060 seconds
with one ([The times](../../README.md#times) of the main README).

The call also passes `epsrel=1.0e-2` and `n_calls=10000`.

- `epsrel=1.0e-2` raises only the relative part of the allowed error. The
  allowed error is the larger of $`10^{-2} \lvert I \rvert`$ and
  $`5 \times 10^{-4} P_\mathrm{lin}(k)`$ ([The settings](#settings)), so the
  change matters only where $`\lvert I \rvert > P_\mathrm{lin}/20`$. No record
  of the repository gives $`P_\text{1-loop}/P_\mathrm{lin}`$ at k = 0.005 h/Mpc.
- `n_calls` lowers nothing: for the term `"1"` the cap of the samples, summed
  over the replicates, is at least 16,777,216, and `n_calls` changes it only
  above 262,144 ([FAQ: What are the known limits?](../../README.md#limits) of
  the main README).

The warm-up call changes no result. The package keeps no state from one call
to the next, and on the processor a call gives the same digits with or
without the calls before it (the test `test_threads_and_repeated_calls` of
tests/README.md, section [Digit by digit](../../tests/README.md#digit_by_digit),
checks this).
