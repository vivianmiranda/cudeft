# The examples of cudeft

The main example, `matter_power.py`, is written to be read from top to bottom.
It takes the linear matter power spectrum of a cosmological model from CAMB,
computes loop integrals with `cudeft`, and saves tables and a figure in the
folder where it runs. It computes what a likelihood code needs for the nonlinear
matter power spectrum: the loop terms up to two loops on a coarse grid of
wavenumbers, at four redshifts. The helper `camb_spectrum.py` runs CAMB.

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
P(k, z) = P_\mathrm{lin}(k, z) + P_\mathrm{1loop}(k, z)
+ P_\mathrm{2loop}(k, z) + \text{counterterms} .
\tag{1}
```

Here $`k`$ is the wavenumber in h/Mpc and $`z`$ the redshift. The one-loop
term $`P_\mathrm{1loop} = P_{22} + P_{13}`$ contains $`P_\mathrm{lin}`$
twice, and the two-loop term $`P_\mathrm{2loop}`$ three times. The counterterms
of the effective field theory have free coefficients, which an analysis fits
to data. `cudeft.p_mm` computes the loop terms, and the shape `"quad"` of a
counterterm. The [Overview](../../README.md#overview) of the main README
explains the terms.

The folder holds two files:

- `camb_spectrum.py`, whose function `matter_spectra` runs CAMB and returns
  the linear and the nonlinear spectra and the growth factor $`D(z)`$;
- `matter_power.py`, the main example, which imports `matter_spectra`.

Python finds `camb_spectrum.py` next to `matter_power.py`. Run the program in
this folder all the same: it writes its tables and its figure into the working
folder, and the lines of section
[The call of the main example, in short](#call) import the helper from there. Each file has a docstring at the top, which
explains the physics, the symbols, the steps of the code and the output, and
banners such as `# --- 1. SETTINGS ---` mark the steps.

# Installing the extra packages <a name="install"></a>

The examples need two more packages: CAMB computes the linear spectrum of a
cosmological model, and matplotlib draws the figures. The file
`pyproject.toml` lists both as the extra `examples`.

The [Installation](../../README.md#install) of the main README can install
both with the package. Skip this section if it did.

**Step :one:** If `cudeft` was installed without the extra `examples`, add
the two packages alone, with the bounds of `pyproject.toml`. Run the command
in the active environment of the installation. Nothing is built again.

```bash
python -m pip install "camb>=1.5,<2" "matplotlib>=3.7,<3.11"
```

# Running an example <a name="run"></a>

The steps below assume the active environment of the
[Installation](../../README.md#install) of the main README, in a terminal at
the root of this repository.

**Step :one:** Go to this folder from the root of the repository.

```bash
cd python/examples
```

**Step :two:** Use one thread for each core of the processor, here for 24
cores. Without this step, OpenMP starts one thread for each hardware thread,
two on each core with hyperthreading, and the two threads of a core share its
arithmetic units. Do not set `OMP_PROC_BIND` or `OMP_PLACES`: the examples run
CAMB and `cudeft`, which bring two copies of the OpenMP library, and with
binding one of them runs all its threads on one core
([Accuracy, threads and the GPU](../../README.md#accuracy) of the main
README). The results have the same digits for any number of threads.

```bash
export OMP_NUM_THREADS=24
```

**Step :three:** Run the main example. Choose one of the three commands.

- the device that `cudeft` chooses: the GPU if `cudeft.has_gpu()` is `True`,
  else the processor.

  ```bash
  python matter_power.py
  ```

- the processor, or the GPU:

  ```bash
  python matter_power.py --device cpu
  python matter_power.py --device gpu
  ```

The program prints the growth factors, the time of each term, and its last
line, `The figure is in matter_power.png`. It leaves the tables in the folder
`matter_boost_tables` and the figure in this folder. The option `--no-plot`
skips the figure. The three loop terms take 0.4 seconds on an NVIDIA RTX 3090
and 1.7 seconds on the 24 cores of an Intel Xeon 6527P
([The times](../../README.md#times) of the main README). The two-loop term
takes almost all of this time.

**Step :four:** Draw the linear and the nonlinear spectrum of the model. The
program writes `camb_spectrum.png`.

```bash
python camb_spectrum.py
```

# The main example, matter_power.py, step by step <a name="matter_power"></a>

The likelihood code of a galaxy survey, such as one for LSST Y1, often needs
the nonlinear boost $`B(k, z) = P(k, z)/P_\mathrm{lin}(k, z)`$ at a few
redshifts. It tabulates the boost on a coarse grid of wavenumbers and
interpolates it with splines. `matter_power.py` computes such tables with
the loops of equation (1), and compares them with HMCode2020
([arXiv:2009.01858](https://arxiv.org/abs/2009.01858)), a model of the
nonlinear spectrum that was adjusted to simulations.

The program has six steps, marked with banners in the code. The subsections
below show each step, without its comments, and explain its choices.

## The settings <a name="settings"></a>

```python
# --- 1. SETTINGS ---
REDSHIFTS = (0.0, 0.5, 1.0, 2.0)  # redshifts of the tables, via D(z)
K_MIN = 0.005                     # smallest output wavenumber [h/Mpc]
K_MAX = 0.5                       # largest output wavenumber [h/Mpc]
POINTS_PER_DECADE = 15            # 2.0 decades * 15 + 1 = 31 wavenumbers
LAMBDA_CUTOFF = 10.0              # UV cutoff Lambda [h/Mpc]
EPSREL = 1.0e-3                   # 0.1% relative accuracy
EPSABS_1LOOP = 1.0e-12            # "1" and "quad": far below EPSREL times
                                  # every value, so EPSREL decides
EPSABS_2LOOP = 2.0e-4             # "2": the error 2e-4 P_lin(k) is allowed
NCALLS_1LOOP = 100000             # "1" and "quad": below the least limit,
                                  # 16,777,216 samples, which then applies
NCALLS_2LOOP = 10000000           # "2": at most 320 million samples
OUTPUT_FOLDER = "matter_boost_tables"
```

- The redshifts are those of the tables. The loops are computed once, at
  $`z = 0`$, and rescaled ([The rescaling and the tables](#tables)).
- The cutoff $`\Lambda`$ is the largest loop momentum. The loops depend on
  it, and the counterterms absorb this dependence.
- An integral $`I`$ is finished when its error is below the larger of
  $`\epsilon_\mathrm{rel} \lvert I \rvert`$, with $`\epsilon_\mathrm{rel}`$ =
  `EPSREL`, and `epsabs` times $`P_\mathrm{lin}(k)`$. The error comes from 16
  independent estimates of the integral, the replicates
  ([source/README.md](../../source/README.md#errors), section Replicates and
  errors).
- For one loop and quad, `EPSABS_1LOOP` = $`10^{-12}`$ is far below
  `EPSREL` times every value, so the relative error decides.
- For two loops, `EPSABS_2LOOP` = $`2 \times 10^{-4}`$ allows each value the
  error $`2 \times 10^{-4} P_\mathrm{lin}(k)`$: 0.02% of the boost. Near
  $`k = 0.5`$ h/Mpc, $`P_\mathrm{2loop}`$ crosses zero, and 0.1% of its value
  is out of reach. The absolute error decides where
  $`\lvert P_\mathrm{2loop} \rvert < 0.2\, P_\mathrm{lin}`$: below about
  0.2 h/Mpc, where the two-loop term is small, and at 0.5 h/Mpc. There the
  column `P_2loop` of the tables has a larger relative error than 0.1%, but
  the boost keeps an error of at most 0.02% from the two-loop term. With
  $`10^{-4}`$, the value at $`k = 0.5`$ h/Mpc reaches the largest number of
  samples first.
- `n_calls` sets the cap of the number of samples. Summed over the 16
  replicates, it is the larger of $`64\, n_\mathrm{calls}`$ and 16,777,216 at
  one loop, and the larger of $`32\, n_\mathrm{calls}`$ and 1,048,576 at two
  loops. `NCALLS_1LOOP` and `NCALLS_2LOOP` are the defaults of `p_mm`, which
  the example writes out. An integral that reaches the limit returns the value
  it has, and one line on the standard error stream counts such integrals. With these
  settings, every integral of the example reaches its allowed error within
  the cap, on the processor and on the GPU, and the line does not appear.

## The wavenumbers <a name="wavenumbers"></a>

```python
# --- 2. WAVENUMBERS (15 POINTS PER DECADE, 0.005 TO 0.5 h/Mpc) ---
n_decades = np.log10(K_MAX / K_MIN)
nk = int(round(n_decades * POINTS_PER_DECADE)) + 1
k = np.geomspace(K_MIN, K_MAX, nk)
logk_eval = np.log(k)
```

$`K_\mathrm{max}/K_\mathrm{min} = 100`$ spans two decades, so
`nk` $`= 2 \times 15 + 1 = 31`$, with both ends included.
`np.geomspace(a, b, n)` returns `n` numbers from `a` to `b` with a constant
ratio, here $`10^{1/15} = 1.166`$, so they are evenly spaced in $`\ln k`$:
0.005, 0.00583, 0.00680, ..., 0.5 h/Mpc. `p_mm` takes $`\ln k`$, the array
`logk_eval`.

The 31 wavenumbers share the samples of the loop momenta. `p_mm` groups them
into buckets of wavenumbers that differ by at most a factor 4, here four
buckets of 10, 10, 10 and 1 wavenumbers, and evaluates the kernels once for
each sample of a bucket ([source/README.md](../../source/README.md#buckets),
section Buckets of wavenumbers).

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
and ends at the cutoff, 10 h/Mpc. The docstring of `cudeft.p_mm` asks a table to
reach $`k + \Lambda`$ at one loop and $`k + 2\Lambda = 20.5`$ h/Mpc at two loops.
Above 10 h/Mpc this example accepts what `cudeft` does there: it continues
$`\ln P_\mathrm{lin}`$ as the straight line of the last interval, a power law, for
the open momenta such as $`\mathbf{k} - \mathbf{q}`$ and
$`\mathbf{k} - \mathbf{q}_1 - \mathbf{q}_2`$.

## The loops at z = 0 <a name="loops"></a>

```python
# --- 4. EFT LOOP TERMS AT z = 0 (EVALUATED ONCE) ---
terms = (
    ("1", NCALLS_1LOOP, EPSABS_1LOOP),
    ("quad", NCALLS_1LOOP, EPSABS_1LOOP),
    ("2", NCALLS_2LOOP, EPSABS_2LOOP),
)
P0_loop = {}
for term, ncalls, epsabs in terms:
    P0_loop[term] = cudeft.p_mm(
        logk_eval,
        log_plin_z0,
        log_klin,
        LAMBDA_CUTOFF,
        term,
        epsrel=EPSREL,
        epsabs=epsabs,
        epsabs_scale=True,
        n_calls=ncalls,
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
  $`F_2`$ replaced by 1, the shape of a counterterm; and `"2"`, the two-loop
  term $`P_{15} + P_{24} + P_{33a} + P_{33b}`$
  ([source/README.md](../../source/README.md#one_loop), sections The power
  spectrum at one loop and The power spectrum at two loops);
- `epsabs=epsabs` with `epsabs_scale=True` allows the error `epsabs` times
  $`P_\mathrm{lin}(k)`$: `EPSABS_1LOOP` for one loop and quad, `EPSABS_2LOOP`
  for two loops ([The settings](#settings));
- `device=args.device` passes the option of the command line.

`P0_loop[term]` is an array of 31 numbers in (Mpc/h)³: the term at each
wavenumber, at $`z = 0`$, with every factor of the integral included.

## The rescaling and the tables <a name="tables"></a>

The kernels $`F_n`$ of `cudeft` do not depend on time. With them, the
density of order $`n`$ at the redshift $`z`$ is $`D(z)^n`$ times its value
today. A term with $`m`$ factors $`P_\mathrm{lin}`$ therefore scales as
$`D(z)^{2m}`$:

```math
P_\mathrm{1loop}(k, z) = D(z)^4\, P_\mathrm{1loop}(k, 0) , \qquad
P_\mathrm{2loop}(k, z) = D(z)^6\, P_\mathrm{2loop}(k, 0) .
\tag{2}
```

Two approximations enter. The kernels $`F_n`$ of `cudeft` are those of a universe
of matter alone, which are a good approximation with a cosmological constant.
With these kernels the rescaling is exact when the growth does not depend on
$`k`$; massive neutrinos make it depend on $`k`$ a little. Quad has two factors
$`P_\mathrm{lin}`$, so it scales as $`D(z)^4`$.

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
the same wavenumbers. The 1200 rows are dense enough for both. The program
then writes one table for each redshift, `matter_boost_z0p0.dat`,
`matter_boost_z0p5.dat`, `matter_boost_z1p0.dat` and `matter_boost_z2p0.dat`,
in the folder `matter_boost_tables`. Each has a header line that starts with
`#` and 31 rows of 8 numbers (Table 1).

**Table 1.** The columns of `matter_boost_z*.dat`.

| Column | Name | Content |
| --- | --- | --- |
| 0 | `k[h/Mpc]` | the wavenumber [h/Mpc] |
| 1 | `P_lin[(Mpc/h)^3]` | $`P_\mathrm{lin}(k, z)`$ [(Mpc/h)³] |
| 2 | `P_1loop` | $`D^4 P_\mathrm{1loop}(k, 0)`$ [(Mpc/h)³] |
| 3 | `P_quad` | $`D^4`$ times quad at $`z = 0`$ [(Mpc/h)³] |
| 4 | `P_2loop` | $`D^6 P_\mathrm{2loop}(k, 0)`$ [(Mpc/h)³] |
| 5 | `boost_1loop` | $`(P_\mathrm{lin} + P_\mathrm{1loop})/P_\mathrm{lin}`$ |
| 6 | `boost_2loop` | $`(P_\mathrm{lin} + P_\mathrm{1loop} + P_\mathrm{2loop})/P_\mathrm{lin}`$ |
| 7 | `boost_hmcode` | $`P_\mathrm{HMCode2020}/P_\mathrm{lin}`$ |

**No counterterm.** The boosts of columns 5 and 6 contain no counterterm.
Quad is a shape that a counterterm coefficient multiplies, so the program
writes it into column 3 but leaves it out of the boosts. A likelihood adds the
counterterms with coefficients from simulations or data, for example
$`c\, k^2 P_\mathrm{lin}`$ with a free coefficient $`c`$, and a coefficient times column 3
([Running the main example](../../README.md#main_example) of the main
README). `np.loadtxt` reads a table and skips its header line:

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

All curves start at 1 at small $`k`$, where the loops are small. The boosts
contain no counterterm ([No counterterm](#tables)), so the loops and
HMCode2020 need not agree, and their difference can grow with $`k`$. The
loops grow as $`D(z)^4`$ and $`D(z)^6`$, so the boost is largest at
$`z = 0`$.

# The linear spectrum, camb_spectrum.py <a name="camb_spectrum"></a>

Every calculation of `cudeft` starts from the linear power spectrum
$`P_\mathrm{lin}(k)`$. The function `matter_spectra` computes it with CAMB for
a flat universe with a cosmological constant, cold dark matter, baryons and
one massive neutrino of 0.06 eV, at several redshifts in one run. It returns
a dictionary (Table 2).

**Table 2.** The entries of `matter_spectra`, for `nz` redshifts.

| Entry | Shape | Content |
| --- | --- | --- |
| `k` | [1200] | wavenumbers from $`10^{-4}`$ to 10 h/Mpc, evenly spaced in $`\ln k`$ |
| `redshifts` | [nz] | the requested redshifts |
| `D` | [nz] | the growth factor $`D(z)`$, with $`D(0) = 1`$ |
| `linear_z0` | [1200] | $`P_\mathrm{lin}(k, 0)`$ of all matter [(Mpc/h)³] |
| `linear` | [nz, 1200] | $`P_\mathrm{lin}(k, z)`$ of all matter [(Mpc/h)³] |
| `linear_cb` | [nz, 1200] | $`P_\mathrm{lin}(k, z)`$ of cold dark matter and baryons [(Mpc/h)³] |
| `nonlinear` | [nz, 1200] | the nonlinear spectrum of HMCode2020 [(Mpc/h)³] |

With a single number as `redshifts`, `D` is a number and the spectra have the
shape [1200]. CAMB always computes $`z = 0`$ as well, for $`D(0) = 1`$.

The function writes out every setting of the cosmological model, the
neutrinos, the accuracy and the nonlinear model, also where a value equals
the default of CAMB: a default can change from one release to the next. The
helium fraction keeps the default of CAMB, which computes it from the baryon
density. The docstring of the file explains the grid of wavenumbers: why it
is evenly spaced in $`\ln k`$, and why it covers $`10^{-4}`$ to 10 h/Mpc.

Run on its own, the file draws the linear and the nonlinear spectrum at
redshift 0 into `camb_spectrum.png`.

# The call of the main example, in short <a name="call"></a>

The lines below show the call of `matter_power.py` in a short form: the
one-loop and the two-loop terms at $`z = 0`$ and their sum at $`z = 0.5`$.
They run in this folder.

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

# One call for each term, at z = 0, with the cutoff 10 h/Mpc
P_1loop = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "1", epsrel=1.0e-3)
P_2loop = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "2", epsrel=1.0e-3)

# The loops at z = 0.5 [(Mpc/h)^3]
print(D**4*P_1loop[:3] + D**6*P_2loop[:3])
```

The section [The functions p_mm and b_mmm](../../README.md#functions) of the
main README explains every argument and the result. `help(cudeft.p_mm)`
prints the same explanations.

# Appendices about the examples <a name="appendix_examples"></a>

## :interrobang: FAQ: How can users change the cosmological model? <a name="change_model"></a>

`matter_spectra` of `camb_spectrum.py` takes the parameters of the model as
keyword arguments: `omegam`, `omegab`, `H0`, `ns`, `As_1e9` and `mnu`. Its
docstring gives their meaning and units. Pass the values in step 3 of
`matter_power.py`, for example

```python
spectra = matter_spectra(redshifts=REDSHIFTS, omegam=0.31, H0=68.0)
```

The other parameters keep the values of the signature of `matter_spectra`.
The loops follow the linear spectrum of the changed model, and so does
$`D(z)`$.

## :interrobang: FAQ: How can users run an example on the GPU? <a name="gpu"></a>

**Step :one:** Install the package with GPU code, as in the
[Installation](../../README.md#install) of the main README.

```bash
CUDEFT_GPU=ON python -m pip install ".[examples]"
```

**Step :two:** Check that the package finds a GPU. The command prints `True`
if the package has GPU code and CUDA finds a GPU.

```bash
python -c "import cudeft; print(cudeft.has_gpu())"
```

**Step :three:** Run the example on the GPU.

```bash
python matter_power.py --device gpu
```

Without `--device`, the example takes the GPU whenever `cudeft.has_gpu()` is
`True`. The GPU adds its sums in an order that changes from run to run, so its
tables change as well, by much less than the requested errors.
[source/cuda/README.md](../../source/cuda/README.md) explains the GPU code.

## :interrobang: FAQ: Why does matter_power.py make a warm-up call? <a name="warm_up"></a>

The first call of `p_mm` in a process does work that later calls do not
repeat: it starts the threads of OpenMP and, on a GPU, creates the CUDA
context and loads the GPU code. `matter_power.py` prints the time of each
term, and these times should not contain this work. The warm-up call
therefore computes one wavenumber of the term `"1"` with the low accuracy
`epsrel=1.0e-2` before the timed calls, and the program discards its result.

The warm-up call changes no result. The package keeps no state from one call
to the next, and on the processor a call gives the same digits with or
without the calls before it (the test `test_threads_and_repeated_calls` of
[tests/README.md](../../tests/README.md#digit_by_digit) checks this).
