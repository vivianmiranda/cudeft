# cudeft: loop integrals of the matter power spectrum and bispectrum

`cudeft` is a Python package for the matter power spectrum and the matter
bispectrum of perturbation theory, the integrals that the effective field
theory of large-scale structure needs. From a table of the linear matter power
spectrum, it computes the power spectrum at one and two loops, and the
bispectrum at tree level and one loop, with the shapes of their counterterms.
The integrals run in compiled C code, on all cores of the processor or on an
NVIDIA GPU.

This page shows how to install the package with pip and how to run the main
example. The page [source/README.md](source/README.md) explains the method with
its equations, [python/cudeft/theory/README.md](python/cudeft/theory/README.md)
documents the optional Cobaya theory blocks (`cudeft_pk` and
`cudeft_bispectrum`), and
[python/examples/roman_eft/README.md](python/examples/roman_eft/README.md)
presents the Roman real-space cosmic-shear two-loop EFT PCA example.

# Table of contents
1. [Overview](#overview)
2. [Installation](#install)
3. [Checking the installation](#check)
4. [Running the main example: the matter power spectrum at two loops](#main_example)
5. [The functions p_mm and b_mmm](#functions)
    1. [The arguments](#arguments)
    2. [The terms and the results](#results)
6. [Accuracy, threads and the GPU](#accuracy)
7. [How the default accuracy was chosen](#default_accuracy)
    1. [The cosmologies](#test_cosmologies)
    2. [The rule and the choice](#choice)
8. [Speed](#speed)
    1. [The times](#times)
    2. [Momenta in units of k](#units_of_k)
    3. [One set of samples for every wavenumber of a bucket](#shared_samples)
    4. [The kernels once for each sample](#kernels_once)
    5. [Samples from a lattice](#lattice_samples)

### Common questions raised by developers

9. [Appendices about the installation](#appendix_install)
    1. [FAQ: What does the installation need?](#needs)
    2. [FAQ: How can users prepare a computer with an NVIDIA GPU?](#nvidia_gpu)
    3. [FAQ: How can users install cudeft with the libraries of Cocoa?](#install_cocoa)
    4. [FAQ: What does pip do during the build?](#build)
    5. [FAQ: Why is OpenMP not found on a Mac?](#openmp)
    6. [FAQ: Why are Armadillo or spdlog not found?](#libraries)
    7. [FAQ: Why are CARMA or SIMDe not found?](#headers)
    8. [FAQ: Why is nvcc not found?](#nvcc)
10. [Appendices about running](#appendix_run)
    1. [FAQ: What does a ValueError of p_mm or b_mmm mean?](#valueerror)
    2. [FAQ: How many threads does a calculation use?](#threads)
    3. [FAQ: How does cudeft share the cores with CAMB?](#bound_threads)
    4. [FAQ: How can each walker of an MCMC use its own GPU?](#mpi)
    5. [FAQ: How can users get the loops at another redshift?](#redshift)
11. [Appendices about the calculation](#appendix_calculation)
    1. [FAQ: How does the code use vectors and 32-bit numbers?](#vectors)
    2. [FAQ: What are the known limits?](#limits)
12. [Appendices about the repository](#appendix_repository)
    1. [FAQ: What do the folders of the repository contain?](#folders)

# Overview <a name="overview"></a>

On large scales the matter density contrast $`\delta`$ is small, and
perturbation theory writes it as a series in the linear density contrast. Its
power spectrum is then a series in the linear power spectrum $`P_\mathrm{lin}`$:

```math
P_{mm}(k) = P_\mathrm{lin}(k) + P_{\text{1-loop}}(k) + P_{\text{2-loop}}(k) + \text{counterterms} .
```

Each loop is an integral over a momentum that the external wavenumber does not
fix: one such loop momentum at one loop, two at two loops. The integrand is a
product of kernels, fractions of polynomials in the momenta, and of linear
spectra at the momenta. The effective field theory adds counterterms, which
absorb the part of the integrals above a cutoff $`\Lambda`$. The bispectrum is a
series of the same kind; `cudeft` computes it up to one loop.

The package has two functions:

- `cudeft.p_mm` computes the power spectrum terms: one loop (`"1"`), two loops
  (`"2"`), and the shape `"quad"` of a counterterm;
- `cudeft.b_mmm` computes the bispectrum terms: tree level (`"0"`), one loop
  (`"1"`), and the shapes of four counterterms.

Each call takes many wavenumbers or triangles at once. The integrals are
averages over samples of the loop momenta, and the number of samples grows
until each integral reaches the requested error.
[The functions p_mm and b_mmm](#functions) lists the terms, and
[source/README.md](source/README.md) gives their equations.

# Installation <a name="install"></a>

pip compiles the C and C++ code of `cudeft` on your computer. A conda
environment provides the compilers and the libraries, and the build downloads
two small libraries of headers, CARMA and SIMDe. The appendix
[FAQ: What does the installation need?](#needs) lists every requirement. To
use the libraries of an installed Cocoa instead, see the appendix
[FAQ: How can users install cudeft with the libraries of Cocoa?](#install_cocoa).

We assume that conda is installed, for example from
[Miniforge](https://github.com/conda-forge/miniforge). Open a terminal at the
root of this repository, the folder with the file `pyproject.toml`.

**Step :one:** Create a conda environment with Python, the compilers,
Armadillo, spdlog and git, from the channel conda-forge. Choose the command of
your system.

- Linux

  ```bash
  conda create --name cudeft --channel conda-forge --override-channels python=3.11 c-compiler cxx-compiler armadillo spdlog git
  ```

- macOS. The compiler of conda-forge needs the OpenMP library `llvm-openmp`.

  ```bash
  conda create --name cudeft --channel conda-forge --override-channels python=3.11 c-compiler cxx-compiler llvm-openmp armadillo spdlog git
  ```

**Step :two:** Activate the environment. In a new terminal, this step alone
makes the package available again.

```bash
conda activate cudeft
```

**Step :three:** Build and install the package. The dot names the current
folder, where pip reads `pyproject.toml`. The extra `examples` adds CAMB and
matplotlib, which the examples need. The quotes keep the shell from reading
the brackets. Choose one of the two commands.

- Code for the processor only:

  ```bash
  python -m pip install ".[examples]"
  ```

- Code for the processor and an NVIDIA GPU. `CUDEFT_GPU=ON` in front of the
  command adds the GPU code; the code for the processor stays. The computer
  needs the CUDA toolkit
  ([FAQ: How can users prepare a computer with an NVIDIA GPU?](#nvidia_gpu)).

  ```bash
  CUDEFT_GPU=ON python -m pip install ".[examples]"
  ```

The build takes a minute or two and prints little. Its last line starts with
`Successfully installed`.

# Checking the installation <a name="check"></a>

The steps below assume the active environment of the
[Installation](#install), in a terminal at the root of this repository.

**Step :one:** Import the package and print whether it can use a GPU.

```bash
python -c "import cudeft; print(cudeft.__version__, cudeft.has_gpu())"
```

It prints `0.2.0 False`. With `CUDEFT_GPU=ON` and a GPU in the computer, the
second value is `True`.

**Step :two:** Install pytest, with the bounds of `pyproject.toml`.

```bash
python -m pip install "pytest>=8,<10"
```

**Step :three:** Run the tests.

```bash
python -m pytest tests
```

The last line counts the tests that passed and those that pytest skipped. No
test may fail. Without a GPU, pytest skips the five GPU tests.

The tests compare the one-loop results with a direct quadrature of the textbook
formulas, the tree-level bispectrum with its formula, and every term with
reference values computed at high accuracy (`tests/data/reference.txt`). They
also check that the digits do not depend on the number of threads, and that a fixed
set of samples gives the values saved in `tests/data/fixed_samples.txt`.
[tests/README.md](tests/README.md) explains every test, how to run one of them,
and what a failure means.

# Running the main example: the matter power spectrum at two loops <a name="main_example"></a>

A likelihood of galaxy surveys often needs the nonlinear matter power spectrum
at a few redshifts, on a grid of wavenumbers that a spline then interpolates.
The program [python/examples/matter_power.py](python/examples/matter_power.py)
computes the loops on such a grid, for one linear spectrum from CAMB (Table 1).

**Table 1.** What `matter_power.py` computes.

| Setting | Value |
| --- | --- |
| terms | `"1"`, `"quad"` and `"2"` at $`z = 0`$ |
| wavenumbers | 31, 15 per decade from 0.005 to 0.5 h/Mpc |
| redshifts | 0, 0.5, 1 and 2, by the growth factor: $`D(z)^4`$ for one loop and quad, $`D(z)^6`$ for two loops |
| cutoff $`\Lambda`$ | 10 h/Mpc |
| accuracy | the defaults of `p_mm`, meant for an MCMC: the error of $`P(k)`$ is below 0.1% ([How the default accuracy was chosen](#default_accuracy)) |
| linear spectrum | CAMB, flat $`\Lambda`$CDM with a massive neutrino, 1200 rows evenly spaced in $`\ln k`$ from $`10^{-4}`$ to 10 h/Mpc; above 10 h/Mpc the example accepts the power law of the last row |

**Step :one:** Go to the folder of the examples. The program writes its tables
and its figure into the folder where it runs, and the short call of
[The terms and the results](#results) imports the CAMB helper
`camb_spectrum.py` from there.

```bash
cd python/examples
```

**Step :two:** Run the program. Without an option it uses the GPU if the
package has GPU code and a GPU is present, else the processor. `--device cpu`
or `--device gpu` chooses the device.

```bash
python matter_power.py
```

It prints the growth factors $`D(z)`$ and the time of each term, writes four
tables to the folder `matter_boost_tables/`, one for each redshift
(`matter_boost_z0p0.dat` to `matter_boost_z2p0.dat`), and the figure
`matter_power.png`. The three loop terms take 0.13 seconds on an NVIDIA H200 and
0.7 seconds on the 64 cores of an Intel Xeon Platinum 8592+
([The times](#times)). CAMB, which runs first, takes another 0.3 seconds on
the 64 cores.

**Step :three:** Read a table in Python. Its columns are $`k`$, the linear
spectrum, the three loop terms at that redshift, and three ratios to the linear
spectrum: one loop, two loops, and the nonlinear spectrum of HMCode2020 from
CAMB, for comparison.

```python
import numpy as np

table = np.loadtxt("matter_boost_tables/matter_boost_z0p5.dat")
k, P_lin, P_1loop, P_quad, P_2loop = table[:, :5].T
boost_2loop = table[:, 6]   # (P_lin + P_1loop + P_2loop)/P_lin at z = 0.5
```

The ratios contain no counterterm. A fit adds them, for example
$`c\,k^2 P_\mathrm{lin}`$ with a free coefficient $`c`$, and a coefficient times
`P_quad`, with coefficients from simulations or data.
[python/examples/README.md](python/examples/README.md) explains the program
step by step.

# The functions p_mm and b_mmm <a name="functions"></a>

## The arguments <a name="arguments"></a>

Table 2 lists every argument in the order of the function. The arguments
without a default come first, so a call can give them without their names, as
the short call of [The terms and the results](#results) does.
`help(cudeft.p_mm)` and `help(cudeft.b_mmm)` print the same explanations.

**Table 2.** The arguments of `cudeft.p_mm` and `cudeft.b_mmm`. Wavenumbers are
in h/Mpc and spectra in $`(\mathrm{Mpc}/h)^3`$, or in any other pair of units
with the same length.

| Argument | Default | Meaning |
| --- | --- | --- |
| `logk_eval` | none | `p_mm` only: $`\ln k`$ of the results, in any order |
| `logk1_eval`, `logk2_eval`, `k2_theta_eval` | none | `b_mmm` only: the triangles, as $`\ln k_1`$, $`\ln k_2`$ and the angle between $`\mathbf{k}_1`$ and $`\mathbf{k}_2`$ in radians; $`\mathbf{k}_3 = -\mathbf{k}_1 - \mathbf{k}_2`$ |
| `log_plin` | none | $`\ln P_\mathrm{lin}`$ of the linear spectrum, one value for each row |
| `log_klin` | none | $`\ln k`$ of the rows, increasing in equal steps |
| `lambda_` | `10.0` | the cutoff $`\Lambda`$: the largest loop momentum |
| `term` | `"2"` for `p_mm`, `"1"` for `b_mmm` | the term (Table 3) |
| `epsrel` | `1e-3` for `p_mm`, `5e-4` for `b_mmm` | the requested relative error |
| `epsabs` | `5e-4` | the requested absolute error |
| `epsabs_scale` | `True` | `True`: `epsabs` is in units of $`P_\mathrm{lin}(k)`$ for `p_mm`, and of $`\lvert B_\text{tree} \rvert`$ for `b_mmm` ([Accuracy, threads and the GPU](#accuracy)) |
| `n_calls` | `p_mm`: `None`, which is 20,000,000 for `"2"` and 100,000 for `"1"` and `"quad"`; `b_mmm`: `100000` | sets the largest number of samples of each integral: 64 or 32 times `n_calls`, but at least a fixed number ([FAQ: What are the known limits?](#limits)); a number is used as given |
| `device` | `"auto"` | `"auto"`, `"cpu"` or `"gpu"` ([Accuracy, threads and the GPU](#accuracy)) |

Every array is copied, so the caller's arrays never change. The table of the
linear spectrum should reach from $`10^{-4}`$ h/Mpc to $`k + \Lambda`$ at one loop
and $`k + 2\Lambda`$ at two loops, the longest open momenta. Outside its rows, the
code continues the first and the last straight line of $`\ln P`$ against $`\ln k`$,
a power law.

## The terms and the results <a name="results"></a>

**Table 3.** The terms. Each result is a NumPy array with one number per
wavenumber or triangle, in the units of $`P_\mathrm{lin}`$ for `p_mm` and of
$`P_\mathrm{lin}^2`$ for `b_mmm`, times $`k^2`$ for the shapes `"soundspeed"`
and `"quad1"` to `"quad3"`. The shape `"quad"` of `p_mm` has the units of
$`P_\mathrm{lin}`$.

| Function | `term` | Result | Integral |
| --- | --- | --- | --- |
| `p_mm` | `"1"` | one loop, $`P_{22} + P_{13}`$ | 2 variables |
| `p_mm` | `"quad"` | $`2\int F_2\, P P`$: $`P_{22}`$ with one kernel $`F_2`$ replaced by 1 | 2 variables |
| `p_mm` | `"2"` | two loops, $`P_{15} + P_{24} + P_{33a} + P_{33b}`$ | 5 variables |
| `b_mmm` | `"0"` | tree level, $`2 F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2 + 2`$ perms | none |
| `b_mmm` | `"1"` | one loop, $`B_{222} + B_{321a} + B_{321b} + B_{411}`$ | 3 variables |
| `b_mmm` | `"soundspeed"`, `"quad1"`, `"quad2"`, `"quad3"` | shapes of the counterterms | none |

The loop terms are computed at the redshift of the input spectrum. The
shapes `"quad"`, `"soundspeed"` and `"quad1"` to `"quad3"` come without their
coefficients, which a fit determines. The sections
[The power spectrum at one loop](source/README.md#one_loop),
[The power spectrum at two loops](source/README.md#two_loops) and
[The bispectrum](source/README.md#bispectrum) of source/README.md give every
formula.

A short call, with a linear spectrum from CAMB:

```python
import numpy as np
import cudeft
from camb_spectrum import matter_spectra   # in python/examples

spectra = matter_spectra(redshifts=0.0)
log_klin = np.log(spectra["k"])
log_plin = np.log(spectra["linear"])
logk = np.log(np.geomspace(0.005, 0.5, 31))

one_loop  = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "1")
two_loops = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "2")
```

The calls leave out `epsrel`, `epsabs` and `n_calls`. Their defaults are those
of an MCMC ([How the default accuracy was chosen](#default_accuracy)).

# Accuracy, threads and the GPU <a name="accuracy"></a>

The integrals are averages over samples of the loop momenta. The number of
samples grows in rounds until the error $`\sigma`$ of every integral $`I`$ is below
the larger of two limits:

```math
\sigma \le \max\left( \epsilon_\mathrm{rel}\, \lvert I \rvert ,\; \epsilon_\mathrm{abs} \right) .
```

`epsrel` sets $`\epsilon_\mathrm{rel}`$. With `epsabs_scale=True`,
$`\epsilon_\mathrm{abs}`$ is `epsabs` times $`P_\mathrm{lin}(k)`$ for `p_mm`, or times
$`|B_\text{tree}|`$ for `b_mmm`; with `epsabs_scale=False` it is `epsabs` itself.
The absolute limit matters where an integral crosses zero: a small relative
error is out of reach there. At $`z = 0`$, the two-loop term does so near 0.5 h/Mpc. The error comes from the scatter of 16
replicates: copies of the lattice of samples, each moved by its own random shift,
which give 16 independent estimates of each integral
([source/README.md](source/README.md#errors)).

A smaller error costs more samples: half the error needs two to four times as
many. The function does not return the error. A request that needs more samples
than the cap that `n_calls` sets stops at the cap ([FAQ: What are the known limits?](#limits)).

**Threads.** On the processor, OpenMP starts one thread for each hardware
thread by default. With hyperthreading, a core has two hardware threads, which
share its arithmetic units, so the default puts two threads on each core. Use
one thread for each core instead: set `OMP_NUM_THREADS` to the number of
cores, before Python starts. The results have the same digits for any number
of threads.

**Threads on fixed cores.** This is optional. OpenMP can bind each thread to a core
of its own, as Cocoa does for its MPI runs. Set both variables together:
`OMP_PLACES=cores` and `OMP_PROC_BIND=close`. Without `OMP_PLACES=cores`, the
second variable can put two threads on one core. Binding also works in a program
that runs CAMB, whichever package Python imports first
([FAQ: How does cudeft share the cores with CAMB?](#bound_threads)).

**Step :one:** Find the number of cores. On Linux, multiply the lines
`Core(s) per socket` and `Socket(s)` of `lscpu`; on a Mac, use
`sysctl -n hw.physicalcpu`.

```bash
lscpu | grep -E "Core\(s\) per socket|Socket\(s\)"
```

**Step :two:** Use one thread for each core in this terminal, before you
start Python, here for a processor with 64 cores.

```bash
export OMP_NUM_THREADS=64
```

**The GPU.** `device="gpu"` needs an installation with GPU code
([Installation](#install)): `cudeft.has_gpu()` is then `True`. With
`device="auto"`, the package uses the GPU whenever it can. The tree-level and
counterterm shapes of `b_mmm` have no integral and always run on the processor.

**The arithmetic.** A 32-bit number has about 7 digits, and a 64-bit number
about 16. The kernels subtract large numbers that almost cancel, so at some
samples 32 bits leave no correct digit. A vector of the processor holds eight
32-bit numbers but only four 64-bit numbers, and an RTX 3090 does 64 times
more 32-bit than 64-bit operations in the same time. The package therefore
mixes the two (Table 4). In a mixed sum, a sample that needs 64 bits gets 64
bits and the others get 32 bits. At every 64th point of the lattice, the
32-bit samples are also computed in 64 bits, which corrects the average of the
32-bit samples ([FAQ: How does the code use vectors and 32-bit numbers?](#vectors)).

**Table 4.** The arithmetic of each device. $`\Lambda`$ is the cutoff and
$`k_\mathrm{max}`$ the largest wavenumber of a bucket, a group of up to 64
wavenumbers ([One set of samples for every wavenumber of a bucket](#shared_samples)).

| `device` | One loop, quad | Two loops | One-loop bispectrum |
| --- | --- | --- | --- |
| `"cpu"` | 64 bits | mixed if $`\Lambda/k_\mathrm{max} \le 250`$, else 64 bits | 64 bits |
| `"gpu"`: NVIDIA A100, H100, H200 | 64 bits | 64 bits | 64 bits |
| `"gpu"`: NVIDIA RTX cards | 64 bits | mixed if $`\Lambda/k_\mathrm{max} \le 250`$, else 64 bits | mixed |

The rounds that adapt the importance grid always use 64 bits. The package asks
an NVIDIA GPU how much slower its 64-bit arithmetic is, and it mixes when 64
bits are 8 times slower or more: the RTX cards, but not the A100, H100 and
H200. On such a GPU, a bucket of two loops also returns to 64 bits when more
than 55% of the samples of its first main round need 64 bits.
[source/cuda/README.md](source/cuda/README.md) explains the GPU code.

# How the default accuracy was chosen <a name="default_accuracy"></a>

A Markov chain Monte Carlo (MCMC) computes the loops at thousands of
cosmologies. A setting that is accurate at one of them can fail at another,
because the zero of the two-loop term moves. The defaults of `cudeft` are
therefore tested in the whole region that such a chain explores. The program
[tests/settings/mcmc_settings.py](tests/settings/mcmc_settings.py) runs the
test and makes the choice.

**The result.** With the defaults, the error of $`P(k)`$ and of the bispectrum
is below 0.1% at each of 100 cosmologies, and no integral stops at the largest
number of samples:

- `p_mm`: `epsrel=1e-3`, `epsabs=5e-4`, and `n_calls=20000000` for two loops;
- `b_mmm`: `epsrel=5e-4`, `epsabs=5e-4`, `n_calls=100000`;
- CAMB in the examples: `AccuracyBoost=1.5`, `k_per_logint=50`.

## The cosmologies <a name="test_cosmologies"></a>

The region is the 95% region of a Gaussian posterior of five parameters:
$`A_\mathrm{s}`$, $`n_\mathrm{s}`$, $`H_0`$, $`\Omega_\mathrm{b}`$ and
$`\Omega_\mathrm{m}`$. It is the product of three parts:

- **LSST Y1.** The Fisher matrix of the 3×2pt data (cosmic shear,
  galaxy-galaxy lensing and galaxy clustering) in flat $`\Lambda`$CDM, with the
  nuisance parameters marginalized
  ([fisher_lsst_y1.txt](tests/settings/fisher_lsst_y1.txt)).
- **Planck 2018.** Priors on $`A_\mathrm{s}`$ and $`n_\mathrm{s}`$ whose standard
  deviations are 5 times those of Planck
  ([arXiv:1807.06209](https://arxiv.org/abs/1807.06209)).
- **Big-bang nucleosynthesis (BBN).** The prior
  $`\Omega_\mathrm{b} h^2 = 0.02218 \pm 0.00055`$
  ([arXiv:2401.15054](https://arxiv.org/abs/2401.15054)).

LSST Y1 alone leaves $`H_0`$ and $`\Omega_\mathrm{b}`$ almost free, and its
region contains cosmologies that other data exclude. The priors remove them
(Figure 1).

<img src="tests/settings/mcmc_region.png" width="700" alt="The 68% and 95% regions of LSST Y1 alone and with the priors of Planck and BBN, for every pair of the five parameters, with the 100 test cosmologies">

**Figure 1.** The region of the test. Gray: LSST Y1 alone. Blue lines: with
the priors of Planck and BBN. Triangles: the 100 cosmologies, 25 inside the
68% region, 25 between the 68% and the 95% region, and 50 on the surface of
the 95% region. Some lie outside the dashed lines, because each line holds 95% of
the probability of two parameters, and the region 95% of all five.

The test adds 25 broad cosmologies, drawn from the whole range of the priors
of the LSST Y1 analysis, with $`0.6 \le \sigma_8 \le 1`$. They show what
happens far from the region, but they do not choose the settings.

## The rule and the choice <a name="choice"></a>

The program tests candidates in a fixed order, from the fewest to the most
samples. It compares each with a reference that asks for errors 5 times smaller or
more. The first candidate that satisfies two conditions at all 100
cosmologies becomes the default:

- the largest error, over all wavenumbers from 0.005 to 0.5 h/Mpc, is below
  0.1% of the nonlinear spectrum $`P(k)`$ of HMCode2020 at $`z = 0`$;
- no integral stops at the largest number of samples.

The loops at a higher redshift are smaller, so $`z = 0`$ is the hardest case.
Near the zero of the two-loop term, some integrals of the reference stop at
their own largest number of samples, 1.3 billion.

<img src="tests/settings/mcmc_choice.png" width="700" alt="The largest error of P(k) at each cosmology and the time of one cosmology for each candidate of epsabs and n_calls">

**Figure 2.** The candidates of `p_mm`. Top: the largest error at each
cosmology, with the limit of 0.1% (dashed). The number above each candidate
counts the cosmologies of the 95% region where an integral stopped at the largest
number of samples. Bottom: the time of the three terms for one cosmology on
an NVIDIA H200, median (square) and range (line). The gray band marks the
choice.

[candidates.txt](tests/settings/candidates.txt) holds the errors and the times of
every candidate, and [points.txt](tests/settings/points.txt) every cosmology with
its errors. At other wavenumbers, or at cosmologies far from the region, an
integral can need more samples than the default allows. The call then writes one
line on the standard error stream, which counts such integrals.

<img src="tests/settings/mcmc_accuracy.png" width="900" alt="The largest error of P(k) with the default settings against Omega_m, and in the plane of Omega_m and A_s with the 68% and 95% contours">

**Figure 3.** The largest error of $`P(k)`$ with the default settings. Left:
against $`\Omega_\mathrm{m}`$, with the limit of 0.1% (dashed). Right: in the
plane of $`\Omega_\mathrm{m}`$ and $`A_\mathrm{s}`$, with the 68% and 95%
contours of the posterior. At the broad cosmologies the error stays below 0.2%.

**CAMB.** The loops contain products of two and three linear spectra, so an
error of CAMB grows in them. The same rule chooses the settings of CAMB. The
one that matters most is `k_per_logint`, the number of wavenumbers per unit of
$`\ln k`$. With 10, the error of $`P(k)`$ reaches 1.5%; with the choice, 0.03%.

**The bispectrum.** The rule is the same for the one-loop term of `b_mmm`, on
112 triangles with sides from 0.01 to 0.3 h/Mpc, with the error in percent of
$`B_\text{tree} + B_\text{1-loop}`$.

To repeat the test, use a computer with an NVIDIA GPU and the active
environment of the [Installation](#install). It takes about 10 minutes on an
H200, most of them for the references. The first program writes `candidates.txt`
and `points.txt`, and the second draws the figures.

```bash
cd tests/settings
```

```bash
python mcmc_settings.py
```

```bash
python plot_mcmc_settings.py
```

# Speed <a name="speed"></a>

The main example asks for 93 integrals: three terms at 31 wavenumbers. They
take 0.13 seconds on an NVIDIA H200, 0.3 seconds on an RTX 3090, and 0.7 seconds on
the 64 cores of an Intel Xeon Platinum 8592+ ([The times](#times)). None of the steps below changes the
integrands. The speed has four reasons, explained with the one-loop term
$`P_{22}`$ as the example:

- the loop momenta are measured in units of $`k`$, so one set of samples serves
  a bucket of up to 64 wavenumbers;
- the kernels are evaluated once for each sample, and the lengths that they
  share are computed once;
- vectors of four or eight numbers, and 32-bit numbers where they keep enough
  digits ([FAQ: How does the code use vectors and 32-bit numbers?](#vectors));
- a lattice and an importance grid need fewer samples for the same error.

[source/README.md](source/README.md) gives the equations of every term.

## The times <a name="times"></a>

**Table 5.** The times of the main example, in seconds, with the default
accuracy, that of an MCMC: the three calls of `p_mm` that `matter_power.py`
times after its warm-up call. CAMB is not included. Each time is the median of
three runs or more (one run for one core), on a computer that ran nothing else.
On the processor, `OMP_NUM_THREADS` sets the number of cores, without binding.

| Device | Cores | `"1"` | `"quad"` | `"2"` | All three |
| --- | --- | --- | --- | --- | --- |
| NVIDIA H200 NVL | | 0.001 | 0.001 | 0.129 | 0.132 |
| NVIDIA RTX 3090 | | 0.006 | 0.005 | 0.302 | 0.314 |
| Intel Xeon Platinum 8592+ | 64 | 0.004 | 0.003 | 0.701 | 0.707 |
| Intel Xeon Platinum 8592+ | 24 | 0.005 | 0.004 | 1.363 | 1.373 |
| Intel Xeon Platinum 8592+ | 12 | 0.008 | 0.007 | 2.794 | 2.810 |
| Intel Xeon Platinum 8592+ | 8 | 0.010 | 0.009 | 3.841 | 3.860 |
| Intel Xeon Platinum 8592+ | 4 | 0.021 | 0.020 | 8.023 | 8.065 |
| Intel Xeon Platinum 8592+ | 1 | 0.060 | 0.059 | 29.477 | 29.596 |

- The two-loop term takes 96% of the time or more: its kernels have five
  legs, and its integral five variables.
- The time of two loops falls almost in proportion to the number of cores up to
  24, which are 21.6 times faster than one; 64 cores are 42 times faster. A
  round of two loops has 1,024 parts, so that also 64 threads find work until
  its end ([How the bits stay reproducible](source/README.md#bits)).
- The H200 computes two loops in 64 bits only, 2.3 times faster than the RTX 3090
  with its mixed sum and 5.4 times faster than the 64 cores of the Xeon.
- The one-loop terms take a few hundredths of a second or less.

To measure the times on another computer, use the active environment of the
[Installation](#install), in a terminal at the root of this repository, on a
computer that does nothing else.

**Step :one:** Go to the folder of the examples.

```bash
cd python/examples
```

**Step :two:** Use one thread for each core, here for 64 cores, without
binding ([Accuracy, threads and the GPU](#accuracy)). A smaller number measures
fewer cores.

```bash
export OMP_NUM_THREADS=64
```

**Step :three:** Run the main example once for each device. `--no-plot` skips
the figure. The program prints the time of each term.

```bash
python matter_power.py --device cpu --no-plot
python matter_power.py --device gpu --no-plot
```

## Momenta in units of $`k`$ <a name="units_of_k"></a>

**The integral.** The one-loop term $`P_{22}`$ is

```math
P_{22}(k) = 2 \int \frac{d^3q}{(2\pi)^3}\,
F_2(\mathbf{q}, \mathbf{k}-\mathbf{q})^2\,
P_\mathrm{lin}(q)\, P_\mathrm{lin}(\lvert\mathbf{k}-\mathbf{q}\rvert) ,
```

where $`\mathbf{q}`$ is the loop momentum, $`F_2`$ is the kernel of second order
and $`P_\mathrm{lin}`$ is the linear spectrum. The factor 2 counts the two ways
to join the two legs of one $`F_2`$ with the two legs of the other. The loop
momentum runs from $`q_\mathrm{min} = 10^{-4}`$ h/Mpc to the cutoff
$`\Lambda`$.

**The kernels do not change with the scale.** The kernel $`F_2`$ is

```math
F_2(\mathbf{q}_1, \mathbf{q}_2) = \frac{5}{7}
+ \frac{1}{2}\, \mathbf{q}_1\cdot\mathbf{q}_2
  \left( \frac{1}{q_1^2} + \frac{1}{q_2^2} \right)
+ \frac{2}{7}\, \frac{(\mathbf{q}_1\cdot\mathbf{q}_2)^2}{q_1^2\, q_2^2} .
```

Each term has as many momenta above the fraction line as below it, so $`F_2`$
does not change when both momenta are multiplied by the same number. The same
holds for every kernel $`F_n`$ and $`G_n`$
([The kernels F_n and G_n](source/README.md#kernels)).

**Momenta in units of $`k`$.** Write the loop momentum as
$`\mathbf{q} = k\,\mathbf{r}`$, so that $`d^3q = k^3\, d^3r`$ and
$`\mathbf{k} - \mathbf{q} = k(\hat{\mathbf{k}} - \mathbf{r})`$, where
$`\hat{\mathbf{k}}`$ is the unit vector along $`\mathbf{k}`$. Every factor $`k`$
of $`F_2`$ cancels:

```math
P_{22}(k) = \frac{2\, k^3}{(2\pi)^3} \int d^3r\;
\underbrace{F_2(\mathbf{r}, \hat{\mathbf{k}}-\mathbf{r})^2}_{\text{no } k\text{, no cosmology}}\;
\underbrace{P_\mathrm{lin}(k r)\,
            P_\mathrm{lin}(k \lvert\hat{\mathbf{k}}-\mathbf{r}\rvert)}_{\text{the cosmology}} ,
```

with $`r`$ from $`q_\mathrm{min}/k`$ to $`\Lambda/k`$. The kernel depends on
$`\mathbf{r}`$ and its angle with $`\hat{\mathbf{k}}`$, but neither on $`k`$ nor
on the cosmology, which enters through $`P_\mathrm{lin}`$ alone. The factor
$`k^3`$ ($`k^6`$ at two loops) stands in front of the integral, so the results
have the units of $`P_\mathrm{lin}`$.

## One set of samples for every wavenumber of a bucket <a name="shared_samples"></a>

**Samples.** A sample is a point $`x_i`$ of the unit cube, $`0 < x_d < 1`$, which
the code maps to a momentum $`\mathbf{r}_i`$. At one loop the cube has two
axes: one for $`\ln r`$, and one for the cosine of the angle between
$`\mathbf{r}`$ and $`\hat{\mathbf{k}}`$. The integrand does not depend on the
angle around $`\hat{\mathbf{k}}`$, which gives a factor $`2\pi`$. The change of
variables and an average over $`N`$ samples give

```math
\int d^3r\, f(\mathbf{r}) = \int d^2x\, J(x)\, f(\mathbf{r}(x))
\approx \frac{1}{N} \sum_{i=1}^{N} J_i\, f(\mathbf{r}_i) ,
```

where $`J_i = J(x_i)`$ is the volume of sample $`i`$: the Jacobian of the map,
with the factor $`2\pi`$ ([The variables of the samples](source/README.md#variables)).
For $`P_{22}`$:

```math
P_{22}(k) \approx \frac{2\, k^3}{(2\pi)^3\, N} \sum_{i=1}^{N} J_i\,
F_2(\mathbf{r}_i, \hat{\mathbf{k}}-\mathbf{r}_i)^2\;
P_\mathrm{lin}(k r_i)\, P_\mathrm{lin}(k u_i) ,
\qquad u_i = \lvert\hat{\mathbf{k}} - \mathbf{r}_i\rvert .
```

$`N`$ is the number of samples of one replicate, one of the 16 independent
estimates of [Samples from a lattice](#lattice_samples). The code also limits
$`P_{22}`$ to the region where $`u_i > r_i`$, which counts twice because the
integrand is symmetric under $`\mathbf{r} \to \hat{\mathbf{k}} - \mathbf{r}`$, and
it evaluates each point twice. Both keep the scatter of the samples small
([Open momenta and their regions](source/README.md#regions),
[The variables of the samples](source/README.md#variables)).

**Shared samples.** Apart from the spectra and the factor $`k^3`$, the
wavenumber enters only through the range of $`r`$. So the same samples
$`\mathbf{r}_i`$ serve every wavenumber whose range they cover. The code sorts
the wavenumbers of a call into **buckets** of up to 64 wavenumbers whose
values differ by at most a factor 4. Each bucket gets one set of samples, with
$`r`$ from $`q_\mathrm{min}/k_\mathrm{max}`$ to $`\Lambda/k_\mathrm{min}`$ of the
bucket. At each wavenumber, only the samples with $`k r`$ between
$`q_\mathrm{min}`$ and $`\Lambda`$ count. The 31 wavenumbers of the main
example fall into four buckets, of 10, 10, 10 and 1 wavenumbers
([Buckets of wavenumbers](source/README.md#buckets)).

Because the wavenumbers of a bucket share their samples, their errors are
correlated: the results along $`k`$ scatter together, and a curve of them is
smoother than its errors suggest.

**What the buckets gain.** Table 6 compares one call for all wavenumbers with
one call for each wavenumber.

**Table 6.** The time of the two-loop term on the 64 cores of the Intel
Xeon Platinum 8592+, with the cutoff 10 h/Mpc and the default accuracy. "One
call" is the median of five runs; "one call for each wavenumber" is the sum
of the separate calls.

| Wavenumbers | Buckets | One call | One call for each wavenumber |
| --- | --- | --- | --- |
| 64, from 0.1 to 0.3 h/Mpc | 1 | 0.069 s | 0.464 s |
| 16, from 0.1 to 0.3 h/Mpc | 1 | 0.096 s | 0.125 s |
| 16, from 0.02 to 0.06 h/Mpc | 1 | 0.002 s | 0.023 s |
| the main example: 31, from 0.005 to 0.5 h/Mpc | 4 | 0.533 s | 0.423 s |

One call is up to 10 times faster where the wavenumbers of a bucket need
similar numbers of samples. The main example gains nothing, for two reasons:

- A bucket adds samples until its slowest wavenumber is finished. Every
  wavenumber below 0.11 h/Mpc is finished in 0.004 s, while $`k = 0.5`$ h/Mpc,
  near the zero of the two-loop term, takes 0.158 s and is alone in its bucket.
- One importance grid serves the whole bucket
  ([Samples from a lattice](#lattice_samples)), and it fits each wavenumber less
  well than a grid of its own. Between 0.108 and 0.429 h/Mpc, no wavenumber
  needs more than 64 million samples alone, but the bucket needs 256 million.

## The kernels once for each sample <a name="kernels_once"></a>

At each sample, the code evaluates the kernels once and adds the sample to
every wavenumber of the bucket that is not finished yet. The work for one
sample is roughly

```math
C \approx C_K + N_b\, C_P ,
```

where $`C_K`$ is the cost of the kernels, $`N_b`$ the number of these
wavenumbers, and $`C_P`$ the cost at one wavenumber: the linear spectrum at
two momenta (three at two loops), read from a table
([The linear spectrum as a table](source/README.md#table)), a test of the range
and a multiplication and an addition. $`C_K`$ is much larger than $`C_P`$. In
the compiled code, the two-loop kernels of one vector of four samples
(`fill_two_loops_v4d`) have about 1,700 arithmetic instructions, 20 of them
divisions or square roots. The one-loop path (`fill_one_loop`), with the map of
the samples, has about 200. Without buckets, each wavenumber would pay
$`C_K + C_P`$ for each of its samples.

**Shared lengths.** At two loops the kernel $`F_5`$ of $`P_{15}`$ follows from a
recursion over the ways to split its five legs into two groups
([The kernels F_n and G_n](source/README.md#kernels)). The code evaluates the
recursion on groups of momenta: each group stores its squared length, the
inverse of that, and its kernels. Every group has one of thirteen total
momenta, such as $`\hat{\mathbf{k}} - \mathbf{r}_1`$. The code computes each
squared length and its inverse once for each sample, and every kernel that
contains the group reuses them. The divisions, the slowest of these
operations, happen only there
([The kernels as groups of momenta](source/README.md#groups)).

## Samples from a lattice <a name="lattice_samples"></a>

**The lattice.** The samples are not random numbers. Point $`i`$ of the unit
cube has the coordinates

```math
u_d(i) = \mathrm{frac}\left( o_d + i\, \alpha_d \right) ,
```

where $`\mathrm{frac}`$ removes the integer part, $`d`$ numbers the axes (2 at
one loop, 3 for the bispectrum, 5 at two loops), $`\alpha_d`$ are fixed
irrational steps and $`o_d`$ is a random shift. The points follow a fixed
pattern, and the shift moves the whole pattern.

In one dimension, with the step 0.618... and no shift, the points are 0,
0.618, 0.236, 0.854, 0.472 and 0.090. Each falls into one of the largest gaps
that the points before it leave. In more dimensions the points also fill the
cube evenly, without clusters. For a smooth integrand the error then falls
faster than the $`1/\sqrt{N}`$ of random points, so the same error needs fewer
samples ([The lattice rule](source/README.md#lattice)).

**The error.** A lattice without a shift gives one number, and nothing tells
how far it lies from the integral. With a random shift, each lattice gives an
independent estimate whose average over the shifts is the integral. The code
runs $`R = 16`$ lattices with different shifts, the **replicates**. Each gives
its own estimate $`I_\rho`$ of an integral, and the result and its error come
from their scatter:

```math
\bar I = \frac{1}{R} \sum_{\rho=1}^{R} I_\rho , \qquad
\sigma^2 = \frac{1}{R(R-1)} \sum_{\rho=1}^{R} (I_\rho - \bar I)^2 .
```

$`\sigma`$ is the standard deviation of the 16 estimates divided by
$`\sqrt{16}`$: the error of their mean ([Replicates and errors](source/README.md#errors)).
The functions use it to decide when to stop, and do not return it.

**The importance grid.** Importance sampling puts more samples where the
integrand is large and gives each of them a smaller weight. The average stays
the same, and its error becomes smaller for the same number of samples. The
code uses the grid of the VEGAS algorithm: each axis of the cube has 64 cells
of adjustable width, and every cell receives the same number of samples. A
narrow cell therefore has a high density of samples. The weight is part of
$`J_i`$. All wavenumbers of a bucket share their samples, so they share one
grid, which the first rounds adapt to all of them
([The importance grid](source/README.md#grid)).

# Appendices about the installation <a name="appendix_install"></a>

## :interrobang: FAQ: What does the installation need? <a name="needs"></a>

pip is the installer of Python packages. Most packages arrive ready to run.
`cudeft` contains C and C++ code, so pip compiles it on your computer: it is a
compiled Python package. The compilers need the programs and libraries of
Table 7.

**Table 7.** What the installation needs.

| Requirement | Why |
| --- | --- |
| Python 3.10, 3.11 or 3.12 | the versions that `pyproject.toml` accepts |
| C and C++ compilers with OpenMP | they compile the code; the C++ compiler must know the C++23 standard |
| CMake 3.20 or later, and Ninja | they run the compilers; pip downloads them if they are missing |
| Armadillo | vectors of the C++ layer between Python and C |
| spdlog | messages of the C++ layer |
| CARMA | headers that turn NumPy arrays into Armadillo vectors; the build downloads them if they are missing |
| SIMDe | headers for SIMD instructions on every kind of processor; the build downloads them if they are missing |
| the CUDA toolkit | only for `CUDEFT_GPU=ON`: the compiler `nvcc` |
| internet access | pip downloads NumPy and the Python packages of the build, and the build downloads CARMA and SIMDe with git |

A few words of Table 7 need a definition:

- **OpenMP** is a standard of compiler directives (the lines `#pragma omp`) and a
  run-time library. The directives tell the compiler to divide a loop among
  threads, paths through the program that run at the same time on different
  cores; the library starts the threads and reads `OMP_NUM_THREADS` the first
  time it does so in a program.
- **SIMD** instructions compute several numbers with one instruction. SIMDe ("SIMD
  everywhere") writes them for every kind of processor.
- A **header library** consists of files that the compiler reads. Nothing has to be
  compiled or linked in advance.

## :interrobang: FAQ: How can users prepare a computer with an NVIDIA GPU? <a name="nvidia_gpu"></a>

CUDA is the interface of NVIDIA to its GPUs. We assume that the CUDA toolkit is
installed, with its compiler `nvcc`. On a cluster, the toolkit is often a module,
such as `module load cuda`.

**Step :one:** Check that the shell finds `nvcc`. If it does not, see the appendix
[FAQ: Why is nvcc not found?](#nvcc).

```bash
nvcc --version
```

**Step :two:** Skip this step on a computer with the GPU and CMake 3.24 or later.
The build then compiles for the GPU of the computer that builds. On a computer
without the GPU, such as the login node of a cluster, or with an older CMake, name
the GPU with its number in Table 8.

```bash
export CUDAARCHS=86
```

**Table 8.** The values of `CUDAARCHS` for some GPUs.

| GPU | `CUDAARCHS` |
| --- | --- |
| A100 | `80` |
| H100, H200 | `90` |
| RTX 3090 | `86` |

**Step :three:** Build the package with the GPU code, in the active environment of
the [Installation](#install).

```bash
CUDEFT_GPU=ON python -m pip install ".[examples]"
```

A process computes on one GPU, the first one that CUDA shows to it. The variable
`CUDA_VISIBLE_DEVICES` chooses it: `export CUDA_VISIBLE_DEVICES=1` shows only the
second GPU, in the order of CUDA
([FAQ: How is the GPU chosen?](source/cuda/README.md#choose_gpu)).

## :interrobang: FAQ: How can users install cudeft with the libraries of Cocoa? <a name="install_cocoa"></a>

We assume that Cocoa is installed (see Cocoa's main README) and that its conda
environment is called `cocoa`. Open a new terminal at the root of this repository,
the folder with the file `pyproject.toml`.

> [!NOTE]
> Do not run `source start_cocoa.sh` in this terminal. It activates Cocoa's private
> Python environment and adds its packages to `PYTHONPATH`. They would hide the
> packages of the virtual environment of Step :four:. If it ran, open a new
> terminal.

**Step :one:** Activate the conda environment of Cocoa. It provides Python and the
compilers with OpenMP.

```bash
conda activate cocoa
```

**Step :two:** Name the folder `Cocoa` of the installation, the folder with
`start_cocoa.sh`. Replace the path with the one on your computer.

```bash
export ROOTDIR="${HOME}/cocoa/Cocoa"
```

**Step :three:** Tell CMake where the libraries are: Armadillo, spdlog and CARMA in
`${ROOTDIR}/.local`, OpenMP in the conda environment. The build finds SIMDe in
`${ROOTDIR}/external_modules/code/simde` by itself.

```bash
export CMAKE_PREFIX_PATH="${ROOTDIR}/.local:${CONDA_PREFIX}"
```

A **virtual environment** is a folder with its own Python packages. It uses the
Python of the conda environment, but pip installs only into the folder. The packages
of Cocoa therefore stay as they are. Deleting the folder removes the installation.

**Step :four:** Create a virtual environment in the folder `cudeft_venv` of your
home folder.

```bash
python -m venv "${HOME}/cudeft_venv"
```

**Step :five:** Activate it. In a new terminal, this step alone makes the package
available again.

```bash
source "${HOME}/cudeft_venv/bin/activate"
```

**Step :six:** Upgrade pip. A new virtual environment can contain an old pip.

```bash
python -m pip install --upgrade pip
```

**Step :seven:** Build and install the package, with CAMB and matplotlib for the
examples. For the GPU code, put `CUDEFT_GPU=ON` in front of the command.

```bash
python -m pip install ".[examples]"
```

The package uses the OpenMP library of the conda environment `cocoa`, so keep that
environment installed.

## :interrobang: FAQ: What does pip do during the build? <a name="build"></a>

`python -m pip install .` runs four steps:

1. pip creates a temporary Python environment with the build tools that
   `pyproject.toml` names: scikit-build-core, pybind11 and NumPy. It adds CMake and
   Ninja if the computer has no recent version.
2. CMake finds the compilers and the libraries of Table 7. It downloads CARMA and
   SIMDe if they are missing.
3. The compilers compile the code of `source/` into one Python module, `_cudeft`,
   and with `CUDEFT_GPU=ON` the GPU code of `source/cuda/` into it.
4. pip copies the package and NumPy into the active environment.

pybind11 connects Python to C++, and scikit-build-core connects pip to CMake. Ninja
starts the compilers, several at a time.

**Step :one:** On a shared computer, limit the number of compiler jobs before you
start pip. Here the limit is two.

```bash
export CMAKE_BUILD_PARALLEL_LEVEL=2
```

**Step :two:** Add `-v` to see the messages of CMake and of the compilers. Ninja
prints one line for each file that it compiles.

```bash
python -m pip install -v .
```

## :interrobang: FAQ: Why is OpenMP not found on a Mac? <a name="openmp"></a>

A possible cause: CMake took the compiler of Apple, which has no OpenMP library.
CMake then stops with

```text
Could NOT find OpenMP_C (missing: OpenMP_C_FLAGS OpenMP_C_LIB_NAMES)
```

The output of `python -m pip install -v .` names the compiler in the line
`The C compiler identification is ...`. The compiler of Apple appears as
`AppleClang`, a compiler of conda as `Clang`.

The compilers of conda come with OpenMP. Activate the conda environment of the
[Installation](#install) (`conda activate cudeft`, created with `llvm-openmp`) or
of Cocoa (`conda activate cocoa`), and run pip again.

## :interrobang: FAQ: Why are Armadillo or spdlog not found? <a name="libraries"></a>

A possible cause: `CMAKE_PREFIX_PATH` does not name the folder of the library. CMake
then stops with a message that starts with `Could not find ARMADILLO_INCLUDE_DIR`
or with `Could not find a package configuration file provided by "spdlog"`.

CMake looks for the libraries in the folders of `CMAKE_PREFIX_PATH`, in the active
conda environment and in `${ROOTDIR}/.local`. With Cocoa, set `ROOTDIR` and
`CMAKE_PREFIX_PATH` as in the appendix
[FAQ: How can users install cudeft with the libraries of Cocoa?](#install_cocoa).
For a library in another folder, add the folder that contains `include/armadillo`
or `lib/cmake/spdlog`:

```bash
export CMAKE_PREFIX_PATH="/path/to/the/library:${CMAKE_PREFIX_PATH}"
```

## :interrobang: FAQ: Why are CARMA or SIMDe not found? <a name="headers"></a>

A possible cause: the build could not download them, for example on a computer
without internet access. CMake then stops with a message that starts with
`The headers of CARMA (carma.h) or SIMDe (simde/x86/avx2.h) were not found`.

Run pip on a computer with internet access, or add the folders of the headers to
`CMAKE_PREFIX_PATH`: the folder whose `include/` contains `carma.h`, and the folder
whose `include/` contains `simde/`.

## :interrobang: FAQ: Why is nvcc not found? <a name="nvcc"></a>

A possible cause: the CUDA toolkit is installed, but its folder `bin` is not in
`PATH`. CMake then stops with a message that starts with
`CUDEFT_GPU=ON needs the NVIDIA CUDA toolkit`.

Give the full path of `nvcc` in the variable `CUDACXX`. The path below is a common
place; on a cluster, `module load cuda` often sets `PATH` instead.

```bash
export CUDACXX=/usr/local/cuda/bin/nvcc
```

# Appendices about running <a name="appendix_run"></a>

## :interrobang: FAQ: What does a ValueError of p_mm or b_mmm mean? <a name="valueerror"></a>

The C code checks every number of a request. When a check fails, it writes one line
to the standard error stream (stderr), and Python raises a `ValueError`. In a
terminal, the line appears just above the traceback. It starts with the date and the
time, the word `error`, and the place in the C code, and it ends with the reason.

For example, `lambda_=1e-6` gives the reason

```text
cudeft: lambda = 1e-06 must be larger than 0.0001 h/Mpc
```

and the exception

```text
ValueError: cudeft: the calculation stopped. The line "error" above, on stderr, gives the reason
```

Correct the argument that the line names. Common reasons are a linear spectrum
that is not evenly spaced in $`\ln k`$, a cutoff of $`10^{-4}`$ h/Mpc or less, `epsrel` and `epsabs` both zero, and `device="gpu"` in an
installation without GPU code. An unknown term, or arrays of unequal lengths, raise
a `ValueError` in Python itself, with the reason in the message.

## :interrobang: FAQ: How many threads does a calculation use? <a name="threads"></a>

On the processor, a call uses one thread for each hardware thread, two on each
core with hyperthreading, unless `OMP_NUM_THREADS` sets another number of
threads. Use one thread for each core, and set the variable before Python
starts, as in Section [Accuracy, threads and the GPU](#accuracy). The results
have the same digits for any number of threads.

Several threads of a program may call `p_mm` and `b_mmm` at the same time: the
package keeps no state between calls. A call from inside an OpenMP parallel
region of the caller runs on one thread.

Several programs on the same computer share its cores. Give each one a part of the
cores with `OMP_NUM_THREADS`, so that their threads do not compete for the same
cores. In a container or a job with a limit on its cores, set `OMP_NUM_THREADS` to
that limit: OpenMP may start one thread for each hardware thread of the
machine, and more threads than cores slow the calculation. This also slows
CAMB.

## :interrobang: FAQ: How does cudeft share the cores with CAMB? <a name="bound_threads"></a>

The pip package of CAMB brings its own copy of the OpenMP library, and `cudeft`
uses the copy of the system or of conda. With `OMP_PROC_BIND`, the copy that
Python loads first binds the main thread to one core. The other copy asks Linux
which cores the main thread may use, and would find this core only.

`cudeft` avoids this when Python imports it. It gives the main thread all its cores
while its compiled module loads, and then restores the thread as it was
(`_load_compiled_module` of `python/cudeft/__init__.py`). Both copies then know all
the cores, in either order of the imports. Under MPI, these are the cores that the
launcher gives to the process.

A CAMB that is compiled in the same conda environment, as in Cocoa, uses the same
copy of the library as `cudeft`. There is then one copy, and nothing to share.

## :interrobang: FAQ: How can each walker of an MCMC use its own GPU? <a name="mpi"></a>

A sampler runs its walkers as MPI processes. Each process computes on one GPU, the
first one that CUDA shows to it. So give every process a GPU of its own, with the
environment variable `CUDA_VISIBLE_DEVICES`.

The MPI launcher numbers the processes of a computer from 0, in an environment
variable: `OMPI_COMM_WORLD_LOCAL_RANK` with Open MPI, `MPI_LOCALRANKID` with MPICH
and Intel MPI, and `SLURM_LOCALID` with the `srun` of Slurm. The examples below use
Open MPI and a program `chain.py`.

**Step :one:** Share the cores of the computer among the walkers, here 24 cores
among 4 walkers.

```bash
export OMP_NUM_THREADS=6
```

**Step :two:** Start the walkers. `--map-by numa:pe=${OMP_NUM_THREADS}` gives each
process as many cores as it has threads. Without it, Open MPI gives a process one
core, and all its threads run there. Choose the command for your computer.

- At least one GPU for each walker, here 4 walkers:

  ```bash
  mpirun -n 4 --bind-to core --map-by numa:pe=${OMP_NUM_THREADS} bash -c 'CUDA_VISIBLE_DEVICES=$OMPI_COMM_WORLD_LOCAL_RANK exec python chain.py'
  ```

- Fewer GPUs than walkers, here 4 walkers on 2 GPUs. The operator `%` gives the
  rest of a division, so the walkers get the GPUs 0, 1, 0 and 1. Walkers on the
  same GPU share its time.

  ```bash
  mpirun -n 4 --bind-to core --map-by numa:pe=${OMP_NUM_THREADS} bash -c 'CUDA_VISIBLE_DEVICES=$((OMPI_COMM_WORLD_LOCAL_RANK % 2)) exec python chain.py'
  ```

With Slurm, the option `--gpus-per-task=1` of `srun` gives each process a GPU of its
own, and no variable is needed.

## :interrobang: FAQ: How can users get the loops at another redshift? <a name="redshift"></a>

Pass the linear spectrum of that redshift, or rescale the results at $`z = 0`$ with
the linear growth factor $`D(z)`$: one loop and quad grow as $`D^4`$, two loops as
$`D^6`$, the tree-level bispectrum and the counterterm shapes of `b_mmm` as $`D^4`$
(two factors $`P_\mathrm{lin}`$), and the one-loop bispectrum as $`D^6`$.
The main example rescales, so it calls the package once for all redshifts.

Two approximations enter here. First, the kernels $`F_n`$ are those of a universe of
matter alone; with a cosmological constant they are a good approximation, whether
or not one rescales. Second, with these kernels a loop term computed from
$`P_\mathrm{lin}(k, z)`$ equals $`D(z)^4`$ or $`D(z)^6`$ times the term from
$`P_\mathrm{lin}(k, 0)`$ when the growth does not depend on $`k`$. Massive neutrinos
make it depend on $`k`$ a little, so the rescaling is then an approximation as
well.

# Appendices about the calculation <a name="appendix_calculation"></a>

## :interrobang: FAQ: How does the code use vectors and 32-bit numbers? <a name="vectors"></a>

**Vectors.** The processor computes four samples at once in a vector of four
64-bit numbers, with SIMD instructions ("single instruction, multiple data":
one instruction for several numbers). Each position of a vector is a lane. In
the kernels, each lane holds one sample; in the sums over the wavenumbers,
each lane holds one wavenumber of the bucket
([Vectors of four and eight numbers](source/README.md#vectors)).

**32-bit numbers.** A vector holds eight 32-bit numbers, so the two-loop
kernels cost about half as much in 32 bits. But 32 bits keep only about 7
digits, and the kernels subtract large numbers that almost cancel. So the code
sends a sample to 64 bits when one of its momenta is very short or very long
compared with $`k`$, or when a sum of its momenta nearly cancels. The other
samples go to 32 bits. At every 64th point of the lattice, these samples are
computed in both precisions, and 64 times the difference of their two values
corrects the average of the 32-bit samples. The sum then has the average of
the 64-bit sum, and only its error grows a little
([The mixed 32-bit and 64-bit calculation](source/README.md#mixed)).
Table 4 shows where each device mixes the precisions.

**The GPU.** On the GPU, thousands of threads run at the same time, and each
adds 4 or 16 samples of a round
([source/cuda/README.md](source/cuda/README.md)).

## :interrobang: FAQ: What are the known limits? <a name="limits"></a>

- **The table.** The linear spectrum must have equal steps in $`\ln k`$, within
  0.1% of a step, and finite numbers. The code refuses another table: interpolate
  it first, and replace $`P = 0`$ by a small number. It also refuses a table whose
  first or last straight line climbs above $`\ln P = 50`$ at a momentum that the
  calculation reads: give more rows at that end.
- **No errors, one warning.** The functions return the values, not their errors.
  An integral that does not reach the requested error before the largest number of
  samples returns the value it has, and one line on the standard error stream
  counts such integrals of the call. Triangles with one very short side need the
  most samples.
- **Spectra without a turnover.** At two loops, the error estimate can be too small
  if $`P_\mathrm{lin}`$ does not fall towards $`k = 0`$, such as a power law
  $`k^n`$ with $`n \le 0`$: a few samples at small loop momenta then carry most of
  the scatter. The spectrum of cold dark matter falls as $`k`$ there.
- **`n_calls`.** It is not a number of samples. It sets the cap of the samples of
  each integral, summed over the 16 replicates: $`64\,n_\mathrm{calls}`$ for one
  loop, quad and the bispectrum, $`32\,n_\mathrm{calls}`$ for two loops, but at
  least 16,777,216, 33,554,432 and 1,048,576. Below 262,144 at one loop, 524,288
  for the bispectrum and 32,768 at two loops, `n_calls` therefore has no effect
  ([source/README.md](source/README.md#n_calls)). The default 100,000 of one
  loop, quad and the bispectrum lies below these limits; the default
  20,000,000 of two loops gives 640 million samples.
- **NumPy.** The package is built for NumPy 1. A later `pip install` of another
  package that upgrades NumPy to version 2 breaks it: install `cudeft` again, or
  keep NumPy below 2.
- **GPU digits.** The GPU adds its samples in an order that changes from run to run.
  Its results change too: by more than rounding, because the sums also move the
  importance grid, but by much less than the requested error.
- **Processes.** After a first call, do not copy the Python process with `fork`,
  the default of `multiprocessing` on Linux. The threads of OpenMP do not survive
  the copy, and the next call in the copy can wait forever, after a call on the
  processor or on the GPU. After a call on the GPU, or after `has_gpu()`, the copy
  cannot use the GPU either. Use `multiprocessing.set_start_method("spawn")`, or
  start the processes before the first call.
- **Very large cutoffs.** At a loop momentum $`q \gg k`$, a kernel is a small
  difference of large numbers, and a 64-bit number keeps fewer of its digits as
  $`q/k`$ grows. Above a limit of $`\Lambda/k`$ the samples scatter, and the call
  warns that it did not reach the requested error. The main example has
  $`\Lambda/k \le 2000`$, far below the limits:
  - two loops: about $`10^5`$;
  - one loop: a limit that depends on how fast $`P_\mathrm{lin}`$ falls at large
    $`k`$. It is about $`10^6`$ for $`P_\mathrm{lin} \propto k^{-1}`$, $`10^8`$ for
    $`k^{-2}`$ and $`10^9`$ for cold dark matter.

  Above about $`\Lambda/k = 10^{15}`$, the results can be wrong by any factor
  without a warning.
- **Stopping a call.** Ctrl-C takes effect when the running call of `cudeft` ends.
- **Processors.** On x86 processors, the build uses the AVX2 instructions
  (`-march=x86-64-v3`), so the package runs only on processors that have them.

# Appendices about the repository <a name="appendix_repository"></a>

## :interrobang: FAQ: What do the folders of the repository contain? <a name="folders"></a>

**Table 9.** The folders and the build files.

| Folder or file | Content |
| --- | --- |
| `python/cudeft/` | the Python package and optional Cobaya theory blocks ([theory/](python/cudeft/theory/README.md)) |
| [python/examples/](python/examples/README.md) | the main example, its CAMB helper, and the Roman cosmic-shear two-loop EFT PCA example ([roman_eft/](python/examples/roman_eft/README.md)) |
| [source/](source/README.md) | the C code, its GPU version ([cuda/](source/cuda/README.md)) and the C++ connection to Python |
| `python/cmake/` | how the build finds the libraries |
| [tests/](tests/README.md) | the tests; `tests/data/` holds the values that they compare with, and `tests/settings/` the choice of the default accuracy |
| `pyproject.toml`, `CMakeLists.txt` | the instructions of the build for pip and for CMake |
