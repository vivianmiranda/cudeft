# cudeft: loop integrals of the matter power spectrum and bispectrum

`cudeft` is a Python package for the loop integrals of the matter power
spectrum and of the matter bispectrum in perturbation theory, the integrals
that the effective field theory of large-scale structure needs. From a table of
the linear matter power spectrum, it computes the power spectrum at one and two
loops, and the bispectrum at tree level and at one loop, with the shapes of
their counterterms.

The integrals run in compiled C code, on all cores of the processor or on an
NVIDIA GPU.

This page shows how to install the package, run the main example, call its two
functions and choose their accuracy. The other pages explain the rest:

- [source/README.md](source/README.md): the method, with its equations;
- [source/cuda/README.md](source/cuda/README.md): the code for the GPU;
- [tests/README.md](tests/README.md): the tests;
- [python/examples/README.md](python/examples/README.md): the main example,
  step by step;
- [python/cudeft/theory/README.md](python/cudeft/theory/README.md): the
  optional theory blocks `cudeft_pk` and `cudeft_bispectrum`, which connect
  `cudeft` to Cobaya, a Python framework that samples cosmological parameters;
- [python/examples/roman_eft/README.md](python/examples/roman_eft/README.md):
  a forecast, the expected precision of a future survey, for the cosmic-shear
  survey of the Roman Space Telescope with the two-loop power spectrum.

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

The density contrast of matter is $`\delta = \rho/\bar\rho - 1`$, with
$`\rho`$ the density and $`\bar\rho`$ its mean. On large scales $`\delta`$ is
small, and perturbation theory writes it as a series in the linear density
contrast. The power spectrum $`P(k)`$, the variance of the Fourier modes of
$`\delta`$ with the wavenumber $`k`$, then becomes a series in the linear power
spectrum $`P_\mathrm{lin}`$:

```math
P_{mm}(k) = P_\mathrm{lin}(k) + P_{\text{1-loop}}(k) + P_{\text{2-loop}}(k) + \text{counterterms} .
\qquad (1)
```

The subscript $`mm`$ says that both fields of the spectrum are the matter.

**Loops.** Each loop term is an integral over a momentum that the external
wavenumber does not fix: one such loop momentum at one loop, two at two loops.
The integrand is a product of linear spectra at the momenta and of kernels,
the fractions of polynomials in the momenta that give each order of
$`\delta`$.

**Counterterms.** The loop integrals reach momenta where perturbation theory
fails. The effective field theory of large-scale structure (EFT;
[arXiv:1206.2926](https://arxiv.org/abs/1206.2926), "The Effective Field
Theory of Cosmological Large Scale Structures") stops the loop momenta at a
cutoff $`\Lambda`$. The loop terms then depend on $`\Lambda`$.

The EFT adds counterterms, shapes in $`k`$ whose free coefficients absorb this
dependence, and which an analysis fits to data.

**The bispectrum** $`B(k_1, k_2, k_3)`$ is the three-point function of
$`\delta`$ in Fourier space. Its three wavevectors close a triangle,
$`\mathbf{k}_1 + \mathbf{k}_2 + \mathbf{k}_3 = 0`$. It is a series of the same
kind; `cudeft` computes it up to one loop.

The package has two functions that compute:

- `cudeft.p_mm` computes the power spectrum terms: one loop (`"1"`), two loops
  (`"2"`), and the term `"quad"`, which, times $`k^2`$ and a free coefficient,
  is a counterterm of two loops;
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

We assume that conda and git are installed, conda for example from
[Miniforge](https://github.com/conda-forge/miniforge).

**Step :one:** Download the repository with git, and go to its root, the
folder with the file `pyproject.toml`. The other steps run in this folder.

```bash
git clone https://github.com/vivianmiranda/cudeft.git
cd cudeft
```

**Step :two:** Create a conda environment with Python, the compilers,
Armadillo, spdlog and git, from the channel conda-forge. Choose the command of
your system.

- Linux

  ```bash
  conda create --name cudeft --channel conda-forge --override-channels python=3.11 c-compiler cxx-compiler armadillo spdlog git
  ```

- macOS. The compiler of conda-forge needs the OpenMP library `llvm-openmp`,
  which runs the calculation on several cores
  ([FAQ: What does the installation need?](#needs)).

  ```bash
  conda create --name cudeft --channel conda-forge --override-channels python=3.11 c-compiler cxx-compiler llvm-openmp armadillo spdlog git
  ```

**Step :three:** Activate the environment. In a new terminal, this step alone
makes the package available again.

```bash
conda activate cudeft
```

**Step :four:** Build and install the package. The dot names the current
folder, where pip reads `pyproject.toml`. The extra `examples` adds CAMB,
matplotlib and SciPy, the packages of the examples. CAMB is the program that
computes the linear power spectrum from the cosmological parameters. The quotes
keep the shell from reading the brackets. Choose one of the two commands.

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

The build prints little. Its last line starts with `Successfully installed`.
Every later `pip install` of this folder builds the package again: on a
computer with a GPU, put `CUDEFT_GPU=ON` in front of it each time, or the new
build has no GPU code.

# Checking the installation <a name="check"></a>

The steps below assume the active environment of the
[Installation](#install), in a terminal at the root of this repository.

**Step :one:** Import the package and print its version and whether it can use
a GPU.

```bash
python -c "import cudeft; print(cudeft.__version__, cudeft.has_gpu())"
```

It prints `0.2.0 False`. With `CUDEFT_GPU=ON` and a GPU in the computer, the
second value is `True`.

**Step :two:** Install pytest alone, with the bounds of the extra `test` of
`pyproject.toml`. The command `pip install ".[test]"` would build the package
again ([Installation](#install)).

```bash
python -m pip install "pytest>=8,<10"
```

**Step :three:** Run the tests.

```bash
python -m pytest tests
```

The last line counts the tests that passed and those that pytest skipped. No
test may fail. pytest skips the tests that this installation cannot run, and
the option `-rs` prints the reason of each:

- the five GPU tests, without a GPU or without the GPU code;
- the six tests of the Cobaya theory blocks, without Cobaya (and the one
  CosmoLike 3PCF handoff test, without `cosmolike_core`). The command
  `python -m pip install "cobaya>=3.5,<4"` installs Cobaya alone, with the
  bounds of the extra `theory`; SciPy and CAMB come with the extra `examples`
  ([tests/README.md](tests/README.md), section
  [Running the tests](tests/README.md#running));
- on a Mac, the two cases of the test of threads bound to cores.

The tests compare the one-loop results with a direct quadrature of the textbook
formulas, the tree-level bispectrum with its formula, and every term with
reference values computed at high accuracy (`tests/data/reference.txt`). They
also check that the digits do not depend on the number of threads, and that a
fixed set of samples gives the values saved in `tests/data/fixed_samples.txt`.

Three more files test the theory blocks and the helpers of the Roman example.
[tests/README.md](tests/README.md) explains every test, how to run one of them,
and what a failure means.

# Running the main example: the matter power spectrum at two loops <a name="main_example"></a>

The likelihood code of a galaxy survey, the program that compares a model with
the data, often needs the nonlinear matter power spectrum at a few redshifts,
on a grid of wavenumbers that a spline, a smooth curve made of polynomial
pieces, then interpolates. The program
[python/examples/matter_power.py](python/examples/matter_power.py) computes the
loops on such a grid, for one linear spectrum from CAMB (Table 1).

Wavenumbers are in h/Mpc, with $`h = H_0/(100\ \mathrm{km/s/Mpc})`$. The program
computes the loops once, at the redshift $`z = 0`$, and rescales them with the
linear growth factor $`D(z)`$, defined by
$`P_\mathrm{lin}(k, z) = D(z)^2 P_\mathrm{lin}(k, 0)`$
([FAQ: How can users get the loops at another redshift?](#redshift)).

**Table 1.** What `matter_power.py` computes.

| Setting | Value |
| --- | --- |
| terms | `"1"`, `"quad"` and `"2"` of `p_mm`, at z = 0 |
| wavenumbers | 31, 15 per decade from 0.005 to 0.5 h/Mpc |
| redshifts | 0, 0.5, 1 and 2, by the growth factor: D(z)⁴ for one loop and quad, D(z)⁶ for two loops |
| cutoff Λ | 10 h/Mpc |
| accuracy | the defaults of `p_mm`, chosen for a Markov chain Monte Carlo (MCMC) of LSST Y1 (see the text below the table) |
| linear spectrum | CAMB (`matter_spectra` of `camb_spectrum.py`), flat ΛCDM (cold dark matter and a cosmological constant): Ωm = 0.3, Ωb = 0.048, H0 = 67 km/s/Mpc, ns = 0.97, 10⁹ As = 2.1, one massive neutrino of 0.06 eV; 1200 rows evenly spaced in ln k from 10⁻⁴ to 10 h/Mpc; above 10 h/Mpc the example accepts the power law of the last row |

**The accuracy of the example.** The defaults keep the error of $`P(k)`$ below
0.1% at the 100 cosmologies of the 95% region of the test
([How the default accuracy was chosen](#default_accuracy)). The cosmology of
this example lies outside that region.

The center of the region has $`\Omega_\mathrm{b} = 0.0442 \pm 0.0017`$ and
$`H_0 = 70.7 \pm 1.3`$ km/s/Mpc, as `mcmc_settings.py` prints, so the example
lies 2.3 and 2.8 standard deviations away in these two parameters. The correlations of the parameters put the point
far outside the region ([The cosmologies](#test_cosmologies)).

The example lies inside the ranges from which the test draws its 25 broad
cosmologies: $`10^9 A_\mathrm{s}`$ from 1 to 3.5, $`n_\mathrm{s}`$ from 0.89 to
1.04, $`H_0`$ from 55 to 85 km/s/Mpc and $`\Omega_\mathrm{m}`$ from 0.2 to 0.475;
its $`\Omega_\mathrm{b} h^2 = 0.0215`$ lies 1.2 standard deviations from the
prior of big-bang nucleosynthesis. At the broad cosmologies, the largest error
of the defaults is 0.195%.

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
`matter_power.png`.

The three terms take 0.13 seconds on an NVIDIA H200 NVL,
and 0.7 seconds with 64 threads on the processors of the same computer, two
Intel Xeon Platinum 8592+ ([The times](#times)). CAMB, which runs first, takes
another 0.3 seconds there.

**Step :three:** Read a table in Python. Its columns are $`k`$, the linear
spectrum, the three terms at that redshift, and three ratios to the linear
spectrum: one loop, two loops, and the nonlinear spectrum of HMCode2020 from
CAMB, for comparison.

HMCode2020 ([arXiv:2009.01858](https://arxiv.org/abs/2009.01858), "HMcode-2020: Improved
modelling of non-linear cosmological power spectra with baryonic feedback") is
a model of the nonlinear spectrum that was adjusted to simulations.

```python
import numpy as np

table = np.loadtxt("matter_boost_tables/matter_boost_z0p5.dat")
k, P_lin, P_1loop, P_quad, P_2loop = table[:, :5].T
boost_2loop = table[:, 6]   # (P_lin + P_1loop + P_2loop)/P_lin at z = 0.5
```

The ratios contain no counterterm. A fit adds them, for example
$`c\,k^2 P_\mathrm{lin}`$ with a free coefficient $`c`$, and a coefficient
times $`k^2`$ times `P_quad`, with coefficients from simulations or data. The
column `P_quad` holds the term `"quad"` of `p_mm`, which is
$`2 P_\text{quad}`$ in the notation of source/README.md, equation (7).

[python/examples/README.md](python/examples/README.md) explains the program
step by step.

# The functions p_mm and b_mmm <a name="functions"></a>

## The arguments <a name="arguments"></a>

Table 2 lists every argument in the order of the function. A call can give the
arguments in this order without their names, as the short call of
[The terms and the results](#results) does. `help(cudeft.p_mm)` and
`help(cudeft.b_mmm)` print the full explanations, with every error that the
functions raise.

**Table 2.** The arguments of `cudeft.p_mm` and `cudeft.b_mmm`. Wavenumbers are
in h/Mpc and spectra in (Mpc/h)³. Any other unit of length L works as well,
with wavenumbers in 1/L and spectra in L³; the smallest loop momentum, 10⁻⁴, is
then in 1/L too.

| Argument | Default | Meaning |
| --- | --- | --- |
| `logk_eval` | none | `p_mm` only: ln k of the results, in any order |
| `logk1_eval`, `logk2_eval`, `k2_theta_eval` | none | `b_mmm` only: the triangles, as ln k₁, ln k₂ and the angle between the vectors k₁ and k₂ in radians, not the inner angle of the triangle (an equilateral triangle has 2π/3); k₃ = −k₁ − k₂ |
| `log_plin` | none | ln P_lin of the linear spectrum, one value for each row |
| `log_klin` | none | ln k of the rows, increasing in equal steps |
| `lambda_` | `10.0` | the cutoff Λ: the largest loop momentum, above 10⁻⁴ h/Mpc |
| `term` | `"2"` for `p_mm`, `"1"` for `b_mmm` | the term (Table 3) |
| `epsrel` | `1e-3` for `p_mm`, `5e-4` for `b_mmm` | the requested relative error |
| `epsabs` | `5e-4` | the requested absolute error |
| `epsabs_scale` | `True` | `True`: `epsabs` is in units of P_lin(k) for `p_mm`, and of the absolute value of B_tree for `b_mmm` ([Accuracy, threads and the GPU](#accuracy)) |
| `n_calls` | `p_mm`: `None`, which is 20,000,000 for `"2"` and 100,000 for `"1"` and `"quad"`; `b_mmm`: `100000` | sets the largest number of samples of each integral: 64 or 32 times `n_calls`, but at least a fixed number ([FAQ: What are the known limits?](#limits)); a number is used as given |
| `device` | `"auto"` | `"auto"`, `"cpu"` or `"gpu"` ([Accuracy, threads and the GPU](#accuracy)) |

Every array is copied, so the arrays of the caller never change.

The table of the linear spectrum should cover every momentum that the integrals
read. These are the loop momenta from $`10^{-4}`$ h/Mpc to $`\Lambda`$, and the
open momenta: the arguments of a linear spectrum that are not loop momenta,
such as $`\mathbf{k} - \mathbf{q}`$.

The longest open momentum is $`k + \Lambda`$
at one loop and $`k + 2\Lambda`$ at two loops, and for `b_mmm` the longest side of
a triangle plus $`\Lambda`$. Outside its rows, the code continues the first and
the last straight line of $`\ln P`$ against $`\ln k`$, a power law.

## The terms and the results <a name="results"></a>

**Table 3.** The terms. Each result is a NumPy array with one number per
wavenumber or triangle. Its unit is that of P_lin, (Mpc/h)³, for `p_mm`; that of
P_lin², (Mpc/h)⁶, for the terms `"0"` and `"1"` of `b_mmm`; and (Mpc/h)⁴ for the
shapes `"soundspeed"` and `"quad1"` to `"quad3"`, which carry two more powers of
k. The digits of a name are the orders of its kernels: P13 pairs the linear
order with F₃. P_i is P_lin(k_i).

| Function | `term` | Result | Variables of the integral |
| --- | --- | --- | --- |
| `p_mm` | `"1"` | one loop, P22 + P13 | 2 |
| `p_mm` | `"quad"` | 2 ∫ F₂ P P: P22 with one kernel F₂ replaced by 1 | 2 |
| `p_mm` | `"2"` | two loops, P15 + P24 + P33a + P33b | 5 |
| `b_mmm` | `"0"` | tree level, 2 F₂(k₁, k₂) P₁ P₂ + 2 permutations | none |
| `b_mmm` | `"1"` | one loop, B222 + B321a + B321b + B411 | 3 |
| `b_mmm` | `"soundspeed"`, `"quad1"`, `"quad2"`, `"quad3"` | shapes of the counterterms | none |

The loop terms are computed at the redshift of the input spectrum. The term
`"quad"` and the shapes `"soundspeed"` and `"quad1"` to `"quad3"` come without
their coefficients, which a fit determines. The term `"quad"` also comes
without its factor $`k^2`$: the counterterm is a coefficient times $`k^2`$
times the term (equation (7) of [source/README.md](source/README.md#one_loop)).
The shapes of `b_mmm` contain their powers of $`k`$.

The sections [The power spectrum at one loop](source/README.md#one_loop),
[The power spectrum at two loops](source/README.md#two_loops) and
[The bispectrum](source/README.md#bispectrum) of source/README.md give every
formula.

A short call, with a linear spectrum from CAMB, in the folder
`python/examples`:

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
samples grows in rounds: a round adds samples, and then the code checks the
errors. The rounds continue until the error $`\sigma`$ of every integral $`I`$ is
below the larger of two limits,

```math
\sigma \le \max\left( \epsilon_\mathrm{rel}\, \lvert I \rvert ,\; \epsilon_\mathrm{abs} \right) ,
\qquad (2)
```

or until the number of samples reaches its cap. `epsrel` sets
$`\epsilon_\mathrm{rel}`$. With `epsabs_scale=True`, $`\epsilon_\mathrm{abs}`$ is
`epsabs` times $`P_\mathrm{lin}(k)`$ for `p_mm`, or times $`|B_\text{tree}|`$ for
`b_mmm`, with $`B_\text{tree}`$ the tree-level bispectrum of the triangle. With
`epsabs_scale=False` it is `epsabs` itself.

**Why an absolute limit.** Where an integral crosses zero, a small relative
error is out of reach, and the absolute limit decides. For the spectrum of the
main example at $`z = 0`$, the two-loop term crosses zero near 0.5 h/Mpc.

**Where the error comes from.** The samples are the points of a lattice, a
fixed pattern that fills the space of the loop momenta evenly. A replicate is a
copy of this lattice, moved by its own shift. The 16 replicates give 16
independent estimates of each integral, and $`\sigma`$ comes from their scatter
([Samples from a lattice](#lattice_samples)). The shifts come from fixed seeds,
so a call on the processor gives the same bits every time.

**The cost.** A smaller error costs more samples: half the error needs about two
to four times as many, because the error falls about as fast as
$`1/\sqrt{N}`$ with the number $`N`$ of samples, or faster. The function does not
return the error. A request that needs more samples than the cap that
`n_calls` sets stops at the cap and writes one warning line on the standard
error stream ([FAQ: What are the known limits?](#limits)).

**Threads.** On the processor, the calculation runs on threads, paths through
the program that run at the same time on different cores, and OpenMP starts
them ([FAQ: What does the installation need?](#needs)). By default, OpenMP starts
one thread for each hardware thread. With hyperthreading, a core has two
hardware threads, which share its arithmetic units, so the default puts two
threads on each core.

Use one thread for each core instead: set `OMP_NUM_THREADS` to the number of
cores, before Python starts. The results have the same digits for any number
of threads.

**Threads on fixed cores.** This is optional. OpenMP can bind each thread to a
core of its own. Set both variables together: `OMP_PLACES=cores` and
`OMP_PROC_BIND=close`. Without `OMP_PLACES=cores`, the second variable can put
two threads on one core. On Linux, binding also works in a program that runs
CAMB, whichever package Python imports first
([FAQ: How does cudeft share the cores with CAMB?](#bound_threads)).

**Step :one:** Find the number of cores. Choose the command of your system.

- Linux: multiply the lines `Core(s) per socket` and `Socket(s)`.

  ```bash
  lscpu | grep -E "Core\(s\) per socket|Socket\(s\)"
  ```

- macOS:

  ```bash
  sysctl -n hw.physicalcpu
  ```

**Step :two:** Use one thread for each core in this terminal, before you
start Python, here for a processor with 64 cores.

```bash
export OMP_NUM_THREADS=64
```

**The GPU.** `device="gpu"` needs an installation with GPU code
([Installation](#install)) and a GPU that CUDA can see: `cudeft.has_gpu()` then
returns `True`. With `device="auto"`, the package uses the GPU whenever it can.
The tree level and the counterterm shapes of `b_mmm` have no integral and
always run on the processor.

**The arithmetic.** A 32-bit number has about 7 significant digits, and a
64-bit number about 16. The kernels subtract large numbers that almost cancel,
so at some samples 32 bits leave no correct digit.

**Why mix.** A SIMD instruction computes a vector, a short row of numbers, at
once ([FAQ: How does the code use vectors and 32-bit numbers?](#vectors)). A
vector of the processor holds eight 32-bit numbers but only four
64-bit numbers. An RTX 3090 does 64 times more 32-bit than 64-bit operations in
the same time: its chip GA102 computes 64-bit numbers at 1/64 of the rate of
32-bit numbers (NVIDIA Ampere GA102 GPU Architecture whitepaper).

**How.** The package therefore mixes the two (Table 4). In a mixed sum, a
sample that needs 64 bits gets 64 bits, and the others get 32 bits. At every
64th point of the lattice, the 32-bit samples are also computed in 64 bits,
which corrects the average of the 32-bit samples
([FAQ: How does the code use vectors and 32-bit numbers?](#vectors)).

**Table 4.** The arithmetic of each device. Λ is the cutoff and k_max the
largest wavenumber of a bucket, a group of up to 64 wavenumbers that share
their samples ([One set of samples for every wavenumber of a bucket](#shared_samples)).
A GPU is slow in 64 bits if CUDA reports that it does 8 or more 32-bit
operations in the time of one 64-bit operation.

| `device` | One loop, quad | Two loops | One-loop bispectrum |
| --- | --- | --- | --- |
| `"cpu"` | 64 bits | mixed if Λ/k_max ≤ 250, else 64 bits | 64 bits |
| `"gpu"`, fast in 64 bits, such as the NVIDIA A100, H100 and H200 | 64 bits | 64 bits | 64 bits |
| `"gpu"`, slow in 64 bits, such as the NVIDIA RTX cards | 64 bits | mixed if Λ/k_max ≤ 250, else 64 bits | mixed |

The first rounds of an integral adapt the importance grid, which puts more
samples where the integrand is large
([Samples from a lattice](#lattice_samples)). These rounds always use 64 bits.

On a GPU that is slow in 64 bits, a bucket of two loops also returns to 64 bits
when more than 55% of the samples of its first main round go to 64 bits: the
hard samples and the correction points.
[source/cuda/README.md](source/cuda/README.md) explains the GPU code.

# How the default accuracy was chosen <a name="default_accuracy"></a>

A Markov chain Monte Carlo (MCMC) is a sampler that draws cosmological
parameters, here called cosmologies, with a frequency proportional to their
posterior probability. The posterior is the probability of the parameters given
the data: by Bayes' theorem, the likelihood of the data times the prior
probability of the parameters, normalized.

A chain computes the loops at thousands of cosmologies. A setting that is
accurate at one of them can fail at another, because the zero of the two-loop
term moves. The defaults of `cudeft` are therefore tested in the whole region
that such a chain explores. The program
[tests/settings/mcmc_settings.py](tests/settings/mcmc_settings.py) runs the
test and makes the choice.

**The result.** With the defaults, the error of $`P(k)`$ and of the bispectrum
is below 0.1% at each of 100 cosmologies, and no integral stops at the largest
number of samples:

- `p_mm`: `epsrel=1e-3`, `epsabs=5e-4`, and `n_calls=20000000` for two loops;
- `b_mmm`: `epsrel=5e-4`, `epsabs=5e-4`, `n_calls=100000`.

The settings of CAMB in the examples, `AccuracyBoost=1.5` and
`k_per_logint=50`, pass the same limit at 10 of these cosmologies.

## The cosmologies <a name="test_cosmologies"></a>

The cosmologies have five parameters: the amplitude $`A_\mathrm{s}`$ and the
tilt $`n_\mathrm{s}`$ of the primordial spectrum, the Hubble constant $`H_0`$,
and the densities $`\Omega_\mathrm{b}`$ of the baryons and $`\Omega_\mathrm{m}`$ of
all matter, in units of the critical density.

The test uses a Gaussian posterior of these five parameters. Its 95% region is the ellipsoid around the
center that holds 95% of the probability. The posterior is the product of
three parts:

- **LSST Y1.** A forecast for the first year of the Legacy Survey of Space and
  Time (LSST) of the Rubin Observatory, from its 3×2pt data: the two-point
  functions of cosmic shear, of galaxy-galaxy lensing and of galaxy
  clustering ([fisher_lsst_y1.txt](tests/settings/fisher_lsst_y1.txt)).
- **Planck 2018.** Priors on $`A_\mathrm{s}`$ and $`n_\mathrm{s}`$ whose standard
  deviations are 5 times those of Planck
  ([arXiv:1807.06209](https://arxiv.org/abs/1807.06209), "Planck 2018 results.
  VI. Cosmological parameters").
- **Big-bang nucleosynthesis (BBN).** The prior
  $`\Omega_\mathrm{b} h^2 = 0.02218 \pm 0.00055`$
  ([arXiv:2401.15054](https://arxiv.org/abs/2401.15054), "The 2024 BBN baryon
  abundance update").

**The forecast of LSST Y1** is a Fisher matrix: the expected second derivatives
of $`-\ln`$ of the likelihood with respect to the parameters, whose inverse is
the covariance of a Gaussian posterior. Its model is flat $`\Lambda`$CDM with one
massive neutrino of 0.06 eV. Its 22 nuisance parameters, such as galaxy bias and
shear calibration, are marginalized: integrated out, which for a Gaussian keeps
the block of the five parameters in the covariance.

LSST Y1 alone constrains $`H_0`$ and $`\Omega_\mathrm{b}`$ only weakly: the
covariance of fisher_lsst_y1.txt gives them the standard deviations 6.4 km/s/Mpc
and 0.0055. The region of LSST Y1 alone therefore contains cosmologies that
other data exclude, and the priors remove them (Figure 1).

<img src="tests/settings/mcmc_region.png" width="700" alt="The 68% and 95% regions of LSST Y1 alone and with the priors of Planck and BBN, for every pair of the five parameters, with the 100 test cosmologies">

**Figure 1.** The region of the test. Gray areas: the 68% and 95% regions of
LSST Y1 alone. Blue lines: with the priors of Planck and BBN, 68% (solid) and
95% (dashed). Triangles: the 100 cosmologies, 25 inside the 68% region, 25
between the 68% and the 95% region, and 50 on the surface of the 95% region.
Some lie outside the dashed lines, because each line holds 95% of the
probability of two parameters, and the region 95% of all five.

**Broad cosmologies.** The test adds 25 broad cosmologies: $`A_\mathrm{s}`$,
$`n_\mathrm{s}`$, $`H_0`$ and $`\Omega_\mathrm{m}`$ uniform in the whole range of
the priors of the LSST Y1 analysis, $`\Omega_\mathrm{b} h^2`$ from the BBN prior,
and $`0.6 \le \sigma_8 \le 1`$. The symbol $`\sigma_8`$ is the standard deviation
of the linear density contrast in spheres of the radius 8 Mpc/h at $`z = 0`$.

The broad cosmologies show what happens far from the region, but they do not
choose the settings.

## The rule and the choice <a name="choice"></a>

**The candidates.** The program tests the candidates of each step in the fixed
order of its lists `CAMB_CANDIDATES`, `P_CANDIDATES` and `B_CANDIDATES`. Down
the list of CAMB, `k_per_logint` and then `AccuracyBoost` grow. Down that of
`p_mm`, `epsabs` never grows and `n_calls` never falls. That of `b_mmm` lowers
`epsabs` at `epsrel=1e-3`, and then `epsrel`.

The order is not one of cost: the fifth candidate of `b_mmm` takes less time
than the fourth ([candidates.txt](tests/settings/candidates.txt)).

**The error of a candidate.** The program compares each candidate with a
reference whose requested errors are at least 5 times smaller than those of the
chosen settings. The error of a candidate at one cosmology is

```math
e = \max_k \frac{\max\left( \lvert \Delta P_\text{1-loop} + \Delta P_\text{2-loop} \rvert ,\; \lvert \Delta\, \text{quad} \rvert \right)}{P_\text{HMCode2020}(k)} ,
\qquad (3)
```

where $`\Delta`$ is the candidate minus the reference, quad is the term `"quad"`
of `p_mm`, and $`k`$ runs over the 31 wavenumbers of the main example, from
0.005 to 0.5 h/Mpc, at $`z = 0`$. The term quad enters on its own, because a fit
gives it its own coefficient.

The scale is the nonlinear spectrum, because the loops with their counterterms
describe it; the sum of the loops alone can vanish.

**The rule.** The first candidate of the list that satisfies two conditions at
all 100 cosmologies becomes the default (`choose` of `mcmc_settings.py`):

- $`e`$ is below 0.1%;
- no integral stops at the largest number of samples.

The loops at a higher redshift are those at $`z = 0`$ times $`D(z)^4`$ or
$`D(z)^6`$, with $`D(z) < 1`$. They shrink faster than $`P(k)`$, so $`z = 0`$ is the
hardest case.

Near the zero of the two-loop term, some integrals of the reference stop at
their own largest number of samples, 1.3 billion: 32 times the `n_calls` of the
reference, 40,000,000. Their error there is above the error that the reference
requests, and `mcmc_settings.py` does not record by how much. Near the zero,
$`e`$ therefore contains an unknown part that comes from the reference itself.

**The candidates of `p_mm`** keep `epsrel=1e-3` and change `epsabs` and the
`n_calls` of two loops (Figure 2). The first three exceed 0.1%. The fourth stays
below it, but two cosmologies have an integral at the largest number of
samples. The fifth, with twice the `n_calls`, satisfies both conditions.

<img src="tests/settings/mcmc_choice.png" width="700" alt="The largest error of P(k) at each cosmology and the time of one cosmology for each candidate of epsabs and n_calls">

**Figure 2.** The candidates of `p_mm`. Top: the largest error $`e`$ at each
cosmology, triangles for the 95% region and circles for the broad cosmologies,
with the limit of 0.1% (dashed). The number above each candidate counts the
cosmologies of the 95% region where an integral stopped at the largest number
of samples.

Bottom: the time of the three terms for one cosmology of the 95% region on an
NVIDIA H200 NVL, median (square) and range (line). The gray band marks the
choice.

[candidates.txt](tests/settings/candidates.txt) holds the errors and the times of
every candidate, and [points.txt](tests/settings/points.txt) every cosmology with
its errors. Figure 3 shows the chosen settings at every cosmology. At other
wavenumbers, or at cosmologies far from the region, an integral can need more
samples than the default allows ([FAQ: What are the known limits?](#limits)).

<img src="tests/settings/mcmc_accuracy.png" width="900" alt="The largest error of P(k) with the default settings against Omega_m, and in the plane of Omega_m and A_s with the 68% and 95% contours">

**Figure 3.** The largest error $`e`$ with the default settings, also shown by
the color. Triangles: the 95% region; circles: the broad cosmologies. Left:
against $`\Omega_\mathrm{m}`$, with the limit of 0.1% (dashed). Right: in the
plane of $`\Omega_\mathrm{m}`$ and $`A_\mathrm{s}`$, with the 68% and 95%
contours of the posterior. At the broad cosmologies the error stays below 0.2%.

**CAMB.** The loops contain products of two and three linear spectra, so an
error of CAMB grows in them. The first condition of the rule chooses the
settings of CAMB, at 10 of the 100 cosmologies.

**The reference of CAMB.** Each candidate is compared with CAMB at
`AccuracyBoost=2` and `k_per_logint=100`. Both linear spectra go through
`p_mm` with the accuracy of the reference and the same lattice of samples, so
the difference of the loops contains little noise of the integration and shows
the error of CAMB. The linear spectrum is added to
$`\Delta P_\text{1-loop}`$ in equation (3), because CAMB changes it too.

`k_per_logint` is the number of wavenumbers per unit of $`\ln k`$ at which CAMB
computes the spectrum. `AccuracyBoost` raises the accuracy of CAMB, for
example the density of its time steps. With `k_per_logint` above 0, these
wavenumbers do not depend on it
([camb_spectrum.py](python/examples/camb_spectrum.py)).

With `AccuracyBoost=1.05` and `k_per_logint=10` the error reaches 1.5%, and
with 20 or 50 it is still 0.16% or 0.17%. `AccuracyBoost=1.5` with
`k_per_logint=50` then brings it to 0.03%
([candidates.txt](tests/settings/candidates.txt)).

**The bispectrum.** The rule is the same for the one-loop term of `b_mmm`, on
112 triangles: every pair $`k_1 \ge k_2`$ of seven sides from 0.01 to 0.3 h/Mpc,
each with four angles between $`\mathbf{k}_1`$ and $`\mathbf{k}_2`$, from almost
parallel (0.3 rad) to almost opposite (2.8 rad). The error is the largest
$`|\Delta B_\text{1-loop}|`$ in percent of $`|B_\text{tree} + B_\text{1-loop}|`$.

The four candidates of `b_mmm` with `epsrel=1e-3` exceed 0.1%, even with
`epsabs` down to `2e-4`. The fifth, `epsrel=5e-4` and `epsabs=5e-4` with
`n_calls=100000`, stays below it (0.099%) without a missed integral, and is the
default. This is why the default `epsrel` of `b_mmm` is half that of `p_mm`.

To repeat the test, use a computer with an NVIDIA GPU, an installation with GPU
code (`CUDEFT_GPU=ON`, [Installation](#install)), and a terminal at the root of
this repository. The test takes about 10 minutes on an NVIDIA H200 NVL (the
time of one run; the program does not print it).

**Step :one:** Go to the folder of the test.

```bash
cd tests/settings
```

**Step :two:** Run the test. It writes `candidates.txt` and `points.txt` into
this folder, in place of the files of the repository, and prints its choice
next to the defaults of the package. The option `--device cpu` runs it on the
processor.

```bash
python mcmc_settings.py
```

**Step :three:** Draw the three figures from the two files. This needs neither
CAMB nor a GPU.

```bash
python plot_mcmc_settings.py
```

# Speed <a name="speed"></a>

The main example asks for 93 integrals: three terms at 31 wavenumbers. They
take 0.13 seconds on an NVIDIA H200 NVL, 0.3 seconds on an NVIDIA RTX 3090,
and 0.7 seconds with 64 threads on two Intel Xeon Platinum 8592+ (Table 5).
None of the steps below changes the integrands. The speed has four reasons:

- the loop momenta are measured in units of $`k`$, so one set of samples serves
  a bucket of up to 64 wavenumbers;
- the kernels are evaluated once for each sample, and the lengths that they
  share are computed once;
- vectors of four or eight numbers, and 32-bit numbers where they keep enough
  digits ([FAQ: How does the code use vectors and 32-bit numbers?](#vectors));
- a lattice and an importance grid need fewer samples for the same error.

The sections below give each reason in short.
[source/README.md](source/README.md) explains each one in full, with the
equations.

## The times <a name="times"></a>

**Table 5.** The times of the main example, in seconds, with the default
accuracy, that of an MCMC: the three calls of `p_mm` that `matter_power.py`
times after its warm-up call. CAMB is not included. Each time is the median of
three runs of `matter_power.py`, five on the NVIDIA H200 NVL, on the RTX 3090
and with 24 threads, and of one run with one thread. On the processor, the
column Threads gives `OMP_NUM_THREADS`, the number of OpenMP threads.

| Device | Threads | `"1"` | `"quad"` | `"2"` | All three |
| --- | --- | --- | --- | --- | --- |
| NVIDIA H200 NVL | | 0.001 | 0.001 | 0.129 | 0.132 |
| NVIDIA RTX 3090 | | 0.006 | 0.005 | 0.302 | 0.314 |
| Intel Xeon Platinum 8592+ | 64 | 0.004 | 0.003 | 0.701 | 0.707 |
| Intel Xeon Platinum 8592+ | 24 | 0.005 | 0.004 | 1.363 | 1.373 |
| Intel Xeon Platinum 8592+ | 12 | 0.008 | 0.007 | 2.794 | 2.810 |
| Intel Xeon Platinum 8592+ | 8 | 0.010 | 0.009 | 3.841 | 3.860 |
| Intel Xeon Platinum 8592+ | 4 | 0.021 | 0.020 | 8.023 | 8.065 |
| Intel Xeon Platinum 8592+ | 1 | 0.060 | 0.059 | 29.477 | 29.596 |

**The computers.** The rows of the H200 NVL and of the Xeon come from one
computer, which ran nothing else: an NVIDIA H200 NVL and two Intel Xeon
Platinum 8592+, with 128 cores and 256 hardware threads in all. Every row has
fewer threads than the computer has cores, so each thread can have a core of
its own.

The RTX 3090 sits in another computer. Its GPU was idle, but other users kept
its processor busy (a load of about 15), which slows CAMB. The five two-loop
times of the RTX 3090 lie between 0.294 and 0.305 s.

Table 5 shows four things:

- The two-loop term takes 96% of the time or more: its kernels have five
  momenta, and its integral five variables.
- The time of two loops falls almost in proportion to the number of threads up
  to 24, which are 21.6 times faster than one; 64 threads are 42 times faster.
  A main round of two loops has 1,024 parts, 64 for each of the 16 replicates,
  which the threads share: 16 parts for each of 64 threads, so few threads wait
  at the end of a round ([How the bits stay reproducible](source/README.md#bits)).
  The measurements do not show why 64 threads give 42 times and not 64 times.
- The H200 NVL computes two loops in 64 bits only, 2.3 times faster than the
  RTX 3090 with its mixed sum, and 5.4 times faster than 64 threads on the Xeon
  processors.
- The terms `"1"` and `"quad"` take a few hundredths of a second or less.

To measure the times on another computer, use the active environment of the
[Installation](#install), in a terminal at the root of this repository, on a
computer that does nothing else.

**Step :one:** Go to the folder of the examples.

```bash
cd python/examples
```

**Step :two:** Set the number of OpenMP threads, at most one for each core,
here 64 ([Accuracy, threads and the GPU](#accuracy)). A smaller number measures
fewer threads.

```bash
export OMP_NUM_THREADS=64
```

**Step :three:** Run the main example once for each device. The second command
needs an installation with GPU code. `--no-plot` skips the figure. The program
prints the time of each term.

```bash
python matter_power.py --device cpu --no-plot
python matter_power.py --device gpu --no-plot
```

## Momenta in units of $`k`$ <a name="units_of_k"></a>

Write the loop momentum in units of the external wavenumber,
$`\mathbf{q} = k\,\mathbf{r}`$. A kernel $`F_n`$ keeps its value when all its
momenta are multiplied by the same number: each term of $`F_2`$, for example,
has as many momenta above the fraction line as below it. In units of $`k`$, the
kernels therefore depend on $`\mathbf{r}`$ and on its angle with $`\mathbf{k}`$,
but neither on $`k`$ nor on the cosmology.

The cosmology enters through the linear spectra alone, such as
$`P_\mathrm{lin}(k r)`$. The volume $`d^3q = k^3\, d^3r`$ puts a factor $`k^3`$
($`k^6`$ at two loops) in front of each integral, so the results have the units
of $`P_\mathrm{lin}`$. The section
[Momenta in units of k](source/README.md#units_of_k) of source/README.md writes
this out for $`P_{22}`$.

## One set of samples for every wavenumber of a bucket <a name="shared_samples"></a>

**Shared samples.** The code turns each integral into an average over samples:
points of the unit cube that it maps to the loop momenta in units of $`k`$,
each with its volume ([The variables of the samples](source/README.md#variables)).

Apart from the spectra and the factor $`k^3`$, the wavenumber enters only
through the range of $`r`$, from $`q_\mathrm{min}/k`$ to $`\Lambda/k`$, with
$`q_\mathrm{min} = 10^{-4}`$ h/Mpc. So the same samples serve every wavenumber
whose range they cover.

**Buckets.** The code sorts the wavenumbers of a call into buckets of up to 64
wavenumbers whose values differ by at most a factor 4. Each bucket gets one set
of samples, which covers the range of all its wavenumbers
([Buckets of wavenumbers](source/README.md#buckets)). The 31 wavenumbers of the
main example form four buckets, of 10, 10, 10 and 1 wavenumbers.

Because the wavenumbers of a bucket share their samples, their errors are
correlated: the results along $`k`$ scatter together, and a curve of them is
smoother than its errors suggest.

**What the buckets gain.** Table 6 compares one call for all wavenumbers with
one call for each wavenumber.

**Table 6.** The time of the two-loop term with 64 threads on the Intel Xeon
processors of Table 5, with the cutoff 10 h/Mpc and the default accuracy,
measured with a separate program outside the repository. "One call" is the
median of five calls; "one call for each wavenumber" is the sum of the separate
calls.

| Wavenumbers | Buckets | One call | One call for each wavenumber |
| --- | --- | --- | --- |
| 64, from 0.1 to 0.3 h/Mpc | 1 | 0.069 s | 0.464 s |
| 16, from 0.1 to 0.3 h/Mpc | 1 | 0.096 s | 0.125 s |
| 16, from 0.02 to 0.06 h/Mpc | 1 | 0.002 s | 0.023 s |
| the main example: 31, from 0.005 to 0.5 h/Mpc | 4 | 0.533 s | 0.423 s |

One call gains the most where the wavenumbers of a bucket need similar numbers
of samples: 0.069 s against 0.464 s in the first row, and 0.002 s against
0.023 s in the third. In one call, the 16 wavenumbers of the second row take
longer than the 64 of the first row in the same range. These measurements do
not show why.

The main example is slower in one call, because sharing gains little there and
costs more than it gains:

- **Little to gain.** Alone, each of the 20 wavenumbers of the first two
  buckets, up to 0.0924 h/Mpc, takes at most 0.004 s. The slowest wavenumber,
  $`k = 0.5`$ h/Mpc near the zero of the two-loop term, takes 0.158 s alone,
  and it is alone in its bucket, so it shares nothing.
- **A cost.** The third bucket holds the wavenumbers from 0.108 to 0.429 h/Mpc.
  Alone, the slowest of them take 0.081 s ($`k = 0.368`$ h/Mpc), 0.080 s
  (0.429 h/Mpc) and 0.041 s (0.315 h/Mpc). One importance grid serves the whole
  bucket ([Samples from a lattice](#lattice_samples)), and it fits each
  wavenumber less well than a grid of its own. So the bucket can need more
  samples than its slowest wavenumber needs alone.

The time of one call scatters from run to run. With 64 threads, the two-loop
term of the main example took 0.657 to 0.737 s in the three runs of Table 5,
and 0.529 to 0.738 s in the five calls of Table 6, so the two medians, 0.701 s
and 0.533 s, differ by this scatter. Even the fastest of the calls of Table 6
is slower than the 0.423 s of the separate calls.

## The kernels once for each sample <a name="kernels_once"></a>

At each sample, the code evaluates the kernels once and adds the sample to
every wavenumber of the bucket that is not finished yet. The work of one sample
is then about $`C_K + N_b\, C_P`$.

Here $`C_K`$ is the cost of the kernels,
$`N_b`$ the number of these wavenumbers, and $`C_P`$ the cost at one wavenumber:
a few reads of the table of the linear spectrum
([The linear spectrum as a table](source/README.md#table)), a test of the
range, a multiplication and an addition.

$`C_K`$ is much larger than $`C_P`$. In the assembly of GCC 15.3 with
`-O3 -march=x86-64-v3`, the two-loop kernels of one vector of four samples
(`fill_two_loops_v4d`) have about 1,700 arithmetic vector instructions, 20 of
them divisions or square roots. Without buckets, each wavenumber would pay
$`C_K + C_P`$ for each of its samples.

**Shared lengths.** At two loops the code builds the kernels from groups of
momenta, each with its squared length, the inverse of that, and its kernels.
Every group has one of thirteen total momenta. The code computes each squared
length and its inverse once for each sample, so the divisions, the slowest of
these operations, happen only there
([The kernels as groups of momenta](source/README.md#groups)).

## Samples from a lattice <a name="lattice_samples"></a>

**The lattice.** The samples are not random numbers. Point $`i`$ has the
coordinates $`u_d(i) = \mathrm{frac}(o_d + i\,\alpha_d)`$ on the axes $`d`$ of
the unit cube, where $`\mathrm{frac}`$ removes the integer part, $`\alpha_d`$
are fixed irrational steps and $`o_d`$ is a shift. The points follow a fixed
pattern, and the shift moves the whole pattern.

**An example.** In one dimension, with the step 0.618... and no shift, the
points are 0, 0.618, 0.236, 0.854, 0.472 and 0.090. Each falls into one of the
largest gaps that the points before it leave. Such points fill the cube more
evenly than random points, so for a smooth integrand the error falls faster
than the $`1/\sqrt{N}`$ of random points ([The lattice rule](source/README.md#lattice)).

**Replicates.** The code runs 16 copies of the lattice with different shifts,
the replicates. The shifts are pseudo-random numbers from fixed seeds, so every
call uses the same ones. The result is the mean of the 16 estimates, and its
error $`\sigma`$ is their standard deviation divided by $`\sqrt{16}`$, the error
of the mean ([Replicates and errors](source/README.md#errors)).

**The importance grid.** Importance sampling puts more samples where the
integrand is large and gives each of them a smaller weight, so the error falls
for the same number of samples.

The code uses the grid of the VEGAS algorithm ("A new algorithm for adaptive
multidimensional integration", J. Comput. Phys. 27, 192 (1978)). Each axis has
64 cells of adjustable width, and every cell receives the same number of lattice
points, so a narrow cell has many samples.
All wavenumbers of a bucket share one grid, which the first rounds adapt to all
of them ([The importance grid](source/README.md#grid)).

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
| internet access and git | pip downloads NumPy and the Python packages of the build, and the build downloads CARMA and SIMDe with git |

A few words of Table 7 need a definition:

- **OpenMP** is a standard of compiler directives (the lines `#pragma omp`) and a
  run-time library. The directives tell the compiler to divide a loop among
  threads, paths through the program that run at the same time on different
  cores; the library starts the threads and reads `OMP_NUM_THREADS` the first
  time it does so in a program.
- **SIMD** ("single instruction, multiple data") instructions compute several
  numbers with one instruction. SIMDe ("SIMD everywhere") writes them for every
  kind of processor.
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
`cmake --version` prints the CMake of the `PATH`: pip uses it if it is 3.20 or
later, and otherwise installs a recent one. The build then compiles for the GPU
of the computer that builds. On a computer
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
> packages of the virtual environment of Step :three:. If it ran, open a new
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

With `ROOTDIR` set, the build itself searches the active conda environment and
then `${ROOTDIR}/.local`
([python/cmake/FindCudeftDeps.cmake](python/cmake/FindCudeftDeps.cmake)). It finds OpenMP in the conda environment, and Armadillo, spdlog and CARMA in
`${ROOTDIR}/.local`, because the conda environment of Cocoa holds none of the
three. It finds SIMDe in `${ROOTDIR}/external_modules/code/simde`.

A **virtual environment** is a folder with its own Python packages. It uses the
Python of the conda environment, but pip installs only into the folder. The packages
of Cocoa therefore stay as they are. Deleting the folder removes the installation.

**Step :three:** Create a virtual environment in the folder `cudeft_venv` of your
home folder.

```bash
python -m venv "${HOME}/cudeft_venv"
```

**Step :four:** Activate it. In a new terminal, this step alone makes the package
available again.

```bash
source "${HOME}/cudeft_venv/bin/activate"
```

**Step :five:** Upgrade pip. A new virtual environment can contain an old pip.

```bash
python -m pip install --upgrade pip
```

**Step :six:** Build and install the package, with the packages of the
examples. For the GPU code, put `CUDEFT_GPU=ON` in front of the command.

```bash
python -m pip install ".[examples]"
```

The package uses the OpenMP library of the conda environment `cocoa`, so keep that
environment installed. To install `cudeft` directly into Cocoa's own
`${ROOTDIR}/.local` environment for running the Cobaya theory blocks inside
Cocoa, see
[Using the theory blocks in Cobaya and Cocoa](python/cudeft/theory/README.md#discovery)
in the theory README.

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
prints one line for each file that it compiles. On a computer with a GPU, put
`CUDEFT_GPU=ON` in front of the command, or the new build has no GPU code.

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
of Cocoa (`conda activate cocoa`), and run pip again, with `CUDEFT_GPU=ON` in
front for the GPU code.

## :interrobang: FAQ: Why are Armadillo or spdlog not found? <a name="libraries"></a>

A possible cause: no folder that CMake searches holds the library. CMake then
stops with a message that starts with `Could not find ARMADILLO_INCLUDE_DIR`
or with `Could not find a package configuration file provided by "spdlog"`.

CMake looks first in the active conda environment and in `${ROOTDIR}/.local`,
which the build adds to its own search list, and then in the folders of the
environment variable `CMAKE_PREFIX_PATH`
([python/cmake/FindCudeftDeps.cmake](python/cmake/FindCudeftDeps.cmake)).

With Cocoa, set `ROOTDIR` as in the appendix
[FAQ: How can users install cudeft with the libraries of Cocoa?](#install_cocoa).
For a library in another folder, add the folder that contains `include/armadillo`
or `lib/cmake/spdlog` to the environment variable; a copy in the conda
environment still comes first:

```bash
export CMAKE_PREFIX_PATH="/path/to/the/library:${CMAKE_PREFIX_PATH}"
```

## :interrobang: FAQ: Why are CARMA or SIMDe not found? <a name="headers"></a>

The build downloads the headers of CARMA and SIMDe with git if CMake does not
find them. Two causes stop it:

- The download failed, for example on a computer without internet access.
  CMake then stops with an error of the download that names `carma_headers` or
  `simde_headers`, the names of the downloads in
  `python/cmake/FindCudeftDeps.cmake`.
- The download is turned off with
  `-Ccmake.define.CUDEFT_ALLOW_FETCHCONTENT=OFF`, and the headers are not in a
  folder that CMake searches. CMake then stops with a message that starts with
  `The headers of CARMA (carma.h) or SIMDe (simde/x86/avx2.h) were not found`.

Run pip on a computer with internet access, or add the folders of the headers to
`CMAKE_PREFIX_PATH`: the folder whose `include/` contains `carma.h`, and the folder
whose `include/` contains `simde/`. In a download of CARMA, the main header is
called `carma`: copy `include/carma` to `include/carma.h` first, as the build
does (`python/cmake/FindCudeftDeps.cmake`).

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
that is not evenly spaced in $`\ln k`$, a cutoff of $`10^{-4}`$ h/Mpc or less,
`epsrel` and `epsabs` both zero, and `device="gpu"` in an installation without
GPU code. Python itself raises the `ValueError`, with the reason in its message,
for an unknown term, an argument that does not have exactly one axis, arrays of
unequal lengths, and a string as `epsabs_scale`.

## :interrobang: FAQ: How many threads does a calculation use? <a name="threads"></a>

On the processor, set `OMP_NUM_THREADS` to the number of cores before Python
starts ([Accuracy, threads and the GPU](#accuracy)). The results have the same
digits for any number of threads.

Several threads of a program may call `p_mm` and `b_mmm` at the same time: the
package keeps no state between calls, and a call lets other Python threads run
while it computes. A call from inside an OpenMP parallel region of the caller
runs on one thread.

Several programs on the same computer share its cores. Give each one a part of the
cores with `OMP_NUM_THREADS`, so that their threads do not compete for the same
cores. In a container or a job with a limit on its cores, set `OMP_NUM_THREADS` to
that limit: OpenMP may start one thread for each hardware thread of the
machine, and more threads than cores slow the calculation. This also slows
CAMB.

## :interrobang: FAQ: How does cudeft share the cores with CAMB? <a name="bound_threads"></a>

The pip package of CAMB brings its own copy of the OpenMP library, and `cudeft`
uses the copy of the system or of conda. With `OMP_PROC_BIND` or `OMP_PLACES`,
the copy that Python loads first binds the main thread to one core. The other
copy asks Linux which cores the main thread may use, and would find this core
only.

`cudeft` avoids this on Linux when Python imports it. It gives the main thread all
its cores while its compiled module loads, and then restores the thread as it was
(`_load_compiled_module` of `python/cudeft/__init__.py`). Both copies then know all
the cores, in either order of the imports.

Under MPI ([FAQ: How can each walker of an MCMC use its own GPU?](#mpi)), these
are the cores that the MPI launcher gives to the process. macOS does not bind
threads to cores, so there the import skips this step.

A CAMB that is compiled in the same conda environment as `cudeft`, as Cocoa's
own CAMB is, uses the same copy of the library. There is then one copy, and
nothing to share. The virtual environment of
[FAQ: How can users install cudeft with the libraries of Cocoa?](#install_cocoa)
gets the pip package of CAMB, so the paragraphs above apply there.

## :interrobang: FAQ: How can each walker of an MCMC use its own GPU? <a name="mpi"></a>

A sampler can run its walkers, the chains that it advances side by side, as MPI
processes. MPI (Message Passing Interface) is the standard that starts several
copies of a program, on one computer or on many, and lets them exchange data.
Each process computes on one GPU, the first one that CUDA shows to it. So give
every process a GPU of its own, with the environment variable
`CUDA_VISIBLE_DEVICES`.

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
or not one rescales.

Second, with these kernels a loop term computed from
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
sends a sample to 64 bits in three cases: one of its momenta is very short or
very long compared with $`k`$, its two loop momenta differ by more than a factor
100, or a sum of its momenta nearly cancels. The other samples go to 32 bits.

**The correction.** At every 64th point of the lattice, the 32-bit samples are
computed in both precisions, and 64 times the difference of their two values
corrects the average of the 32-bit samples. The sum then has the average of the
64-bit sum, and only its error grows a little
([The mixed 32-bit and 64-bit calculation](source/README.md#mixed)). Table 4
shows where each device mixes the precisions.

**The GPU.** On the GPU, thousands of threads run at the same time, and each
adds 4 or 16 samples of a round
([source/cuda/README.md](source/cuda/README.md)).

## :interrobang: FAQ: What are the known limits? <a name="limits"></a>

- **The table.** The linear spectrum must have equal steps in $`\ln k`$, within
  0.1% of a step, and finite numbers. The code refuses another table: interpolate
  it first, and replace $`P = 0`$ by a small number. It also refuses a table whose
  first or last straight line climbs above $`\ln P = 50`$ at a momentum that the
  calculation reads: give more rows at that end.

  On the processor, the code copies the table onto finer rows, and it refuses a
  table so steep or so fine that the copy needs more than 4 million rows.
- **No errors, one warning.** The functions return the values, not their errors.
  An integral that does not reach the requested error before the largest number of
  samples returns the value it has, and one line on the standard error stream
  counts such integrals of the call.
- **Spectra without a turnover.** At two loops, the error estimate can be too small
  if $`P_\mathrm{lin}`$ does not fall towards $`k = 0`$, such as a power law
  $`k^n`$ with $`n \le 0`$: a few samples at small loop momenta then carry most of
  the scatter. The spectrum of cold dark matter falls about as $`k`$ there.
- **`n_calls`.** It is not a number of samples. It sets the cap of the samples of
  each integral, summed over the 16 replicates (Table 9). Below a fixed value,
  `n_calls` therefore has no effect
  ([FAQ: Why does n_calls not change a small request?](source/README.md#n_calls)).
  For example, the default 100,000 of one loop gives 6,400,000, below the least
  cap 16,777,216, so the cap is 16,777,216.
- **NumPy.** The package is built for NumPy 1. A later `pip install` of another
  package that upgrades NumPy to version 2 breaks it: install `cudeft` again, or
  keep NumPy below 2.
- **GPU digits.** The GPU adds its samples, and the weights of the cells of
  the importance grid, in an order that changes from run to run. The weights
  move the edges of the grid, and with them the samples. For the power
  spectrum, the sums of each of the first rounds, which adapt the grid, also
  set how much each wavenumber counts when the next round adapts it.

  So the results change by more than rounding, but by much less than the
  requested error ([Reproducibility](source/cuda/README.md#reproducible)).
- **Processes.** Do not copy the Python process with `fork`, the default of
  `multiprocessing` on Linux, after a first call. After a call on the
  processor, the threads of OpenMP do not survive the copy, and the first call
  on the processor in the copy can wait forever. After a call on the GPU, or
  after `has_gpu()`, CUDA has started, and the copy cannot use the GPU.

  Use `multiprocessing.set_start_method("spawn")`, or start the processes before
  the first call.
- **Very large cutoffs.** At a loop momentum $`q \gg k`$, a kernel is a small
  difference of large numbers, and a 64-bit number keeps fewer of its digits as
  $`q/k`$ grows. The main example has $`\Lambda/k \le 2000`$. Where the
  kernels lose their digits, the samples scatter, and the scatter of the
  replicates makes the call warn that it did not reach the requested error.

  The code itself sets no limit on $`\Lambda/k`$. Only its general checks can
  refuse a large cutoff:
  $`\ln\Lambda > 50`$ (`MAX_ABS_LN` of `source/structs.c`), a table whose last
  straight line climbs above $`\ln P = 50`$ within the reach of the integrals,
  and, on the processor, a table that needs more than 4 million rows
  (`MAX_TABLE_ROWS` of `source/batch.c`).
- **Stopping a call.** Ctrl-C takes effect when the running call of `cudeft` ends.
- **Processors.** On x86 processors, the build uses the AVX2 instructions
  (`-march=x86-64-v3`), so the package runs only on processors that have them.

**Table 9.** The largest number of samples of each integral, summed over the 16
replicates (`cudeft_make_rounds` of `source/batch.c`). At two loops, and for the
bispectrum on the GPU, the code rounds the cap down to a multiple of 64 points
of each replicate, 1,024 samples, because of the 32-bit correction.

| Integral | Cap | `n_calls` has an effect above | Default `n_calls` | Cap with the default |
| --- | --- | --- | --- | --- |
| one loop, quad | the larger of 64 × `n_calls` and 16,777,216 | 262,144 | 100,000 | 16,777,216 |
| one-loop bispectrum | the larger of 64 × `n_calls` and 33,554,432 | 524,288 | 100,000 | 33,554,432 |
| two loops | the larger of 32 × `n_calls` and 1,048,576 | 32,768 | 20,000,000 | 640,000,000 |

# Appendices about the repository <a name="appendix_repository"></a>

## :interrobang: FAQ: What do the folders of the repository contain? <a name="folders"></a>

Table 10 lists the folders and the build files, with a link to the README of
each folder that has one.

**Table 10.** The folders and the build files.

| Folder or file | Content |
| --- | --- |
| `python/cudeft/` | the Python package and optional Cobaya theory blocks ([theory/](python/cudeft/theory/README.md)) |
| [python/examples/](python/examples/README.md) | the main example, its CAMB helper, and the forecast for the cosmic-shear survey of Roman ([roman_eft/](python/examples/roman_eft/README.md)) |
| [source/](source/README.md) | the C code, its GPU version ([cuda/](source/cuda/README.md)) and the C++ connection to Python |
| `python/cmake/` | how the build finds the libraries |
| [tests/](tests/README.md) | the tests; `tests/data/` holds the values that they compare with, and `tests/settings/` the choice of the default accuracy |
| `pyproject.toml`, `CMakeLists.txt` | the instructions of the build for pip and for CMake |
