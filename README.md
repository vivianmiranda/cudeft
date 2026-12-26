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
its equations.

# Table of contents
1. [Overview](#overview)
2. [Installation](#install)
3. [Checking the installation](#check)
4. [Running the main example: the matter power spectrum at two loops](#main_example)
5. [The functions p_mm and b_mmm](#functions)
    1. [The arguments](#arguments)
    2. [The terms and the results](#results)
6. [Accuracy, threads and the GPU](#accuracy)
7. [Speed](#speed)
    1. [How to measure the times](#times)
    2. [Momenta in units of k](#units_of_k)
    3. [The kernels once for each sample](#kernels_once)
    4. [Vectors and 32-bit numbers](#vectors)
    5. [Samples from a lattice](#lattice_samples)
8. [Known limits](#limits)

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
    3. [FAQ: How can users get the loops at another redshift?](#redshift)
11. [Appendices about the repository](#appendix_repository)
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
| requested error | 0.1% of each integral (`epsrel=1.0e-3`) |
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
`matter_power.png`.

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

```python
cudeft.p_mm(logk_eval, log_plin, log_klin, lambda_=10.0, term="2",
            epsrel=1e-3, epsabs=1e-12, epsabs_scale=True, n_calls=100000,
            device="auto")
cudeft.b_mmm(logk1_eval, logk2_eval, k2_theta_eval, log_plin, log_klin,
             lambda_=10.0, term="1", epsrel=1e-3, epsabs=1e-12,
             epsabs_scale=True, n_calls=100000, device="auto")
```

**Table 2.** The arguments. Wavenumbers are in h/Mpc and spectra in
$`(\mathrm{Mpc}/h)^3`$, or in any other pair of units with the same length.

| Argument | Meaning |
| --- | --- |
| `logk_eval` | $`\ln k`$ of the results of `p_mm`, in any order |
| `logk1_eval`, `logk2_eval`, `k2_theta_eval` | the triangles of `b_mmm`: $`\ln k_1`$, $`\ln k_2`$, and the angle between $`\mathbf{k}_1`$ and $`\mathbf{k}_2`$ in radians; $`\mathbf{k}_3 = -\mathbf{k}_1 - \mathbf{k}_2`$ |
| `log_plin`, `log_klin` | the linear spectrum: $`\ln P_\mathrm{lin}`$ at values of $`\ln k`$ that increase in equal steps |
| `lambda_` | the cutoff $`\Lambda`$ of the loop momenta |
| `term` | the term, Table 3 |
| `epsrel`, `epsabs`, `epsabs_scale` | the requested error ([Accuracy, threads and the GPU](#accuracy)) |
| `n_calls` | scales the cap of the number of samples: 64 or 32 times `n_calls`, but at least a fixed number ([Known limits](#limits), [source/README.md](source/README.md#rounds)) |
| `device` | `"auto"`, `"cpu"` or `"gpu"` |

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
two_loops = cudeft.p_mm(logk, log_plin, log_klin, 10.0, "2", n_calls=10000000)
```

The two-loop call sets `n_calls` as the main example does: with the default
value, several of these wavenumbers reach the largest number of samples before
the requested error, and the call warns about them.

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
error is out of reach there. The error comes from the scatter of 16
replicates: copies of the lattice of samples, each moved by its own random shift,
which give 16 independent estimates of each integral
([source/README.md](source/README.md#errors)).

A smaller error costs more samples: half the error needs two to four times as
many. The function does not return the error. A request that needs more samples
than the cap that `n_calls` sets stops at the cap ([Known limits](#limits)).

**Threads.** On the processor, the calculation uses all cores. The variable
`OMP_NUM_THREADS` sets a smaller number of threads, and it must be set before
Python starts. The results have the same digits for any number of threads.

**Step :one:** Use four threads in this terminal, before you start Python.

```bash
export OMP_NUM_THREADS=4
```

**The GPU.** `device="gpu"` needs an installation with GPU code
([Installation](#install)): `cudeft.has_gpu()` is then `True`. With
`device="auto"`, the package uses the GPU whenever it can. The tree-level and
counterterm shapes of `b_mmm` have no integral and always run on the processor.

The package asks the GPU how much slower its 64-bit arithmetic is. On GPUs whose
64-bit arithmetic is 8 times slower or more, such as the RTX cards, two loops
and the one-loop bispectrum use 32-bit numbers, with the samples that need 64
bits computed in 64 bits instead, and a correction from every 64th sample. Two
loops do this only in a bucket (a group of up to 64 wavenumbers) whose largest
wavenumber has $`\Lambda/k \le 250`$, and a bucket returns to 64 bits when more
than 55% of the samples of its first round after the adaptation of the
importance grid need them. On the A100, H100 and
H200, everything runs in 64 bits.
[source/cuda/README.md](source/cuda/README.md) explains the GPU code.

# Speed <a name="speed"></a>

The main example asks for 93 integrals: three terms at 31 wavenumbers. None of
the steps below changes the integrands. The speed has four reasons:

- the loop momenta are measured in units of $`k`$, so one set of samples serves up
  to 64 wavenumbers;
- the kernels are evaluated once for each sample, with the lengths that they share
  computed once;
- vectors of four or eight numbers, and 32-bit numbers where they are safe;
- a lattice and an importance grid need fewer samples for the same error.

## How to measure the times <a name="times"></a>

`matter_power.py` measures the time of each term after a short call that starts
the threads and, on a GPU, the CUDA context (the state that CUDA builds for a
program at its first call, with the GPU code loaded). To compare the devices, run
it once with each, on a computer that does nothing else:

```bash
python matter_power.py --device cpu
python matter_power.py --device gpu
```

The two-loop term takes most of the time, because its kernels have five legs and
its integral five variables. On the processor, the time falls with the number of
cores ([FAQ: How many threads does a calculation use?](#threads)).

## Momenta in units of k <a name="units_of_k"></a>

A kernel $`F_n`$ does not change when all its legs are multiplied by the same
number. So with the loop momenta in units of the wavenumber,
$`\mathbf{q} = k\,\mathbf{r}`$, the kernels depend on $`\mathbf{r}`$ only, not on
$`k`$:

```math
P_{22}(k) = k^3 \int \frac{d^3r}{(2\pi)^3}\;
2 F_2(\mathbf{r}, \hat{\mathbf{k}}-\mathbf{r})^2\;
P_\mathrm{lin}(kr)\, P_\mathrm{lin}(k|\hat{\mathbf{k}}-\mathbf{r}|) .
```

The kernel needs dozens to hundreds of operations, the two spectra two reads of
a table. The code therefore draws one set of samples of $`\mathbf{r}`$ for a bucket
of up to 64 wavenumbers, evaluates the kernels once for each sample, and adds the
sample to every wavenumber of the bucket. The 31 wavenumbers of the main example
fall into four buckets ([source/README.md](source/README.md#buckets)).

## The kernels once for each sample <a name="kernels_once"></a>

The kernel $`F_5`$ of $`P_{15}`$ follows from a recursion over the ways to split its
five legs into two groups ([source/README.md](source/README.md#kernels)). The code
evaluates the recursion on groups of momenta: each group stores its squared length,
its inverse and its kernels. At two loops every group has one of thirteen total
momenta, such as $`\hat{\mathbf{k}} - \mathbf{r}_1`$. The code computes each length
and its inverse once per sample, and every kernel that contains the group reuses it
([source/README.md](source/README.md#groups)).

## Vectors and 32-bit numbers <a name="vectors"></a>

The processor computes four samples at once in a vector of four 64-bit numbers,
with SIMD instructions ("single instruction, multiple data": one instruction for
several numbers). At two loops it also uses vectors of eight 32-bit numbers for
the samples where 32 bits keep enough digits, and a correction from every 64th
sample keeps the average of the 64-bit result
([source/README.md](source/README.md#mixed)). On the GPU, thousands of threads
run at the same time, and each adds 4 or 16 samples of a round
([source/cuda/README.md](source/cuda/README.md)).

## Samples from a lattice <a name="lattice_samples"></a>

The samples are the points of a lattice in the unit cube, which fill it more evenly
than random points: for a smooth integrand the error falls faster than
$`1/\sqrt{N}`$. An importance grid puts more samples where the integrand is large
([source/README.md](source/README.md#lattice),
[source/README.md](source/README.md#grid)).

# Known limits <a name="limits"></a>

- **The table.** The linear spectrum must have equal steps in $`\ln k`$, within
  0.1% of a step, and finite numbers. The code refuses another table: interpolate
  it first, and replace $`P = 0`$ by a small number.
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
  ([source/README.md](source/README.md#n_calls)).
- **NumPy.** The package is built for NumPy 1. A later `pip install` of another
  package that upgrades NumPy to version 2 breaks it: install `cudeft` again, or
  keep NumPy below 2.
- **GPU digits.** The GPU adds its samples in an order that changes from run to run.
  Its results change too: by more than rounding, because the sums also move the
  importance grid, but by much less than the requested error.
- **Several GPUs.** `p_mm` spreads its buckets over all GPUs that CUDA shows, and
  `b_mmm` uses the first one. The code was tested with one GPU only.
- **Processes.** After a first call, do not copy the Python process with `fork`,
  the default of `multiprocessing` on Linux. The threads of OpenMP do not survive
  the copy, and the next call in the copy can wait forever, after a call on the
  processor or on the GPU. After a call on the GPU, or after `has_gpu()`, the copy
  cannot use the GPU either. Use `multiprocessing.set_start_method("spawn")`, or
  start the processes before the first call.
- **Very large cutoffs.** Where the cutoff is more than about $`10^9`$ times $`k`$,
  the terms of the kernels cancel beyond the digits of a 64-bit number. The loops
  can then be wrong without a warning.
- **Stopping a call.** Ctrl-C takes effect when the running call of `cudeft` ends.
- **Processors.** On x86 processors, the build uses the AVX2 instructions
  (`-march=x86-64-v3`), so the package runs only on processors that have them.

# Appendices about the installation <a name="appendix_install"></a>

## :interrobang: FAQ: What does the installation need? <a name="needs"></a>

pip is the installer of Python packages. Most packages arrive ready to run.
`cudeft` contains C and C++ code, so pip compiles it on your computer: it is a
compiled Python package. The compilers need the programs and libraries of
Table 4.

**Table 4.** What the installation needs.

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

A few words of Table 4 need a definition:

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
the GPU with its number in Table 5.

```bash
export CUDAARCHS=86
```

**Table 5.** The values of `CUDAARCHS` for some GPUs.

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

`p_mm` spreads its work over all GPUs that CUDA shows, and `b_mmm` uses the first
of them. The variable `CUDA_VISIBLE_DEVICES` chooses them:
`export CUDA_VISIBLE_DEVICES=1` shows only the second GPU, in the order of CUDA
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
2. CMake finds the compilers and the libraries of Table 4. It downloads CARMA and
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

On the processor, a call uses all cores, unless `OMP_NUM_THREADS` sets another
number of threads. Set the variable before Python starts, as in Section
[Accuracy, threads and the GPU](#accuracy). The results have the same digits for any
number of threads.

Several threads of a program may call `p_mm` and `b_mmm` at the same time: the
package keeps no state between calls. A call from inside an OpenMP parallel
region of the caller runs on one thread.

Several programs on the same computer share its cores. Give each one a part of the
cores with `OMP_NUM_THREADS`, so that their threads do not compete for the same
cores. In a container or a job with a limit on its cores, set `OMP_NUM_THREADS` to
that limit: OpenMP may start one thread for each core of the machine, and more
threads than cores slow the calculation.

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

# Appendices about the repository <a name="appendix_repository"></a>

## :interrobang: FAQ: What do the folders of the repository contain? <a name="folders"></a>

**Table 6.** The folders and the build files.

| Folder or file | Content |
| --- | --- |
| `python/cudeft/` | the Python package |
| [python/examples/](python/examples/README.md) | the main example and its CAMB helper |
| [source/](source/README.md) | the C code, its GPU version ([cuda/](source/cuda/README.md)) and the C++ connection to Python |
| `python/cmake/` | how the build finds the libraries |
| [tests/](tests/README.md) | the tests; `tests/data/` holds the values that they compare with |
| `pyproject.toml`, `CMakeLists.txt` | the instructions of the build for pip and for CMake |
