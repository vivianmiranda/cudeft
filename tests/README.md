# The tests of the package

The folder `tests/` holds the tests of the installed package `cudeft`, in four
files (Table 1). The folder `tests/data/` holds the reference values that some
tests of `test_cudeft.py` read, and `tests/settings/` the programs that chose
the default accuracy.

The main README runs the tests once after the installation, in the section
[Checking the installation](../README.md#check). This page explains how to run
them, what each test proves, why it can fail, and what its data contain.

**pytest.** pytest is the Python program that runs the tests. It finds every
function whose name starts with `test_` in the files whose names start with
`test_`, and calls it. A test passes if its function returns. It fails at the
first `assert` whose condition is false: the Python statement `assert` stops
the function with an `AssertionError`.

pytest skips a test, and does not run it, if a package or a device that the
test needs is missing, or if the system cannot run it.

# Table of contents
1. [Overview](#overview)
2. [Running the tests](#running)
3. [Running some tests](#some_tests)
4. [How the tests compare numbers](#compare)
    1. [Agreement within the requested errors](#within_errors)
    2. [Agreement up to rounding](#rounding)
    3. [Agreement in every digit](#every_digit)
5. [The tests, group by group](#tests)
    1. [Known values](#known_values)
    2. [Digit by digit](#digit_by_digit)
    3. [Arguments](#arguments)
    4. [The GPU](#gpu)
6. [The tests of the theory blocks and of the Roman helpers](#theory_tests)
    1. [The power spectrum block: test_theory_eft_pk.py](#eft_pk_tests)
    2. [The bispectrum block: test_theory_bispectrum.py](#bispectrum_tests)
    3. [The Roman helpers: test_roman_eft_helpers.py](#roman_tests)
    4. [The Fisher and shear helpers: test_roman_eft_helpers.py](#fisher_tests)
7. [The data of the tests](#data)
    1. [The linear spectrum smooth_spectrum](#spectrum)
    2. [The reference values reference.txt](#reference)
    3. [The values of fixed samples fixed_samples.txt](#fixed_samples)
    4. [The choice of the default accuracy](#settings)

### Common questions raised by developers

8. [Appendices about failures](#appendix_failures)
    1. [FAQ: Can a test fail by chance?](#chance)
    2. [FAQ: What does a failure after a change of the code mean?](#after_change)
    3. [FAQ: Why does pytest skip some tests?](#skipped)
9. [Appendices about running](#appendix_running)
    1. [FAQ: What do the words of the last line of pytest mean?](#last_line)
    2. [FAQ: How can users choose the number of threads of the tests?](#threads)
    3. [FAQ: Why does pytest report "No module named 'cudeft'"?](#no_module)

# Overview <a name="overview"></a>

**Table 1.** The test files.

| File | What it tests | Tests | Needs, besides cudeft, NumPy and pytest |
| --- | --- | --- | --- |
| [test_cudeft.py](test_cudeft.py) | the functions `p_mm` and `b_mmm` | 52 | a GPU for 5 tests; CAMB and Linux for 2 |
| [test_theory_eft_pk.py](test_theory_eft_pk.py) | the power spectrum block `cudeft_pk` of `python/cudeft/theory` | 5 | SciPy for all; Cobaya for 3; CAMB for 2 |
| [test_theory_bispectrum.py](test_theory_bispectrum.py) | the bispectrum block `cudeft_bispectrum` of `python/cudeft/theory` | 5 | Cobaya for 3; CAMB for 2; cosmolike-core for 1 |
| [test_roman_eft_helpers.py](test_roman_eft_helpers.py) | the functions of `ir_resummation.py`, which the blocks and the Roman example use, and the Fisher and shear helpers of the Roman example `python/examples/roman_eft` | 8 | SciPy |

The folder has 70 tests. The packages of the last column are optional:

- CAMB computes the linear power spectrum of a cosmology;
- Cobaya is a Python framework that samples cosmological parameters and
  connects the codes that compute the predictions;
- SciPy is a library of numerical methods for Python;
- cosmolike-core is the Python package of CosmoLike, whose three-point code
  reads the bispectrum table of `cudeft_bispectrum`.

[FAQ: Why does pytest skip some tests?](#skipped) lists what pytest skips
without them. The section
[The tests of the theory blocks and of the Roman helpers](#theory_tests)
explains the last three files.

**The tests of the engine.** `test_cudeft.py` tests the two functions of the
package. `p_mm` computes one term of the matter power spectrum: `"1"`, the
one-loop spectrum $`P_{22} + P_{13}`$; `"2"`, the two-loop spectrum; and
`"quad"`, a shape that times $`k^2`$ and a free coefficient is a counterterm.
`b_mmm` computes one term of the matter bispectrum: `"0"`, the tree level;
`"1"`, the one loop; and the four shapes of its counterterms.

$`P_{22}`$ is the one-loop integral with two kernels $`F_2`$ of second order,
and $`P_{13}`$ the one with one kernel $`F_3`$ of third order
([source/README.md](../source/README.md#one_loop), section The power spectrum
at one loop). The cutoff $`\Lambda`$, the argument `lambda_`, is the largest
loop momentum. The main README explains the terms
([The functions p_mm and b_mmm](../README.md#functions)).

`cudeft` computes each loop integral as an average over **samples**: points
of the loop momenta, taken from a lattice, where the code evaluates the
integrand ([source/README.md](../source/README.md#lattice), section The
lattice rule). So each loop integral has a statistical error, which `p_mm`
and `b_mmm` do not return.

The tests compare within a limit that this error sets, up to rounding, or
digit by digit ([How the tests compare numbers](#compare)).

Table 2 lists the tests of `test_cudeft.py` in the order of the file. Some
tests have several **cases**: the line `@pytest.mark.parametrize` above such a
test gives a list of arguments, and pytest runs the test once for each entry.
pytest counts each case as one test, so the file has 52 tests.

Two words of the table: **stderr** is the standard error stream of the
process, where the C code writes its messages. **OpenMP** is a standard of
compiler directives and a run-time library that divides loops among the
threads of the processor.

**Table 2.** The tests of `test_cudeft.py`.

| Test | Group | Cases | Comparison |
| --- | --- | --- | --- |
| `test_one_loop_against_the_textbook` | [Known values](#known_values) | 6 | within 2×10⁻³ of the term quad |
| `test_cutoff_against_the_textbook` | [Known values](#known_values) | 1 | within 2×10⁻³ of the term quad |
| `test_bispectrum_at_tree_level` | [Known values](#known_values) | 1 | relative 10⁻⁴ |
| `test_reference_values` | [Known values](#known_values) | 9 | within the requested errors; rounding without an integral |
| `test_values_at_a_fixed_number_of_samples` | [Known values](#known_values) | 4 | relative 10⁻⁹; 10⁻⁶ or 10⁻⁵ at two loops |
| `test_reference_values_on_the_gpu` | [The GPU](#gpu) | 4 | within the requested errors |
| `test_threads_and_repeated_calls` | [Digit by digit](#digit_by_digit) | 1 | every digit |
| `test_order_and_types_of_the_inputs` | [Digit by digit](#digit_by_digit) | 1 | every digit |
| `test_more_wavenumbers_than_one_bucket_holds` | [Digit by digit](#digit_by_digit) | 1 | every digit |
| `test_bound_threads_next_to_camb` | [Digit by digit](#digit_by_digit) | 2 | the number of cores of each OpenMP library |
| `test_wrong_arguments` | [Arguments](#arguments) | 14 | the text of the message or of stderr |
| `test_tables_with_steep_rows` | [Arguments](#arguments) | 1 | relative 10⁻⁸ (one loop) and 10⁻⁴ (two loops) between two tables |
| `test_spectrum_that_climbs_beyond_its_rows` | [Arguments](#arguments) | 1 | the text of stderr |
| `test_compiled_module_checks_the_lengths` | [Arguments](#arguments) | 1 | the text of the message |
| `test_warning_above_the_allowed_error` | [Arguments](#arguments) | 1 | the text of stderr |
| `test_default_number_of_samples` | [Arguments](#arguments) | 1 | every digit |
| `test_defaults_are_the_chosen_settings` | [Arguments](#arguments) | 1 | the numbers of `candidates.txt` |
| `test_default_accuracy_at_a_zero` | [Arguments](#arguments) | 1 | the text of stderr |
| `test_squeezed_triangle_on_the_gpu` | [The GPU](#gpu) | 1 | relative 2×10⁻³ to the processor |

The test file also contains the functions that the tests share:
`smooth_spectrum` and `linear` for the linear spectrum, `F2` and `one_loop`
for the formulas of the textbook, `reference_cases` and `assert_reference` for
the reference values, and `run_program` for the runs in other processes.

# Running the tests <a name="running"></a>

We assume the active environment of the [Installation](../README.md#install)
of the main README, with the package installed, and a terminal at the root of
this repository, the folder with the file `pyproject.toml`.

> [!NOTE]
> The tests import the installed package, not the files of `source/` and
> `python/`. After a change of the code, install the package again before you
> run the tests. One file is an exception: `test_roman_eft_helpers.py` reads
> `roman_eft_common.py` from the folder `python/examples/roman_eft` of the
> repository, because that file is not part of the package.

**Step :one:** Install pytest, with the bounds of `pyproject.toml`. Choose one
of the two commands.

- pytest alone:

  ```bash
  python -m pip install "pytest>=8,<10"
  ```

- the package and pytest, with the extra `test` of `pyproject.toml`. pip then
  builds and installs the package again. On a computer with a GPU, put
  `CUDEFT_GPU=ON` in front of the command, as in the
  [Installation](../README.md#install): without it the new build has no GPU
  code, and pytest skips the GPU tests.

  ```bash
  python -m pip install ".[test]"
  ```

Optional: the Cobaya tests also need Cobaya, with the bounds of the extra
`theory` of `pyproject.toml`, and CAMB, which the extra `examples` of the
Installation adds. The command below installs Cobaya and SciPy alone, so pip
does not build `cudeft` again. Without Cobaya, pytest skips the 6 Cobaya tests
(3 in `test_theory_eft_pk.py` and 3 in `test_theory_bispectrum.py`). Without
SciPy, it also skips the files `test_theory_eft_pk.py` and
`test_roman_eft_helpers.py` (Table 7).

```bash
python -m pip install "cobaya>=3.5,<4" "scipy>=1.10,<1.18"
```

**Step :two:** Run all tests. `python -m pytest` runs the pytest of the active
Python, which also imports the package of the active environment. The argument
`tests` names the folder of the tests. Without it, pytest takes the folder
from the line `testpaths` of `pyproject.toml`.

```bash
python -m pytest tests
```

While the tests run, pytest prints one character for each test: a dot for a
test that passes, `s` for a skipped test and `F` for a test that fails. The
last line counts the results and gives the time of the run, between lines of
`=` signs. No test may fail.
[FAQ: What do the words of the last line of pytest mean?](#last_line)
explains the words.

For example, on Linux without a GPU and with CAMB,
`python -m pytest tests/test_cudeft.py` ends with `47 passed, 5 skipped`. For
the whole folder, the counts depend on the optional packages
([FAQ: Why does pytest skip some tests?](#skipped)). To run some tests only,
see [Running some tests](#some_tests).

If a test fails, see [FAQ: Can a test fail by chance?](#chance) and
[FAQ: What does a failure after a change of the code mean?](#after_change).

# Running some tests <a name="some_tests"></a>

The steps assume the terminal of [Running the tests](#running).

**Step :one:** List the names of all tests and of their cases, without
running them. Each line names one test in the form that Step :two: accepts.

```bash
python -m pytest tests --collect-only -q
```

The name of a case adds its arguments in brackets. For example,
`test_reference_values[p_mm-quad]` is the case of the term `"quad"` of `p_mm`.

**Step :two:** Run some tests only. Choose one of the three commands.

- one test: the file and the test, separated by `::`.

  ```bash
  python -m pytest tests/test_cudeft.py::test_bispectrum_at_tree_level
  ```

- one case of a test. The quotes keep the shell from reading the brackets.

  ```bash
  python -m pytest "tests/test_cudeft.py::test_reference_values[p_mm-quad]"
  ```

- every test whose name, with the names of its cases, contains a word.
  `-k reference` runs `test_reference_values` and
  `test_reference_values_on_the_gpu`.

  ```bash
  python -m pytest tests -k reference
  ```

**Step :three:** Show why pytest skips tests. The option `-rs` adds one line
for each skipped test or group of cases, with its reason, such as
`SKIPPED [4] ... no GPU` for the 4 cases of `test_reference_values_on_the_gpu`.

```bash
python -m pytest tests -rs
```

# How the tests compare numbers <a name="compare"></a>

This section explains the three ways in which `test_cudeft.py` compares
numbers, one subsection each. The tests of the other three files give their
limits in their own sections.

A loop integral $`I`$ is finished when the error $`\sigma`$ of its mean is
below its allowed error,

```math
\sigma \le \max\left( \epsilon_\mathrm{rel}\, \lvert I \rvert ,\;
\epsilon_\mathrm{abs}\, P_\mathrm{lin}(k) \right) ,
\qquad (1)
```

for `p_mm` with `epsabs_scale=True`; for `b_mmm`, the tree level
$`\lvert B_\mathrm{tree} \rvert`$ of the triangle replaces
$`P_\mathrm{lin}(k)`$. The arguments `epsrel` and `epsabs` set
$`\epsilon_\mathrm{rel}`$ and $`\epsilon_\mathrm{abs}`$. The tests that
compare a value with a reference set `epsabs=0`, so `epsrel` decides.

The error comes from 16 sets of samples, the **replicates**. Each replicate
gives one estimate of the integral, and the scatter of the 16 estimates gives
the error ([source/README.md](../source/README.md#errors), section Replicates
and errors).

`p_mm` groups its wavenumbers into **buckets**: up to 64 wavenumbers, within a
factor 4 of each other, that share their samples
([source/README.md](../source/README.md#buckets), section Buckets of
wavenumbers). The calculation adds samples in **rounds** until every integral
of the bucket, or of the triangle of `b_mmm`, is finished, or until the number
of samples reaches a limit, which the argument `n_calls` sets.

An integral that reaches the limit returns its value, and its error can then
exceed the allowed one. One line on stderr then counts such integrals of the
call ([`test_warning_above_the_allowed_error`](#arguments)). The tests use the
default `n_calls`, except where their section says otherwise.

## Agreement within the requested errors <a name="within_errors"></a>

The function `assert_reference` of the test file compares a value $`x`$ of the
package with a reference value $`x_\mathrm{ref}`$. For an integral, each
element must satisfy

```math
\lvert x - x_\mathrm{ref} \rvert \le
5 \left( \epsilon + \epsilon_\mathrm{ref} \right) \lvert x_\mathrm{ref} \rvert .
\qquad (2)
```

- $`\epsilon = 2 \times 10^{-3}`$ is the `epsrel` of the test.
- $`\epsilon_\mathrm{ref}`$ is the `epsrel` of the reference value, the last
  column of `reference.txt`.

**Why this limit.** When both calculations reach their allowed errors, the
standard error of the difference is at most
$`(\epsilon + \epsilon_\mathrm{ref}) \lvert x_\mathrm{ref} \rvert`$, so the
limit is at least 5 standard errors. A wrong kernel or a wrong factor moves a
result by much more.

**Example.** The first row of `reference.txt` gives
$`x_\mathrm{ref} = -301.968`$ (Mpc/h)³ for the term `"1"` of `p_mm` at
$`k = 0.05`$ h/Mpc, with $`\epsilon_\mathrm{ref} = 10^{-5}`$. Then

- the limit is $`5 \times (2 \times 10^{-3} + 10^{-5}) \times 301.968 = 3.035`$
  (Mpc/h)³;
- every value $`x`$ from $`-305.003`$ to $`-298.933`$ (Mpc/h)³ passes.

**The textbook test.** The textbook here is the review arXiv:astro-ph/0112551,
"Large-scale structure of the Universe and cosmological perturbation theory",
whose formulas of $`P_{22}`$ and $`P_{13}`$ the test file integrates
([source/README.md](../source/README.md#one_loop), section The power spectrum
at one loop). `test_one_loop_against_the_textbook` uses another limit:
$`2 \times 10^{-3}`$ times the term quad at the same $`k`$.

The term `"1"`, $`P_{22} + P_{13}`$, is a small difference of large terms. At
$`k = 0.1`$ h/Mpc the reference values give $`-36.93`$ (Mpc/h)³ for it and
$`917.5`$ (Mpc/h)³ for quad, so the limit is $`1.83`$ (Mpc/h)³, 5% of the
term.

The reason is the reference: the quadrature of `one_loop` computes
$`P_{22}`$ and $`P_{13}`$ separately, each much larger than their sum, so its
error follows the size of $`P_{22}`$, the size of quad. A limit relative to
the sum would be smaller than the error of the quadrature itself.

## Agreement up to rounding <a name="rounding"></a>

**Without an integral.** A term of `b_mmm` other than `"1"` is a formula, and
the reference has $`\epsilon_\mathrm{ref} = 0`$. The two values may then
differ by rounding only: `assert_reference` uses the limit
$`10^{-9} \lvert x_\mathrm{ref} \rvert`$.

**The tree-level test.** `test_bispectrum_at_tree_level` allows the relative
difference $`10^{-4}`$. Both sides compute the same formula with the same
linear spectrum, but in another order, so only rounding differs. The limit is
far above the rounding, so the test checks the formula and not the last
digits.

## Agreement in every digit <a name="every_digit"></a>

On the processor, the code fixes the order of every sum, so the same samples
give the same digits on any number of threads and in every call
([source/README.md](../source/README.md#bits), section How the bits stay
reproducible).

`np.array_equal(a, b)` is true only if the two arrays have the same shape and
every element of `a` equals the same element of `b`. Two equal
64-bit numbers have the same bits, apart from `0.0` and `-0.0`, which count as
equal.

# The tests, group by group <a name="tests"></a>

This section explains the tests of `test_cudeft.py`. The file groups them by
the property that they protect. Each test below says what it proves and how it
works, and, where it matters, what it does not cover. Table 6 of
[FAQ: What does a failure after a change of the code mean?](#after_change)
says what a failure points to.

## Known values <a name="known_values"></a>

One loop against the textbook, the tree-level bispectrum against $`F_2`$,
every term against the reference values, and the values of fixed samples.

**`test_one_loop_against_the_textbook`** (6 cases: the terms `"1"` and
`"quad"` at $`k = 0.05`$, $`0.1`$ and $`0.2`$ h/Mpc)

- What it proves: the one-loop integrals of `p_mm` are those of the textbook,
  with every factor.
- How: the function `one_loop` computes $`P_{22} + P_{13}`$, or quad, by
  Gauss-Legendre quadrature, a method of fixed nodes and weights that shares
  nothing with the samples of the package. $`P_{22}`$ runs over the region
  $`|\mathbf{k} - \mathbf{q}| > q`$ twice, and $`P_{13}`$ uses the closed
  form of its angular integral. `p_mm` asks for `epsrel=1e-4`. The limit is
  that of [The textbook test](#within_errors).
- The function `F2` of the file is the kernel
  $`F_2(\mathbf{a}, \mathbf{b}) = 5/7 + (\mathbf{a}\cdot\mathbf{b}/2)(1/a^2 + 1/b^2) + (2/7)(\mathbf{a}\cdot\mathbf{b})^2/(a^2 b^2)`$.

**`test_cutoff_against_the_textbook`**

- What it proves: `p_mm` integrates up to the cutoff of the request. All other
  tests of values have the cutoff $`10`$ h/Mpc.
- How: the term `"1"` at $`k = 0.1`$ h/Mpc with the cutoff $`1`$ h/Mpc, against
  `one_loop` with the same cutoff. The limit is that of
  [The textbook test](#within_errors). Between the cutoffs $`1`$ and $`10`$
  h/Mpc the value changes by 4% of quad, 20 times the limit.

**`test_bispectrum_at_tree_level`**

- What it proves: the terms `"0"`, `"soundspeed"` and `"quad1"` to `"quad3"` of
  `b_mmm` follow their formulas independently of `reference.txt`:
  $`B_\mathrm{tree} = 2 [F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2 + 2\ \mathrm{perms}]`$,
  $`(k_1^2 + k_2^2 + k_3^2) [F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2 + 2\ \mathrm{perms}]`$,
  and equations (19) to (21) of [source/README.md](../source/README.md#bispectrum),
  with $`P_i = P_\mathrm{lin}(k_i)`$. "2 perms" are the pairs
  $`(\mathbf{k}_1, \mathbf{k}_3)`$ and $`(\mathbf{k}_2, \mathbf{k}_3)`$.
- How: the triangle $`k_1 = 0.08`$, $`k_2 = 0.15`$ h/Mpc at the angle 1.8 rad
  between the vectors has $`k_3 = 0.153`$ h/Mpc. The test constructs the 3D
  wavevectors, computes $`F_2`$ and the three quadratic counterterm shapes
  independently, and compares with the relative limit $`10^{-4}`$.

**`test_reference_values`** (9 cases, one for each function and term of
`reference.txt`)

- What it proves: the processor reproduces every row of `reference.txt`: the
  two-loop spectrum, the one-loop bispectrum, and the terms of `b_mmm` without
  an integral, which the two textbook tests do not cover.
- How: one call of `p_mm` or `b_mmm` computes all rows of a case, with
  `epsrel=2e-3`, `epsabs=0` and `device="cpu"`. `assert_reference` compares an
  integral with limit (2) and a term without an integral with the limit
  $`10^{-9}`$ of [Agreement up to rounding](#rounding).
- What it does not cover: an error that the code already had when the file
  was written, because `cudeft` itself computed the values of `reference.txt`.
  The test finds a change of the results. The two-loop spectrum and the
  one-loop bispectrum have no test against an independent calculation.

**`test_values_at_a_fixed_number_of_samples`** (4 cases: the terms `"1"`,
`"quad"` and `"2"` of `p_mm`, and `"1"` of `b_mmm`)

- What it proves: the code draws the samples that it should, and computes each
  of them, up to rounding. The other tests allow errors of 1% or more. They
  cannot see a mistake such as a sample that counts twice.
- How: each call asks for `epsrel=1e-12`, which no integral reaches. So it
  stops at its largest number of samples, and `n_calls` alone fixes the
  samples. The values must agree with `fixed_samples.txt` within $`10^{-9}`$ of
  the value, or within $`10^{-6}`$ and $`10^{-5}`$ at two loops. The section
  [The values of fixed samples fixed_samples.txt](#fixed_samples) explains the
  rows, the limits and the parts of the code that they reach.
- What it does not cover: the GPU, whose sums change from run to run, and the
  thresholds that send a two-loop sample to 64 bits (`MIN_SUM2_F32` and the
  other bounds of `which_need_64_bits` in `source/batch.c`). A change of them
  can stay within the limit $`10^{-5}`$, so it needs a comparison with a
  calculation in 64 bits only.

## Digit by digit <a name="digit_by_digit"></a>

Results that must agree in every bit, and the cores that OpenMP may use.

**`test_threads_and_repeated_calls`**

- What it proves: the number of threads and the calls before a call change no
  digit, and Python exits cleanly while it still holds results.
- Why it holds: the processor divides the samples of each replicate into a
  fixed number of parts and adds them in a fixed order, and the package keeps
  no state from one call to the next.
- How: OpenMP reads `OMP_NUM_THREADS` once in a process, at the latest when it
  first starts its threads. The test therefore runs the program `PROGRAM` of
  the file in three new Python processes, with 1, 3 and 8 threads
  (`run_program`).
- The program computes a case A (a two-loop `p_mm` at 31 wavenumbers and a
  one-loop `b_mmm` of two triangles), then a request with another table, 3
  wavenumbers and another cutoff, then A again, and saves both A. In every run
  the second A must equal the first, and every run must equal the run on one
  thread.

**`test_order_and_types_of_the_inputs`**

- What it proves: the order of the wavenumbers and the types of the inputs
  change no digit.
- How: `p_mm` of the term quad at $`k`$ = 0.3, 0.02, 0.1 and 0.05 h/Mpc, and
  again with the wavenumbers sorted, with $`\ln k`$ of the results and
  $`\ln P`$ as Python lists and the table of $`\ln k`$ as a new float64 array.
  `p_mm` groups the sorted wavenumbers into buckets itself, so both calls meet
  the same samples. The result must own its memory (`flags.owndata`), and an
  empty list of wavenumbers must give an empty result.

**`test_more_wavenumbers_than_one_bucket_holds`**

- What it proves: the wavenumbers after the first bucket get their values.
- How: a bucket holds at most 64 wavenumbers (`CUDEFT_MAX_BATCH_K`). `p_mm` of
  the term quad at 100 wavenumbers between 0.1 and 0.2 h/Mpc makes one bucket
  of 64 and one of 36. A call with these 36 alone makes the same bucket, with
  the same samples, so its values must have the same digits.

**`test_bound_threads_next_to_camb`** (2 cases: `cudeft` or CAMB imported first)

- What it proves: with `OMP_PROC_BIND`, `cudeft` and CAMB can both use every
  core ([FAQ: How does cudeft share the cores with CAMB?](../README.md#bound_threads)).
- How: a new Python process with `OMP_PLACES=cores` and `OMP_PROC_BIND=close`
  imports both packages. It finds each loaded OpenMP library using
  `cudeft._OPENMP_FILE` (matching `libgomp`, `libomp` and `libiomp5` while
  ignoring plugin libraries) and asks each one for its number of places, here
  cores. Both must give the number that `cudeft` alone gives.
- pytest skips it without CAMB, and on a Mac, where threads are not bound.

## Arguments <a name="arguments"></a>

Wrong arguments, tables at the limits, the warning about unfinished
integrals, and the defaults.

**`test_wrong_arguments`** (14 cases)

- What it proves: a wrong argument gives a `ValueError`, and the text names
  the argument (Table 3).
- How: each case changes one or two arguments of a valid call of `p_mm`. The
  first three and the string as `epsabs_scale` are refused in
  `python/cudeft/__init__.py`, with the text in the message of the error. The
  others are refused in the C code, which writes the text to stderr; the
  `ValueError` then points to that line.
- `capfd` is an argument that pytest fills in: it collects what the process
  writes to stderr, also from C code.

**Table 3.** The cases of `test_wrong_arguments`.

| Change of the valid call | Text | Where | Why the argument is wrong |
| --- | --- | --- | --- |
| `term="3"` | `unknown p_mm term` | Python | the terms are `"1"`, `"2"` and `"quad"` |
| `log_plin=LOG_P[:50]` | `equal length` | Python | 50 values of ln P for 512 rows |
| `logk_eval=[[0.1]]` | `1D` | Python | a list with two axes |
| `device="tpu"` | `is not 'auto', 'cpu' or 'gpu'` | C, stderr | an unknown device |
| `lambda_=1e-6` | `lambda` | C, stderr | the cutoff must be above 10⁻⁴ h/Mpc |
| `epsrel=0, epsabs=0` | `both 0` | C, stderr | no error would be allowed |
| `n_calls=0` | `n_calls` | C, stderr | `n_calls` is 1 or larger |
| `logk_eval=[-2.0, nan]` | `logk_eval[1]` | C, stderr | not a number; the message names the element |
| `log_klin=sinh(LOG_K/5)` | `equal steps` | C, stderr | a table that increases in unequal steps |
| `lambda_=inf` | `lambda` | C, stderr | the cutoff must be finite |
| `epsrel=nan` | `epsrel` | C, stderr | not a number |
| `epsabs_scale="False"` | `epsabs_scale` | Python | a string: Python would read it as `True` |
| `log_plin` with one value −∞ | `log_plin[300]` | C, stderr | P = 0 has no logarithm |
| `logk_eval=[], device="tpu"` | `is not 'auto', 'cpu' or 'gpu'` | C, stderr | an unknown device, also without a wavenumber |

**`test_tables_with_steep_rows`**

- What it proves: tables with large steps of $`\ln P`$ are valid and give the
  right values.
- How: a power law from 2 rows must give the results of the same power law
  from 64 rows, and a spectrum with an exponential cutoff those of a table
  that stops falling at $`\ln P = -49`$, where it adds nothing to the
  integrals. The limit is $`10^{-8}`$ at one loop, and $`10^{-4}`$ at two
  loops, where the 32-bit numbers of the two tables round differently.

**`test_spectrum_that_climbs_beyond_its_rows`**

- What it proves: a table whose first or last straight line continues above
  $`\ln P = 50`$ at a momentum of the calculation is refused, and stderr names
  the first or the last two rows.
- How: a table of two rows falls from $`\ln P = 50`$ to $`-50`$ between
  $`\ln k = 0`$ and 1. Its line gives $`\ln P = 971`$ at the smallest loop
  momentum, $`10^{-4}`$ h/Mpc, where $`P`$ is infinite for a 64-bit number. A
  second table rises in the same way at large $`k`$. Every loop term, and the
  tree level at sides outside the rows, must raise a `ValueError`.
- The tree level reads the spectrum at the three sides only. A triangle with
  all its sides inside the rows (three sides of 1.2 h/Mpc) must give a finite
  number. With the angle $`\pi - 10^{-5}`$ rad between the vectors, the third
  side is $`1.2 \times 10^{-5}`$ h/Mpc, below the rows, and the call must be
  refused. An empty list must give an empty result.
- A third table has one interval of 40 in $`\ln k`$. Its line reaches
  $`\ln P = 49`$ at $`2.5 \times 10^{-5}`$ h/Mpc, so it is valid, and its
  two-loop term, with `epsrel=1e-2` and `n_calls=1000`, must be finite.
- A fourth table rises steeply toward small $`k`$ to $`\ln P = 49`$ at
  $`10^{-6}`$ h/Mpc (passing the $`10^{-6}`$ bound), with a nearly closed
  triangle $`k_1 = k_2 = 10^{-3}`$ h/Mpc at angle $`\pi`$: the unfloored
  $`k_3`$ check catches the overflow and raises `ValueError`.
- $`2.5 \times 10^{-5}`$ h/Mpc is the lowest momentum that the check reads: a
  quarter of the smallest loop momentum, because the wavenumbers of a bucket
  differ by up to a factor 4 (`LN_REACH` of `source/structs.c`).

**`test_compiled_module_checks_the_lengths`**

- What it proves: the compiled module refuses arrays that are shorter than the
  others of their group.
- How: the test calls `cudeft._cudeft.p_mm_batch` and `b_mmm_batch` directly,
  without the checks of `python/cudeft/__init__.py`, with a short `log_plin`
  and a short `logk2_eval`.

**`test_warning_above_the_allowed_error`**

- What it proves: a call says how many of its integrals did not reach their
  allowed error, and a normal call says nothing.
- How: `p_mm` at two wavenumbers of two buckets (0.05 and 0.4 h/Mpc) with
  `epsrel=1e-9`, an error that the largest number of samples cannot reach,
  must write one line for the whole call, with `2 of 2 integrals`, to
  stderr. The line must say `Raise n_calls above 300000`, the `n_calls` of
  the call, which is above the least limit of one loop, 262,144. With
  `epsrel=1e-3`, stderr must stay empty.

**`test_default_number_of_samples`**

- What it proves: a call without `n_calls` gives the bits of
  `n_calls=20000000` for the term `"2"` of `p_mm`, and the bits of
  `n_calls=100000` for `"1"`, `"quad"` and `b_mmm`; and a given `n_calls`
  changes the limit of samples.
- How: each call sets `epsabs=0`, so the relative error alone decides when an
  integral is finished. `"2"` at $`k = 0.3`$ h/Mpc with `epsrel=1e-3` must give
  the bits of `n_calls=20000000` and other bits than `n_calls=1000000`, which
  stops it before its error.
- `"1"` and `"quad"` at $`k = 0.1`$ h/Mpc with `epsrel=1e-6`, and the
  equilateral triangle of $`k = 0.1`$ h/Mpc with `epsrel=1e-5`, never reach
  their error. They must give the bits of `n_calls=100000` and other bits than
  300,000 and 600,000.
- The least limit. `n_calls` changes the limit of samples only above 262,144
  at one loop and 524,288 for the bispectrum
  ([source/README.md](../source/README.md#n_calls), section FAQ: Why does
  n_calls not change a small request?). So 300,000 and 600,000 raise the
  limit, but every value up to these bounds gives the bits of 100,000, and the
  test cannot tell 100,000 from them.
- The term `"2"`. The goals of the rounds do not depend on `n_calls` below the
  limit (`cudeft_next_goal` of `source/batch.c`). If `"2"` reaches its error
  before the limit of `n_calls=20000000`, every `n_calls` that lets it finish
  gives the same bits, and the test cannot tell 20,000,000 from them either.
- `test_defaults_are_the_chosen_settings` checks the 20,000,000 of `"2"` and the
  100,000 of `b_mmm` exactly, and `test_default_number_of_samples` pins
  `100000 == cudeft._N_CALLS_1LOOP` directly.

**`test_defaults_are_the_chosen_settings`**

- What it proves: the default `epsrel` and `epsabs` of `p_mm` and `b_mmm`, the
  default `n_calls` of `b_mmm` and that of the term `"2"` of `p_mm` are those
  that [settings/mcmc_settings.py](settings/mcmc_settings.py) chose
  ([The choice of the default accuracy](#settings)).
- How: it reads the chosen rows of
  [settings/candidates.txt](settings/candidates.txt), whose last column is 1.
  It compares them with the signatures of the two functions, and with
  `_N_CALLS_2LOOP` of `python/cudeft/__init__.py`, because the signature of
  `p_mm` has `n_calls=None`.
- What it does not cover: the settings of CAMB in `camb_spectrum.py`.

**`test_default_accuracy_at_a_zero`**

- What it proves: a call with the defaults reaches its allowed error also
  where the two-loop term vanishes, here at $`k = 0.5672`$ h/Mpc. A relative
  error alone is out of reach there, and the default `epsabs` decides.
- How: the call must write nothing to stderr, and the value must be small,
  below $`0.01\, P_\mathrm{lin}(k)`$. The same call with `epsabs=1e-12` and
  `n_calls=1000000` must warn, which shows that the point is a hard one.

## The GPU <a name="gpu"></a>

**`test_reference_values_on_the_gpu`** (4 cases: the terms `"1"`, `"quad"` and
`"2"` of `p_mm`, and `"1"` of `b_mmm`)

- What it proves: the GPU reproduces the rows of the four integrals of
  `reference.txt`.
- How: as `test_reference_values`, with `device="gpu"`. The other terms of
  `b_mmm` have no integral and always run on the processor. The test runs only
  if `cudeft.has_gpu()` is `True`: the package has CUDA code and CUDA finds a
  GPU ([FAQ: Why does pytest skip some tests?](#skipped)).
- The GPU adds its sums in an order that changes from run to run. The edges of
  its importance grid, the map that places the samples where the integrand is
  large, then change in their last bits and can move a sample into another
  cell. So the results change from run to run by more than rounding, but far
  below limit (2) ([source/cuda/README.md](../source/cuda/README.md#reproducible),
  section Reproducibility).

**`test_squeezed_triangle_on_the_gpu`**

- What it proves: the GPU agrees with the processor within
  $`2 \times 10^{-3}`$ relative for a triangle with one short side, here
  $`k_1 = 0.1`$ and $`k_2 = 0.001`$ h/Mpc at the angle 2 rad. A smaller bias
  passes unseen.
- How: `b_mmm` of the term `"1"`, with `epsabs=0` and the other defaults, on
  both devices.
- The **hard** samples. A GPU that is slow in 64 bits computes the main rounds
  in 32 bits, except the hard samples and the correction points, which go to
  64 bits ([source/cuda/README.md](../source/cuda/README.md#hard), section The
  hard samples and their list). A correction point is an easy point whose
  number is a multiple of 64. The kernels of a hard sample cancel to a tiny
  rest, and 32-bit numbers can lose all their digits there.
- The limits, in `source/cuda/structs_cuda.h`. With $`k_\mathrm{min}`$ and
  $`k_\mathrm{max}`$ the shortest and the longest side, a loop momentum $`q`$
  is hard if $`q < 0.015\, k_\mathrm{min}`$ or $`q > 45\, k_\mathrm{max}`$
  (`HARD_MIN_Q`, `HARD_MAX_Q`), or if $`q > 200\, k_\mathrm{min}`$
  (`HARD_MAX_Q_SHORT`).
- It is also hard if a squared length $`|\mathbf{k}_i \pm \mathbf{q}|^2`$ lies
  below $`5 \times 10^{-5} \max(q^2, k_\mathrm{max}^2)`$ (`HARD_MIN_SIDE2`).
- Here $`k_\mathrm{min} = 10^{-3}`$ h/Mpc, so every sample with
  $`q > 0.2`$ h/Mpc is hard. On a GPU that is fast in 64 bits, every sample
  is computed in 64 bits, and the limits play no part.

# The tests of the theory blocks and of the Roman helpers <a name="theory_tests"></a>

Three files test the Python code around the engine. They check formulas with
known answers, the caches of the blocks, and the hand-over of the tables to
Cobaya and to cosmolike-core. Their random numbers come from fixed seeds. Each
test below says what it proves. Table 6 of
[FAQ: What does a failure after a change of the code mean?](#after_change)
says what a failure points to.

The words of these tests:

- **Cobaya block.** Cobaya connects components. A **Theory** block computes a
  prediction, such as a power spectrum, from the parameters. A **Likelihood**
  reads the predictions from the **provider**, the object that hands the
  results of each block to the others. `get_model` builds the components from
  a dictionary of settings, and `model.loglike` runs them at one point.
- **Errors inside Cobaya.** By default Cobaya catches most exceptions inside a
  component (such as a failed `assert` or a `ValueError`) and returns
  $`\ln L = -\infty`$. All Cobaya tests in this folder set
  `"stop_at_error": True` on both the theory block and the likelihood so any
  assertion failure reaches pytest directly with its message.
- **Producer.** The class that computes the tables of a block without Cobaya:
  `EFTPowerProducer` for `cudeft_pk`, and `TreeBispectrumProducer` for
  `cudeft_bispectrum`. Its method `prepare` computes the tables of one set of
  inputs.
- **Cache.** A producer keeps recent results in memory, under a SHA-256 hash of
  their inputs: a fingerprint of the bytes that changes when any input
  changes. A call with the inputs of a kept result is a **hit** and returns
  that result without a calculation. Otherwise it is a **miss**.
- **A → A → B → A.** The test of a cache: inputs A twice (the second call is a
  hit), then other inputs B, then A again, whose result must have the bits of
  the first A.
- **Units.** The producers work in h/Mpc and (Mpc/h)³, as `p_mm`. The power
  spectra of Cobaya and the products of `cudeft_pk` use 1/Mpc and Mpc³:
  $`k[1/\mathrm{Mpc}] = h\, k[h/\mathrm{Mpc}]`$ and
  $`P[\mathrm{Mpc}^3] = P[(\mathrm{Mpc}/h)^3]/h^3`$, with $`h`$ the Hubble
  constant $`H_0`$ in units of 100 km/s/Mpc. The table of `cudeft_bispectrum`
  stays in h/Mpc and (Mpc/h)⁶, the units that cosmolike-core reads.

[python/cudeft/theory/README.md](../python/cudeft/theory/README.md) explains
the blocks.

## The power spectrum block: test_theory_eft_pk.py <a name="eft_pk_tests"></a>

`cudeft_pk` builds the matter power spectrum of the effective field theory
(EFT) from the terms of `p_mm`. It adds **counterterms**, such as
$`-2\pi^2 c\, (k/k_\mathrm{NL})^2 P_\mathrm{lin}(k)`$ with
$`k_\mathrm{NL} = 1`$ h/Mpc and a free coefficient $`c`$ (here `c_s1_sq`).
The **infrared (IR) resummation** damps the baryon acoustic oscillations
(BAO), the wiggles of $`P_\mathrm{lin}(k)`$.

The **ultraviolet (UV) completion** joins a given nonlinear spectrum
$`P_\mathrm{UV}`$ above $`k_\mathrm{UV}/D(z)`$, with $`D(z)`$ the growth
factor. The theory README explains the three
([python/cudeft/theory/README.md](../python/cudeft/theory/README.md#eft_equations),
section The EFT matter power spectrum and counterterms).

Without SciPy, pytest skips the whole file (`pytest.importorskip("scipy")` at
its top). The two producer tests use a smooth linear spectrum of the form of
`smooth_spectrum` with other constants (`_toy_linear_spectrum`), and simple
formulas for $`D(z)`$ and $`P_\mathrm{UV}`$.

**`test_eft_power_producer_1loop_2loop_and_two_level_cache`**

- What it proves: one-loop and two-loop `EFTPowerProducer` calls produce
  positive spectra, match direct `cudeft.p_mm` calls on non-uniform `k_eval_h`,
  isolate cached arrays and nested metadata dicts from caller edits, miss both
  caches on a cosmology change, consult the output cache before the loop cache
  (evicting loops with `loop_cache_size=1, output_cache_size=4` still returns
  an output hit without increasing `loop_misses`), reject cumulative `k_lin_h`
  step drift matching `source/structs.c`, reject `k_uv` without `p_uv_zk`, and
  raise `NonPositivePowerError` when a large counterterm drives
  $`P_\mathrm{EFT} \le 0`$.

**`test_eft_power_producer_2loop_spline_and_pca`**

- What it proves: at two loops with IR resummation and
  `calibrate_background=True`, non-zero PCA amplitudes
  $`\vec{\gamma} = (5 \times 10^{-3}, -4 \times 10^{-3}, 3 \times 10^{-3})`$
  shift `counterterms` by exactly `bspline_basis(z) @ (U @ gamma).reshape(5, 9).T`
  and agree within $`10^{-12}`$ with `counterterm_mode="spline"` (both array
  and dictionary inputs). Constant spline coefficients reproduce
  `counterterm_mode="constant"` via the B-spline partition of unity.
- It also checks `build_interpolator` unit conversion (`h=None` in h-units vs
  `h=0.662` in 1/Mpc and Mpc³) and power-law continuation at $`10^{-4}`$ and
  20 1/Mpc.

**`test_cudeft_pk_get_cobaya_class_does_not_shadow_import`**

- What it proves: in a fresh Python subprocess, calling
  `cudeft.theory.cudeft_pk.get_cobaya_class()` leaves the package attribute
  `cudeft_pk` bound to the class itself rather than the submodule, so a
  subsequent `from cudeft.theory.cudeft_pk import cudeft_pk` returns the class.
  pytest skips it without Cobaya.

**`test_cobaya_cudeft_pk_eft_power_and_baryon_suppression`**

- What it proves: Cobaya runs one-loop `cudeft_pk` with CAMB (`stop_at_error:
  True`) and delivers `eft_matter_power`, `eft_Pk_interpolator` (via both
  `provider.get_eft_Pk_interpolator()`, custom continuation limits, and
  `provider.get_result("eft_Pk_interpolator")`), and `baryon_suppression`.
- At exact grid nodes below $`k_\mathrm{UV}`$, `baryon_suppression` equals
  $`P_\mathrm{EFT}/P_\mathrm{NL,base}`$ within $`10^{-8}`$ relative; across
  interior off-node points within $`5 \times 10^{-3}`$; and below
  $`0.1 \times`$ `eval_kmin` it tapers to 1. pytest skips it without Cobaya or
  CAMB.

**`test_cobaya_cudeft_pk_2loop_class_route_and_multi_likelihood`**

- What it proves: Cobaya loads two-loop `cudeft_pk` via the YAML `class:`
  import path with all five two-loop constant parameters, merges the union of
  `z` grids across two likelihoods sharing `k` for `baryon_suppression`, raises
  `LoggedError` when two likelihoods request conflicting `k` grids, and raises
  `LoggedError` when `zmax > spline_zmax` in `"spline"` mode. pytest skips it
  without Cobaya or CAMB.

## The bispectrum block: test_theory_bispectrum.py <a name="bispectrum_tests"></a>

`cudeft_bispectrum` fills a table of $`\ln B_\mathrm{tree}`$ on a grid of four
coordinates, the layout that the three-point code of cosmolike-core reads
([python/cudeft/theory/README.md](../python/cudeft/theory/README.md#bisp_equations),
section The tree-level formula and four-dimensional table).

With the sides $`k_s \le k_m \le k_l`$ of a triangle (short, middle, long),
the coordinates are $`z`$, $`\ln r`$ with $`r = k_m`$ in h/Mpc, $`\ln u`$
with $`u = k_s/k_m`$ in (0, 1], and $`v = (k_l - k_m)/k_s`$ in [0, 1].

The tests call `b_mmm` with the angle $`\theta`$ between the vectors of the
middle and the short side: $`k_l^2 = k_m^2 + k_s^2 + 2 k_m k_s \cos\theta`$
gives $`\cos\theta = v + u (v^2 - 1)/2`$.

**Example.** $`r = 0.1`$ h/Mpc, $`u = 0.5`$ and $`v = 0.5`$ give
$`k_m = 0.1`$, $`k_s = 0.05`$ and $`k_l = 0.1 + 0.5 \times 0.05 = 0.125`$
h/Mpc. Then $`\cos\theta = 0.5 + 0.25 \times (0.25 - 1) = 0.3125`$, and
$`0.01 + 0.0025 + 2 \times 0.1 \times 0.05 \times 0.3125 = 0.015625 = 0.125^2`$.

The first two tests need NumPy and `cudeft` only.

**`test_tree_bispectrum_matches_cudeft_and_caches`**

- What it proves: at 315 ordinary triangles, the table holds the value of
  `b_mmm(..., term="0")` for the right triangle at the right place. The table
  grows as $`D(z)^4`$, and its cache passes A → A → B → A.
- The grid: 6 redshifts, 32 values of $`\ln r`$ from −18 to 12, 25 of
  $`\ln u`$ from −24 to 0, and 9 of $`v`$, with the default growth mode
  `"factorized"`, $`B(z) = D(z)^4 B(0)`$.
- The layout: one flat float64 array of 6 × 32 × 25 × 9 = 43,200 finite
  numbers in C order. The element $`(i_z, i_r, i_u, i_v)`$ is at
  $`((i_z \cdot 32 + i_r) \cdot 25 + i_u) \cdot 9 + i_v`$, so $`v`$ changes
  fastest. For example, $`(1, 0, 0, 0)`$ is at 7200.
- The checks:
  - at $`z = 0`$, the 315 triangles with $`-5 \le \ln r \le 2`$ and
    $`-4 \le \ln u \le 0`$ (7 × 5 × 9) agree with `b_mmm` within
    $`10^{-11}`$ relative;
  - $`\ln B(z) - \ln B(0) = 4 \ln D(z)`$ within $`10^{-12}`$, with
    $`\ln D`$ interpolated linearly in $`z`$;
  - the cache: mutating `log_bispectrum` and `metadata` of A does not affect a
    second call of A, which returns a fresh copy (`hits == 1`) matching the
    original bits. B, with $`1.25\, P_\mathrm{lin}`$, is a miss (`misses == 2`)
    and gives $`\ln B`$ larger by $`2 \ln 1.25`$ within $`10^{-11}`$. A again
    recomputes (`misses == 3`) identically to the first A;
  - the log-space corner evaluator `_eval_corner_chunk` agrees within
    $`10^{-11}`$ with `b_mmm` on 24 moderate triangles.

**`test_tree_bispectrum_evolving_matches_factorized`**

- What it proves: the two growth modes agree when the linear spectrum grows as
  $`D(z)^2`$. `"factorized"` multiplies $`B(0)`$ by $`D(z)^4`$, and
  `"evolving"` reads $`P_\mathrm{lin}(z, k)`$ at each redshift.
- How: tables with $`P_\mathrm{lin}(z, k) = D(z)^2 P_\mathrm{lin}(0, k)`$ at
  16 redshifts, and a grid of 5 redshifts from 0 to 1.5. The two tables of
  $`\ln B`$ must agree within $`10^{-11}`$.

**`test_cudeft_bispectrum_get_cobaya_class_does_not_shadow_import`**

- What it proves: in a fresh Python subprocess, calling
  `cudeft.theory.cudeft_bispectrum.get_cobaya_class()` leaves the package
  attribute `cudeft_bispectrum` bound to the class itself rather than the
  submodule. pytest skips it without Cobaya.

**`test_cobaya_cudeft_bispectrum_class_route`**

- What it proves: Cobaya loads `cudeft_bispectrum` via the YAML `class:` import
  path with `stop_at_error: True` and delivers finite `matter_bispectrum` and
  `matter_bispectrum_background` products. pytest skips it without Cobaya or
  CAMB.

**`test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf`**

- What it proves: Cobaya runs `cudeft_bispectrum` with CAMB (`stop_at_error:
  True`) and hands its `native` table directly to
  `cosmolike_core.raw.threepcf.physics_model_notebook_with_bispectrum`,
  checking that `matter_notebook(component=0)` returns finite positive values
  on two triangles. pytest skips the test cleanly without Cobaya, CAMB or
  `cosmolike_core`.

## The Roman helpers: test_roman_eft_helpers.py <a name="roman_tests"></a>

The Roman example forecasts the cosmic shear of the Roman Space Telescope
([python/examples/roman_eft/README.md](../python/examples/roman_eft/README.md)).
This file tests the functions of `python/cudeft/theory/ir_resummation.py`,
which the blocks and the Roman example use, and the Fisher and shear helpers
of `python/examples/roman_eft/roman_eft_common.py`, which the Roman example
uses. Without SciPy, pytest skips the whole file. It calls no loop integral.

This section explains the five tests of `ir_resummation.py`, and the next one
the three of `roman_eft_common.py`.

**`test_bspline_partition_of_unity_and_invertibility`**

- What it proves: the 9 cubic B-splines $`B_j(z)`$ of `bspline_basis` on
  $`0 \le z \le 4`$, smooth functions made of cubic pieces, sum to 1 within
  $`10^{-13}`$ at 201 redshifts, are never below $`-10^{-15}`$, and vanish at
  $`z = -0.5`$, 4.1 and 10.
- The 9 × 9 matrix $`B_j(z_i)`$ at $`z_i`$ = 0, 0.5, ..., 4 has a condition
  number (largest over smallest singular value) below 100. So the values of a
  sum $`\sum_j c_j B_j(z)`$ at these redshifts fix its coefficients.

**`test_eh_nowiggle_independent_and_units`**

- What it proves: `eh_nowiggle` matches an independent implementation of
  Eisenstein & Hu (1998) Eqs. (26)–(31) within $`10^{-13}`$ relative, with
  $`0.43\, k_\mathrm{phys}\, s_\mathrm{Mpc} = 0.43\, k_h\, h\, s_\mathrm{Mpc}`$
  placing the $`\Gamma_\mathrm{eff}`$ bend at $`k = 0.0230`$ h/Mpc (not
  $`0.0155`$ h/Mpc).

**`test_nowiggle_and_ir_damping_behavior`**

- What it proves: `nowiggle_spectrum` suppresses 6% BAO wiggles on three
  distinct smooth baselines — `eh_nowiggle`, a warped non-EH spectrum
  $`P_\mathrm{EH}(k)\,[1 + 0.12\,k/(0.15 + k)]`$ (both below 0.25 of the input
  amplitude), and an independent BBKS+Sugiyama spectrum (below 0.40) — and
  joins $`P_\mathrm{lin}`$ continuously at $`k = 1.0`$ h/Mpc without a step.
- For `ir_damping_sigma2`, it verifies $`\Sigma^2(0)`$ against a 50,000-point
  trapezoidal quadrature using `scipy.special.spherical_jn` within $`10^{-6}`$
  relative, and checks the small-$`x`$ Taylor branch ($`r_\mathrm{BAO} = 0.01`$
  Mpc/h) against `spherical_jn` within $`10^{-9}`$ relative. It also checks
  `ir_resum_piece` on a wiggle-free spectrum and monotonic damping
  $`\mathcal{D}_0 \le \mathcal{D}_1 \le \mathcal{D}_2`$.

**`test_counterterm_exact_linear_recovery`**

- What it proves: `fit_background_counterterms` with `lam=0` recovers known
  counterterms within $`10^{-10}`$ at one loop and $`10^{-8}`$ at two loops,
  each of the five templates of `counterterm_templates` matches its explicit
  closed-form formula within $`10^{-14}`$ (including the factor 0.5 on
  `p_quad_cudeft` and the factor $`10^3`$ on `c_bar_stoch`), and
  `assemble_eft_pk` matches the explicit linear combination within $`10^{-14}`$.

**`test_uv_completion_continuity`**

- What it proves: `apply_uv_completion` keeps the EFT spectrum bit for bit up
  to the join that it receives. Above it, it gives $`A(z) P_\mathrm{UV}`$, with
  $`A(z)`$ constant within $`10^{-14}`$ and equal within $`10^{-13}`$ to the
  ratio of the two spectra at the join. The producer passes the join
  $`k_\mathrm{UV}/D(z)`$; the test passes $`0.5/D`$, with $`D`$ = 1 and 0.6.

## The Fisher and shear helpers: test_roman_eft_helpers.py <a name="fisher_tests"></a>

The last three tests of `test_roman_eft_helpers.py` check the Fisher, shear and
covariance-cache helpers of `python/examples/roman_eft/roman_eft_common.py`.

**`test_eq86_fom_diagnostic_exact_small_noise`**

- The Fisher matrix. With $`J`$ the derivatives of the data with respect to
  the parameters and $`\Sigma`$ the covariance of the data (not the damping
  scale above), $`F = J^T \Sigma^{-1} J`$. With the Gaussian priors on its
  diagonal, its inverse $`C`$ is the forecast covariance of the parameters,
  and $`\sigma_j^2 = C_{jj}`$. The figure of merit (FoM) of a pair is
  $`[\det C_w]^{-1/2}`$, with $`C_w`$ the 2 × 2 block of $`C`$ of the pair.
- The noise. Noise of the model, of whitened length $`\hat\sigma_j`$ in one
  evaluation (next test), in a five-point derivative with the step $`s_j`$,
  adds on average $`a_j = (130/144)(\hat\sigma_j/s_j)^2`$ to $`F_{jj}`$. The
  factor $`130/144 = (1 + 64 + 64 + 1)/12^2`$ comes from the weights of the
  derivative (next test).
- The estimate. To first order the FoM rises by
  $`\delta \ln \mathrm{FoM} \approx \frac{1}{2} \sum_j R_j^2 a_j \sigma_j^2`$,
  equation (5) of the Roman README, where $`R_j^2`$, from 0 to 1, is the
  share of the variance of parameter $`j`$ that the pair explains.
- The criterion asks for $`\sum_j R_j^2 a_j \sigma_j^2 < 10^{-2}`$, a
  predicted inflation below 0.5%: the limit that the Roman README states after
  its equation (5)
  ([Estimating derivative noise and FoM inflation](../python/examples/roman_eft/README.md#fom_math)).
- What it proves: for 4 parameters with the pair $`(w_0, w_a)`$, named `w` and
  `wa` in the test, each column's $`a_j`$ equals
  $`(130/144)(\hat\sigma_j/s_j)^2`$ for the five-point stencil and
  $`(1/2)(\hat\sigma_j/s_j)^2`$ for the three-point stencil within $`10^{-13}`$
  relative, and the first-order estimate equals the exact
  $`\ln[\mathrm{FoM}(F + \mathrm{diag}(a))/\mathrm{FoM}(F)]`$ within
  $`10^{-3}`$ relative.
- It also checks that $`R_j^2 = 1`$ for `w` and `wa`, that every $`R_j^2`$
  lies in [0, 1], that the column of `m1` (no noise, as an analytic
  derivative) has $`a_j = 0`$, and that the criterion passes.

**`test_stencils_and_shear_calibration_jacobian`**

- The stencils, with the step $`s = 0.05`$ ($`\varepsilon_j`$ in the Roman
  README, `h` in the test), on the quartic
  $`f(x) = 1 + 2x + 3x^2 - 4x^3 + 5x^4`$. `five_point_derivative`,
  $`[f(-2s) - 8f(-s) + 8f(s) - f(2s)]/(12s)`$, is exact up to degree 4 and
  must give $`f'(0) = 2`$.
- `fourth_difference`, $`f(-2s) - 4f(-s) + 6f(0) - 4f(s) + f(2s)`$, must give
  $`24 s^4`$ times the coefficient of $`x^4`$, $`120 s^4 = 7.5 \times 10^{-4}`$.
- The noise. `whitened_fourth_diff_noise` gives
  $`\hat\sigma = |L^{-1} \Delta^4 \mathbf{m}|/\sqrt{70}`$, with $`L`$ the
  Cholesky factor of $`\Sigma`$, the lower-triangular matrix with
  $`\Sigma = L L^T`$. Independent noise passes the fourth difference with the
  factor $`1 + 16 + 36 + 16 + 1 = 70`$. With $`\Delta^4 \mathbf{m} = (2, 0)`$
  and $`L = \mathrm{diag}(2, 2)`$ it must give $`1/\sqrt{70}`$.
- The shear calibration. Cosmic shear is the correlation of the shapes of
  galaxies, which weak lensing distorts. The data hold its two correlation
  functions $`\xi_+`$ and $`\xi_-`$ for the 36 pairs of 8 redshift bins at 15
  angles, 1080 numbers. A bias $`m_i`$ of each bin multiplies the pair
  $`(i, j)`$ by $`(1 + m_i)(1 + m_j)`$.
- The derivatives of `shear_calibration_jacobian` with respect to the 8 biases
  must agree within $`10^{-9}`$ relative with central differences of step
  $`10^{-6}`$, exact up to rounding because the data are quadratic in the
  biases.

**`test_covariance_cache_rejects_stale_or_untagged_file`**

- What it proves: `compute_roman_shear_covariance` raises `ValueError` when a
  cached `.npz` file lacks `cache_meta_sha256` or holds a digest that does not
  match the requested cosmology, survey constants, angular binning and
  `source_nz`.

# The data of the tests <a name="data"></a>

Most tests of `test_cudeft.py` use the linear spectrum of `smooth_spectrum`.
The reference tests also read `tests/data/reference.txt`, and
`test_values_at_a_fixed_number_of_samples` reads `tests/data/fixed_samples.txt`.
The tests of the other three files build their inputs themselves.

## The linear spectrum smooth_spectrum <a name="spectrum"></a>

The linear spectrum of the tests is a formula, not a file. `smooth_spectrum`
evaluates

```math
P(k) = A\, k^{0.96}\, T(k)^2 ,
\qquad (3)
```

with $`A = 2 \times 10^6`$ and the fitting formula of the transfer function
$`T`$ of cold dark matter without baryons of ApJ 304, 15 (1986), "The
statistics of peaks of Gaussian random fields", for the shape parameter
$`\Gamma = 0.2`$. The spectrum has no baryon oscillations, so the quadrature
of `one_loop` converges fast.

- 512 rows from $`k = 10^{-5}`$ to $`100`$ h/Mpc, beyond every momentum that
  the checks of the code read: from $`2.5 \times 10^{-5}`$ h/Mpc, a quarter of
  the smallest loop momentum, to four times the longest open momentum
  $`k + 2\Lambda`$, at most 83 h/Mpc in the tests;
- evenly spaced in $`\ln k`$, with the step
  $`\Delta \ln k = \ln(10^7)/511 = 0.0315`$;
- the function returns $`\ln k`$ [h/Mpc] and $`\ln P`$ [(Mpc/h)³], the
  arguments `log_klin` and `log_plin` of `p_mm` and `b_mmm`.

The file evaluates the formula once, when pytest imports it, into the arrays
`LOG_K` and `LOG_P`. The function `linear(k)` interpolates them with
`np.interp`: straight lines of $`\ln P`$ against $`\ln k`$, the rule of the
package, so the formulas of the tests and the package see the same $`P(k)`$.

## The reference values reference.txt <a name="reference"></a>

`tests/data/reference.txt` is a text file with 21 values: the terms of `p_mm`
and `b_mmm` for the spectrum `smooth_spectrum` and the cutoff 10 h/Mpc. `cudeft`
computed them on the processor, each integral with a requested relative error
10 to 200 times smaller than the $`2 \times 10^{-3}`$ of the tests (Table 4).
The repository holds no program that writes the file.

A comparison with these values therefore finds a change of the results, and
checks that a run with the errors of the tests agrees with a run with much
smaller errors. It cannot find an error that the code already had when the
file was written.

Only the one-loop terms of `p_mm` also have an independent value at these
rows, the quadrature of [`test_one_loop_against_the_textbook`](#known_values).
The terms `"0"` and `"soundspeed"` have one at another triangle
(`test_bispectrum_at_tree_level`).

Lines that start with `#` explain the file. Every other line is one value,
with 7 columns separated by spaces:

```text
p_mm 1 0.05 - - -3.019679915332e+02 1e-05
b_mmm 1 0.12 0.15 1.8 1.727591846245e+07 0.0001
```

- the function, `p_mm` or `b_mmm`, and the term;
- three columns: for `p_mm`, $`k`$ [h/Mpc] and two dashes; for `b_mmm`,
  $`k_1`$ and $`k_2`$ [h/Mpc] and the angle between the vectors
  $`\mathbf{k}_1`$ and $`\mathbf{k}_2`$ [rad];
- the value, in (Mpc/h)³ for `p_mm`, in (Mpc/h)⁶ for the terms `"0"` and `"1"`
  of `b_mmm`, and in (Mpc/h)⁴ for its shapes `"soundspeed"` and `"quad1"` to
  `"quad3"`;
- the requested relative error `epsrel` of the value, 0 for a term without
  an integral.

The second row above is the one-loop bispectrum of the triangle
$`k_1 = 0.12`$, $`k_2 = 0.15`$ h/Mpc at the angle 1.8 rad, so
$`k_3 = 0.169`$ h/Mpc. Its limit in the test is
$`5 \times (2 \times 10^{-3} + 10^{-4}) \times 1.728 \times 10^7 = 1.81 \times 10^5`$
(Mpc/h)⁶.

**Table 4.** The rows of `reference.txt`.

| Function | Term | Wavenumbers or triangles | `epsrel` |
| --- | --- | --- | --- |
| `p_mm` | `"1"`, `"quad"` | k = 0.05, 0.1, 0.2 h/Mpc | 10⁻⁵ |
| `p_mm` | `"2"` | k = 0.05, 0.1, 0.2 h/Mpc | 2×10⁻⁴ |
| `b_mmm` | `"1"` | (0.08, 0.08, 2.0 rad) and (0.12, 0.15, 1.8 rad) | 10⁻⁴ |
| `b_mmm` | `"0"`, `"soundspeed"`, `"quad1"`, `"quad2"`, `"quad3"` | the same two triangles | 0 |

`reference_cases` reads the file into a dictionary with one entry for each
function and term, and `assert_reference` computes all rows of an entry in
one call. The values belong to `smooth_spectrum` and the cutoff 10 h/Mpc: a
change of either needs new reference values. No program of the repository
computes them, and the file does not record the `n_calls` of its integrals.

## The values of fixed samples fixed_samples.txt <a name="fixed_samples"></a>

`tests/data/fixed_samples.txt` has 25 values in the same columns, but the last
column is `n_calls`. The values come from 4 calls, one for each function and
term, with that `n_calls`, `epsrel=1e-12` and `epsabs=0`. No integral reaches
this error, so each call stops at its largest number of samples, and `n_calls`
alone fixes the samples. No program of the repository writes this file either.

These values are not more accurate than those of `reference.txt`: they contain
the statistical error of their samples. Their use is the comparison of two
versions of the code on the same samples. The samples follow the lattice, the
rounds and the **importance grid**, the map that moves the samples to where
the integrand is large ([source/README.md](../source/README.md#grid), section
The importance grid).

Why a limit, if the same samples give the same bits: the bits hold on one
installation only. Another processor, compiler or mathematical library can
round differently, so the test asks for agreement up to rounding. The rows
reach these parts of the code:

- Vectors. The processor computes in **vectors**: groups of four 64-bit or
  eight 32-bit numbers, the **lanes**, that the code computes together, with
  one instruction on x86 ([source/README.md](../source/README.md#vectors),
  section Vectors of four and eight numbers).
- At one loop and for the bispectrum, the limit of samples is `n_calls` × 64,
  shared by the 16 replicates, so a replicate ends at 4 `n_calls` points. The
  processor divides each round into 16 parts. The `n_calls` 262,147 and
  524,291 are 3 above the least limits, so they set the samples. They are no
  multiple of 16, so some parts end with a vector of samples that is not full.
- The two-loop rows form two buckets. The five wavenumbers up to 0.03 h/Mpc
  have $`\Lambda/k`$ above 250 (`MAX_CUTOFF_F32` of `source/batch.c`) and use
  64 bits only, with the limit $`10^{-6}`$.
- The nine from 0.05 h/Mpc use the mixed sum of 32 and 64 bits
  ([source/README.md](../source/README.md#mixed), section The mixed 32-bit and
  64-bit calculation). Their limit is $`10^{-5}`$, because their values depend
  on the rounding of the 32-bit numbers.
- The code puts one wavenumber of a bucket into each lane of a vector. Five
  wavenumbers are one vector of four 64-bit lanes and one more, and nine are
  one vector of eight 32-bit lanes and one more. So both loops over the
  wavenumbers run (`add_block` and `add_last` of `source/batch_samples.h`).

**Table 5.** The rows of `fixed_samples.txt`.

| Function | Term | Wavenumbers or triangle | `n_calls` |
| --- | --- | --- | --- |
| `p_mm` | `"1"`, `"quad"` | k = 0.05, 0.1, 0.15, 0.2, 0.3 h/Mpc | 262,147 |
| `p_mm` | `"2"` | k = 0.01, 0.015, 0.02, 0.025, 0.03 h/Mpc (64 bits) and 0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.14, 0.16, 0.19 h/Mpc (mixed) | 32,768 |
| `b_mmm` | `"1"` | (0.12, 0.15, 1.8 rad) | 524,291 |

## The choice of the default accuracy <a name="settings"></a>

pytest does not run the files of `tests/settings/`, because their names do not
start with `test_`.

They chose the default `epsrel` and `epsabs` of `p_mm` and `b_mmm`, the
default `n_calls` of `b_mmm` and of the term `"2"` of `p_mm` (the terms `"1"`
and `"quad"` keep 100,000), and the settings of CAMB in the examples
(`matter_spectra` of `python/examples/camb_spectrum.py`). The section
[How the default accuracy was chosen](../README.md#default_accuracy) of the
main README explains the choice.

- [region.py](settings/region.py) defines the cosmologies. The forecast of
  `fisher_lsst_y1.txt` for the first year of the Legacy Survey of Space and
  Time (LSST Y1), times priors from Planck (widened five times) and from
  big-bang nucleosynthesis, gives a Gaussian posterior of five parameters.
- Its 95% region is the ellipsoid that holds 95% of the probability.
  `region.py` draws 100 cosmologies of this region. It needs NumPy only.
- It also draws broad cosmologies: `As_1e9`, `ns`, `H0` and `omegam` uniform
  in the range of the priors of the analysis, and $`\Omega_b h^2`$ from the
  Gaussian prior of big-bang nucleosynthesis. `mcmc_settings.py` keeps the
  first 25 whose $`\sigma_8`$, the standard deviation of the linear density
  contrast in spheres of radius 8 Mpc/h at $`z = 0`$, lies from 0.6 to 1.0.
- [fisher_lsst_y1.txt](settings/fisher_lsst_y1.txt) is the forecast of LSST
  Y1: for `As_1e9`, `ns`, `H0`, `omegab` and `omegam`, the center, the range of
  the priors of the analysis, and the covariance, from the inverse of a Fisher
  matrix of 27 parameters.
- [mcmc_settings.py](settings/mcmc_settings.py) computes each candidate and a
  reference with much smaller errors. For `p_mm` and `b_mmm` it chooses the
  first candidate whose largest error is below 0.1%, and which stops no
  integral at the largest number of samples, at each of the 100 cosmologies.
  For CAMB it tests every tenth of them, 10 cosmologies, with the error limit
  only. It needs CAMB, from the extra `examples`.
- `mcmc_settings.py` runs on the GPU by default, because it computes many
  two-loop spectra; the option `--device cpu` runs it on the processor. It
  writes `candidates.txt` and `points.txt` directly into `tests/settings/`.
- [candidates.txt](settings/candidates.txt), one row for each candidate, and
  [points.txt](settings/points.txt), one row for each cosmology, are its
  results. The chosen rows of `candidates.txt` have 1 in the last column.
  `test_defaults_are_the_chosen_settings` reads this file.
- [plot_mcmc_settings.py](settings/plot_mcmc_settings.py) draws the three
  figures `mcmc_region.png`, `mcmc_choice.png` and `mcmc_accuracy.png` from the
  two files of its own folder. It needs NumPy and matplotlib, but neither CAMB
  nor a GPU.

# Appendices about failures <a name="appendix_failures"></a>

## :interrobang: FAQ: Can a test fail by chance? <a name="chance"></a>

On one installation, no. The seeds are fixed, so each run on the processor
computes the same numbers, and a failure repeats in every run. The results of
the GPU change from run to run by more than rounding, but far below every
limit ([The GPU](#gpu)).

A failure by chance needs a new draw of samples. A change of the code draws
new samples if it moves the lattice, the importance grid, the rounds or the
buckets. The tests within the requested errors then compare new numbers.

Limit (2) is at least 5 standard errors. One number exceeds it with a
probability below $`1.6 \times 10^{-4}`$, the tail of Student's t distribution
with 15 degrees of freedom for an error from 16 replicates (a Gaussian gives
$`5.7 \times 10^{-7}`$). The tests compare 11 integrals with limit (2) on the
processor, so a new draw fails one of them with a probability below
$`2 \times 10^{-3}`$.

The two causes of a failure differ in one property:

- a fluctuation changes with the samples, so a smaller `epsrel` gives a
  distance of about one error;
- a wrong kernel or factor shifts the result by a fixed amount, so the
  distance stays when the errors shrink.

**Step :one:** Run the failed test alone. The option `-l` prints the local
variables of the test, among them the values and the expected values.

```bash
python -m pytest tests/test_cudeft.py::test_reference_values -l
```

**Step :two:** Compute the failed case again in Python, at the root of the
repository, with an `epsrel` ten times smaller and a higher limit of samples:
`n_calls=40000000`, twice the default of the term `"2"` of `p_mm`. The lines
below take the case `p_mm-2`. Set `name` and `term` to those of the failed
case, such as `"b_mmm"` and `"1"`; the branch for `b_mmm` passes the three
columns of a triangle, as `assert_reference` does.

```python
import numpy as np
import cudeft
from tests.test_cudeft import CUTOFF, LOG_K, LOG_P, reference_cases

name, term = "p_mm", "2"  # the failed case
rows = reference_cases()[(name, term)]
logk1 = np.log([float(row[0]) for row in rows])
options = dict(epsrel=2.0e-4, epsabs=0.0, n_calls=40000000, device="cpu")
if "p_mm" == name:
    value = cudeft.p_mm(logk1, LOG_P, LOG_K, CUTOFF, term, **options)
else:
    logk2 = np.log([float(row[1]) for row in rows])
    angle = [float(row[2]) for row in rows]
    value = cudeft.b_mmm(logk1, logk2, angle, LOG_P, LOG_K, CUTOFF, term,
                         **options)
expected = np.array([row[3] for row in rows])
print((value - expected)/np.abs(expected))  # relative distance of each row
```

`tests.test_cudeft` imports the test file as a module; it also needs pytest.

**Step :three:** Compare. A relative distance that shrinks towards the
`epsrel` of the reference means a fluctuation. A distance that stays means a
wrong result: see
[FAQ: What does a failure after a change of the code mean?](#after_change).

## :interrobang: FAQ: What does a failure after a change of the code mean? <a name="after_change"></a>

**Step :one:** Install the package again. The tests import the installed
package, so without this step they test the code before the change. On a
computer with a GPU, put `CUDEFT_GPU=ON` in front of the command, or the new
build has no GPU code.

```bash
python -m pip install .
```

**Step :two:** Run the failed test alone, with its local variables. Replace
the file and the name with those of the failed test.

```bash
python -m pytest tests/test_cudeft.py::test_bispectrum_at_tree_level -l
```

**Step :three:** Look up the failed test in Table 6, and read its section in
[The tests, group by group](#tests) or
[The tests of the theory blocks and of the Roman helpers](#theory_tests).

**Table 6.** What a failure points to, test by test.

| Failed test | What the change broke |
| --- | --- |
| `test_one_loop_against_the_textbook` | a one-loop kernel F₂ or F₃, a factor, the region of the open momentum k − q (the argument of the second spectrum), or the range of the loop momenta |
| `test_cutoff_against_the_textbook` | the cutoff on its way from `p_mm` to the samples |
| `test_bispectrum_at_tree_level` | F₂, a factor of `cudeft_eval_bispec_tree`, or the triangle (`cudeft_make_triangle` in `source/structs.c`), for example an inner angle in place of the angle between the vectors k₁ and k₂ |
| `test_reference_values` | a kernel, a factor or a term; or a new draw of samples that fails by chance |
| `test_values_at_a_fixed_number_of_samples` | the lattice, the importance grid, the rounds, the lanes of a vector, a sample that counts twice or not at all, or the arithmetic of a kernel. A change that draws other samples on purpose needs new values in `fixed_samples.txt` |
| `test_reference_values_on_the_gpu` | the GPU code of `source/cuda/` ([source/cuda/README.md](../source/cuda/README.md)); or a new draw of samples that fails by chance |
| `test_threads_and_repeated_calls` | the order of a sum, a value kept from one call to the next, memory read before it is written, or a crash at the exit of Python |
| `test_order_and_types_of_the_inputs` | the buckets, the copies of the inputs in `python/cudeft/__init__.py`, or the copy of the result |
| `test_more_wavenumbers_than_one_bucket_holds` | the division into buckets (`cudeft_make_buckets` of `source/batch.c`), or the places of their results |
| `test_bound_threads_next_to_camb` | `_load_compiled_module` or `_openmp_cores` of `python/cudeft/__init__.py`: one of the two packages would run all its threads on one core |
| `test_wrong_arguments` | a check of `python/cudeft/__init__.py`, `source/structs.c` or `source/batch.c`, or the text of its message |
| `test_tables_with_steep_rows` | `check_spectrum` of `source/structs.c` or `table_init` of `source/batch.c` |
| `test_spectrum_that_climbs_beyond_its_rows` | `check_continuation` of `source/structs.c`, the momenta that the checks of a request give it, or the rows before the input in `table_init` of `source/batch.c`: a call could return infinite numbers or NaN |
| `test_compiled_module_checks_the_lengths` | `check_length` of `source/loops_wrapper.cpp` |
| `test_warning_above_the_allowed_error` | the count of the integrals above their allowed error, or `cudeft_warn_missed` of `source/batch.c` |
| `test_default_number_of_samples` | a default of `n_calls` in `python/cudeft/__init__.py`, or a given `n_calls` that is not used |
| `test_defaults_are_the_chosen_settings` | a default of the accuracy in `python/cudeft/__init__.py`, without a new run of `settings/mcmc_settings.py` |
| `test_default_accuracy_at_a_zero` | the default `epsabs` of `p_mm`, the allowed error in `source/batch.c`, or a change of the two-loop term that moved its zero away from 0.5672 h/Mpc |
| `test_squeezed_triangle_on_the_gpu` | the limits of the hard samples of the bispectrum (`HARD_*` of `source/cuda/structs_cuda.h`) |
| `test_eft_power_producer_1loop_2loop_and_two_level_cache` | the keys, lookup order or copies of the two caches of `EFTPowerProducer`, the one- or two-loop path, direct `p_mm` parity, `k_lin_h` step-drift or `k_uv` checks, or the check of the sign (`python/cudeft/theory/cudeft_pk/model.py`) |
| `test_eft_power_producer_2loop_spline_and_pca` | the two-loop path, IR resummation, `"spline"` or `"pca"` mode, background fit, or `PowerSpectrumInterpolator` unit conversion |
| `test_cudeft_pk_get_cobaya_class_does_not_shadow_import` | `get_cobaya_class()` attribute binding in `python/cudeft/theory/cudeft_pk/__init__.py` |
| `test_cobaya_cudeft_pk_eft_power_and_baryon_suppression` | the requirements, units, `eft_Pk_interpolator` or `baryon_suppression` products of `python/cudeft/theory/cudeft_pk/cudeft_pk.py` |
| `test_cobaya_cudeft_pk_2loop_class_route_and_multi_likelihood` | two-loop `class:` loading, multi-likelihood `baryon_suppression` merging/conflict checks, or `zmax > spline_zmax` rejection in `cudeft_pk.py` |
| `test_tree_bispectrum_matches_cudeft_and_caches` | the triangles of the grid, the log-space corner evaluator, the layout of the table, the growth factor, or the cache isolation of `TreeBispectrumProducer` (`python/cudeft/theory/cudeft_bispectrum/model.py`) |
| `test_tree_bispectrum_evolving_matches_factorized` | the rows of P_lin(z, k) that the mode `"evolving"` reads |
| `test_cudeft_bispectrum_get_cobaya_class_does_not_shadow_import` | `get_cobaya_class()` attribute binding in `python/cudeft/theory/cudeft_bispectrum/__init__.py` |
| `test_cobaya_cudeft_bispectrum_class_route` | `class:` loading of `python/cudeft/theory/cudeft_bispectrum/cudeft_bispectrum.py` |
| `test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf` | `python/cudeft/theory/cudeft_bispectrum/cudeft_bispectrum.py`, or the table that cosmolike-core reads |
| `test_bspline_partition_of_unity_and_invertibility` | `bspline_basis` of `python/cudeft/theory/ir_resummation.py` |
| `test_eh_nowiggle_independent_and_units` | `eh_nowiggle` or its sound-horizon unit conversion in `python/cudeft/theory/ir_resummation.py` |
| `test_nowiggle_and_ir_damping_behavior` | `nowiggle_spectrum`, `ir_damping_sigma2`, `ir_damping_factor` or `ir_resum_piece` of the same file |
| `test_counterterm_exact_linear_recovery` | `fit_background_counterterms`, `counterterm_templates` or `assemble_eft_pk` of the same file |
| `test_uv_completion_continuity` | `apply_uv_completion` of the same file |
| `test_eq86_fom_diagnostic_exact_small_noise` | `eq86_fom_diagnostic` of `python/examples/roman_eft/roman_eft_common.py` |
| `test_stencils_and_shear_calibration_jacobian` | `five_point_derivative`, `fourth_difference`, `whitened_fourth_diff_noise` or `shear_calibration_jacobian` of the same file |
| `test_covariance_cache_rejects_stale_or_untagged_file` | `cache_meta_sha256` verification in `compute_roman_shear_covariance` of the same file |

## :interrobang: FAQ: Why does pytest skip some tests? <a name="skipped"></a>

A test needs a device or a package that this installation may not have.
`pytest.mark.skipif` and `pytest.importorskip` then skip it. When
`pytest.importorskip` stands at the top of a file, it skips the whole file, and
pytest counts the file as one skipped entry. Table 7 lists the causes; the
option `-rs` of [Running some tests](#some_tests) prints the reasons.

**Table 7.** What pytest skips.

| Cause | Skipped | Reason |
| --- | --- | --- |
| no GPU, or no GPU code | the 4 cases of `test_reference_values_on_the_gpu` and `test_squeezed_triangle_on_the_gpu` | `no GPU` |
| a Mac | the 2 cases of `test_bound_threads_next_to_camb` | `threads are not bound here` |
| no CAMB | the 2 cases of `test_bound_threads_next_to_camb`, and the 4 Cobaya+CAMB tests | `could not import 'camb'` |
| no Cobaya | the 3 Cobaya tests of `test_theory_eft_pk.py` and the 3 of `test_theory_bispectrum.py` | `could not import 'cobaya'` |
| no `cosmolike_core` | `test_cobaya_cudeft_bispectrum_and_cosmolike_threepcf` | `could not import 'cosmolike_core'` |
| no SciPy | the files `test_theory_eft_pk.py` and `test_roman_eft_helpers.py`, one entry each | `could not import 'scipy'` |

**Example.** The installation of the main README adds CAMB and SciPy, with the
extra `examples`, but not Cobaya or `cosmolike_core`. On Linux without a GPU,
pytest then skips the 5 GPU tests and the 6 Cobaya tests, and runs the other 59
of the 70. With Cobaya as well (Step :one: of [Running the tests](#running)),
it skips the 5 GPU tests and the 1 `cosmolike_core` test. On a Mac without a
GPU and without Cobaya, it also skips the 2 cases of
`test_bound_threads_next_to_camb`, and runs 57.

The GPU tests run only if `cudeft.has_gpu()` returns `True`. It needs two
things: the package was installed with `CUDEFT_GPU=ON`, and CUDA finds a GPU
when pytest starts. The steps below make the GPU tests run.

**Step :one:** List the GPUs that the computer has. The program `nvidia-smi`
comes with the NVIDIA driver.

```bash
nvidia-smi -L
```

**Step :two:** Show the GPUs to the programs of this terminal again, if the
variable `CUDA_VISIBLE_DEVICES` hides them.

```bash
unset CUDA_VISIBLE_DEVICES
```

**Step :three:** Install the package with the GPU code, if it has none, as in
the [Installation](../README.md#install) of the main README.

```bash
CUDEFT_GPU=ON python -m pip install .
```

**Step :four:** Run the GPU tests. The word `on_the_gpu` selects the 5 GPU
tests. The shorter `-k gpu` would also select the 2 cases of
`test_wrong_arguments` whose names contain the message `... or 'gpu'`.

```bash
python -m pytest tests -k on_the_gpu
```

# Appendices about running <a name="appendix_running"></a>

## :interrobang: FAQ: What do the words of the last line of pytest mean? <a name="last_line"></a>

- `passed`: every `assert` of the test holds;
- `failed`: an `assert` is false, or the test stops with an exception that it
  does not expect;
- `skipped`: the test does not apply to this installation, such as a GPU test
  without a GPU, or a Cobaya test without Cobaya
  ([FAQ: Why does pytest skip some tests?](#skipped));
- `deselected`: the option `-k` of [Running some tests](#some_tests) leaves
  the test out;
- `warnings`: Python warnings that no test expects; a warning does not fail a
  test;
- `error`: pytest cannot prepare the test, for example when the import of
  `cudeft` fails.

pytest also ends with an exit status, which the command `echo $?` prints: 0 if
no test fails, 1 if a test fails, and 2 if pytest stops before the tests, for
example at an error while it collects them.

## :interrobang: FAQ: How can users choose the number of threads of the tests? <a name="threads"></a>

On the processor, each call of `p_mm` and `b_mmm` uses one thread for each
hardware thread, two on each core with hyperthreading, unless
`OMP_NUM_THREADS` sets another number of threads. OpenMP reads the variable
once in a process, at the latest when it first starts its threads, so set it
before pytest starts.

**Step :one:** Use four threads in this terminal.

```bash
export OMP_NUM_THREADS=4
```

**Step :two:** Run the tests in the same terminal.

```bash
python -m pytest tests
```

Every test then computes on four threads, except
`test_threads_and_repeated_calls`, which starts its own processes with 1, 3
and 8 threads, whatever the value of `OMP_NUM_THREADS`. The results of the
processor have the same digits for any number of threads, so only the time of
the run changes.

## :interrobang: FAQ: Why does pytest report "No module named 'cudeft'"? <a name="no_module"></a>

A possible cause: the active Python has no installed package `cudeft`. The
test files import the package before their first test, so pytest stops while
it collects the tests. It reports an error with
`ModuleNotFoundError: No module named 'cudeft'`, and runs no test.

**Step :one:** Activate the environment of the
[Installation](../README.md#install).

```bash
conda activate cudeft
```

**Step :two:** Check that this Python imports the package.

```bash
python -c "import cudeft"
```

**Step :three:** Run the tests with `python -m pytest`. A bare `pytest`
command can belong to another Python, which does not have the package.

```bash
python -m pytest tests
```
