# The tests of the package

The folder `tests/` holds the tests of the installed package `cudeft`. The
file [test_cudeft.py](test_cudeft.py) contains the tests. The folder
`tests/data/` holds the reference values that some of them read, and
`tests/settings/` the program that chose the default accuracy.

The main README runs the tests once after the installation, in the section
[Checking the installation](../README.md#check). This page explains how to run
them, what each test proves, why it can fail, and what its data contain.

**pytest.** pytest is the Python program that runs the tests. It finds every
function whose name starts with `test_` and calls it. A test passes if its
function returns. It fails at the first `assert` whose condition is false:
the Python statement `assert` stops the function with an `AssertionError`.

# Table of contents
1. [Overview](#overview)
2. [Running the tests](#running)
3. [How the tests compare numbers](#compare)
    1. [Agreement within the requested errors](#within_errors)
    2. [Agreement up to rounding](#rounding)
    3. [Agreement in every digit](#every_digit)
4. [The tests, group by group](#tests)
    1. [Known values](#known_values)
    2. [Digit by digit](#digit_by_digit)
    3. [Arguments](#arguments)
    4. [The GPU](#gpu)
5. [The data of the tests](#data)
    1. [The linear spectrum smooth_spectrum](#spectrum)
    2. [The reference values reference.txt](#reference)
    3. [The values of fixed samples fixed_samples.txt](#fixed_samples)
    4. [The choice of the default accuracy](#settings)

### Common questions raised by developers

6. [Appendices about failures](#appendix_failures)
    1. [FAQ: Can a test fail by chance?](#chance)
    2. [FAQ: What does a failure after a change of the code mean?](#after_change)
    3. [FAQ: Why does pytest skip five tests?](#skipped)
7. [Appendices about running](#appendix_running)
    1. [FAQ: How can users choose the number of threads of the tests?](#threads)
    2. [FAQ: Why does pytest report "No module named 'cudeft'"?](#no_module)

# Overview <a name="overview"></a>

`cudeft` computes each loop integral as an average over samples of the loop
momenta, so each loop integral has a statistical error. The functions `p_mm`
and `b_mmm` return the values only, without the errors. The tests therefore
compare numbers in three ways:

- A loop integral and an independent value agree only within the errors that
  the call requests (`epsrel`). These tests allow a few requested errors.
- A formula without an integral and an independent value of it agree up to
  rounding.
- Two calculations with the same samples must give the same numbers, digit
  by digit.

The samples come from fixed seeds inside the package, so each run on the same
installation computes the same numbers on the processor. A test that passes
once therefore passes in every run on that installation.

Table 1 lists the tests in the order of the file. Some tests have several
**cases**: the line `@pytest.mark.parametrize` above such a test gives a list
of arguments, and pytest runs the test once for each entry. pytest counts each
case as one test, so the file has 52 tests.

**Table 1.** The tests of `test_cudeft.py`.

| Test | Group | Cases | Comparison |
| --- | --- | --- | --- |
| `test_one_loop_against_the_textbook` | [Known values](#known_values) | 6 | within $`2 \times 10^{-3}`$ of the term quad |
| `test_cutoff_against_the_textbook` | [Known values](#known_values) | 1 | within $`2 \times 10^{-3}`$ of the term quad |
| `test_bispectrum_at_tree_level` | [Known values](#known_values) | 1 | relative $`10^{-4}`$ |
| `test_reference_values` | [Known values](#known_values) | 9 | within the requested errors; rounding without an integral |
| `test_values_at_a_fixed_number_of_samples` | [Known values](#known_values) | 4 | relative $`10^{-9}`$; $`10^{-6}`$ or $`10^{-5}`$ at two loops |
| `test_reference_values_on_the_gpu` | [The GPU](#gpu) | 4 | within the requested errors |
| `test_threads_and_repeated_calls` | [Digit by digit](#digit_by_digit) | 1 | every digit |
| `test_order_and_types_of_the_inputs` | [Digit by digit](#digit_by_digit) | 1 | every digit |
| `test_more_wavenumbers_than_one_bucket_holds` | [Digit by digit](#digit_by_digit) | 1 | every digit |
| `test_bound_threads_next_to_camb` | [Digit by digit](#digit_by_digit) | 2 | the number of cores of each OpenMP library |
| `test_wrong_arguments` | [Arguments](#arguments) | 14 | the text of the message or of stderr |
| `test_tables_with_steep_rows` | [Arguments](#arguments) | 1 | relative $`10^{-8}`$ (one loop) and $`10^{-4}`$ (two loops) between two tables |
| `test_spectrum_that_climbs_beyond_its_rows` | [Arguments](#arguments) | 1 | the text of stderr |
| `test_compiled_module_checks_the_lengths` | [Arguments](#arguments) | 1 | the text of the message |
| `test_warning_above_the_allowed_error` | [Arguments](#arguments) | 1 | the text of stderr |
| `test_default_number_of_samples` | [Arguments](#arguments) | 1 | every digit |
| `test_defaults_are_the_chosen_settings` | [Arguments](#arguments) | 1 | the numbers of `candidates.txt` |
| `test_default_accuracy_at_a_zero` | [Arguments](#arguments) | 1 | the text of stderr |
| `test_squeezed_triangle_on_the_gpu` | [The GPU](#gpu) | 1 | relative $`2 \times 10^{-3}`$ to the processor |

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
> run the tests.

**Step :one:** Install pytest, with the bounds of `pyproject.toml`. Choose one
of the two commands.

- pytest alone:

  ```bash
  python -m pip install "pytest>=8,<10"
  ```

- the package and pytest, with the extra `test` of `pyproject.toml`. pip then
  builds and installs the package again.

  ```bash
  python -m pip install ".[test]"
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
`=` signs, such as `47 passed, 5 skipped in 5.17s` on the 64 cores of an Intel
Xeon Platinum 8592+ without a GPU, with `OMP_NUM_THREADS=64`. No test may fail. The
words of the last line mean:

- `passed`: every `assert` of the test holds;
- `failed`: an `assert` is false, or the test stops with an exception that it
  does not expect;
- `skipped`: the test does not apply to this installation, such as a GPU test
  without a GPU ([FAQ: Why does pytest skip five tests?](#skipped));
- `deselected`: the option `-k` of Step :four: leaves the test out;
- `warnings`: Python warnings that no test expects; a warning does not fail a
  test;
- `error`: pytest cannot prepare the test, for example when the import of
  `cudeft` fails.

pytest also ends with an exit status, 0 if no test fails and 1 if a test
fails, which the command `echo $?` prints.

**Step :three:** List the names of all tests and of their cases, without
running them. Each line names one test in the form that Step :four: accepts.

```bash
python -m pytest tests --collect-only -q
```

The name of a case adds its arguments in brackets. For example,
`test_reference_values[p_mm-quad]` is the case of the term `"quad"` of `p_mm`.

**Step :four:** Run some tests only. Choose one of the three commands.

- one test: the file and the test, separated by `::`.

  ```bash
  python -m pytest tests/test_cudeft.py::test_bispectrum_at_tree_level
  ```

- one case of a test. The quotes keep the shell from reading the brackets.

  ```bash
  python -m pytest "tests/test_cudeft.py::test_reference_values[p_mm-quad]"
  ```

- every test whose name contains a word. `-k reference` runs
  `test_reference_values` and `test_reference_values_on_the_gpu`.

  ```bash
  python -m pytest tests -k reference
  ```

**Step :five:** Show why pytest skips tests. The option `-rs` adds one line for
each reason to the summary at the end, such as `SKIPPED [4] ... no GPU`.

```bash
python -m pytest tests -rs
```

If a test fails, see [FAQ: Can a test fail by chance?](#chance) and
[FAQ: What does a failure after a change of the code mean?](#after_change).

# How the tests compare numbers <a name="compare"></a>

A loop integral $`I`$ is finished when the error $`\sigma`$ of its mean is
below its allowed error,

```math
\sigma \le \max\left( \epsilon_\mathrm{rel}\, \lvert I \rvert ,\;
\epsilon_\mathrm{abs}\, P_\mathrm{lin}(k) \right) ,
\qquad (1)
```

for `p_mm` with `epsabs_scale=True`. The arguments `epsrel` and `epsabs` set
$`\epsilon_\mathrm{rel}`$ and $`\epsilon_\mathrm{abs}`$. The tests that
compare values set `epsabs=0`, so `epsrel` decides. The error comes from 16 sets of samples, the **replicates**: each
gives one estimate of the integral, and the scatter of the 16 estimates gives
the error ([source/README.md](../source/README.md#errors), section Replicates
and errors).

The calculation adds samples in rounds until every integral of the call is
finished, or until the number of samples reaches a limit, which the argument
`n_calls` sets. An integral that reaches the limit returns its value, and its
error can then exceed the allowed one. One line on the standard error stream
then counts such integrals of the call
([`test_warning_above_the_allowed_error`](#arguments)). The tests use the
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

**The textbook test.** `test_one_loop_against_the_textbook` uses another
limit: $`2 \times 10^{-3}`$ times the term quad at the same $`k`$. The term
`"1"`, $`P_{22} + P_{13}`$, is a small difference of large terms. At
$`k = 0.1`$ h/Mpc the reference values give $`-36.93`$ (Mpc/h)³ for it and
$`917.5`$ (Mpc/h)³ for quad, so the limit is $`1.83`$ (Mpc/h)³, 5% of the
term. The reason is the reference: the quadrature of `one_loop` computes
$`P_{22}`$ and $`P_{13}`$ separately, each much larger than their sum, so its
error follows the size of $`P_{22}`$, the size of quad. A limit relative
to the sum would be smaller than the error of the quadrature itself.

## Agreement up to rounding <a name="rounding"></a>

**Without an integral.** A term of `b_mmm` other than `"1"` is a formula, and
the reference has $`\epsilon_\mathrm{ref} = 0`$. The two values may then
differ by rounding only: `assert_reference` uses the limit
$`10^{-9} \lvert x_\mathrm{ref} \rvert`$.

**The tree-level test.** `test_bispectrum_at_tree_level` allows the relative
difference $`10^{-4}`$: both sides compute the same formula with the same linear
spectrum, but in another order, so only rounding differs. The limit is far
above the rounding, so the test checks the formula and not the last digits.

## Agreement in every digit <a name="every_digit"></a>

On the processor, the code fixes the order of every sum, so the same samples
give the same digits on any number of threads and in every call
([source/README.md](../source/README.md#bits), section How the bits stay
reproducible). `np.array_equal(a, b)` is true only if the two arrays have the
same shape and every element of `a` equals the same element of `b`. Two equal
64-bit numbers have the same bits, apart from `0.0` and `-0.0`, which count as
equal.

# The tests, group by group <a name="tests"></a>

The test file groups its tests by the property that they protect. Each test
below has three parts: what it proves, how it works, and what a failure means.

## Known values <a name="known_values"></a>

One loop against the textbook, the tree-level bispectrum against $`F_2`$, and
every term against the reference values.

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
- A failure means: a wrong kernel $`F_2`$ or $`F_3`$, a wrong factor, a wrong
  region of the open momentum, or a wrong range of the loop momenta.

**`test_cutoff_against_the_textbook`**

- What it proves: `p_mm` integrates up to the cutoff of the request. All other
  tests of values have the cutoff $`10`$ h/Mpc.
- How: the term `"1"` at $`k = 0.1`$ h/Mpc with the cutoff $`1`$ h/Mpc, against
  `one_loop` with the same cutoff. The limit is that of
  [The textbook test](#within_errors). Between the cutoffs $`1`$ and $`10`$ h/Mpc
  the value changes by 4% of quad, 20 times the limit.
- A failure means: the cutoff of the request does not reach the calculation.

**`test_bispectrum_at_tree_level`**

- What it proves: the terms `"0"` and `"soundspeed"` of `b_mmm` follow the
  formulas
  $`B_\mathrm{tree} = 2 [F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2 + 2\ \mathrm{perms}]`$
  and $`(k_1^2 + k_2^2 + k_3^2) [F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2 + 2\ \mathrm{perms}]`$,
  with $`P_i = P_\mathrm{lin}(k_i)`$.
- How: the triangle $`k_1 = 0.08`$, $`k_2 = 0.15`$ h/Mpc at the angle 1.8 rad
  between the vectors has $`k_3 = 0.153`$ h/Mpc. The test computes $`F_2`$ of
  the three pairs of sides and compares with the relative limit $`10^{-4}`$.
- A failure means: a wrong $`F_2`$, a wrong factor, or a wrong triangle, for
  example an inner angle in place of the angle between $`\mathbf{k}_1`$ and
  $`\mathbf{k}_2`$.

**`test_reference_values`** (9 cases, one for each function and term of
`reference.txt`)

- What it proves: the processor reproduces every row of `reference.txt`:
  the two-loop spectrum, the one-loop bispectrum, and the terms without an
  integral, which the textbook tests do not cover.
- How: one call of `p_mm` or `b_mmm` computes all rows of a case, with
  `epsrel=2e-3` and `device="cpu"`, and `assert_reference` compares them with
  limit (2).
- A failure means: a wrong kernel, factor or term, or a change of the code
  that moves the samples and fails by chance
  ([FAQ: Can a test fail by chance?](#chance)).

**`test_values_at_a_fixed_number_of_samples`** (4 cases: the terms `"1"`, `"quad"`
and `"2"` of `p_mm`, and `"1"` of `b_mmm`)

- What it proves: the code draws the samples that it should, and computes each of
  them, up to rounding. The other tests allow errors near 1%. They cannot see a
  mistake such as a sample that counts twice.
- How: each call asks for `epsrel=1e-12`, which no integral reaches. So it stops at
  its largest number of samples, and `n_calls` alone fixes the samples. The values
  must agree with `fixed_samples.txt` within $`10^{-9}`$ of the value, or
  $`10^{-6}`$ for two loops, whose kernels lose more digits. The `n_calls` of one
  loop and of the bispectrum are no multiple of 16, so some blocks of samples do not
  fill their last vector.
- The two-loop rows form two buckets. The five wavenumbers up to 0.03 h/Mpc have
  a cutoff above $`250\,k`$ and use 64 bits only. The nine from 0.05 h/Mpc use the
  mixed sum of 32 and 64 bits, with the limit $`10^{-5}`$, because their values
  depend on the rounding of the 32-bit numbers. Five and nine wavenumbers fill one
  vector and leave one, so both loops over the wavenumbers run (`add_block` and
  `add_last` of `source/batch_samples.h`).
- What it does not cover: the GPU, whose sums change from run to run, and a looser
  limit for the samples that need 64 bits. With `MIN_SUM2_F32` of `source/batch.c`
  a million times smaller, the few samples concerned change the values by less than
  $`10^{-5}`$, and the test passes.
- A failure means: a change of the lattice, the importance grid or the rounds, a
  sample that counts twice or not at all, or a less accurate kernel.

## Digit by digit <a name="digit_by_digit"></a>

Results that must agree in every bit.

**`test_threads_and_repeated_calls`**

- What it proves: the number of threads and the calls before a call change no
  digit, and Python exits cleanly while it still holds results.
- Why it holds: the processor divides the samples of each replicate into a
  fixed number of parts and adds them in a fixed order, and the package keeps
  no state from one call to the next.
- How: OpenMP, a standard of compiler directives and a run-time library that
  divides loops among threads, reads `OMP_NUM_THREADS` once in a process, at the
  latest when it first starts its threads. The test therefore runs the program
  `PROGRAM` of the file in three new Python processes, with 1, 3 and 8 threads (`run_program`). The program computes a
  case A (a two-loop `p_mm` at 31 wavenumbers and a one-loop `b_mmm` of two
  triangles), then a request with another table, 3 wavenumbers and another
  cutoff, then A again, and saves both A. In every run the second A must equal
  the first, and every run must equal the run on one thread.
- A failure means: a sum whose order depends on the threads, a variable that
  keeps a value from one call to the next, memory that the code reads before
  it writes it, or a crash at the exit of Python (a return code other than 0).

**`test_order_and_types_of_the_inputs`**

- What it proves: the order of the wavenumbers and the types of the inputs
  change no digit.
- How: `p_mm` of the term quad at $`k`$ = 0.3, 0.02, 0.1 and 0.05 h/Mpc, and
  again with the wavenumbers sorted, with $`\ln k`$ of the results and $`\ln P`$
  as Python lists and the table of $`\ln k`$ as a new float64 array. `p_mm`
  groups the sorted wavenumbers into buckets itself
  ([source/README.md](../source/README.md#buckets), section Buckets of
  wavenumbers), so both calls meet the same samples. The result must own its
  memory (`flags.owndata`), and an empty list of wavenumbers must give an empty
  result.
- A failure means: the result depends on the order of the input, a copy of an
  input has another type, or the result is the memory of the compiled module
  and not a copy.

**`test_more_wavenumbers_than_one_bucket_holds`**

- What it proves: the wavenumbers after the first bucket get their values.
- How: a bucket holds at most 64 wavenumbers. `p_mm` of the term quad at 100
  wavenumbers between 0.1 and 0.2 h/Mpc makes one bucket of 64 and one of 36. A
  call with these 36 alone makes the same bucket, with the same samples, so its
  values must have the same digits.
- A failure means: a bucket after the first one is lost, or writes its values to
  the wrong places.

**`test_bound_threads_next_to_camb`** (2 cases: `cudeft` or CAMB imported first)

- What it proves: with `OMP_PROC_BIND`, `cudeft` and CAMB can both use every core
  ([FAQ: How does cudeft share the cores with CAMB?](../README.md#bound_threads)).
- How: a new Python process with `OMP_PLACES=cores` and `OMP_PROC_BIND=close`
  imports both packages and asks each OpenMP library for its number of places. Both
  must give the number that `cudeft` alone gives.
- pytest skips it without CAMB, and on a Mac, where threads are not bound.
- A failure means: one of the two packages would run all its threads on one core
  (`_load_compiled_module` of `python/cudeft/__init__.py`).

## Arguments <a name="arguments"></a>

**`test_wrong_arguments`** (14 cases)

- What it proves: a wrong argument gives a `ValueError`, and the text names
  the argument (Table 2).
- How: each case changes one or two arguments of a valid call of `p_mm`. The first
  three and the string as `epsabs_scale` are refused in
  `python/cudeft/__init__.py`, with the text in the message of the error. The
  others are refused in the C code, which writes the
  text to **stderr**, the standard error stream of the process; the
  `ValueError` then points to that line. `capfd` is an argument that pytest
  fills in: it collects what the process writes to stderr, also from C code.
- A failure means: a wrong argument computes anyway, raises another error, or
  its text no longer names the argument.

**Table 2.** The cases of `test_wrong_arguments`.

| Change of the valid call | Text | Where | Why the argument is wrong |
| --- | --- | --- | --- |
| `term="3"` | `unknown p_mm term` | Python | the terms are `"1"`, `"2"` and `"quad"` |
| `log_plin=LOG_P[:50]` | `equal length` | Python | 50 values of $`\ln P`$ for 512 rows |
| `logk_eval=[[0.1]]` | `1D` | Python | a list with two axes |
| `device="tpu"` | `is not 'auto', 'cpu' or 'gpu'` | C, stderr | an unknown device |
| `lambda_=1e-6` | `lambda` | C, stderr | the cutoff must be above $`10^{-4}`$ h/Mpc |
| `epsrel=0, epsabs=0` | `both 0` | C, stderr | no error would be allowed |
| `n_calls=0` | `n_calls` | C, stderr | `n_calls` is 1 or larger |
| `logk_eval=[-2.0, nan]` | `logk_eval[1]` | C, stderr | not a number; the message names the element |
| `log_klin=sinh(LOG_K/5)` | `equal steps` | C, stderr | a table that increases in unequal steps |
| `lambda_=inf` | `lambda` | C, stderr | the cutoff must be finite |
| `epsrel=nan` | `epsrel` | C, stderr | not a number |
| `epsabs_scale="False"` | `epsabs_scale` | Python | a string: Python would read it as `True` |
| `log_plin` with one value $`-\infty`$ | `log_plin[300]` | C, stderr | $`P = 0`$ has no logarithm |
| `logk_eval=[], device="tpu"` | `is not 'auto', 'cpu' or 'gpu'` | C, stderr | an unknown device, also without a wavenumber |

**`test_tables_with_steep_rows`** (1 case)

- What it proves: tables with large steps of $`\ln P`$ are valid and give the right
  values.
- How: a power law from 2 rows must give the results of the same power law from
  64 rows, and a spectrum with an exponential cutoff those of a table that
  stops falling at $`\ln P = -49`$, where it adds nothing to the integrals. The
  limit is $`10^{-8}`$ at one loop, and $`10^{-4}`$ at two loops, where the 32-bit
  numbers of the two tables round differently.
- A failure means: a check refuses a valid table (`check_spectrum` of
  `source/structs.c`), or the finer table of `table_init` in `source/batch.c`
  misses the straight lines of the input.

**`test_spectrum_that_climbs_beyond_its_rows`** (1 case)

- What it proves: a table whose first or last straight line continues above
  $`\ln P = 50`$ at a momentum of the calculation is refused, with a message that
  says where to add rows.
- How: a table of two rows falls from $`\ln P = 50`$ to $`-50`$ between
  $`\ln k = 0`$ and 1. Its line gives $`\ln P = 971`$ at the smallest loop
  momentum, where $`P`$ is infinite for a 64-bit number. A second table rises in
  the same way at large $`k`$. Every loop term, and the tree level at sides outside
  the rows, must raise a `ValueError`. The tree level at sides inside the rows
  must give a finite number, and an empty list an empty result. A third table has
  one interval of 40 in $`\ln k`$ and stays below $`\ln P = 50`$ at every momentum
  of the calculation. Its two-loop term must be finite.
- A failure means: a call can return infinite numbers or NaN
  (`check_continuation` of `source/structs.c`, or the rows before the input in
  `table_init` of `source/batch.c`).

**`test_compiled_module_checks_the_lengths`** (1 case)

- What it proves: the compiled module refuses arrays that are shorter than the
  others of their group.
- How: the test calls `cudeft._cudeft.p_mm_batch` and `b_mmm_batch` directly,
  without the checks of `python/cudeft/__init__.py`, with a short `log_plin`
  and a short `logk2_eval`.
- A failure means: the C code could read past the end of an array
  (`check_length` of `source/loops_wrapper.cpp`).

**`test_warning_above_the_allowed_error`** (1 case)

- What it proves: a call says how many of its integrals did not reach their
  allowed error, and a normal call says nothing.
- How: `p_mm` at two wavenumbers with `epsrel=1e-9`, an error that the largest
  number of samples cannot reach, must write one line with `2 of 2 integrals`
  to stderr. The line must name the `n_calls` of the call, 300000. With
  `epsrel=1e-3`, stderr must stay empty.
- A failure means: a result can be less accurate than requested without a sign
  (`cudeft_warn_missed` of `source/batch.c`).

**`test_default_number_of_samples`** (1 case)

- What it proves: a call without `n_calls` takes 20,000,000 for the term
  `"2"` of `p_mm`, and 100,000 for `"1"`, `"quad"` and `b_mmm`; a given
  `n_calls` is used as given.
- How: each call sets `epsabs=0` and asks for an error that the largest number
  of samples decides. Without `n_calls`, `"2"` at $`k = 0.3`$ h/Mpc with
  `epsrel=1e-3` must give the bits of `n_calls=20000000` and other bits than
  `n_calls=1000000`, which stops it before its error. `"1"` and `"quad"` at
  $`k = 0.1`$ h/Mpc with `epsrel=1e-6`, and the equilateral triangle of
  $`k = 0.1`$ h/Mpc with `epsrel=1e-5`, must give the bits of
  `n_calls=100000` and other bits than 300,000 and 600,000, which lie above
  the least limits.
- A failure means: a default of `n_calls` changed, or the given `n_calls` is
  not used (`_N_CALLS_1LOOP`, `_N_CALLS_2LOOP` and `p_mm` in
  `python/cudeft/__init__.py`, the signature of `b_mmm`).

**`test_defaults_are_the_chosen_settings`** (1 case)

- What it proves: the default `epsrel`, `epsabs` and `n_calls` of `p_mm` and
  `b_mmm` are those that
  [settings/mcmc_settings.py](settings/mcmc_settings.py) chose
  ([The choice of the default accuracy](#settings)).
- How: it reads the chosen rows of
  [settings/candidates.txt](settings/candidates.txt), whose last column is 1,
  and compares them with the signatures of the two functions.
- A failure means: a default changed without a new run of the program.

**`test_default_accuracy_at_a_zero`** (1 case)

- What it proves: a call with the defaults reaches its allowed error also
  where the two-loop term vanishes, here at $`k = 0.5672`$ h/Mpc. A relative
  error alone is out of reach there, and the default `epsabs` decides.
- How: the call must write nothing to stderr, and the value must be small,
  below $`0.01\, P_\mathrm{lin}(k)`$. The same call with `epsabs=1e-12` and
  `n_calls=1000000` must warn, which shows that the point is a hard one.
- A failure means: `epsabs` is too small or is not used.

## The GPU <a name="gpu"></a>

**`test_reference_values_on_the_gpu`** (4 cases: the terms `"1"`, `"quad"` and
`"2"` of `p_mm`, and `"1"` of `b_mmm`)

- What it proves: the GPU reproduces the rows of the four integrals of
  `reference.txt`.
- How: as `test_reference_values`, with `device="gpu"`. The other terms of
  `b_mmm` have no integral and always run on the processor. The test runs only
  if `cudeft.has_gpu()` is `True`: the package has CUDA code and CUDA finds a
  GPU ([FAQ: Why does pytest skip five tests?](#skipped)).
- The GPU adds its sums in an order that changes from run to run, so its last
  digits change as well. These changes are far below limit (2).
- A failure means: the GPU code is wrong, or a change moved its samples and the
  test fails by chance. [source/cuda/README.md](../source/cuda/README.md)
  explains the GPU code.

**`test_squeezed_triangle_on_the_gpu`** (1 case)

- What it proves: the GPU is as accurate as the processor for a triangle with one
  short side, here $`k_1 = 0.1`$ and $`k_2 = 0.001`$ h/Mpc.
- How: `b_mmm` of the term `"1"` on both devices must agree within
  $`2 \times 10^{-3}`$. Most samples of this triangle need 64 bits
  ([source/cuda/README.md](../source/cuda/README.md#hard), section The hard
  samples and their list).
- A failure means: the GPU computes in 32 bits samples that lose all their digits
  there, an error of 0.7% for this triangle.

# The data of the tests <a name="data"></a>

Every test reads the linear spectrum of `smooth_spectrum`. The reference tests
also read `tests/data/reference.txt`, and
`test_values_at_a_fixed_number_of_samples` reads `tests/data/fixed_samples.txt`.

## The linear spectrum smooth_spectrum <a name="spectrum"></a>

The linear spectrum of the tests is a formula, not a file. `smooth_spectrum`
evaluates

```math
P(k) = A\, k^{0.96}\, T(k)^2 ,
\qquad (3)
```

with $`A = 2 \times 10^6`$ and the fitting formula of the transfer function $`T`$
of cold dark matter without baryons (ApJ 304, 15 (1986)), for the shape parameter
$`\Gamma = 0.2`$. The spectrum has no baryon oscillations, so the quadrature of `one_loop`
converges fast.

- 512 rows from $`k = 10^{-5}`$ to $`100`$ h/Mpc, beyond every momentum of the
  tests: the loop momenta run from $`10^{-4}`$ h/Mpc to the cutoff 10 h/Mpc;
- evenly spaced in $`\ln k`$, with the step
  $`\Delta \ln k = \ln(10^7)/511 = 0.0315`$;
- the function returns $`\ln k`$ [h/Mpc] and $`\ln P`$ [(Mpc/h)³], the
  arguments `log_klin` and `log_plin` of `p_mm` and `b_mmm`.

The file evaluates the formula once, when pytest imports it, into the arrays
`LOG_K` and `LOG_P`. The function `linear(k)` interpolates them with
`np.interp`: straight lines of $`\ln P`$ against $`\ln k`$, the rule of the
package, so the formulas of the tests and the package see the same
$`P(k)`$.

## The reference values reference.txt <a name="reference"></a>

`tests/data/reference.txt` is a text file with 21 values: the terms of `p_mm`
and `b_mmm` for the spectrum `smooth_spectrum` and the cutoff 10 h/Mpc,
computed on the processor. Each integral was computed with a requested
relative error 10 to 200 times smaller than the $`2 \times 10^{-3}`$ of the
tests (Table 3). The repository holds no program that writes the file.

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

**Table 3.** The rows of `reference.txt`.

| Function | Term | Wavenumbers or triangles | `epsrel` |
| --- | --- | --- | --- |
| `p_mm` | `"1"`, `"quad"` | $`k`$ = 0.05, 0.1, 0.2 h/Mpc | $`10^{-5}`$ |
| `p_mm` | `"2"` | $`k`$ = 0.05, 0.1, 0.2 h/Mpc | $`2 \times 10^{-4}`$ |
| `b_mmm` | `"1"` | (0.08, 0.08, 2.0 rad) and (0.12, 0.15, 1.8 rad) | $`10^{-4}`$ |
| `b_mmm` | `"0"`, `"soundspeed"`, `"quad1"`, `"quad2"`, `"quad3"` | the same two triangles | 0 |

`reference_cases` reads the file into a dictionary with one entry for each
function and term, and `assert_reference` computes all rows of an entry in
one call. The values belong to `smooth_spectrum` and the cutoff 10 h/Mpc: a
change of either needs new reference values.

## The values of fixed samples fixed_samples.txt <a name="fixed_samples"></a>

`tests/data/fixed_samples.txt` has 25 values in the same columns, but the last
column is `n_calls`. Each value is the result of a call with that `n_calls`,
`epsrel=1e-12` and `epsabs=0`. No integral reaches this error, so the call stops at
its largest number of samples, and `n_calls` alone fixes the samples.

These values are not more accurate than those of `reference.txt`: they contain the
statistical error of their samples. Their use is the comparison of two versions of
the code on the same samples.

**Table 4.** The rows of `fixed_samples.txt`.

| Function | Term | Wavenumbers or triangle | `n_calls` |
| --- | --- | --- | --- |
| `p_mm` | `"1"`, `"quad"` | $`k`$ = 0.05, 0.1, 0.15, 0.2, 0.3 h/Mpc | 262,147 |
| `p_mm` | `"2"` | $`k`$ = 0.01, 0.015, 0.02, 0.025, 0.03 h/Mpc (64 bits) and 0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.14, 0.16, 0.19 h/Mpc (mixed) | 32,768 |
| `b_mmm` | `"1"` | (0.12, 0.15, 1.8 rad) | 524,291 |

## The choice of the default accuracy <a name="settings"></a>

pytest does not run the files of `tests/settings/`. They choose the default
`epsrel`, `epsabs` and `n_calls` of `p_mm` and `b_mmm`, and the settings of CAMB
in the examples. The section
[How the default accuracy was chosen](../README.md#default_accuracy) of the main
README explains the choice.

- [mcmc_settings.py](settings/mcmc_settings.py) draws the cosmologies, computes
  every candidate and its reference, and makes the choice. It needs CAMB and
  an NVIDIA GPU.
- [fisher_lsst_y1.txt](settings/fisher_lsst_y1.txt) is its input: the forecast of
  LSST Y1 that defines the cosmologies.
- [candidates.txt](settings/candidates.txt) and [points.txt](settings/points.txt)
  are its results. `test_defaults_are_the_chosen_settings` reads the first one.
- [plot_mcmc_settings.py](settings/plot_mcmc_settings.py) draws the three figures
  `mcmc_region.png`, `mcmc_choice.png` and `mcmc_accuracy.png` from the
  results. It needs neither CAMB nor a GPU.

# Appendices about failures <a name="appendix_failures"></a>

## :interrobang: FAQ: Can a test fail by chance? <a name="chance"></a>

On one installation, no. The seeds are fixed, so each run on the processor
computes the same numbers, and a failure repeats in every run. The last digits
of the GPU change from run to run, but far below every limit.

A failure by chance needs a new draw of samples. A change of the code draws
new samples if it moves the lattice, the importance grid, the rounds or the
buckets. The tests within the requested errors then compare new numbers. With
limit (2) at least 5 standard errors, one number exceeds it with a probability
below $`1.6 \times 10^{-4}`$, the tail of Student's t distribution with 15
degrees of freedom for an error from 16 replicates (a Gaussian gives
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
repository, with an `epsrel` ten times smaller and a higher limit of samples
(`n_calls`), so that the smaller error is reached. The lines below take the
case of the term `"2"` of `p_mm`; replace the term with that of the failed
case.

```python
import numpy as np
import cudeft
from tests.test_cudeft import CUTOFF, LOG_K, LOG_P, reference_cases

term = "2"
rows = reference_cases()[("p_mm", term)]
k = np.log([float(row[0]) for row in rows])
value = cudeft.p_mm(k, LOG_P, LOG_K, CUTOFF, term, epsrel=2.0e-4, epsabs=0.0,
                    n_calls=10000000, device="cpu")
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
package, so without this step they test the code before the change.

```bash
python -m pip install .
```

**Step :two:** Run the failed test alone, with its local variables. Replace
`test_bispectrum_at_tree_level` with the name of the failed test.

```bash
python -m pytest tests/test_cudeft.py::test_bispectrum_at_tree_level -l
```

**Step :three:** Look up the failed test in Table 5, and read its section in
[The tests, group by group](#tests).

**Table 5.** What a failure points to, test by test.

| Failed test | What the change broke |
| --- | --- |
| `test_one_loop_against_the_textbook` | a one-loop kernel, a factor, the region of the open momentum, or the range of the loop momenta |
| `test_cutoff_against_the_textbook` | the cutoff on its way from `p_mm` to the samples |
| `test_bispectrum_at_tree_level` | $`F_2`$, a factor of `cudeft_eval_bispec_tree`, or the triangle (`cudeft_make_triangle` in `source/structs.c`) |
| `test_reference_values` | a kernel, a factor or a term; or a new draw of samples that fails by chance |
| `test_values_at_a_fixed_number_of_samples` | the lattice, the importance grid, the rounds, the lanes of a vector, or the arithmetic of a kernel. A change that draws other samples on purpose needs new values in `fixed_samples.txt` |
| `test_reference_values_on_the_gpu` | the GPU code of `source/cuda/` |
| `test_threads_and_repeated_calls` | the order of a sum, a value kept from one call to the next, memory read before it is written, or a crash at the exit of Python |
| `test_order_and_types_of_the_inputs` | the buckets, the copies of the inputs in `python/cudeft/__init__.py`, or the copy of the result |
| `test_more_wavenumbers_than_one_bucket_holds` | the division into buckets (`cudeft_make_buckets` of `source/batch.c`), or the places of their results |
| `test_bound_threads_next_to_camb` | `_load_compiled_module` or `_openmp_cores` of `python/cudeft/__init__.py` |
| `test_wrong_arguments` | a check of `python/cudeft/__init__.py`, `source/structs.c` or `source/batch.c`, or the text of its message |
| `test_tables_with_steep_rows` | `check_spectrum` of `source/structs.c` or `table_init` of `source/batch.c` |
| `test_spectrum_that_climbs_beyond_its_rows` | `check_continuation` of `source/structs.c`, or the momenta that the checks of a request give it |
| `test_compiled_module_checks_the_lengths` | `check_length` of `source/loops_wrapper.cpp` |
| `test_warning_above_the_allowed_error` | the count of the integrals above their allowed error, or `cudeft_warn_missed` of `source/batch.c` |
| `test_default_number_of_samples` | a default of `n_calls` in `python/cudeft/__init__.py`, or a given `n_calls` that is not used |
| `test_defaults_are_the_chosen_settings` | a default of the accuracy in `python/cudeft/__init__.py`, without a new run of `settings/mcmc_settings.py` |
| `test_default_accuracy_at_a_zero` | the default `epsabs` of `p_mm`, or the allowed error in `source/batch.c` |
| `test_squeezed_triangle_on_the_gpu` | the limits of the hard samples of the bispectrum (`HARD_*` of `source/cuda/structs_cuda.h`) |

## :interrobang: FAQ: Why does pytest skip five tests? <a name="skipped"></a>

The four cases of `test_reference_values_on_the_gpu` and
`test_squeezed_triangle_on_the_gpu` run only if `cudeft.has_gpu()` returns
`True`. It needs two things: the package was
installed with `CUDEFT_GPU=ON`, and CUDA finds a GPU when pytest starts.
Otherwise pytest skips the five tests with the reason `no GPU`, and the last
line counts `47 passed, 5 skipped`.

Without CAMB, and on a Mac, pytest also skips the two cases of
`test_bound_threads_next_to_camb`.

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

**Step :four:** Run the GPU tests.

```bash
python -m pytest tests -k gpu
```

# Appendices about running <a name="appendix_running"></a>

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
and 8 threads, whatever the value of `OMP_NUM_THREADS`. The results have the
same digits for any number of threads, so only the time of the run changes.

## :interrobang: FAQ: Why does pytest report "No module named 'cudeft'"? <a name="no_module"></a>

A possible cause: the active Python has no installed package `cudeft`. The
test file imports the package in its first lines, so pytest stops before the
first test. It reports an error while it collects the tests, with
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
