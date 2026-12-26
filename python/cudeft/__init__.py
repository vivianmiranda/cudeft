"""Loop integrals of the matter power spectrum and of the matter bispectrum.

How to read this module
-----------------------
This module is the part of cudeft that users call. It checks the
arguments, copies the arrays, calls the compiled engine and returns its
results. It computes no integral itself. Read it in this order:

  - p_mm: one term of the matter power spectrum at many wavenumbers.
    Start here.
  - b_mmm: one term of the matter bispectrum of many triangles.
  - has_gpu and set_log_level_debug: what this installation can use, and
    more messages.
  - _as_1d_f64, _term_number, _true_or_false and _linear_spectrum: the
    helpers that check and copy the arguments.
  - _openmp_cores and _load_compiled_module, at the top of the file: the
    import of the compiled module with all the cores of the main thread.

The subpackage cudeft.theory holds the theory blocks for Cobaya, a Python
framework that samples cosmological parameters. They call p_mm and b_mmm
(python/cudeft/theory/README.md).

The page source/README.md of the repository explains the integrals and the
method. README.md explains the installation, and python/examples the use.

What the package computes
-------------------------
Perturbation theory writes the density contrast of matter, delta, as a
series in the linear density contrast delta_L. The term of order n is an
integral over n momenta q_1 ... q_n, with q_1 + ... + q_n = k, of

    F_n(q_1, ..., q_n) delta_L(q_1) ... delta_L(q_n).

The kernels F_n are fractions of polynomials in the momenta. The power
spectrum P(k) and the bispectrum B(k1, k2, k3) of delta then become series
in the linear power spectrum P_lin(k):

    P = P_lin + P_1loop + P_2loop + ...,
    B = B_tree + B_1loop + ...

A loop is an integral over a momentum q that the external wavenumbers do not
fix. One loop has one such momentum, and two loops have two. The effective
field theory of large-scale structure (EFTofLSS) adds counterterms to these
series: shapes in k with free coefficients, which an analysis fits to data.

The terms that cudeft computes:

  p_mm   "1"           the one-loop spectrum, P22 + P13;
         "2"           the two-loop spectrum, P15 + P24 + P33a + P33b;
         "quad"        P22 with one F_2 replaced by 1. Times k^2 and a free
                       coefficient, it is a counterterm of two loops.
  b_mmm  "0"           the tree level, 2 [F_2(k1, k2) P1 P2 + 2 perms],
                       with P_i = P_lin(k_i);
         "1"           the one-loop bispectrum, B222 + B321a + B321b + B411;
         "soundspeed", "quad1", "quad2", "quad3"
                       the shapes of the counterterms of the one-loop
                       bispectrum. They need no integral.

The docstrings of p_mm and b_mmm give the short formulas, and point to
source/README.md for the integrals at two loops and the one-loop
bispectrum. cudeft returns each shape without its coefficient, and the term
"quad" also without its factor k^2.

Units
-----
Every array of wavenumbers and of the spectrum is a logarithm: ln k with k
in h/Mpc, and ln P with P in (Mpc/h)^3. The cutoff lambda_ is not: it is in
h/Mpc. The angles k2_theta_eval of b_mmm are in radians. The results are
in (Mpc/h)^3 for p_mm and in (Mpc/h)^6 for the terms "0" and "1" of b_mmm
(its shapes have two more powers of k, so (Mpc/h)^4), with every factor of
the integrals included. They belong to the linear spectrum of the call, so
to its redshift.

Samples and errors
------------------
The integrals are averages over samples of the loop momenta. The samples are
the points of a lattice, which fill the space of the momenta more evenly
than random points. Sixteen copies of the lattice, each moved by its own
shift, are the replicates. Each replicate gives one estimate of an
integral: the result is their mean, and its error is the standard
deviation of this mean, the scatter of the replicates divided by
sqrt(16) = 4. The number of samples grows in rounds until every error is
below its allowed error (source/README.md, sections Replicates and errors
and Rounds).

The shifts come from fixed seeds, so the same call on the processor gives
the same bits every time, on any number of threads. The functions return
the values only, without their errors. One line on stderr, the standard
error stream of the process, counts the integrals that reached the largest
number of samples before their allowed error.

Processes. After a call on the processor, a process that is a copy of this
one (the start method "fork" of multiprocessing) can wait forever in its
first call on the processor, because the threads of OpenMP, the library
that runs the loops on several cores, do not survive the copy. After a call
on the GPU, or after has_gpu(), the copy cannot use the GPU, because CUDA,
the programming interface of NVIDIA GPUs, does not survive the copy either.
Use the start method "spawn", or make the first call after the processes
have started.

Example
-------
log_klin and log_plin are a table of ln k and ln P_lin, evenly spaced in
ln k:

    import numpy as np
    import cudeft
    P_1loop = cudeft.p_mm(np.log([0.1, 0.2]), log_plin, log_klin, 10.0, "1")

The folder python/examples of the repository has a program that takes the
linear spectrum from CAMB and writes tables and a figure.
"""

# Type hints such as "-> np.ndarray" stay text and are not evaluated.
from __future__ import annotations

import ctypes     # the functions of a loaded C library (_openmp_cores)
import importlib  # import of the compiled module (_load_compiled_module)
import os         # the CPUs of a thread on Linux
import re         # the pattern _OPENMP_FILE

import numpy as np


# ---------------------------------------------------------------------------
# The compiled module, and threads that are bound to cores
#
# The problem. With OMP_PROC_BIND or OMP_PLACES, OpenMP binds each thread to a
# place, for example one core. A program can hold two copies of the OpenMP
# library: the pip package of CAMB brings its own, and cudeft uses that of the
# system or of conda. The copy that Python loads first binds the main thread
# to one core. The second copy asks Linux which cores the main thread may use,
# finds this one core only, and later runs all its threads there.
#
# The solution. _load_compiled_module gives the main thread all its cores
# while the compiled module loads, and puts it back as it was afterwards.
#   - cudeft first: the main thread has all its cores again after the import,
#     so a copy that loads later finds them.
#   - cudeft second: the copy that is there already knows all the cores, as its
#     list of places. _openmp_cores reads them, so cudeft finds them as well.
#
# CPUs. Linux gives each thread a set of CPU numbers on which it may run.
# os.sched_getaffinity(0) and os.sched_setaffinity(0, cpus) read and change
# the set of the calling thread. MPI, the standard for programs made of many
# processes, gives each process a part of the CPUs in the same way, and the
# functions below never add a CPU to this part.
# ---------------------------------------------------------------------------


# The file name of an OpenMP library at the end of a path. The files
# libgomp-plugin-* of GCC are not OpenMP libraries.
#
# The pattern, part by part: "/lib"; then "gomp" not followed by "-plugin",
# or "omp", or "iomp5"; then, if present, a part that starts with "-" or "."
# and has no "/"; then ".so" and the rest of the name, up to the end ($).
# It finds /usr/lib/libgomp.so.1, .../<package>.libs/libgomp-e985bcbb.so.1
# (the copy in a pip package) and /usr/lib/libomp.so, but not
# /usr/lib/libgomp-plugin-nvptx.so.1 or /usr/lib/libompl.so. The paths of
# /proc/self/maps always start with "/".
_OPENMP_FILE = re.compile(r"/lib(gomp(?!-plugin)|omp|iomp5)([-.][^/]*)?\.so[^/]*$")


def _openmp_cores() -> set:
    """Return the CPUs of all places of the OpenMP libraries in this process.

    /proc/self/maps lists the files that Linux has loaded for the process, one
    in the sixth column of each line. The OpenMP libraries are libgomp (GCC),
    libomp (LLVM) and libiomp5 (Intel), with an optional suffix: a version,
    as in libgomp.so.1, or the hash that a pip package adds to its copy, as
    in libgomp-e985bcbb.so.1. ctypes.CDLL of a loaded file gives access to
    its functions. The three functions used here are part of the OpenMP
    standard, from its version 4.5.

    Returns:
      set of CPU numbers. It is empty if no OpenMP library is loaded, or if
      its threads are not bound.

    Raises:
      OSError if /proc/self/maps cannot be read or ctypes cannot open a
      library again, and AttributeError if a library lacks the functions of
      OpenMP 4.5.
    """
    # Step 1: the paths of the loaded OpenMP libraries. A library has several
    # lines in /proc/self/maps, and the set keeps each path once. A line
    # without a sixth column maps memory that belongs to no file.
    files = set()
    with open("/proc/self/maps") as maps:
        for line in maps:
            columns = line.rstrip("\n").split(maxsplit=5)
            if 6 == len(columns) and _OPENMP_FILE.search(columns[5]):
                files.add(columns[5])
    # Step 2: the CPUs of every place of every library. A place is a set of
    # CPUs on which OpenMP runs a thread. (ctypes.c_int*n)() makes a C array
    # of n ints, and omp_get_place_proc_ids writes the CPU numbers of the
    # place into it.
    cpus = set()
    for file in files:
        library = ctypes.CDLL(file)
        for place in range(library.omp_get_num_places()):
            numbers = (ctypes.c_int*library.omp_get_place_num_procs(place))()
            library.omp_get_place_proc_ids(place, numbers)
            cpus.update(numbers)
    return cpus


def _load_compiled_module():
    """Import _cudeft while the main thread may use all its cores.

    The text above explains why. Python has os.sched_getaffinity only on
    Linux. On macOS and Windows the module is imported without this step.

    Returns:
      the compiled module of source/interface.cpp, installed next to this
      file (CMakeLists.txt).

    Raises:
      ImportError if the compiled module is missing or does not load, for
      example after an installation that failed.
      OSError or AttributeError from ctypes if a loaded OpenMP library
      cannot be opened again or lacks the functions of OpenMP 4.5
      (_openmp_cores).
    """
    # "._cudeft" is a relative name: the module _cudeft inside this package,
    # whose name is __name__.
    if not hasattr(os, "sched_getaffinity"):
        return importlib.import_module("._cudeft", __name__)
    # 0 is the calling thread. finally restores its CPUs also if the import
    # fails.
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, before | _openmp_cores())
    try:
        return importlib.import_module("._cudeft", __name__)
    finally:
        os.sched_setaffinity(0, before)


# The compiled module, loaded once, when Python imports cudeft
_cudeft = _load_compiled_module()

# The names that "from cudeft import *" imports
__all__ = ["p_mm", "b_mmm", "has_gpu", "set_log_level_debug"]
__version__ = "0.2.0"  # the version of pyproject.toml

# The numbers of the terms of p_mm, CUDEFT_PMM_* of source/structs.h
_PMM_TERMS = {"1": 1, "2": 2, "quad": 3}

# The default accuracy is meant for a Markov chain Monte Carlo (MCMC), a
# sampler that computes the loops at thousands of cosmologies.
# tests/settings/mcmc_settings.py chooses it: with epsrel, epsabs and n_calls
# at their defaults, the error of the power spectrum and of the bispectrum is
# below 0.1%, and no integral stops at the largest number of samples, at 100
# cosmologies of the 95% region of a forecast for the first year of the
# Legacy Survey of Space and Time (LSST Y1), times two priors: on the
# amplitude A_s and the tilt n_s of the primordial spectrum, five times
# wider than the errors of Planck 2018, and on the baryon density, from
# big-bang nucleosynthesis (README.md, section How the default accuracy was
# chosen).
# epsrel, epsabs and the n_calls of b_mmm stand in the signatures.
#
# The default n_calls of p_mm depends on the term. Two loops need many more
# samples than one loop for the same error.
_N_CALLS_1LOOP = 100000     # "1" and "quad"
_N_CALLS_2LOOP = 20000000   # "2"
# The numbers of the terms of b_mmm, CUDEFT_BISPEC_* of source/structs.h
_BISPEC_TERMS = {"0": 0, "1": 1, "soundspeed": 2, "quad1": 3, "quad2": 4, "quad3": 5}


# ---------------------------------------------------------------------------
# The installation
# ---------------------------------------------------------------------------

def has_gpu() -> bool:
    """Tell whether p_mm and b_mmm can compute on a GPU.

    CUDA is the programming interface of NVIDIA for its GPUs. The answer
    needs two things: the package was installed with CUDEFT_GPU=ON, which
    compiles the CUDA code into the module, and CUDA counts at least one
    GPU. The environment variable CUDA_VISIBLE_DEVICES can hide every GPU.
    CUDA reads it once, when it starts in the process, and this call can be
    that start: set the variable before, best before Python starts.
    device="auto" uses the GPU in the same case.

    Returns:
      True if both hold, else False.
    """
    return bool(_cudeft.has_batch_gpu())


def set_log_level_debug() -> None:
    """Show the debug messages of the C++ layer for the rest of the process.

    The messages mark the start of every call of p_mm and b_mmm in the
    compiled module, and the end of a successful one. They go to stdout.
    The messages of the C code, such as the reason of an error, go to
    stderr in any case.

    Returns:
      None.
    """
    _cudeft.set_log_level_debug()


# ---------------------------------------------------------------------------
# The helpers
# ---------------------------------------------------------------------------

def _as_1d_f64(values, name: str) -> np.ndarray:
    """Copy an argument into a new 1D array of 64-bit floats.

    The copy owns its memory and stores the numbers in one block, in the
    order of the array (order="C"). The compiled module can then borrow this
    memory without a further copy if it holds more than 16 numbers
    (source/loops_wrapper.hpp), and the array of the user never changes.
    Without the copy, CARMA would refuse a strided view of the user. A list,
    a view or an array of another number type gives the same copy.

    Arguments:
      values = the numbers: a 1D array, a list or another sequence.
      name   = the name of the argument, for the message of an error.

    Returns:
      the new float64 array [len(values)].

    Raises:
      ValueError if the array does not have exactly one axis. A single
      number has none: pass [x]. A nested list such as [[0.1]] has two.
      ValueError or TypeError from NumPy for values that are not numbers.
    """
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    if 1 != array.ndim:
        raise ValueError(f"cudeft: {name} must be 1D (got shape {array.shape})")
    return array


def _term_number(term, terms: dict, name: str) -> int:
    """Return the number of a term in the C code.

    The term is looked up by its text, str(term), so the integers 0, 1 and 2
    name the same terms as "0", "1" and "2".

    Arguments:
      term  = the name of the term, such as "1" or "quad".
      terms = the dictionary of the names and numbers, _PMM_TERMS or
              _BISPEC_TERMS.
      name  = "p_mm" or "b_mmm", for the message of an error.

    Returns:
      the number of the term, CUDEFT_PMM_* or CUDEFT_BISPEC_* of
      source/structs.h.

    Raises:
      ValueError for a name that is not in terms. The message lists the
      names.
    """
    if str(term) not in terms:
        raise ValueError(f"cudeft: unknown {name} term {term!r}. The terms are: "
                         + ", ".join(terms))
    return terms[str(term)]


def _true_or_false(value, name: str) -> bool:
    """Give a bool, and refuse a string.

    bool("False") is True in Python, because the string is not empty, so a
    string would turn into the opposite of what it says.

    Arguments:
      value = True or False, or a number (0 is False).
      name  = name of the argument in the error message.

    Returns:
      a bool.

    Raises:
      ValueError if value is a string.
    """
    if isinstance(value, str):
        raise ValueError(f"cudeft: {name} must be True or False, not the "
                         f"string {value!r}")
    return bool(value)


def _linear_spectrum(log_plin, log_klin):
    """Copy the table of the linear spectrum and check its lengths.

    The C code checks the rest: 2 rows or more, finite numbers, ln k from
    -50 to 50 that increases in equal steps, and ln P of at most 50, also
    where the first and the last line continue beyond the rows.

    Arguments:
      log_plin = ln P_lin at the rows, P_lin in (Mpc/h)^3 [nrows].
      log_klin = ln k of the rows, k in h/Mpc, evenly spaced [nrows].

    Returns:
      tuple (log_plin, log_klin) of new float64 arrays [nrows].

    Raises:
      ValueError if an array does not have one axis, or if the two lengths
      differ.
    """
    logp = _as_1d_f64(log_plin, "log_plin")
    logk = _as_1d_f64(log_klin, "log_klin")
    if len(logk) != len(logp):
        raise ValueError("cudeft: log_klin and log_plin must have equal length "
                         f"(got {len(logk)} and {len(logp)})")
    return logp, logk


# ---------------------------------------------------------------------------
# The calculations
# ---------------------------------------------------------------------------

def p_mm(
    logk_eval,                   # ln k of the results, k in h/Mpc [nk]
    log_plin,                    # ln P_lin, P_lin in (Mpc/h)^3 [nrows]
    log_klin,                    # ln k of the rows, evenly spaced [nrows]
    lambda_: float = 10.0,       # cutoff: largest loop momentum [h/Mpc]
    term: str = "2",             # "1", "2" or "quad"
    epsrel: float = 1e-3,        # allowed relative error
    epsabs: float = 5e-4,        # allowed absolute error
    epsabs_scale: bool = True,   # True: epsabs in units of P_lin(k)
    n_calls: int | None = None,  # sets the largest number of samples
    device: str = "auto",        # "auto", "cpu" or "gpu"
) -> np.ndarray:
    """Compute one term of the matter power spectrum at many wavenumbers.

    The terms are loop integrals of perturbation theory with the linear
    spectrum P of the table (log_klin, log_plin). With the measure
    int_q = int d^3q/(2 pi)^3:

      "1"     P22 + P13, the one-loop spectrum:
                P22 = 2 int_q F_2(q, k - q)^2 P(q) P(|k - q|),
                P13 = 6 P(k) int_q F_3(k, q, -q) P(q).
      "2"     P15 + P24 + P33a + P33b, the two-loop spectrum, integrals over
              two loop momenta q1 and q2 (source/README.md, section The
              power spectrum at two loops).
      "quad"  2 int_q F_2(q, k - q) P(q) P(|k - q|), P22 with one F_2
              replaced by 1. It has no part like P13. In the effective field
              theory, k^2 times this term, with a free coefficient, is a
              counterterm of two loops. The theory blocks write it as
              2 pi^2 c_quad (k^2/k_NL^2) P_quad, where P_quad is half this
              term (equation (7) of source/README.md;
              python/cudeft/theory/README.md, section The EFT matter power
              spectrum and counterterms). p_mm returns the term without k^2
              and without the coefficient, unlike the shapes of b_mmm,
              which contain their powers of k.

    The loop momenta q, q1 and q2 run from 1e-4 h/Mpc to the cutoff
    lambda_. A momentum such as k - q, the argument of a linear spectrum,
    can be longer (source/README.md, section Open momenta and their
    regions).

    The linear spectrum. Between two rows the code interpolates a straight
    line of ln P against ln k. Beyond the first and the last row it continues
    the first and the last line, so a table that ends early extends P_lin as
    a power law. The table should therefore cover every momentum of the
    integrals: from 1e-4 h/Mpc up to k + lambda_ at one loop, and up to
    k + 2 lambda_ at two loops.

    The samples. The wavenumbers of a call share the samples of the loop
    momenta in buckets: up to 64 wavenumbers whose k differ by at most a
    factor 4 form a bucket, and one evaluation of the kernels serves every k
    of the bucket (source/README.md, section Buckets of wavenumbers). One
    call with many close wavenumbers is therefore faster than many calls.
    The price: the value at one k depends on the other wavenumbers of its
    bucket. Adding or removing a wavenumber can change it by about its
    error (source/README.md, FAQ Why does a result change a little when
    other wavenumbers are added?).

    The accuracy. The number of samples grows in rounds until the error of
    every integral is below its allowed error

        max(epsrel |value|, epsabs P_lin(k))   if epsabs_scale is True,
        max(epsrel |value|, epsabs)            if epsabs_scale is False,

    or until the number of samples reaches its limit. The error is the
    standard deviation of the mean of the 16 replicates (source/README.md,
    section Replicates and errors). The limit, summed over the replicates,
    is the larger of n_calls*64 and 16,777,216 for "1" and "quad", and the
    larger of n_calls*32 and 1,048,576 for "2", rounded down to a multiple
    of 1,024 (64 points of each replicate, for the 32-bit correction;
    cudeft_make_rounds and pmm_buckets of source/batch.c). With the default
    n_calls, these are 16,777,216 samples for "1" and "quad" and 640
    million for "2". An integral that reaches the limit returns the value it
    has, and one line on stderr counts such integrals of the call.

    The defaults of epsrel, epsabs and n_calls are those of a Markov chain
    Monte Carlo (MCMC), a sampler that computes the loops at thousands of
    cosmologies. They keep the error of P(k) below 0.1% at the cosmologies
    that such a chain explores for LSST Y1, the first year of the Legacy
    Survey of Space and Time (README.md, section How the default accuracy
    was chosen). The absolute error matters near a zero of a term. The two-loop
    term crosses zero near 0.5 h/Mpc at redshift 0, and there a relative
    error alone is out of reach.

    Arguments:
      logk_eval    = ln k of the results, k in h/Mpc: a 1D array or a list,
                     in any order. An empty one gives an empty result, after
                     the checks of the other arguments.
      log_plin     = ln P_lin(k) at the rows of the table, P_lin in
                     (Mpc/h)^3, 1D [nrows].
      log_klin     = ln k of the rows, k in h/Mpc, 1D [nrows]. The rows must
                     increase in equal steps of ln k, within 1e-3 of a step.
                     Another table raises a ValueError.
      lambda_      = cutoff Lambda: the largest loop momentum [h/Mpc], above
                     1e-4 h/Mpc. The loop integrals depend on it, and the
                     counterterms absorb this dependence. The underscore
                     avoids the Python word lambda.
      term         = "1", "2" or "quad", see above. The integers 1 and 2 are
                     accepted as well.
      epsrel       = allowed relative error of every integral, 0 or larger.
      epsabs       = allowed absolute error, 0 or larger. epsrel and epsabs
                     must not both be 0.
      epsabs_scale = True: epsabs is in units of P_lin(k) at each k. False:
                     epsabs is in (Mpc/h)^3.
      n_calls      = sets the largest number of samples, see above. At least
                     1, and at most the largest C int, 2^31 - 1. None, the
                     default, takes 20,000,000 for "2" and 100,000 for "1"
                     and "quad". A number is used as given.
      device       = "auto": the GPU if has_gpu() is True, else the
                     processor. "cpu": the processor. "gpu": the GPU, an
                     error if there is none. The GPU is the first one that
                     CUDA shows (CUDA_VISIBLE_DEVICES chooses it). After a
                     call on the GPU, this GPU is the current GPU of the
                     calling thread, also for other CUDA code that the
                     thread runs later.

                     The processor computes with OpenMP, a standard of
                     compiler directives and a run-time library that divides
                     loops among threads. OpenMP starts one thread for each
                     hardware thread, two on each core with hyperthreading.
                     Set the environment variable OMP_NUM_THREADS to the
                     number of cores before Python starts. Its results have
                     the same bits for any number of threads.

                     The GPU adds its sums in an order that changes from run
                     to run, so its results change as well, by much less than
                     the requested error.
                     source/cuda/README.md explains its arithmetic.

    Returns:
      a new 1D float64 array [nk]: the term at each wavenumber of logk_eval,
      in the same order, in (Mpc/h)^3. It contains every factor of the
      integrals, also the volume k^3 (one loop) or k^6 (two loops) that
      comes from the momenta in units of k.

    Raises:
      ValueError from this module for an unknown term, an argument without
      exactly one axis (a single number has none), log_klin and log_plin of
      different lengths, and a string as epsabs_scale.
      ValueError from the compiled module, with the reason on stderr: a
      lambda_ of 1e-4 h/Mpc or less or above e^50 h/Mpc, a table of fewer
      than 2 rows or whose ln k does not increase in equal steps, a number
      that is NaN or infinite, a ln k beyond -50 or 50, a ln P above 50 (in
      a row, or where the first or the last line continues), a negative
      epsrel or epsabs, both 0, an n_calls below 1, an unknown device,
      device="gpu" without a GPU, no memory, and an error of CUDA. On the
      processor also a table so steep or so fine that its copy needs more
      than 4 million rows.
      TypeError from the compiled module for an n_calls above 2^31 - 1.
      ValueError or TypeError from float() and int() for a lambda_,
      epsrel, epsabs or n_calls that they cannot convert to a number.
      ValueError or TypeError from NumPy for an array argument that is not
      made of numbers, such as ["a"] or a ragged list. OverflowError from
      int() or float() for n_calls = inf, or for a lambda_, epsrel or epsabs
      that is an integer too large for a float. MemoryError if there is no
      memory for a copy of an argument or for the vector of the results.
    """
    logp, logk = _linear_spectrum(log_plin, log_klin)
    logk_eval = _as_1d_f64(logk_eval, "logk_eval")
    lambda_ = float(lambda_)
    number = _term_number(term, _PMM_TERMS, "p_mm")

    # The default n_calls depends on the term (_N_CALLS_*).
    if n_calls is None:
        n_calls = _N_CALLS_2LOOP if 2 == number else _N_CALLS_1LOOP

    # Every argument is named, because the module accepts names only
    # (py::kw_only in source/interface.cpp). float, bool, int and str give
    # each argument the type of its C++ parameter.
    out = _cudeft.p_mm_batch(
        logk_eval=logk_eval,
        log_plin=logp,
        log_klin=logk,
        lambda_=lambda_,
        term=number,
        epsrel=float(epsrel),
        epsabs=float(epsabs),
        epsabs_scale=_true_or_false(epsabs_scale, "epsabs_scale"),
        n_calls=int(n_calls),
        device=str(device),
    )
    # out has the shape [nk, 1], a column. Its memory belongs to an Armadillo
    # vector of the compiled module, which a capsule frees together with out
    # (source/loops_wrapper.hpp). np.ravel gives it one axis, and np.array
    # copies it into a new array that owns its memory. CARMA, the library
    # that converts the arrays of the compiled module, crashes the exit of
    # Python in its version 0.7.0 if an array that it owns is freed then.
    return np.array(np.ravel(out), dtype=np.float64)


def b_mmm(
    logk1_eval,                  # ln k1 of the triangles, k1 in h/Mpc [ntri]
    logk2_eval,                  # ln k2 of the triangles, k2 in h/Mpc [ntri]
    k2_theta_eval,               # angle between k1 and k2 [rad] [ntri]
    log_plin,                    # ln P_lin, P_lin in (Mpc/h)^3 [nrows]
    log_klin,                    # ln k of the rows, evenly spaced [nrows]
    lambda_: float = 10.0,       # cutoff: largest loop momentum [h/Mpc]
    term: str = "1",             # "0", "1", "soundspeed", "quad1" ... "quad3"
    epsrel: float = 5e-4,        # allowed relative error
    epsabs: float = 5e-4,        # allowed absolute error
    epsabs_scale: bool = True,   # True: epsabs in units of |B_tree|
    n_calls: int = 100000,       # sets the largest number of samples
    device: str = "auto",        # "auto", "cpu" or "gpu"
) -> np.ndarray:
    """Compute one term of the matter bispectrum of many triangles.

    The triangle. k1 lies along the z axis, k2 makes the angle k2_theta with
    k1, and k3 = -k1 - k2 closes the triangle, so that

        k3^2 = k1^2 + k2^2 + 2 k1 k2 cos(k2_theta).

    k2_theta is the angle between the two vectors, not the inner angle of
    the triangle: an equilateral triangle has k2_theta = 2 pi/3. With
    P_i = P_lin(k_i) and F_2(k_i, k_j) the kernel of second order, the terms
    are:

      "0"           the tree level, 2 [F_2(k1, k2) P1 P2 + 2 perms], where
                    "2 perms" are the pairs (k1, k3) and (k2, k3).
      "1"           the one-loop bispectrum B222 + B321a + B321b + B411, an
                    integral over one loop momentum q (source/README.md,
                    section The bispectrum).
      "soundspeed"  (k1^2 + k2^2 + k3^2) [F_2(k1, k2) P1 P2 + 2 perms].
      "quad1"       2 [k3^2 P1 P2 + k2^2 P1 P3 + k1^2 P2 P3].
      "quad2", "quad3"
                    2 [s(k1, k2) P1 P2 + 2 perms], with the shapes

                      s_quad2(a, b) = [(a^.(a + b))^2 + (b^.(a + b))^2]/2,
                      s_quad3(a, b) = (a^.(a + b)) (b^.(a + b)) (a^.b^),

                    where a^ = a/|a| and b^ = b/|b| (quad2_shape and
                    quad3_shape in source/structs.c).

    "soundspeed" and "quad1" to "quad3" are the shapes of the counterterms
    of the one-loop bispectrum, which free coefficients multiply. They and
    the tree level are formulas without an integral, which the processor
    computes at once. These terms ignore epsrel, epsabs, epsabs_scale and
    n_calls, and the C code does not check their values. Their types are
    still converted for every term: a string as epsabs_scale and an n_calls
    above 2^31 - 1 raise. device must be a valid name, and changes nothing.

    The integral of "1". The loop momentum q runs from 1e-4 h/Mpc to the
    cutoff lambda_, in h/Mpc (not in units of k). The samples are 3 numbers:
    ln q, the cosine of the angle between q and k1, and the angle of q
    around k1. Each triangle has its own integral. On the processor it also
    has its own rounds of samples; on the GPU, up to 512 triangles share the
    size of each round, so a value can change with the other triangles of the
    call, by less than its error. The number of samples grows until the error
    is below

        max(epsrel |value|, epsabs |B_tree|)   if epsabs_scale is True,
        max(epsrel |value|, epsabs)            if epsabs_scale is False,

    where B_tree is the term "0" of the triangle. The limit of samples,
    summed over the 16 replicates, is the larger of n_calls*64 and
    33,554,432, on the GPU rounded down to a multiple of 1,024 (64 points of
    each replicate). A triangle that reaches it returns the value it has, and
    one line on stderr counts such triangles of the call. The defaults are
    those of an MCMC, as in p_mm.

    Arguments:
      logk1_eval    = ln k1, k1 in h/Mpc: a 1D array or a list [ntri]. An
                      empty one gives an empty result, after the checks of
                      the other arguments.
      logk2_eval    = ln k2, k2 in h/Mpc, 1D [ntri].
      k2_theta_eval = angle between the vectors k1 and k2 [rad], 1D [ntri].
      log_plin      = ln P_lin(k) at the rows of the table, P_lin in
                      (Mpc/h)^3, 1D [nrows].
      log_klin      = ln k of the rows, k in h/Mpc, 1D [nrows]. The rows
                      must increase in equal steps of ln k, within 1e-3 of
                      a step. The rule of the interpolation is that of
                      p_mm. The table should cover the momenta from 1e-4
                      h/Mpc to the longest side of a triangle plus
                      lambda_.
      lambda_       = cutoff Lambda: the largest loop momentum [h/Mpc],
                      above 1e-4 h/Mpc. All terms check it.
      term          = "0", "1", "soundspeed", "quad1", "quad2" or "quad3".
                      The integers 0 and 1 are accepted as well.
      epsrel        = allowed relative error of "1", 0 or larger.
      epsabs        = allowed absolute error of "1", 0 or larger. epsrel
                      and epsabs must not both be 0.
      epsabs_scale  = True: epsabs is in units of |B_tree| of each
                      triangle. False: epsabs is in (Mpc/h)^6.
      n_calls       = sets the largest number of samples of "1", see above.
                      At least 1, and at most 2^31 - 1.
      device        = "auto", "cpu" or "gpu", as in p_mm, for the term "1".

    Returns:
      a new 1D float64 array [ntri]: the term of each triangle, in the order
      of the input, in (Mpc/h)^6 for "0" and "1" and in (Mpc/h)^4 for the
      shapes, with every factor included.

    Raises:
      ValueError from this module for an unknown term, an argument without
      exactly one axis, log_klin and log_plin of different lengths, triangle
      arrays of different lengths, and a string as epsabs_scale.
      ValueError from the compiled module, with the reason on stderr: a
      lambda_ of 1e-4 h/Mpc or less or above e^50 h/Mpc, a table of fewer
      than 2 rows or whose ln k does not increase in equal steps, a number
      that is NaN or infinite, a ln k beyond -50 or 50, an angle beyond -50
      or 50 rad, a ln P above 50 (in a row, or where the first or the last
      line continues), an unknown device, and no memory. For the term "1"
      also a negative epsrel or epsabs, both 0, an n_calls below 1,
      device="gpu" without a GPU, an error of CUDA, and, on the processor, a
      table so steep or so fine that its copy needs more than 4 million rows.
      TypeError from the compiled module for an n_calls above 2^31 - 1.
      ValueError or TypeError from float() and int() for a lambda_,
      epsrel, epsabs or n_calls that they cannot convert to a number.
      ValueError or TypeError from NumPy for an array argument that is not
      made of numbers, such as ["a"] or a ragged list. OverflowError from
      int() or float() for n_calls = inf, or for a lambda_, epsrel or epsabs
      that is an integer too large for a float. MemoryError if there is no
      memory for a copy of an argument or for the vector of the results.
    """
    logp, logk = _linear_spectrum(log_plin, log_klin)
    logk1 = _as_1d_f64(logk1_eval, "logk1_eval")
    logk2 = _as_1d_f64(logk2_eval, "logk2_eval")
    theta = _as_1d_f64(k2_theta_eval, "k2_theta_eval")
    # The compiled module takes the number of triangles from logk1_eval and
    # reads the other two arrays as far, so their lengths must agree.
    if len(logk1) != len(logk2) or len(logk1) != len(theta):
        raise ValueError("cudeft: logk1_eval, logk2_eval and k2_theta_eval must "
                         "have equal length "
                         f"(got {len(logk1)}, {len(logk2)} and {len(theta)})")
    out = _cudeft.b_mmm_batch(
        logk1_eval=logk1,
        logk2_eval=logk2,
        k2_theta_eval=theta,
        log_plin=logp,
        log_klin=logk,
        lambda_=float(lambda_),
        term=_term_number(term, _BISPEC_TERMS, "b_mmm"),
        epsrel=float(epsrel),
        epsabs=float(epsabs),
        epsabs_scale=_true_or_false(epsabs_scale, "epsabs_scale"),
        n_calls=int(n_calls),
        device=str(device),
    )
    # A copy with one axis, as in p_mm: CARMA 0.7.0 crashes the exit of
    # Python if an array that it owns is freed then.
    return np.array(np.ravel(out), dtype=np.float64)
