# cudeft: notes for Claude

A Python package with a C engine for the loop integrals of the matter power spectrum (one and two loops, and
the counterterm shape quad) and of the matter bispectrum (tree level, one loop, and four counterterm shapes).
`README.md` explains its use, `python/examples/README.md` the main example, `source/README.md` the calculation
with equations, `source/cuda/README.md` the GPU code, and `tests/README.md` the tests. Read those instead of
deriving things again.

## Layout

```
source/structs.h       the constants, terms and structs of the engine. Start here.
source/structs.c       the input spectrum, the checks of a request, the tree-level bispectrum and the shapes
source/batch.c         the whole calculation on the processor; batch.h shares parts of it with the GPU code
source/spt_kernels.h   the kernels F_n, G_n and the integrands, one text for every type (macros)
source/kernel_types.h  the vectors v4d and v8f; batch_samples.h the blocks of samples, included per type
source/cuda/           its GPU version; source/batch_gpu.h is the interface
source/interface.cpp   pybind11 module; loops_wrapper.cpp converts Armadillo arrays. No calculation in C++.
python/cudeft/         __init__.py: p_mm, b_mmm, has_gpu, set_log_level_debug
python/examples/       matter_power.py (the main example) and camb_spectrum.py
tests/                 pytest; tests/data holds the reference values and the values at fixed samples
tests/settings/        mcmc_settings.py chooses the default accuracy (that of an MCMC); its results and figures
```

## Rules

- CMake is the only build system, started by `pip install .`. `CUDEFT_GPU=ON` adds the CUDA code.
- No global variables in the library. Functions receive structs. A result never depends on an earlier call or on
  the number of threads: the tests compare bits. On the GPU a result changes from run to run (atomic sums), by
  much less than the requested error.
- No fast-math flag. The kernels subtract large numbers that almost cancel.
- Tables are evenly spaced and rows follow from arithmetic: no searches.
- One kernel text: a change of the physics goes into `spt_kernels.h`, which the CPU, the GPU and the scalar code
  all include. Never copy a kernel into another file.
- Do not add a second integrator, a second build system or programs for clusters without being asked.

## Code style

The models are in the Cosmolike Core repository: `cosmolike/cosmo2D.c` for function headers and signatures
(`set_include_HOD_GX`, `xi_pm_tomo`), and the `malloc*d` family block of `cosmolike/basics.c`.

- Two spaces, 80 columns, `//` comments only (code regions are commented out with `/* */`).
- One statement and one declaration per line. Every struct member and non-obvious local gets a trailing `//`
  note: meaning, unit, array dimensions and index order.
- Braces on every block. No nested ternaries. A condition over several lines has one comparison per line.
  Constants first in equality tests (`0 == n`). `static inline`, never bare `inline`.
- Names say the physics (`log_cutoff`, not `lc`); logarithms are `log<quantity>` or `ln<quantity>` as in the
  file around them; one name per concept. Every constant, bound or tolerance is a named constant (`#define` or
  `const`) with a trailing comment.
- A function with two or more parameters puts each on its own line with a trailing comment.
- C++ reads like C: classes are fine, templates and `if constexpr` are not. Member function bodies go in the
  `.cpp` file. The macros of `spt_kernels.h` (`REAL`, `SPT(x)`, `IF_LARGER`) are the one way to write code for
  several types.
- Refuse a rare unsupported case with a clear message: `log_error`, then return `CUDEFT_ERROR`, which Python
  raises as ValueError. Never call `exit`. No recovery paths, fallbacks or compatibility layers.
- Python follows the same habits: constants first in comparisons, one argument per line in long calls,
  explicit loops on cold paths and NumPy vectors on hot paths. Tests never monkey-patch.

## Comments and documentation: write for a student

The reader is an advanced undergraduate in physics who knows the mathematics and needs to see how each variable
maps to it.

- Explain why and how, not what the name already says. State layouts, invariants, edge cases (empty input,
  a length that rounds to zero, padded lanes) and the reason for every non-obvious choice. Give a worked example
  with small numbers where an index formula or a layout is hard to follow.
- Every function has a header block between two `// ---` rule lines: what it computes and why;
  `Side effects:` and `Thread safety:`; then `Parameters:` and `Returns:`. The dashes after the names stand in
  one column; a continuation line starts under the text after the dash. A function without arguments writes
  `// Parameters: none`; a void function has no `Returns:`.

  ```c
  // ---------------------------------------------------------------------------
  // What the function computes and why, in short paragraphs.
  //
  // Side effects: none. Thread safety: any number of threads may call it.
  //
  // Parameters:
  //   k   - wavenumber of the result [h/Mpc]
  //   out - output: the kernels of the sample
  //
  // Returns:
  //   CUDEFT_OK, or CUDEFT_ERROR if the request is invalid
  // ---------------------------------------------------------------------------
  ```

- Functions that share rules get one family block (as the `malloc*d` block of CosmoLike's `basics.c`):
  paragraphs that open with a lead phrase ("One block.", "The mirror point."). The `_v4d` and `_v8f` versions
  of a helper share one block.
- A banner (`// --- 2. THE ROWS ---`) is a label. Before each stage of a long function, a short paragraph
  gives its purpose, its quantities and what it hands to the next stage. Before every substantial loop, and
  before its OpenMP pragma: what one iteration is, what it reads and writes, and why this traversal computes
  the quantity.
- SIMD: show the scalar calculation in a comment, say what each lane holds, and explain each intrinsic at its
  first use in a file.
- Sentences in the structure of ASD-STE100, not its dictionary: keep the exact physics and code terms. One
  idea per sentence, but keep the "because" that joins a reason to its result. One idea per paragraph, rarely
  more than six lines; facts as bullets. Define every symbol and term at first use.
- No equation dumps: a short formula, then a pointer such as "(source/README.md, section The power spectrum
  at two loops)". Banners are uppercase labels; no all-caps words in sentences. No history ("old", "now",
  "originally"), dates, names of people or of other software projects. Do not explain plain C (loops, pointers,
  structs); explain OpenMP, SIMD, CUDA and C-library calls at first use.
- READMEs follow the layout of Cocoa's main README: `# Table of contents` as a numbered list with nested
  numbered items; unnumbered `#` headings with `<a name>` anchors; FAQ entries `## :interrobang: FAQ: ...?`
  under `# Appendices about <topic>` groups; steps as `**Step :one:**`. Cite a section by its title, never by a
  number. Inline math as $`x`$ on one line, display math in ```` ```math ```` blocks that end with `\qquad (n)`.
  Never `\tag{n}`: GitHub writes it as the MathML element `mlabeledtr`, which Chrome does not draw.
- Python docstrings: `Arguments:`, `Returns:` and `Raises:`, as in `python/cudeft/__init__.py`.
- Every number in a README comes from a program of the repository, from a data file that a test reads
  (`tests/data`), from a formula of the code, or is a documented fact of the hardware or of statistics, with its
  source. The times of the main example (the table in the section The times) come from `matter_power.py`.
  Measurements that explain the code, such as the gain of the buckets, counts of instructions or the limits of
  the cutoff, may come from a script outside the repository. The README then states the computer and the
  settings. Quote times only from an idle machine.

## SIMD: always SIMDe

The rule of Cosmolike Core holds here too. SIMDe gives the same operations on every processor, from one text: AVX2 on
x86 and NEON on ARM.

- Write every vector calculation with SIMDe: the types `v4d` and `v8f` of `source/kernel_types.h` and the functions
  `simde_mm256_*` and `simde_mm_*`. Never use the intrinsics of one processor (`_mm256_*`, `immintrin.h`,
  `arm_neon.h`) or `#pragma omp simd`, and do not leave a hot loop to the vectorizer of the compiler.
- The SIMDe code is compiled in every build. There is no switch to a scalar version. Scalar code stays only where the
  calculation has one number at a time, such as the triangle of the tree level.
- Write every fused multiply-add: `MADD(a, b, c)` in `spt_kernels.h` and `batch_samples.h`, `madd_v4d` and `madd_v8f`
  elsewhere, and `fma` for a double. They compute `a*b + c` with one rounding. The compiler does not fuse on its own
  (`-ffp-contract=off`), because compilers read `-ffp-contract=on` differently: GCC 13 fuses nothing with it, Clang
  does. Do not call `simde_mm256_fmadd_pd` directly: on ARM it multiplies and adds with two roundings, and `madd_v4d`
  uses the two-lane form that is fused there.
- `a*b` and `a + b` on `v4d` and `v8f` are allowed: the kernel text also serves `double` and the GPU.
- Look at the assembly before believing a gain: the number of fused operations, multiplications, additions, and loads
  and stores on the stack.

## Optimization

- Algorithms first, SIMD last. Profile before a change, measure after it, one change at a time. Judge timings
  only on an idle machine.
- Hoist: compute what does not depend on an inner index once, outside its loop. The engine evaluates the
  kernels once per sample and reuses them for every wavenumber of a bucket (source/README.md, sections Momenta
  in units of k and Buckets of wavenumbers).
- Share the lengths: a squared length and its inverse are computed once per sample (`length` of
  `spt_kernels.h`) and handed to every group that has them. The divisions are the slow operations.
- `-fno-associative-math` keeps every floating-point sum in source order, so the compiler does not vectorize a
  reduction such as `sum += a[i]*b[i]` on its own. Check the compiler remarks (`-Rpass=loop-vectorize`,
  `-Rpass-missed=loop-vectorize`) and the assembly before believing a loop is vectorized.
- Kernel functions are `static inline __attribute__((always_inline))` (the macro `KERNEL`): without it the
  compiler can leave them as calls, and the two-loop sums slow down measurably.
- The innermost index of a hot loop walks contiguous memory.
- Reproducible bits: sums split into parts that do not depend on the threads, added in a fixed order
  (`add_round`).
- 32-bit numbers only where source/README.md shows them safe (section The mixed 32-bit and 64-bit
  calculation, and source/cuda/README.md). The kernels cancel, and 32 bits can lose every digit there. Every
  change of the thresholds of `which_need_64_bits` or of the GPU limits of hard samples (`HARD_*` of
  `cuda/structs_cuda.h`) needs the regression against `tests/data/reference.txt` and the comparison with the
  64-bit result.

## Conventions

- Loop momenta are in units of the external k on the power spectrum (r = q/k); the results contain the volume
  k^3 or k^6. The bispectrum integrates over q itself.
- The loops are computed at the redshift of the input spectrum; callers rescale by D(z)^4 and D(z)^6.
- The shapes `quad`, `soundspeed`, `quad1`, `quad2`, `quad3` come without their coefficients.
- The triangle of `b_mmm`: k1 along z, k2 at the angle `k2_theta` from k1 in the xz plane, k3 = -k1 - k2.
- Open terms use the region where the open momentum is longer than the loop momentum (the infrared-safe
  integrand of arXiv:1310.0464), with the factor of the symmetry in the kernel factors; P33b uses the region
  where the open momentum is the longest of the three, and B222 three images with masks (source/README.md,
  sections Open momenta and their regions and The images of B222).
