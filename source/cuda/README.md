# cuda: the loop integrals on an NVIDIA GPU

This folder holds the code that computes the loop integrals of `cudeft` on an
NVIDIA GPU (graphics processing unit). The GPU places the samples of the loop
momenta, computes their kernels and values, and adds the values to sums in 64
bits. The processor keeps the rest of the calculation: the buckets, the
rounds, the errors and the moves of the importance grid.

The page [source/README.md](../README.md) explains the method with its
equations. Its sections [The calculation on a GPU](../README.md#gpu) and
[The mixed 32-bit and 64-bit calculation](../README.md#mixed) give the
mathematics; this page repeats only what the GPU code needs. This page
explains the code of the folder, for a reader who knows C but not CUDA. The
main page [README.md](../../README.md) shows how to install the package.

# Table of contents
1. [What the folder computes, and when](#overview)
2. [The words of GPU programming](#words)
3. [The files of the folder](#files)
4. [The flow of one call](#flow)
    1. [What the processor prepares](#prepare)
    2. [The stages of one round](#stages)
    3. [What comes back](#back)
5. [The arithmetic](#arithmetic)
    1. [Which GPU is slow in 64 bits](#slow_double)
    2. [The 32-bit stages](#stages_32bit)
    3. [The hard samples and their list](#hard)
    4. [The 64-bit correction](#correction)
6. [Memory and launches](#memory)
    1. [The memory of a call](#call_memory)
    2. [The blocks of a launch](#launches)
    3. [Sums in a block](#block_sums)
7. [Reproducibility](#reproducible)
8. [How CMake builds the folder](#cmake)
9. [Limits](#limits)

### Common questions raised by developers

10. [Appendices about running](#appendix_run)
    1. [FAQ: How is the GPU chosen?](#choose_gpu)
    2. [FAQ: How can users test the GPU code?](#test_gpu)
    3. [FAQ: What does a CUDA error message mean?](#messages)
11. [Appendices about the code](#appendix_code)
    1. [FAQ: How does one file give the functions in two precisions?](#two_precisions)
    2. [FAQ: How can developers follow one sample through the stages?](#follow)

# What the folder computes, and when <a name="overview"></a>

The GPU computes four integrals, the same as the processor:

- `p_mm` with the term `"1"`: $`P_{22} + P_{13}`$, the power spectrum at one
  loop ([The power spectrum at one loop](../README.md#one_loop));
- `p_mm` with the term `"quad"`: $`P_{22}`$ with one $`F_2`$ replaced by 1, the
  shape of a counterterm;
- `p_mm` with the term `"2"`: $`P_{15} + P_{24} + P_{33a} + P_{33b}`$, the power
  spectrum at two loops ([The power spectrum at two loops](../README.md#two_loops)).
  The code calls the first two terms P51 and P42;
- `b_mmm` with the term `"1"`: $`B_{222} + B_{321a} + B_{321b} + B_{411}`$, the
  bispectrum at one loop ([The bispectrum](../README.md#bispectrum)).

The other terms of `b_mmm`, the tree level and the counterterm shapes, need no
integral and always run on the processor.

**The words of the method.** This page uses these words of
[source/README.md](../README.md):

- A **loop momentum** is a momentum that the integral runs over. The power
  spectrum measures it in units of the wavenumber, $`\mathbf{r} = \mathbf{q}/k`$
  ([Momenta in units of k](../README.md#units_of_k)). The bispectrum samples
  $`\mathbf{q}`$ itself, in h/Mpc.
- The **cutoff** $`\Lambda`$ [h/Mpc] is the largest loop momentum, and
  $`q_{\min} = 10^{-4}`$ h/Mpc the smallest; its logarithm is
  `CUDEFT_LOG_QMIN`.
- The **lattice** is a fixed sequence of positions in the unit cube, with one
  axis for each variable of the integral: 2 at one loop, 3 for the bispectrum
  and 5 at two loops. A **point** is the number $`i`$ of a position in this
  sequence ([The lattice rule](../README.md#lattice)).
- A **replicate** is one of the 16 copies of the lattice (`CUDEFT_NREP`), each
  moved by its own random shift. The scatter of their 16 sums gives the error
  ([Replicates and errors](../README.md#errors)).
- The **importance grid** divides each axis of the cube into 64 cells of
  different widths, so that more samples fall where the integrand is large
  ([The importance grid](../README.md#grid)).
- A **sample** is point $`i`$ of one replicate, mapped through the importance
  grid: one choice of the loop momenta. So one point gives 16 samples.
- A **bucket** is a group of up to 64 wavenumbers whose $`\ln k`$ differ by at
  most $`\ln 4`$. They share their samples of $`\mathbf{r}`$
  ([Buckets of wavenumbers](../README.md#buckets)).
- A **round** is the set of points that the code adds before it computes the
  errors again. The **adaptation rounds** only move the importance grid; the
  **main rounds** give the result ([Rounds](../README.md#rounds)).
- The **allowed error** of an integral $`I`$ is
  $`\sigma_\mathrm{allowed} = \max(\epsilon_\mathrm{rel} |I|, \epsilon_\mathrm{abs})`$,
  and $`\epsilon_\mathrm{rel}`$ is the argument `epsrel`.

  With the default `epsabs_scale=True`, $`\epsilon_\mathrm{abs}`$ is `epsabs`
  times $`P_\mathrm{lin}(k)`$ for `p_mm`, or times $`|B_\text{tree}|`$ for
  `b_mmm`, with $`B_\text{tree}`$ the tree-level bispectrum of the triangle.
  With `epsabs_scale=False` it is `epsabs` itself (main page,
  [Accuracy, threads and the GPU](../../README.md#accuracy)).
- An integral is **active** while its error is above $`\sigma_\mathrm{allowed}`$
  ([Replicates and errors](../README.md#errors)).
- A **hard sample** is one whose kernels lose too many digits in 32 bits, so
  that it needs 64 bits. The other samples are **easy**
  ([The hard samples and their list](#hard)).
- The **mixed calculation** computes the easy samples in 32 bits and the hard
  samples in 64 bits. A **correction point**, an easy point whose number is a
  multiple of 64, is computed in both precisions, and these points correct the
  bias of the 32-bit values ([The 64-bit correction](#correction)).

  The processor uses it in the main rounds of two loops, if
  $`\Lambda/k_{\max} \le 250`$ for the bucket, with $`k_{\max}`$ its largest
  wavenumber. A GPU that is slow in 64 bits uses it in the same rounds and in
  the main rounds of the bispectrum (Table 7 of
  [Which GPU is slow in 64 bits](#slow_double)).

**How to use it.** The GPU computes a call of one of the four integrals if
the package has GPU code, CUDA (the interface of NVIDIA to its GPUs) finds a
GPU, and `device` is `"gpu"` or `"auto"`. We assume the active conda
environment of the [Installation](../../README.md#install) of the main page,
in a terminal at the root of this repository.

**Step :one:** Build the package with the GPU code. The appendix
[FAQ: How can users prepare a computer with an NVIDIA GPU?](../../README.md#nvidia_gpu)
of the main page lists what the build needs.

```bash
CUDEFT_GPU=ON python -m pip install ".[examples]"
```

**Step :two:** Check that the installation can use a GPU. The command prints
`True`.

```bash
python -c "import cudeft; print(cudeft.has_gpu())"
```

**Step :three:** Pass `device="gpu"` to `cudeft.p_mm` or `cudeft.b_mmm`. The
other arguments stay as for the processor. With `device="auto"`, the default,
the package uses the GPU whenever `cudeft.has_gpu()` is `True` (for `b_mmm`,
in the term `"1"` only).

```python
result = cudeft.p_mm(
    logk_eval,      # ln k of the results, k in h/Mpc
    log_plin,       # ln P of the linear spectrum, P in (Mpc/h)^3
    log_klin,       # ln k of the linear spectrum, evenly spaced
    10.0,           # cutoff lambda of the loop momenta [h/Mpc]
    "2",            # the term at two loops
    device="gpu",
)
```

The arrays of this block are placeholders. The program of
[FAQ: How can users test the GPU code?](#test_gpu), Step :three:, defines them
and runs as it is.

Table 1 shows where each part of such a call runs. A stage is a function that
runs on the GPU ([The words of GPU programming](#words)).

**Table 1.** Where each part of a call with `device="gpu"` runs.

| Part of the calculation | Where | Function | File |
| --- | --- | --- | --- |
| checks of the request | processor | `cudeft_check_pmm_request`, `cudeft_check_bispec_request` | [structs.c](../structs.c) |
| choice of the device | processor | `choose_device` | [batch.c](../batch.c) |
| the input table of the linear spectrum, and its rows for the GPU | processor | `cudeft_spectrum_init`, `make_spectrum_rows` | [structs.c](../structs.c), [cuda_batch.cu](cuda_batch.cu) |
| the buckets of wavenumbers | processor | `cudeft_make_buckets` | [batch.c](../batch.c) |
| the steps and shifts of the lattice of each round | processor | `cudeft_make_lattice` | [batch.c](../batch.c) |
| the samples of a round: momenta, kernels, values and sums | GPU | the stages `sum_*` | [cuda_batch.cu](cuda_batch.cu) |
| the weights of the cells of the importance grid | GPU | the stages `sum_*` in the adaptation rounds (`do_adapt = 1`) | [cuda_batch.cu](cuda_batch.cu) |
| the moves of the edges of the grid | processor | `adapt_grid`, `cudeft_refine_axis` | [cuda_batch.cu](cuda_batch.cu), [batch.c](../batch.c) |
| errors, the size of the next round, the active integrals | processor | `finish_round`, `cudeft_replicate_error`, `cudeft_next_goal` | [cuda_batch.cu](cuda_batch.cu), [batch.c](../batch.c) |
| the terms of `b_mmm` without an integral | processor | `cudeft_eval_bispec_tree` | [structs.c](../structs.c) |

# The words of GPU programming <a name="words"></a>

A GPU is a processor on a card of its own, with thousands of arithmetic units
and a memory of its own. The threads of one launch all run the same function,
each one on its own numbers. CUDA is the language of NVIDIA GPUs: C++ with a
few additions.

The section "CUDA FOR A READER WHO HAS NEVER USED IT" near the top of
[cuda_batch.cu](cuda_batch.cu) explains these words at length. Table 2 gives a
short definition of each.

**Table 2.** The words of GPU programming on this page.

| Word | Meaning | In the code |
| --- | --- | --- |
| host, device | the processor and the GPU. A pointer into the memory of one has no meaning on the other | `cudaMemcpyHostToDevice` |
| streaming multiprocessor (SM) | a group of arithmetic units of the GPU, with its own registers and shared memory. NVIDIA calls each arithmetic unit a CUDA core | none |
| stage | a function marked `__global__`, which the processor starts on the GPU. CUDA calls it a kernel | `sum_two_loops` |
| thread | one copy of a stage in progress. All threads run the same code, each one on its own points | `threadIdx.x` |
| block | a group of threads that runs on one SM and can share memory. Not the block of 256 samples of the processor (`LOOP_BLOCK`) | `THREADS_PER_BLOCK` = 128 |
| warp | 32 threads of a block that execute one instruction together, like the vectors of the processor (SIMD, one instruction for several numbers) with 32 lanes | `WARP` = 32 |
| lane | the number of a thread within its warp, 0 to 31 | `threadIdx.x % WARP` |
| grid of a launch | all blocks of one launch, in rows. Not the importance grid. Its size is a `dim3`, a struct of three numbers: the blocks along x, y and z | `dim3`, `blockIdx.x`, `blockIdx.y` |
| launch | the start of a stage with a grid of blocks. It returns at once, before the GPU has finished | `stage<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(...)` |
| stream | the queue in which the GPU executes launches and copies, in their order | `gpu_state.stream` |
| register | the fastest memory, private to one thread | none |
| shared memory | a small fast memory of each block, which all its threads read and write | `__shared__` |
| global memory | the main memory of the GPU, which every thread reaches and the processor fills with copies. The comments call it GPU memory | `cudaMalloc` |
| atomic addition | an addition that no other thread can interrupt, so that the additions of many threads all count | `atomicAdd` |
| occupancy | the number of threads that one SM keeps in progress at once. While some warps wait for a result, the SM runs others | `__launch_bounds__` |
| slot | one replicate of one active triangle of the bispectrum, with a row of blocks of its own | `blockIdx.y` |
| chunk | the points of a round that one pass of the mixed calculation holds | `max_chunk` |

**The size of a GPU.** For example, an RTX 3090 has 82 SMs with 128 CUDA cores
each, 10,496 in all (NVIDIA Ampere GA102 GPU Architecture whitepaper).

**A launch.** The four arguments between `<<<` and `>>>` are the grid of
blocks, the threads of each block, the bytes of extra shared memory (here 0)
and the stream. The arguments of the stage reach the GPU as copies: a struct
such as `cudeft_lattice` arrives whole, and a pointer must point into GPU
memory.

**A stage is not a kernel.** In this folder, a kernel is always a kernel
$`F_n`$ or $`G_n`$ of perturbation theory, and a GPU function is a stage.

**How a thread finds its work.** In the stages that add points, one launch
covers the points `first` ... `first + npoints - 1` of each replicate or slot,
and each thread adds `samples` of them, 4 or 16
([The blocks of a launch](#launches)). `blockIdx.x` is the number of a block
along x, and `threadIdx.x` the number of a thread in its block.

Thread number `blockIdx.x*THREADS_PER_BLOCK + threadIdx.x` of a row of blocks
adds `samples` consecutive points, in the replicate or slot of its row. The
stages of the list instead take one item for each thread. The block below is
adapted from `sum_one_loop` in [cuda_batch.cu](cuda_batch.cu):

```c
const int t = threadIdx.x;                       // number in the block
const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
for (int i=0; i<samples; i++) {
  const uint64_t offset = thread*samples + i;    // my point of the round
  const int is_active   = (offset < npoints);    // a point beyond: no work
  ...                                            // point first + offset
}
```

For example, with `samples = 4`, thread 0 adds the points `first` to
`first + 3`, thread 1 the points `first + 4` to `first + 7`, and thread 0 of
block 1 starts at `first + 512`.

**Threads without a point.** The functions that exchange numbers within a
warp, those whose names end in `_sync`, need all 32 lanes. In the stages of
the power spectrum and in `sum_bispectrum_32bit`, which call such functions
inside the loop, a thread without a point therefore still runs every
iteration. `sum_bispectrum` calls none inside its loop, and its threads stop
at the first point beyond the round.

**Branches.** If an `if` divides the 32 threads of a warp, the warp executes
both sides, one after the other. In `sum_two_loops`, a warp in which no thread
has a sample in range skips the work of its wavenumbers at once; in
`sum_two_loops_32bit`, a warp without an easy sample does the same.
`__any_sync` tells every lane whether some lane of its warp has a nonzero
argument, so the whole warp takes the same branch.

# The files of the folder <a name="files"></a>

Table 3 lists the three files of this folder.

**Table 3.** The files of this folder.

| File | Content |
| --- | --- |
| [cuda_batch.cu](cuda_batch.cu) | the functions of [../batch_gpu.h](../batch_gpu.h), the stages, the sums of a block, the rounds of a bucket and of a group of triangles |
| [batch_stages.h](batch_stages.h) | the functions that exist in 32 and in 64 bits, and the kernels of [../spt_kernels.h](../spt_kernels.h) in both. [cuda_batch.cu](cuda_batch.cu) includes it twice |
| [structs_cuda.h](structs_cuda.h) | the sizes (`THREADS_PER_BLOCK`, `MAX_LISTED`, `SLOW_DOUBLE_RATIO`, the limits of the hard samples) and the structs of the GPU code |

The folder implements the three functions that
[../batch_gpu.h](../batch_gpu.h) declares (Table 4). Without the GPU code, that
header gives versions that refuse every request, and `cudeft_gpu_available`
returns 0, so that `device="auto"` takes the processor.

**Table 4.** The functions that the folder exports.

| Function | Role | Caller in [../batch.c](../batch.c) |
| --- | --- | --- |
| `cudeft_gpu_available` | 1 if CUDA finds a GPU, else 0 | `choose_device`, `cudeft_has_batch_gpu` |
| `cudeft_gpu_pmm_batch` | the loop terms of `p_mm` at every wavenumber | `cudeft_pmm_batch` |
| `cudeft_gpu_bispec_1loop_batch` | the one-loop bispectrum of every triangle | `cudeft_bispec_batch` |

**The stages.** Table 5 lists every stage with the work of one thread. The
stages of two loops and of the bispectrum come in sets of three: the 64-bit sum,
and the two stages of the mixed calculation.

**Table 5.** The stages, and what one thread of each computes.

| Stage | One thread | Adds to |
| --- | --- | --- |
| `sum_one_loop` | `samples` points of P22 + P13 or quad, each with its mirror point, in 64 bits | `sums`, `cells` or `hits` |
| `sum_two_loops` | `samples` points of two loops in 64 bits | `sums`, `cells` or `hits` |
| `sum_two_loops_32bit` | `samples` points of two loops in 32 bits; lists the hard samples and the correction points | `sums`, `hits`, `listed` |
| `sum_two_loops_listed` | one listed point in 64 bits | `sums`, `hits` |
| `sum_bispectrum` | `samples` points of one slot in 64 bits | `sums`, `cells` |
| `sum_bispectrum_32bit` | `samples` points of one slot in 32 bits; lists the hard samples and the correction points | `sums`, `listed` |
| `sum_bispectrum_listed` | one listed point in 64 bits | `sums` |

The mirror point of `sum_one_loop` is the point $`1 - u`$ of the lattice
coordinate $`u`$ on the axis of the cosine. The two values of a pair are two
estimates of the same integral, and their errors partly cancel.

The arrays `sums`, `cells`, `hits` and `listed` lie in the GPU memory of the
call ([What comes back](#back); the list:
[The hard samples and their list](#hard)).

# The flow of one call <a name="flow"></a>

A call of `p_mm` with `device="gpu"` passes through these steps:

1. `cudeft_pmm_batch` of [../batch.c](../batch.c) checks the request, and
   `choose_device` sends it to `cudeft_gpu_pmm_batch`.
2. `cudeft_gpu_pmm_batch` builds the input table of the spectrum
   (`cudeft_spectrum_init`) and its rows for the GPU (`make_spectrum_rows`), and
   sorts the wavenumbers into buckets (`cudeft_make_buckets`).
3. `integrate_buckets` opens the stream and the memory of the call
   (`open_state`) on the first GPU that CUDA shows.
4. It computes the buckets one after the other. `integrate_bucket` adapts the
   grid of a bucket, then adds main rounds until every error is allowed or the
   rounds reach their cap.
5. `close_state` releases the stream and the memory, and `cudeft_warn_missed`
   writes one line if an integral did not reach its allowed error.

A call of `b_mmm` with the term `"1"` goes from `cudeft_bispec_batch` to
`cudeft_gpu_bispec_1loop_batch`. That function opens the stream and the memory
once (`open_state`), and computes the triangles in groups of up to 512
(`MAX_TRIANGLES`), one group after the other (`integrate_triangles`).

**Rows of a launch.** All active triangles of a group share each launch, with
one row of blocks for each slot. 512 triangles give 512 × 16 = 8192 rows,
below the 65,535 rows that CUDA allows (CUDA C++ Programming Guide, technical
specifications).

## What the processor prepares <a name="prepare"></a>

Table 6 lists what the processor copies to the GPU, and when.

**Table 6.** What the processor copies to the GPU, and when. `n` counts the
triangles of a group.

| What | Struct | When |
| --- | --- | --- |
| the rows of the linear spectrum | rows of `double2` and `float2`, read through `spectrum_double` and `spectrum_float` | once for each call (`open_state`) |
| the active wavenumbers: ln k, k³, k⁶, P(k), the weights of the adaptation, the range of ln r, with their 32-bit copies | `gpu_bucket` | every round |
| the importance grid, 64 cells on each axis | `cudeft_grid` | every adaptation round, and once after them |
| the same grid in 32 bits | `grid_float` | once, after the adaptation |
| the triangles in 64 and 32 bits | `cudeft_triangle`, `triangle_float` | once for each group |
| the list of the active triangles | `int active[n]` | once for each group, and every main round |
| the lattice: 5 steps and 16 × 5 shifts | `cudeft_lattice` | with every launch, as an argument |

**The rows of the spectrum.** The GPU reads the input table itself: ln k
evenly spaced, and straight lines in ln P against ln k between the rows
([The linear spectrum as a table](../README.md#table)). Row $`i`$ is one
`double2` or `float2`, a struct of two numbers that the GPU reads in one
access:

- 64 bits: $`P_i`$ and the slope $`\gamma_i = d\ln P/d\ln k`$ of the interval
  after row $`i`$, so that $`P(k) = P_i\, e^u`$ with
  $`u = \gamma_i (\ln k - \kappa_i)`$ and $`\kappa_i`$ the $`\ln k`$ of row $`i`$,
  as in source/README.md. For $`|u| \le 0.1`$ (`MAX_HORNER`), $`e^u`$ is its
  Taylor series to $`u^8`$, else `exp`. Here $`u`$ is a local name, not the
  lattice coordinate;
- 32 bits: $`y_i = \ln P_i`$ and the same slope, so that the line gives
  $`\ln P`$ without an exponential.

The finer table of the processor (`spectrum_table` of
[../batch.c](../batch.c)) is not used on the GPU.

**The weights of the adaptation.** In the adaptation rounds, each sample adds
$`(v/\sigma_\mathrm{allowed})^2`$, summed over the wavenumbers of the bucket,
to its cell on each axis. Here $`v`$ is the value of the sample: the
integrand times the volume of the sample ([The importance grid](../README.md#grid)).

The bucket carries $`1/\sigma_\mathrm{allowed}^2`$ of each wavenumber
(`adapt_w`), with $`1/P(k)^2`$ in the first round, before any error is known.
The bispectrum has one integral for each grid and adds $`v^2`$.

## The stages of one round <a name="stages"></a>

**One round on the processor.** `integrate_bucket` puts these steps into the
stream of the call:

1. copy the bucket to the GPU, and in an adaptation round the grid;
2. clear the sums, and the cells (adaptation round) or the hits (main round);
3. start the stages of the round;
4. copy the results back ([What comes back](#back)).

It then waits until the GPU has finished the stream (`wait_for`), and reads the
results.

`integrate_triangles` does the same for a group of triangles, with the list of
the active triangles in place of the bucket.

**In 64 bits**, step 3 is one launch: `sum_one_loop` or `sum_two_loops` for a
bucket, with one row of blocks for each of the 16 replicates, or
`sum_bispectrum`, with one row for each slot. Slot $`16a + r`$ is replicate
$`r`$ of active triangle $`a`$.

**In the mixed calculation** ([The arithmetic](#arithmetic)), step 3 cuts the
round into chunks, so that the list of points for 64 bits holds every sample
of a chunk. Each chunk passes through four steps, all in the stream of the
call:

1. clear the length of the list (`nlisted`);
2. `sum_two_loops_32bit` or `sum_bispectrum_32bit`: every point in 32 bits;
   the easy ones add their values, and the hard samples and the correction
   points go to the list;
3. copy the length of the list to the processor, and wait for it;
4. `sum_two_loops_listed` or `sum_bispectrum_listed`: the listed points in 64
   bits. An empty list skips this step.

**No waiting between stages.** All copies and launches of a call go into
its stream, and the GPU executes the stream in order. A stage therefore finds
the finished results of the stages before it. The processor waits only where
it needs a number from the GPU:

- in step 3 of each chunk, for the length of the list, which sizes the launch
  of step 4;
- at the end of each round, for the sums.

**Where the processor waits.** The copies back go into ordinary (pageable)
memory of the processor. Such a copy may wait until the stream reaches it and
the copy is complete (CUDA Runtime API, API synchronization behavior). The
processor then already waits in the copy, and `wait_for` after it finds the
stream finished.

**A stream for each call.** Several threads of a program can call the package
at the same time, and each call has its own stream. The stream is created with
`cudaStreamNonBlocking`, so it does not wait for the default stream of CUDA,
the stream that a launch or a copy uses when it names none.

## What comes back <a name="back"></a>

After each round, the processor copies back the arrays that the round fills:

- `sums`: the sum of each replicate and active integral, in every round but the
  adaptation rounds of the bispectrum. A bucket stores them as `[16][nk]`, with
  `nk` the active wavenumbers: the sum of replicate `r` and active wavenumber
  `a` lies at `r*nk + a`. A group of triangles stores `[nactive][16]`: slot
  `16a + r`.
- `hits` (main rounds of the power spectrum): for each active wavenumber, the
  number of nonzero values of replicate 0. A correction point of the mixed sum
  has two values and counts twice. `finish_round` only asks if the number is
  above 0.
- `cells` (adaptation rounds): the weight of each cell, `[ndim][64]` for a
  bucket, with `ndim` = 2 or 5 variables, and `[n][3][64]` for a group of
  triangles.

**Example.** A bucket with 3 active wavenumbers has 48 sums. The sum of
replicate 2 and active wavenumber 1 lies at $`2 \times 3 + 1 = 7`$.

`finish_round` adds the sums to the totals of each integral, computes the mean
and its error, and drops the integrals whose error is allowed
([Replicates and errors](../README.md#errors)). An integral of the power
spectrum with zero error stays active if no sample of replicate 0 gave it a
nonzero value in the round (`hits`). The results go to the places of their
wavenumbers or triangles in the request.

# The arithmetic <a name="arithmetic"></a>

A 32-bit number (`float`) has 24 significant bits, about 7 digits: one
rounding changes it by up to $`2^{-24} \approx 6 \times 10^{-8}`$ of its value. A
64-bit number (`double`) has 53, about 16 digits. The kernels subtract large
numbers that almost cancel, so 32 bits alone can leave no correct digit
([The mixed 32-bit and 64-bit calculation](../README.md#mixed)).

A GPU that is slow in 64 bits therefore uses 32 bits only where a test of the
sample allows it. It corrects the bias of the 32-bit sum with 64-bit samples
([The 64-bit correction](#correction)).

## Which GPU is slow in 64 bits <a name="slow_double"></a>

`open_state` asks CUDA for the attribute
`cudaDevAttrSingleToDoublePrecisionPerfRatio`, the ratio $`R`$: the number of
32-bit operations that the GPU does in the time of one 64-bit operation. A GPU
is **slow in 64 bits** if $`R`$ is at least `SLOW_DOUBLE_RATIO` = 8. The flag
`slow_double` of `gpu_state` records the answer.

- Some data-center GPUs of NVIDIA, such as the A100, H100 and H200, do 64-bit
  arithmetic at about half the speed of 32-bit arithmetic (NVIDIA data sheets
  of these GPUs). They use 64 bits everywhere.
- The RTX cards are slow in 64 bits: an RTX 3090 does 64 times more 32-bit
  than 64-bit operations in the same time (NVIDIA Ampere GA102 GPU
  Architecture whitepaper). They use the mixed calculation
  ([Accuracy, threads and the GPU](../../README.md#accuracy)).

No argument of `p_mm` or `b_mmm` chooses the arithmetic. Table 7 shows the
numbers that a GPU that is slow in 64 bits uses in each part of a call.

**Table 7.** The arithmetic of a GPU that is slow in 64 bits. A GPU that is
fast in 64 bits uses 64 bits in every row.

| Part of the call | Arithmetic |
| --- | --- |
| one loop and quad, all rounds | 64 bits: there is no 32-bit stage |
| the rounds that adapt the grid | 64 bits |
| main rounds of two loops, with Λ/k_max ≤ 250 for the bucket | mixed |
| main rounds of two loops, with Λ/k_max > 250 | 64 bits |
| later rounds of a bucket whose first main round had more than 55% of its samples on the list | 64 bits |
| main rounds of the one-loop bispectrum | mixed |
| the sums of all stages | 64 bits |

$`\Lambda`$ is the cutoff and $`k_{\max}`$ the largest wavenumber of the bucket
(`MAX_LN_CUTOFF_MIXED` = ln 250, `MAX_LISTED_PERCENT` = 55). A larger cutoff
gives more samples with a loop momentum beyond $`45\,k`$, which are hard
(`HARD_MAX_R2`). Above the limit, the code takes 64 bits for the whole bucket.
The 55% test counts both kinds of points on the list: the hard samples and the
correction points.

**The values of the limits.** The ratio 8 (`SLOW_DOUBLE_RATIO`), the 55%
(`MAX_LISTED_PERCENT`) and the limit 45 of $`r_2`$ (`HARD_MAX_R2`) are
constants of [structs_cuda.h](structs_cuda.h). No program or record of the
repository shows how they were chosen, so this page states only what the code
does with them.

## The 32-bit stages <a name="stages_32bit"></a>

The 32-bit stages compute the same values as the 64-bit ones, up to rounding.
What changes:

- **The point.** The lattice stores each coordinate of a point as a 64-bit
  integer $`n`$ that stands for the fraction $`n/2^{64}`$
  ([The lattice rule](../README.md#lattice)). `lattice_point_double` turns its
  upper 52 bits into the coordinate $`u`$ as a double, and `map_point_float`
  its upper 24 bits into $`u`$ as a float. So the two samples of one point lie
  within $`2^{-24}`$ of each other in each lattice coordinate $`u`$.
- **The grid.** The importance grid maps $`u`$ to the variable $`x`$ of the
  sample, with $`dx/du`$ = 64 times the width of the cell. It stretches the
  difference of the two samples by this factor, at most 64.
- **The kernels.** [../spt_kernels.h](../spt_kernels.h) is compiled for
  `float` ([FAQ: How does one file give the functions in two precisions?](#two_precisions)).
- **Logarithms instead of products.** The factors of a value at two loops can
  leave the range of a float, about $`10^{-38}`$ to $`3 \times 10^{38}`$, in an
  intermediate product. For example, $`k^6`$ alone is $`10^{-24}`$ at
  $`k = 10^{-4}`$ h/Mpc. `sample_value_float` therefore adds their logarithms
  and calls one exponential:

```math
v = \exp\left(\ln J + 6 \ln k + \ln P(q_1) + \ln P(q_2) + \ln P(k)\right)
\left[ K_\mathrm{closed} + \sum_e K_e \frac{P(k s_e)}{P(k)} \right] .
\qquad (1)
```

Here $`v`$ is the value of the sample at wavenumber $`k`$ [(Mpc/h)^3], $`J`$
the volume of the sample without the factor $`k^6`$, and $`q_i = k r_i`$ the
two loop momenta [h/Mpc]. $`K_\mathrm{closed}`$ is the kernel factor of the
closed terms P51 and P33a, those with a pair $`\mathbf{q}, -\mathbf{q}`$ inside
one kernel, which multiply $`P(k)`$.

$`K_e`$ is the kernel factor of entry $`e`$, 8 entries in all. P42 has 4: the
loop momentum of its open pair is $`\mathbf{r}_1`$, $`-\mathbf{r}_1`$,
$`\mathbf{r}_2`$ or $`-\mathbf{r}_2`$, and the other loop momentum forms the
closed pair. P33b has 4, one for each choice of the signs of $`\mathbf{r}_1`$
and $`\mathbf{r}_2`$.

The open momentum of an entry, the argument of its spectrum, is $`s_e`$ in
units of $`k`$, with $`\hat{\mathbf{k}}`$ the unit vector along $`\mathbf{k}`$:
$`\hat{\mathbf{k}} \mp \mathbf{r}_i`$ in P42, and
$`\hat{\mathbf{k}} \pm \mathbf{r}_1 \pm \mathbf{r}_2`$ in P33b
([Open momenta and their regions](../README.md#regions); `kernels_two_loops`
of [../spt_kernels.h](../spt_kernels.h)).

The bracket of equation (1) holds ratios of spectra instead of their products.

- **The bispectrum in units of $`k_1`$.** `triangle_float` measures the
  momenta in units of the side $`k_1`$, so that the squares stay near 1.
- **Spectra times a scale.** With $`P_i`$ the spectra of the sides in
  (Mpc/h)^3, `make_triangle_float` multiplies them by
  $`\mathrm{scale} = 1/\max(1, P_1 + P_2 + P_3)`$, and `bispectrum_value_float`
  the spectra at the open momenta $`|\mathbf{k}_i \pm \mathbf{q}|`$. Each term
  has two such spectra besides $`P(q)`$, so the sum is divided by
  $`\mathrm{scale}^2`$ at the end.
- **Faster functions.** The 32-bit stages call `__expf`, `__logf` and
  `__cosf`, intrinsics of CUDA (functions that the compiler turns into a few
  instructions of the GPU) that are faster and slightly less exact than
  `expf`, `logf` and `cosf`.
- **64-bit sums.** Every 32-bit value is converted to a double before it is
  added. A value that is not finite counts as 0.

## The hard samples and their list <a name="hard"></a>

**Two loops.** `is_hard` of [cuda_batch.cu](cuda_batch.cu) sends a sample to
64 bits if one of these holds, with $`r_1 \le r_2`$ the loop momenta in units
of $`k`$ and $`\hat{\mathbf{k}}`$ the unit vector along $`\mathbf{k}`$:

- $`r_1 < 0.012`$ (`HARD_MIN_R1`) or $`r_2 > 45`$ (`HARD_MAX_R2`);
- $`r_2 > 100\, r_1`$ (`HARD_MAX_RATIO`);
- a squared sum of momenta, such as $`|\hat{\mathbf{k}} - \mathbf{r}_1|^2`$ or
  $`|\hat{\mathbf{k}} \pm \mathbf{r}_1 \pm \mathbf{r}_2|^2`$, is below
  $`3 \times 10^{-5} \max(1, r_2^2)`$ (`HARD_MIN_NORM2`).

A squared sum comes from a difference such as $`1 + r_1^2 - 2\hat{\mathbf{k}}\cdot\mathbf{r}_1`$,
whose 32-bit rounding error is near $`6 \times 10^{-8} \max(1, r_2^2)`$. Below
the limit, its relative error exceeds about
$`6 \times 10^{-8}/(3 \times 10^{-5}) = 2 \times 10^{-3}`$, and the kernels
divide by it.

The rules are those of `which_need_64_bits` on the processor, except the
limit of $`r_2`$: 45 on the GPU and 12 on the processor
([The mixed 32-bit and 64-bit calculation](../README.md#mixed)).

**The bispectrum.** Let $`k_{\min}`$ and $`k_{\max}`$ be the shortest and the
longest side of the triangle (here not the wavenumbers of a bucket; the code
uses the same names, `k_min` and `k_max` of `triangle_float`).
`bispectrum_value_float` sends a sample to 64 bits if one of these holds:

- $`q < 0.015\, k_{\min}`$ (`HARD_MIN_Q`) or $`q > 45\, k_{\max}`$ (`HARD_MAX_Q`);
- $`q > 200\, k_{\min}`$ (`HARD_MAX_Q_SHORT`);
- a squared length $`|\mathbf{k}_i \pm \mathbf{q}|^2`$ is below
  $`5 \times 10^{-5} \max(q^2, k_{\max}^2)`$ (`HARD_MIN_SIDE2`).

**Why the shortest side has a limit of its own.** Each side $`k_i`$ has its
own terms, such as $`F_3(\mathbf{k}_i, \mathbf{q}, -\mathbf{q})`$: sums of terms of
order 1 that cancel to a rest of order $`(k_i/q)^2`$. At $`q = 200\, k_{\min}`$
the rest is $`(1/200)^2 = 2.5 \times 10^{-5}`$, and a 32-bit number, exact to
$`6 \times 10^{-8}`$, keeps 2 to 3 digits of it.

The comment of [structs_cuda.h](structs_cuda.h) judges this enough, because
the terms of a short side are small next to those of the other sides.

With this limit, a triangle with a very short side has many hard samples, and
it takes longer.

**A change of these limits.** A change of the limits of `which_need_64_bits` or
of the `HARD_*` limits needs the regression against `tests/data/reference.txt`
and the comparison with the 64-bit result (CLAUDE.md of the repository). On
the GPU, the tests of [FAQ: How can users test the GPU code?](#test_gpu) cover
part of this:

- `test_reference_values_on_the_gpu` compares the four integrals with the rows
  of `tests/data/reference.txt`, within 5 times the sum of $`2 \times 10^{-3}`$ and the
  epsrel of the row: 1.1% at two loops, 1.05% for the bispectrum;
- `test_squeezed_triangle_on_the_gpu` reads no reference: it compares one
  triangle with the processor (`device="cpu"`), within $`2 \times 10^{-3}`$.

Neither test sees a bias smaller than its tolerance. No argument of `p_mm` or
`b_mmm` turns the mixed calculation off. A 64-bit result of the same request
therefore comes from a GPU that is fast in 64 bits, or, for the bispectrum,
from the processor, which computes it in 64 bits.

**The list.** A 32-bit stage appends one item of 64 bits to the array `listed`
for each point that needs a 64-bit value: the hard samples, and the correction
points ([The 64-bit correction](#correction)). The lower bits of an item hold
the number of the point, and the upper bits its replicate (two loops, from bit
56, `ITEM_R_SHIFT`) or its slot (bispectrum, from bit 40, `ITEM_SLOT_SHIFT`).
The highest bit, bit 63 (`IS_CORRECTION`), is 1 for a correction point.

Example: the hard point 1000 of replicate 3 is the item
`(3 << 56) | 1000` = `0x03000000000003E8`.

`append_listed` lets lane 0 of each warp reserve the places of all listed
lanes of the warp with one `atomicAdd`. Each of these lanes then writes at the
first place plus the number of such lanes below it. Example: lanes 0, 1 and 3
have a point for the list, and the list holds 100 items; they write at 100,
101 and 102.

**Why a list.** A warp needs the same time for a 64-bit instruction with one
active lane as with 32, and on a GPU that is slow in 64 bits these
instructions take most of the time. The points that need 64 bits lie anywhere
among the others. On the list they stand next to each other, so every warp of
`sum_two_loops_listed` and `sum_bispectrum_listed` but the last one has 32 of
them.

**The size of a chunk.** The list has `MAX_LISTED` = $`2^{21}`$ places of 8
bytes: 16,777,216 bytes, 16.8 MB with 1 MB = $`10^6`$ bytes. A chunk has at most
$`2^{21}`$ samples:

- at two loops, 131,072 points of each of the 16 replicates;
- for the bispectrum, $`2^{21}/(16\, n_\mathrm{active})`$ points of each slot,
  rounded down to a multiple of 64, with $`n_\mathrm{active}`$ the active
  triangles.

The list therefore holds every sample of a chunk, even if all of them are
hard.

**A sample outside the range.** `make_sample_double` and `make_sample_float`
drop a sample of two loops whose shorter loop momentum is below $`q_{\min}`$
even at the largest wavenumber of the bucket, or whose longer one is above
$`\Lambda`$ even at the smallest. A dropped sample enters neither the 32-bit
sum nor the list, so the correction cannot repair a wrong drop in 32 bits.

**In exact numbers the test never fires.** With $`k_{\min}`$ and $`k_{\max}`$
the smallest and the largest wavenumber of the bucket, `cudeft_fill_bucket`
sets the smallest $`\ln r`$ to $`\ell_{\mathrm{lo}} = \ln q_{\min} - \ln k_{\max}`$
(`lnr_lo`) and its range $`L`$ so that $`\ell_{\mathrm{lo}} + L = \ln\Lambda - \ln k_{\min}`$.
Since $`x`$ lies in $`[0, 1]`$, only rounding can make the test fire, at $`x`$
near 0 or 1.

**The margin.** The 32-bit test therefore has a margin of $`10^{-4}`$ in
$`\ln q`$ (`RANGE_MARGIN`). Its roundings keep the order of the numbers, so the
32-bit $`\ln q`$ of a point is never further out than at $`x = 0`$ or $`x = 1`$.
There the error is at most about seven roundings of numbers of size at most
100, $`7 \times 100 \times 2^{-24} \approx 4.2 \times 10^{-5}`$: the checks
bound $`|\ln k|`$ and $`\ln\Lambda`$ by 50.

So a sample that 64 bits would keep is never dropped in 32 bits, for every
request that the checks accept, whatever the cutoff
([structs_cuda.h](structs_cuda.h), the comment of `RANGE_MARGIN`).

**Inner points.** At an inner point the 32-bit and the 64-bit $`\ln q`$ differ
by up to about $`L\,(dx/du)\, 2^{-24} \approx 3.8 \times 10^{-6} L`$:
$`4.9 \times 10^{-5}`$ for $`L = 12.9`$ ($`\Lambda = 10`$ h/Mpc), and
$`2.3 \times 10^{-4}`$, more than the margin, for the largest $`L`$ that the
checks accept, 60.6.

This matters for the test at each wavenumber (`sample_value_float`), which has
no margin. A difference there is a difference of the two values of the point,
which the correction measures.

## The 64-bit correction <a name="correction"></a>

**Why a bias.** The rounding error of a 32-bit value is a fixed function of
the sample: the same sample always gives the same error. Its average over the
samples is in general not 0. So the 32-bit sum tends to a slightly wrong
value, and more samples do not remove it.

**The sum.** Write $`f_i`$ for the value of point $`i`$ in 64 bits and $`g_i`$
for the same in 32 bits. Both include the volume of the sample, unlike the
integrand of source/README.md. The two stages of the mixed calculation add,
for each replicate,

```math
S = \sum_{\text{easy}} g_i + \sum_{\text{hard}} f_i
  + 64 \sum_{\substack{\text{easy}\\ i \bmod 64 = 0}} \left(f_i - g_i\right) .
\qquad (2)
```

- The correction points are the easy points whose number is a multiple of 64.
- `sum_two_loops_32bit` adds all terms with $`g_i`$: $`g_i`$ for an easy point,
  and $`(1 - 64)\, g_i`$ for a correction point.
- `sum_two_loops_listed` adds all terms with $`f_i`$: $`f_i`$ for a hard point,
  and $`64 f_i`$ for a correction point.
- The last sum estimates the sum of $`f_i - g_i`$ over all easy points. The
  correction adds noise, which enters the scatter of the replicates and so the
  error.

**Why one point in 64 measures the bias.** A random shift moves every point of
the lattice uniformly over the cube, so every point has the same expected
$`f_i - g_i`$. The correction points are chosen by their number, not by their
value. So 64 times their sum has the expected value of the sum over all easy
points, and $`S`$ has the mean of the 64-bit sum.

This needs a multiple of 64 points in a round, so that exactly one point in
64 has a number that is a multiple of 64. The goals of the rounds are
multiples of 64, and the code rounds the cap of the rounds down to a multiple
of 64.

This is the sum of the processor in
[The mixed 32-bit and 64-bit calculation](../README.md#mixed), with
$`J f_{64} = f_i`$ and $`J f_{32} = g_i`$. There $`f`$ is the integrand, without
the volume $`J`$.

A hard point whose number is a multiple of 64 needs no correction: the list adds
its 64-bit value once.

**Example.** For the arithmetic, take a chunk of 6400 points of each replicate.
It has 100 points whose number is a multiple of 64: 0, 64, ..., 6336 after the
start of the chunk. If 6000 points are easy and 400 hard, about 94 of these
100 are easy as well ($`6000/6400 \times 100 = 93.75`$).

The 32-bit stage adds 6000 values $`g_i`$, 94 of them times $`-63`$. The list
gets $`400 + 94 = 494`$ points: 400 hard ones with the factor 1, and 94 with
the factor 64.

The bispectrum uses the same sums, with `sum_bispectrum_32bit` and
`sum_bispectrum_listed`.

# Memory and launches <a name="memory"></a>

## The memory of a call <a name="call_memory"></a>

A call makes one allocation of GPU memory (`cudaMalloc`), in `open_state`,
because an allocation of GPU memory is slow (CUDA C++ Best Practices Guide).
Every bucket or group of triangles of the call uses it again. Its layout:

- first the struct `bucket_arrays` (power spectrum) or `bispectrum_arrays`
  (bispectrum): the bucket or the triangles, the grids, the sums, the cells,
  the hits and the list of the points for 64 bits;
- then, at the next multiple of 256 bytes, the rows of the spectrum: `nrows`
  pairs of doubles, then `nrows` pairs of floats, 24 bytes for each row.

The processor never reads the members of these structs: they lie in the memory
of the GPU, and the processor only computes their addresses for its copies.

Table 8 gives the size of each struct, from the members in
[structs_cuda.h](structs_cuda.h) (1 kB = 1000 bytes).

**Table 8.** The GPU memory of one call.

| Request | Struct | Bytes |
| --- | --- | --- |
| `p_mm`, terms `"1"` and `"quad"` | `bucket_arrays` without the list `listed` | 18,056, about 18 kB |
| `p_mm`, term `"2"` | `bucket_arrays` | 16,795,272, about 16.8 MB |
| `b_mmm`, term `"1"` | `bispectrum_arrays` | 19,781,640, about 19.8 MB |

Add up to 255 bytes, which start the rows at a multiple of 256, and 24 bytes
for each row of the spectrum: 28.8 kB for 1200 rows. For example, the rows of
the terms `"1"` and `"quad"` start at byte 18,176.

On the processor, the bispectrum also needs a workspace of about 3.1 MB
(`bispectrum_host`, 3,078,160 bytes), which `cudeft_gpu_bispec_1loop_batch`
allocates once.

## The blocks of a launch <a name="launches"></a>

Every launch uses blocks of 128 threads. Table 9 lists the grids of the
launches.

**Table 9.** The blocks of each launch. `n` is the number of points of each
replicate or slot in the launch, and `blocks(n, samples)` is
n/(128 × `samples`), rounded up.

| Stage | Blocks along x | Rows (y) | Points of a thread (`samples`) |
| --- | --- | --- | --- |
| `sum_one_loop` | `blocks(n, samples)` | 16 replicates | 4, or 16 from 32,768 points on |
| `sum_two_loops`, `sum_two_loops_32bit` | `blocks(n, samples)` | 16 replicates | 4, or 16 from 65,536 points on |
| `sum_two_loops_listed` | `blocks(nlisted, 1)` | 1 | 1 |
| `sum_bispectrum`, `sum_bispectrum_32bit` | `blocks(n, samples)` | 16 × active triangles | 4, or 16 from 65,536 points on |
| `sum_bispectrum_listed` | `blocks(nlisted, 1)` | 1 | 1 |

**Why the number of points of a thread changes.** Each block copies the bucket
and the grid into its shared memory once, and adds its totals to the sums once.
More points for each thread give fewer blocks, and so less of both. Fewer
points give more blocks, so that a small round still fills the GPU. Example:
16,384 points with 4 for each thread, and 65,536 points with 16, both give 32
blocks for each replicate, 512 blocks in all.

The stages of the list give each thread one point. Its 64-bit kernels take much
longer than the copy of the bucket and the grid, and many small blocks spread
evenly over the SMs. `sum_bispectrum_listed` copies nothing to shared memory:
the items of one block can belong to different triangles.

**Shared memory.** A block of `sum_two_loops` holds the bucket (3,136 bytes),
the grid (2,600), the totals of its warps (2,048) and the weights of the cells
(2,560): 10,344 bytes, about 10 kB.

**Registers.** `sum_two_loops_32bit` carries `__launch_bounds__(128, 4)`, and
`sum_bispectrum_32bit` `__launch_bounds__(128, 3)`. The compiler then keeps the
registers of a thread few enough that at least 4 or 3 blocks fit on one SM at
once. While some warps wait for a result, the SM has others to run.

## Sums in a block <a name="block_sums"></a>

The values of the samples reach the sums in three steps:

1. `warp_sum` adds the 32 values of a warp in a fixed tree of
   `__shfl_down_sync`: lane $`l`$ adds the value of lane $`l + d`$ to its own,
   for $`d`$ = 16, 8, 4, 2 and 1. Lane 0 then holds the sum.
2. Lane 0 of each warp adds this sum to its column of a shared array, and
   `add_block` of cuda_batch.cu (not the processor function `SPT(add_block)` of
   [../batch_samples.h](../batch_samples.h)) adds the four columns of a block in
   a fixed order.
3. Thread $`j`$ of the block adds the total of wavenumber $`j`$ to the sums in
   the memory of the GPU, with one `atomicAdd`. A block of the bispectrum has
   one sum, its slot, and thread 0 adds it. A total of zero is not added.

Steps 1 and 2 have a fixed order. Step 3 adds the blocks in the order in which
they finish. One atomic addition for each block and wavenumber, instead of one
for each sample and wavenumber, keeps the waits of the atomic additions few.

**The stages of the list.** `sum_two_loops_listed` and `sum_bispectrum_listed`
skip steps 2 and 3. Neighboring items of the list almost always belong to one
replicate or slot. `add_listed` then adds the 32 values of a warp with
`warp_sum`, and lane 0 makes one `atomicAdd`. If the lanes of a warp belong to
several sums, each lane with a nonzero value makes its own.

The counts `hits` use `__ballot_sync`, which gives every lane a 32-bit mask of
the lanes with a nonzero value; lane 0 adds the number of 1 bits. The weights
of the cells are added with `atomicAdd` in shared memory, then once for each
nonzero cell of the block in the memory of the GPU.

# Reproducibility <a name="reproducible"></a>

A sum of floating-point numbers depends on the order of its additions,
because every addition rounds
([How the bits stay reproducible](../README.md#bits)). On the GPU:

- **The lattice is fixed.** The lattice positions are 64-bit integers that
  follow from the seed, a fixed integer for each kind of integral
  (`cudeft_make_rounds` of [../batch.c](../batch.c)), with the formula of
  `lattice_points`. The GPU and the processor use the same points of the
  lattice, up to the cap of the bispectrum (below).
- **The order of the sums is not.** The blocks, and in the stages of the list
  the warps, add their totals with `atomicAdd` in the order in which they
  finish, which changes from run to run. The last bits of the sums therefore
  change from run to run.
- **The grid follows.** The weights of the cells are added the same way, so
  the edges of the grid differ in their last bits too. Such a difference can
  move a sample into another cell, or from the easy to the hard samples. The
  results therefore change from run to run by more than rounding, but by much
  less than the requested error.
- **The list.** The order of the list changes from run to run,
  but each item names its own point.

The GPU and the processor agree within their errors, not in every bit:

- the GPU computes the angle with `cospi` and the 32-bit stages with `__cosf`,
  the processor with its own function `cos_pi_v4d`;
- the exponentials are `exp` and `__expf` of CUDA on the GPU, and the functions
  of [../kernel_types.h](../kernel_types.h), such as `exp_v4d`, on the
  processor;
- the GPU reads $`P`$ from the input rows, the processor from its finer table;
- a GPU that is slow in 64 bits computes most samples in 32 bits, with other
  limits of the hard samples than the processor;
- `finish_round` keeps an integral with zero error active only by its `hits`,
  and the bispectrum has no hits (see [Limits](#limits));
- for the bispectrum, the GPU rounds the cap of the points down to a multiple
  of 64, and the processor does not. For an `n_calls` above 524,288 that is
  not a multiple of 16, the two stop at different caps.

**Compiler flags.** The flags `-fno-fast-math`, `-fno-associative-math` and
`-ffp-contract=off` of [CMakeLists.txt](../../CMakeLists.txt) reach the C and
C++ files only. The CUDA compiler nvcc compiles the CUDA file with its own
defaults, without a fast-math flag.

One of these defaults differs from the C files. A fused multiply-add computes
$`a b + c`$ with one rounding, as `fma(a, b, c)` does. In the GPU functions,
nvcc fuses a multiplication and an addition in this way where it can (its
option `--fmad`, true by default; NVIDIA CUDA Compiler Driver NVCC
documentation). The C files fuse only where the code writes it: `fma`, `MADD`,
`madd_v4d` and `madd_v8f`.

# How CMake builds the folder <a name="cmake"></a>

[CMakeLists.txt](../../CMakeLists.txt) compiles this folder when the option
`CUDEFT_GPU` is `ON`. Its default is the environment variable of the same name,
so `CUDEFT_GPU=ON python -m pip install .` turns it on. It runs these steps:

1. `check_language(CUDA)` looks for the CUDA compiler `nvcc`, or the one that
   the environment variable `CUDACXX` names. Without one, the configuration
   (the first step of CMake, which writes the build commands) stops with a
   message that starts with
   `CUDEFT_GPU=ON needs the NVIDIA CUDA toolkit (nvcc not found)`
   (main page, [FAQ: Why is nvcc not found?](../../README.md#nvcc)).
2. It takes the CUDA architectures from `CMAKE_CUDA_ARCHITECTURES` or from the
   environment variable `CUDAARCHS`.
3. Without either, it compiles for the GPU of the computer that builds
   (`native`). This needs CMake 3.24 or later. An older CMake stops with the
   message `CMake <version> cannot detect the GPU. Set CUDAARCHS or use CMake 3.24+.`
   On a computer without a GPU, such as the login node of a cluster, set
   `CUDAARCHS` before the build.
4. `enable_language(CUDA)` turns CUDA on, with the C++17 standard for the CUDA
   file.
5. `add_library(cudeft_cuda STATIC source/cuda/cuda_batch.cu)` compiles the
   one CUDA file into a static library, an archive of compiled files that the
   module links. [batch_stages.h](batch_stages.h) and
   [structs_cuda.h](structs_cuda.h) enter it by `#include`.
6. The library defines `CUDEFT_HAS_BATCH_GPU` for itself and for the module
   (`PUBLIC`), so [../batch_gpu.h](../batch_gpu.h) declares the functions of
   this folder instead of the versions that refuse. The Python module
   `_cudeft` links the library.

A CUDA architecture is a generation of NVIDIA GPUs, written as its compute
capability (the version number of the GPU hardware) times 10: 80 for an A100
(compute capability 8.0), 86 for an RTX 3090 and 90 for an H100 (NVIDIA, CUDA
GPUs and their compute capabilities). Code for one generation does not run on
an older one.

The appendix
[FAQ: How can users prepare a computer with an NVIDIA GPU?](../../README.md#nvidia_gpu)
of the main page lists the values of `CUDAARCHS`.

**Real and virtual code.** CMakeLists.txt passes the value of
`CMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS` to CMake unchanged, or `native`. For
a number without a suffix, such as `86`, CMake generates both the real code of
that generation and its virtual code, PTX (CMake documentation,
CUDA_ARCHITECTURES). That documentation does not say what `native` generates.

The stages add doubles with `atomicAdd`, which needs the architecture 60 or
later (CUDA C++ Programming Guide, atomic functions).

# Limits <a name="limits"></a>

- **Four integrals.** The GPU computes the terms `"1"`, `"quad"` and `"2"` of
  `p_mm`, and the term `"1"` of `b_mmm`. The other terms of `b_mmm` have no
  integral and run on the processor.
- **One GPU for each process.** A call uses the first GPU that CUDA shows
  ([FAQ: How is the GPU chosen?](#choose_gpu)).
- **No choice of the arithmetic.** The ratio of the GPU decides between 64 bits
  and the mixed calculation ([Which GPU is slow in 64 bits](#slow_double)).
- **Digits.** The results change from run to run, by much less than the
  requested error ([Reproducibility](#reproducible)).
- **A zero integral of the bispectrum.** A triangle whose replicates all give
  zero has zero error, and on the GPU it leaves the active list after the first
  main round. The processor keeps such an integral active until a sample gives
  a nonzero value, or the cap is reached.
- **No errors, one warning.** As on the processor, the functions return the
  values, not their errors. One line on the standard error stream counts the
  integrals of a call that do not reach their allowed error before the cap of
  the rounds
  ([FAQ: What are the known limits?](../../README.md#limits)).
- **Processes.** `fork` is the call of the operating system that copies a
  running process, the default of `multiprocessing` on Linux. After a call on
  the GPU, or after `cudeft.has_gpu()`, a copy made with `fork` cannot use the
  GPU. Start the processes before the first call and before `has_gpu()`, or
  use the start method `"spawn"`
  ([FAQ: What are the known limits?](../../README.md#limits)).
- **The architectures of the build.** The module runs on the GPU generations
  that the build named ([How CMake builds the folder](#cmake)), from the
  architecture 60 on. A newer generation can also run it if the build holds
  virtual code (PTX, an intermediate form of the GPU code): the NVIDIA driver
  compiles that code at the first launch (CUDA C++ Programming Guide,
  just-in-time compilation).

# Appendices about running <a name="appendix_run"></a>

## :interrobang: FAQ: How is the GPU chosen? <a name="choose_gpu"></a>

CUDA numbers the GPUs that a program can see, from 0. The environment variable
`CUDA_VISIBLE_DEVICES` sets which GPUs these are. For example,
`CUDA_VISIBLE_DEVICES=2` shows only the third GPU, which is then number 0.

Every call on the GPU computes on GPU 0. It also makes GPU 0 the current GPU
of the calling thread (`cudaSetDevice`), for other CUDA code in that thread as
well. An MPI program, a program that runs as several processes with the
Message Passing Interface, can give each of its processes a GPU of its own
([FAQ: How can each walker of an MCMC use its own GPU?](../../README.md#mpi)).

We assume the active conda environment of the
[Installation](../../README.md#install) of the main page, in a terminal opened
for these steps.

**Step :one:** List the GPUs of the computer with their numbers. The program
`nvidia-smi` comes with the NVIDIA driver and numbers the GPUs by their place
on the PCI bus, the connection of the cards to the main board of the
computer.

```bash
nvidia-smi -L
```

**Step :two:** Give CUDA the same order. By default, CUDA numbers the GPUs with
the fastest first (`CUDA_DEVICE_ORDER=FASTEST_FIRST`; CUDA C++ Programming
Guide, CUDA environment variables).

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

**Step :three:** Show only the second GPU of the list of Step :one: to the
programs of this terminal. Set the variable before Python starts.

```bash
export CUDA_VISIBLE_DEVICES=1
```

`CUDA_VISIBLE_DEVICES` also accepts the UUID that `nvidia-smi -L` prints, a
unique name of each GPU: `GPU-` followed by hexadecimal digits. A UUID names
one GPU, whatever the order of the numbers.

**Step :four:** Start Python in the same terminal. Every call with
`device="gpu"` then computes on the GPU of Step :three:.

## :interrobang: FAQ: How can users test the GPU code? <a name="test_gpu"></a>

We assume the active conda environment of the
[Installation](../../README.md#install) of the main page, an installation with
`CUDEFT_GPU=ON`, and a terminal at the root of this repository.

**Step :one:** Install pytest, with the bounds of `pyproject.toml`. Do not use
the extra `".[test]"` here: pip would build the package again, and without
`CUDEFT_GPU=ON` that build has no GPU code.

```bash
python -m pip install "pytest>=8,<10"
```

**Step :two:** Run the tests of the GPU, whose names end in `on_the_gpu`.

```bash
python -m pytest tests/test_cudeft.py -k on_the_gpu
```

The option `-k on_the_gpu` selects five tests of
[tests/test_cudeft.py](../../tests/test_cudeft.py). pytest skips them, with
the reason `no GPU`, if `cudeft.has_gpu()` is `False`. The shorter `-k gpu`
would also select two cases of `test_wrong_arguments`, whose names contain the
text of a message about the device.

- `test_reference_values_on_the_gpu`, with four cases: the terms `"1"`,
  `"quad"` and `"2"` of `p_mm`, and `"1"` of `b_mmm`. Each case computes the
  rows of `tests/data/reference.txt` with `device="gpu"` and compares them with
  the reference values.
- `test_squeezed_triangle_on_the_gpu`: the triangle $`k_1 = 0.1`$ h/Mpc,
  $`k_2 = 10^{-3}`$ h/Mpc at the angle 2 rad, on both devices. On a GPU that
  is slow in 64 bits, every sample with $`q > 200\, k_2 = 0.2`$ h/Mpc is hard,
  because $`k_2`$ is the shortest side (`HARD_MAX_Q_SHORT`). The other
  `HARD_*` limits add their own hard samples
  ([The hard samples and their list](#hard)).

The section [The GPU](../../tests/README.md#gpu) of tests/README.md explains
both tests and their limits.

**Step :three:** Compare the GPU with the processor on a request of your own.
The allowed error of the two-loop term is often the absolute part,
$`\epsilon_\mathrm{abs}`$ = `epsabs` × $`P_\mathrm{lin}(k)`$, so the relative
difference alone can look large where the term is small. The last line
therefore prints the difference in units of the allowed error.

Each result reaches an error of at most its allowed error, unless the call
warns, and both devices use the same points of the lattice. So the entries are
of order 1 or smaller. They are not 0, because the two devices round
differently and, on a GPU that is slow in 64 bits, compute other samples in
32 bits ([Reproducibility](#reproducible)).

```python
import numpy as np
import cudeft

logk_eval = np.log(np.geomspace(0.01, 0.3, 10))           # ln k of the results, k in h/Mpc
log_klin  = np.linspace(np.log(1e-4), np.log(10.0), 1200) # ln k of the rows, evenly spaced
log_plin  = np.log(2.0e4) - 1.5*np.abs(log_klin - np.log(0.02))  # a test spectrum, P in (Mpc/h)^3
epsrel = 1e-3                                             # the defaults of p_mm
epsabs = 5e-4                                             # in units of P_lin(k)
results = {}
for device in ["cpu", "gpu"]:
    results[device] = cudeft.p_mm(
        logk_eval,
        log_plin,
        log_klin,
        10.0,                 # cutoff lambda [h/Mpc]
        "2",                  # the term at two loops
        epsrel=epsrel,
        epsabs=epsabs,
        device=device,
    )
P_lin   = np.exp(np.interp(logk_eval, log_klin, log_plin))  # the straight lines of the table
allowed = np.maximum(epsrel*np.abs(results["cpu"]), epsabs*P_lin)  # the allowed error of each k
print((results["gpu"] - results["cpu"])/allowed)
```

## :interrobang: FAQ: What does a CUDA error message mean? <a name="messages"></a>

When a CUDA call fails, the code writes one line to stderr, and Python raises a
`ValueError` (main page,
[FAQ: What does a ValueError of p_mm or b_mmm mean?](../../README.md#valueerror)).
The line starts with the date, the time, the word `error` and the place in the
code, and it names the action and CUDA's own description of the error:

```text
<date> <time> error .../cuda_batch.cu:<line>: cudeft CUDA: allocating the memory failed: out of memory
```

The place is the line of `log_error` in the function `failed` of
cuda_batch.cu, which writes every CUDA message, so it is the same for every
error. The action in the text, such as `allocating the memory`, names the call
that failed.

**An error of a stage.** A stage that fails while it runs reports nothing
itself: CUDA returns its error at a later call. Every wait of the code follows
a copy from the GPU into ordinary processor memory, and that copy may itself
wait for the stream ([The stages of one round](#stages)). So an error of a
stage appears as `copying from the GPU failed` or as
`waiting for the GPU failed`.

Table 10 lists the messages of this folder and of [../batch.c](../batch.c)
that concern the GPU, with a possible cause of each.

**Table 10.** Messages about the NVIDIA GPU, and a possible cause.

| Message | A possible cause |
| --- | --- |
| `cudeft: device = 'gpu', but there is no GPU, or the package was installed without CUDEFT_GPU=ON` | no GPU, no NVIDIA driver, a `CUDA_VISIBLE_DEVICES` that hides every GPU, or an installation without GPU code |
| `selecting the GPU failed: ...` | the GPU is not available to this program |
| `asking for the speed in 64 bits failed: ...` | the GPU is not available to this program |
| `allocating the memory failed: ...` | other programs use the memory of the GPU |
| `opening a stream failed: ...` | the GPU has no resources left |
| `starting a stage failed: ...` | the module has no code for the generation of this GPU ([How CMake builds the folder](#cmake)) |
| `copying from the GPU failed: ...` | a stage that failed while it ran, if the copy waited for the stream; or an earlier error of a stage |
| `waiting for the GPU failed: ...` | a stage that failed while it ran, if the copy before the wait did not report it |
| `copying to the GPU failed`, `clearing memory of the GPU failed`, `closing the stream failed`, `releasing the memory failed` | an earlier error of a stage, which CUDA reports at the next call |
| `no memory for ... wavenumbers`, `no memory for ... triangles`, `no memory to sort ... wavenumbers` | the processor has no memory for the arrays of the request |

# Appendices about the code <a name="appendix_code"></a>

## :interrobang: FAQ: How does one file give the functions in two precisions? <a name="two_precisions"></a>

[batch_stages.h](batch_stages.h) holds its functions once, written with four
macros:

- `REAL` is the number type, `float` or `double`.
- `STAGE(x)` is the name of `x` in this precision. `##` glues two words into
  one, so `STAGE(place_momenta)` becomes `place_momenta_double` or
  `place_momenta_float`.
- `MATH(x)` is the function `x` of `math.h` for `REAL`: `sqrt` and `sqrtf`,
  `fma` and `fmaf`.
- `FAST(x)` is the same in 64 bits, and the faster intrinsic `__xf` in 32
  bits: `exp` and `__expf`, `log` and `__logf`.

[cuda_batch.cu](cuda_batch.cu) includes the file twice. The block below is
adapted from it:

```c
#define REAL double
#define STAGE(x) x##_double
#define MATH(x) x
#define FAST(x) x
#include "batch_stages.h"
#undef REAL
...
#define REAL float
#define STAGE(x) x##_float
#define MATH(x) x##f
#define FAST(x) __##x##f
#include "batch_stages.h"
```

**The kernels.** [batch_stages.h](batch_stages.h) includes
[../spt_kernels.h](../spt_kernels.h) with the macros that this header needs.
`SPT(x)` is `STAGE(x)`, and `KERNEL` is `static __device__ __forceinline__`, a
function of the GPU that the compiler copies into every stage that calls it.

`RC(x)` turns a constant into a `REAL`, `MADD(a, b, c)` is `MATH(fma)`, `LOG(x)`
is `FAST(log)`, and `IF_LARGER` is a plain `?:`, because each thread computes
one sample. The processor, the scalar code and the GPU thus compute the same
formulas.

**The stages have one precision each.** The stages themselves are written in
[cuda_batch.cu](cuda_batch.cu), once each: `sum_two_loops` calls the `_double`
functions, and `sum_two_loops_32bit` the `_float` ones.

## :interrobang: FAQ: How can developers follow one sample through the stages? <a name="follow"></a>

Take a bucket at two loops that uses the mixed calculation, on a GPU that is
slow in 64 bits. Its first main round adds the points 0 ... 16383 of each
replicate, the first goal of two loops. Assume two conditions after that
round: the largest ratio of error to allowed error is at most 2
(`cudeft_next_goal`), and at most 55% of its samples were on the list.

The second main round then doubles the goal, stays mixed, and adds the points
16384 ... 32767. That round has `first = 16384`, `npoints = 16384`, one chunk
(16,384 ≤ 131,072), and 4 points for each thread (16,384 < 65,536).

Follow point 20032 of replicate 3 through this round:

1. `sum_two_loops_32bit`: the point is number $`20032 - 16384 = 3648`$ of the
   round, the first point of thread $`3648/4 = 912`$. That thread is thread
   $`912 - 7 \times 128 = 16`$ of block 7 in the row `blockIdx.y = 3`, lane 16
   of warp 0.
2. `make_sample_float` places the point and classifies it as outside, hard or
   easy. If it is easy, the
   thread adds its value $`g`$ at every active wavenumber `a` to the totals of
   warp 0, and the block adds them to `sums[3*nk + a]`.
3. The point is a multiple of 64: $`20032 = 64 \times 313`$. If it is easy, it
   is therefore a correction point: step 2 adds $`(1 - 64)\, g`$ instead of
   $`g`$, and appends the item `IS_CORRECTION | (3 << 56) | 20032` to the list.
   A thread of `sum_two_loops_listed` places the point again in 64 bits and
   adds $`64 f`$ to `sums[3*nk + a]`, through `add_listed`.
4. If the point is hard instead, step 2 adds no value and appends the item
   `(3 << 56) | 20032`. The thread of `sum_two_loops_listed` then adds $`f`$.
5. After the wait, `finish_round` adds `sums` to the totals of each active
   wavenumber, and computes its mean and error.

The appendix
[FAQ: How can developers follow one integral through the code?](../README.md#follow)
of source/README.md follows one integral through the code of the processor.
