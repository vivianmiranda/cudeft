# cuda: the loop integrals on an NVIDIA GPU

This folder holds the code that computes the loop integrals of `cudeft` on an
NVIDIA GPU. The GPU places the samples of the loop momenta, computes their
kernels and values, and adds them to sums in 64 bits. The processor keeps the
rest of the calculation: the buckets, the importance grid, the rounds and the
errors.

The page [../README.md](../README.md) explains the method with its equations.
Its sections [The calculation on a GPU](../README.md#gpu) and
[The mixed 32-bit and 64-bit calculation](../README.md#mixed) give the
mathematics, and this page does not repeat them. This page explains the code
of the folder, for a reader who knows C but not CUDA. The main page
[README.md](../../README.md) shows how to install the package.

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
    1. [The memory of a worker](#worker_memory)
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
- `p_mm` with the term `"quad"`: $`P_{22}`$ with one $`F_2`$ replaced by 1;
- `p_mm` with the term `"2"`: $`P_{15} + P_{24} + P_{33a} + P_{33b}`$ (P51 and P42 in the code), the power
  spectrum at two loops ([The power spectrum at two loops](../README.md#two_loops));
- `b_mmm` with the term `"1"`: $`B_{222} + B_{321a} + B_{321b} + B_{411}`$, the
  bispectrum at one loop ([The bispectrum](../README.md#bispectrum)).

The other terms of `b_mmm` need no integral and always run on the processor.

The page uses these words of [../README.md](../README.md):

- A **point** is a number $`i`$ of the lattice in the unit cube
  ([The lattice rule](../README.md#lattice)). A **sample** is point $`i`$ of one
  replicate, mapped through the importance grid: one choice of the loop
  momenta. So one point gives 16 samples.
- A **replicate** is one of the 16 copies of the lattice, each with its own
  random shift. The scatter of their sums gives the error
  ([Replicates and errors](../README.md#errors)).
- A **bucket** is a group of up to 64 wavenumbers that share their samples, in
  units of $`k`$ ([Buckets of wavenumbers](../README.md#buckets)).
- A **round** is the set of samples that the code adds before it computes the
  errors again ([Rounds](../README.md#rounds)).
- A **hard sample** is one whose kernels lose too many digits in 32 bits
  ([The hard samples and their list](#hard)).

**How to use it.** The GPU computes a call when the package has GPU code, CUDA
finds a GPU, and `device` is `"gpu"` or `"auto"`. We assume the active conda
environment of the
[Installation](../../README.md#install) of the main page, in a terminal at the
root of this repository.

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
the package uses the GPU whenever `cudeft.has_gpu()` is `True`.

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

**Table 1.** Where each part of a call with `device="gpu"` runs. The functions
are those of [../batch.c](../batch.c) and of this folder.

| Part of the calculation | Where | Function |
| --- | --- | --- |
| checks of the request, choice of the device | processor | `cudeft_check_pmm_request`, `choose_device` |
| the rows of the linear spectrum | processor | `cudeft_spectrum_init`, `make_spectrum_rows` |
| the buckets of wavenumbers | processor | `cudeft_make_buckets` |
| the samples of a round: momenta, kernels, values and sums | GPU | the stages `sum_*` |
| the weights of the cells of the importance grid | GPU | the stages `sum_*` with `do_adapt = 1` |
| the moves of the edges of the grid | processor | `adapt_grid`, `cudeft_refine_axis` |
| errors, the size of the next round, the active integrals | processor | `finish_round`, `cudeft_replicate_error`, `cudeft_next_goal` |
| the bispectrum without an integral | processor | `cudeft_eval_bispec_tree` |

# The words of GPU programming <a name="words"></a>

A GPU (graphics processing unit) is a processor on a card of its own, with
thousands of arithmetic units and a memory of its own. All units run the same
function at the same time, each one on other numbers. CUDA is the language of
NVIDIA GPUs: C++ with a few additions.

The section "CUDA FOR A READER WHO HAS NEVER USED IT" at the top of
[cuda_batch.cu](cuda_batch.cu) explains these words at length. Table 2 gives
a short definition of each.

**Table 2.** The words of GPU programming on this page.

| Word | Meaning | In the code |
| --- | --- | --- |
| host, device | the processor and the GPU. A pointer into the memory of one has no meaning on the other | `cudaMemcpyHostToDevice` |
| thread | one copy of a GPU function. All threads run the same code, each one on its own samples | `threadIdx.x` |
| block | a group of threads that start together on one streaming multiprocessor and can share memory. Not the block of 256 samples of the processor (`LOOP_BLOCK`) | `THREADS_PER_BLOCK` = 128 |
| grid of a launch | all blocks of one launch, in rows. Not the importance grid | `dim3`, `blockIdx.x`, `blockIdx.y` |
| streaming multiprocessor (SM) | a group of arithmetic units with its own registers and shared memory; it runs whole blocks. NVIDIA calls each arithmetic unit a CUDA core, so one SM holds many CUDA cores (the RTX 3090 has 82 SMs) | none |
| warp | 32 threads of a block that execute one instruction together, like a SIMD vector with 32 lanes | `WARP` = 32 |
| lane | the number of a thread within its warp, 0 to 31 | `t % WARP` |
| stage | a function marked `__global__`, which the processor starts on the GPU. CUDA calls it a kernel | `sum_two_loops` |
| launch | the start of a stage in a grid of blocks. It returns at once | `stage<<<grid, THREADS_PER_BLOCK, 0, s->stream>>>(...)` |
| stream | the queue in which the GPU executes launches and copies, in their order | `gpu_state.stream` |
| register | the fastest memory, private to one thread | none |
| shared memory | a small fast memory of each block, which all its threads read and write | `__shared__` |
| global memory | the main memory of the GPU | `cudaMalloc` |
| atomic addition | an addition that no other thread can interrupt, so that the additions of many threads all count | `atomicAdd` |
| occupancy | the number of threads that one SM keeps in progress at once | `__launch_bounds__` |
| worker | a thread of the processor that drives one stream of one GPU | `gpu_state` |
| slot | one replicate of one active triangle, a row of blocks of the bispectrum | `blockIdx.y` |
| chunk | the points of a round that one pass of the mixed calculation holds | `max_chunk` |

**A stage is not a kernel.** In this folder, a kernel is always a kernel
$`F_n`$ or $`G_n`$ of perturbation theory, and a GPU function is a stage.

**How a thread finds its work.** A thread of a sum stage adds `samples`
consecutive points. The block below is adapted from `sum_one_loop` in
[cuda_batch.cu](cuda_batch.cu):

```c
const uint64_t thread = (uint64_t) blockIdx.x*THREADS_PER_BLOCK + t;
for (int i=0; i<samples; i++) {
  const uint64_t offset = thread*samples + i;   // my point of the round
  const int is_active   = (offset < npoints);   // a point beyond: no work
  ...                                           // point first + offset
}
```

For example, with `samples = 4`, thread 0 adds the points `first` to
`first + 3`, thread 1 the points `first + 4` to `first + 7`, and thread 0 of
block 1 starts at `first + 512`. A thread without a point still runs the loop:
the functions that exchange numbers within a warp need all 32 lanes.

**Branches.** If an `if` divides the 32 threads of a warp, the warp executes
both sides, one after the other. A warp in which no thread has a sample in
range skips the work of its wavenumbers at once (`__any_sync`).

# The files of the folder <a name="files"></a>

**Table 3.** The files of this folder.

| File | Content |
| --- | --- |
| [cuda_batch.cu](cuda_batch.cu) | the functions of [../batch_gpu.h](../batch_gpu.h), the stages, the sums of a block, the rounds of a bucket and of a group of triangles |
| [batch_stages.h](batch_stages.h) | the functions that exist in 32 and in 64 bits, and the kernels of [../spt_kernels.h](../spt_kernels.h) in both. [cuda_batch.cu](cuda_batch.cu) includes it twice |
| [structs_cuda.h](structs_cuda.h) | the sizes (`THREADS_PER_BLOCK`, `MAX_LISTED`, `SLOW_DOUBLE_RATIO`, the limits of the hard samples) and the structs of the GPU code |

The folder implements the three functions that
[../batch_gpu.h](../batch_gpu.h) declares (Table 4). Without the GPU code, that
header gives versions that refuse the request.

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

# The flow of one call <a name="flow"></a>

A call of `p_mm` with `device="gpu"` passes through these steps:

1. `cudeft_pmm_batch` of [../batch.c](../batch.c) checks the request, and
   `choose_device` sends it to `cudeft_gpu_pmm_batch`.
2. `cudeft_gpu_pmm_batch` stores the input spectrum, builds its rows for the
   GPU (`make_spectrum_rows`), and sorts the wavenumbers into buckets.
3. `integrate_buckets` starts two workers for each GPU, with OpenMP, but no
   more workers than buckets. Each worker opens its stream and memory
   (`open_state`).
4. The workers take the buckets one at a time. `integrate_bucket` adapts the
   grid of a bucket, then adds rounds until every error is allowed.
5. Each worker releases its stream and memory (`close_state`).

A call of `b_mmm` with the term `"1"` goes from `cudeft_bispec_batch` to
`cudeft_gpu_bispec_1loop_batch`. One worker on GPU 0 computes the triangles in
groups of up to 512 (`MAX_TRIANGLES`), one group after the other
(`integrate_triangles`). All active triangles of a group share each launch.

## What the processor prepares <a name="prepare"></a>

**Table 6.** What the processor copies to the GPU, and when. `nk` counts the
active wavenumbers of a bucket, and `n` the triangles of a group.

| What | Struct | When |
| --- | --- | --- |
| the rows of the linear spectrum | `spectrum_double`, `spectrum_float` | once for each worker (`open_state`) |
| the active wavenumbers: $`\ln k`$, $`k^3`$, $`k^6`$, $`P(k)`$, the weights of the grid, the range of $`\ln r`$ | `gpu_bucket` | every round |
| the importance grid, 64 cells on each axis | `cudeft_grid` | every adaptation round, and once after them |
| the same grid in 32 bits | `grid_float` | once, after the adaptation |
| the triangles in 64 and 32 bits | `cudeft_triangle`, `triangle_float` | once for each group |
| the list of the active triangles | `int active[n]` | every round |
| the lattice: 5 steps and 16 × 5 shifts | `cudeft_lattice` | with every launch, as an argument |

**The rows of the spectrum.** The GPU reads the input table itself: ln k
evenly spaced, and straight lines in ln P against ln k between the rows
([The linear spectrum as a table](../README.md#table)). Row $`i`$ holds two
numbers, read together:

- 64 bits: $`P_i`$ and the slope $`s_i = d\ln P/d\ln k`$, so that
  $`P(k) = P_i\, e^u`$ with $`u = s_i (\ln k - \ln k_i)`$. For
  $`|u| \le 0.1`$ (`MAX_HORNER`), $`e^u`$ is its Taylor series to $`u^8`$, else
  `exp`;
- 32 bits: $`\ln P_i`$ and the same slope, so that the line gives $`\ln P`$
  without an exponential.

The finer table of the processor (`spectrum_table` of
[../batch.c](../batch.c)) is not used on the GPU.

**The weights of the grid.** In the adaptation rounds, each sample adds
$`(J f/\sigma_\mathrm{allowed})^2`$, summed over the wavenumbers of the bucket,
to its cell on each axis. The bucket carries $`1/\sigma_\mathrm{allowed}^2`$ of
each wavenumber (`adapt_w`), with $`1/P(k)^2`$ in the first round. The
bispectrum has one integral for each grid and adds $`(J f)^2`$
([The importance grid](../README.md#grid)).

## The stages of one round <a name="stages"></a>

**In 64 bits**, a round is one launch: `sum_one_loop` or `sum_two_loops` for
a bucket, with one row of blocks for each of the 16 replicates, or
`sum_bispectrum`, with one row for each slot. A slot is one replicate of one
active triangle: slot $`16a + r`$ is replicate $`r`$ of active triangle $`a`$.

**In the mixed calculation** ([The arithmetic](#arithmetic)), a round is cut
into chunks, so that the list of points for 64 bits holds every sample of a
chunk. Each chunk passes through four steps, all in the stream of the worker:

1. clear the length of the list (`nlisted`);
2. `sum_two_loops_32bit` or `sum_bispectrum_32bit`: every point in 32 bits;
   the easy ones add their values, and the hard samples and the correction
   points go to the list;
3. copy the length of the list to the processor, and wait for it;
4. `sum_two_loops_listed` or `sum_bispectrum_listed`: the listed points in 64
   bits.

**No waiting between stages.** All copies and launches of a worker go into
its stream, and the GPU executes the stream in order. A stage therefore finds
the finished results of the stages before it. The processor waits only where
it needs a number from the GPU (`wait_for`):

- in step 3 of each chunk, for the length of the list, which sizes the launch
  of step 4;
- at the end of each round, for the sums.

**Two workers on one GPU.** While one worker waits, or adapts its grid on the
processor, the stages of the other keep the GPU busy. Each stream is created
with `cudaStreamNonBlocking`, so it does not wait for the default stream of
CUDA, the stream that a launch or a copy uses when it names none.

## What comes back <a name="back"></a>

After each round, the processor copies three arrays from the GPU:

- `sums`: the sum of each replicate and active integral. A bucket stores them
  as `[16][nk]`: the sum of replicate `r` and active wavenumber `a` lies at
  `r*nk + a`. A group of triangles stores `[nactive][16]`: slot `16a + r`.
- `hits` (power spectrum only): for each active wavenumber, the number of
  nonzero values of replicate 0. A correction point of the mixed sum has two
  values and counts twice. `finish_round` only asks if the number is above 0.
- `cells` (adaptation rounds only): the weight of each cell, `[ndim][64]` for
  a bucket and `[n][3][64]` for a group of triangles.

**Example.** A bucket with 3 active wavenumbers has 48 sums. The sum of
replicate 2 and active wavenumber 1 lies at $`2 \times 3 + 1 = 7`$.

`finish_round` adds the sums to the totals of each integral, computes the mean
and its error, and drops the integrals whose error is allowed
([Replicates and errors](../README.md#errors)). An integral with zero error
stays active while no sample of replicate 0 has reached it (`hits`). The
results go to the places of their wavenumbers or triangles in the request.

# The arithmetic <a name="arithmetic"></a>

A 32-bit number (`float`) has 24 significant bits, about 7 digits. A 64-bit
number (`double`) has 53, about 16 digits. The kernels subtract large numbers
that almost cancel, so 32 bits alone can leave no correct digit
([The mixed 32-bit and 64-bit calculation](../README.md#mixed)). The GPU
therefore uses 32 bits only where a test of the sample allows it, and corrects
the bias of the 32-bit sum with 64-bit samples.

## Which GPU is slow in 64 bits <a name="slow_double"></a>

`open_state` asks CUDA for the attribute
`cudaDevAttrSingleToDoublePrecisionPerfRatio`: the number of 32-bit
operations that the GPU does in the time of one 64-bit operation. A GPU is
**slow in 64 bits** if the ratio is at least `SLOW_DOUBLE_RATIO` = 8. The flag
`slow_double` of `gpu_state` records the answer. The data-center GPUs of
NVIDIA, such as the A100, H100 and H200, are fast in 64 bits and use 64 bits
everywhere. The RTX cards are slow in 64 bits
([Accuracy, threads and the GPU](../../README.md#accuracy)).

No argument of `p_mm` or `b_mmm` chooses the arithmetic. Table 7 shows the
numbers that a GPU that is slow in 64 bits uses in each part of a call.

**Table 7.** The arithmetic of a GPU that is slow in 64 bits. A GPU that is
fast in 64 bits uses 64 bits in every row.

| Part of the call | Arithmetic |
| --- | --- |
| one loop and quad, all rounds | 64 bits: there is no 32-bit stage |
| the rounds that adapt the grid | 64 bits |
| main rounds of two loops, with $`\Lambda/k_{\max} \le 250`$ for the bucket | mixed |
| main rounds of two loops, with $`\Lambda/k_{\max} > 250`$ | 64 bits |
| later rounds of a bucket whose first main round had more than 55% of its samples on the list | 64 bits |
| main rounds of the one-loop bispectrum | mixed |
| the sums of all stages | 64 bits |

$`\Lambda`$ is the cutoff and $`k_{\max}`$ the largest wavenumber of the bucket
(`MAX_LN_CUTOFF_MIXED` = ln 250, `MAX_LISTED_PERCENT` = 55). With a larger
cutoff, most samples have a loop momentum beyond $`45\,k`$ and are hard, and the
mixed sum gains nothing.

**The cost of the correction.** The correction needs one point in 64 in both
precisions. On a GPU with the ratio $`R`$, its 64-bit work takes about $`R/64`$
of the time of the 32-bit work of the round: as long again for $`R = 64`$. The
mixed sum still pays, because 64 bits for every point would take $`R`$ times as
long.

## The 32-bit stages <a name="stages_32bit"></a>

The 32-bit stages compute the same values as the 64-bit ones, up to rounding.
What changes:

- **The point.** `map_point_float` takes the upper 24 bits of the same 64-bit
  lattice position, so the 32-bit and the 64-bit sample of one point lie within
  about $`2^{-24}`$ of each other in each lattice coordinate $`u`$. The importance
  grid can stretch this by the factor $`dx/du`$ of the cell.
- **The kernels.** [../spt_kernels.h](../spt_kernels.h) is compiled for
  `float` ([FAQ: How does one file give the functions in two precisions?](#two_precisions)).
- **Logarithms instead of products.** The factors of a value at two loops can
  leave the range of a float, about $`10^{-38}`$ to $`3 \times 10^{38}`$, in an
  intermediate product. `sample_value_float` adds their logarithms and calls
  one exponential:

```math
v = \exp\left(\ln J + 6 \ln k + \ln P(q_1) + \ln P(q_2) + \ln P(k)\right)
\left[ K_\mathrm{closed} + \sum_e K_e \frac{P(k s_e)}{P(k)} \right] .
\tag{1}
```

Here $`J`$ is the volume of the sample, $`q_i = k r_i`$ the loop momenta, and
the sum runs over the entries of P42 and P33b with their open momenta $`s_e`$
in units of $`k`$ ([Open momenta and their regions](../README.md#regions)).
The bracket stays near the size of the kernels.

- **The bispectrum in units of $`k_1`$.** `triangle_float` measures the
  momenta in units of the side $`k_1`$, and multiplies every spectrum except
  $`P(q)`$ by $`\mathrm{scale} = 1/\max(1, P_1 + P_2 + P_3)`$: the spectra
  $`P_i`$ of the sides and the spectra $`P(|\mathbf{k}_i \pm \mathbf{q}|)`$ of the
  open momenta. Besides $`P(q)`$, each term of the integrand has two of them, so
  the sum is divided by $`\mathrm{scale}^2`$ at the end (`make_triangle_float`,
  `bispectrum_value_float`).
- **Faster functions.** The 32-bit stages call `__expf`, `__logf` and
  `__cosf`, intrinsics of CUDA (functions that the compiler turns into a few
  instructions of the GPU) that are faster and slightly less exact than
  `expf`, `logf` and `cosf`.
- **64-bit sums.** Every 32-bit value is converted to a double before it is
  added. A value that is not finite counts as 0.

## The hard samples and their list <a name="hard"></a>

**Two loops.** `is_hard` of [cuda_batch.cu](cuda_batch.cu) sends a sample to
64 bits if one of these holds, with $`r_1 \le r_2`$ the loop momenta in units
of $`k`$:

- $`r_1 < 0.012`$ (`HARD_MIN_R1`) or $`r_2 > 45`$ (`HARD_MAX_R2`);
- $`r_2 > 100\, r_1`$ (`HARD_MAX_RATIO`);
- a squared sum of momenta, such as $`|\hat{\mathbf{k}} - \mathbf{r}_1|^2`$ or
  $`|\hat{\mathbf{k}} \pm \mathbf{r}_1 \pm \mathbf{r}_2|^2`$, is below
  $`3 \times 10^{-5} \max(1, r_2^2)`$ (`HARD_MIN_NORM2`).

A squared sum comes from a difference such as $`1 + r_1^2 - 2\hat{\mathbf{k}}\cdot\mathbf{r}_1`$,
whose 32-bit rounding error is near $`6 \times 10^{-8} \max(1, r_2^2)`$. Below
the limit, its relative error exceeds about $`2 \times 10^{-3}`$, and the
kernels divide by it. The rules are those of `which_need_64_bits` on the processor,
except the limit of $`r_2`$: 45 on the GPU and 12 on the processor
([The mixed 32-bit and 64-bit calculation](../README.md#mixed)).

**The bispectrum.** `bispectrum_value_float` sends a sample to 64 bits if $`q`$
is below 0.015 times the shortest side (`HARD_MIN_Q`), above 45 times the longest
side (`HARD_MAX_Q`) or above 200 times the shortest side (`HARD_MAX_Q_SHORT`), or
if a squared length $`|\mathbf{k}_i \pm \mathbf{q}|^2`$ is below
$`5 \times 10^{-5} \max(q^2, k_{\max}^2)`$ (`HARD_MIN_SIDE2`). The kernels with
the shortest side $`k_{\min}`$ cancel to a rest of order $`(k_{\min}/q)^2`$, so a
triangle with a very short side has mostly hard samples and takes longer.

**The list.** A 32-bit stage appends one item of 64 bits to the array `listed`
for each point that needs a 64-bit value: the hard samples, and the correction
points ([The 64-bit correction](#correction)). The lower bits of an item hold the
number of the point, and the upper bits its replicate (two loops, from bit 56)
or its slot (bispectrum, from bit 40). The highest bit is 1 for a correction
point. Example: the hard point 1000 of replicate 3 is the item
`(3 << 56) | 1000`.

`append_listed` lets one lane of each warp reserve the places of all listed lanes
of the warp with one `atomicAdd`. Each of these lanes then writes at the first
place plus the number of such lanes below it. Example: lanes 0, 1 and 3 have a
point for the list, and the list holds 100 items; they write at 100, 101 and
102.

**Why a list.** A warp needs the same time for a 64-bit instruction with one
active lane as with 32, and on a GPU that is slow in 64 bits these instructions
take most of the time. The points that need 64 bits are few and lie anywhere
among the others. On the list they stand next to each other, so every warp of
`sum_two_loops_listed` and `sum_bispectrum_listed` but the last one has 32 of
them.

**The size of a chunk.** The list has `MAX_LISTED` = $`2^{21}`$ places, 16 MB.
A chunk has at most $`2^{21}`$ samples: at two loops, 131,072 points of each of
the 16 replicates; for the bispectrum, $`2^{21}/(16\, n_\mathrm{active})`$
points of each slot, rounded down to a multiple of 64. The list therefore holds
every sample of a chunk, even if all of them are hard.

**A sample outside the range.** A sample of two loops whose momenta lie outside
the range for every wavenumber adds nothing. The 32-bit test of the range has
a margin of $`10^{-4}`$ in $`\ln q`$ (`RANGE_MARGIN`), far above the rounding of
$`\ln q`$ in 32 bits. So a sample that 64 bits would keep is never dropped in
32 bits.

## The 64-bit correction <a name="correction"></a>

Write $`f_i`$ for the value of point $`i`$ in 64 bits and $`g_i`$ for the same
in 32 bits, both with the volume of the sample. The two stages of the mixed
calculation add, for each replicate,

```math
S = \sum_{\text{easy}} g_i + \sum_{\text{hard}} f_i
  + 64 \sum_{\substack{\text{easy}\\ i \bmod 64 = 0}} \left(f_i - g_i\right) .
\tag{2}
```

- The correction points are the easy points whose number is a multiple of 64.
- `sum_two_loops_32bit` adds all terms with $`g_i`$: $`g_i`$ for an easy point,
  and $`(1 - 64)\, g_i`$ for a correction point.
- `sum_two_loops_listed` adds all terms with $`f_i`$: $`f_i`$ for a hard point,
  and $`64 f_i`$ for a correction point.
- The last sum estimates the sum of $`f_i - g_i`$ over all easy points. $`S`$
  therefore has the mean of the 64-bit sum. The correction adds noise, which
  enters the scatter of the replicates and so the error.

This is the sum of the processor, with $`f_{64} = f_i`$ and $`f_{32} = g_i`$
([The mixed 32-bit and 64-bit calculation](../README.md#mixed)).

A hard point whose number is a multiple of 64 needs no correction: the list adds
its 64-bit value once.

**Example.** A chunk of 6400 points of each replicate has 100 correction
points: 0, 64, ..., 6336 after the start of the chunk. If 6000 points are
easy, about 94 of these 100 are easy as well. The 32-bit stage adds 6000 values
$`g_i`$, 94 of them times $`-63`$. The list gets $`400 + 94 = 494`$ points: 400
hard ones with the factor 1, and 94 with the factor 64.

The bispectrum uses the same sums, with `sum_bispectrum_32bit` and
`sum_bispectrum_listed`.

# Memory and launches <a name="memory"></a>

## The memory of a worker <a name="worker_memory"></a>

Asking the GPU for memory takes time, so each worker makes one allocation
(`cudaMalloc`) for a whole call, in `open_state`. Its layout:

- first the struct `bucket_arrays` (power spectrum) or `bispectrum_arrays`
  (bispectrum): the bucket or the triangles, the grids, the sums, the cells,
  the hits and the list of the points for 64 bits;
- then, at the next multiple of 256 bytes, the rows of the spectrum: `nrows`
  pairs of doubles, then `nrows` pairs of floats, 24 bytes for each row.

The processor never reads the members of these structs: they lie in the memory
of the GPU, and the processor only computes their addresses for its copies.

**Table 8.** The GPU memory of one worker, from the sizes of the structs of
[structs_cuda.h](structs_cuda.h).

| Request | Struct | Bytes, about |
| --- | --- | --- |
| `p_mm`, terms `"1"` and `"quad"` | `bucket_arrays` without the list `listed` | 18 kB |
| `p_mm`, term `"2"` | `bucket_arrays` | 16.8 MB |
| `b_mmm`, term `"1"` | `bispectrum_arrays` | 19.8 MB |

Add 24 bytes for each row of the spectrum: 28.8 kB for 1200 rows. The power
spectrum has two workers for each GPU, the bispectrum one worker on GPU 0. On
the processor, the bispectrum also needs a workspace of about 3 MB
(`bispectrum_host`), which `cudeft_gpu_bispec_1loop_batch` allocates once.

## The blocks of a launch <a name="launches"></a>

Every launch uses blocks of 128 threads. Table 9 lists the grids of the
launches.

**Table 9.** The blocks of each launch. `n` is the number of points of each
replicate or slot in the launch, and `blocks(n, s)` is $`\lceil n/(128\,s) \rceil`$.

| Stage | Blocks along x | Rows (y) | Points of a thread |
| --- | --- | --- | --- |
| `sum_one_loop` | `blocks(n, s)` | 16 replicates | `s` = 4, or 16 from 32,768 points on |
| `sum_two_loops`, `sum_two_loops_32bit` | `blocks(n, s)` | 16 replicates | `s` = 4, or 16 from 65,536 points on |
| `sum_two_loops_listed` | `blocks(nlisted, 1)` | 1 | 1 |
| `sum_bispectrum`, `sum_bispectrum_32bit` | `blocks(n, s)` | 16 × active triangles | `s` = 4, or 16 from 65,536 points on |
| `sum_bispectrum_listed` | `blocks(nlisted, 1)` | 1 | 1 |

**Why the number of points of a thread changes.** Each block copies the bucket
and the grid into its shared memory once, and adds its totals to the sums once.
More points for each thread give fewer blocks, and so less of both. Fewer
points give more blocks, so that a small round still fills the GPU. Example:
16,384 points with 4 for each thread, and 65,536 points with 16, both give 32
blocks for each replicate, 512 blocks in all.

The stages of the list give each thread one point. Its 64-bit kernels take much
longer than the copy of the bucket and the grid, and many small blocks spread
evenly over the SMs.

**Shared memory.** A block of `sum_two_loops` holds the bucket (about 3.1 kB),
the grid (2,600), the totals of its warps (2,048) and the weights of the cells
(2,560): about 10 kB.

**Registers.** `sum_two_loops_32bit` carries `__launch_bounds__(128, 4)`, and
`sum_bispectrum_32bit` `__launch_bounds__(128, 3)`: the compiler keeps the
registers of a thread few enough that 4 or 3 blocks fit on one SM at once. While
some warps wait for a result, the SM has others to run. The 64-bit stages have
no such bound, because the few 64-bit units of the SM set their speed.

## Sums in a block <a name="block_sums"></a>

The values of the samples reach the sums in three steps:

1. `warp_sum` adds the 32 values of a warp in a fixed tree of
   `__shfl_down_sync`: lane $`l`$ receives the value of lane $`l + d`$, for
   $`d`$ = 16, 8, 4, 2 and 1. Lane 0 then holds the sum.
2. Lane 0 of each warp adds this sum to its column of a shared array, and
   `add_block` of cuda_batch.cu (not the function of the same name in
   [../batch_samples.h](../batch_samples.h)) adds the four columns of a block in a
   fixed order.
3. One thread of the block adds the total to the sums in the memory of the
   GPU, with one `atomicAdd` for each wavenumber or slot.

Steps 1 and 2 have a fixed order. Step 3 adds the blocks in the order in which
they finish. One atomic addition for each block, instead of one for each
sample and wavenumber, keeps the waits of the atomic additions few.

The counts `hits` use `__ballot_sync`, which gives every lane a 32-bit mask of
the lanes with a nonzero value; lane 0 adds the number of 1 bits. The weights
of the cells are added with `atomicAdd` in shared memory, then once for each
cell in the memory of the GPU.

# Reproducibility <a name="reproducible"></a>

A sum of floating-point numbers depends on the order of its additions,
because every addition rounds
([How the bits stay reproducible](../README.md#bits)). On the GPU:

- **The samples are fixed.** The lattice positions are 64-bit integers that
  follow from the seed, with the formula of `lattice_points` in
  [../batch.c](../batch.c). The GPU and the processor place the same points.
- **The order of the sums is not.** The blocks add their totals with
  `atomicAdd` in the order in which they finish, which changes from run to
  run. The last bits of the sums therefore change from run to run.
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
- the exponentials are `exp` and `__expf` of CUDA on the GPU, and the functions of
  [../kernel_types.h](../kernel_types.h), such as `exp_v4d`, on the processor;
- the GPU reads $`P`$ from the input rows, the processor from its finer table;
- a GPU that is slow in 64 bits computes most samples in 32 bits, with other
  limits of the hard samples than the processor;
- `finish_round` keeps an integral with zero error active only by its `hits`,
  and the bispectrum has no hits (see [Limits](#limits)).

**Compiler flags.** The flags `-fno-fast-math`, `-fno-associative-math` and
`-ffp-contract=off` of [CMakeLists.txt](../../CMakeLists.txt) reach the C and C++
files only. The CUDA file is compiled by nvcc with its own defaults, without a
fast-math flag.

# How CMake builds the folder <a name="cmake"></a>

[CMakeLists.txt](../../CMakeLists.txt) compiles this folder when `CUDEFT_GPU`
is `ON`. It runs these steps:

1. `check_language(CUDA)` looks for the compiler `nvcc`, or the one that
   `CUDACXX` names, and stops with a message if there is none.
2. It takes the CUDA architectures from `CMAKE_CUDA_ARCHITECTURES` or from the
   environment variable `CUDAARCHS`.
3. Without either, it compiles for the GPU of the computer that builds
   (`native`), which needs CMake 3.24 or later.
4. `enable_language(CUDA)` turns CUDA on, with the C++17 standard for the CUDA
   file.
5. `add_library(cudeft_cuda STATIC source/cuda/cuda_batch.cu)` compiles the
   one CUDA file into a static library. [batch_stages.h](batch_stages.h) and
   [structs_cuda.h](structs_cuda.h) enter it by `#include`.
6. `-Xcompiler=-fopenmp` hands `-fopenmp` to the C++ compiler that nvcc uses
   for the code of the processor, because `integrate_buckets` starts its
   workers with OpenMP. The library links `OpenMP::OpenMP_CXX`.
7. The library defines `CUDEFT_HAS_BATCH_GPU` for itself and for the module
   (`PUBLIC`), so [../batch_gpu.h](../batch_gpu.h) declares the functions of
   this folder instead of the versions that refuse. The Python module
   `_cudeft` links the library.

A CUDA architecture is a generation of NVIDIA GPUs, such as 80 for an A100,
86 for an RTX 3090 and 90 for an H100. Code for one generation does not run on
an older one. The appendix
[FAQ: How can users prepare a computer with an NVIDIA GPU?](../../README.md#nvidia_gpu)
of the main page lists the values of `CUDAARCHS`. The stages add doubles with
`atomicAdd`, which needs the architecture 60 or later.

# Limits <a name="limits"></a>

- **Four integrals.** The GPU computes the terms `"1"`, `"quad"` and `"2"` of
  `p_mm`, and the term `"1"` of `b_mmm`. The other terms of `b_mmm` have no
  integral and run on the processor.
- **The GPUs of a request.** `p_mm` spreads its buckets over all GPUs that CUDA
  shows, with two workers each. `b_mmm` uses GPU 0 only
  ([FAQ: How is the GPU chosen?](#choose_gpu)).
- **No choice of the arithmetic.** The ratio of the GPU decides between 64 bits
  and the mixed calculation ([Which GPU is slow in 64 bits](#slow_double)).
- **Digits.** The results change from run to run, by much less than the requested
  error ([Reproducibility](#reproducible)).
- **A zero integral of the bispectrum.** A triangle whose replicates all give
  zero has zero error, and on the GPU it leaves the active list after the first
  round. The processor keeps such an integral active until a sample gives a
  nonzero value, or the cap is reached.
- **No errors, one warning.** As on the processor, the functions return the
  values only. One line on the standard error stream counts the integrals of a
  call that do not reach their allowed error before the cap of the rounds
  ([Known limits](../../README.md#limits)).
- **The architectures of the build.** The module runs only on the GPU
  generations that the build named ([How CMake builds the folder](#cmake)),
  from the architecture 60 on.

# Appendices about running <a name="appendix_run"></a>

## :interrobang: FAQ: How is the GPU chosen? <a name="choose_gpu"></a>

CUDA numbers the GPUs that a program can see, from 0. The environment variable
`CUDA_VISIBLE_DEVICES` sets which GPUs these are. For example,
`CUDA_VISIBLE_DEVICES=2` shows only the third GPU, which is then number 0.

- `p_mm` uses every GPU that CUDA shows: worker $`w`$ uses GPU
  $`w \bmod n_\mathrm{GPU}`$, with two workers for each GPU. With 2 GPUs,
  workers 0 and 2 use GPU 0, and workers 1 and 3 GPU 1.
- `b_mmm` uses GPU 0.

We assume the active conda environment of the
[Installation](../../README.md#install) of the main page, in a terminal opened
for these steps.

**Step :one:** List the GPUs of the computer with their numbers. The program
`nvidia-smi` comes with the NVIDIA driver.

```bash
nvidia-smi -L
```

**Step :two:** Show only the second GPU to the programs of this terminal. Set
the variable before Python starts.

```bash
export CUDA_VISIBLE_DEVICES=1
```

**Step :three:** Start Python in the same terminal. Every call with
`device="gpu"` then computes on the second GPU.

By default, CUDA numbers the GPUs with the fastest first, and `nvidia-smi` by
their place on the bus of the computer. The command
`export CUDA_DEVICE_ORDER=PCI_BUS_ID` gives CUDA the order of `nvidia-smi`.

## :interrobang: FAQ: How can users test the GPU code? <a name="test_gpu"></a>

We assume the active conda environment of the
[Installation](../../README.md#install) of the main page, an installation with
`CUDEFT_GPU=ON`, and a terminal at the root of this repository.

**Step :one:** Install pytest, with the bounds of `pyproject.toml`.

```bash
python -m pip install "pytest>=8,<10"
```

**Step :two:** Run the tests whose names contain `gpu`.

```bash
python -m pytest tests -k gpu
```

The option `-k gpu` selects `test_reference_values_on_the_gpu` of
[tests/test_cudeft.py](../../tests/test_cudeft.py), with four cases: the terms
`"1"`, `"quad"` and `"2"` of `p_mm`, and `"1"` of `b_mmm`. Each case computes
the rows of `tests/data/reference.txt` with `device="gpu"` and compares them
with the reference values. pytest skips them if `cudeft.has_gpu()` is `False`.
[tests/README.md](../../tests/README.md#gpu) explains the test and its limits.

**Step :three:** Compare the GPU with the processor on a request of your own.
Both results carry an error of about `epsrel` times their value, so they agree
within a few times `epsrel`, not in every bit. Where a result is close to
zero, the relative difference is larger.

```python
import numpy as np
import cudeft

k = np.log(np.geomspace(0.01, 0.3, 10))      # ln k of the results [h/Mpc]
log_k = np.linspace(np.log(1e-4), np.log(10.0), 1200)
log_P = np.log(2.0e4) - 1.5*np.abs(log_k - np.log(0.02))  # a test spectrum
cpu = cudeft.p_mm(k, log_P, log_k, 10.0, "2", epsrel=1e-3, device="cpu")
gpu = cudeft.p_mm(k, log_P, log_k, 10.0, "2", epsrel=1e-3, device="gpu")
print(gpu/cpu - 1.0)                          # the relative differences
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

Table 10 lists the messages of this folder and of [../batch.c](../batch.c)
that concern the GPU, with a possible cause of each.

**Table 10.** Messages about the NVIDIA GPU, and a possible cause.

| Message | A possible cause |
| --- | --- |
| `cudeft: device = 'gpu', but there is no GPU, or the package was installed without CUDEFT_GPU=ON` | no GPU, no NVIDIA driver, a `CUDA_VISIBLE_DEVICES` that hides every GPU, or an installation without GPU code |
| `counting the GPUs failed: ...` | the driver of NVIDIA does not answer |
| `selecting the GPU failed: ...` | the GPU is not available to this program |
| `allocating the memory failed: ...` | other programs use the memory of the GPU |
| `opening a stream failed: ...` | the GPU has no resources left |
| `starting a stage failed: ...` | the module has no code for the generation of this GPU ([How CMake builds the folder](#cmake)) |
| `waiting for the GPU failed: ...` | a stage failed while it ran. CUDA reports it at the next wait for the stream |
| `copying to the GPU failed`, `copying from the GPU failed`, `clearing memory of the GPU failed` | an earlier error of a stage, which CUDA reports at the next call |
| `no memory for ... wavenumbers`, `no memory for ... triangles` | the processor has no memory for the arrays of the request |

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
[../spt_kernels.h](../spt_kernels.h) with its macros: `SPT(x)` is `STAGE(x)`,
and `KERNEL` is `static __device__ __forceinline__`, a function of the GPU
that the compiler copies into every stage that calls it. The processor, the
scalar code and the GPU thus compute the same formulas.

**The stages have one precision each.** The stages themselves are written in
[cuda_batch.cu](cuda_batch.cu), once each: `sum_two_loops` calls the `_double`
functions, and `sum_two_loops_32bit` the `_float` ones.

## :interrobang: FAQ: How can developers follow one sample through the stages? <a name="follow"></a>

Take a bucket at two loops on a GPU that is slow in 64 bits, in the main round
that adds the points 16384 ... 32767 of each replicate. The round has
`npoints = 16384`, one chunk, and 4 points for each thread.

Follow point 20032 of replicate 3:

1. `sum_two_loops_32bit`: the point is number $`20032 - 16384 = 3648`$ of the
   round, the first point of thread $`3648/4 = 912`$. That thread is thread
   $`912 - 7 \times 128 = 16`$ of block 7 in the row `blockIdx.y = 3`, lane 16
   of warp 0.
2. `make_sample_float` places the point and sorts it. If it is easy, the
   thread adds its value $`g`$ at every wavenumber to the totals of warp 0,
   and the block adds them to `sums[3*nk + a]`.
3. The point is a multiple of 64: $`20032 = 64 \times 313`$. So it is a
   correction point: step 2 adds $`(1 - 64)\, g`$ instead of $`g`$, and appends the
   item `IS_CORRECTION | (3 << 56) | 20032` to the list. A thread of
   `sum_two_loops_listed` places the point again in 64 bits and adds $`64 f`$ to
   `sums[3*nk + a]`.
4. If the point is hard instead, step 2 adds no value and appends the item
   `(3 << 56) | 20032`. The thread of `sum_two_loops_listed` then adds $`f`$.
5. After the wait, `finish_round` adds `sums` to the totals of each active
   wavenumber, and computes its mean and error.

[../README.md](../README.md#follow) follows one integral through the code of
the processor.
