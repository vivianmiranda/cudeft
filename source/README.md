# How the loop integrals are computed

This page explains how the C code of this folder computes the loop integrals
of the matter power spectrum and the matter bispectrum. The reader is a physics
student who knows perturbation theory (the kernels $`F_n`$, loops, the linear
spectrum) and some C, but not lattice rules, importance sampling, SIMD
instructions or GPUs. The page defines each of these terms where it first
appears.

The main page, [README.md](../README.md), shows how to install the package and
how to call it from Python. A GPU (graphics processing unit) is a processor
with thousands of simple cores that run one program on many numbers at once.
The GPU version of the calculation has a page of its own,
[cuda/README.md](cuda/README.md).

# Table of contents
1. [Overview](#overview)
2. [The integrals](#part_integrals)
    1. [The kernels F_n and G_n](#kernels)
    2. [The power spectrum at one loop](#one_loop)
    3. [The power spectrum at two loops](#two_loops)
    4. [The bispectrum](#bispectrum)
    5. [Counterterm shapes of the bispectrum](#shapes)
    6. [Open momenta and their regions](#regions)
    7. [The images of B222](#images)
3. [The samples](#part_samples)
    1. [Momenta in units of k](#units_of_k)
    2. [The variables of the samples](#variables)
    3. [The two-loop samples](#two_loop_samples)
    4. [The bispectrum samples](#bispectrum_samples)
    5. [Buckets of wavenumbers](#buckets)
    6. [The lattice rule](#lattice)
    7. [The kernels as groups of momenta](#groups)
4. [Errors, rounds and the importance grid](#part_accuracy)
    1. [Replicates and errors](#errors)
    2. [Rounds](#rounds)
    3. [The importance grid](#grid)
5. [The linear spectrum as a table](#table)
6. [Precision and reproducible bits](#part_precision)
    1. [Vectors of four and eight numbers](#vectors)
    2. [The mixed 32-bit and 64-bit calculation](#mixed)
    3. [How the bits stay reproducible](#bits)
    4. [The calculation on a GPU](#gpu)
7. [The code](#part_code)
    1. [The path of one call](#path)
    2. [The words of the code](#words)
    3. [From the equations to the functions](#map)
    4. [Source files](#files)

### Common questions raised by developers

8. [Appendices about the calculation](#appendix_code)
    1. [FAQ: Why do the results not depend on the number of threads?](#threads)
    2. [FAQ: Why does the code never search a table?](#search)
    3. [FAQ: Why does n_calls not change a small request?](#n_calls)
    4. [FAQ: Why does a result change a little when other wavenumbers are added?](#neighbors)
    5. [FAQ: What does the code return if an integral does not reach its error?](#unfinished)
    6. [FAQ: How can developers follow one integral through the code?](#follow)
9. [Appendices about the connection to Python](#appendix_python)
    1. [FAQ: Which arrays does a call copy?](#copies)
    2. [FAQ: How does an error of the C code reach Python?](#errors_to_python)
    3. [FAQ: How can developers see the debug messages of the C++ layer?](#debug_messages)

# Overview <a name="overview"></a>

The package computes loop terms of perturbation theory. A call gives one term of
the matter power spectrum $`P(k)`$ at each wavenumber $`k`$ of a list, or one
term of the matter bispectrum $`B(k_1, k_2, k_3)`$ for each triangle of a list.

Table 1 lists the terms. A loop term is an integral over one or two loop
momenta, the momenta that the external wavenumbers do not fix. Its integrand is
a product of kernels $`F_n`$ ([The kernels F_n and G_n](#kernels)) and linear
spectra.

The code computes each integral as an average of the integrand over many
choices of the loop momenta, the samples, and it measures the error of this
average. It works in six steps:

1. Write each term as an integral over the loop momenta
   ([The integrals](#part_integrals)).
2. Measure the loop momenta in units of $`k`$, so that one set of samples
   serves a bucket of up to 64 wavenumbers at once
   ([Momenta in units of k](#units_of_k), [Buckets of wavenumbers](#buckets)).
3. Take the samples from a lattice in the unit cube: points where each point is
   the one before it plus a fixed step, modulo 1
   ([The variables of the samples](#variables), [The lattice rule](#lattice)).
4. Evaluate the kernels once for each sample, as groups of momenta that share
   their lengths, and add the sample to every wavenumber with the linear
   spectrum from a table ([The kernels as groups of momenta](#groups),
   [The linear spectrum as a table](#table)).
5. Repeat step 4 with 16 shifted copies of the lattice, and take the error
   from the scatter of the 16 results ([Replicates and errors](#errors)).
6. Add samples in rounds until every integral reaches its requested error, with
   more samples where the integrand is large ([Rounds](#rounds),
   [The importance grid](#grid)).

Step 2 is the reason for the speed. In units of $`k`$ the kernels do not depend
on $`k`$, so one evaluation of the kernels serves every wavenumber of a bucket.

Vectors of four or eight numbers and a mixed 32-bit and 64-bit calculation make
each evaluation cheaper ([Precision and reproducible bits](#part_precision)). A
GPU can do steps 3 and 4 ([The calculation on a GPU](#gpu)).
[The path of one call](#path) follows one call from Python through these steps,
function by function.

**Table 1.** The terms. The term names are the strings of `cudeft.p_mm` and
`cudeft.b_mmm`; the numbers are `CUDEFT_PMM_*` and `CUDEFT_BISPEC_*` of
[structs.h](structs.h). The results contain every factor of the integrals.

| Function | Term | Number | What it is | Variables of the integral | Unit of the result |
| --- | --- | --- | --- | --- | --- |
| `p_mm` | `"1"` | 1 | one loop, P22 + P13, equation (6) | 2 | (Mpc/h)³ |
| `p_mm` | `"quad"` | 3 | P22 with one F2 replaced by 1, equation (7) | 2 | (Mpc/h)³ |
| `p_mm` | `"2"` | 2 | two loops, P15 + P24 + P33a + P33b, equations (8) to (11) | 5 | (Mpc/h)³ |
| `b_mmm` | `"0"` | 0 | tree level, equation (14) | none | (Mpc/h)⁶ |
| `b_mmm` | `"1"` | 1 | one loop, B222 + B321a + B321b + B411, equations (15) to (18) | 3 | (Mpc/h)⁶ |
| `b_mmm` | `"soundspeed"`, `"quad1"`, `"quad2"`, `"quad3"` | 2 to 5 | shapes of the counterterms, equations (19) to (22) ([Counterterm shapes of the bispectrum](#shapes)) | none | (Mpc/h)⁴ |

# The integrals <a name="part_integrals"></a>

This part defines the integrals: the kernels, the terms of the power spectrum
and of the bispectrum, and the momenta of each term. Here
$`\int_{\mathbf q} \equiv \int d^3q/(2\pi)^3`$, $`P`$ is the linear power
spectrum at the redshift of the input, and $`\mathbf{k}`$ is the external
wavenumber. Wavenumbers and momenta are in $`h/\mathrm{Mpc}`$, and $`P`$ is in
$`(\mathrm{Mpc}/h)^3`$.

## The kernels F_n and G_n <a name="kernels"></a>

**The expansion.** In standard perturbation theory (SPT) the density contrast
$`\delta`$ of the matter is a series in the linear density contrast
$`\delta_L`$. Its part of order $`n`$ has $`n`$ factors $`\delta_L`$ and a
kernel $`F_n`$:

```math
\delta^{(n)}(\mathbf{k}) = \int_{\mathbf{q}_1 \dots \mathbf{q}_n}
(2\pi)^3 \delta_D(\mathbf{k} - \mathbf{q}_1 - \dots - \mathbf{q}_n)\,
F_n(\mathbf{q}_1, \dots, \mathbf{q}_n)\,
\delta_L(\mathbf{q}_1) \cdots \delta_L(\mathbf{q}_n) .
\qquad (1)
```

Here $`\delta_D`$ is the Dirac delta, which keeps the sum of the momenta equal
to $`\mathbf{k}`$. The divergence of the velocity, scaled so that its linear
part equals $`\delta_L`$, has the same series with kernels $`G_n`$. The
momenta $`\mathbf{q}_i`$ are the legs of the kernel. $`F_1 = G_1 = 1`$, and at
second order

```math
F_2(\mathbf{a}, \mathbf{b}) = \frac{5}{7}
+ \frac{\mathbf{a}\cdot\mathbf{b}}{2}\left(\frac{1}{a^2} + \frac{1}{b^2}\right)
+ \frac{2}{7}\frac{(\mathbf{a}\cdot\mathbf{b})^2}{a^2 b^2} .
\qquad (2)
```

**The recursion.** The higher kernels follow from the equations of motion of a
pressureless fluid, as a recursion (ApJ 311, 6 (1986); arXiv:astro-ph/9311070,
"Second Order Power Spectrum and Nonlinear Evolution at High Redshift"; the
review arXiv:astro-ph/0112551, "Large-Scale Structure of the Universe and
Cosmological Perturbation Theory").

The code uses the symmetrized kernels: averages over all orders of the legs.
For them the recursion is a sum over the splits of the legs into two groups. A
group is a set of legs, and its momentum is their sum. A split of a group of
$`n`$ legs puts $`m`$ legs into a group $`\mathbf{a}`$ and the other $`n - m`$
into a group $`\mathbf{b}`$. Then

```math
F_n = \frac{1}{(2n+3)(n-1)} \sum_{\text{splits}} w_m \left[(2n+1)\mathcal{A} + 2\mathcal{B}\right] ,
\qquad
G_n = \frac{1}{(2n+3)(n-1)} \sum_{\text{splits}} w_m \left[3\mathcal{A} + 2n\mathcal{B}\right] ,
\qquad (3)
```

```math
\mathcal{A} = \tfrac{1}{2}\left[G_a F_b \left(1 + \frac{\mathbf{a}\cdot\mathbf{b}}{a^2}\right)
+ F_a G_b \left(1 + \frac{\mathbf{a}\cdot\mathbf{b}}{b^2}\right)\right] ,
\qquad
\mathcal{B} = G_a G_b\, \frac{(\mathbf{a}\cdot\mathbf{b})\, |\mathbf{a}+\mathbf{b}|^2}{2 a^2 b^2} ,
\qquad
w_m = \frac{2\, m!\, (n-m)!}{n!} .
\qquad (4)
```

Here $`F_a`$ and $`G_a`$ are the kernels of the group $`\mathbf{a}`$ with its own
legs. Of the $`n!`$ orders of the legs, $`m!\,(n-m)!`$ put the legs of
$`\mathbf{a}`$ first. $`w_m`$ is twice this fraction: the sum lists each split
once, and the 2 counts its two orders $`(\mathbf{a}, \mathbf{b})`$ and
$`(\mathbf{b}, \mathbf{a})`$.

[spt_kernels.h](spt_kernels.h) writes $`\mathcal{A}`$ and $`\mathcal{B}`$ as `A`
and `B`.

$`\mathcal{A}`$ and $`\mathcal{B}`$ contain the functions
$`\alpha(\mathbf{a}, \mathbf{b}) = 1 + \mathbf{a}\cdot\mathbf{b}/a^2`$ and
$`\beta`$ of the review arXiv:astro-ph/0112551:
$`\mathcal{B} = G_a G_b\, \beta(\mathbf{a}, \mathbf{b})`$, and $`\mathcal{A}`$
is the mean of $`\alpha(\mathbf{a}, \mathbf{b})\, G_a F_b`$ and
$`\alpha(\mathbf{b}, \mathbf{a})\, F_a G_b`$.

**Example.** For $`n = 2`$ the only split is $`\{\mathbf{a}\}\{\mathbf{b}\}`$,
with $`w_1 = 1`$ and the prefactor $`1/7`$, and equation (3) gives equation (2).

For $`n = 3`$ the prefactor is $`1/(9 \cdot 2) = 1/18`$, and each split into one
leg and two has $`w_1 = 2 \cdot 1! \cdot 2!/3! = 2/3`$. So
$`F_3 = (1/27) \sum [7\mathcal{A} + 2\mathcal{B}]`$ over the three splits.
`finish_order3` of [spt_kernels.h](spt_kernels.h) writes this as
`(7/54)*alpha + (2/54)*beta`.

There `alpha` is the sum of $`2\mathcal{A}`$ over the splits. The sum of the
splits holds $`2\mathcal{B}/|\mathbf{a}+\mathbf{b}|^2`$, and `beta` is this sum
times the squared length of the group: the sum of $`2\mathcal{B}`$.

[The kernels as groups of momenta](#groups) shows how the code evaluates
equation (3) cheaply.

## The power spectrum at one loop <a name="one_loop"></a>

The power spectrum of the matter is a series in $`P`$:

```math
P_{mm}(k) = P(k) + P_{\text{1-loop}}(k) + P_{\text{2-loop}}(k) + \text{counterterms} .
\qquad (5)
```

The counterterms come from the effective field theory of large-scale
structure (EFT). The loops integrate over momenta up to small scales, where
perturbation theory fails. The EFT adds terms with free coefficients that
correct for these scales, and a fit to simulations or data gives the
coefficients.

Each order of the series grows with the growth factor $`D(z)`$: the linear term
as $`D^2`$, one loop as $`D^4`$, two loops as $`D^6`$. The code computes the loops
at the redshift of the input spectrum, and the caller rescales them
([README.md](../README.md#redshift)).

**One loop, term "1".** $`P_{\text{1-loop}} = P_{22} + P_{13}`$, with

```math
P_{22}(k) = 2 \int_{\mathbf q} F_2(\mathbf{q}, \mathbf{k}-\mathbf{q})^2\,
P(q)\, P(|\mathbf{k}-\mathbf{q}|) ,
\qquad
P_{13}(k) = 6\, P(k) \int_{\mathbf q} F_3(\mathbf{k}, \mathbf{q}, -\mathbf{q})\, P(q) .
\qquad (6)
```

The digits name the orders of the two kernels: $`P_{22}`$ correlates two
second-order densities, $`P_{13}`$ a third-order density with a linear one.

**The term "quad".** The same integral as $`P_{22}`$, with one $`F_2`$ replaced
by 1. `p_mm` returns twice the integral $`P_{\text{quad}}`$ of the theory
blocks of python/cudeft/theory:

```math
\text{quad}(k) = 2 P_{\text{quad}}(k) , \qquad
P_{\text{quad}}(k) = \int_{\mathbf q} F_2(\mathbf{q}, \mathbf{k}-\mathbf{q})\,
P(q)\, P(|\mathbf{k}-\mathbf{q}|) .
\qquad (7)
```

It is not a loop term. The theory blocks use it in the two-loop counterterm
$`2\pi^2 c_{\text{quad}}\, (k^2/k_{\text{NL}}^2)\, P_{\text{quad}}`$, with a
free coefficient $`c_{\text{quad}}`$ and the pivot $`k_{\text{NL}}`$ (1 h/Mpc by
default) ([python/cudeft/theory/README.md](../python/cudeft/theory/README.md#eft_equations),
section The EFT matter power spectrum and counterterms). So they multiply the
term by 1/2 and by $`k^2/k_{\text{NL}}^2`$.

The code computes quad with the same samples and code as $`P_{22}`$. It has no
closed term like $`P_{13}`$ ([Open momenta and their regions](#regions) defines
closed and open).

## The power spectrum at two loops <a name="two_loops"></a>

**Term "2".** Two loops are the sum of four integrals over two loop momenta
$`\mathbf{q}_1`$ and $`\mathbf{q}_2`$ (arXiv:1310.0464, "The Effective Field
Theory of Large Scale Structures at Two Loops", appendix "SPT Formulas up to
Two Loops"):

```math
P_{15}(k) = 30\, P(k) \int_{\mathbf{q}_1, \mathbf{q}_2}
F_5(\mathbf{k}, \mathbf{q}_1, -\mathbf{q}_1, \mathbf{q}_2, -\mathbf{q}_2)\,
P(q_1)\, P(q_2) ,
\qquad (8)
```

```math
P_{33a}(k) = 9\, P(k) \left[\int_{\mathbf q} F_3(\mathbf{k}, \mathbf{q}, -\mathbf{q})\, P(q)\right]^2 ,
\qquad (9)
```

```math
P_{24}(k) = 24 \int_{\mathbf{q}_1, \mathbf{q}_2}
F_2(\mathbf{q}_1, \mathbf{k}-\mathbf{q}_1)\,
F_4(\mathbf{q}_1, \mathbf{k}-\mathbf{q}_1, \mathbf{q}_2, -\mathbf{q}_2)\,
P(q_1)\, P(|\mathbf{k}-\mathbf{q}_1|)\, P(q_2) ,
\qquad (10)
```

```math
P_{33b}(k) = 6 \int_{\mathbf{q}_1, \mathbf{q}_2}
F_3(\mathbf{q}_1, \mathbf{q}_2, \mathbf{k}-\mathbf{q}_1-\mathbf{q}_2)^2\,
P(q_1)\, P(q_2)\, P(|\mathbf{k}-\mathbf{q}_1-\mathbf{q}_2|) .
\qquad (11)
```

The code calls $`P_{15}`$ and $`P_{24}`$ by the names P51 and P42. Equation (9)
is a product of two one-loop integrals, but the code samples it as one
integral over $`\mathbf{q}_1`$ and $`\mathbf{q}_2`$, together with
$`P_{15}`$: both have the factor $`P(k)\,P(q_1)\,P(q_2)`$.

## The bispectrum <a name="bispectrum"></a>

**The triangle.** The bispectrum $`B`$ is defined by

```math
\langle \delta(\mathbf{k}_1)\delta(\mathbf{k}_2)\delta(\mathbf{k}_3)\rangle
= (2\pi)^3\delta_D(\mathbf{k}_1+\mathbf{k}_2+\mathbf{k}_3)\, B(k_1, k_2, k_3) .
\qquad (12)
```

A request gives each triangle by $`\ln k_1`$, $`\ln k_2`$ and the angle $`\theta`$ between
$`\mathbf{k}_1`$ and $`\mathbf{k}_2`$ (`k2_theta_eval`). $`\theta`$ is the angle
between the two vectors, not an inner angle of the triangle: the equilateral
triangle has $`\theta = 2\pi/3`$. `cudeft_make_triangle` of
[structs.c](structs.c) puts $`\mathbf{k}_1`$ along the $`z`$ axis and
$`\mathbf{k}_2`$ in the $`xz`$ plane:

```math
\mathbf{k}_1 = k_1 (0, 0, 1) , \qquad
\mathbf{k}_2 = k_2 (\sin\theta, 0, \cos\theta) , \qquad
\mathbf{k}_3 = -\mathbf{k}_1 - \mathbf{k}_2 .
\qquad (13)
```

So $`\theta = 0`$ is a flattened triangle, with all sides on one line and
$`k_3 = k_1 + k_2`$, and $`\theta = \pi`$ with $`k_1 = k_2`$ is the limit
$`k_3 \to 0`$. Below, $`P_i = P(k_i)`$.

**Tree level, term "0".**

```math
B_{\text{tree}} = 2 \left[F_2(\mathbf{k}_1, \mathbf{k}_2)\, P_1 P_2
+ F_2(\mathbf{k}_1, \mathbf{k}_3)\, P_1 P_3
+ F_2(\mathbf{k}_2, \mathbf{k}_3)\, P_2 P_3\right] .
\qquad (14)
```

**One loop, term "1".** Four integrals over one loop momentum $`\mathbf{q}`$
(arXiv:1406.4135, "The Bispectrum in the Effective Field Theory of Large Scale
Structure", section "The one-loop bispectrum"). That paper writes
$`B_{321}^{I}`$ for $`B_{321a}`$ and $`B_{321}^{II}`$ for $`B_{321b}`$. The
"perms" are the other assignments of the three sides to the places of a formula:

```math
B_{222} = 8 \int_{\mathbf q}
F_2(-\mathbf{q}, \mathbf{q}+\mathbf{k}_1)\,
F_2(-\mathbf{q}-\mathbf{k}_1, \mathbf{q}-\mathbf{k}_2)\,
F_2(\mathbf{k}_2-\mathbf{q}, \mathbf{q})\,
P(q)\, P(|\mathbf{q}+\mathbf{k}_1|)\, P(|\mathbf{q}-\mathbf{k}_2|) ,
\qquad (15)
```

```math
B_{321a} = 6\, P_1 \int_{\mathbf q}
F_3(-\mathbf{k}_1, -\mathbf{q}, \mathbf{q}-\mathbf{k}_2)\,
F_2(\mathbf{q}, \mathbf{k}_2-\mathbf{q})\,
P(q)\, P(|\mathbf{k}_2-\mathbf{q}|) + \text{5 perms} ,
\qquad (16)
```

```math
B_{321b} = 6\, F_2(\mathbf{k}_1, \mathbf{k}_2)\, P_1 P_2
\int_{\mathbf q} F_3(\mathbf{k}_1, \mathbf{q}, -\mathbf{q})\, P(q) + \text{5 perms} ,
\qquad (17)
```

```math
B_{411} = 12\, P_1 P_2 \int_{\mathbf q}
F_4(\mathbf{q}, -\mathbf{q}, -\mathbf{k}_1, -\mathbf{k}_2)\, P(q) + \text{2 perms} .
\qquad (18)
```

## Counterterm shapes of the bispectrum <a name="shapes"></a>

**What they are.** The terms `"soundspeed"` and `"quad1"` to `"quad3"` have no
integral. Each is the shape that a coefficient of the EFT multiplies; the code
returns the shape alone, and a fit to simulations or data gives the
coefficient. Each shape has two more powers of a wavenumber than
$`B_{\text{tree}}`$, because the counterterms carry two spatial derivatives. So
the shapes are in $`(\mathrm{Mpc}/h)^4`$.

**The source of quad1 to quad3.** They span the same three shapes as the
kernels $`E_1`$, $`E_2`$, $`E_3`$ of the second-order counterterm in
arXiv:1406.4135 (section "EFT contributions to the bispectrum"): quad1
$`= E_1`$, quad2 $`= E_3 + \tfrac{2}{3}E_1`$ and quad3
$`= \tfrac{1}{2}E_2 + E_3 + \tfrac{1}{3}E_1`$, applied to each pair of sides.
The repository cites no source for the shape soundspeed.

**The form.** With $`e_{ij}`$ a factor of the pair of sides $`i, j`$, the code
writes $`S(e) = 2(e_{12} P_1 P_2 + e_{13} P_1 P_3 + e_{23} P_2 P_3)`$, and

```math
B_{\text{soundspeed}} = (k_1^2 + k_2^2 + k_3^2)\,
\left[F_2(\mathbf{k}_1, \mathbf{k}_2) P_1 P_2 + \text{2 perms}\right]
= \tfrac{1}{2}(k_1^2 + k_2^2 + k_3^2)\, B_{\text{tree}} ,
\qquad
B_{\text{quad1}} = S(e) \text{ with } e_{12} = k_3^2 ,\ e_{13} = k_2^2 ,\ e_{23} = k_1^2 ,
\qquad (19)
```

```math
B_{\text{quad2}} = S(e) \text{ with }
e_{ij} = \tfrac{1}{2}(k_i^2 + k_j^2) + 2\, \mathbf{k}_i\cdot\mathbf{k}_j
+ \tfrac{1}{2}(\mathbf{k}_i\cdot\mathbf{k}_j)^2 \left(\frac{1}{k_i^2} + \frac{1}{k_j^2}\right) ,
\qquad (20)
```

```math
B_{\text{quad3}} = S(e) \text{ with }
e_{ij} = \frac{(k_i^2 + \mathbf{k}_i\cdot\mathbf{k}_j)(k_j^2 + \mathbf{k}_i\cdot\mathbf{k}_j)\,
\mathbf{k}_i\cdot\mathbf{k}_j}{k_i^2 k_j^2} .
\qquad (21)
```

In quad1, $`e_{12} = k_3^2 = |\mathbf{k}_1 + \mathbf{k}_2|^2`$: each pair carries the
squared sum of its two sides. quad2 and quad3 are built from the projections of
that sum on the two sides. With $`\hat{\mathbf{k}}_i = \mathbf{k}_i/k_i`$,

```math
e^{\text{quad2}}_{ij} = \tfrac{1}{2}\left[(\hat{\mathbf{k}}_i\cdot(\mathbf{k}_i+\mathbf{k}_j))^2
+ (\hat{\mathbf{k}}_j\cdot(\mathbf{k}_i+\mathbf{k}_j))^2\right] ,
\qquad
e^{\text{quad3}}_{ij} = (\hat{\mathbf{k}}_i\cdot(\mathbf{k}_i+\mathbf{k}_j))\,
(\hat{\mathbf{k}}_j\cdot(\mathbf{k}_i+\mathbf{k}_j))\,
(\hat{\mathbf{k}}_i\cdot\hat{\mathbf{k}}_j) .
\qquad (22)
```

Equations (20) and (21) are these products multiplied out, with
$`\hat{\mathbf{k}}_i\cdot(\mathbf{k}_i+\mathbf{k}_j) = (k_i^2 + \mathbf{k}_i\cdot\mathbf{k}_j)/k_i`$,
so the code needs no square roots. For example, two parallel sides of length 1,
with $`\mathbf{k}_i\cdot\mathbf{k}_j = 1`$, give $`e^{\text{quad2}}_{ij} = e^{\text{quad3}}_{ij} = 4 = |\mathbf{k}_i+\mathbf{k}_j|^2`$.
`cudeft_eval_bispec_tree` of [structs.c](structs.c) computes equations (14) and
(19) to (21): the term numbers 0 and 2 to 5 of Table 1.

## Open momenta and their regions <a name="regions"></a>

**Closed and open.** In equations (6) to (18), a pair
$`\mathbf{q}, -\mathbf{q}`$ inside one kernel is closed. A term whose loop
momenta enter only as closed pairs is a closed term: besides the spectra of the
external wavenumbers, it has one spectrum $`P(q)`$ for each loop momentum
($`P_{13}`$, $`P_{15}`$, $`P_{33a}`$, $`B_{321b}`$, $`B_{411}`$).

A momentum such as $`\mathbf{s} = \mathbf{k} - \mathbf{q}`$ that connects two
kernels is open: it brings its own spectrum $`P(s)`$ ($`P_{22}`$, $`P_{24}`$,
$`P_{33b}`$, $`B_{222}`$, $`B_{321a}`$).

**The infrared problem.** "Infrared" means small momenta: long wavelengths. At a
small loop momentum $`q`$, $`F_2(\mathbf{q}, \mathbf{k} - \mathbf{q})`$ grows
like $`k/q`$. So $`P_{22}`$ and $`P_{13}`$ each contain a part close to
$`\pm k^2 P(k) \int dq\, P(q)`$ (times a number). These parts are large, and
they diverge for a spectrum that grows as $`q^{-1}`$ or faster towards
$`q = 0`$.

They cancel in the sum $`P_{22} + P_{13}`$. In a sum over samples they cancel
only on average if they sit at different samples: each sample then adds a large
positive or negative number, and the error of the mean falls slowly. The same
holds for the open terms at two loops and of the bispectrum.

**The region where the open momentum is longer.** The integrand of $`P_{22}`$ is
symmetric under $`\mathbf{q} \to \mathbf{k} - \mathbf{q}`$. So the integral over
all $`\mathbf{q}`$ is twice the integral over the region where the open momentum
is the longer one:

```math
P_{22}(k) = 4 \int_{|\mathbf{k}-\mathbf{q}| > q}
F_2(\mathbf{q}, \mathbf{k}-\mathbf{q})^2\, P(q)\, P(|\mathbf{k}-\mathbf{q}|) .
\qquad (23)
```

In this region only $`q`$ can be small, and the large part of $`P_{22}`$ sits at
the same small $`q`$ as that of $`P_{13}`$. Each sample then contains both
parts, and they cancel inside the sample, so the samples scatter little. This is
the infrared-safe (IR-safe) integrand of arXiv:1304.4946 ("The 2-loop matter
power spectrum and the IR-safe integrand"), which arXiv:1310.0464 uses at two
loops. The code uses such regions for every open term:

- $`P_{22}`$ and quad: $`|\mathbf{k} - \mathbf{q}| > q`$ (`kernels_one_loop`).
- $`P_{24}`$: $`|\mathbf{k} - \mathbf{q}_1| > q_1`$ for the open momentum, with a
  factor 2 (`entry_P42`).
- $`P_{33b}`$: the open momentum $`\mathbf{k} - \mathbf{q}_1 - \mathbf{q}_2`$ is
  the longest of the three. The integrand is symmetric in the three momenta, so
  this region carries a factor 3 (`entry_P33`).
- $`B_{321a}`$: $`|\mathbf{k}_i - \mathbf{q}| > q`$, with a factor 2: the 6 of
  equation (16) becomes 12 (`open_side`; the region of the appendix
  "IR-safe integrand" of arXiv:1406.4135).
- $`B_{222}`$: three images, which make the loop momentum the shortest of the
  three momenta in four of the six orders of their lengths. They cover every
  infrared part only for a triangle whose side $`k_1`$ is the longest
  ([The images of B222](#images), `bispectrum_open`).

**The branches of one loop.** At one loop, let $`c`$ be the cosine of the angle
between $`\mathbf{q}`$ and $`\mathbf{k}`$, and $`r = q/k`$. Then
$`|\mathbf{k} - \mathbf{q}|^2 - q^2 = k^2 - 2kqc`$, so the condition
$`|\mathbf{k} - \mathbf{q}| > q`$ reads $`c < 1/(2r)`$. The code covers it in two
branches, each with a variable $`\mu \in [0, 1]`$ (the argument `mu` of
`kernels_one_loop`):

- the branch "plus" has the cosine $`c = -\mu \le 0`$. There
  $`|\mathbf{k} - \mathbf{q}|^2 = k^2 + 2kq\mu + q^2 > q^2`$ for every $`\mu`$,
  so the whole branch lies in the region. In units of $`k`$ the code writes this
  loop momentum as $`-\mathbf{r}`$, with $`\mathbf{r}`$ at the cosine $`+\mu`$,
  so its open momentum is $`\hat{\mathbf{k}} + \mathbf{r}`$;
- the branch "minus" has the cosine $`c = \mu\, \mu_{\max}`$, with
  $`\mu_{\max} = \min(1, 1/(2r))`$. Its open momentum is
  $`\mathbf{k} - \mathbf{q}`$, and the factor $`\mu_{\max}`$ is the Jacobian of
  the map: $`dc = \mu_{\max}\, d\mu`$.

Together the two branches cover the cosines from $`-1`$ to $`\min(1, 1/(2r))`$,
the region of equation (23), once.

## The images of B222 <a name="images"></a>

**Images.** An image is the same integrand after a change of the loop momentum.
$`B_{222}`$ is one term without perms, and it is symmetric in the three sides.
So the code can write equation (15) with $`\mathbf{k}_1`$ and $`\mathbf{k}_3`$
exchanged and $`\mathbf{q} \to -\mathbf{q}`$, which gives the same integral:

```math
B_{222} = 8 \int_{\mathbf q}
F_2(\mathbf{k}_3-\mathbf{q}, \mathbf{q})\,
F_2(\mathbf{k}_2+\mathbf{q}, -\mathbf{q})\,
F_2(\mathbf{k}_3-\mathbf{q}, \mathbf{k}_2+\mathbf{q})\,
P(q)\, P(|\mathbf{k}_3-\mathbf{q}|)\, P(|\mathbf{k}_2+\mathbf{q}|) .
\qquad (24)
```

The three lengths $`q`$, $`|\mathbf{k}_3-\mathbf{q}|`$ and $`|\mathbf{k}_2+\mathbf{q}|`$
come in six orders. The images move the two orders where $`q`$ is the middle
length, so that there the shortest length becomes the variable of the samples:

- image a, equation (24) itself, at the loop momenta where $`q`$ is the shortest
  or the longest of the three: four of the six orders. Where $`q`$ is the longest, an
  open momentum is the shortest and stays an open momentum;
- image b, for the order $`|\mathbf{k}_3-\mathbf{q}| < q < |\mathbf{k}_2+\mathbf{q}|`$:
  the new loop momentum $`\mathbf{q}' = \mathbf{k}_3-\mathbf{q}`$ is the shortest.
  With $`\mathbf{k}_2 + \mathbf{k}_3 = -\mathbf{k}_1`$, the three momenta in
  $`\mathbf{q}'`$ are $`\mathbf{q}'`$, $`\mathbf{k}_3-\mathbf{q}'`$ and
  $`-(\mathbf{k}_1+\mathbf{q}')`$. So image b adds the integrand at the samples
  where $`q < |\mathbf{k}_3-\mathbf{q}| < |\mathbf{k}_1+\mathbf{q}|`$;
- image c, for the order $`|\mathbf{k}_2+\mathbf{q}| < q < |\mathbf{k}_3-\mathbf{q}|`$,
  in the same way with $`\mathbf{q}' = -(\mathbf{k}_2+\mathbf{q})`$. It adds the
  integrand at the samples where $`q < |\mathbf{k}_2+\mathbf{q}| < |\mathbf{k}_1-\mathbf{q}|`$.

The masks `region_a`, `region_b` and `region_c`, factors that are 1 at the loop
momenta of their image and 0 elsewhere, select these loop momenta, and together
the three images cover each order of the three lengths once. Each image takes
its own loop momentum from $`q_{\min}`$ to the cutoff
([Momenta in units of k](#units_of_k), The range of the loop momenta); its
other two momenta are open and are not cut.

**What image a keeps.** The infrared parts of equation (24) sit where one of
its three momenta is short: at small $`q`$, near $`\mathbf{q} = \mathbf{k}_3`$
and near $`\mathbf{q} = -\mathbf{k}_2`$. Near $`\mathbf{q} = \mathbf{k}_3`$ the
other two lengths are about $`k_3`$ and $`|\mathbf{k}_2 + \mathbf{k}_3| = k_1`$,
so this part goes to image b only if $`k_3 < k_1`$. In the same way the part
near $`-\mathbf{k}_2`$ goes to image c only if $`k_2 < k_1`$.

So only for a triangle whose side $`k_1`$ is the longest do all infrared parts
of $`B_{222}`$ sit at small $`q`$, where those of $`B_{321a}`$ sit, and cancel
inside each sample. For the other triangles one or two parts stay at an open
momentum in image a and cancel only on average. The value is unbiased in both
cases, because each order is covered once. How much the scatter grows is not
measured.

# The samples <a name="part_samples"></a>

This part shows how the code turns each integral into an average over samples,
and why one sample serves many wavenumbers.

## Momenta in units of k <a name="units_of_k"></a>

**The idea.** Measure the loop momenta in units of the external wavenumber,
$`\mathbf{q} = k\,\mathbf{r}`$. Every kernel $`F_n`$ is unchanged when all its
legs are multiplied by the same number, because it depends only on ratios of
dot products. So in units of $`k`$ it depends on $`\hat{\mathbf{k}}`$ and
$`\mathbf{r}`$ only, not on $`k`$. For example,

```math
P_{22}(k) = k^3 \int \frac{d^3r}{(2\pi)^3}\;
\underbrace{2 F_2(\mathbf{r}, \hat{\mathbf{k}}-\mathbf{r})^2}_{\text{kernel: no } k}\;
\underbrace{P(kr)\, P(k|\hat{\mathbf{k}}-\mathbf{r}|)}_{\text{spectra}} .
\qquad (25)
```

The factor $`k^3`$ is the volume of the change of variables ($`k^6`$ at two loops).
The results contain it (`bucket.k3`, `bucket.k6`): they are the loop terms in
the units of $`P`$, $`(\mathrm{Mpc}/h)^3`$ when $`k`$ is in $`h/\mathrm{Mpc}`$.

**The cost.** The kernels need many arithmetic operations, the spectra a few
table reads. The function `fill_two_loops_v4d`, which computes the two-loop
kernels of four samples at once (one vector,
[Vectors of four and eight numbers](#vectors)), contains about 1,700 arithmetic
instructions (1,718). `fill_one_loop`, with the map of the samples, contains
about 200 (198).

These are static counts in the assembly of [batch.c](batch.c): the arithmetic
instructions on vectors and on single numbers (names `v...pd`, `ps`, `sd`,
`ss`), without moves, shuffles and blends. They are not counts of executed
instructions, and they do not depend on the processor that runs the code.

They come from GCC 15.3.0 of conda-forge on x86-64 Linux, with SIMDe 71fd833
and the flags of CMakeLists.txt:
`-O3 -march=x86-64-v3 -fno-fast-math -fno-associative-math -ffp-contract=off`.
These flags allow the vector instructions AVX2 and the fused multiply-adds FMA
of x86 processors. Another compiler, or the vector instructions NEON of ARM
processors, give other counts.

So the code draws one set of samples of $`\mathbf{r}`$, evaluates the kernels
once for each sample, and uses them for every $`k`$ of a bucket
([Buckets of wavenumbers](#buckets)).

**The bispectrum** has three sides, and its kernels depend on all of them. The
code therefore integrates over $`\mathbf{q}`$ itself, one triangle at a time.

**The range of the loop momenta.** Every loop momentum lies between
$`q_{\min} = 10^{-4}\,h/\mathrm{Mpc}`$ (its logarithm is `CUDEFT_LOG_QMIN` of
[structs.h](structs.h)) and the cutoff $`\Lambda`$ [h/Mpc] (the argument
`lambda_`). Below $`q_{\min}`$ the volume $`q^3\, d\ln q`$ is tiny, and $`P(q)`$
falls towards $`q = 0`$ as well.

The cutoff $`\Lambda`$ is a parameter of the EFT: the counterterms absorb the
part of the integral above it. The open momenta, such as
$`\mathbf{k} - \mathbf{q}`$, are not cut: they reach up to $`k + \Lambda`$ at
one loop and $`k + 2\Lambda`$ at two loops.

**The cut acts on the regions.** The code cuts the loop momenta of each open
term in its region ([Open momenta and their regions](#regions)), and of each
image of $`B_{222}`$. With a finite $`\Lambda`$ this differs from cutting
$`\mathbf{q}`$ in equations (6) to (18) by parts where an open momentum is
above $`\Lambda`$.

In these parts a loop momentum is also above $`\Lambda - k`$ ($`P_{22}`$, quad,
$`P_{24}`$, $`B_{321a}`$ and $`B_{222}`$, with $`k`$ a side for the bispectrum)
or above $`(\Lambda - k)/2`$ ($`P_{33b}`$). So two of the spectra are read at
momenta of the order of the cutoff. For a spectrum that falls at large $`k`$
the parts are small, and the counterterms absorb the dependence on
$`\Lambda`$ in any case.

## The variables of the samples <a name="variables"></a>

A sample is a vector $`x`$ of the unit cube, $`0 \le x_d \le 1`$. The code maps
it to the loop momenta. Two names keep the steps apart: $`u`$ is the coordinate
of a lattice point (equation (33)), and $`x`$ the variable after the importance
grid (equation (37)).

$`\ell_{\mathrm{lo}}`$ and $`L`$ are the lower end and the length of the range
of $`\ln r`$ (`lnr_lo` and `L` of `cudeft_bucket`; see
[Buckets of wavenumbers](#buckets)). The importance grid turns each lattice
coordinate $`u_d`$ into $`x_d`$ before this map ([The importance grid](#grid)).
In order: lattice point $`u`$, importance grid, sample $`x`$, loop momenta.

**One loop: two variables** (`fill_one_loop` of [batch.c](batch.c)).

```math
\ln r = \ell_{\mathrm{lo}} + L\, x_0 , \qquad \mu = x_1 .
\qquad (26)
```

Here $`\mu \in [0, 1]`$ is not the cosine $`c`$ of $`\mathbf{q}`$ with $`\mathbf{k}`$
itself: the branches of [Open momenta and their regions](#regions) map it to
$`c = -\mu`$ or $`c = \mu\,\mu_{\max}`$.

The angle of $`\mathbf{q}`$ around $`\mathbf{k}`$ is not a variable, because the
integrand does not depend on it. With the cosine $`c`$ of $`\mathbf{q}`$ with
$`\mathbf{k}`$ and that angle $`\phi`$, $`d^3q = k^3 r^3\, d\ln r\, dc\, d\phi`$.
The integral over $`\phi`$ gives $`2\pi`$, and

```math
\int_{\mathbf q} f = \frac{k^3}{4\pi^2} \int d\ln r\; r^3 \int_{-1}^{1} dc\, f .
\qquad (27)
```

**The mirror point.** Each point is evaluated twice: at its lattice coordinate
$`u_1`$ and at the mirror $`1 - u_1`$, and the importance grid maps each of them to
$`x_1`$. On a uniform grid the two values of the variable are $`\mu`$ and
$`1 - \mu`$. They are two samples of the same integral over $`\mu \in [0, 1]`$,
so the sum of the pair estimates twice the average over $`[0, 1]`$.

Where the integrand rises along $`\mu`$, one value of the pair lies above the
mean and the other below. So the sum of the pair scatters less than two
independent samples.

**The factors of one loop.** `front` of `fill_one_loop` is
$`0.5/(2\pi^2) = 1/(4\pi^2)`$. Read it as three factors:

- $`1/(4\pi^2)`$, the factor of equation (27);
- 2, because $`\mu \in [0, 1]`$ stands for all cosines: the closed term
  $`6F_3(\mathbf{k}, \mathbf{q}, -\mathbf{q})`$ of $`P_{13}`$ is even in the
  cosine, so $`\int_{-1}^{1} = 2\int_0^1`$, and the two branches of the open
  terms cover the region of equation (23), which counts twice;
- $`1/2`$ for the mirror pair, whose sum counts twice.

So each branch of $`P_{22}`$ carries the kernel $`2F_2^2`$, the 2 of equation (6),
and with the 2 of the region this gives the 4 of equation (23). The term quad
carries $`2F_2`$ in each branch, and no closed term.

## The two-loop samples <a name="two_loop_samples"></a>

**Five variables** (`place_two_loops` of [batch.c](batch.c)).

```math
\ln r_a = \ell_{\mathrm{lo}} + L x_0 , \quad
\ln r_b = \ell_{\mathrm{lo}} + L x_1 , \quad
\mu_1 = x_2 , \quad \mu_2 = 2x_3 - 1 , \quad \varphi = \pi x_4 ,
\qquad (28)
```

with $`r_1 = \min(r_a, r_b)`$ and $`r_2 = \max(r_a, r_b)`$: $`\mathbf{r}_1`$ is
always the shorter loop momentum. $`\mu_1, \mu_2`$ are the cosines of
$`\mathbf{r}_1, \mathbf{r}_2`$ with $`\hat{\mathbf{k}}`$, and $`\varphi`$ is the
angle between the planes $`(\mathbf{k}, \mathbf{r}_1)`$ and
$`(\mathbf{k}, \mathbf{r}_2)`$. The kernels need only the dot products

```math
A = \mathbf{r}_1\cdot\hat{\mathbf{k}} = r_1\mu_1 , \qquad
B = \mathbf{r}_2\cdot\hat{\mathbf{k}} = r_2\mu_2 , \qquad
C = \mathbf{r}_1\cdot\mathbf{r}_2 = r_1 r_2 \left(\mu_1\mu_2 + \sqrt{1-\mu_1^2}\sqrt{1-\mu_2^2}\cos\varphi\right) .
\qquad (29)
```

These $`A`$, $`B`$, $`C`$ are the arguments of `kernels_two_loops`. They are not
the $`\mathcal{A}`$, $`\mathcal{B}`$ of equation (4), and $`B`$ is not the
bispectrum. The code calls $`\varphi`$ `phi`; this page writes $`\varphi`$ to
keep it apart from the azimuth $`\phi`$ of one loop and of the bispectrum.

**Entries.** An entry of a sample is one choice of its open momentum
$`\mathbf{s}_e`$, with the factor of its spectrum $`P(s_e)`$. At one loop a
sample has 4 entries: the branches minus and plus at the point and at its
mirror point.

At two loops a sample has 8 entries. Four belong to $`P_{24}`$: the loop
momentum $`\mathbf{q}_1`$ of equation (10), whose partner
$`\mathbf{k}-\mathbf{q}_1`$ is open, is $`+\mathbf{r}_1`$, $`-\mathbf{r}_1`$,
$`+\mathbf{r}_2`$ or $`-\mathbf{r}_2`$, and the other loop momentum forms the
closed pair. Four belong to $`P_{33b}`$: the signs of $`\mathbf{r}_1`$ and
$`\mathbf{r}_2`$. Table 2 lists them.

**The volume of a sample.** Three symmetries reduce the volume:

1. The angle of $`\mathbf{r}_1`$ around $`\mathbf{k}`$ is free: a factor $`2\pi`$.
2. The integrand is even in $`\varphi`$: $`[0, \pi]`$ counts twice.
3. The integrand of a sample, its closed terms and all its entries together,
   does not change when both cosines change sign (a reflection through the plane
   perpendicular to $`\mathbf{k}`$). One open entry alone changes: the
   reflection turns the entry with $`+\mathbf{r}_1`$ open into the entry with
   $`-\mathbf{r}_1`$ open, which is why Table 2 has an entry for each sign. So
   $`\mu_1 \in [0, 1]`$ counts twice.

With $`d\mu_2 = 2\,dx_3`$ and $`d\varphi = \pi\,dx_4`$, the angles give
$`2\pi \times 2 \times 2 \times 2 \times \pi = 16\pi^2`$. The measure
$`d^3q_1\, d^3q_2/(2\pi)^6`$ brings $`k^6 r_1^3 r_2^3\, d\ln r_1\, d\ln r_2`$, and
$`16\pi^2/(2\pi)^6 = 1/(4\pi^4)`$:

```math
\int_{\mathbf{q}_1, \mathbf{q}_2} f = \frac{k^6}{4\pi^4}
\int_{[0,1]^5} d^5x\; L^2\, r_1^3\, r_2^3\, f .
\qquad (30)
```

**The sorted pair.** Sorting puts every sample into the half $`r_1 \le r_2`$ of the
plane of the two lengths, and each point of this half comes from two points of
the square of $`(x_0, x_1)`$. Equation (30) counts both, and so gives the integral
over all momenta: the kernels of a sample are symmetric in the two loop momenta,
the closed terms by themselves and the open terms because their entries (the
choices of the open momentum, Table 2) put each momentum in each role.

**The factors.** The code counts the half once instead: `front` of
`place_two_loops` is $`0.5/(4\pi^4)`$, and every kernel carries twice the factor
that it has on all momenta (Table 2). This is a choice of bookkeeping: only the
product of `front` and the factors enters the result, and it is the same. Sorting
also makes $`\mathbf{r}_1`$ the shorter momentum, which the regions and the choice
of precision use.

**Table 2.** The factors of the two-loop kernels. An entry is one choice of the
open momentum: its sign and its role. On the half $`r_1 \le r_2`$ each total is
twice its value on all momenta.

| Term | Factor in the code | Entries | Total on the half | On all momenta: equations (8) to (11) with the regions of [Open momenta and their regions](#regions) |
| --- | --- | --- | --- | --- |
| P15 | 60 | 1 | 60 | 30 |
| P33a | 18 | 1 | 18 | 9 |
| P24 | 24 | 4: +r1, −r1, +r2 or −r2 open | 4 × 24 = 96 | 24 × 2 = 48 on the region where k − q1 is longer than q1 |
| P33b | 9 | 4: the signs of r1 and r2 | 4 × 9 = 36 | 6 × 3 = 18 on the region where the open momentum is the longest |

Over all momenta, the four entries of a term are the same integral, after a
change of sign or an exchange of the two momenta. On the sampled region
($`r_1 \le r_2`$, $`\mu_1 \ge 0`$) they are different functions, but their sum
is symmetric in the two momenta and even under the reflection of both cosines:
the symmetries that equation (30) needs.

So equation (30) turns the sum into four times the integral of one entry over
all momenta, and the 0.5 of `front` halves it: $`0.5 \times 4 \times 24 = 48`$
for $`P_{24}`$ and $`0.5 \times 4 \times 9 = 18`$ for $`P_{33b}`$, the last
column of Table 2.

The totals on the half are those of the IR-safe two-loop integrand of
arXiv:1310.0464 (appendix "SPT Formulas up to Two Loops"), which also keeps the
half $`q_1 < q_2`$ and averages over the four signs of the loop momenta.

## The bispectrum samples <a name="bispectrum_samples"></a>

**Three variables** (`add_bispectrum` of [batch.c](batch.c)).

```math
\ln q = \ln q_{\min} + (\ln\Lambda - \ln q_{\min})\, x_0 , \qquad
\mu = x_1 , \qquad \phi = \pi x_2 ,
\qquad (31)
```

where $`\mu`$ is the cosine of $`\mathbf{q}`$ with $`\mathbf{k}_1`$ and $`\phi`$
its angle around $`\mathbf{k}_1`$, measured from the plane of the triangle. The
triangle is symmetric under the reflection through its own plane, so
$`\phi \in [0, \pi]`$ counts twice. The open terms are evaluated at
$`\mathbf{q}`$ and at $`-\mathbf{q}`$, which covers $`\mu < 0`$
(`opposite_point`).

The volume factor is $`(\ln\Lambda - \ln q_{\min})/(4\pi^2)\; q^3`$. The closed
terms are even under $`\mathbf{q} \to -\mathbf{q}`$ and are evaluated once, so
the code doubles their factors: 12 in $`B_{321b}`$ and 24 in $`B_{411}`$.

## Buckets of wavenumbers <a name="buckets"></a>

**A bucket** is a set of up to 64 wavenumbers (`CUDEFT_MAX_BATCH_K`) whose
values of $`\ln k`$ differ by at most $`\ln 4`$ (`BUCKET_DLNK` of
[batch.c](batch.c)). `cudeft_make_buckets` sorts the wavenumbers of a request.
A bucket starts at the smallest wavenumber not yet placed, and takes the next
ones while their $`k`$ is at most 4 times its first $`k`$ and it holds fewer
than 64. All wavenumbers of a bucket share their samples of $`\mathbf{r}`$.

**The range of $`\ln r`$** of a bucket covers the loop momenta of every
active wavenumber in it ([Rounds](#rounds) defines active), from the smallest
momentum at the largest $`k`$ to the cutoff at the smallest $`k`$
(`cudeft_fill_bucket`):

```math
\ell_{\mathrm{lo}} = \ln\frac{q_{\min}}{k_{\max}} , \qquad
\ell_{\mathrm{lo}} + L = \ln\frac{\Lambda}{k_{\min}} .
\qquad (32)
```

At one wavenumber, a sample whose shorter loop momentum is below $`q_{\min}`$,
or whose longer loop momentum is above $`\Lambda`$, adds zero (the mask `inside`
of `add_block`).

At two loops, `place_two_loops` also tests each sample against the whole bucket
before its kernels are computed: its shorter momentum below $`q_{\min}`$ at the
largest wavenumber, or its longer momentum above $`\Lambda`$ at the smallest.
The range of equation (32) is built so that no sample fails this test, apart
from rounding. A sample can still add zero at every wavenumber of the bucket,
and the mask `inside` then gives it zero there.

**Why at most $`\ln 4`$.** A wider bucket shares the kernels among more
wavenumbers. But its range of $`\ln r`$ grows, so more samples fall outside the
range of each wavenumber and add zero there. The factor 4 limits this cost: with
$`\Lambda = 10`$ h/Mpc the range of one wavenumber,
$`\ln(\Lambda/q_{\min}) = 11.5`$, grows by at most $`\ln 4 = 1.4`$, or 12%.

**Example.** The main example has 31 wavenumbers, 15 per decade from 0.005 to
0.5 $`h/\mathrm{Mpc}`$. Nine steps of $`\log_{10} k`$ make $`9/15 = 0.6`$
decades, a factor $`10^{0.6} = 3.98 < 4`$, and ten steps a factor 4.6. So the
buckets hold 10, 10, 10 and 1 wavenumbers: $`k = 0.005`$ to $`0.0199`$,
$`0.0232`$ to $`0.0924`$, $`0.108`$ to $`0.429`$, and $`0.5`$.

With $`\Lambda = 10\,h/\mathrm{Mpc}`$, the first bucket has $`\ln r`$ from
$`\ln(10^{-4}/0.0199) = -5.3`$ to $`\ln(10/0.005) = 7.6`$.

**Active wavenumbers.** A wavenumber leaves its bucket once its error is allowed
([Rounds](#rounds)). The next rounds fill the bucket with the active wavenumbers
only, and its range of $`\ln r`$ shrinks to theirs, so a round costs less as the
wavenumbers finish.

The importance grid stays as the adaptation rounds left it, so its cells on the
axes of $`\ln r`$ then map to other momenta. The result stays unbiased; only the
gain of the grid can become smaller.

## The lattice rule <a name="lattice"></a>

**Points.** The samples are not random numbers. Point $`i`$ of a replicate (one
of 16 shifted copies of the point set, [Replicates and errors](#errors)) has
the coordinates

```math
u_d(i) = \mathrm{frac}\left(o_d + i\,\alpha_d\right) , \qquad d = 0, \dots, n_v-1 ,
\qquad (33)
```

where $`n_v`$ is the number of variables, $`\mathrm{frac}`$ keeps the part after
the decimal point, $`o_d`$ is a shift and $`\alpha_d`$ a fixed step (the
member `alpha` of `cudeft_lattice`, not the function $`\alpha`$ of
[The kernels F_n and G_n](#kernels)). This is a
Kronecker sequence, a close relative of the lattice rules.

A lattice rule takes the $`N`$ points $`\mathrm{frac}(i\,\mathbf{z}/N)`$ for an
integer vector $`\mathbf{z}`$ and a total $`N`$ fixed in advance. A Kronecker
sequence takes irrational steps instead, so it has no fixed total, and the
rounds can add points as long as they need ([Rounds](#rounds)).

Its points fill the cube more evenly than random points, so for a smooth
integrand the error falls faster than the $`1/\sqrt{N}`$ of random samples.

**The steps.** $`\alpha_d = g^{-(d+1)}`$, with $`g`$ the generalized golden ratio
of $`n_v`$ dimensions: the positive root of $`g^{n_v+1} = g + 1`$. For example,
two dimensions have $`g = 1.3247`$, $`\alpha_0 = 0.7549`$ and $`\alpha_1 = 0.5698`$
(`ALPHA_2D` of [batch.c](batch.c)). These numbers are badly approximated by
fractions, so the points never fall onto a few lines.

**Integers.** The code stores $`o_d`$ and $`\alpha_d`$ in units of $`2^{-64}`$
as 64-bit unsigned integers. An unsigned sum that passes $`2^{64}`$ wraps
around, which is exactly the modulo 1 of equation (33), and it has no rounding
error.

For example, the shift 1/2 is the integer $`2^{63}`$, and point 1 with the step
$`\alpha_0 = 0.7549`$ lies at $`1/2 + 0.7549 = 1.2549`$: the integer sum passes
$`2^{64}`$, drops it, and stands for 0.2549.

`lattice_points` keeps the upper 52 bits and adds half a step:
$`u = (\lfloor p/2^{12}\rfloor + 0.5)\, 2^{-52}`$ for the integer position
$`p`$. So a coordinate $`u`$ is never 0 or 1: its cell $`\lfloor 64 u\rfloor`$
of the importance grid stays below 64, and the mirror point $`1 - u`$ stays
inside the interval.

**Shifts.** `cudeft_make_lattice` draws the shifts of all replicates from
splitmix64, a small generator of random 64-bit integers, started from the seed
and the number of the round. The same seed gives the same samples in every
call.

## The kernels as groups of momenta <a name="groups"></a>

**Groups.** [spt_kernels.h](spt_kernels.h) evaluates equation (3) with groups. A
group (the struct `group`) stores five numbers of a sum of momenta: its squared
length, the inverse of that, its kernels $`F`$ and $`G`$, and $`G`$ divided by
the squared length. A kernel with $`n`$ legs is the group of all $`n`$, and
equation (3) builds it from the groups of its splits.

**Shared lengths.** Many groups have the same total momentum. At two loops, with
$`\hat{\mathbf{k}}`$, $`\mathbf{r}_1`$ and $`\mathbf{r}_2`$, every group has one
of the thirteen momenta $`\hat{\mathbf{k}}`$, $`\mathbf{r}_1`$,
$`\mathbf{r}_2`$, $`\hat{\mathbf{k}}\pm\mathbf{r}_1`$,
$`\hat{\mathbf{k}}\pm\mathbf{r}_2`$, $`\mathbf{r}_1\pm\mathbf{r}_2`$ and
$`\hat{\mathbf{k}}\pm\mathbf{r}_1\pm\mathbf{r}_2`$.

For example, $`\hat{\mathbf{k}} - \mathbf{r}_1`$ is the sum of $`\mathbf{r}_2`$
and $`\hat{\mathbf{k}} - \mathbf{r}_1 - \mathbf{r}_2`$, and also the open
momentum of an entry of $`P_{24}`$.

The code computes each squared length and its inverse once for each sample
(`length`) from $`A`$, $`B`$ and $`C`$ of equation (29), and hands the group to
every kernel that contains it. The divisions, the slowest of these operations,
happen only there.

**G over the squared length.** Every split needs
$`G_a (1 + \mathbf{a}\cdot\mathbf{b}/a^2)`$, which is
$`G_a + (\mathbf{a}\cdot\mathbf{b})\, G_a/a^2`$, and a group enters many splits.
So each group stores $`G_a/a^2`$ once (`g_over_norm2`).

**Legs.** The struct `leg` holds one leg $`\mathbf{a}`$ of a kernel together
with the groups it forms with a closed pair $`\mathbf{p}, -\mathbf{p}`$: the
groups $`\mathbf{a}`$, $`\mathbf{a}+\mathbf{p}`$, $`\mathbf{a}-\mathbf{p}`$ and
$`\{\mathbf{a}, \mathbf{p}, -\mathbf{p}\}`$.

The kernels of closed terms, such as $`F_3(\mathbf{k}, \mathbf{q}, -\mathbf{q})`$
and $`F_5(\mathbf{k}, \mathbf{q}_1, -\mathbf{q}_1, \mathbf{q}_2, -\mathbf{q}_2)`$,
are built from legs. A split with the group $`\{\mathbf{p}, -\mathbf{p}\}`$ as
one of its parts has a group of momentum zero and gives zero (equation (2)
gives, for example, $`F_2(\mathbf{p}, -\mathbf{p}) = 0`$), so the code leaves it
out.

**Zero lengths.** A squared length at or below $`10^{-12}`$ (`SPT_MIN_NORM2`, in
units of $`k^2`$ for the power spectrum and of $`(h/\mathrm{Mpc})^2`$ for the
bispectrum on the processor) counts as zero. Its inverse is set to 0 and its
kernels to 0, so a split with this group adds nothing. This avoids a division
by zero at a sample where two momenta cancel, such as
$`\mathbf{r}_1 = \hat{\mathbf{k}}`$ in $`\hat{\mathbf{k}} - \mathbf{r}_1`$.

One exception: a single momentum that enters a split as one leg (`add_single`)
keeps $`F = G = 1`$, and only its inverse becomes 0. The paragraph "The single
momentum of add_single" of the header of [spt_kernels.h](spt_kernels.h) says
when this can happen.

**No if on a number.** The code computes both alternatives of every choice and
keeps one with `IF_LARGER`, because the lanes of a vector can need different
alternatives ([Vectors of four and eight numbers](#vectors)).

# Errors, rounds and the importance grid <a name="part_accuracy"></a>

This part shows how the code measures the error of an integral, and how it
adds samples until the error is small enough.

## Replicates and errors <a name="errors"></a>

**Replicates.** The code runs the lattice of equation (33) with
$`R = 16`$ different random shifts (`CUDEFT_NREP`). Each shifted lattice is a
replicate, and each gives an estimate of the integral from its $`N`$ samples. A
point is a number $`i`$ of the lattice; with 16 replicates, each point gives 16
samples, one in each replicate.

```math
I_\rho = \frac{1}{N} \sum_{i=0}^{N-1} J(x_i^{\rho})\, f(x_i^{\rho}) , \qquad
\rho = 1, \dots, R .
\qquad (34)
```

$`J`$ is the volume of the sample (equations (27) and (30), and the volume
factor of [The bispectrum samples](#bispectrum_samples)), with the Jacobian of
the importance grid, and $`f`$ the integrand.

**Value and error.** The result is the mean of the replicates, and its error the
standard deviation of that mean (`cudeft_replicate_error`):

```math
\bar I = \frac{1}{R}\sum_\rho I_\rho , \qquad
\sigma = \sqrt{\frac{1}{R(R-1)} \sum_\rho \left(I_\rho - \bar I\right)^2} .
\qquad (35)
```

A random shift makes each replicate unbiased: its average over all shifts is
the exact integral. The shifts are independent, so equation (35) is a fair
estimate of the error, which a single lattice cannot give. The error has an
uncertainty of its own: for estimates with a normal distribution, a standard
deviation from $`R`$ numbers scatters by about $`1/\sqrt{2(R-1)}`$ of its
value, 18% for $`R = 16`$.

**The allowed error** of an integral is (`cudeft_allowed_error`)

```math
\sigma_{\mathrm{allowed}} = \max\left(\epsilon_{\mathrm{rel}}\, |\bar I|,\;
\epsilon_{\mathrm{abs}}\right) .
\qquad (36)
```

$`\epsilon_{\mathrm{rel}}`$ is `epsrel`. With `epsabs_scale=True`,
$`\epsilon_{\mathrm{abs}}`$ is `epsabs` times $`P(k)`$ for the power spectrum,
or times $`|B_{\text{tree}}|`$ for the bispectrum; with `epsabs_scale=False` it
is `epsabs` itself, in the units of the result.

The absolute part keeps an integral that crosses zero from asking for endless
samples. An integral is finished when $`\sigma \le \sigma_{\mathrm{allowed}}`$.
On the processor, an integral whose value and error are both zero stays active:
either no sample has fallen in its range yet, or its integrand was zero at every
sample so far.

## Rounds <a name="rounds"></a>

**Adaptation rounds.** First, `nadapt` rounds of 2048 points (`NADAPT_POINTS`),
so 2048 samples in each replicate, move the importance grid
([The importance grid](#grid)). Each of them uses its own shifts. Their samples
do not enter the result.

**Main rounds.** Then the code adds samples of one lattice (round number 0 of
`cudeft_make_lattice`) in rounds. A round adds the samples from the number
already done to a goal, so no sample is used twice. An integral is active until
its error is allowed. After each round:

1. each active integral gets its value and error from equation (35);
2. the integrals whose error is allowed leave the active list;
3. the next goal is the number done times 2, 4 or 8, chosen by the largest
   ratio of error to allowed error (above 2: 4; above 4: 8), up to a cap, the
   largest number of points of a replicate (`cudeft_next_goal`).

The rounds end when no integral is active or the cap is reached.

**Table 3.** The settings of the rounds (`cudeft_make_rounds` of
[batch.c](batch.c)). Points are counted per replicate; a round takes 16 times
as many samples.

| Integral | Variables | Adaptation rounds | First goal | Cap | Seed |
| --- | --- | --- | --- | --- | --- |
| one loop, quad | 2 | 3 | 4,096 | max(4 n_calls, 1,048,576) | 20261224 |
| bispectrum | 3 | 4 | 8,192 | max(4 n_calls, 2,097,152) | 20261225 |
| two loops | 5 | 4 | 16,384 | max(2 n_calls, 65,536), rounded down to a multiple of 64 | 20261224 |

The cap is $`n_\mathrm{calls}`$ times 64, 64 or 32, divided by the 16
replicates, but at least the number in the table. At two loops `pmm_buckets`
rounds it down to a multiple of 64
([The mixed 32-bit and 64-bit calculation](#mixed)); the GPU also rounds the cap
of the bispectrum.

The default `n_calls` of `p_mm` is 20,000,000 at two loops, so the cap is
40,000,000 points per replicate. At one loop and for quad the default is
100,000, which gives 400,000, below the least cap, so the cap is 1,048,576.

## The importance grid <a name="grid"></a>

**The idea.** Samples placed evenly in $`x`$ waste time where the integrand is
small. Importance sampling moves the samples to where the integrand is large,
and divides each by its density, so the average stays the same and its error
falls. The code does this with a grid of the VEGAS algorithm (J. Comput. Phys.
27, 192 (1978), "A new algorithm for adaptive multidimensional integration"):
each axis of the cube has 64 cells (`CUDEFT_GRID_NCELLS`) of different widths.

**The map.** A lattice coordinate $`u`$ falls into cell $`j = \lfloor 64u \rfloor`$
and maps linearly into that cell, from its edge $`\xi_j`$ to $`\xi_{j+1}`$
(the array `edge` of `cudeft_grid`; `map_axis`):

```math
x = \xi_j + (64u - j)(\xi_{j+1} - \xi_j) , \qquad
\frac{dx}{du} = 64\, (\xi_{j+1} - \xi_j) .
\qquad (37)
```

Each cell gets the same share of the samples, $`1/64`$. A narrow cell therefore
holds many samples per unit of $`x`$, and the derivative $`dx/du`$ multiplies the
volume $`J`$ of the sample. For example, $`u = 0.51`$ falls in cell 32; with
$`\xi_{32} = 0.4`$ and $`\xi_{33} = 0.41`$ it maps to $`x = 0.4064`$, with
$`dx/du = 0.64`$.

**Moving the edges.** During an adaptation round, each sample adds its weight
$`(J f/\sigma_{\mathrm{allowed}})^2`$, summed over the wavenumbers of the bucket,
to its cell on every axis (`add_cells`). This weight is the share of the sample
in the variance of the sum. `cudeft_refine_axis` then, for each axis:

1. smooths the weights over each cell and its two neighbors (one at the ends);
2. damps them: a cell with the fraction $`\eta`$ of the total weight gets
   $`\left((1-\eta)/(-\ln \eta)\right)^{1.5}`$, which keeps one large cell from taking
   all samples;
3. moves the edges so that each cell holds an equal share of the damped weight.

In the first adaptation round $`\sigma_{\mathrm{allowed}}`$ is not known yet, and
$`P(k)`$ stands for it. Each later round uses equation (36) with the value that
the round before it measured (`cudeft_adapt_weight`). Dividing by the allowed
error gives each wavenumber the same importance, whatever the size of its
integral. The bispectrum has one integral per triangle, and its weight is
$`(J f)^2`$.

**Two loops.** The two radial variables $`x_0`$ and $`x_1`$ play the same role, so
they share one axis of the grid: the code averages their weights and copies the
edges.

# The linear spectrum as a table <a name="table"></a>

**The input.** The caller gives $`\ln P`$ at evenly spaced values of $`\ln k`$
(`log_plin` and `log_klin`). `cudeft_check_pmm_request` and
`cudeft_check_bispec_request` refuse a table with a row more than $`10^{-3}`$ of
a step away from its even place, and a table whose first or last line gives
$`\ln P > 50`$ at a momentum of the calculation.

Between two rows the code draws a straight line in $`\ln P`$ against $`\ln k`$,
and beyond the ends it continues the first and the last line
(`cudeft_spectrum_logp` of [structs.c](structs.c)):

```math
\ln P(k) = y_i + \gamma_i\, (\ln k - \kappa_i) , \qquad
\gamma_i = \frac{y_{i+1} - y_i}{\Delta} ,
\qquad (38)
```

where row $`i`$ has $`\ln k = \kappa_i`$ and $`\ln P = y_i`$, $`i`$ is the row
below $`\ln k`$, and $`\Delta`$ is the spacing. Because the rows are evenly
spaced, $`i = \lfloor (\ln k - \kappa_0)/\Delta \rfloor`$ needs no search.

**The table of the samples.** The sums read the spectrum several times for each
sample and wavenumber: equation (38) costs an exponential each time. So
`table_init` of [batch.c](batch.c) builds a finer table, `spectrum_table`:

- Each input interval has the same number of rows (`parts` of `table_init`, not
  the parts of a round), chosen so that $`\ln P`$ changes by less than 0.1 from
  one row to the next (`MAX_SMALL_EXPONENT`). The rows lie on the
  same straight lines as equation (38), so the interpolation does not change.
- Each row stores $`\tilde P`$, the value of $`P`$ at the row, and
  $`\tilde\gamma`$, the change of $`\ln P`$ to the next row. Between two rows,
  $`P = \tilde P\, e^{t}`$ with $`t`$ the fraction of the step times
  $`\tilde\gamma`$, so $`|t| < 0.1`$.
- `exp_small` evaluates $`e^t`$ with a short Taylor series: terms up to
  $`t^8`$ in 64 bits (relative error below $`3.1\times10^{-15}`$), up to
  $`t^4`$ in 32 bits. In 32 bits the series alone is off by less than
  $`10^{-7}`$, and with the roundings of its four fused multiply-adds in 32
  bits the result is within $`1.4\times10^{-7}`$. The code calls this exponent `u`, a
  local name: it is not the lattice coordinate.
- The table reaches from $`q_{\min}/4`$ (power spectrum) or $`q_{\min}`$
  (bispectrum), or from the first input row if it is lower, to past the largest
  momentum of the request. A bucket samples $`r`$ from $`q_{\min}/k_{\max}`$, so
  at its smallest $`k`$ a lane reads down to
  $`q_{\min} k_{\min}/k_{\max} \ge q_{\min}/4`$.
- The upper end, for the power spectrum, is $`4(k_{\text{last}} + 2\Lambda)`$,
  with $`k_{\text{last}}`$ the largest wavenumber of the request. For the bispectrum it is the largest
  $`k_1 + k_2`$ plus $`\Lambda`$.
- Why the factor 4. An open momentum is at most $`k + 2\Lambda`$ at two loops.
  But a bucket samples $`r`$ up to $`\Lambda/k_{\min}`$ (equation (32)), so at
  its largest $`k`$, up to $`4k_{\min}`$, a sample can reach a loop momentum of
  $`4\Lambda`$. The mask `inside` gives such a sample 0 at that wavenumber.
- But a vector of `add_block` holds four or eight wavenumbers, one in each lane
  ([Vectors of four and eight numbers](#vectors)), and if one of them is
  inside, every lane reads the table.
- The factor 4 keeps these reads inside the rows, where `exp_small` serves
  them. A read outside the rows takes the end row and `exp` of the C library,
  for every lane of the vector.
- The 32-bit copy stores $`P`$ in units of the largest $`P`$ of the table
  (`unit_f32`), and `add_block` multiplies the units back. Products of three
  spectra then stay well inside the range of a 32-bit number.

**Example.** An input with 1200 rows from $`10^{-4}`$ to $`10\,h/\mathrm{Mpc}`$ has the
spacing $`\Delta = \ln(10^5)/1199 = 0.0096`$. At large $`k`$ a linear spectrum
falls about as $`P \propto k^{-3}`$, which changes $`\ln P`$ by 0.029 in one
interval, below 0.1. So `parts` = 1: the table has the rows of the input,
continued at the same spacing below and above it.

# Precision and reproducible bits <a name="part_precision"></a>

This part explains how the processor computes several samples at once, when it
uses 32-bit numbers, and why its results do not depend on the number of
threads.

## Vectors of four and eight numbers <a name="vectors"></a>

**Lanes.** SIMD instructions ("single instruction, multiple data") apply one
operation to several numbers at once. The code uses vectors of 256 bits: a
`v4d` holds four 64-bit numbers, and a `v8f` eight 32-bit numbers. Each position
in a vector is a lane. The library SIMDe turns the calls `simde_mm256_*` into
the instructions of the processor: AVX2 on x86, NEON on ARM processors such as
Apple Silicon.

**What a lane holds** depends on the place:

- in the kernels, one sample per lane: `kernels_two_loops_v4d` computes the
  kernels of four samples at once;
- in the placement of the samples (`fill_one_loop`, `place_two_loops`,
  `add_bispectrum`), one sample per lane: its point of the lattice, its loop
  momenta and its angles. The code has its own exponential and cosine for four
  numbers, `exp_v4d` and `cos_pi_v4d`, because those of the C library take one
  number at a time;
- in `add_block`, one wavenumber per lane: one sample is added to four (or
  eight) wavenumbers of its bucket at once;
- in `add_last`, one sample per lane again. It adds the wavenumbers that do not
  fill a vector of `add_block`. With a single wavenumber, `add_block` would use
  one lane of four or of eight.

`add_block` and `add_last` make the same operations for each sample and wavenumber,
and add the results in the order of the samples. So a value at a wavenumber inside
the table of the spectrum has the same bits, whichever of the two computes it.

**Fused multiply-adds.** A fused multiply-add computes $`ab + c`$ with one rounding
and one instruction. The code writes each of them: `MADD` in the shared kernel
text, which stands for `madd_v4d`, `madd_v8f`, or `fma`. The compiler does not
fuse on its own ([How the bits stay reproducible](#bits)).

**One kernel text for every type.** [spt_kernels.h](spt_kernels.h) is written once
with macros: `REAL` is the type of a number, `SPT(x)` the name of a function for
that type, `IF_LARGER(a, b, x, y)` a choice lane by lane. The files include it
several times with different macros (Table 4). So the CPU, the GPU and the
scalar code compute the same formulas.

**Table 4.** The types of [spt_kernels.h](spt_kernels.h).

| Included by | `REAL` | Names | Used for |
| --- | --- | --- | --- |
| [structs.c](structs.c) | `double` | `x_double` | the tree-level bispectrum and the constants of a triangle |
| [batch.c](batch.c), after [kernel_types.h](kernel_types.h) with `KERNEL_V4D` | `v4d` | `x_v4d` | every integral on the processor |
| [batch.c](batch.c), after [kernel_types.h](kernel_types.h) with `KERNEL_V8F` | `v8f` | `x_v8f` | the 32-bit two-loop samples |
| [cuda/batch_stages.h](cuda/batch_stages.h), which [cuda/cuda_batch.cu](cuda/cuda_batch.cu) includes twice | `double`, `float` | see [cuda/README.md](cuda/README.md) | the GPU |

[batch_samples.h](batch_samples.h) is included the same way, once for `v4d` and
once for `v8f`. It holds the blocks of samples, `add_block` and `add_last`.

## The mixed 32-bit and 64-bit calculation <a name="mixed"></a>

**Why.** A vector holds eight 32-bit numbers but only four 64-bit numbers, so
the two-loop kernels take about half the instructions per sample in 32 bits:
1,677 arithmetic instructions for eight samples in `fill_two_loops_v8f`,
against 1,718 for four in `fill_two_loops_v4d` (the counts of
[Momenta in units of k](#units_of_k)).

But the kernels subtract large numbers that nearly cancel, and 32 bits carry
only about seven digits. At some samples they lose all of them.

**Hard samples.** `which_need_64_bits` of [batch.c](batch.c) sends a sample to 64 bits
if one of these holds (lengths in units of $`k`$):

- $`r_1 < 0.012`$ or $`r_2 > 12`$, or $`r_2 > 100\, r_1`$: lengths far from 1
  produce large terms that cancel;
- a sum of momenta nearly cancels: the smallest squared length of
  $`\hat{\mathbf{k}}\pm\mathbf{r}_1`$, $`\hat{\mathbf{k}}\pm\mathbf{r}_2`$,
  $`\mathbf{r}_1\pm\mathbf{r}_2`$, $`\hat{\mathbf{k}}\pm\mathbf{r}_1\pm\mathbf{r}_2`$ is
  below $`3\times10^{-5}\max(1, r_2^2)`$.

**The correction.** The other samples, the easy ones, go to 32 bits. Their
32-bit values have a small bias, and the points whose number is a multiple of
64 (`CORRECTION_STEP`) measure it. Such a sample, if it is easy, goes to both
precisions, with the volume $`64J`$ in 64 bits and $`(1-64)J`$ in 32 bits. With
$`f_{32}`$ and $`f_{64}`$ the two values of a sample, the sum of a round is

```math
\sum_{\text{hard}} J f_{64} + \sum_{\text{easy}} J f_{32}
+ 64 \sum_{\text{easy, point number a multiple of 64}} J\,(f_{64} - f_{32}) .
\qquad (39)
```

The last sum takes the easy samples among the points whose number is a multiple
of 64, one point in 64, and this choice does not depend on the value. Averaged
over the random shift of the lattice, 64 times the last sum therefore equals the
sum of $`J(f_{64} - f_{32})`$ over all easy samples. So equation (39) has the average
of the 64-bit sum, and only the error grows a little.

The argument needs a multiple of 64 points in a round. The goals of the rounds
are multiples of 64, and the code rounds the cap down to a multiple of 64.

**When.** On the processor, only the main rounds of two loops use 32 bits (the
adaptation rounds use 64 bits), and only if $`\Lambda/k_{\max} \le 250`$ for the
bucket (`MAX_CUTOFF_F32`). With a larger ratio the range of $`\ln r`$ reaches
far above $`r = 12`$, so many samples are hard, and the 32-bit path pays less.

A GPU that is slow in 64 bits mixes the precisions for two loops and for the
one-loop bispectrum, with its own limits for the hard samples. Such a GPU does 8 or more
32-bit operations in the time of one 64-bit operation (`SLOW_DOUBLE_RATIO`,
[cuda/README.md](cuda/README.md#slow_double)).

## How the bits stay reproducible <a name="bits"></a>

**The problem.** The sum of floating-point numbers depends on their order,
because every addition rounds. If threads added their samples into one sum in
the order they finish, the last digits would change from run to run.

**Parts in a fixed order.** `add_round` of [batch.c](batch.c) divides the
samples of each replicate into parts, fixed by the sample numbers alone: 64
parts in the main rounds of two loops (`NPARTS_2LOOP`), and 16 in the other
rounds (`NPARTS`). Each part has its own sums.

**Threads.** Threads are paths through the program that run at the same time on
different cores. OpenMP, a standard of compiler directives (`#pragma omp`) and a
run-time library, divides a loop among them. The threads share the parts of all
16 replicates, 1,024 or 256, and the next part goes to the first free thread
(`schedule(dynamic,1)`).

**Why 64 parts.** Two loops take almost all the time of a request. With 16
parts, 64 threads would get only 4 parts each, and a thread that finishes early
would wait for the others.

**The fixed sum.** Afterwards one thread adds the parts in a fixed order:
replicate by replicate, part by part. So the same request gives the same bits on
any number of threads and in any call. The tests check this with 1, 3 and 8
threads ([tests/README.md](../tests/README.md#digit_by_digit)).

**The compiler.** CMake compiles without fast-math and with
`-fno-associative-math`, so the compiler keeps every sum in the order of the
source. With `-ffp-contract=off` it never fuses a multiplication and an addition
on its own. The fused multiply-adds are written in the code, so every C compiler
of the processor code makes the same ones.

nvcc, the compiler of the GPU code, also fuses on its own; the GPU results are
not compared bit for bit ([The calculation on a GPU](#gpu)).

**The GPU** adds its samples with atomic additions (`atomicAdd`: an addition to a
place in memory that no other thread can interrupt), in an order that changes from
run to run. Its results change from run to run by much less than the requested
error, and they agree with the processor within the errors
([cuda/README.md](cuda/README.md)).

## The calculation on a GPU <a name="gpu"></a>

With `CUDEFT_GPU=ON`, the build compiles
[cuda/cuda_batch.cu](cuda/cuda_batch.cu) into the package, and `device="gpu"`
(or `"auto"` with a GPU present) sends the loop integrals to an NVIDIA GPU. The
GPU computes the samples (their lattice points, momenta and kernels) and their
sums, round by round.

The processor keeps the buckets, the steps and shifts of the lattice, the
errors, the rounds and the moves of the importance grid, with the functions that
the CPU path uses (the shared part of [batch.h](batch.h)).

The GPU differs in these points, among others
([cuda/README.md](cuda/README.md#reproducible)):

- it reads the spectrum from the rows of the input, with the straight lines of
  equation (38), not from the finer table of the processor;
- on a GPU that is slow in 64 bits, a two-loop bucket returns to 64 bits for its
  later rounds when more than 55% of the samples of its first main round need a
  64-bit value.

Both devices compute the same integrals, and their results agree within the
errors. [cuda/README.md](cuda/README.md) explains the stages, the 32-bit
arithmetic on GPUs that are slow in 64 bits, and the memory.

# The code <a name="part_code"></a>

This part follows one call through the functions, defines the words of the
code, maps the equations to them, and lists the files.

## The path of one call <a name="path"></a>

**Python.** `cudeft.p_mm` in
[python/cudeft/__init__.py](../python/cudeft/__init__.py) checks the term and the
shapes and lengths of the arrays, copies them into contiguous 64-bit arrays, and
calls `_cudeft.p_mm_batch`.

**C++.** [interface.cpp](interface.cpp) defines the module `_cudeft` with
pybind11, a C++ library that builds Python modules. `p_mm_cpp` of
[loops_wrapper.cpp](loops_wrapper.cpp) receives the arrays as vectors of
Armadillo, a C++ library of vectors and matrices; the library CARMA converts the
NumPy arrays.

`p_mm_cpp` puts the lengths and the pointers of the vectors into a
`cudeft_pmm_request`, and the accuracy into a `cudeft_options`. It releases the
Python lock (the GIL, which lets only one thread run Python at a time), and
calls `cudeft_pmm_batch`.

**C: the request** (the end of [batch.c](batch.c)):

1. `cudeft_check_pmm_request` ([structs.c](structs.c)) checks the term, the
   wavenumbers, the cutoff, the table and the options, and `check_device` the
   name of the device.
2. `choose_device` picks the processor or the GPU. The GPU path continues in
   `cudeft_gpu_pmm_batch` ([cuda/README.md](cuda/README.md)).
3. `cudeft_spectrum_init` stores the input spectrum and its slopes
   (equation (38)).
4. `cudeft_make_buckets` sorts the wavenumbers into buckets
   ([Buckets of wavenumbers](#buckets)).
5. `pmm_buckets` builds the table of the samples (`table_init`,
   [The linear spectrum as a table](#table)) and calls `integrate` for each
   bucket.

**C: one bucket** (`integrate`):

1. `cudeft_fill_bucket` stores the wavenumbers, $`k^3`$, $`k^6`$, $`P(k)`$ and the
   range of $`\ln r`$ (equation (32)).
2. The adaptation rounds: `add_round` with the cells, then `cudeft_refine_axis`
   for each axis ([The importance grid](#grid)).
3. The main rounds: `add_round`, then `cudeft_replicate_error` and
   `cudeft_allowed_error` for each active wavenumber, and `cudeft_next_goal`
   ([Rounds](#rounds)).

**C: one round** (`add_round`): the OpenMP threads share the parts, and each part
calls `add_samples` ([How the bits stay reproducible](#bits)).

**C: one block** (`add_samples`, 256 samples at a time, `LOOP_BLOCK`):

- one loop: `fill_one_loop` maps the samples (equation (26)) and computes the
  kernels with `kernels_one_loop_v4d`, then `add_block_v4d` adds them to every
  wavenumber;
- two loops: `place_two_loops` maps the samples (equation (28)) and sorts them
  into 64 and 32 bits ([The mixed 32-bit and 64-bit calculation](#mixed));
  `fill_two_loops_v4d` and `fill_two_loops_v8f` compute the kernels with
  `kernels_two_loops`; `add_block_v4d` and `add_block_v8f` add them;
- bispectrum: `add_bispectrum` maps, evaluates and adds four samples at a time.

**Back.** `pmm_buckets` writes each result to the position of its wavenumber in
the request. `p_mm_cpp` returns an Armadillo vector, and `cudeft.p_mm` returns
a copy of it as a NumPy array.

The bispectrum follows the same path through `cudeft.b_mmm`, `b_mmm_cpp` and
`cudeft_bispec_batch`. The terms without an integral stop in
`cudeft_eval_bispec_tree`; the one-loop term calls `bispectrum_one_loop`, which
runs `integrate` for one triangle at a time.

## The words of the code <a name="words"></a>

The comments and the names of the C code use the words of Table 5 with one
meaning each. The comment block at the top of [structs.h](structs.h) defines
them as well.

**Table 5.** The words of the code.

| Word | Meaning | Where to see it |
| --- | --- | --- |
| term | one quantity that a call computes, such as `"1"`, P22 + P13 of the power spectrum (Table 1); each integral of it, such as P22 or B411, is also a term, closed or open | `CUDEFT_PMM_*`, `CUDEFT_BISPEC_*` |
| replicate | one of the 16 copies of the lattice, each moved by its own random shift; each gives its own estimate of every integral, and the scatter of the estimates is the error | `CUDEFT_NREP`, `cudeft_make_lattice` |
| point | a number i of the lattice; point i gives 16 samples, one in each replicate, and the numbers of points of the rounds count the points of one replicate | `lattice_points`, `cudeft_rounds` |
| sample | point i of one replicate, mapped through the importance grid: one choice of the variables of the integral | `fill_one_loop`, `place_two_loops`, `add_bispectrum` |
| round | the points that the code adds before it checks the errors again; a main round continues the lattice where the last one ended, and each adaptation round uses its own shifts | `add_round`, `cudeft_rounds` |
| part | one of the fixed pieces of the points of a replicate in one round, 64 in the main rounds of two loops and 16 in the others, with sums of its own; the parts are added in a fixed order | `NPARTS`, `add_round` |
| bucket | up to 64 wavenumbers that share every sample | `cudeft_bucket`, `cudeft_make_buckets` |
| closed pair | two loop momenta q and −q inside one kernel, such as F3(k, q, −q) of P13; a term whose loop momenta enter only as closed pairs is a closed term: P13, P15, P33a, B321b and B411 | `SPT(leg)` |
| open | an open momentum connects two kernels and brings its own linear spectrum, such as s = k − q of P22; it is neither a loop momentum nor an external wavenumber. A term with an open momentum is an open term, also if it has a closed pair as well (P24). The code computes each open term in a region, and B222 in three images ([Open momenta and their regions](#regions)) | `entry_P42`, `entry_P33`, `open_side` |
| branch | at one loop, one of the two maps "plus" and "minus" of the cosine that together cover the region of an open term | `kernels_one_loop` |
| mirror point | at one loop, the point 1 − u of the lattice coordinate u on the axis of the cosine | `fill_one_loop` |
| entry | one open momentum s_e of a sample, with the factor of its spectrum P(s_e); a sample has 4 entries at one loop and 8 at two loops | [batch_samples.h](batch_samples.h), Table 2 |
| group | a sum of momenta, with its squared length and its kernels F and G | `SPT(group)` |
| split | a way to divide a group into two smaller groups; the kernels of a group are a sum over its splits | [spt_kernels.h](spt_kernels.h), equation (3) |
| lane | one of the numbers that a vector holds side by side: a `v4d` holds four 64-bit numbers, a `v8f` eight 32-bit numbers | [kernel_types.h](kernel_types.h) |
| block | 256 samples that the processor computes together | `LOOP_BLOCK`, `add_samples` |
| hard sample | a sample whose kernels lose too many digits in 32 bits, so that it needs 64 bits: at two loops on the processor; at two loops and for the bispectrum on the GPU, with other limits ([The hard samples and their list](cuda/README.md#hard)) | `which_need_64_bits`; on the GPU `is_hard`, `bispectrum_value_float` |
| active | an integral whose error is still above its allowed error, or that no sample has reached yet: on the processor, its value and error are both 0; on the GPU, for the power spectrum, its error is 0 and no sample of replicate 0 was nonzero in the round. The GPU bispectrum has no such test | `integrate`; on the GPU `finish_round` |

The GPU code uses lane and block, and also the word grid, in their sense of GPU
programming ([The words of GPU programming](cuda/README.md#words)).

## From the equations to the functions <a name="map"></a>

Table 6 lists, for each equation of this page, the functions that compute it.

**Table 6.** Where the code computes each equation.

| Equations | What | Function | File |
| --- | --- | --- | --- |
| (2) to (4) | kernels as groups | `pair`, `triple`, `closed_triple`, `quadruple`, `finish_order3`, `finish_order4` | [spt_kernels.h](spt_kernels.h) |
| (6), (7), (23) | one-loop kernels and branches | `kernels_one_loop` | [spt_kernels.h](spt_kernels.h) |
| (8) to (11) | two-loop kernels | `kernels_two_loops`, `entry_P42`, `entry_P33` | [spt_kernels.h](spt_kernels.h) |
| (13), (14), (19) to (22) | triangle, tree level, counterterm shapes | `cudeft_make_triangle`, `cudeft_eval_bispec_tree`, `quad2_shape`, `quad3_shape` | [structs.c](structs.c) |
| (15) to (18), (24) | one-loop bispectrum, images of B222 | `bispectrum_closed`, `bispectrum_open`, `open_side` | [spt_kernels.h](spt_kernels.h) |
| (25) | one sample at every wavenumber of a bucket | `add_block`, `add_last` | [batch_samples.h](batch_samples.h) |
| (26), (27) | one-loop samples | `fill_one_loop` | [batch.c](batch.c) |
| (28) to (30) | two-loop samples | `place_two_loops` | [batch.c](batch.c) |
| (31) | bispectrum samples | `add_bispectrum` | [batch.c](batch.c) |
| (32) | buckets | `cudeft_make_buckets`, `cudeft_fill_bucket` | [batch.c](batch.c) |
| (33) | lattice | `cudeft_make_lattice`, `lattice_points` | [batch.c](batch.c) |
| (34) to (36) | replicates, errors | `add_round`, `cudeft_replicate_error`, `cudeft_allowed_error` | [batch.c](batch.c) |
| (37) | importance grid | `map_axis`, `cudeft_refine_axis` | [batch.c](batch.c) |
| (38) | linear spectrum | `cudeft_spectrum_logp`, `table_init`, `linear_spectrum` | [structs.c](structs.c), [batch.c](batch.c), [batch_samples.h](batch_samples.h) |
| (39) | mixed precision | `which_need_64_bits`, `place_two_loops`, `add_samples` | [batch.c](batch.c) |

## Source files <a name="files"></a>

Table 7 lists the files of this folder and what each holds.

**Table 7.** The files of this folder.

| File | What it holds |
| --- | --- |
| [structs.h](structs.h) | the constants, the terms and the structs of the engine. Start here. |
| [structs.c](structs.c) | the input spectrum, the checks of a request, the triangle and the bispectrum without an integral |
| [batch.h](batch.h) | the entry points `cudeft_pmm_batch` and `cudeft_bispec_batch`, and the functions that the GPU code shares |
| [batch.c](batch.c) | the whole calculation on the processor: buckets, lattice, importance grid, rounds, samples and errors |
| [batch_samples.h](batch_samples.h) | the blocks of samples, `add_block` and `add_last`, included once for each vector type |
| [kernel_types.h](kernel_types.h) | the vector types `v4d` and `v8f`, their logarithm, exponential and fused multiply-add (`madd_v4d`, `madd_v8f`), the cosine `cos_pi_v4d`, and the macros for [spt_kernels.h](spt_kernels.h) |
| [spt_kernels.h](spt_kernels.h) | the kernels F_n, G_n and the integrands, written once for every type |
| [batch_gpu.h](batch_gpu.h) | the interface between [batch.c](batch.c) and the GPU code; without the GPU code, functions that refuse the request |
| [cuda/](cuda/README.md) | the calculation on an NVIDIA GPU |
| [interface.cpp](interface.cpp) | the Python module `_cudeft` (pybind11). No calculation. |
| [loops_wrapper.cpp](loops_wrapper.cpp), [loops_wrapper.hpp](loops_wrapper.hpp) | the conversion from Armadillo vectors to the structs, and the errors as Python exceptions. No calculation. |
| [log.c/](log.c/src/log.h) | a small library that writes the messages of `log_error` to the standard error stream (MIT license) |

# Appendices about the calculation <a name="appendix_code"></a>

## :interrobang: FAQ: Why do the results not depend on the number of threads? <a name="threads"></a>

The parts of a round are fixed by the sample numbers, not by the threads, and one
thread adds them in a fixed order afterwards. So 1 thread and 64 threads add the
same numbers in the same order, and give the same bits
([How the bits stay reproducible](#bits)). The test
`test_threads_and_repeated_calls` checks this.

## :interrobang: FAQ: Why does the code never search a table? <a name="search"></a>

Every table has evenly spaced rows in $`\ln k`$. So the row of a value follows
from one subtraction and one multiplication:
$`\lfloor(\ln k - \kappa_0)/\Delta\rfloor`$, with $`\kappa_0`$ the $`\ln k`$ of
the first row of that table, $`\Delta`$ its spacing, and $`1/\Delta`$ stored once.

A search would cost several comparisons and conditional jumps for each read,
and the reads are the innermost operation of the sums. The price is that the
input table must be evenly spaced in $`\ln k`$.

## :interrobang: FAQ: Why does n_calls not change a small request? <a name="n_calls"></a>

A small `n_calls` changes nothing. `n_calls` sets only the cap of the main
rounds, and the cap has a lower bound (Table 3). Below 262,144 at one loop,
32,768 at two loops and 524,288 for the bispectrum, `n_calls` gives a cap under
that bound, and the bound applies.

A request whose integrals reach their errors early does not change either: its
rounds stop when every error is allowed, long before the cap. To ask for more
accuracy, lower `epsrel` and `epsabs`.

## :interrobang: FAQ: Why does a result change a little when other wavenumbers are added? <a name="neighbors"></a>

The wavenumbers of a bucket share their samples, their importance grid and their
range of $`\ln r`$. Another wavenumber in the request can change the bucket, and with
it the samples of its neighbors. The result then changes by an amount of the order
of its error. On the processor, a request with the same wavenumbers gives the same
bits.

The triangles of `b_mmm` are independent on the processor. On the GPU, up to 512
triangles share the size of each round, so a triangle can get more samples when
others need them.

## :interrobang: FAQ: What does the code return if an integral does not reach its error? <a name="unfinished"></a>

The rounds stop at the cap of Table 3, and the code returns the mean of all
samples of the main rounds so far. One line on the standard error stream then
counts the integrals of the call that are above their allowed error
(`cudeft_warn_missed`). This happens when `epsrel` and `epsabs` ask for more than
the cap allows. Raise `n_calls` or allow a larger error.

## :interrobang: FAQ: How can developers follow one integral through the code? <a name="follow"></a>

**Step :one:** Find the entry point. `cudeft_pmm_batch` at the end of
[batch.c](batch.c) checks the request and chooses the device.

**Step :two:** Find the bucket. `pmm_buckets` calls `integrate` for each bucket;
print `f.n` and `logk` there to see which wavenumbers share it.

**Step :three:** Find one round. `integrate` calls `add_round` with the first
point of the round and the goal, one past its last point. `sums` then holds the
sums of this round for each replicate and active integral, and `total` the sums
of all main rounds so far.

**Step :four:** Find one block. At one loop, `add_samples` calls
`fill_one_loop` and then `add_block_v4d`. At two loops it calls
`place_two_loops`, then `fill_two_loops_v4d` for the 64-bit list (`block`) and
`fill_two_loops_v8f` for the 32-bit list (`block_f32`), and adds both. The
members `kernel` and `ln_s` of these blocks hold the kernels and the logarithms
of the open momenta, in units of $`k`$, of each sample.

**Step :five:** Find the errors. After each round, `integrate` calls
`cudeft_replicate_error` and `cudeft_allowed_error`, and removes the finished
integrals from `active`.

# Appendices about the connection to Python <a name="appendix_python"></a>

## :interrobang: FAQ: Which arrays does a call copy? <a name="copies"></a>

- `cudeft.p_mm` and `cudeft.b_mmm` copy every input into a new contiguous 64-bit
  NumPy array (`np.array(..., copy=True)`), so the caller's arrays never change and
  may have any layout.
- CARMA 0.7.0 lends the memory of an aligned, contiguous input array to an
  Armadillo vector without a copy. These copies are such arrays, so every
  input of more than 16 numbers is lent. The C code reads the vectors through
  their pointers.
- An input of at most 16 numbers is copied, not lent: CARMA moves the
  borrowing vector into the argument of the call, and Armadillo copies a
  vector of at most 16 numbers into the object itself.
- CARMA lends no other array. It copies an array that owns its memory and can
  be written, and swaps the copy into that array object. It refuses a strided
  view such as `x[::2]`, which does not own its memory, with a
  `ConversionError`, which reaches Python as a `RuntimeError`
  (`swap_copy_array` of CARMA). The fresh copies never meet these cases.
- The result is an Armadillo vector, and its memory does not pass to NumPy.
  CARMA moves the vector into another one that it allocates on the heap, and
  the NumPy array shows its memory without a copy. The array holds a capsule,
  a small Python object with the address of this vector, which deletes the
  vector when the array is freed.
- `cudeft.p_mm` and `cudeft.b_mmm` return a copy owned by NumPy. While Python
  exits, the functions that free the memory of a CARMA array are gone, and such
  an array of more than 16 numbers that is still alive then crashes the exit
  ([loops_wrapper.hpp](loops_wrapper.hpp)).

## :interrobang: FAQ: How does an error of the C code reach Python? <a name="errors_to_python"></a>

A C function that refuses a request writes the reason with `log_error`: one line
on the standard error stream with the date, the time, the word `error`, the
place in the C code and the reason. It then returns `CUDEFT_ERROR`.

`check_status` of [loops_wrapper.cpp](loops_wrapper.cpp) turns this into a C++
`std::invalid_argument`, and pybind11 turns that into a Python `ValueError`. The
message of the exception points to that line.

Before any C code runs, the Python layer raises its own `ValueError` for an
unknown term, an array without exactly one axis, arrays of unequal length, or a
string as `epsabs_scale`.

## :interrobang: FAQ: How can developers see the debug messages of the C++ layer? <a name="debug_messages"></a>

**Step :one:** Lower the level of the messages of the C++ layer, once per Python
session:

```python
import cudeft
cudeft.set_log_level_debug()
```

**Step :two:** Call `cudeft.p_mm` or `cudeft.b_mmm` as usual. One line on the
standard output marks the start of each call of `p_mm_cpp` or `b_mmm_cpp`, and
one more line its successful end.
