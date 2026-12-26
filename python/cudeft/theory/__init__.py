"""Cobaya theory blocks of cudeft, and the steps of the EFT spectrum.

How to read this subpackage
---------------------------
Cobaya is the Python framework for Bayesian analyses that Cocoa uses. A
Cobaya theory block is a class, derived from cobaya.theory.Theory, that
computes products, such as a power spectrum. It reads the products of
other blocks, such as the linear spectrum of CAMB, through its provider.
CAMB, a Boltzmann code, computes the linear spectrum P_lin(k, z).
CosmoLike is the C library that computes the predictions of surveys in
Cocoa, and CosmoLike Core is its repository.

This subpackage connects cudeft to Cobaya with two such blocks. The page
python/cudeft/theory/README.md, called the theory README below, explains
them with equations; its section Overview defines the terms.

  cudeft_pk          the nonlinear matter power spectrum of the effective
                     field theory of large-scale structure (EFT), at one or
                     two loops. The coefficients of its counterterms are
                     an optional fitted background plus a deviation that
                     is constant in redshift, a sum of B-splines in
                     redshift, or a sum of principal components: the
                     combinations of the coefficients that a principal
                     component analysis (PCA) finds best measured by the
                     data. Products:
                     eft_matter_power, and baryon_suppression for Cocoa's
                     likelihoods.
  cudeft_bispectrum  the matter bispectrum at tree level, on the table of
                     the triangle coordinates (z, ln r, ln u, v) that the
                     three-point code of CosmoLike reads. Products:
                     matter_bispectrum and matter_bispectrum_background,
                     with the names and the layout of the block bihalofit
                     of CosmoLike Core with baseline_mode: table.
  ir_resummation     the steps of cudeft_pk after the loop integrals: the
                     no-wiggle spectrum, IR resummation, the B-splines, the
                     counterterms, the fit of the background coefficients
                     and the UV completion.

Each of the two blocks has a producer class, which does the calculation
without Cobaya, and a Cobaya class, which reads the provider, converts the
units and calls the producer (theory README, section Overview).

Imports. This file imports no module, so `import cudeft.theory` loads
only the package cudeft, which needs NumPy. The two packages import their
Cobaya class, and so Cobaya, only when a program first asks for it. SciPy
is imported only by the functions that need it.
"""

# The names that `from cudeft.theory import *` imports: Python imports the
# two packages and the module of the list.
__all__ = [
    "cudeft_bispectrum",
    "cudeft_pk",
    "ir_resummation",
]
