"""Cobaya theory blocks of cudeft, and the steps of the EFT spectrum.

How to read this subpackage
---------------------------
Cobaya is the Python framework for Bayesian analyses that Cocoa uses. A
Cobaya theory block is a class, derived from cobaya.theory.Theory, that
computes products, such as a power spectrum. It reads the products of
other blocks, such as the linear spectrum of CAMB, through its provider.
This subpackage connects cudeft to Cobaya with two such blocks. The page
python/cudeft/theory/README.md explains them with equations; its section
Overview defines the terms.

  cudeft_pk          the nonlinear matter power spectrum of the effective
                     field theory of large-scale structure (EFT), at one or
                     two loops. The coefficients of its counterterms are
                     constant in redshift, sums of B-splines in redshift,
                     or sums of principal components: the combinations of
                     the coefficients that a principal component analysis
                     (PCA) finds best measured by the data. Products:
                     eft_matter_power, and baryon_suppression for Cocoa's
                     likelihoods.
  cudeft_bispectrum  the matter bispectrum at tree level, on the table of
                     the triangle coordinates (z, ln r, ln u, v) that the
                     three-point code of CosmoLike reads. Products:
                     matter_bispectrum and matter_bispectrum_background,
                     with the names and the layout of the block bihalofit
                     of CosmoLike Core.
  ir_resummation     the steps of cudeft_pk after the loop integrals: the
                     no-wiggle spectrum, IR resummation, the B-splines, the
                     counterterms, the fit of the background coefficients
                     and the UV completion.

Each of the two blocks has a producer class, which does the calculation
without Cobaya, and a Cobaya class, which reads the provider, converts the
units and calls the producer (README, section Overview).

Imports. `import cudeft` and `import cudeft.theory` need NumPy only,
because this file imports no module. The two packages import their Cobaya
class, and so Cobaya, only when a program first asks for it. SciPy is
imported only by the functions that need it.
"""

# The names that `from cudeft.theory import *` imports: Python imports the
# two packages and the module of the list.
__all__ = [
    "cudeft_bispectrum",
    "cudeft_pk",
    "ir_resummation",
]
