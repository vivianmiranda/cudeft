"""Cobaya Theory blocks and EFT helpers for cudeft.

This subpackage provides two standalone producers and optional Cobaya Theory
blocks for running effective field theory of large-scale structure (EFTofLSS)
predictions in Cocoa and standalone Python scripts:

  cudeft_pk          = one-loop and two-loop EFT matter power spectrum,
                       with real-space BAO IR resummation, cubic B-spline
                       or PCA redshift-dependent counterterms, and optional
                       UV completion. Exposes ``eft_matter_power`` and the
                       Cocoa ``baryon_suppression`` ratio contract.
  cudeft_bispectrum  = tree-level matter bispectrum on the uniform 4D
                       triangle grid (z, ln r, ln u, v) used by CosmoLike's
                       three-point projection engine. Exposes
                       ``matter_bispectrum`` and
                       ``matter_bispectrum_background`` with the same
                       contract as CosmoLike Core's ``bihalofit`` block.
  ir_resummation     = real-space no-wiggle BAO split, IR damping, EFT
                       counterterm assembly, cubic B-spline basis and
                       UV completion utilities.

Importing ``cudeft`` or ``cudeft.theory`` does not import Cobaya or SciPy,
so the core package continues to depend on NumPy alone.
"""

__all__ = [
    "cudeft_bispectrum",
    "cudeft_pk",
    "ir_resummation",
]
