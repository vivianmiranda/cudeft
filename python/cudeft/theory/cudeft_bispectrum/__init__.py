"""Tree-level matter bispectrum producer and optional Cobaya Theory block.

This subpackage exposes two public interfaces without importing Cobaya eagerly:

  - ``TreeBispectrumProducer`` (``model.py``): standalone producer that fills
    the uniform 4D ``(z, ln r, ln u, v)`` matter bispectrum table using
    ``cudeft.b_mmm(..., term="0")`` on physical triangles and an exact
    cancellation-free log-space evaluation on squeezed, infrared and
    ultraviolet corners.
  - ``cudeft_bispectrum`` (``cudeft_bispectrum.py``): optional Cobaya Theory
    block loaded lazily on attribute access so standalone callers do not
    require Cobaya.
"""

from __future__ import annotations

import importlib

from .model import TreeBispectrumProducer

__all__ = [
    "TreeBispectrumProducer",
    "cudeft_bispectrum",
]


def __getattr__(name: str):
    """Lazily load the Cobaya Theory class without importing Cobaya eagerly.

    Arguments:
      name = attribute name requested on this package.

    Returns:
      the ``cudeft_bispectrum`` Theory class when ``name`` is
      ``"cudeft_bispectrum"``.

    Raises:
      AttributeError for any unknown attribute name.
    """
    if "cudeft_bispectrum" == name:
        module = importlib.import_module(".cudeft_bispectrum", __name__)
        theory_class = module.cudeft_bispectrum
        globals()["cudeft_bispectrum"] = theory_class
        return theory_class
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List package symbols including the lazily exposed Theory class."""
    return sorted(set(globals()) | set(__all__))
