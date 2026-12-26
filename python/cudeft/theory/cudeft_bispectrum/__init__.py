"""The tree-level matter bispectrum: its producer and its Cobaya class.

The package holds two names:

  - TreeBispectrumProducer (model.py) computes the table of ln B_tree on
    the triangle coordinates (z, ln r, ln u, v), without Cobaya. It calls
    cudeft.b_mmm(..., term="0") for the triangles that b_mmm computes
    accurately. A form of the same formula without cancellations computes
    all others: the squeezed triangles and those with extreme sides
    (python/cudeft/theory/README.md, section How the table is filled).
    With the default axes, this second form computes at least three
    quarters of the table.
  - cudeft_bispectrum (cudeft_bispectrum.py) is the Cobaya theory block.
    The package imports it, and so Cobaya, only when a program first asks
    for the name (__getattr__ below). A program without Cobaya can
    therefore use the producer.

This file imports its neighbors with relative imports (.model and
.cudeft_bispectrum). The package therefore also loads as
cobaya.theories.cudeft_bispectrum, through a link that the user adds to
Cocoa's Cobaya (python/cudeft/theory/README.md, section Using the theory
blocks in Cobaya and Cocoa).
"""

from __future__ import annotations

import importlib

from .model import TreeBispectrumProducer

# The names that `from cudeft.theory.cudeft_bispectrum import *` imports.
# The second one goes through __getattr__, so this import needs Cobaya.
__all__ = [
    "TreeBispectrumProducer",
    "cudeft_bispectrum",
]


def get_cobaya_class():
    """Return the Cobaya class cudeft_bispectrum, and import Cobaya for it.

    Cobaya calls this function when loading the package by bare name
    (cudeft_bispectrum:) via a Cocoa symlink. After importing the submodule,
    this function binds the package attribute cudeft_bispectrum to the class
    in globals() so subsequent ``from cudeft.theory.cudeft_bispectrum import
    cudeft_bispectrum`` imports always return the class rather than the
    submodule.

    Returns:
      the class cudeft_bispectrum of cudeft_bispectrum.py.

    Raises:
      ModuleNotFoundError if Cobaya is not installed.
    """
    module = importlib.import_module(".cudeft_bispectrum", __name__)
    theory_class = module.cudeft_bispectrum
    globals()["cudeft_bispectrum"] = theory_class
    return theory_class


def __getattr__(name: str):
    """Import the Cobaya class cudeft_bispectrum when a program asks for it.

    Arguments:
      name = the name of the attribute.

    Returns:
      the class cudeft_bispectrum of cudeft_bispectrum.py, for the name
      "cudeft_bispectrum".

    Raises:
      AttributeError for any other name, as for a module without
      __getattr__.
      ModuleNotFoundError if Cobaya is not installed.
    """
    if "cudeft_bispectrum" == name:
        return get_cobaya_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the names of the package for dir(), the Cobaya class included.

    dir() of the package calls this function. Before its first use, the
    class cudeft_bispectrum is not in globals(), so the list adds the names
    of __all__.

    Returns:
      the sorted list of the names.
    """
    return sorted(set(globals()) | set(__all__))
