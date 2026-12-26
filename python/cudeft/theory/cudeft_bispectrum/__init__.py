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


def __getattr__(name: str):
    """Import the Cobaya class cudeft_bispectrum when a program asks for it.

    Python calls the function __getattr__ of a module only when the normal
    lookup of an attribute fails. The first access to the name
    cudeft_bispectrum of this package therefore lands here, also when
    Cobaya looks up the class. The function imports the module
    cudeft_bispectrum.py, and with it Cobaya.

    The import binds the name cudeft_bispectrum of this package to the new
    module, because Python binds every imported submodule in its parent.
    The line with globals() puts the class in its place. Later lookups find
    the class at once and do not call this function.

    One exception. A program that first imports the submodule by its full
    name, cudeft.theory.cudeft_bispectrum.cudeft_bispectrum, binds the name
    to the module before any lookup. This function then never runs, and
    the attribute stays the module. Cobaya still finds the class, because
    get_component_class looks for the class inside a module it finds.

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
        module = importlib.import_module(".cudeft_bispectrum", __name__)
        theory_class = module.cudeft_bispectrum
        globals()["cudeft_bispectrum"] = theory_class
        return theory_class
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
