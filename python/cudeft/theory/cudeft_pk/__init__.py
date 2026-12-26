"""The theory block cudeft_pk: the EFT matter power spectrum, one or two loops.

The package holds two modules.
  - model.py computes the spectrum without Cobaya: EFTPowerProducer,
    PowerSpectrumInterpolator, NonPositivePowerError and load_pca_basis.
    This file imports them at once.
  - cudeft_pk.py holds the Cobaya class cudeft_pk, and so imports Cobaya.
    This file imports it only when a program first asks for the name
    cudeft_pk, so a script without Cobaya can use the package
    (python/cudeft/theory/README.md, section Overview, paragraph Imports).

One name, two objects. The submodule cudeft_pk.py and the class cudeft_pk
inside it share the name cudeft_pk. When Python imports the submodule, it
sets the attribute cudeft_pk of this package to the submodule. __getattr__
below then puts the class in its place.
"""

from __future__ import annotations

import importlib

from .model import (
    EFTPowerProducer,
    NonPositivePowerError,
    PowerSpectrumInterpolator,
    load_pca_basis,
)

# The names of "from cudeft.theory.cudeft_pk import *". cudeft_pk among them
# goes through __getattr__, and so imports Cobaya.
__all__ = [
    "EFTPowerProducer",
    "NonPositivePowerError",
    "PowerSpectrumInterpolator",
    "cudeft_pk",
    "load_pca_basis",
]


def get_cobaya_class():
    """Return the Cobaya class cudeft_pk, and import Cobaya for it.

    Cobaya calls this function for a block named by its bare name,
    cudeft_pk:, without class:, through the link of Cocoa. For such a name,
    get_component_class of cobaya/component.py takes the class from
    get_cobaya_class of the package, if the package has one.

    The function imports the submodule cudeft_pk.py. On the first import
    Python binds the package attribute cudeft_pk to the submodule; this
    function immediately replaces that binding in globals() with the class
    itself, so subsequent ``from cudeft.theory.cudeft_pk import cudeft_pk``
    imports always return the class rather than the submodule.

    Returns:
      the class cudeft_pk of cudeft_pk.py.

    Raises:
      ModuleNotFoundError if Cobaya is not installed.
    """
    module = importlib.import_module(".cudeft_pk", __name__)
    theory_class = module.cudeft_pk
    globals()["cudeft_pk"] = theory_class
    return theory_class


def __getattr__(
    name: str,  # requested attribute on the cudeft_pk package
):
    """Give the class cudeft_pk when a program first asks for it.

    Python calls the function __getattr__ of a module only for a name that
    the module does not have. So this runs on the first access of
    cudeft_pk, such as "from cudeft.theory.cudeft_pk import cudeft_pk". It
    delegates to get_cobaya_class(), which imports the submodule and replaces
    the package attribute with the class in globals(), so later lookups find
    the class without calling __getattr__.

    Arguments:
      name = the name that was asked for.

    Returns:
      the class cudeft_pk.

    Raises:
      AttributeError for any other name, as for a module without it.
      ModuleNotFoundError if Cobaya is not installed.
    """
    if "cudeft_pk" == name:
        return get_cobaya_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the names of the package for dir(), the Cobaya class included.

    Returns:
      the sorted list of the names.
    """
    return sorted(set(globals()) | set(__all__))
