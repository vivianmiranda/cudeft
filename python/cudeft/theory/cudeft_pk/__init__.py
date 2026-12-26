"""One-loop and two-loop EFT matter power spectrum producer and Cobaya block.

This package exposes ``EFTPowerProducer``, ``PowerSpectrumInterpolator``, and
``NonPositivePowerError`` without importing Cobaya, so standalone Python
scripts can compute EFT matter power spectra in environments where Cobaya is
not installed. The Cobaya Theory class ``cudeft_pk`` is imported lazily on
attribute access or via ``get_cobaya_class()``.
"""

from __future__ import annotations

import importlib

from .model import (
    EFTPowerProducer,
    NonPositivePowerError,
    PowerSpectrumInterpolator,
    load_pca_basis,
)

__all__ = [
    "EFTPowerProducer",
    "NonPositivePowerError",
    "PowerSpectrumInterpolator",
    "cudeft_pk",
    "load_pca_basis",
]


def get_cobaya_class():
    """Return the ``cudeft_pk`` Cobaya Theory class (lazy Cobaya import).

    Cobaya's ``get_component_class`` checks for ``get_cobaya_class`` when
    loading a package (including via the Cocoa theories symlink), avoiding any
    name collision between the package ``cudeft_pk``, the submodule
    ``cudeft_pk.cudeft_pk``, and the class ``cudeft_pk``.
    """
    module = importlib.import_module(".cudeft_pk", __name__)
    return module.cudeft_pk


def __getattr__(
    name: str,  # requested attribute on the cudeft_pk package
):
    """Lazily expose the ``cudeft_pk`` Cobaya Theory class on demand."""
    if "cudeft_pk" == name:
        cls = get_cobaya_class()
        globals()["cudeft_pk"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
