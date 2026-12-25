"""EFT of LSS 1-loop/2-loop matter power spectrum and 1-loop matter bispectrum.

Architecture (mirrors bias_2l):
    python/cudeft/__init__.py   argument validation and contiguous float64 copies
      -> _cudeft (interface.cpp)   pybind11 bindings
      -> loops_wrapper.cpp         Armadillo/CARMA zero-copy wrapper + spdlog
      -> batch.c                   pure C99 + OpenMP numerical engine (log.c)
      -> cuda/cuda_batch.cu        optional NVIDIA CUDA backend (CUDEFT_GPU=ON)
"""

from __future__ import annotations

import numpy as np

from . import _cudeft

__all__ = ["p_mm", "b_mmm", "has_gpu", "set_log_level_debug"]
__version__ = "0.2.0"

# The numbers of the terms, CUDEFT_PMM_* and CUDEFT_BISPEC_* of source/structs.h
_PMM_TERMS = {"1": 1, "2": 2, "quad": 3}
_BISPEC_TERMS = {"0": 0, "1": 1, "soundspeed": 2, "quad1": 3, "quad2": 4, "quad3": 5}


def has_gpu() -> bool:
    """Return True if cudeft was compiled with CUDA and a CUDA GPU is available."""
    return bool(_cudeft.has_batch_gpu())


def set_log_level_debug() -> None:
    """Enable spdlog debug messages from the C++ wrapper layer."""
    _cudeft.set_log_level_debug()


def _as_1d_f64(values, name: str) -> np.ndarray:
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    if 1 != array.ndim:
        raise ValueError(f"cudeft: {name} must be 1D (got shape {array.shape})")
    return array


def _term_number(term, terms: dict, name: str) -> int:
    if str(term) not in terms:
        raise ValueError(f"cudeft: unknown {name} term {term!r}. The terms are: "
                         + ", ".join(terms))
    return terms[str(term)]


def _linear_spectrum(log_plin, log_klin):
    logp = _as_1d_f64(log_plin, "log_plin")
    logk = _as_1d_f64(log_klin, "log_klin")
    if len(logk) != len(logp):
        raise ValueError("cudeft: log_klin and log_plin must have equal length "
                         f"(got {len(logk)} and {len(logp)})")
    return logp, logk


def p_mm(
    logk_eval,
    log_plin,
    log_klin,
    lambda_: float = 10.0,
    term: str = "2",
    epsrel: float = 1e-3,
    epsabs: float = 1e-12,
    epsabs_scale: bool = True,
    n_calls: int = 100000,
    device: str = "auto",
) -> np.ndarray:
    """Compute matter-matter power spectrum loop terms ("1", "quad", or "2")."""
    logp, logk = _linear_spectrum(log_plin, log_klin)
    out = _cudeft.p_mm_batch(
        logk_eval=_as_1d_f64(logk_eval, "logk_eval"),
        log_plin=logp,
        log_klin=logk,
        lambda_=float(lambda_),
        term=_term_number(term, _PMM_TERMS, "p_mm"),
        epsrel=float(epsrel),
        epsabs=float(epsabs),
        epsabs_scale=bool(epsabs_scale),
        n_calls=int(n_calls),
        device=str(device),
    )
    # A copy, because the memory of out belongs to Armadillo: CARMA 0.7.0
    # crashes if an array that it owns is freed when Python exits.
    return np.array(np.ravel(out), dtype=np.float64)


def b_mmm(
    logk1_eval,
    logk2_eval,
    k2_theta_eval,
    log_plin,
    log_klin,
    lambda_: float = 10.0,
    term: str = "1",
    epsrel: float = 1e-3,
    epsabs: float = 1e-12,
    epsabs_scale: bool = True,
    n_calls: int = 100000,
    device: str = "auto",
) -> np.ndarray:
    """Compute matter bispectrum terms ("0", "1", "soundspeed", "quad1", "quad2", "quad3")."""
    logp, logk = _linear_spectrum(log_plin, log_klin)
    logk1 = _as_1d_f64(logk1_eval, "logk1_eval")
    logk2 = _as_1d_f64(logk2_eval, "logk2_eval")
    theta = _as_1d_f64(k2_theta_eval, "k2_theta_eval")
    if len(logk1) != len(logk2) or len(logk1) != len(theta):
        raise ValueError("cudeft: logk1_eval, logk2_eval and k2_theta_eval must "
                         "have equal length "
                         f"(got {len(logk1)}, {len(logk2)} and {len(theta)})")
    out = _cudeft.b_mmm_batch(
        logk1_eval=logk1,
        logk2_eval=logk2,
        k2_theta_eval=theta,
        log_plin=logp,
        log_klin=logk,
        lambda_=float(lambda_),
        term=_term_number(term, _BISPEC_TERMS, "b_mmm"),
        epsrel=float(epsrel),
        epsabs=float(epsabs),
        epsabs_scale=bool(epsabs_scale),
        n_calls=int(n_calls),
        device=str(device),
    )
    # A copy, because the memory of out belongs to Armadillo: CARMA 0.7.0
    # crashes if an array that it owns is freed when Python exits.
    return np.array(np.ravel(out), dtype=np.float64)
