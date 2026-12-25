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


def has_gpu() -> bool:
    """Return True if cudeft was compiled with CUDA and a CUDA GPU is available."""
    return bool(_cudeft.has_batch_gpu())


def set_log_level_debug() -> None:
    """Enable spdlog debug messages from the C++ wrapper layer."""
    _cudeft.set_log_level_debug()


def _as_1d_f64(arr, name: str) -> np.ndarray:
    a = np.array(arr, dtype=np.float64, copy=True, order="C")
    if a.ndim != 1:
        raise ValueError(f"cudeft: {name} must be 1D (got shape {a.shape})")
    return a


def p_mm(
    logk_eval,
    len_logk_eval: int | None = None,
    log_plin=None,
    log_klin=None,
    size: int | None = None,
    lambda_: float = 10.0,
    term: str = "2",
    epsrel: float = 1e-3,
    epsabs: float = 1e-12,
    epsabs_scale: bool = True,
    print_results: int = 0,
    n_calls: int = 100000,
    device: str = "auto",
) -> np.ndarray:
    """Compute matter-matter power spectrum loop terms ("1", "quad", or "2")."""
    lk_e = _as_1d_f64(logk_eval, "logk_eval")
    lp = _as_1d_f64(log_plin, "log_plin")
    lk = _as_1d_f64(log_klin, "log_klin")
    if len_logk_eval is not None and int(len_logk_eval) < len(lk_e):
        lk_e = np.ascontiguousarray(lk_e[: int(len_logk_eval)])
    if size is not None and int(size) < len(lk):
        lk = np.ascontiguousarray(lk[: int(size)])
        lp = np.ascontiguousarray(lp[: int(size)])
    out = _cudeft.p_mm_batch(
        logk_eval=lk_e,
        log_plin=lp,
        log_klin=lk,
        lambda_=float(lambda_),
        term=str(term),
        epsrel=float(epsrel),
        epsabs=float(epsabs),
        epsabs_scale=bool(epsabs_scale),
        print_results=int(print_results),
        n_calls=int(n_calls),
        device=str(device),
    )
    return np.asarray(out, dtype=np.float64).ravel()


def b_mmm(
    logk1_eval,
    logk2_eval,
    k2_theta_eval,
    len_logk_eval: int | None = None,
    log_plin=None,
    log_klin=None,
    size: int | None = None,
    lambda_: float = 10.0,
    term: str = "1",
    epsrel: float = 1e-3,
    epsabs: float = 1e-12,
    epsabs_scale: bool = True,
    print_results: int = 0,
    n_calls: int = 100000,
    device: str = "auto",
) -> np.ndarray:
    """Compute matter bispectrum terms ("0", "1", "soundspeed", "quad1", "quad2", "quad3")."""
    lk1 = _as_1d_f64(logk1_eval, "logk1_eval")
    lk2 = _as_1d_f64(logk2_eval, "logk2_eval")
    th = _as_1d_f64(k2_theta_eval, "k2_theta_eval")
    lp = _as_1d_f64(log_plin, "log_plin")
    lk = _as_1d_f64(log_klin, "log_klin")
    if len_logk_eval is not None and int(len_logk_eval) < len(lk1):
        n = int(len_logk_eval)
        lk1 = np.ascontiguousarray(lk1[:n])
        lk2 = np.ascontiguousarray(lk2[:n])
        th = np.ascontiguousarray(th[:n])
    if size is not None and int(size) < len(lk):
        n = int(size)
        lk = np.ascontiguousarray(lk[:n])
        lp = np.ascontiguousarray(lp[:n])
    out = _cudeft.b_mmm_batch(
        logk1_eval=lk1,
        logk2_eval=lk2,
        k2_theta_eval=th,
        log_plin=lp,
        log_klin=lk,
        lambda_=float(lambda_),
        term=str(term),
        epsrel=float(epsrel),
        epsabs=float(epsabs),
        epsabs_scale=bool(epsabs_scale),
        print_results=int(print_results),
        n_calls=int(n_calls),
        device=str(device),
    )
    return np.asarray(out, dtype=np.float64).ravel()
