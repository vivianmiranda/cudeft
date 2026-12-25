# cudeft

Fast EFT of large-scale structure (1-loop, quadratic, and 2-loop matter power spectrum; tree-level, counterterm, and 1-loop matter bispectrum) on multi-core CPU (OpenMP) and NVIDIA CUDA GPUs.

## Installation

### CPU-only (works on Linux and macOS, no CUDA toolkit required)

```bash
python -m pip install ".[examples]"
```

### With NVIDIA CUDA GPU support

```bash
CUDEFT_GPU=ON python -m pip install ".[examples]"
```

To target a specific GPU architecture (e.g. `86` for RTX 3090, `80` for A100, `90` for H100):

```bash
CUDEFT_GPU=ON CUDAARCHS=86 python -m pip install ".[examples]"
```

### Tests

```bash
python -m pip install ".[test]"
pytest
```

## Running the Main Example: LSST Y1 Matter EFT Boost

[python/examples/matter_power.py](python/examples/matter_power.py) mirrors `bias_2L/python/examples/`:

- Calls CAMB once ([python/examples/camb_spectrum.py](python/examples/camb_spectrum.py)) with the same flat $\Lambda$CDM + massive-neutrino cosmology and 1200-row $\ln k$-spaced grid (`1e-4` to `10 h/Mpc`) to obtain $P_\mathrm{lin}(k, z)$, the linear growth factor $D(z) = \sqrt{P_\mathrm{lin}(k_\mathrm{ref}, z)/P_\mathrm{lin}(k_\mathrm{ref}, 0)}$, and HMCode2020 nonlinear references.
- Computes the EFT matter loop terms (`"1"`, `"quad"`, `"2"`) at $z = 0$ on a **15 points per decade** grid from **$0.005$ to $0.5\,h/\mathrm{Mpc}$** (31 wavenumbers, `epsrel = 1e-3`, $\Lambda = 10\,h/\mathrm{Mpc}$).
- Rescales to `z = [0.0, 0.5, 1.0, 2.0]` using $D(z)^4$ (1-loop, quad) and $D(z)^6$ (2-loop), saves boost tables to `matter_boost_tables/matter_boost_z*.dat`, and writes `matter_power.png`.

```bash
cd python/examples
python matter_power.py              # auto (GPU if installed with CUDEFT_GPU=ON, else CPU)
python matter_power.py --device cpu # force OpenMP CPU
python matter_power.py --device gpu # force NVIDIA CUDA GPU
```

### Measured Timings (Main Example: 31 $k$-modes, 15 pts/decade, `0.005..0.5 h/Mpc`, `epsrel = 1e-3`)

| Device | 1-loop (`"1"`) | Quadratic (`"quad"`) | 2-loop (`"2"`) | Total `cudeft` |
|---|---:|---:|---:|---:|
| **AMD EPYC 7452 (16 threads, CPU-only)** | `0.064 s` | `0.058 s` | `5.690 s` | **`5.81 s`** |
| **NVIDIA RTX 3090 (`sm_86`, GPU)** | `0.517 s`\* (`~0.01 s` warm) | `0.007 s` | `0.293 s` | **`0.82 s`** (`~0.31 s` warm) |

*\*First CUDA call includes ~0.5 s one-time CUDA context initialization. CPU and GPU 2-loop boost tables agree to `3.3e-5` max relative difference across all 31 modes (`1.1e-4` median / `1.1e-3` max on $P_\text{2-loop}$).*

## Quick Python Usage

```python
import numpy as np
import cudeft

size = 100
step = (np.log(1e4) - np.log(1e-5)) / size
logk = np.log(1e-5) + np.arange(size) * step
logp = -2.2 * logk
logk_eval = np.log(np.array([0.01, 0.1, 1.0, 10.0]))

# Uses CUDA GPU when installed with CUDEFT_GPU=ON and available, else OpenMP CPU
p1 = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "1")
pq = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "quad")
p2 = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "2", epsrel=1e-2, epsabs=1e-3, epsabs_scale=False)

# Explicitly select device="cpu" or device="gpu"
p1_cpu = cudeft.p_mm(logk_eval, len(logk_eval), logp, logk, size, 50.0, "1", device="cpu")
```

Legacy `import pycudeft` code continues to work via the included `pycudeft` compatibility shim.

## Folder Structure

Mirrors `bias_2L` (CosmoLike-style pure C99 engine + Armadillo/CARMA/`spdlog` C++ wrapper):

- `source/`:
  - Pure C99 numerical engine (`structs.h/.c`, `spt_fast.h`, `batch.h/.c`, `batch_gpu.h`, `main.c`) and `log.c/` error logger.
  - C++ Armadillo/CARMA/`spdlog` wrapper (`loops_wrapper.hpp/.cpp`) and thin `pybind11` module (`interface.cpp`).
  - `source/cuda/`: Optional NVIDIA CUDA backend (`cuda_batch.cu`, `qmc_batched.cuh`, `spt_fast.cuh`, etc.).
- `python/`:
  - `python/cmake/FindCudeftDeps.cmake`: CMake dependency lookup (`Armadillo`, `CARMA`, `spdlog`, `OpenMP`, `pybind11`).
  - `python/cudeft/`: Python package wrapper (`p_mm`, `b_mmm`, `has_gpu`, `set_log_level_debug`).
  - `python/pycudeft/`: Compatibility alias for `import pycudeft`.
  - `python/examples/`: Main CAMB + LSST Y1 boost example (`matter_power.py`, `camb_spectrum.py`) and minimal smoke test (`example.py`).
- `tests/`: Automated `pytest` suite.
