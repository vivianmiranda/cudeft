# cudeft

Fast EFT of large-scale structure (1-loop, quadratic, and 2-loop matter power spectrum; tree-level, counterterm, and 1-loop matter bispectrum) on multi-core CPU (OpenMP) and NVIDIA CUDA GPUs.

## Installation

### CPU-only (works on Linux and macOS, no CUDA toolkit required)

```bash
python -m pip install .
```

### With NVIDIA CUDA GPU support

```bash
CUDEFT_GPU=ON python -m pip install .
```

To target a specific GPU architecture (e.g. `86` for RTX 3090, `80` for A100, `90` for H100):

```bash
CUDEFT_GPU=ON CUDAARCHS=86 python -m pip install .
```

### Tests

```bash
python -m pip install ".[test]"
pytest
```

## Usage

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
  - `python/examples/`: Usage examples.
- `tests/`: Automated `pytest` suite.
