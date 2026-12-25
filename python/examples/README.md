# Examples of `cudeft`

Install the package with the `examples` extra (CAMB and matplotlib) from the
root of the repository:

```bash
python -m pip install ".[examples]"               # CPU-only
CUDEFT_GPU=ON python -m pip install ".[examples]" # CPU + NVIDIA CUDA GPU
```

Then run from this folder (`cd python/examples`):

- **`matter_power.py`** (main example): Computes the LSST Y1 matter EFT boost
  (`1-loop`, `quad`, `2-loop`) at **15 points per decade from 0.005 to 0.5 h/Mpc**
  (31 wavenumbers) at `epsrel = 1e-3`, saves `matter_boost_tables/matter_power_boost.dat`,
  and plots `matter_power.png` against HMCode2020.
  ```bash
  python matter_power.py              # auto (GPU if built, else CPU)
  python matter_power.py --device cpu # force OpenMP CPU
  python matter_power.py --device gpu # force CUDA GPU
  ```
  Measured warm runtimes (`epsrel = 1e-3`, 31 $k$-modes, `1-loop + quad + 2-loop`): **`0.30 s`** on NVIDIA RTX 3090 (`0.006 s` + `0.007 s` + `0.287 s`) and **`5.83 s`** on AMD EPYC 7452 16T CPU (`0.061 s` + `0.062 s` + `5.703 s`).
- **`camb_spectrum.py`**: Shared CAMB helper (mirrors `bias_2L/python/examples/camb_spectrum.py`)
  producing a 1200-point uniformly $\ln k$-spaced linear spectrum and HMCode2020
  nonlinear reference.
- **`example.py`**: Minimal dependency-free smoke check using an analytic
  power-law $P_L(k) \propto k^{-2.2}$ (no CAMB or matplotlib required).
