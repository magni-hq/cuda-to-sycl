# Hold-out set: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04)

47 HeCBench programs (commit `4426c9fbdb`) that are **not** in the tuning suite (`bench/hecbench/suite.json`). Sealed set: this report shows aggregates only (the raw per-program data is kept in `holdout.json` for reproducibility, not as a debugging aid), and the translator is not changed in response to individual results (see `bench/holdout/README.md`). Same method as the main suite: all three variants of a program run in the same GPU container, best of 2 interleaved rounds.

3 program(s) are **burned** (`bench/holdout/burned.json`): defects they exposed led to translator changes, so the clean set leaves them out.

| variant | full set builds | full set passes | clean set (burned excluded) builds | clean set (burned excluded) passes |
|---|---|---|---|---|
| CUDA (nvcc) | 47/47 | 45/47 | 44/44 | 42/44 |
| native SYCL (HeCBench port) | 46/47 | 43/47 | 43/44 | 41/44 |
| cu2sycl (from the CUDA program) | 46/47 | 44/47 | 43/44 | 42/44 |

**full set**: on the **43** programs where all three variants pass (speed ratio, higher = faster):

| | geomean | median | within ±10% |
|---|---|---|---|
| native SYCL vs CUDA | 0.943× | 0.996× | 29/43 |
| cu2sycl vs CUDA | 0.942× | 0.984× | 28/43 |
| cu2sycl vs native SYCL | 0.992× | 1.000× | 29/43 |

**clean set (burned excluded)**: on the **41** programs where all three variants pass (speed ratio, higher = faster):

| | geomean | median | within ±10% |
|---|---|---|---|
| native SYCL vs CUDA | 0.940× | 0.995× | 27/41 |
| cu2sycl vs CUDA | 0.939× | 0.978× | 26/41 |
| cu2sycl vs native SYCL | 0.991× | 1.000× | 27/41 |

Ratios come from the timing lines each program prints; whole-process wall time where a program prints no comparable timer.

