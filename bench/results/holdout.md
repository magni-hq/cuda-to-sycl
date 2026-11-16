# Hold-out set: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04, NVIDIA L4, 620.70.06)

47 HeCBench programs (commit `4426c9fbdb`) that are **not** in the tuning suite (`bench/hecbench/suite.json`). Sealed set: only aggregates are reported, the translator is not changed in response to individual results (see `bench/holdout/README.md`). Same method as the main suite: all three variants of a program run in the same GPU container, best of 2 interleaved rounds.

| variant | builds | passes |
|---|---|---|
| CUDA (nvcc) | 47/47 | 45/47 |
| native SYCL (HeCBench port) | 46/47 | 43/47 |
| cu2sycl (from the CUDA program) | 43/47 | 41/47 |

On the **40** programs where all three variants pass (speed ratio, higher = faster):

| | geomean | median | within ±10% |
|---|---|---|---|
| native SYCL vs CUDA | 0.961× | 1.000× | 26/40 |
| cu2sycl vs CUDA | 1.032× | 1.000× | 26/40 |
| cu2sycl vs native SYCL | 1.072× | 1.000× | 31/40 |

Ratios come from the timing lines each program prints; whole-process wall time where a program prints no comparable timer.

