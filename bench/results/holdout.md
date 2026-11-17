# Hold-out set: CUDA vs native SYCL vs cu2sycl (NVIDIA L4, 610.57.04, NVIDIA L4, 620.70.06)

47 HeCBench programs (commit `4426c9fbdb`) that are **not** in the tuning suite (`bench/hecbench/suite.json`). Sealed set: only aggregates are reported, the translator is not changed in response to individual results (see `bench/holdout/README.md`). Same method as the main suite: all three variants of a program run in the same GPU container, best of 2 interleaved rounds.

3 program(s) are **burned** (`bench/holdout/burned.json`): defects they exposed led to translator changes, so the clean set leaves them out.

| variant | full set builds | full set passes | clean set (burned excluded) builds | clean set (burned excluded) passes |
|---|---|---|---|---|
| CUDA (nvcc) | 47/47 | 45/47 | 44/44 | 42/44 |
| native SYCL (HeCBench port) | 46/47 | 43/47 | 43/44 | 41/44 |
| cu2sycl (from the CUDA program) | 43/47 | 41/47 | 41/44 | 40/44 |

**full set**: on the **40** programs where all three variants pass (speed ratio, higher = faster):

| | geomean | median | within ±10% |
|---|---|---|---|
| native SYCL vs CUDA | 0.961× | 1.000× | 26/40 |
| cu2sycl vs CUDA | 1.032× | 1.000× | 26/40 |
| cu2sycl vs native SYCL | 1.072× | 1.000× | 31/40 |

**clean set (burned excluded)**: on the **39** programs where all three variants pass (speed ratio, higher = faster):

| | geomean | median | within ±10% |
|---|---|---|---|
| native SYCL vs CUDA | 0.960× | 1.000× | 25/39 |
| cu2sycl vs CUDA | 1.032× | 1.000× | 25/39 |
| cu2sycl vs native SYCL | 1.074× | 1.000× | 30/39 |

Ratios come from the timing lines each program prints; whole-process wall time where a program prints no comparable timer.

