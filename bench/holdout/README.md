# Sealed hold-out set

A second CUDA → SYCL comparison on programs the translator has **not** been
tuned on, to detect overfitting to the main HeCBench suite
(`bench/hecbench/suite.json`).

Every program is a HeCBench pair (hand-written CUDA + hand-written SYCL port
that print the same result and timing lines) that is **not** in the tuning
suite. Most were left out of the tuning suite only because they read input
files, take Makefile-variable arguments, or print no PASS line; here their
inputs are staged and their arguments resolved (`HOLDOUT` in `holdout.py`).
The same library/feature exclusions apply (cuBLAS, thrust, CUB, cuRAND,
cuFFT, textures, inline PTX, `__half`/bf16, WMMA, MPI, multi-GPU, CUDA graphs).
`manifest.json` records the programs, arguments, sources, flags and the origin
repository + commit.

## Policy

- The hold-out set is evaluated **only at milestones**, not during day-to-day
  tuning.
- The translator must **not** be changed in response to individual hold-out
  results. Do not inspect per-program outcomes, failure logs or translations
  of hold-out programs while working on the translator.
- Report **aggregates only** (`bench/results/holdout.md`): builds/passes per
  variant, geomean and median speed ratios, counts within ±10%.
  `bench/results/holdout.json` keeps the full data for reproducibility; it is
  not a debugging aid.
- Programs are never moved from the hold-out set into the tuning suite (or
  back) to improve a number; if the set must change, change it as a whole and
  say so.

## Running

```sh
python bench/holdout/holdout.py prepare --hec /path/to/HeCBench/src   # stage + translate
python -m modal run bench/holdout/holdout_modal.py                    # build (CPU) + run (GPU)
python bench/holdout/holdout.py report                                # aggregate table
```

`holdout_modal.py` uses the Modal app `cu2sycl-holdout` and the same method
as the main suite: all three variants of a program run in the same GPU
container (round 1: CUDA, cu2sycl, native SYCL; round 2 reversed; best time
kept; cool-down after long or killed runs). GPU: `CU2SYCL_MODAL_GPU`
(default L4).
