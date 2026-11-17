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

## Burned programs

A hold-out program is **burned** when the translator is changed because of a
defect that program exposed (for example through an outside evaluation such as
`bench/agentport`). Rules:

- A fix for such a defect must be developed against a **fresh synthetic
  reproduction** written from a description of the defect class only (a unit
  test or a program in `tests/`), never by copying, paraphrasing or debugging
  the hold-out program itself, and it must fix the class generically.
- Each burned program is recorded in [`burned.json`](burned.json) with the
  date, the defect class, how it was found and where it was fixed.
- Burned programs stay in the set (the set is not changed to move a number),
  but every hold-out report gives the **clean-set** aggregates (burned programs
  excluded) next to the full-set aggregates; `holdout.py report` does this
  automatically. Headline claims about generalisation use the clean set.
- Burning does not trigger a re-run; the next milestone evaluation reports both
  sets.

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
