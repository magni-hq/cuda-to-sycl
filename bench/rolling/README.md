# Rolling held-out evaluation

Each compiler round is measured on a batch of about 100 public GitHub CUDA programs that nobody working on
the compiler has seen. A batch is used for exactly two scores and then retired:

1. **Seal.** Draw and vet the batch with CUDA only, write `batch<N>/PREREG.md` with the list's sha256 and
   the pinned translator commit, and commit it before cu2sycl or SYCLomatic sees any program.
2. **Before.** Score the batch once against the pinned commit (current `main` when the round starts).
3. **After.** When the round merges, score the same batch once more against the new `main`.
4. **Retire.** The batch's per-program results stay in `_private/` (git-ignored) and are never shown to
   the compiler sessions; the next round draws batch N+1, which excludes every repository of every earlier
   pool.

Batch 1 is the holdout audit set (`bench/holdout2`, scored once at `0001ee6`).

## Method (the same as `bench/holdout2/PREREG.md` unless noted)

| step | script | what it does |
|---|---|---|
| discover | `discover.py` | GitHub search `language:Cuda`, no forks or archived repos, at most 200 MB. 7-day windows by creation date, newest first, until 2 x 900 candidates. If a year of creation windows is not enough, it switches to last-push windows over older repositories. Excluded: every repository named in any corpus of this project (a fresh scan of `bench/`, `docs/`, `tests/`, `tools/` and the sibling worktrees' `bench/` folders, plus the batch-1 list) and every repository in an earlier batch's pool |
| pool | `pick.py pool` | 900 repositories at random, seed `20261118 + 100 x (N - 1)` |
| analyze | `vet_modal.py --stage analyze` | shallow clone. Drops repos that ship a SYCL/DPCT port, carry HeCBench / llm.c / cuda-samples copies, or exceed 300 MB. Finds program units, run arguments and fast math |
| units | `pick.py units` | at most 3 units per repository (seed + 1) |
| vet | `vet_modal.py --stage build`, `--stage run` | nvcc build, then two runs on an L4 |
| final | `pick.py final` | Eligible: builds, clean twice, at most 30 s, a stable result line, not usage-only, not a duplicate. Draw (seed + 2): at most 2 per repo, multi-file first (35), domain caps. 100 programs. Writes `list.json` and its sha256 |
| score | `score_modal.py`, `score.py` | cuda / cu2sycl / SYCLomatic built and run in the same L4 container. Strict wild match (rules D1-D8 frozen at `test/corpus-sweep` `4e93c99`). Speed geomean over matches |

Environment: `ROLL_BATCH=<N>` picks the batch. `ROLL_TRANSLATOR=<commit>` and `ROLL_PHASE=before|after`
pick the score. Modal apps are `cu2sycl-roll-vet` and `cu2sycl-roll-score`. Their volumes
(`cu2sycl-roll-vet-vol`, `cu2sycl-roll-score-vol`) are deleted after each score. The after score
re-creates them from the private list, which records each repository's vetted commit.

```bash
export ROLL_BATCH=3
python bench/rolling/discover.py
python bench/rolling/pick.py pool
python -m modal run bench/rolling/vet_modal.py --stage analyze
python bench/rolling/pick.py units
python -m modal run bench/rolling/vet_modal.py --stage build
python -m modal run bench/rolling/vet_modal.py --stage run
python bench/rolling/pick.py final        # prints the sha256 for batch3/PREREG.md; commit it first
ROLL_TRANSLATOR=<main sha> ROLL_PHASE=before python -m modal run bench/rolling/score_modal.py
ROLL_TRANSLATOR=<main sha> ROLL_PHASE=before python bench/rolling/score.py
```

The vetted repository trees live on `cu2sycl-roll-vet-vol` between the before and after scores. If the
volume was deleted, `vet_modal.py --stage restore` re-clones the listed units at their recorded commits.

Results: `bench/results/holdout_rolling.md` (aggregates only).
