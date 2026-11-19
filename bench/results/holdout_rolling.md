# Rolling held-out evaluation

Held-out evaluation is the project's headline number. Each compiler round gets a fresh batch of about 100
public GitHub CUDA programs that nobody working on the compiler has seen. The batch is scored once
before the round and once after it merges, then retired.

- Pipeline and protocol: [`bench/rolling/README.md`](../rolling/README.md).
- Batch pre-registrations: `bench/rolling/batch<N>/PREREG.md`, each committed before the batch is
  translated.
- Ledger: [`bench/rolling/batches.json`](../rolling/batches.json).

This page publishes aggregates only. Per-program results stay in git-ignored `_private/` folders and are
not shared with the compiler sessions.

## Headline

| batch | programs (created) | translator | cu2sycl match | build | geomean / median speed | SYCLomatic match | build | geomean |
|---|---|---|---|---|---|---|---|---|
| 1 (holdout audit) | 100 (2025-06 .. 2026-10) | `0001ee6` | **77** | 86 | 0.867x / 1.001x | 59 | 71 | 0.706x |
| 2, before round 6 | 100 (2026-09 .. 2026-11) | `51c99bb` | **81** | 91 | 0.907x / 0.956x | 49 | 63 | 0.768x |
| 2, after round 6 | same 100 | *(round 6 merge)* | pending | | | | | |

- **Match:** the strict wild rule. Every stable CUDA result line appears in order with equal numbers
  (relative 1e-3, absolute 1e-5), the exit code is equal, and there is no failure text. Rules D1-D8 are
  frozen at `test/corpus-sweep` `4e93c99`.
- **Speed:** CUDA time / variant time, geometric mean over matching programs. The programs' own timers
  are used where they print one (22 of the 81 batch-2 matches); wall time otherwise. One L4 per shard,
  with all variants of a program in the same container.

Batch 1 and batch 2 are different programs, so the change from 77 to 81 is not a compiler improvement.
The round-6 effect is the batch-2 before / after pair.

## Batch 2, before round 6 (translator `51c99bb`)

**Sealing.** Pre-registered in `bench/rolling/batch2/PREREG.md`, commit `69435d7`, list sha256
`24e63d1d…`.

**Selection.**
- 1,944 candidate repositories, created 2026-09-09 .. 2026-11-17, none in a corpus of this project or
  batch 1's pool.
- 900 drawn.
- 1,299 units vetted with CUDA only: 836 build, 465 eligible.
- 100 drawn from 95 repositories: 35 multi-file, median 162 lines, max 2,519.

| | cu2sycl | SYCLomatic |
|---|---|---|
| translated | 98 | - |
| built | 91 | 63 |
| **match** | **81** | **49** |
| HeCBench-style verdict (looser) | 89 | 59 |
| geomean speed (matches) | 0.907x | 0.768x |
| median speed | 0.956x | 0.994x |
| matches below 0.8x / 0.5x | 13 / 7 | 12 / 7 |
| multi-file matches | 23 / 35 | 11 / 35 |
| single-file matches | 58 / 65 | 38 / 65 |

**Head to head.**
- Only cu2sycl matches: 32 programs. Only SYCLomatic matches: 0.
- On the 49 programs both match, geomean is cu2sycl 0.850x vs SYCLomatic 0.768x.

**cu2sycl failure categories (19 non-matching programs):**
- wrong or missing output line: 8;
- build errors: 7 (undeclared identifier 2, unknown type name 2, return-type conversion 1, missing
  header 1, missing member 1);
- translator refusal, unsupported libcu++ API: 2;
- run crash: 2 (SIGSEGV 1, SIGFPE 1).

**Matches by domain (cu2sycl / SYCLomatic of n):**

| domain | n | cu2sycl | SYCLomatic |
|---|---|---|---|
| primitives | 22 | 21 | 15 |
| ML / NN | 21 | 18 | 10 |
| linear algebra | 18 | 13 | 8 |
| other | 15 | 11 | 5 |
| physics / simulation | 12 | 11 | 6 |
| image / signal | 5 | 5 | 5 |
| bio / string / search | 4 | 1 | 0 |
| graph | 2 | 0 | 0 |
| crypto / hash | 1 | 1 | 0 |

**cu2sycl matches by feature (of n):**
- atomics 10/10, warp intrinsics 8/9, inline PTX 5/6, WMMA/MMA 5/7, half/bf16 5/9, cuBLAS 7/11,
  templates 11/17, streams/events 32/42, dynamic shared 6/8, cooperative groups 2/3;
- CUDA graphs 0/2, CUB 1/2, unified memory 3/3, constant memory 2/2, cuRAND 1/1.

**Caveats.**
- The draw keeps programs that a plain nvcc command builds and that run in under 30 s. Recent GitHub
  CUDA repositories are mostly small learning-style programs, so the set skews smaller than HeCBench.
- During vetting, half the CUDA run shards returned no records (a Modal infrastructure failure). Those
  418 units were re-run once before the draw, as the pre-registration allows. Scoring itself had no
  infrastructure failures.
- Wall-time speed includes DPC++ JIT and start-up costs. On programs that run for well under a second,
  this pulls the geomean down; the median is less affected.

## Next

- When compiler round 6 merges, run the after score on the same list:
  1. `ROLL_BATCH=2 python -m modal run bench/rolling/vet_modal.py --stage restore`
  2. `ROLL_BATCH=2 ROLL_PHASE=after ROLL_TRANSLATOR=<merge sha> python -m modal run bench/rolling/score_modal.py`
  3. `ROLL_BATCH=2 ROLL_PHASE=after ROLL_TRANSLATOR=<merge sha> python bench/rolling/score.py`
- Then fill in the row above and retire batch 2. Round 7 is measured on batch 3.
