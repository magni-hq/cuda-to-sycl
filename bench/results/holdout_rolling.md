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
| 2, after round 6 | same 100 | `58392c6` | **79** | 92 | 0.950x / 1.000x | 47 | 63 | 0.765x |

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

## Batch 2, after round 6 (translator `58392c6`, rounds 5 and 6)

The same sealed list (sha256 checked again before the run), harness and rules. All 95 repositories were
restored at their vetted commits. cuda, cu2sycl and SYCLomatic were rebuilt and rerun together.
SYCLomatic did not change between the two scores, so it is the run-to-run control.

| | before (`51c99bb`) | after (`58392c6`) | SYCLomatic before | SYCLomatic after |
|---|---|---|---|---|
| translated | 98 | **100** | - | - |
| built | 91 | **92** | 63 | 63 |
| **match (strict)** | **81** | **79** | 49 | 47 |
| HeCBench-style verdict (looser) | 89 | **90** | 59 | 59 |
| multi-file matches (of 35) | 23 | 22 | 11 | 10 |
| single-file matches (of 65) | 58 | 57 | 38 | 37 |
| geomean speed (matches) | 0.907x | **0.950x** | 0.768x | 0.765x |
| median speed | 0.956x | **1.000x** | 0.994x | 0.972x |
| matches below 0.8x / 0.5x | 13 / 7 | **9 / 5** | 12 / 7 | 11 / 6 |

- **Same programs, both scores:** on the 74 programs cu2sycl matches in both with a speed measurement,
  geomean goes from 0.897x to 0.950x. SYCLomatic on its 44 is flat: 0.760x to 0.765x.
- **Match changes:** cu2sycl gained 1 program (a libcu++ refusal now translates, builds and matches) and
  lost 3. SYCLomatic, with no translator change, lost 2.
- **Why the losses happened:** all 5 losses (3 cu2sycl, 2 SYCLomatic) are the same harness effect.
  - The first mismatching line is a timing-table row: a kernel time, a GFLOP/s or GB/s figure, or a
    speedup in a column.
  - The two CUDA runs of the after score printed those rows identically within the 1e-3 tolerance, so
    the frozen rules counted them as result lines. In the before score they had varied.
  - The frozen timing filters (D6/D7) catch labelled timings, not bare columns in a table.
  - None of the 5 losses is a wrong computed result. With identical translators, SYCLomatic moved by
    as much as cu2sycl did.
- **Reading the round:** round 6 is neutral on strict matches (+1 real gain, -3 timing-line flips, within
  the control's -2) and clearly positive on speed (+5% geomean on the same programs, median at 1.000x).
  It also built one more program and removed both refusals.
- **The rules stay frozen.** Fixing the timing-table weakness would be a change of scoring rules: it
  needs its own pre-registration before batch 3 and must apply to every variant alike.

cu2sycl failure categories after round 6 (21 non-matching programs):
- wrong or missing output line: 11, including the 3 timing-row flips above;
- build errors: 8 (undeclared identifier 3, others 1 each);
- run crash: 2 (SIGSEGV 1, SIGFPE 1);
- translator refusals: none.

**Batch 2 is retired.** Its two scores are used, and its per-program results stay in `_private`. Round 7
is measured on batch 3, drawn with `ROLL_BATCH=3` (see `bench/rolling/README.md`). Batch 3 excludes
batch 2's pool.
