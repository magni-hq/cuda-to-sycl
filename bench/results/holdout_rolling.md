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
| 3, before round 7 | 100 (2026-08 .. 2026-11) | `58392c6` | **80** | 92 | 0.840x / 1.001x | 61 | 77 | 0.816x |
| 3, after round 7 | same 100 | `cfab981` | **81** | 92 | 0.788x / 0.971x | 63 | 77 | 0.800x |

- **Match:** the strict wild rule. Every stable CUDA result line appears in order with equal numbers
  (relative 1e-3, absolute 1e-5), the exit code is equal, and there is no failure text. Rules D1-D8 are
  frozen at `test/corpus-sweep` `4e93c99`.
- **Speed:** CUDA time / variant time, geometric mean over matching programs. The programs' own timers
  are used where they print one (22 of the 81 batch-2 matches); wall time otherwise. One L4 per shard,
  with all variants of a program in the same container.

Different batches are different programs, so moving from one batch to the next is not a compiler improvement.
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

## Batch 3, before round 7 (translator `58392c6`)

**Sealing.** Pre-registered in `bench/rolling/batch3/PREREG.md`, commit `f72a1ea`, list sha256 `aa1cb4d6…`.

**Selection.**
- Candidates: 1,877 repositories created 2026-08-13 .. 2026-11-18. None is in a corpus or the real-project
  suite, and none was in the batch 1 or batch 2 pools.
- Pool: 900 drawn.
- Vetting, CUDA only: 1,461 units vetted, 963 built, 588 eligible. No run shard failed, so there were no
  reruns.
- Draw: 100 programs from 94 repositories; 35 multi-file; median 149 lines, max 25,904.

**Results (one L4 driver for every shard).**

| | cu2sycl | SYCLomatic |
|---|---|---|
| translated | 100 | - |
| built | 92 | 77 |
| **match** | **80** | **61** |
| HeCBench-style verdict (looser) | 92 | 74 |
| geomean speed (matches) | 0.840x | 0.816x |
| median speed | 1.001x | 0.992x |
| matches below 0.8x / 0.5x | 11 / 7 | 9 / 8 |
| multi-file matches (of 35) | 21 | 15 |
| single-file matches (of 65) | 59 | 46 |

- **Head to head:**
  - Only cu2sycl matches: 24 programs.
  - Only SYCLomatic matches: 5. This is the first batch where SYCLomatic wins any program.
  - On the 56 programs both match, the speed geomeans are cu2sycl 0.804x and SYCLomatic 0.801x.
- **Speed source:** 27 of the 80 cu2sycl matches use the program's own timers; the rest use wall time.
  The geomean is lower than batch 2's, and the near-parity on common programs points to a set with more
  short-running programs, where JIT and start-up time dominate wall time. The medians (1.001x, 0.992x) are
  unaffected.

**cu2sycl failure categories (20 non-matching programs):**
- Wrong or missing output line: 12. Only 1 of these first mismatches looks like a timing row, so batch 2's
  timing-table effect is small here.
- Build errors: 7. Missing header 4, unknown type name 2, no matching function 1.
- Harness: 1. A DPC++ build failed in the `-fopenmp` mapping (`nvptx-arch` not found). This is the same
  harness defect disclosed in the holdout audit, not a translator outcome. It is kept under the frozen
  rules.

**Matches by domain (cu2sycl / SYCLomatic of n):** primitives 19 / 14 of 22, ML 14 / 14 of 22, linear
algebra 13 / 8 of 18, other 13 / 8 of 15, image/signal 11 / 9 of 11, graph 3 / 2 of 4, physics 2 / 2 of 3,
bio/string 2 / 2 of 2, crypto 2 / 2 of 2, finance 1 / 0 of 1.

**cu2sycl matches by feature (of n):**
- streams/events 35/44, atomics 13/17, templates 9/17, warp intrinsics 6/10, dynamic shared 7/9;
- cuBLAS 5/6, unified memory 4/6, half/bf16 3/4, WMMA/MMA 2/3;
- CUB 0/3, inline PTX 0/1, graphs 0/1.

## Batch 3, after round 7 (translator `cfab981`)

The same sealed list (sha256 checked again), harness and rules. All 94 repositories were restored at their
vetted commits. cuda, cu2sycl and SYCLomatic were rebuilt and rerun together. SYCLomatic did not change,
so it is the control.

| | before (`58392c6`) | after (`cfab981`) | SYCLomatic before | SYCLomatic after |
|---|---|---|---|---|
| translated | 100 | 100 | - | - |
| built | 92 | 92 | 77 | 77 |
| **match (strict)** | **80** | **81** | 61 | 63 |
| HeCBench-style verdict (looser) | 92 | 92 | 74 | 74 |
| multi-file matches (of 35) | 21 | **23** | 15 | 16 |
| single-file matches (of 65) | 59 | 58 | 46 | 47 |
| geomean speed (matches) | 0.840x | 0.788x | 0.816x | 0.800x |
| median speed | 1.001x | 0.971x | 0.992x | 0.966x |
| matches below 0.8x | 11 | 23 | 9 | 18 |

**Matches.**
- cu2sycl: gained 2 programs, both multi-file, and lost 1. The loss's CUDA reference picked up two extra
  stable lines between the two scores, the same pattern behind batch 2's flips.
- SYCLomatic gained 2 with no translator change.
- Net: +1 for cu2sycl against +2 for the control, which is within run-to-run noise. The build count and
  the looser verdict are unchanged.

**Speed: no conclusion this time.**
- The before run's shards all landed on one L4 driver (610.57). The after run's shards were split
  between two drivers (610.57 and 620.70). Within a program all variants share a container, but wall
  times moved: the CUDA wall time rose 18% (geomean over all 100 programs).
- Wall-time speeds fell for both variants. Over programs that match in both scores:

  | speed source | cu2sycl (n) | cu2sycl before → after | SYCLomatic (n) | SYCLomatic before → after |
  |---|---|---|---|---|
  | wall time | 51 | 0.845x → 0.771x | 42 | 0.822x → 0.798x |
  | programs' own timers | 26 | 0.824x → 0.806x (-2%) | 18 | 0.801x → 0.828x (+3%) |

- The count of matches below 0.8x doubled for both variants (11 → 23 and 9 → 18).
- A 2-5% slowdown from round 7 on short timed kernels cannot be ruled out. It is the same size as the
  host spread, so this batch does not show it either way.
- Pinning one driver per score is not possible on Modal today. A future rule change could drop
  wall-time speeds, or run before and after in the same container, but either would need its own
  pre-registration.

**cu2sycl failure categories after round 7 (19 non-matching programs):**
- wrong or missing output line: 11;
- build errors: 7 (missing header 4, unknown type name 2, no matching function 1);
- harness `-fopenmp` mapping: 1 (unchanged).

**Batch 3 is retired.** Both its scores are used, and its per-program results stay in `_private`. Round 8
is measured on batch 4 (`ROLL_BATCH=4`), which excludes the batch 1-3 pools.
