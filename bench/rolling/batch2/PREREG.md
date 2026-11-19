# Rolling held-out batch 2: pre-registration

This file was written and committed before cu2sycl or SYCLomatic saw any program of this batch. The method
is in `bench/rolling/README.md`, the same as `bench/holdout2/PREREG.md` except for the discovery window.
The program list stays private (`bench/rolling/_private/batch2/list.json`, git-ignored); only its sha256 is
published.

## Frozen inputs

- **Translator, before score:** cuda-to-sycl `main` at `51c99bb`, the commit `main` was at when compiler
  round 6 started.
- **Translator, after score:** the `main` commit that merges compiler round 6, recorded in
  `bench/results/holdout_rolling.md` when it is run. That is the batch's second and last score.
- **Scoring rules:** the wild-sweep harness at `test/corpus-sweep` `4e93c99`, with deviations D1-D8,
  exactly as in batch 1.
- **Toolchains:** CUDA 12.9.1, DPC++ 7.2.0 (`nvptx64-nvidia-cuda`, `sm_89`) and SYCLomatic 20260928. One
  NVIDIA L4 per run shard, with all three variants of a program in the same container.

## Selection (CUDA-only)

1. **Discovery**, run on 2026-11-18. Ten 7-day creation windows, newest first: created 2026-09-09 to
   2026-11-17. That gave 1,944 candidates, so last-push windows were not needed.
   Excluded:
   - 595 repositories named in a corpus of this project;
   - the 900 repositories of batch 1's pool.
2. **Pool:** 900 repositories, seed 20261218.
3. **Analysis:**
   - 26 repositories dropped: 9 SYCL code or files, 8 over 300 MB, 8 llm.c / cuda-samples copies,
     1 HeCBench copy.
   - 4,462 program units found; 311 need a library the container lacks.
4. **Units:** at most 3 per repository, seed 20261219. That gave 1,299 units from 657 repositories.
5. **CUDA vetting:**
   - 836 units build with nvcc.
   - Two runs each on an L4. Half the run shards returned no records (an infrastructure failure), so the
     418 units without a record were re-run once, as the batch-1 rules allow.
6. **Eligibility:** 465 programs are eligible. Excluded:
   - 463 do not build;
   - 256 do not run clean twice;
   - 8 take over 30 s;
   - 98 have no stable result line;
   - 9 are duplicates.
7. **Draw:** 100 programs, seed 20261220, at most 2 per repository, 35 multi-file, domain caps.

## Scoring

The same as batch 1: the strict wild match, a 240 s run limit, and speed as the geometric mean of
CUDA time / variant time over matching programs. Each phase is scored once. An infrastructure failure may
be re-run for the affected programs only. Only aggregates are published: builds, matches, geomean /
median, failure categories, per-domain and single- vs multi-file counts. Per-program results stay in
`_private` and are never shown to the compiler sessions.

## List

- File: `bench/rolling/_private/batch2/list.json` (100 programs).
- sha256: `24e63d1d0090a2dc457d49e58775734c74ab6c8ef590fea3cb9dc893ab5a9944`
- The 100 programs:
  - 95 repositories, created 2026-09-09 .. 2026-11-17;
  - 35 multi-file; median 162 lines, max 2,519;
  - run arguments: 12 from a README, 88 none; fast math 1.
- Domains: primitives 22, ML 21, linear algebra 18, physics 12, image/signal 5, bio/string/search 4,
  graph 2, crypto 1, other 15.
- Features: streams/events 42, templates 17, cuBLAS 11, atomics 10, half/bf16 9, warp intrinsics 9,
  dynamic shared 8, WMMA/MMA 7, inline PTX 6, unified memory 3, cooperative groups 3, constant memory 2,
  graphs 2, CUB 2, cuRAND 1.
