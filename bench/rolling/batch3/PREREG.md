# Rolling held-out batch 3: pre-registration

Batch 3 measures compiler round 7. This file was written and committed before cu2sycl or SYCLomatic saw any
program of the batch. The method is in `bench/rolling/README.md`, the same as batches 1 and 2. The list
stays private in `bench/rolling/_private/batch3/list.json`, which is git-ignored; only its sha256 is
published here.

## Frozen inputs

- **Translator, before score:** cuda-to-sycl `main` at `58392c6`, which includes rounds 5 and 6.
  `0f8eff6` has the same translator.
- **Translator, after score:** the `main` commit that merges round 7. That is the second and last
  score; then batch 3 is retired.
- **Scoring rules:** `test/corpus-sweep` `4e93c99` with D1-D8, unchanged and frozen. Batch 2 showed that
  these rules sometimes count timing-table rows as result lines when both CUDA runs happen to print them
  alike. That noise affects every variant; SYCLomatic is the control. Fixing it would be a rule change
  for a later batch, pre-registered separately.
- **Toolchains:** CUDA 12.9.1, DPC++ 7.2.0 (`sm_89`), SYCLomatic 20260928, one L4 per shard, with all three
  variants of a program in the same container.

## Selection (CUDA-only)

1. **Discovery** (run 2026-11-19): fourteen 7-day creation windows, created 2026-08-13 .. 2026-11-18,
   1,877 candidates. Excluded:
   - 611 corpus repositories, now including the real-project suite;
   - the 1,800 repositories of the batch 1 and batch 2 pools.
2. **Pool:** 900 repositories, seed 20261318.
3. **Analysis:**
   - 17 repositories dropped: 10 for SYCL code or files, 5 over 300 MB, 2 llm.c / cuda-samples copies.
   - 6,125 units found; 482 of them need a library the container lacks.
4. **Units:** at most 3 per repository (seed 20261319), giving 1,461 units from 695 repositories.
5. **CUDA vetting:**
   - 963 units build with nvcc.
   - Two runs each on an L4, in 16 shards. Every built unit has a run record, so there were no reruns.
6. **Eligibility:** 588 units eligible. Excluded:
   - 498 do not build;
   - 232 do not run clean twice;
   - 12 run over 30 s;
   - 121 have no stable result line;
   - 10 are duplicates.
7. **Draw:** 100 programs (seed 20261320): at most 2 per repository, 35 multi-file, domain caps.

## Scoring

The same as batches 1 and 2:
- strict wild match, with a 240 s run limit;
- speed is CUDA time / variant time, as a geometric mean over matching programs;
- SYCLomatic is run alongside as the control;
- each phase is scored once; only infrastructure failures may be re-run, for the affected programs only.

Only aggregates are published. Per-program results stay in `_private` and are never shown to the
compiler sessions.

## List

- **File:** `bench/rolling/_private/batch3/list.json` (100 programs).
- **sha256:** `aa1cb4d6ea493115ac20b774821581aac19136d4180b9006205785e7a44d5ecf`
- **Repositories:** 94, created 2026-08-13 .. 2026-11-17.
- **Size:** 35 multi-file; median 149 lines, max 25,904.
- **Run arguments:** from a README for 13 programs, none for 87; fast math 0.
- **Domains:** ML 22, primitives 22, linear algebra 18, image/signal 11, graph 4, physics 3,
  bio/string/search 2, crypto 2, finance 1, other 15.
- **Features:** streams/events 44, templates 17, atomics 17, warp intrinsics 10, dynamic shared 9,
  cuBLAS 6, unified memory 6, half/bf16 4, CUB 3, WMMA/MMA 3, cuRAND 2, constant memory 2,
  cooperative groups 1, inline PTX 1, graphs 1, cuSPARSE/cuSOLVER 1.
