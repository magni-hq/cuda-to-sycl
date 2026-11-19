# Fresh held-out wild set: pre-registration

Independent audit of cu2sycl's generalisation (holdout audit, Task 1). Written and
committed before any program of this set is translated by cu2sycl or SYCLomatic. The
program list itself stays private (`bench/holdout2/_private/`, git-ignored); only its
sha256 is published here, so the list can be checked later without being tuned on.

## Frozen inputs

- **Translator:** cuda-to-sycl `main` at `0001ee6` (the commit is pinned; later commits are not used even
  if `main` moves).
- **Scoring rules:** the wild-sweep harness at `test/corpus-sweep` `4e93c99`: `wild.output_match`,
  `wild.stable_lines`, `wild.cuda_ok`, `hec.FAIL_RE`, `hec.verdict`, `hec.parse_metrics` / `hec.ratio`, with
  deviations D4 (`__FILE__` stems), D5 (fast math passed to every variant when the CUDA build uses it),
  D6/D7 (timing and timing-derived lines are not required output) and D8 (signed zero). These files are
  read with `git show 4e93c99:…`, never edited.
- **Toolchains:** CUDA 12.9.1 (nvcc), DPC++ 7.2.0 (`nvptx64-nvidia-cuda`, `sm_89`), SYCLomatic 20260928,
  one NVIDIA L4 per run shard, all three variants of a program in the same container.

## Selection (CUDA-only; cu2sycl is never run during selection)

1. **Discovery** (`discover.py`): GitHub repository search, `language:Cuda`, created 2025-06-01 to
   2026-10-31, half-month windows, up to 300 results per window; forks, archived repos and repos over
   200 MB are dropped. Every repository named in an existing corpus of this project is excluded
   (393 repositories: HeCBench, the wild/holdout/agentport small and large sets, eval 2/3/4 sets, suites,
   cuda-samples, llm.c, GPUMD, the LLM-kernel sources, …). Result: 9,929 repositories.
2. **Pool** (`select.py pool`): 900 repositories drawn at random, seed 20261118.
3. **Analysis** (`vet_modal.py analyze`, Modal CPU): shallow clone of the default branch (commit recorded).
   A repository is dropped if any path names SYCL/DPCT/c2s, any source includes SYCL/DPCT headers or uses
   `sycl::`/`dpct::` (it ships a SYCL port), it contains HeCBench-style `<name>-cuda/` programs, llm.c or
   cuda-samples helper code, or its tree is over 300 MB.
   A **program unit** is a `.cu`/`.cpp` file with `main()` plus the other non-`main` sources of its
   directory, with at least one `.cu` file among them. Units needing a library the container lacks are
   dropped (OpenGL/GLUT, OpenCV, MPI, NCCL, cuDNN, torch, Python, Eigen, Boost, cuda-samples helpers, …).
   Libraries are linked from the includes (cuBLAS, cuBLASLt, cuRAND, cuFFT, cuSPARSE, cuSOLVER, NVRTC,
   driver API, OpenMP). Run arguments follow the D1 approach of `bench/wild/runargs.py`: the Makefile
   `run:` line, else the first README line `./<binary> args`, else none. Fast math (D5) when a build file
   of the repository passes `-use_fast_math`.
4. **Units to vet** (`select.py units`): at most 3 units per repository, drawn at random (seed 20261119).
5. **CUDA vetting** (`vet_modal.py build/run`): `nvcc -O3 -std=c++17 -arch=sm_89
   --expt-relaxed-constexpr --extended-lambda` on the unit's sources (if the link fails with undefined
   references, once more with every non-`main` source under the unit's directory); then two runs on an
   L4, stdin closed, 60 s limit each.
6. **Eligibility** (`select.py final`), all CUDA-only:
   - the CUDA build succeeds;
   - both CUDA runs are clean (`wild.cuda_ok`: exit 0, no timeout, no failure text);
   - each run takes at most 30 s;
   - at least one **stable result line** under the scoring rules above (a non-timing, non-banner line
     printed alike by both runs), so a match is a real check;
   - the program does not just print its usage text;
   - an exact duplicate of another candidate (same main-file name, line count and file count) is dropped.
7. **Draw** (`select.py final`, seed 20261120): at most 2 programs per repository; multi-file programs
   first (up to 35), then the others; caps per domain (primitives 22, ML 22, linear algebra 18, every other
   domain 15; domains from keywords in the repo name/description/topics and the unit's path). 100 programs.

## Scoring (run once)

- **Variants**, built on CPU and run on one L4 per shard in the order cuda, cu2sycl, SYCLomatic, cuda
  (`score_modal.py`):
  - **cuda:** the exact vetting command.
  - **cu2sycl:** `python -m cu2sycl <sources + the headers inside the unit's directory that they include>
    -o … [-I <the CUDA build's include dirs>] [--use-fast-math]`, then DPC++ `-O3 -std=c++17 -Iinclude
    <the same -I> [-Xarch_device -ffast-math]`, CUDA libraries dropped from the link (as in
    `wild.build_commands`). The unit's files are passed instead of its directory because a GitHub
    directory often holds several unrelated programs (HeCBench's program directory holds one).
    Non-source files of the repository are copied next to the translation (as in `wild.py`).
  - **SYCLomatic:** `c2s --in-root=<repo> --extra-arg=-std=c++17 --extra-arg=-I…` on the unit's sources,
    then DPC++ with the dpct headers (as in `hec.syclomatic_command`); a c2s failure is a build failure.
- **Match:** the strict wild rule above: every stable CUDA result line appears in order with equal numbers
  (relative 1e-3, absolute 1e-5), exit code equal, no failure text. Run limit 240 s (as Phase C).
- **Speed:** CUDA time / variant time from the program's own timers (`hec.parse_metrics`), else wall time;
  geometric mean over matching programs.
- **Reported** (aggregates only, `bench/results/holdout_audit.md`): builds, matches, geomean / median
  speed for cu2sycl and SYCLomatic, next to the tuned wild set (HeCBench wild corpus, same translator
  and rules, swept the same day) and Phase C; failure causes by category; per-domain and
  single- vs multi-file match counts.
- **Once:** the set is translated and scored once at `0001ee6`. An infrastructure failure (Modal shard
  error, not a translation/build/run outcome) may be re-run for the affected programs only. Per-program
  results stay private; the tuning sessions get aggregates only.

## List

- File: `bench/holdout2/_private/list.json` (100 programs, git-ignored).
- sha256: `d21bb4929095cc3dc8b604866980dd3bff537da2643e74bc53d0222dab11dd6a`
- Vetting funnel: 900 repos -> 24 dropped (SYCL port 12, copies of HeCBench / llm.c / cuda-samples 8, size 4)
  -> 4,055 units, 410 needing a missing library -> 1,360 units vetted (<= 3 per repo, 659 repos) -> nvcc
  builds 844 -> clean twice 628 -> under 30 s, a stable result line, not usage-only, not a duplicate: 499
  eligible -> 100 drawn.
- The 100: 92 repositories created 2025-06-07 .. 2026-10-31; 35 multi-file; median 141 lines, max 1,658;
  domains: ML 22, primitives 22, linear algebra 18, image/signal 8, crypto/hash 7, physics 4,
  bio/string/search 4, other 15; run arguments from a README 17, none 83; fast math 3. Features: streams/events 39,
  atomics 15, templates 12, dynamic shared 10, warp intrinsics 10, half/bf16 6, cuBLAS 5, constant memory 5,
  Thrust 4, WMMA 4, unified memory 3, cuSPARSE/cuSOLVER 2, inline PTX 2, cuFFT 1, cuRAND 1, CUB 1.
- Known bias of the draw: programs a plain nvcc command builds and that run in under 30 s; small
  learning-style programs dominate GitHub's recent CUDA repositories, so the set skews smaller than HeCBench.
