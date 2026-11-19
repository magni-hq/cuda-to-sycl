# Real-project suite: pre-registration

Whole-repository evaluation of cu2sycl on real open-source CUDA projects. cu2sycl translates the
repository, the repository's own CMake or Make builds the translation, and the repository's own tests
decide the result. This file and `projects.json` were committed before cu2sycl translated any of these
repositories. Until then, only CUDA builds and CUDA test runs were done, to fix the test commands.

## Frozen inputs

- **Translator:** cuda-to-sycl `main` at `51c99bb`, the same pin as the batch-2 before score.
- **Toolchains:** CUDA 12.9.1 (nvcc) and DPC++ 7.2.0 (`nvptx64-nvidia-cuda`, `sm_89`). One NVIDIA L4 per
  project, with both variants in the same container.
- **Harness:** `rp_modal.py` (clone, CUDA build, translate, SYCL build, tests) and `cxshim.py` (build
  integration).
- **Projects:** `projects.json`. Each entry records the repository, commit, build options, the
  directories handed to cu2sycl, and the test command.

## Selection

Candidates were found through the GitHub API. Criteria, fixed before any translation:
- one project for each kind: physics/simulation, graph or sparse library, renderer/ray tracer, ML
  training or inference engine (not ggml, llm.c or anything needing PyTorch/Python), image/signal
  processing, and one or more that use CMake with the CUDA language;
- a test suite of its own, or a reference-output check, that passes on CUDA;
- builds with its own CMake or Make, using nvcc, gcc and Ubuntu 24.04 packages only;
- CUDA is the main implementation;
- no shipped SYCL/DPC++ port and no portability layer;
- 1k-60k lines of CUDA/C++;
- not named in any corpus of this project, nor in either held-out batch's pool;
- tests finish within about 10 minutes on one L4 (UAMMD needed a per-test timeout, below).

Rejected during the search:
- cuSZ: ships a SYCL port.
- graphblast: uses cuSPARSE calls removed in CUDA 12.
- CTranslate2: multi-backend.
- yalm: no license.
- sputnik and calm: archived.
- AMGX: about 120k lines of CUDA.
- Renderers with test suites, such as visionaray: CUDA is a minor backend.

| project | kind | commit | build | tests (reference: passes on both CUDA runs) |
|---|---|---|---|---|
| fangq/mcx | physics: Monte Carlo photon transport | `4d6c0a5` | Make | `test/testmcx.sh`, about 90 named checks |
| RaulPPelaez/UAMMD | physics: molecular dynamics / hydrodynamics | `c241245` | CMake (`test/`, CUDA language) | ctest, 75 gtest cases, 120 s per-test timeout |
| gunrock/gunrock | graph library | `178886c` | CMake (CUDA language) | ctest unit tests, plus `bfs`, `sssp`, `tc --validate` against the CPU reference on the in-repo graph |
| w3ntao/pbrt-minus | renderer: wavefront path tracer | `d2b2042` | CMake (CUDA language) | reference-output check: renders the in-repo Cornell box at 64 spp; PSNR against the first CUDA render (rule below) |
| NVlabs/tiny-cuda-nn | ML: training / inference engine | `3daa6e5` | CMake (CUDA language) | ctest, 5 test programs |
| fixstars/libSGM | image: stereo matching | `e4c669b` | CMake (CUDA language) | `sgm-test`, 60 gtest cases against a CPU reference |
| flatironinstitute/finufft (cuFINUFFT) | signal: non-uniform FFT | `d2c1ed2` | CMake (CUDA language) | ctest, 293 accuracy tests (the 2-GPU test is excluded) |
| CESNET/GPUJPEG | image codec | `42d553d` | CMake (CUDA language) | ctest, 4 tests with PSNR thresholds |

Notes fixed before translation:
- **gunrock:** pinned to its last pure-CUDA commit, because `main` was rewritten onto HIP-style APIs in
  2026-01. Its 2024 sources do not know `sm_89`, so the CUDA build targets `sm_86`; that code runs on
  the L4. The SYCL build targets `sm_89`. Its unit-test program and the `tc` example fail on CUDA, so
  they are not in the reference set.
- **tiny-cuda-nn:** built with runtime compilation on (`TCNN_BUILD_WITH_RTC=ON`), because the RTC-off
  build does not link upstream. It uses the CUTLASS submodule. CUTLASS appears in earlier corpora of
  this project, which may favour cu2sycl on those files.
- **pbrt-minus:**
  - Its CMakeLists hard-codes `CMAKE_CUDA_ARCHITECTURES "native"`, which a build host without a GPU
    cannot resolve. One `sed` sets it to `89` before both builds.
  - The repository has no tests, so the reference-output check stands in. It passes if the render exits
    cleanly and its normalized RMSE against the first CUDA render (ImageMagick `compare -metric RMSE`)
    is at most 0.0316, which is PSNR >= 30 dB. The two CUDA probe renders were bit-identical (RMSE 0).
- **finufft:** only the GPU library is built (`FINUFFT_USE_CPU=OFF`).

## Build integration

The translator has no build-system integration, so the harness adds one. It is the same for every
project, and the build files are unchanged:
1. cu2sycl runs once over the repository's source directories (`translate` in `projects.json`).
2. Its output is laid over a copy of the repository: `foo.cu` -> `foo.cpp` next to it, and headers in
   place.
3. The same configure and build command as the CUDA build runs on that copy, with:
   - **CMake:** `CMAKE_{CUDA,CXX,C}_COMPILER_LAUNCHER` and `_LINKER_LAUNCHER` = `cxshim`. The real nvcc
     stays the CUDA compiler for configure.
   - **Make:** `nvcc`, `g++`, `gcc`, `cc` shims first in `PATH`, and `CUDA_PATH` pointing at a toolkit
     copy whose `nvcc` is the shim.
4. The shim's rules:
   - a compile of a source inside the repository uses DPC++ on its translation;
   - nvcc device-link steps become empty objects;
   - links whose inputs hold SYCL device code use DPC++, with CUDA libraries dropped (cu2sycl's runtimes
     replace them);
   - everything else, such as configure checks and fetched test frameworks, runs the real tool.
   - Every call is logged.

The harness was checked on two synthetic projects, one CMake with the CUDA language, separable
compilation and cuBLAS, one Makefile. Both pass on CUDA and SYCL. Translation errors do not stop the
build; the build shows what they cost.

## Scoring (run once)

- **Order:** on one L4, the CUDA tests run twice and the SYCL tests once. The reference set is the test
  cases that pass in both CUDA runs.
- **A project passes** only if the SYCL build succeeds and every reference case passes.
- **Reported per project:**
  - translation outcome (files, errors, warnings);
  - SYCL build result and the shim's compile/link counts with failures;
  - reference cases passed / total;
  - wall time of the test run. Where the project prints its own timings, the speed check is the CUDA
    time over the SYCL time from those outputs: mcx photon/ms, finufft throughput, pbrt render time.
- **Compute limit:** the projects run in the listed order. If this work reaches its compute limit, the
  remaining projects are reported as not run.
- **Infrastructure failures:** a Modal or container error, not a build or test outcome, may be re-run
  for that project only.
