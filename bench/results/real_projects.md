# Real-project suite

Can cu2sycl take a real open-source CUDA repository and produce a SYCL build that passes the repository's
own tests? This is the whole-repository counterpart to the held-out program batches
([holdout_rolling.md](holdout_rolling.md)).

- Pre-registration: [`bench/realproj/PREREG.md`](../realproj/PREREG.md) and `projects.json`, commit
  `a704f70`, made before any of these repositories was translated.
- Translator: `main` at `51c99bb`.
- Toolchains: CUDA 12.9.1 and DPC++ 7.2.0 (`sm_89`), one NVIDIA L4.

## Result: 0 of 8 projects build with SYCL, so none pass

| project | kind | CUDA reference (tests passing on both CUDA runs) | cu2sycl translation | SYCL build | tests |
|---|---|---|---|---|---|
| fixstars/libSGM | image: stereo matching | 60 gtest cases | 186 files, no errors | fails: 1 of 20 compiles (`winner_takes_all`: syntax error in translated code) | not run |
| CESNET/GPUJPEG | image codec (CMake CUDA) | 4 ctest | 55 files, no errors | fails: translated code uses exceptions, the project builds with `-fno-exceptions` (19 errors); undeclared kernel-pointer symbols across files (8); C sources fail on translated headers | not run |
| fangq/mcx | physics: Monte Carlo photon transport | 87 checks (`testmcx.sh`) | 161 files, no errors | fails: `__constant__ float4[]` becomes `cu2sycl::symbol<…>`, which has no subscript (17 errors in `mcx_core`); the project's C files no longer compile once their headers are rewritten as C++ | not run |
| flatironinstitute/finufft | signal: non-uniform FFT (GPU library) | 293 ctest | 45 files plus 8 generated at build time, no errors | fails: 16 of 19 compiles (`no member named …` in translated plan and spreader code) | not run |
| gunrock/gunrock | graph library | 2 validated examples (`bfs`, `sssp`); the unit tests and `tc` fail on CUDA | 49 files, no errors | fails: 15 of 31 compiles (raw CUB headers still included and parsed by DPC++) | not run |
| w3ntao/pbrt-minus | renderer: wavefront path tracer | 1 reference render, bit-identical across CUDA runs | 687 files, no errors | fails: 15 of 16 compiles (`std::variant` in device code: variadic calls and exceptions are not allowed in SYCL kernels; a type that is not device-copyable) | not run |
| NVlabs/tiny-cuda-nn | ML: training / inference engine | 5 ctest programs | 82 files, 1 refusal (NVRTC, `UNSUPPORTED-LIB`), 88 warnings | fails at its bundled `fmt` library (its headers were rewritten through the `-I dependencies` path) | not run |
| RaulPPelaez/UAMMD | physics: molecular dynamics | not fixed: the full suite took over 50 min on CUDA; the pre-registered 120 s per-test timeout was never run, because SYCL did not build | **translation timed out** (3,600 s, whole repository) | fails: 15 of 19 compiles of on-demand translations | not run |

How to read the table:
- "k of n compiles" counts the shim's compile calls up to the point where the parallel build (`-j16`)
  stopped at its first failures. It is not a count over the whole project.
- No project reached its tests. The "pass" criterion (every CUDA reference case passes on SYCL) was
  therefore never exercised, and no speed check was possible.
- Every CUDA reference above was fixed by CUDA-only runs before translation.

## What the failures are

These are failure classes for the compiler round. The repositories are public, so they can be studied
directly. There are no held-out per-program results here.

1. **Project build flags vs the runtime:** `-fno-exceptions` projects (GPUJPEG) cannot use a translation
   whose runtime throws.
2. **Mixed C/C++ projects:** cu2sycl rewrites `.h` headers that C translation units also include (mcx,
   GPUJPEG), so the project's C files stop compiling.
3. **Device-side standard library:** `std::variant` with exceptions and variadic calls inside kernels
   (pbrt-minus).
4. **`__constant__` arrays as `cu2sycl::symbol<T[N]>`:** no `operator[]` (mcx).
5. **Library headers still included after translation:** raw CUB (gunrock) and a vendored dependency's
   headers (tiny-cuda-nn).
6. **Translation time on large header-only code:** UAMMD, about 40k lines of `.cuh` with heavy Thrust and
   cuFFT use, did not finish in an hour.
7. **Template / member errors in translated library code:** finufft, libSGM.

The held-out program batches mostly measure single programs of a few hundred lines, where cu2sycl
matches 77-81 of 100. Whole repositories add build-system flags, mixed languages, vendored dependencies
and large header-only template code. None of these eight got through.

## Build integration (harness)

cu2sycl has no build-system integration, so the harness supplies one (`bench/realproj/cxshim.py`, set out
in the PREREG):
- **CMake:** compiler and linker launchers.
- **Make:** `nvcc`/`gcc` shims in `PATH`.

Both redirect every compile of a repository source to its translation, built with DPC++. Before the
real projects it was checked on two synthetic projects (CMake with the CUDA language, separable
compilation and cuBLAS; and a Makefile project), and both pass their tests with CUDA and SYCL.

Two harness gaps showed up on the first real run and were fixed before the second. Both fixes are
uniform rules, and the affected projects (mcx, GPUJPEG, finufft) were rebuilt:
1. Plain C files that cu2sycl did not translate were being compiled as C++. They now go to the real C
   compiler, as the PREREG's "everything else runs the real tool" intends.
2. CUDA sources generated at configure time (finufft's templated spreaders) had no translation. The
   shim now runs cu2sycl on such a file when it is compiled.

Neither fix turned a project into a pass. The first run's failures in the other projects (gunrock,
pbrt-minus, libSGM) were translator errors and are unchanged.

Not done:
- **No keep-going build:** a `make -k` build to count every compiling translation unit would have
  overrun the compute limit.
- **No SYCLomatic comparison:** it was not part of this suite.

## Development set, rerun after tuning

Everything above is the pre-registered result and stays as it was. After it, these eight
repositories were used as a **development set**: their failures were studied and the translator was
tuned on them. The numbers below are therefore not a held-out result.

- Translator: `nightly` at `a0bd885` (2026-11-20). Same toolchains, the same pinned commits and the
  same test commands as above, on one L4.
- Two build routes:
  - **Harness:** the pre-registered shim (`bench/realproj/cxshim.py`), as in the result above.
  - **cu2sycl-cc:** cu2sycl's own build integration (CMake toolchain file, or `nvcc`/`gcc` shims for
    Make), which did not exist at pre-registration.
- "Tests passed" counts the SYCL build's cases that pass, out of the CUDA reference cases in the
  table above.

| project | harness: SYCL build | harness: tests passed | cu2sycl-cc: SYCL build | cu2sycl-cc: tests passed |
|---|---|---|---|---|
| fixstars/libSGM | yes | 60 of 60 | yes | 60 of 60 |
| CESNET/GPUJPEG | no: the shim links `gpujpegtool` without the SYCL runtime | not run | yes | 3 of 4 (`unittests` open: an out-of-bounds write in the preprocessor kernel) |
| fangq/mcx | no: the translated `.cpp` beside each `.cu` makes `make` use its C++ rule, without the project's `-D` flags | not run | yes | 87 of 87 (one check, "2d disk source with Lambertian direction", is borderline on native CUDA too and fails on some runs of either build) |
| flatironinstitute/finufft | no | not run | no | not run |
| gunrock/gunrock | no | not run | no (build time limit) | not run |
| w3ntao/pbrt-minus | no | not run | no | not run |
| NVlabs/tiny-cuda-nn | no (its bundled `fmt` library) | not run | no (its bundled `fmt` library) | not run |
| RaulPPelaez/UAMMD | no | not run | no | not run |

Summary: through `cu2sycl-cc`, 3 of 8 build and run their tests. libSGM and mcx pass all their
reference cases, and GPUJPEG passes 3 of 4. Through the pre-registered harness, 1 of 8 builds
(libSGM, all 60 cases pass). The harness failures of GPUJPEG and mcx are in the shim, not in
the translation; the same translations build and run through `cu2sycl-cc`.
