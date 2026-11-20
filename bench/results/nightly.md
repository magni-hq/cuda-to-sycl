# Nightly changelog

Development on the `nightly` branch: small, tested changes pushed as they land. `main` is the stable
branch. Each entry: date, commit, what changed, test status.

## 2026-11-19 — libSGM integration-test timeout: diagnosis (no code change yet)

- libSGM (development-set repository) builds with SYCL. Its own gtest suite on an L4, each test suite
  run alone with a 90 s limit: 48 tests pass, none fail; `CostAggregationTest` (all cases) and
  `IntegrationTest.RandomU8` do not finish (the integration test calls cost aggregation).
- The GPU sits at 100 % while they hang, so the hang is in device code, not on the host.
- Likely cause: the path-aggregation kernels shuffle within 16-lane groups using partial masks
  (`__shfl_up_sync(mask, ...)`, `mask = group bits << group offset`), and the two groups of a warp can
  take different paths. A translation that shuffles across the whole 32-lane sub-group (full mask)
  then waits for lanes that never arrive. Next: honour the partial mask in `__shfl_*_sync` on NVPTX.

## 2026-11-19 — milestone: libSGM passes its full test suite

- Partial-mask warp operations are honoured on NVPTX (`__shfl*_sync`, `__ballot_sync`, `__any_sync`,
  `__all_sync`, `__syncwarp` with a mask other than all lanes): 52c0151. This was the libSGM hang.
- libSGM (development set) on an L4: all 67 gtest tests pass, through the frozen harness and through
  `cu2sycl-cc` (its CMake toolchain).
- Checks at a40b312: CPU suite 866 passed, 2 skipped; GPU suite 148/148 translated programs on the
  L4; ggml build check 150/150 objects, 0 failed. The native-CUDA reference failures of 8 test
  programs are expected (listed with reasons in `tools/modal_gpu_programs.py`): f90573b.
- `cu2sycl-cc` and C sources (a40b312 to 5e3f056): C files that call CUDA are translated and compiled
  as C++, with C linkage for the project's C functions; plain C files see C versions of CUDA's type
  headers; the CMake toolchain and the make shims route C compiles through the driver; `-fopenmp`,
  debug info and fast math keep their nvcc meaning. With these, GPUJPEG and mcx build with
  `cu2sycl-cc`:
  - GPUJPEG: 3 of 4 ctest tests pass (`test-colors`, `regression`, `quality`); `unittests` aborts
    with an illegal address in `test_chroma_filter` (under investigation).
  - mcx: 86/87, plus 1 that is flaky on CUDA too. That test, "2d disk source with Lambertian
    direction", requires at least 70 % absorbed; native CUDA gives 70.05-70.32 % over 7 seeds and the
    SYCL build 69.95-70.35 %, so it fails intermittently on both: not a cu2sycl failure.
