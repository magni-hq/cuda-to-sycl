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
    with an illegal address in `test_chroma_filter` (open: see the 2026-11-20 entry).
  - mcx: 86/87, plus 1 that is flaky on CUDA too. That test, "2d disk source with Lambertian
    direction", requires at least 70 % absorbed; native CUDA gives 70.05-70.32 % over 7 seeds and the
    SYCL build 69.95-70.35 %, so it fails intermittently on both: not a cu2sycl failure.

## 2026-11-20 — GPUJPEG `unittests` crash: open (time-boxed)

GPUJPEG built with `cu2sycl-cc` passes `test-colors`, `regression` and `quality`; `unittests` aborts.
What is known:
- `compute-sanitizer` (memcheck) reports one error: an invalid 1-byte global write at `0xffffffff`
  in `gpujpeg_preprocessor_raw_to_comp_kernel` instantiated for interleaved `GPUJPEG_444_U8_P012`
  input, JPEG colour space in and out, and every sampling-factor template argument
  `GPUJPEG_DYNAMIC` (16): the run-time sampling kernel. The driver logs a matching MMU fault at page
  `0xfffff000`. The error is sticky, so it surfaces at the next runtime call, a
  `cudaMemcpy` in `test_chroma_filter`; that test is the one that runs this configuration (37×21
  image, 3 bytes of row padding, 4:2:0 / 4:2:2 / 4:4:0 / 4:1:1).
- Not integer division by zero: in that kernel, components with a sampling factor of 0 would compute
  `x % 0` and `x / 0`, but on the L4 nvcc and cu2sycl give the same results (`x % 0 == x`,
  `x / 0 == 0xffffffff`), so both builds would take the same path there.
- Not a struct-layout mismatch between the test and the library: the internal structs hold only
  pointer-sized CUDA handles, and both are translated in one project.
- Still unknown: whether the SYCL build selects the dynamic kernel where CUDA uses a precompiled one,
  or passes it different component data. Diagnostics that print the component data from both
  builds did not run (setup errors in the diagnostic, not in cu2sycl).

Next step: a standalone reproducer of only that kernel and configuration (the kernel's source, the
37×21 padded interleaved input, each subsampling case), run with nvcc and with cu2sycl under
`compute-sanitizer` with `-lineinfo`, comparing the launch geometry, dynamic shared-memory size and
the component data passed in.

## 2026-11-20 — pbrt-minus: translation errors fixed; blocked by device recursion

pbrt-minus (development set) now gets through translation. The only compile errors left are
DPC++'s "SYCL kernel cannot call a recursive function" (5 call sites). Fixed on the way, each with a
unit test (13cab71 to 8acd18e):
- A call `obj.f(...)` reaches a member function `f`, not a same-named function-pointer member of
  another struct. A vendored GUI library's `filter` member gave every `evaluate` an `nd_item`
  parameter that the call sites lacked.
- `cuda::std::visit` over several variants, without exceptions.
- `C::` dropped from member declarations inside class `C`: nvcc accepts that extra qualification,
  clang does not.
- `sycl::is_device_copyable` for class templates (`SquareMatrix<N>`, `Bounds3<T>`) and for classes
  that hold them by value (`Transform`).
- `SYCL_EXTERNAL`:
  - added on `static` member function declarations;
  - kept off host-only functions that share a device function's name;
  - kept off functions in unnamed namespaces.
- `<cuda/atomic>` maps to a new `cuda_atomic.hpp` (`cuda::atomic`, `cuda::atomic_ref` on SYCL
  atomics). It used to reach the real CUDA headers, whose `cuda::std::pair` broke later uses.
- A kernel's name used as a data member in another file (`filter->r`) is not the kernel's address.
- Unqualified `min`/`max` in host code become `cu2sycl::min`/`max` unless a free function or a macro
  visible in that file has the name.

GPU programs added: `variant_visit_multi`, `cuda_atomic_counter` (both pass with nvcc and cu2sycl).

What is left is the program itself. `MegakernelPathIntegrator::evaluate_Li_volume` traces both
branches of a dielectric hit recursively, and `evaluate_specular_albedo_sample` (G-buffer)
recurses as well. CUDA allows recursion in device code; SYCL does not. Making pbrt-minus build
needs those two functions rewritten as loops with an explicit stack, which is beyond what the
translator does automatically. The CUDA reference render (64 spp, bit-identical across two runs)
is on the volume for when that is done.

## 2026-11-20 — nightly build at d6e33c3

Merged `nightly-llmk-curand` (7 commits):
- Translation: implicit arguments for constructors of class templates; a header without CUDA
  that includes `.cu`/`.cuh` files is now translated.
- Runtime speed: half and bf16 comparisons as one float compare; floating-point warp reductions
  as an xor butterfly; Philox (cuRAND) state stays in registers.
- Docs: llmk results with the router fixes, open cases with Nsight Compute findings and a
  Marlin repeat (bench/llmk/README.md).

Skipped `nightly-llmk-router`: its five commits are the same patches as the first five of
`nightly-llmk-curand` (now merged), but on an older base, and merging it conflicts in
bench/llmk/README.md. Nothing in it is missing from nightly; left on origin for its owner to
delete.

Tests on d6e33c3:
- pure-Python: 738 passed (152 WSL tests deselected)
- CPU-device suite (Modal): 888 passed, 2 skipped
- GPU programs on L4 (Modal): 151/151 translated programs OK
- ggml-cuda build check: not run (Saturdays only)

## 2026-11-21 — nightly build at 1d45709

No branches merged. The only `nightly-*` branch on origin is `nightly-llmk-router`. Its five
commits are already on nightly as patch-identical commits (`git cherry` marks all five as
upstream), and merging it conflicts in bench/llmk/README.md. It is left on origin for its owner
to delete. No code changes since the 2026-11-20 build.

Tests on 1d45709:
- pure-Python: 738 passed (152 WSL tests deselected)
- CPU-device suite (Modal): 887 passed, 1 failed, 2 skipped. The failure was
  `test_program[no_exceptions_build]`, which hit the 180 s run timeout (rc=124) with no output.
  Re-run alone, it passed. The same code passed in the 2026-11-20 build, so this looks like a
  timeout under full-suite load, not a regression.
- GPU programs on L4 (Modal): 151/151 translated programs OK
- ggml-cuda build check (Saturday): translation OK. The DPC++ build of the translated backend
  stopped at the 6600 s ninja timeout with 138 of 150 objects compiled and 0 compile errors.
  The probe module built. The 12 remaining objects were not attempted, so this check is
  incomplete, not failed. It needs a re-run with more time (or a warm ccache) before the weekly
  main merge.

## 2026-12-16 — nightly build at f23bb0f

No branches merged. The only `nightly-*` branch on origin is still `nightly-llmk-router`. Its
five commits are already on nightly as patch-identical commits (`git cherry` marks all five as
upstream), and merging it conflicts in bench/llmk/README.md, so it was skipped again. It is left
on origin for its owner to delete. No code changes on nightly since the 2026-11-21 build; this
entry re-validates the same code.

Tests on f23bb0f:
- pure-Python: 738 passed (152 WSL tests deselected)
- CPU-device suite (Modal): 888 passed, 2 skipped (the `no_exceptions_build` timeout seen on
  2026-11-21 did not recur)
- GPU programs on L4 (Modal): 151/151 translated programs OK
- ggml-cuda build check: not run (Saturdays only). The last check (2026-11-21) was incomplete
  at the ninja timeout and still needs a full re-run before the next main merge.

## 2026-12-17 — nightly build at 3049f65

No branches merged. The only `nightly-*` branch on origin is still `nightly-llmk-router`. Its
five commits are already on nightly as patch-identical commits (`git cherry` marks all five as
upstream), and merging it still conflicts in bench/llmk/README.md, so it was skipped again and
left on origin for its owner to delete. No code changes on nightly since the 2026-11-21 build;
this entry re-validates the same code.

Tests on 3049f65:
- pure-Python: 738 passed (152 WSL tests deselected)
- CPU-device suite (Modal): 888 passed, 2 skipped
- GPU programs on L4 (Modal): 151/151 translated programs OK
- ggml-cuda build check: not run (Saturdays only). The last check (2026-11-21) was incomplete
  at the ninja timeout and still needs a full re-run before the next main merge.
