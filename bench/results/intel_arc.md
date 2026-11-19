# llama.cpp on an Intel Arc B390: ggml-sycl vs cu2sycl's translation of ggml-cuda

This compares two SYCL backends of llama.cpp on one Intel GPU:

- **native**: llama.cpp's own hand-written SYCL backend (`ggml-sycl`, `-DGGML_SYCL=ON`,
  `GGML_SYCL_TARGET=INTEL`), which Intel maintains for its GPUs;
- **cu2sycl**: llama.cpp's CUDA backend (`ggml-cuda`) translated to SYCL by cu2sycl and
  compiled for Intel (`spir64`), loaded into the same llama.cpp in place of `ggml-cuda`.

It is Intel-vs-Intel SYCL. There is no CUDA reference on this machine; the NVIDIA L4
comparison with nvcc is in [ggml_gap.md](ggml_gap.md). On the L4, ggml-sycl could not be
built (its CMake accepts only Intel targets at this commit), which is why this comparison
runs here.

## Summary

**Native ggml-sycl is faster than cu2sycl's translation on this GPU.** Its default
(fp32) build, the one the official release ships, decodes faster on both models (0.5B
tg128 132 vs 121 t/s, 7B 20.7 vs 17.5); its F16 build, the fastest native configuration
and the baseline below, is also faster at prefill (cu2sycl reaches 0.79x / 0.86x of it at
pp512 and 0.90x / 0.84x at tg128). Only against the default fp32 build is cu2sycl ahead,
and only at prefill (6,491 vs 5,185 t/s on the 0.5B), because its cuBLAS GEMMs run in
oneMKL in f16. Results are numerically equal (perplexity matches to the fourth decimal).

Why native wins: it is written for Intel GPUs. Decode is dominated by the quantized
matrix-vector products, and native runs them as ESIMD kernels over weights it reorders
for Intel's memory layout. The translated `mul_mat_vec_q` is ggml's CUDA kernel, built for
32-lane warps; at 32 lanes on Xe3 it needs 96-128 registers per thread, which halves
occupancy (39% vs 79%) and multiplies L3 traffic (146 M requests against 7 M for the
native kernel on the output projection). At prefill the gap is ggml-cuda's portable
FlashAttention tile kernel (ggml's fast path is NVIDIA tensor-core code) against native's
oneDNN attention, plus extra f16 conversions. cu2sycl is a general CUDA translator, not an
Intel-tuned backend, and this gap is the cost of running unmodified CUDA code; it is not
pursued further here. The opt-in `--sub-group-size 16` port option (below) closes part of
the decode gap, to 0.92x on the 7B.

## Setup

| | |
|---|---|
| GPU | Intel Arc B390 (Xe3, `intel_gpu_ptl_h`), laptop-class integrated GPU, 96 compute units |
| CPU / RAM | Intel Core Ultra X7 358H, 32 GB |
| OS / driver | Windows 11 Enterprise, Intel graphics driver 32.0.101.8356, Level Zero V2 adapter 1.13 |
| Compiler | Intel oneAPI DPC++/C++ 2026.2.0 (`icx`), oneMKL 2026.2, oneDNN 2026.1 (the installers llama.cpp's Windows SYCL CI uses), MSVC 14.44, CMake 3.31, Ninja 1.12 |
| llama.cpp | `c7518dbec59281c430ca5278ab4e60eadbc88b13` (same as the L4 runs) |
| Model | Qwen2.5-0.5B-Instruct q4_0 (`qwen2.5-0.5b-instruct-q4_0.gguf`, sha256 `7671c0c3…`, as on the L4) |

**One host build for both.** llama.cpp is built once, the way its Windows SYCL CI builds it
(`cl` for C, `icx` for C++), with `GGML_BACKEND_DL=ON`, so the GPU backend is a DLL that
ggml loads at start-up. The native variant runs that build with `ggml-sycl.dll`; the cu2sycl
variant runs the same executables, ggml-base and CPU backend with the translated
`ggml-cuda.dll` instead. Each variant runs from its own directory with only its own backend
DLL, so only one GPU backend is loaded.

```
cmake -S llama.cpp -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON ^
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF ^
  -DGGML_CPU=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON ^
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON ^
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_CURL=OFF
```

ggml-sycl's configure reports `GGML_SYCL_DNNL: yes`, `GGML_SYCL_SUPPORT_XMX: yes`,
`GGML_SYCL_F16: no` (the default), Level Zero API on, and links oneMKL; both variants are
JIT-compiled (`spir64`), as llama.cpp's own Windows SYCL release is.

**Translation.** cu2sycl from this branch, at `--cuda-arch 720`: device code takes ggml's
generic paths (no inline-PTX tensor-core MMA, `ldmatrix` or `cp.async`, which exist only
for NVIDIA), and the runtime reports compute capability 7.2, so the host side picks the
matching kernels. ggml-cuda is compiled by nvcc with `-use_fast_math`, so the translation
uses `--use-fast-math`.

```
python -m cu2sycl llama.cpp/ggml/src/ggml-cuda llama.cpp/ggml/src/ggml-common.h -o out ^
  --cuda-arch 720 --use-fast-math
cmake -S bench/ggml/backend -B build-cu2sycl -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CXX_COMPILER=icx -DCU2SYCL_OUT=out -DLLAMA_SRC=llama.cpp -DCU2SYCL_STUBS=stubs ^
  -DGGML_BASE_LIB=build-native/ggml/src/ggml-base.lib -DSYCL_TARGET=spir64 -DSYCL_ARCH= ^
  -DSYCL_CUDA_PATH= -DCU2SYCL_ONEMKL=ON -DSYCL_EXTRA_FLAGS=-w
ninja -C build-cu2sycl ggml-cuda
```

`CU2SYCL_ONEMKL=ON` sends the cuBLAS GEMMs ggml issues to oneMKL (below); without it they
run cu2sycl's portable SYCL GEMM kernel.

## Results

**Baseline.** The native backend was measured in four configurations at the same commit,
and the fastest is the baseline: ggml-sycl with `GGML_SYCL_F16=ON` (Intel's option for
prefill; ahead-of-time compilation for the GPU adds nothing). The official llama.cpp
release for this commit (`b12453`, `llama-b12453-bin-win-sycl-x64.zip`) runs the default
fp32 configuration and matches my fp32 build. F16 is also the like-for-like setting: at
compute capability 7.2 ggml-cuda already runs its quantized-weight GEMMs in f16
(`CUBLAS_COMPUTE_16F`).

**cu2sycl uses oneMKL for cuBLAS.** In the translated backend, the cuBLAS GEMMs ggml issues
run in oneMKL (`CU2SYCL_ONEMKL=ON`, `oneapi::mkl::blas::column_major::gemm`/`gemm_batch`):
cuBLAS calls mapped to the vendor BLAS, as cuBLAS is NVIDIA's. Every ggml kernel is
translated CUDA code.

`llama-bench -ngl 99` (flash attention auto), `-p 512 -n 0` and `-p 0 -n 128`; all six
variants interleaved, 3 rounds; medians of 15 samples (0.5B, 5 repetitions per round) or 9
(7B, 3 per round). Ratios are cu2sycl / native F16.

| | native ggml-sycl F16 (baseline) | cu2sycl (cuBLAS -> oneMKL) | ratio |
|---|---:|---:|---:|
| **Qwen2.5-0.5B q4_0** pp512 (t/s) | 8,239 | 6,491 | **0.79x** |
| tg128 (t/s) | 133.6 | 120.7 | **0.90x** |
| perplexity, WikiText-2, 40 x 512 | 15.8755 ± 0.4656 | 15.8754 ± 0.4657 | |
| **Qwen2.5-7B q4_0** pp512 (t/s) | 985.7 | 844.9 | **0.86x** |
| tg128 (t/s) | 20.8 | 17.5 | **0.84x** |
| perplexity, WikiText-2, 40 x 512 | 6.9535 ± 0.1852 | 6.9539 ± 0.1852 | |
| test-backend-ops, passed / supported | 18,194 / 18,203 | 16,066 / 16,066 | |

All variants (t/s, same runs):

| | native fp32 | official release b12453 (fp32) | native F16 | native F16, AOT `ptl_h` | Vulkan, release b12453 | cu2sycl |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B pp512 | 5,185 | 5,188 | 8,239 | 8,265 | 9,305 | 6,491 |
| 0.5B tg128 | 132.2 | 132.1 | 133.6 | 133.1 | 216.4 | 120.7 |
| 7B pp512 | 327 * | 383 | 986 | 984 | 853 | 845 |
| 7B tg128 | 20.7 | 20.7 | 20.8 | 20.8 | 23.8 | 17.5 |
| 0.5B perplexity | 15.8747 | | 15.8755 | | 15.8769 | 15.8754 |

\* 384 in its first round, 324-327 in the later two; the release binary's 383 is the fp32 figure.

Before the oneMKL mapping, the same translation ran its cuBLAS GEMMs in cu2sycl's portable
SYCL kernel: 0.5B pp512 2,035 t/s (0.25x of native F16), tg128 120.4. Vulkan is the fastest
backend on this GPU for small-model decode, by a wide margin.

**Build flags.**

| variant | configuration |
|---|---|
| host build (all SYCL variants share it) | `-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_CURL=OFF` |
| native fp32 | host build + `-DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL` (oneDNN and oneMKL found and used: `GGML_SYCL_DNNL: yes`, XMX on) |
| native F16 | + `-DGGML_SYCL_F16=ON` |
| native F16 AOT | + `-DGGML_SYCL_DEVICE_ARCH=ptl_h` |
| official release | `llama-b12453-bin-win-sycl-x64.zip` / `-vulkan-x64.zip` from the GitHub release, run as shipped |
| cu2sycl | `python -m cu2sycl ggml/src/ggml-cuda ggml/src/ggml-common.h --cuda-arch 720 --use-fast-math`; `bench/ggml/backend` with `-DCMAKE_CXX_COMPILER=icx -DSYCL_TARGET=spir64 -DSYCL_ARCH= -DSYCL_CUDA_PATH= -DCU2SYCL_ONEMKL=ON`, which adds `-fsycl -fsycl-targets=spir64 -fno-sycl-rdc -fsycl-id-queries-range=size_t /fp:precise -Xsycl-target-frontend -fno-strict-aliasing -Xsycl-target-frontend -ffp-contract=fast -Xsycl-target-frontend -fgpu-flush-denormals-to-zero` and links `MKL::MKL_SYCL::BLAS`; loaded as `ggml-cuda.dll` by the same host build |

All use oneAPI 2026.2 `icx`, oneMKL 2026.2, oneDNN 2026.1, JIT `spir64` unless noted.

### test-backend-ops

Each backend against the CPU backend, one `test-backend-ops -b <dev> -o <OP>` process per op
(125 ops, so an abort loses only that op). Counts are the cases each backend reports as
supported, so the totals differ between backends.

| | native F16 | native fp32 | cu2sycl |
|---|---:|---:|---:|
| passed / supported cases | 18,194 / 18,203 | 18,195 / 18,203 | **16,066 / 16,066** |
| failing cases | 9: SIGMOID 4, HARDSIGMOID 2, GROUP_NORM, PAD_REFLECT_1D, ROLL | 8: SIGMOID 4, GROUP_NORM, PAD_REFLECT_1D, ROLL, HARDSIGMOID | 0 |
| aborts | ADD, MUL_MAT, MUL_MAT_ID, CPY, SET_ROWS (`f8_e4m3` cases: "unsupported type", although the backend reports them supported); FLASH_ATTN_EXT (access violation on an `f8_e4m3` K case) | same | FLASH_ATTN_EXT vector-kernel cases (see the open issue) |
| how the aborting op is counted | rerun with `-p "^(?!.*f8_e4m3)"` | same | rerun with `-p "^(?!.*kv=(256\|512\|...\|32768),nb=[12],)"`, which leaves out 856 cases native runs |

The core LLM ops pass on all: MUL_MAT 2,427 / 2,427 native and 2,688 / 2,688 cu2sycl,
MUL_MAT_ID 1,154 / 1,154 and 1,042 / 1,042, FLASH_ATTN_EXT 4,387 / 4,387 (without f8 K/V)
and 3,493 / 3,493 (without the vector-kernel cases).

## What it took (all generic: translator, runtime or build flags)

The translation built for `spir64` and ran on the B390 at the first attempt after one
translator fix; the rest are correctness and performance fixes found by running it.

1. **Launch bounds in a generic lambda (translator).** The `__launch_bounds__` tag struct at
   a launch named the launch's template arguments; ggml's `concat.cu` launches from
   `[&](auto dim) { concat_non_cont<T, dim><<<...>>> }`, and a local class cannot use the
   enclosing lambda's parameter. The `<kernel>_lb_()` helper is now evaluated in the
   launch's scope into a `constexpr` variable the tag reads. This was a regression from the
   previous commit on main and broke the NVIDIA build of ggml-cuda as well.
2. **Each GPU listed once (runtime).** An Intel GPU is both a Level Zero and an OpenCL
   device, and the runtime listed both, so ggml found two "CUDA devices" and split the model
   across the same hardware. The device list is now the default device's backend only, as
   CUDA lists each GPU of its one driver once.
3. **IEEE floating point (build).** `icx` defaults to `-fp-model=fast`, which also assumes
   no infinities; nvcc's `-use_fast_math` does not. The translation is built with
   `/fp:precise` (`-fp-model=precise`) plus nvcc's fast-math pieces (`-ffp-contract=fast`,
   float flush-to-zero, `sycl::native` functions), as llama.cpp does for ggml-base.
4. **No strict aliasing in device code for non-NVPTX targets (build).** ggml type-puns
   (`top-k-mask.cu` reads a `half fill[8]` as one `int4`); under type-based alias analysis
   Intel's device compiler folded the read to undef and the `-inf` fill was never written
   (`TOP_K_MASK` 8/38 -> 38/38). The NVPTX build keeps clang's default.
5. **cuBLAS GEMMs on oneMKL (runtime).** At compute capability 7.2 ggml runs large-batch
   matmuls as dequantize + cuBLAS GEMM. cu2sycl's portable GEMM kernel has no XMX path, so
   prefill was at 0.25x of native F16. The cuBLAS shim's GEMM entry point (its oneMath seam) now calls
   `oneapi::mkl::blas::column_major::gemm` / `gemm_batch` (or oneMath's identical
   `oneapi::math` API) for strided GEMMs with host scalars, the vendor GEMM as cuBLAS is on
   NVIDIA; pointer-array batches, device-pointer scalars and overlapping or broadcast
   batches keep the kernel. 0.5B pp512 2,035 -> 6,549 t/s.
6. Smaller: Windows build of the backend module (ggml-base import library, no
   `--cuda-path` for non-NVPTX targets), and `CU2SYCL_LAUNCH_ERRORS=1` to print the SYCL
   runtime's reason when it rejects a launch.

None of these change the NVIDIA build's output except 1 (which restores it): 2 lists the
same devices on a single-backend NVIDIA system, 3 and 4 apply to `icx` / non-NVPTX targets
only, and 5 is off unless `CU2SYCL_USE_ONEMKL` / `CU2SYCL_USE_ONEMATH` is defined. Merging
main also needed one Windows fix: the runtime's weak C-ABI entry points (`cudaSetDevice`, ...
for untranslated C helpers) are per-object duplicates on COFF, so they are COMDAT inline
functions there.

NVIDIA check of this branch's translator (`--cuda-arch 890`, DPC++ 7.2, one L4 container,
`ggml_modal.py::build_cu2sycl` + `perf`): the translated backend builds (150/150 objects),
`test-backend-ops -o CONCAT,TOP_K_MASK,SOFT_MAX,ROPE,RMS_NORM,FLASH_ATTN_EXT` passes
5,510 / 5,510, and llama-bench gives pp512 32,615 vs nvcc's 36,205 t/s (0.90x) and tg128
374.5 vs 388.3 t/s (0.96x), in line with [ggml_gap.md](ggml_gap.md). The cu2sycl test
suite passes: the 600 translator unit tests, and the 112 semantic test programs built with DPC++
and run on the SYCL CPU device in a Modal container (1 skipped). `cublas_gemm` passes on the
B390 both with the GEMM kernels and through oneMKL.

## Open issue: the FlashAttention vector kernel on Windows / oneAPI 2026.2

The translated backend cannot launch ggml's `flash_attn_ext_vec` kernels (the FlashAttention
kernel for one or two query columns with a KV length that is a multiple of 256). The launch
is rejected with `No kernel named  was found` (an empty name) or, in other runs of the same
binary and case, `Kernel allocates work group scratch memory but an allocation size has not
been specified through the work_group_scratch_size property`; `test-backend-ops` then stops
at the first such case. The kernels compile cleanly (also ahead of time for `ptl_h`, where
IGC builds them), and the launch just before them in the same function (`mask_to_KV_max`)
works. Not the cause, each tried and ruled out: the launch-bounds kernel properties,
whole-program device linking (`-fsycl-rdc`), one head size per translation unit, a host-side
lambda in the same function, and MSVC identical-COMDAT folding (`/OPT:NOICF`). The same
kernels pass on the NVIDIA L4 (DPC++ 7.2, Linux). Both Qwen2.5 models (7:1 grouped-query attention)
run prefill, decode and perplexity to completion, so they do not reach this kernel and the
numbers above are unaffected; a model or batch shape for which ggml selects it would stop at
that launch. The FlashAttention count in the test table therefore leaves those cases out.

## Where the remaining gaps are

- **Decode (tg128, 0.90x on 0.5B, 0.84x on 7B against native F16).** Profiled with Intel's
  `unitrace` (device timing, per-call timeline and hardware counters) on the 7B decode:
  the q4_0 matrix-vector kernels of all 28 layers take the same time in both backends
  (cu2sycl 40.3 ms per token, native 39.5 ms). The whole gap is the output projection
  (152,064 x 3,584, q6_K): 14.7 ms per token in ggml-cuda's `mul_mat_vec_q` vs 4.7 ms in
  ggml-sycl's ESIMD kernel. Its counters show why: 146 M L3 requests per call vs 7 M,
  39% thread occupancy vs 79%. ggml-cuda's kernel loads 8- and 16-bit pieces of 2-byte-aligned
  quant blocks per lane, which NVIDIA coalesces across a warp, and on this GPU most of those
  loads miss L1. On the 0.5B it is the same kernel on the q8_0 output projection (4.6 vs
  2.8 ms per token). ggml-sycl avoids it with weight layouts reordered for Intel and ESIMD
  kernels, neither of which is in the CUDA source. With them off (`GGML_SYCL_ENABLE_OPT=0`,
  `GGML_SYCL_ENABLE_ESIMD=0`), native ggml-sycl's own portable SYCL kernels decode at
  104.3 t/s (0.5B) and 14.4 t/s (7B), so cu2sycl's translation is 1.16x and 1.22x faster
  than that path:

  | t/s, interleaved medians | native F16 | native F16, portable kernels only | cu2sycl |
  |---|---:|---:|---:|
  | 0.5B tg128 | 134.3 | 104.3 | 120.8 |
  | 7B tg128 | 20.8 | 14.4 | 17.6 |
  | 0.5B pp512 | 8,283 | 7,878 | 6,489 |
  | 7B pp512 | 952 | 963 | 849 |

  Tried without effect: IGC large register file (slower), 4 warps per row instead of
  ggml's Turing-table 2 for q6_K, IGC default load-cache policies, and a 4-byte `memcpy` in
  place of ggml's two 16-bit loads (much slower: the compiler splits it into byte loads).
  A ceiling probe for sub-group block loads was negative as well: using one 32-bit load per
  lane whenever a block happens to be 4-byte aligned (every other q6_K / q8_0 block; the
  check is uniform per warp) made decode slightly slower (0.5B 113 vs 121 t/s, 7B 17.3 vs
  17.6). Load width is not the limit; ESIMD's advantage comes with the reordered layout, in
  which each row's quants are contiguous, and that layout is not in the CUDA source.
- **Occupancy and sub-group size.** The translated `mul_mat_vec_q` compiles at SIMD32 with
  96-128 registers per thread (no spills); ggml-sycl's q4_0 matrix-vector kernel is SIMD16
  with 32. SIMD32 doubles the register cost of every value, so fewer hardware threads fit
  per vector engine (39% occupancy vs 79%). A hand-patched `mul_mat_vec_q` at 16-lane warps
  (the kernel is warp-size generic: ggml derives every per-warp quantity from
  `ggml_cuda_get_physical_warp_size()` and the host's `warpSize`, which it uses for HIP's
  64-wide wavefronts) passes test-backend-ops (MUL_MAT, n <= 8: 1,523 / 1,523) and gives:

  | decode t/s | translation (SG32) | SG16 | SG16, 2x warps per row | native F16 |
  |---|---:|---:|---:|---:|
  | 0.5B tg128 | 120.8 | 119.1 | 123.9 | 134.3 |
  | 7B tg64 | 17.6 | 19.2 | 18.2 | 20.8 |

  On the 7B the q6_K output projection drops from 14.7 to 10.3 ms (its L3 misses from 28 M
  to 7.4 M per call). ggml's nwarps table is tuned for 32-lane NVIDIA warps; doubling the
  warps per row helps the 0.5B at 16 lanes and costs the 7B, a ggml tuning matter that the
  translator leaves alone.

- **Prefill (pp512, 0.79x on 0.5B, 0.86x on 7B against native F16).** Per pp512 run on the
  7B (device time, `unitrace`):

  | | cu2sycl | native F16 |
  |---|---:|---:|
  | GEMM (oneMKL / oneDNN) | 199 ms | 216 ms |
  | q4_0 -> f16 dequantize | 204 ms | 175 ms |
  | f32 -> f16 / f16 -> f32 conversions | 77 ms (two kernels) | 33 ms (one) |
  | FlashAttention | 80 ms (ggml-cuda tile kernel, no XMX) | 18 ms (oneDNN SDPA) |
  | output projection mat-vec | 15 ms | 5 ms |

  The GEMM is not the gap (oneMKL is slightly faster than native's oneDNN path). The shim
  honours `CUBLAS_COMPUTE_16F`: f16 inputs, f16 output (`oneapi::mkl` hgemm), which is
  ggml-cuda's choice at this compute capability, and ggml-cuda then converts the f16 result
  back to f32 itself, the second conversion kernel. FlashAttention is ggml-cuda's
  non-tensor-core tile kernel, the path it takes on GPUs without NVIDIA MMA; native calls
  oneDNN's XMX attention.

## Port options: `--sub-group-size 16 --warp-size-symbol ...`

The 16-lane result is available as an opt-in translator feature, the same kind of thing a
HIP port does for 64-lane wavefronts. The user names the project symbols that mean the
warp width; the translator decides per kernel and switches a kernel to 16-lane sub-groups
only when it can show the kernel is generic in the width (`src/cu2sycl/warpwidth.py`):

* every lane-width-dependent construct below the kernel traces to `warpSize` or a declared
  symbol. Literal (or integer-macro) 32-lane shuffle widths, offsets or lanes, partial lane
  masks, full-mask comparisons, lane / warp arithmetic with 32 / 31 / 0x1f / 5-bit shifts,
  32-wide tiles, `__shared__` arrays sized 32 (one slot per 32-lane warp: they overflow at
  16 lanes), `static_assert`s on the width, and widths passed to warp functions that are not
  the width itself (`warp_reduce_max<np>` with `np = nwarps/ncols`, which grows as the warp
  shrinks) keep it at 32;
* device functions that fix the width are not shared with a 32-lane kernel; a template or
  function parameter used as a warp width is checked at each call against what that call
  binds;
* every host warp-size read that reaches the kernel's launch (through locals, host-function
  parameters and launch template arguments) reaches only kernels of that width.

The source of the planned kernels is then rewritten before translation (declared symbols and
`warpSize` become 16 in them, width-defaulted arguments are made explicit at their calls, the
host reads that feed their launches become 16); every other kernel keeps 32 lanes and gets a
`WARP-WIDTH` note naming the construct. Without the option the output is byte-identical to
the translator without the feature (all of ggml-cuda, checked with `diff -r`).

For ggml-cuda the symbol is `ggml_cuda_get_physical_warp_size` only. ggml's `WARP_SIZE`
macro is not purely the warp width: `dequantize_block_q8_0_f16` sizes its shared buffer as
`CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE`, where the 32 is the number of ints of block
scales, so declaring it made that kernel read short (q8_0 K/V and the q8_0 output projection
went NaN). With the function alone, 7 of ggml's 51 width-dependent kernels switch:
`mul_mat_vec_q`, `mul_mat_vec_f`, `mul_mat_vec_q_moe`, `cumsum_kernel`, `fwht_cuda`,
`quantize_mmq_few_q8_1` and `topk_moe_cuda`. The rest keep 32 lanes with a note: the norms
and softmax (`__shared__ float[32]` per-warp buffers), MMQ, MMF and the MMA FlashAttention
kernel (lane arithmetic with literal 32 in the MMA tile code), the FlashAttention tile kernel
(`warp_reduce_max<np>`), `quantize_q8_1` (`warp_reduce_max<QK8_1>`), and conv2d / conv3d,
the FlashAttention sparse-index kernel and top-k gather, which branch on particular widths
(`warp_size == 32 ? ... : ...`; at 16 lanes conv3d failed 138 of 292 test cases before that
rule existed).

A separate interleaved run of the three (3 rounds, medians; native F16 is the baseline):

| | native ggml-sycl F16 | cu2sycl | cu2sycl + port options (`--sub-group-size 16 --warp-size-symbol ggml_cuda_get_physical_warp_size`) |
|---|---:|---:|---:|
| 0.5B pp512 (t/s) | 8,259 | 6,489 (0.79x) | 6,460 (0.78x) |
| 0.5B tg128 (t/s) | 134.2 | 120.8 (0.90x) | 119.7 (0.89x) |
| 7B pp512 (t/s) | 1,011 | 849 (0.84x) | 852 (0.84x) |
| 7B tg128 (t/s) | 20.8 | 17.6 (0.85x) | **19.2 (0.92x)** |
| perplexity 0.5B / 7B | 15.8755 / 6.9535 | 15.8754 / 6.9539 | 15.8754 / 6.9539 |
| test-backend-ops | 18,194 / 18,203 | 16,066 / 16,066 | 16,066 / 16,066 |

Rechecked after merging main (2 interleaved rounds): zero-config 0.5B pp512 6,455 / tg128
120.3, 7B tg64 17.6; with the port options 0.5B pp512 6,421 / tg128 112.7, 7B tg64 19.4.
On the merged tree the options cost the 0.5B about 6% of decode while still gaining 10% on
the 7B, so they are a per-model choice, not a default. Perplexity 15.8754 for both;
SOFT_MAX, RMS_NORM, ROPE, CUMSUM, TOP_K, ARGSORT (1,472) and small-batch MUL_MAT (1,523)
all pass for both.

Checks: 17 unit tests of the planner (positive and negative cases), a warp-generic CUDA
program (`tests/programs/warp_generic.cu`) run translated both ways on the SYCL CPU device
in a Modal container (with the rest of the 114 test programs), and on the L4 the default
translation of this tree builds and passes `test-backend-ops -o CONCAT,TOP_K_MASK,
SOFT_MAX,ROPE,RMS_NORM,MUL_MAT,FLASH_ATTN_EXT` (8,198 / 8,198) with pp512 0.89x of nvcc.

## Scope: ggml's tensor-core paths on XMX

ggml-cuda's fast prefill paths (MMQ, `mmf`, and the MMA FlashAttention kernel) use PTX
`mma.sync` through its `mma.cuh` tile API: m16n8k16 (f16 -> f16/f32, bf16 -> f32,
s8 -> s32), m16n8k8 (f16, tf32), m16n8k32 and m8n8k16 (s8), m8n8k4 (Volta), with
`ldmatrix` / `movmatrix` to fill fragments. PTX defines which lane holds which element of
each fragment; SYCL's `joint_matrix` keeps its layout opaque. On this GPU `joint_matrix`
offers f16/bf16 M <= 8 (or 16/32 on newer combinations) x N16 x K16 at sub-group 16, so one
32-lane CUDA warp is two sub-groups.

Microbenchmark on the B390 (`m16n8k16`, f16 inputs, f32 accumulate, 6,144 work-groups):

| | TFLOP/s |
|---|---:|
| native `joint_matrix` (fragments stay in registers) | 58.8 |
| scalar FMA per lane (what the non-MMA kernels do) | 3.2 |
| PTX fragments marshalled through SLM into `joint_matrix` and back, per instruction | 1.6 |

Translating each `mma.sync` by itself (scatter the lane fragments to SLM, load
`joint_matrix` tiles, multiply, store, gather back, with barriers across the two
sub-groups) is slower than scalar code. XMX pays only when fragments stay in
`joint_matrix` form across a whole tile loop: an Intel implementation of ggml's `mma.cuh`
API (`tile<>`, `load_ldmatrix`, `mma`), with element-wise steps such as FlashAttention's
softmax done through `joint_matrix_apply` and its row/column coordinates. That is a
library port keyed to ggml's API rather than a translation rule, and it is not done here.

## Reproducing

The scripts that drove the Windows machine are not in the repository (they contain its
access details); the commands above are the whole build. `intel_arc.json` has every
llama-bench sample, the perplexities and the per-op test-backend-ops counts.
