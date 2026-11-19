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

Qwen2.5-0.5B-Instruct q4_0, `llama-bench -ngl 99` (flash attention auto), `-p 512 -n 0` and
`-p 0 -n 128`, 5 repetitions per run and 3 runs per variant, interleaved; each figure is the
median of the 15 samples. The oneMKL column is the final build (this branch merged with
main); the kernel-GEMM column is the same translation before the merge, measured in the
same session as a native run of 5,197 / 132.2 t/s.

| | native ggml-sycl | cu2sycl, cuBLAS -> oneMKL | cu2sycl, cuBLAS -> SYCL GEMM kernel |
|---|---:|---:|---:|
| pp512 (t/s) | 5,178 | **6,509 (1.26x)** | 2,035 (0.39x) |
| tg128 (t/s) | 132.2 | **120.9 (0.91x)** | 120.4 (0.91x) |
| Perplexity, WikiText-2, 40 x 512 | 15.8747 ± 0.4656 | 15.8754 ± 0.4657 | 15.8744 ± 0.4656 |

The perplexities agree to the fourth digit. For reference, the nvcc CUDA build on the L4
gave 15.919 ± 0.467 at the same settings (another GPU and other matmul paths).

### test-backend-ops

Each backend against the CPU backend, one `test-backend-ops -b <dev> -o <OP>` process per op
(125 ops, so an abort loses only that op). Counts are the cases each backend reports as
supported, so the totals differ between backends.

| | native ggml-sycl | cu2sycl (final, oneMKL) |
|---|---:|---:|
| passed / supported cases | 18,195 / 18,203 | **16,066 / 16,066** |
| failing cases | 8: SIGMOID 4, GROUP_NORM, PAD_REFLECT_1D, ROLL, HARDSIGMOID | 0 |
| aborts | ADD, MUL_MAT, MUL_MAT_ID, CPY, SET_ROWS (`f8_e4m3` cases: "unsupported type", although the backend reports them supported); FLASH_ATTN_EXT (access violation on an `f8_e4m3` K case) | FLASH_ATTN_EXT vector-kernel cases (see the open issue) |
| how the aborting op is counted | rerun with `-p "^(?!.*f8_e4m3)"` | rerun with `-p "^(?!.*kv=(256\|512\|...\|32768),nb=[12],)"`, which leaves out 856 cases native runs |

The core LLM ops pass on both: MUL_MAT 2,427 / 2,427 native and 2,688 / 2,688 cu2sycl,
MUL_MAT_ID 1,154 / 1,154 and 1,042 / 1,042, FLASH_ATTN_EXT 4,387 / 4,387 (without f8 K/V)
and 3,493 / 3,493 (without the vector-kernel cases).

### Qwen2.5-7B-Instruct q4_0

Qwen's own GGUF (`qwen2.5-7b-instruct-q4_0-0000{1,2}-of-00002.gguf`, revision `bb5d59e`),
same settings, 3 repetitions x 2 interleaved runs (median of 6):

| | native ggml-sycl | cu2sycl, cuBLAS -> oneMKL |
|---|---:|---:|
| pp512 (t/s) | 380.1 | **841.6 (2.21x)** |
| tg128 (t/s) | 20.7 | **17.5 (0.85x)** |
| Perplexity, WikiText-2, 40 x 512 | 6.9541 ± 0.1852 | 6.9539 ± 0.1852 |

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
   prefill was at 0.39x. The cuBLAS shim's GEMM entry point (its oneMath seam) now calls
   `oneapi::mkl::blas::column_major::gemm` / `gemm_batch` (or oneMath's identical
   `oneapi::math` API) for strided GEMMs with host scalars, the vendor GEMM as cuBLAS is on
   NVIDIA; pointer-array batches, device-pointer scalars and overlapping or broadcast
   batches keep the kernel. pp512 2,035 -> 6,549 t/s.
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

- **Decode (tg128, 0.91x on 0.5B, 0.85x on 7B).** Token generation is mostly matrix-vector
  work (`mul_mat_vec_q`) plus small kernels. Not profiled here; the two likely causes are
  that the translated kernels keep CUDA's 32-wide warps (they are warp-synchronous, so
  cu2sycl requires sub-group size 32) where ggml-sycl uses 16 on Intel, and that ggml-sycl
  reorders q4_0 weights for its own matrix-vector kernel. Neither follows from the CUDA
  source.
- **Prefill (pp512, 1.26x on 0.5B, 2.2x on 7B).** At compute capability 7.2 ggml dequantizes
  the weights to f16 and runs cuBLAS GEMMs for large batches, and those now run in oneMKL
  (XMX). Without the oneMKL backend the same GEMMs run cu2sycl's portable kernel and
  prefill is 0.39x.

## Reproducing

The scripts that drove the Windows machine are not in the repository (they contain its
access details); the commands above are the whole build. `intel_arc.json` has every
llama-bench sample, the perplexities and the per-op test-backend-ops counts.
