# Closing the gap: ggml-cuda translated at sm_89 (NVIDIA L4)

Qwen2.5-0.5B-Instruct q4_0, `llama-bench -ngl 99`, nvcc CUDA backend vs cu2sycl's
translation built with DPC++ 7.2 for sm_89. All variants ran in one L4 container.
Raw numbers: `ggml_gap_final.json` (final), `ggml_gap_sm89{e,g,h,i}.json` (steps).
`perf-final` is the first translation (sm_72 policy, cuBLAS shim on tensor cores,
`ggml_prefill.md`).

| | CUDA | first translation (sm_72) | now (sm_89) |
|---|---:|---:|---:|
| pp512 (t/s) | 31,617 | 17,496 (0.55x) | **27,698 (0.88x)** |
| pp512 GPU time per run | 12.55 ms | 24.35 ms | **14.72 ms (0.85x)** |
| tg128 (t/s) | 375 | 324 | **357 (0.95x)** |
| tg128 GPU time per run | 213.9 ms | 249.2 ms | **226.7 ms (0.94x)** |
| Perplexity, WikiText-2, 40 x 512 | 15.919 ± 0.467 | 15.875 ± 0.466 | 15.939 ± 0.468 |
| test-backend-ops, all ops | 20,539 pass | 20,485 pass | **20,539 / 20,539 pass** |

Ollama v0.40.16 (llama.cpp b12177), qwen2.5:0.5b Q4_K_M, `ollama_modal.py::run`,
one container (`ollama.json`):

| | CUDA, stock build | CUDA, same build options | translated |
|---|---:|---:|---:|
| eval (t/s) | 334 | 307 | **289 (0.94x)** |
| prompt eval (t/s) | 25,142 | 32,002 | 27,919 (0.87x) |

"Same build options" leaves out what the translation does not have: CUDA graphs
and NCCL. The chat answer matches CUDA's; the longer free-form answer differs in
wording, as expected when matmuls take different numeric paths.

**llama.cpp's own SYCL backend on NVIDIA** cannot be built at this commit: its CMake
accepts only Intel GPUs (`ggml_modal.py::native_sycl_configure`, same DPC++,
`ggml_native_sycl_nvidia.json`):

```
CMake Error at ggml/src/ggml-sycl/CMakeLists.txt:4 (message):
  GGML_SYCL_TARGET: Invalid target, the supported options are [INTEL]
```

So there is no hand-written SYCL number for this GPU and commit; the feasibility
study (README section 2) compares individual ggml-sycl kernels compiled for NVPTX
by the harness instead.

## Held-out models (measured once, no tuning before or between runs)

Same build as the tables above (`sm89p`, main 6b58473; current main 2f4be6e does
not build ggml-cuda, see below), same llama.cpp commit and options, nvcc CUDA vs
cu2sycl in one L4 container per model, `ggml_modal.py::perf --model ...`
(`ggml_heldout_q4km.json`, `ggml_heldout_q6k.json`). Models from
bartowski/Meta-Llama-3.1-8B-Instruct-GGUF; sha256 in `ggml_heldout_models.json`.
Perplexity: WikiText-2, 40 x 512.

| Llama-3.1-8B-Instruct | CUDA | cu2sycl | ratio |
|---|---:|---:|---:|
| Q4_K_M pp512 (t/s) | 2,988 | 2,709 | 0.91x |
| Q4_K_M pp512 GPU time per run | 163.97 ms | 177.98 ms | 0.92x |
| Q4_K_M tg128 (t/s) | 48.8 | 47.8 | 0.98x |
| Q4_K_M tg128 GPU time per run | 1915.8 ms | 1953.4 ms | 0.98x |
| Q4_K_M perplexity | 7.2983 | **1,208,922 (wrong)** | |
| Q6_K pp512 (t/s) | 2,549 | 2,260 | 0.89x |
| Q6_K pp512 GPU time per run | 188.72 ms | 214.41 ms | 0.88x |
| Q6_K tg128 (t/s) | 37.7 | 37.2 | 0.99x |
| Q6_K tg128 GPU time per run | 2490.9 ms | 2531.7 ms | 0.98x |
| Q6_K perplexity | 7.1551 | 7.1552 | |
| test-backend-ops MUL_MAT, GET_ROWS (all types) | | 2,915 / 2,915 | |

Qwen2.5-0.5B Q4_0 with the same build (top table): pp512 0.88x (GPU 0.85x),
tg128 0.95x (GPU 0.94x). Speed holds up on the 8B model (decode closer to
CUDA, prefill similar), but the Q4_K_M model's output is wrong: a correctness
bug that test-backend-ops' MUL_MAT shapes do not catch. Anything changed after
this measurement means these two models are no longer held out.

## What changed (all generic: translator, runtime or build flags)

1. **Translate at the device's own arch (`--cuda-arch 890`).** ggml's tensor-core
   paths are inline PTX (`mma.sync`, `ldmatrix`, `movmatrix`, `cp.async`), and
   DPC++ compiles inline PTX for NVPTX unchanged. Needed: `__cvta_generic_to_shared`
   (runtime `ptx.hpp`), the item argument for `obj.member()` calls that share a
   name with a free function, and no duplicate `#pragma unroll` after ggml's
   `#    pragma unroll` spelling. Quantized matmuls now run ggml's tensor-core
   MMQ and attention the MMA kernel, as with nvcc; the runtime reports compute
   capability 8.9, so Ollama needs no arch-list workaround.
2. **Inlining like nvcc.** `__forceinline__` became plain `inline`, the translated
   `__global__` body was a separate function called from the launch lambda, and
   higher-order helpers (`ggml_cuda_unroll<N>{}(lambda)`) stayed calls. Each kept
   arrays and the item on the stack: MMQ used 80-110 registers + 104-360 B of stack
   (nvcc: 170-250 registers, none), and MMA flash attention read a stack tile with
   a misaligned 8-byte load (test-backend-ops abort). All are `always_inline` now
   (merged with main's `_inline_device` rule, which also covers `operator()` and
   name-recursive templates). MMQ 24.4 -> 9.9 ms per pp512 run.
3. **`warp_item` keeps CUDA's grid.** Kernels with warp operations were relaunched
   1-D with the grid flattened too, so every thread divided its linear group id
   back into x/y/z (2-3 integer divisions in the prologue of 183 of 389 ggml
   launches). `cu2sycl::warp_nd_range` flattens only the block.
4. **`--use-fast-math`** (ggml-cuda builds with nvcc `-use_fast_math`): `expf`,
   `powf`, `sinf`, ... in device code become `sycl::native::*`, and the glue adds
   `-ffp-contract=fast` and float flush-to-zero for device code. rope 609 -> 144
   SASS instructions (nvcc: 154).
5. **Device dp4a/dp2a** are the PTX instructions (`ptx.hpp`), and the device
   unroll threshold is raised (`-mllvm -unroll-partial-threshold=300`; NVPTX
   otherwise allows a quarter of the usual partial/runtime unrolling).
6. **No driver query per launch.** `cu2sycl::stream()` asked the default queue
   `ext_oneapi_empty()` (a driver query) before checking whether the stream is
   blocking; ggml's streams are non-blocking. With it, decode was 238 t/s on the
   same GPU time; without it 343.

7. **`__launch_bounds__` become `.maxntid` / `.minnctapersm`** (second round).
   The translator dropped them, so ptxas had no occupancy target. DPC++ 7.2 has
   no lambda attribute for either, but a functor can carry both: the
   `max_linear_work_group_size<T>` kernel property gives `.maxntid` and
   `[[intel::min_work_groups_per_cu(B)]]` on its `operator()` gives
   `.minnctapersm`. Launches of bounded kernels go through
   `cu2sycl::bounded<Tag, D>(lambda)`. `Tag` is a local struct whose bounds are
   evaluated in the device pass only (they can depend on `__CUDA_ARCH__`), and both
   the wrapper's `operator()` and the lambda are `always_inline`. Without that,
   the kernel body went back to the stack (MMQ 0 → 368 B), which first made the
   bounds look harmful. Effect per run: decode mul_mat_vec_q 179.4 → 171.8 ms,
   flash-attention vec 15.5 → 12.4 ms; prefill MMQ 9.6 → 8.9 ms. `.maxntid` alone
   changes nothing measurable; `-DCU2SYCL_LAUNCH_NO_MIN_BLOCKS` drops the min-blocks
   part.
8. **dp4a/dp2a through clang's NVVM builtins** when available (inline asm is a
   convergent call).

Tried without effect: `[[intel::kernel_args_restrict]]` on all-`__restrict__`
kernels (USM pointers are generic address space, so loads never become
`ld.global.nc`; casting to the global space did not change that either). Also
tried: unrolling ggml's mul_mat_vec_q block loop 2x as nvcc does, first with
`#pragma unroll 2`, then in the translated source. The pragma is ignored: LLVM
allows no remainder loop when the body holds convergent calls
(`-Rpass-analysis=loop-unroll`, via `ggml_modal.py::compile_remarks`). The source
unroll made no difference (179.6 ms either way), so it was removed.

## Where the time goes now

pp512 (ms per run): MMQ 9.35 vs 8.52 (nvcc, incl. its fixup kernel), MMA flash
attention 1.79 vs 0.75, quantize_mmq_q8_1 0.94 vs 0.72, and small elementwise
kernels (glu, add, rope) about 1.2x each.

tg128 (ms per run): mul_mat_vec_q 171.9 vs 162.9, flash-attention vec 12.4 vs
11.9 incl. combine, quantize_q8_1 21.2 vs 19.4, rms_norm 10.3 vs 9.5, rope 7.2 vs
6.4.

Tools for this (run on the L4 through `ggml_modal.py::diag_cmd`):
`cubin_usage.py` (registers/stack per kernel), `ncu_cmp.sh` (Nsight Compute
metrics, translated vs nvcc), `sass_hist.sh` / `sass_dump.sh` (SASS opcode mix).
