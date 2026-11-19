# Closing the gap: ggml-cuda translated at sm_89 (NVIDIA L4)

Qwen2.5-0.5B-Instruct q4_0, `llama-bench -ngl 99`, nvcc CUDA backend vs cu2sycl's
translation built with DPC++ 7.2 for sm_89. All variants ran in one L4 container.
Raw numbers: `ggml_gap_final.json` (final), `archive/ggml_gap_sm89{e,g,h,i}.json` (steps).
`perf-final` is the first translation (sm_72 policy, cuBLAS shim on tensor cores,
[`archive/ggml_prefill.md`](archive/ggml_prefill.md)).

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

## Third round: `sm89t` (perf/ggml-gap after merging main 3a680e0)

nvcc CUDA, the previous build (`sm89p`) and `sm89t` in one L4 container per
model (`ggml_r3_q05.json`, `ggml_r3_q4km.json`, `ggml_r3_q6k.json`); GPU time is
nsys kernel time per llama-bench run, perplexity WikiText-2 40 x 512.

| | CUDA | sm89p | **sm89t** |
|---|---:|---:|---:|
| Qwen2.5-0.5B Q4_0 pp512 (t/s) | 32,312 | 28,463 (0.88x) | **30,728 (0.95x)** |
| pp512 GPU time per run | 12.22 ms | 14.16 ms (0.86x) | **13.10 ms (0.93x)** |
| tg128 (t/s) | 334 | 346 | **354** |
| tg128 GPU time per run | 213.4 ms | 225.9 ms (0.945x) | **224.1 ms (0.952x)** |
| perplexity | 15.9190 | 15.9394 | **15.9190** |
| Llama-3.1-8B Q4_K_M pp512 (t/s) | 3,140 | 2,881 (0.92x) | **2,974 (0.95x)** |
| pp512 GPU time per run | 155.4 ms | 167.5 ms (0.93x) | **163.0 ms (0.953x)** |
| tg128 (t/s) | 49.5 | 48.7 | **48.9 (0.99x)** |
| tg128 GPU time per run | 1890.0 ms | 1924.1 ms | **1918.6 ms (0.985x)** |
| perplexity | 7.2983 | 1,208,922 (wrong) | **7.2998** |
| Llama-3.1-8B Q6_K pp512 (t/s) | 2,504 | 2,229 (0.89x) | **2,373 (0.95x)** |
| pp512 GPU time per run | 194.1 ms | 216.5 ms (0.90x) | **203.7 ms (0.953x)** |
| tg128 (t/s) | 37.5 | 36.9 | **36.9 (0.99x)** |
| tg128 GPU time per run | 2498.5 ms | 2539.2 ms | **2537.8 ms (0.985x)** |
| perplexity | 7.1551 | 7.1552 | **7.1576** |
| test-backend-ops, all ops | 20,539 pass | 20,539 / 20,539 | **20,539 / 20,539** |
| MUL_MAT with subnormal fp16 K-quant scales (`mm_check`) | 0 failing | 12 failing | **0 failing** |

The 0.5B tg128 wall clock varies between containers more than its GPU time
(sm89t is faster than CUDA in this one); the GPU time is the stable measure.
Prefill flash attention is now level with nvcc (0.96 vs 0.98 ms per run incl.
nvcc's fixup kernel; it was 1.73 ms).

What changed in this round (items 9-12 below): flash attention's stream-K grid,
16-byte-aligned dynamic shared memory, and the f16 flush-to-zero fix that makes
Q4_K_M correct. Dropping the flush (`-fgpu-flush-denormals-to-zero`) shows no
measurable speed cost: sm89t's 0.5B prefill (13.10 ms) is within the spread of
the same code with the flag (12.91-13.27 ms across containers).

## Llama-3.1-8B: first measurement (held out until then; no longer held out)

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
bug that test-backend-ops' MUL_MAT shapes do not catch (item 12 below). The
fix and everything after it were made knowing these results, so Llama-3.1-8B
is no longer a held-out model; the third-round table above is a re-measurement,
not a held-out result.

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

9. **Kernel arguments that are template-ids stay whole in CUDA API calls**
   (third round). `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k<A, B, C>,
   threads, smem)` was split at the template-id's commas; ggml's flash-attention
   launcher then passed `DV` as the block size and `ncols1` as the shared memory,
   the estimate said 32 blocks per SM and the stream-K grid was ~16x nvcc's (1,856
   vs 116 blocks for pp512). Prefill flash attention 1.73 -> 0.96 ms per run.
10. **Occupancy of the compiled kernel.** The runtime's occupancy call now runs
   the kernel's launch stub in query mode and asks DPC++ (`max_num_work_groups`,
   the CUDA driver's occupancy calculator) about the compiled kernel, so registers
   and static shared memory count; it used to estimate from the block size alone.
11. **16-byte-aligned dynamic shared memory.** `extern __shared__` memory comes
   from DPC++'s work-group scratch memory (`.extern .shared .align 128`) instead
   of a `local_accessor` (`.align 4`), so LLVM and ptxas can form vector shared
   loads as nvcc gets (MMQ: 0 -> 16 LDS.128; nvcc 80).
12. **No f16 flush-to-zero.** The build glue passed clang's
   `-fgpu-flush-denormals-to-zero` as the counterpart of nvcc's `--ftz=true`, but
   nvcc flushes only floats, while on NVPTX the clang flag also emits
   `mul.ftz.f16x2` and `cvt.ftz.f32.f16`. Real K-quant weights store subnormal
   fp16 block scales (3,064 of 65,536 blocks in Llama-3.1-8B's blk.0.attn_q), so
   ggml's Q4_K MMQ kernels for batches of 32+ produced wrong results. Found by
   diffing per-op outputs against nvcc (`bench/ggml/op_trace.cpp`) and replaying
   the first wrong op with its real operands (`bench/ggml/mm_check.cpp`); guarded by
   `ggml_modal.py::mm_check` (subnormal-scale Q4_K/Q5_K cases), the GPU test
   `tests/programs/fp16_subnormal.cu` and `tests/test_build_flags.py`.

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
