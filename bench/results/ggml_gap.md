# Closing the gap: ggml-cuda translated at sm_89 (NVIDIA L4)

Qwen2.5-0.5B-Instruct q4_0, `llama-bench -ngl 99`, nvcc CUDA backend vs cu2sycl's
translation built with DPC++ 7.2 for sm_89. All variants ran in one L4 container.
Raw numbers: `ggml_gap_sm89i.json` (final), `ggml_gap_sm89{e,g,h}.json` (steps).
`perf-final` is the previous translation (sm_72 policy, cuBLAS shim on tensor cores,
`ggml_prefill.md`).

| | CUDA | before (sm_72 policy) | now (sm_89) |
|---|---:|---:|---:|
| pp512 (t/s) | 32,677 | 18,232 (0.56x) | **27,296 (0.84x)** |
| tg128 (t/s) | 336 ± 15 | 314 | **343** |
| tg128 GPU time per run (ms) | 214.0 | 249.1 (0.86x) | **237.4 (0.90x)** |
| Perplexity, WikiText-2, 40 x 512 | 15.919 ± 0.467 | 15.875 ± 0.466 | 15.939 ± 0.468 |
| test-backend-ops, all ops | 20,539 pass | 20,485 pass | **20,539 / 20,539 pass** |

CUDA's tg128 is noisy in this container (± 15 t/s; other runs gave 358-379), so
the decode ratio to trust is the GPU-time one, 0.90x.

Ollama v0.40.16 (llama.cpp b12177), qwen2.5:0.5b Q4_K_M, `ollama_modal.py::run`,
one container (`ollama.json`):

| | CUDA, stock build | CUDA, same build options | translated |
|---|---:|---:|---:|
| eval (t/s) | 328 | 293 | **277 (0.94x)** |
| prompt eval (t/s) | 26,981 | 31,099 | 25,621 (0.82x) |

"Same build options" leaves out what the translation does not have: CUDA graphs
and NCCL. The previous translation reached 0.91x. Answers are sensible and the
chat answer matches CUDA's; the longer free-form answer differs in wording, as
expected when matmuls take different numeric paths.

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

Tried without effect: `[[intel::kernel_args_restrict]]` on all-`__restrict__`
kernels (USM pointers are generic address space, so loads never become
`ld.global.nc`; casting to the global space did not change that either).

## Where the time goes now

pp512 (ms per run): MMQ 9.9 vs 8.3 (nvcc, incl. its fixup kernel), MMA flash
attention 1.7 vs 1.0, quantize_mmq_q8_1 0.92 vs 0.70.

tg128 (ms per run): mul_mat_vec_q 179.4 vs 162.9 (executes 1.29x nvcc's
instructions at 71% vs 80% of DRAM bandwidth; nvcc unrolls its block loop 2x and
keeps more loads in flight), flash-attention vec 15.6 vs 11.9 incl. combine
(79 vs 122 registers, 1.3x per launch), quantize_q8_1 21.2 vs 19.5.

Tools for this (run on the L4 through `ggml_modal.py::diag_cmd`):
`cubin_usage.py` (registers/stack per kernel), `ncu_cmp.sh` (Nsight Compute
metrics, translated vs nvcc), `sass_hist.sh` / `sass_dump.sh` (SASS opcode mix).
