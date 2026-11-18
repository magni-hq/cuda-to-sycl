# Catalog of open-source LLM CUDA kernels

Survey for the cu2sycl LLM-kernel benchmark (`bench/llmk`). Target GPU: NVIDIA L4
(Ada, sm_89, 58 SMs, 24 GB). Every source is pinned in [`sources.json`](sources.json)
(repo, commit, date, licence) and cloned under `$LLMK_SRC` (default `../llmk-src`).
The per-repository feature counts at the end come from
[`scan_features.py`](scan_features.py) (number of files that use each feature).

Legend for **sm_89**: ✓ runs on L4 as shipped; ✓ sm80 path: the kernel has an
Ampere code path that Ada runs; ✗ sm90+: needs Hopper/Blackwell hardware
(wgmma, TMA, tcgen05, clusters) and is out of scope on an L4.

Priority (P1 > P2 > P3) weighs real-world use (vLLM, SGLang, TensorRT-LLM,
HF TGI, llama.cpp, bitsandbytes deployments) and how many distinct CUDA
techniques a kernel adds to the benchmark.

## In-scope kernels

| # | kernel (driver dir) | source | CUDA features | sm_89 | prio |
|---|---|---|---|---|---|
| 1 | `vllm_rmsnorm`: rms_norm, fused_add_rms_norm, per-head QK norm | vLLM `csrc/layernorm_kernels.cu` | cub::BlockReduce, packed half2/bf162 vector struct, `c10::Half`/`BFloat16` (torch/headeronly), `__CUDA_ARCH__` | ✓ | P1 |
| 2 | `vllm_rotary`: rotary_embedding (NeoX + GPT-J) | vLLM `csrc/pos_encoding_kernels.cu` | templated on `IS_NEOX`, `__ldg`, c10 types | ✓ | P1 |
| 3 | `vllm_activation`: silu_and_mul, gelu_and_mul, gelu_tanh_and_mul | vLLM `csrc/activation_kernels.cu` | 128-bit packed loads, `__ldg`, device function templates | ✓ | P1 |
| 4 | `vllm_cache`: reshape_and_cache, reshape_and_cache_flash | vLLM `csrc/cache_kernels.cu` | paged KV-cache scatter, fp8 KV option | ✓ | P1 |
| 5 | `vllm_paged_attention`: paged_attention v1 / v2 (flash-decoding style split + reduce) | vLLM v0.10.2 `csrc/attention/` (removed from vLLM main in favour of FlashAttention/FlashInfer back ends) | warp shuffles, dynamic shared memory, `__shfl_xor_sync` reductions, vector dtypes (`dtype_float16.cuh` uses inline PTX for half→float) | ✓ | P1 |
| 6 | `vllm_moe`: topk_softmax (MoE router), moe_align_block_size | vLLM `csrc/moe/` (topk_softmax from TensorRT-LLM) | cub BlockReduce, warp-level arg-max, shared-memory histograms, atomics | ✓ | P1 |
| 7 | `vllm_quant`: static/dynamic per-token FP8 (e4m3) and INT8 quant | vLLM `csrc/quantization/w8a8/` | `__nv_fp8_e4m3`, cub BlockReduce, vectorized loads | ✓ | P1 |
| 8 | `vllm_gptq`: GPTQ 4-bit GEMM (exllama-derived `q_gemm`) | vLLM `csrc/quantization/gptq/q_gemm.cu` | half2 arithmetic (`__hfma2`, `__hadd2`), LUT dequant, `atomicAdd(half2)` | ✓ | P1 |
| 9 | `vllm_awq`: AWQ 4-bit GEMM | vLLM `csrc/quantization/awq/gemm_kernels.cu` | inline PTX `mma.sync.m16n8k16`, `ldmatrix`, `lop3` dequant | ✓ | P1 |
| 10 | `marlin`: Marlin FP16×INT4 GEMM | IST-DASLab `marlin/marlin_cuda_kernel.cu` | inline PTX `mma.sync`, `ldmatrix`, `cp.async` (+ cache hints, `createpolicy`), `lop3`, multistage pipeline, global barrier via `ld.global.acquire` | ✓ sm80 path | P1 |
| 11 | `bnb_4bit`: NF4/FP4 blockwise quant/dequant, 4-bit GEMV (`kgemm_4bit_inference_naive`) | bitsandbytes `csrc/kernels.cu` | cub BlockLoad/Store/Reduce, warp shuffles, LUT dequant, `__ldg` | ✓ | P1 |
| 12 | `flashinfer_decode`: single + batch paged decode attention | FlashInfer `include/flashinfer/attention/decode.cuh` | `cp.async` pipelines (`cp_async.cuh`), vectorized `vec_t`, warp/CTA merge of partial softmax states, header-only templates | ✓ | P1 |
| 13 | `flashinfer_prefill`: single prefill attention (FA2 algorithm) | FlashInfer `include/flashinfer/attention/prefill.cuh` | inline PTX `mma.sync` (`mma.cuh`), `ldmatrix` (+trans), `cp.async`, swizzled smem (`permuted_smem.cuh`) | ✓ sm80 path | P1 |
| 14 | `flashinfer_misc`: RMSNorm / fused add RMSNorm, RoPE, top-p sampling | FlashInfer `norm.cuh`, `pos_enc.cuh`, `sampling.cuh` | cub BlockScan/BlockReduce, `vec_t`, warp shuffles | ✓ | P2 |
| 15 | `flash_attn2`: FlashAttention-2 forward (+ split-KV flash-decoding) | Dao-AILab `csrc/flash_attn/src/flash_fwd_kernel.h` | CUTLASS 3 / CuTe (`TiledMma`, `SM80_16x8x16`, `SM75_U32x4_LDSM_N`, `SM80_CP_ASYNC`), heavy templates | ✓ sm80 path | P1 |
| 16 | `apex_layernorm`: fused LayerNorm / RMSNorm forward | NVIDIA Apex `csrc/layer_norm_cuda_kernel.cu` | Welford in warps, `__shfl_sync`, dynamic shared memory | ✓ | P2 |
| 17 | `megatron_softmax`: scaled masked softmax, scaled upper-triangular (causal) masked softmax | Apex `csrc/megatron/` (Megatron-LM's fused kernels now live in Apex) | warp-per-row softmax, compile-time `log2_elements`, `__shfl_xor_sync` | ✓ | P2 |
| 18 | `causal_conv1d`: causal depthwise conv1d forward + decode update | Dao-AILab `causal-conv1d/csrc/` | cub BlockLoad/BlockStore, vectorized 16-byte loads, static switches | ✓ | P2 |
| 19 | `mamba_scan`: selective scan forward | state-spaces `mamba/csrc/selective_scan/` | cub BlockScan with custom scan op, BlockLoad/Store, complex templates | ✓ | P2 |
| 20 | `exllamav2_qgemm`: EXL2 / GPTQ quantized GEMM | turboderp `exllamav2_ext/cuda/q_gemm*.cuh` | half2 math, `__shfl`, LUT dequant, `atomicAdd(half2)` | ✓ | P2 |
| 21 | `awq_gemv`: AWQ GEMV (decode) | MIT-HAN `llm-awq/awq/kernels/csrc/quantization/gemv_cuda.cu` | warp reductions, half2 dequant | ✓ | P2 |
| 22 | `ft_mmha`: decoder masked multi-head attention | FasterTransformer `kernels/decoder_masked_multihead_attention/` (ancestor of TensorRT-LLM's MMHA) | huge template dispatch, inline PTX conversions, `__shfl_xor_sync`, vector types | ✓ | P2 |
| 23 | `trtllm_misc`: RMSNorm/LayerNorm + per-token int8 quant | TensorRT-LLM `cpp/tensorrt_llm/kernels/` | cub, `__nv_bfloat162`, fp8 | ✓ | P3 |
| 24 | `sglang_jit`: RMSNorm / RoPE / activation JIT kernels | SGLang `python/sglang/kernels/jit/csrc/elementwise/` | header-only, vector types | ✓ | P3 |
| 25 | `unit_ptx`: from-scratch PTX semantics probe (not an upstream kernel) | this repo | mma f16/bf16/s8, ldmatrix (+trans), cp.async zfill, prmt/lop3/shfl | ✓ | test |

### Status

All in-scope kernels have a driver in `bench/llmk/` and pass on both builds, with these exceptions.

- **Not driven:**
  - `trtllm_misc`: no driver yet. Its techniques (`__nv_bfloat162`, fp8, per-token int8 quant) are
    exercised by `vllm_quant` and `vllm_moe`; vLLM's topk_softmax is itself taken from TensorRT-LLM.
  - `sglang_jit`: these kernels are compiled at run time through TVM-FFI/DLPack and need C++20.
    SGLang's ahead-of-time attention and sampling kernels come from FlashInfer, which is driven
    (`flashinfer_decode`, `flashinfer_prefill`, `flashinfer_misc`).
- **`ft_mmha` bf16 with rotary:** at the pinned commit FasterTransformer's bf16
  `write_smem_transpose` overloads are empty, so NeoX rotary on bf16 fails the reference in the nvcc
  build as well; bf16 is driven without rotary, fp16 with and without.
- **Marlin with large M:** the multi-slice (`par > 1`) cases fail the CPU-reference check in the nvcc
  build as well as the translation. They are excluded from the comparison; the small-M cases run.

Per-case results and the cases still below 0.95× CUDA are in [`bench/results/llmk.md`](../results/llmk.md).

## Covered by other sessions (results by reference)

| kernels | where |
|---|---|
| llama.cpp **ggml-cuda** (166 kernels: mmq, mmvq, fattn tile/vec/mma, rms_norm, rope, softmax, ...) | `bench/ggml`, `bench/results/ggml*.json`: full `test-backend-ops` 20,485/20,485 on L4; llama-bench tg128 0.89×, pp512 0.55× CUDA (tensor-core prefill gap owned by the llama.cpp session) |
| **llm.c** (`llmc/*.cuh`, `dev/cuda/*.cu`: layernorm, attention, matmul, adamw, gelu, fused classifier) | owned by the llm.c bug-hunt session (`cu2sycl-ext-llmc`); not duplicated here |

## Out of scope on an L4 (Hopper/Blackwell only) or no CUDA kernels

| project | reason |
|---|---|
| **DeepGEMM** | FP8 GEMMs written for sm_90a/sm_100a: wgmma, TMA, `tcgen05`, clusters; no sm_80/89 path at the pinned commit |
| **ThunderKittens** | the kernels in the repository target H100/B200 (wgmma/TMA); the headers carry `KITTENS_AMPERE` warp-level tiles, but no Ampere/Ada LLM kernel ships at the pin |
| **FlashAttention-3** (`hopper/`) | wgmma + TMA, sm_90 only (FA2 above is the sm_80/89 path) |
| FlashInfer `attention/hopper*`, `blackwell/`, `sm120/`, CUTLASS MLA | sm_90+/sm_120 code paths; the sm_80 paths are benchmarked instead |
| vLLM CUTLASS 3.x kernels (`cutlass_w8a8` sm90/sm100, machete, `cutlass_w4a8`, nvfp4) | sm_90+ CUTLASS collectives |
| TensorRT-LLM `trtllmGenKernels`, FMHA cubins | prebuilt cubins, not source |
| **xFormers** | at the pinned commit the memory-efficient attention kernels are gone: xFormers dispatches to FlashAttention / PyTorch SDPA (only `nvcc_info.cu`, `pt_stable_utils.cu` remain) |
| **Medusa**, **EAGLE** | speculative-decoding heads written in PyTorch; no CUDA sources (tree-attention masks and verification run as PyTorch ops) |
| **AutoGPTQ** | archived (2025); its exllama/exllamav2/Marlin kernels are copies of the projects above; the original `quant_cuda_kernel.cu` (VecQuant4MatMul) is superseded and not benchmarked |
| **AutoAWQ** | archived; its kernels are the llm-awq kernels (rows 9, 21) |

## Feature counts per pinned repository

Files using each feature (`.cu/.cuh/.h/.hpp/.inl`, sparse checkouts of the kernel directories):

| repo | files | mma.sync | ldmatrix | cp.async | wmma | inline asm | cutlass | cute | cub | coop groups | wgmma (sm90) | TMA (sm90) | tcgen05 (sm100) | fp8 | bf16 | torch ext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoGPTQ | 38 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| DeepGEMM | 57 | 0 | 1 | 1 | 0 | 8 | 36 | 24 | 0 | 1 | 9 | 1 | 14 | 10 | 26 | 0 |
| FasterTransformer | 174 | 1 | 0 | 0 | 0 | 9 | 5 | 0 | 8 | 1 | 0 | 0 | 0 | 32 | 67 | 1 |
| TensorRT-LLM | 872 | 28 | 22 | 35 | 0 | 144 | 83 | 52 | 28 | 27 | 9 | 66 | 19 | 193 | 298 | 9 |
| ThunderKittens | 99 | 1 | 1 | 4 | 0 | 24 | 0 | 0 | 0 | 0 | 4 | 12 | 9 | 18 | 11 | 2 |
| apex | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 31 |
| bitsandbytes | 20 | 3 | 2 | 0 | 0 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| causal-conv1d | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| cutlass | 838 | 21 | 6 | 39 | 10 | 70 | 720 | 280 | 0 | 0 | 9 | 6 | 7 | 48 | 39 | 0 |
| exllamav2 | 85 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13 |
| flash-attention | 115 | 0 | 0 | 1 | 0 | 3 | 7 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 51 | 3 |
| flashinfer | 359 | 8 | 25 | 19 | 0 | 97 | 99 | 76 | 11 | 28 | 13 | 16 | 4 | 81 | 98 | 0 |
| llm-awq | 37 | 4 | 3 | 2 | 0 | 8 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 11 | 26 |
| llm.c | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 9 | 0 |
| mamba | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 1 | 3 |
| marlin | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pytorch (torch/headeronly) | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 5 | 48 |
| vllm | 323 | 4 | 4 | 10 | 1 | 50 | 46 | 26 | 10 | 9 | 3 | 4 | 5 | 74 | 113 | 140 |
| vllm-0.10.2 | 191 | 4 | 5 | 3 | 0 | 22 | 39 | 22 | 10 | 1 | 3 | 0 | 0 | 48 | 63 | 82 |

(FlashAttention-2 reaches `mma.sync`/`ldmatrix`/`cp.async` through CuTe atoms in CUTLASS, so its own files count few.)

## Method notes

- Kernels are called from their original sources, byte for byte. For PyTorch extensions only the
  binding layer is removed (`#include <torch/...>` lines of the extension API and the host wrapper
  functions that take `torch::Tensor`, cut at a recorded line); the PyTorch header-only types
  (`torch/headeronly`: `c10::Half`, `BFloat16`, `Float8_e4m3fn`) are vendored from a pinned
  PyTorch commit so the kernels are instantiated with the same types as in production. Each staged
  copy has a `PROVENANCE.json` with the upstream sha256 and the removed lines.
- Drivers reproduce the launch configuration of the stripped host wrapper (grid, block, template
  arguments, dynamic shared memory) and check results against a CPU reference.
