# Prefill on the translated ggml-cuda backend (NVIDIA L4)

Qwen2.5-0.5B-Instruct q4_0, `llama-bench -ngl 99` (flash attention auto),
nvcc CUDA backend vs cu2sycl's translation built with DPC++ 7.2 for sm_89
(`--cuda-arch 720`). All variants ran in one L4 container (driver 610.57).
Raw numbers: `ggml_prefill.json`. Reproduce with
`ggml_modal.py::build_cu2sycl --variant <name>` and
`ggml_modal.py::perf --variants cuda,<name> --ppl-chunks 40`, then
`perf_report.py _work/perf_<tag>.json`.

| | CUDA | translated, before | after |
|---|---:|---:|---:|
| pp512 (t/s) | 33,172 | 3,853 (0.12x) | **18,410 (0.55x)** |
| tg128 (t/s) | 374 | 326 (0.87x) | 334 (0.89x) |
| Perplexity, WikiText-2, 40 x 512 | 15.919 ± 0.467 | 15.876 ± 0.466 | 15.875 ± 0.466 |
| test-backend-ops MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT | | | 8,096 / 8,096 |

## Where the prefill time goes

nsys kernel times per pp512 run (ms), grouped by ggml kernel. SYCL kernel
names are the kernel-lambda types, which carry the ggml launcher name
(`perf_report.py` maps them).

| kernel | CUDA | before | GEMM on tensor cores | + native half2 (after) |
|---|---:|---:|---:|---:|
| matmul: cuBLAS shim GEMM (translated) / tensor-core `mul_mat_q` (CUDA) | 8.27 | 112.92 | 12.45 | 10.82 |
| flash attention: `fattn-tile` (translated) / `fattn-mma` (CUDA) | 0.92 | 9.90 | 11.25 | 5.27 |
| q4_0 → f16 dequantize and f16/f32 converts around the GEMM | | 4.36 | 4.70 | 4.56 |
| quantize_mmq_q8_1 | 0.70 | | | |
| everything else (mmvq for the output row, glu, add, rope, rms_norm, set_rows) | 2.28 | 2.86 | 3.08 | 2.99 |
| **GPU total** | **12.17** | **130.04** | **31.48** | **23.64** |

Why the translation takes these paths: at `--cuda-arch 720` ggml sees a
Volta-class device with fp16 tensor cores but no Turing MMA, so for batches of
64+ tokens `ggml_cuda_should_use_mmq` sends quantized matmuls to cuBLAS
(dequantize to f16, GEMM, convert back), and `ggml_cuda_get_best_fattn_kernel`
picks the SIMT tile kernel. CUDA on sm_89 uses tensor-core MMQ and the MMA
flash-attention kernel instead.

Forcing MMQ instead (`-DGGML_CUDA_FORCE_MMQ`, dp4a MMQ) was measured too: the
matmuls take 70.5 ms per run (pp512 5,571 t/s), better than the old shim GEMM
but far behind the tensor-core GEMM, so cuBLAS stays the right path.

## Changes

1. **Tensor-core GEMM in the cuBLAS shim** (`cu2sycl/cublas.hpp`). f16 and bf16
   GEMMs run a `joint_matrix` kernel on the CUDA backend (DPC++ lowers it to
   wmma/mma on NVPTX): 16x16x16 fragments, fp32 accumulators, 64x64 or 64x128
   tiles per four sub-groups, k slices staged through local memory with the
   next slice prefetched into registers. A one-time probe kernel reads the
   device-compiled `__SYCL_CUDA_ARCH__`; other devices, sm < 70 (sm < 80 for
   bf16) and `CU2SYCL_BLAS_TC=0` keep the portable kernel. GEMM time per
   prefill run 112.9 → 12.5 ms; with the 64x128 tile 10.8 ms.
2. **Native half2 arithmetic on NVPTX** (`cu2sycl/fp16.hpp`). `half2` `+ - *`
   and `__hfma2` converted each element to float and back; on NVPTX they now
   use a `<2 x half>` vector (add/sub/mul/fma.rn.f16x2). Results are
   bit-identical. The fp16 flash-attention tile kernel went from 11.3 to 5.3 ms.
3. **Plain `nd_item` for warp kernels launched with 1-D blocks** (translator)
   and a division-free 1-D-block path in `cu2sycl::warp_item`. Correct and
   tested, but it does not change ggml: device helpers such as
   `warp_reduce_sum` link almost every warp kernel into one item component,
   and some of those kernels use 2-D blocks, so ggml's rms_norm and
   quantize_q8_1 keep `warp_item`. Their tg128 cost is unchanged (34 ms vs 28 ms
   for CUDA per run).

GEMM check (`ggml_modal.py::gemm`, `harness/gemm_check.cu`, µs per call, L4):

| shape (m x n x k) | cuBLAS | tensor-core shim | portable shim |
|---|---:|---:|---:|
| 4096 x 512 x 4096, f16 → f32 | 237 | 435 | 5,118 |
| Qwen QKV 896 x 512 x 896, f16 out | 21 | 26 | 256 |
| Qwen FFN up 4864 x 512 x 896, f16 out | 63 | 110 | 1,351 |
| Qwen FFN down 896 x 512 x 4864, f16 out | 62 | 119 | 1,367 |
| f32 Sgemm 2048 x 512 x 2048 (unchanged) | 314 | 976 | 976 |

Results match cuBLAS (max |diff| 0.074 at |C| ≤ 176, f16 outputs included).

## What is left (pp512, per run)

* GEMM 10.8 ms vs CUDA's MMQ 9.0 ms (incl. fixup and q8_1 quantize), plus
  4.6 ms of dequantize/convert kernels that only the cuBLAS path needs.
  The remaining GEMM gap to cuBLAS is about 1.8x on the FFN shapes
  (no double-buffered local memory, no ldmatrix, fixed tile shapes).
* Flash attention: tile kernel 5.3 ms vs MMA kernel 0.9 ms. Closing this
  needs ggml's `mma.cuh` (ldmatrix / mma.sync) on tensor cores, i.e.
  translating at `--cuda-arch` ≥ 750 with an NVPTX inline-asm or
  joint_matrix mapping.
* Host overhead: wall time per run is 27.8 ms vs 23.6 ms of kernels
  (CUDA: 15.4 vs 12.2).
* Decode (tg128) is unchanged at 0.89x: mul_mat_vec_q 187 vs 163 ms,
  quantize_q8_1 23.5 vs 19.0 ms, flash-attention tile (14.4 ms) where CUDA
  uses the vec kernel (11.8 ms).

Side finding: on the host, DPC++'s `float → sycl::half` conversion is not
correctly rounded near and below 2^-14 (seen while writing
`tests/programs/fp16_half2_ops.cu`, whose reference now rounds by hand).
Device conversions are exact.
