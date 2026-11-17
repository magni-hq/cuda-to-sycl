# LLM kernels through cu2sycl (NVIDIA L4, 620.70.06)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Median of 25 timed batches per case; variants run back to back in one container, order alternating per round (best round kept).

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| awq_gemv | 0/6 | nan | nan |
| marlin | 0/0 | nan | nan |
| unit_ptx | 8/8 | 0.997 | nan |
| vllm_awq | 8/8 | 1.005 | 0.915 |
| vllm_gptq | 0/9 | nan | nan |
| vllm_rmsnorm | 14/14 | 0.758 | 0.566 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio (CUDA/cu2sycl) |
|---|---|---|---:|---:|---:|
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✗ (build failed) | 9.33 | – | – |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✗ (build failed) | 27.55 | – | – |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✗ (build failed) | 26.46 | – | – |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✗ (build failed) | 15.77 | – | – |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✗ (build failed) | 50.48 | – | – |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✗ (build failed) | 53.08 | – | – |
| marlin | – | CUDA: build failed | | | |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | mma_throughput | ✓ | 516.44 | 518.14 | 0.997 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 16.90 | 16.87 | 1.002 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 46.46 | 43.96 | 1.057 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 57.13 | 54.90 | 1.041 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 22.90 | 23.91 | 0.958 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 61.92 | 62.30 | 0.994 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 70.52 | 64.88 | 1.087 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 130.80 | 142.97 | 0.915 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 650.58 | 650.23 | 1.001 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✗ (build failed) | 9.49 | – | – |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✗ (build failed) | 23.56 | – | – |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✗ (build failed) | 23.90 | – | – |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✗ (build failed) | 50.98 | – | – |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✗ (build failed) | 167.78 | – | – |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✗ (build failed) | 152.34 | – | – |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✗ (build failed) | 157.70 | – | – |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✗ (build failed) | 628.39 | – | – |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✗ (build failed) | 85.17 | – | – |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.45 | 2.97 | 0.826 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.51 | 3.06 | 0.821 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.23 | 12.61 | 0.574 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 264.92 | 277.07 | 0.956 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.46 | 3.08 | 0.800 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.21 | 12.73 | 0.566 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.84 | 3.93 | 0.723 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.83 | 3.83 | 0.739 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.46 | 16.24 | 0.645 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 570.03 | 564.23 | 1.010 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.72 | 3.83 | 0.709 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 570.03 | 562.17 | 1.014 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.67 | 3.17 | 0.842 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 54.47 | 94.15 | 0.579 |
