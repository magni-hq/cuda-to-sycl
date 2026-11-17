# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Median of 25 timed batches per case; variants run back to back in one container, order alternating per round (best round kept).

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 0/8 | nan | nan |
| awq_gemv | 6/6 | 1.016 | 0.981 |
| bnb_4bit | 0/8 | nan | nan |
| causal_conv1d | 0/8 | nan | nan |
| exllamav2_qgemm | 0/0 | nan | nan |
| flashinfer_decode | 0/0 | nan | nan |
| flashinfer_misc | 0/0 | nan | nan |
| flashinfer_prefill | 0/0 | nan | nan |
| mamba_scan | 0/4 | nan | nan |
| marlin | 8/8 | 0.048 | 0.008 |
| megatron_softmax | 0/7 | nan | nan |
| unit_ptx | 8/8 | 0.997 | nan |
| vllm_activation | 9/9 | 0.953 | 0.835 |
| vllm_awq | 8/8 | 1.027 | 0.939 |
| vllm_cache | 9/9 | 0.670 | 0.209 |
| vllm_gptq | 0/9 | nan | nan |
| vllm_moe | 0/13 | nan | nan |
| vllm_paged_attention | 0/8 | nan | nan |
| vllm_quant | 10/10 | 0.546 | 0.312 |
| vllm_rmsnorm | 14/14 | 0.942 | 0.800 |
| vllm_rotary | 0/8 | nan | nan |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio (CUDA/cu2sycl) |
|---|---|---|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✗ (build failed) | 10.07 | – | – |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✗ (build failed) | 10.32 | – | – |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✗ (build failed) | 16.47 | – | – |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✗ (build failed) | 275.16 | – | – |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✗ (build failed) | 10.31 | – | – |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✗ (build failed) | 10.71 | – | – |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✗ (build failed) | 271.51 | – | – |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✗ (build failed) | 18.13 | – | – |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 9.93 | 9.63 | 1.031 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 28.61 | 28.31 | 1.011 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 27.34 | 27.05 | 1.011 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 16.74 | 16.36 | 1.024 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 52.66 | 50.77 | 1.037 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 53.97 | 55.03 | 0.981 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✗ (build failed) | 274.87 | – | – |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✗ (build failed) | 866.30 | – | – |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✗ (build failed) | 76.45 | – | – |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✗ (build failed) | 632.83 | – | – |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✗ (build failed) | 22.66 | – | – |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✗ (build failed) | 72.86 | – | – |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✗ (build failed) | 22.47 | – | – |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✗ (build failed) | 79.53 | – | – |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✗ (build failed) | 21.00 | – | – |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✗ (build failed) | 39.11 | – | – |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✗ (build failed) | 353.69 | – | – |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✗ (build failed) | 1403.90 | – | – |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✗ (build failed) | 45.80 | – | – |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✗ (build failed) | 397.93 | – | – |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✗ (build failed) | 3.17 | – | – |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✗ (build failed) | 13.86 | – | – |
| exllamav2_qgemm | – | CUDA: build failed | | | |
| flashinfer_decode | – | CUDA: build failed | | | |
| flashinfer_misc | – | CUDA: build failed | | | |
| flashinfer_prefill | – | CUDA: build failed | | | |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✗ (build failed) | 123.52 | – | – |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✗ (build failed) | 641.37 | – | – |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✗ (build failed) | 1239.04 | – | – |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✗ (build failed) | 7886.85 | – | – |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 12.01 | 1522.69 | 0.008 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 33.74 | 1570.80 | 0.021 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 37.32 | 1544.19 | 0.024 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 35.95 | 1547.36 | 0.023 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 12.59 | 1520.51 | 0.008 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ | 792.06 | 2455.57 | 0.323 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ | 407.30 | 1939.45 | 0.210 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ | 1860.61 | 3733.40 | 0.498 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✗ (build failed) | 47.30 | – | – |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✗ (build failed) | 581.29 | – | – |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✗ (build failed) | 578.22 | – | – |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✗ (build failed) | 2275.33 | – | – |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✗ (build failed) | 31.31 | – | – |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✗ (build failed) | 456.45 | – | – |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✗ (build failed) | 1729.54 | – | – |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan |
| unit_ptx | mma_throughput | ✓ | 518.49 | 520.19 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.92 | 4.08 | 0.961 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 4.01 | 4.21 | 0.954 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1503.23 | 1503.42 | 1.000 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.00 | 4.79 | 0.835 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1502.21 | 1501.95 | 1.000 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 32.54 | 32.54 | 1.000 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.49 | 4.63 | 0.969 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.63 | 3.79 | 0.957 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 28.79 | 31.57 | 0.912 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.46 | 17.17 | 1.133 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 50.30 | 45.93 | 1.095 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 63.85 | 55.93 | 1.142 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 22.58 | 23.44 | 0.963 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 64.25 | 65.09 | 0.987 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 66.70 | 71.00 | 0.939 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 140.56 | 143.20 | 0.982 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 650.24 | 653.97 | 0.994 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.75 | 3.33 | 0.828 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.69 | 3.25 | 0.830 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 35.32 | 27.87 | 1.267 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.12 | 5.04 | 1.213 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.85 | 5.31 | 0.536 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.67 | 276.47 | 0.209 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.42 | 36.56 | 0.258 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.52 | 3.90 | 0.904 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 235.52 | 238.59 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✗ (build failed) | 9.75 | – | – |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✗ (build failed) | 26.97 | – | – |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✗ (build failed) | 25.08 | – | – |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✗ (build failed) | 49.84 | – | – |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✗ (build failed) | 168.53 | – | – |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✗ (build failed) | 161.88 | – | – |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✗ (build failed) | 160.61 | – | – |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✗ (build failed) | 629.76 | – | – |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✗ (build failed) | 85.44 | – | – |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✗ (build failed) | 2.68 | – | – |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✗ (build failed) | 2.62 | – | – |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✗ (build failed) | 2.65 | – | – |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✗ (build failed) | 2.66 | – | – |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✗ (build failed) | 3.97 | – | – |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✗ (build failed) | 4.39 | – | – |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✗ (build failed) | 11.21 | – | – |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✗ (build failed) | 4.12 | – | – |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✗ (build failed) | 10.22 | – | – |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✗ (build failed) | 6.32 | – | – |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✗ (build failed) | 9.91 | – | – |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✗ (build failed) | 7.69 | – | – |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✗ (build failed) | 22.43 | – | – |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✗ (build failed) | 14.26 | – | – |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✗ (build failed) | 56.03 | – | – |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✗ (build failed) | 23.20 | – | – |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✗ (build failed) | 262.88 | – | – |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✗ (build failed) | 262.29 | – | – |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✗ (build failed) | 1045.50 | – | – |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✗ (build failed) | 385.84 | – | – |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✗ (build failed) | 275.31 | – | – |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.77 | 4.89 | 0.566 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 51.28 | 135.46 | 0.379 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.30 | 25.02 | 0.412 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 3.09 | 5.97 | 0.517 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 3.08 | 5.86 | 0.525 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 6.90 | 22.09 | 0.312 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 53.85 | 161.89 | 0.333 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.91 | 6.40 | 1.080 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.82 | 3.05 | 0.923 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 48.44 | 51.14 | 0.947 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.77 | 3.16 | 0.877 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.69 | 3.06 | 0.881 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.32 | 7.36 | 0.994 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 266.97 | 269.61 | 0.990 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.72 | 3.31 | 0.821 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.34 | 7.46 | 0.984 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 3.12 | 3.45 | 0.906 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.95 | 3.06 | 0.965 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.61 | 10.64 | 0.998 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 567.64 | 569.99 | 0.996 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.77 | 3.18 | 0.873 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 567.64 | 571.04 | 0.994 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 3.62 | 3.07 | 1.178 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 54.97 | 68.69 | 0.800 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✗ (build failed) | 3.07 | – | – |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✗ (build failed) | 3.14 | – | – |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✗ (build failed) | 12.20 | – | – |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✗ (build failed) | 162.13 | – | – |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✗ (build failed) | 3.68 | – | – |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✗ (build failed) | 161.96 | – | – |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✗ (build failed) | 3.36 | – | – |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✗ (build failed) | 162.99 | – | – |
