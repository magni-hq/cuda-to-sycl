# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.038 | 0.999 |
| awq_gemv | 6/6 | 1.027 | 0.987 |
| bnb_4bit | 8/8 | 0.976 | 0.928 |
| causal_conv1d | 8/8 | 0.996 | 0.923 |
| exllamav2_qgemm | 4/4 | 0.963 | 0.906 |
| flash_attn2 | 7/7 | 0.750 | 0.494 |
| flashinfer_decode | 7/7 | 0.994 | 0.958 |
| flashinfer_misc | 13/13 | 0.954 | 0.876 |
| flashinfer_prefill | 5/5 | 0.851 | 0.761 |
| mamba_scan | 4/4 | 0.824 | 0.804 |
| marlin | 5/8 | 0.951 | 0.910 |
| megatron_softmax | 7/7 | 0.955 | 0.808 |
| unit_ptx | 8/8 | 1.006 | nan |
| vllm_activation | 9/9 | 0.980 | 0.958 |
| vllm_awq | 8/8 | 1.002 | 0.946 |
| vllm_cache | 9/9 | 1.090 | 0.988 |
| vllm_gptq | 9/9 | 0.981 | 0.961 |
| vllm_moe | 13/13 | 0.931 | 0.786 |
| vllm_paged_attention | 8/8 | 0.993 | 0.796 |
| vllm_quant | 10/10 | 0.949 | 0.785 |
| vllm_rmsnorm | 14/14 | 0.971 | 0.911 |
| vllm_rotary | 8/8 | 1.036 | 1.004 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.04 | 9.36 | 1.073 | 10.06 | 9.41 | 1.068 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.19 | 9.63 | 1.059 | 10.21 | 9.66 | 1.057 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.28 | 17.69 | 1.033 | 16.07 | 15.69 | 1.024 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 275.89 | 275.90 | 1.000 | 274.43 | 274.87 | 0.998 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.99 | 7.55 | 1.058 | 9.21 | 9.20 | 1.000 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.34 | 11.02 | 1.029 | 10.51 | 10.46 | 1.004 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.09 | 272.39 | 0.999 | 271.80 | 273.12 | 0.995 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.51 | 18.48 | 1.056 | 17.36 | 16.96 | 1.023 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 9.93 | 9.93 | 1.000 | 9.67 | 9.39 | 1.030 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 32.54 | 29.93 | 1.087 | 27.63 | 27.07 | 1.021 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 30.42 | 29.43 | 1.034 | 26.82 | 26.48 | 1.012 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 17.64 | 17.87 | 0.987 | 16.90 | 15.85 | 1.067 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 61.18 | 58.98 | 1.037 | 50.91 | 48.92 | 1.041 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 64.12 | 62.91 | 1.019 | 52.86 | 50.91 | 1.038 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 276.19 | 270.18 | 1.022 | 273.42 | 266.53 | 1.026 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1049.09 | 1062.01 | 0.988 | 871.94 | 821.29 | 1.062 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 104.61 | 101.84 | 1.027 | 75.66 | 69.88 | 1.083 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.81 | 643.07 | 0.982 | 631.81 | 644.04 | 0.981 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.11 | 28.14 | 0.928 | 22.11 | 25.77 | 0.858 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 88.78 | 94.13 | 0.943 | 72.56 | 78.80 | 0.921 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.67 | 27.93 | 0.955 | 24.53 | 23.92 | 1.026 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 88.80 | 91.48 | 0.971 | 71.94 | 77.11 | 0.933 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.54 | 23.27 | 0.968 | 19.85 | 20.43 | 0.972 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 46.02 | 45.36 | 1.015 | 38.22 | 39.39 | 0.970 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 352.67 | 353.88 | 0.997 | 352.87 | 353.69 | 0.998 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1398.78 | 1403.81 | 0.996 | 1402.94 | 1408.20 | 0.996 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 54.60 | 59.13 | 0.923 | 44.66 | 53.78 | 0.830 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 388.30 | 380.57 | 1.020 | 387.07 | 389.94 | 0.993 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.46 | 2.40 | 1.028 | 2.81 | 3.08 | 0.912 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.94 | 13.57 | 1.027 | 13.45 | 13.48 | 0.998 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 8.99 | 9.92 | 0.906 | 8.44 | 9.14 | 0.923 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.20 | 25.47 | 1.068 | 24.06 | 25.41 | 0.947 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 55.96 | 59.16 | 0.946 | 46.53 | 48.95 | 0.951 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 183.14 | 194.65 | 0.941 | 150.29 | 171.95 | 0.874 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 615.42 | 784.73 | 0.784 | 504.15 | 620.54 | 0.812 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 179.99 | 310.01 | 0.581 | 149.50 | 237.43 | 0.630 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2478.08 | 2778.08 | 0.892 | 2541.57 | 2861.08 | 0.888 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 1023.49 | 1197.02 | 0.855 | 860.16 | 1025.02 | 0.839 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 27.11 | 54.87 | 0.494 | 26.80 | 55.05 | 0.487 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 282.04 | 315.71 | 0.893 | 281.16 | 307.54 | 0.914 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1161.22 | 1330.08 | 0.873 | 1154.05 | 1301.27 | 0.887 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.88 | 14.53 | 1.024 | 14.90 | 14.66 | 1.016 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 24.95 | 24.32 | 1.026 | 23.03 | 23.34 | 0.987 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.14 | 11.03 | 1.010 | 11.09 | 11.07 | 1.002 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 23.59 | 23.12 | 1.020 | 22.35 | 22.23 | 1.005 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 42.33 | 44.20 | 0.958 | 38.85 | 40.06 | 0.970 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1080.32 | 1121.58 | 0.963 | 1080.32 | 1112.79 | 0.971 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1069.06 | 1115.23 | 0.959 | 1070.08 | 1110.84 | 0.963 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.61 | 2.81 | 0.929 | 2.84 | 4.30 | 0.659 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.61 | 2.81 | 0.931 | 2.74 | 4.22 | 0.650 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 265.22 | 265.51 | 0.999 | 264.92 | 265.95 | 0.996 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 265.22 | 265.22 | 1.000 | 265.51 | 265.65 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.81 | 3.09 | 0.911 | 2.84 | 4.28 | 0.665 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 573.78 | 576.17 | 0.996 | 574.46 | 577.55 | 0.995 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 574.46 | 577.55 | 0.995 | 575.83 | 578.94 | 0.995 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.11 | 3.08 | 1.010 | 3.14 | 3.60 | 0.873 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.73 | 364.55 | 0.998 | 363.52 | 364.36 | 0.998 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 363.31 | 363.77 | 0.999 | 363.73 | 363.96 | 0.999 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.66 | 33.84 | 0.876 | 32.14 | 36.34 | 0.884 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.56 | 60.13 | 0.891 | 53.65 | 60.32 | 0.889 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 122.62 | 138.81 | 0.883 | 122.75 | 139.19 | 0.882 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 52.27 | 68.64 | 0.761 | 42.99 | 60.51 | 0.710 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 595.20 | 679.61 | 0.876 | 507.14 | 566.24 | 0.896 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 89.25 | 102.32 | 0.872 | 74.56 | 86.14 | 0.866 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 82.47 | 94.38 | 0.874 | 71.09 | 79.18 | 0.898 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 583.68 | 663.74 | 0.879 | 493.91 | 556.64 | 0.887 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 145.54 | 181.01 | 0.804 | 122.11 | 152.03 | 0.803 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 759.81 | 941.59 | 0.807 | 742.06 | 775.67 | 0.957 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1572.86 | 1863.77 | 0.844 | 1221.63 | 1492.19 | 0.819 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6877.18 | 8162.11 | 0.843 | 7869.44 | 8556.64 | 0.920 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.22 | 13.86 | 0.954 | 11.96 | 13.03 | 0.918 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.44 | 42.23 | 0.910 | 35.29 | 36.30 | 0.972 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 44.32 | 43.37 | 1.022 | 38.61 | 42.65 | 0.905 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 42.08 | 46.24 | 0.910 | 35.35 | 38.85 | 0.910 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.57 | 14.08 | 0.964 | 12.23 | 12.83 | 0.953 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 989.18 | 964.60 | 1.025 | 771.07 | 774.17 | 0.996 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 482.71 | 479.49 | 1.007 | 411.85 | 401.98 | 1.025 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2042.88 | 2253.91 | 0.906 | 1776.64 | 2330.57 | 0.762 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 56.81 | 63.93 | 0.889 | 47.52 | 52.75 | 0.901 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 583.68 | 586.38 | 0.995 | 581.63 | 586.75 | 0.991 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 577.54 | 589.19 | 0.980 | 585.74 | 589.84 | 0.993 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2274.30 | 2276.37 | 0.999 | 2276.35 | 2278.32 | 0.999 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.42 | 38.90 | 0.808 | 27.20 | 32.78 | 0.830 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 454.40 | 442.38 | 1.027 | 454.91 | 442.87 | 1.027 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1729.54 | 1717.77 | 1.007 | 1732.61 | 1720.70 | 1.007 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 520.53 | 517.46 | 1.006 | 517.12 | 518.49 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.87 | 4.04 | 0.958 | 3.90 | 4.07 | 0.960 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 4.00 | 4.12 | 0.970 | 4.01 | 4.15 | 0.967 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1502.21 | 1500.24 | 1.001 | 1503.23 | 1504.39 | 0.999 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.02 | 4.13 | 0.974 | 4.03 | 4.16 | 0.969 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1503.23 | 1502.93 | 1.000 | 1502.21 | 1502.93 | 1.000 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 36.47 | 37.26 | 0.979 | 31.76 | 31.20 | 1.018 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.04 | 4.20 | 0.962 | 4.29 | 4.37 | 0.980 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.58 | 3.62 | 0.991 | 3.59 | 3.63 | 0.990 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 33.44 | 34.09 | 0.981 | 28.21 | 29.33 | 0.962 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.84 | 19.50 | 1.018 | 17.18 | 17.23 | 0.997 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.86 | 54.20 | 1.049 | 47.23 | 45.27 | 1.043 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 68.26 | 66.18 | 1.031 | 56.20 | 55.77 | 1.008 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 26.19 | 26.56 | 0.986 | 22.82 | 23.31 | 0.979 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 76.54 | 75.12 | 1.019 | 62.56 | 63.84 | 0.980 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 78.30 | 78.03 | 1.004 | 65.19 | 64.68 | 1.008 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 165.34 | 174.71 | 0.946 | 144.04 | 150.30 | 0.958 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 747.52 | 771.16 | 0.969 | 648.19 | 652.67 | 0.993 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.43 | 2.15 | 1.129 | 3.06 | 3.64 | 0.841 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.44 | 2.17 | 1.125 | 3.03 | 3.52 | 0.862 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 43.33 | 34.60 | 1.252 | 37.23 | 28.86 | 1.290 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.09 | 4.97 | 1.225 | 6.09 | 4.98 | 1.224 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.86 | 2.79 | 1.026 | 2.98 | 3.61 | 0.825 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.95 | 57.65 | 1.005 | 57.65 | 57.37 | 1.005 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.35 | 9.29 | 1.006 | 9.37 | 9.32 | 1.005 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.55 | 3.27 | 1.086 | 3.53 | 3.51 | 1.006 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.62 | 237.55 | 0.988 | 234.75 | 237.98 | 0.986 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.58 | 9.97 | 0.961 | 9.56 | 9.90 | 0.965 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 25.48 | 26.03 | 0.979 | 24.13 | 24.48 | 0.985 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 25.31 | 26.27 | 0.963 | 23.93 | 24.30 | 0.985 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 56.68 | 58.53 | 0.968 | 49.28 | 50.15 | 0.983 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 190.98 | 196.70 | 0.971 | 159.49 | 162.56 | 0.981 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 190.89 | 194.82 | 0.980 | 159.49 | 160.93 | 0.991 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 184.24 | 185.26 | 0.994 | 152.73 | 153.77 | 0.993 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 630.10 | 628.74 | 1.002 | 629.76 | 628.09 | 1.003 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 107.61 | 106.36 | 1.012 | 84.90 | 83.39 | 1.018 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.08 | 2.30 | 0.906 | 2.67 | 3.19 | 0.836 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.23 | 2.44 | 0.914 | 2.61 | 3.13 | 0.832 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.34 | 2.44 | 0.958 | 2.56 | 3.12 | 0.821 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.38 | 2.73 | 0.871 | 2.56 | 3.12 | 0.820 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.98 | 4.39 | 0.906 | 3.98 | 4.42 | 0.902 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.41 | 5.62 | 0.786 | 4.43 | 5.65 | 0.785 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.08 | 14.14 | 0.854 | 11.08 | 12.77 | 0.867 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.54 | 3.42 | 1.035 | 3.79 | 4.36 | 0.871 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.76 | 9.60 | 1.017 | 9.80 | 9.61 | 1.020 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.28 | 6.36 | 0.987 | 6.27 | 7.72 | 0.812 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.94 | 10.48 | 0.948 | 9.99 | 10.54 | 0.948 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.79 | 7.95 | 0.981 | 7.81 | 7.97 | 0.981 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.39 | 23.06 | 0.971 | 22.41 | 23.10 | 0.970 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.30 | 17.96 | 0.796 | 14.34 | 18.02 | 0.796 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 65.59 | 56.12 | 1.169 | 54.44 | 48.33 | 1.126 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.49 | 23.01 | 1.064 | 23.12 | 22.96 | 1.007 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 265.07 | 271.94 | 0.975 | 263.31 | 270.47 | 0.974 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.61 | 271.94 | 0.969 | 262.14 | 270.65 | 0.969 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1046.53 | 1069.82 | 0.978 | 1044.48 | 1072.75 | 0.974 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 392.40 | 397.95 | 0.986 | 386.46 | 395.51 | 0.977 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 280.43 | 267.86 | 1.047 | 276.19 | 264.37 | 1.045 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.14 | 2.09 | 1.022 | 2.73 | 3.14 | 0.868 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 52.82 | 52.68 | 1.003 | 53.02 | 52.93 | 1.002 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.22 | 10.94 | 0.934 | 10.21 | 10.86 | 0.940 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.81 | 2.82 | 0.998 | 2.80 | 3.07 | 0.912 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.81 | 2.88 | 0.977 | 2.83 | 3.08 | 0.918 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.36 | 7.63 | 0.964 | 6.79 | 7.58 | 0.896 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 68.83 | 81.99 | 0.840 | 58.08 | 62.81 | 0.925 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.56 | 6.18 | 1.060 | 6.49 | 6.33 | 1.025 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.38 | 2.51 | 0.945 | 2.63 | 3.10 | 0.850 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 50.45 | 64.24 | 0.785 | 50.73 | 51.80 | 0.979 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.47 | 2.50 | 0.990 | 2.73 | 3.12 | 0.874 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.56 | 2.55 | 1.002 | 2.63 | 3.04 | 0.864 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.51 | 7.67 | 0.979 | 7.28 | 7.24 | 1.005 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 266.24 | 266.68 | 0.998 | 266.09 | 267.12 | 0.996 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.47 | 2.62 | 0.945 | 2.70 | 3.02 | 0.895 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.40 | 7.67 | 0.964 | 7.26 | 7.42 | 0.979 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.74 | 2.91 | 0.944 | 2.75 | 2.97 | 0.926 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.76 | 2.91 | 0.949 | 2.79 | 2.98 | 0.935 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 11.11 | 11.20 | 0.992 | 10.59 | 10.33 | 1.025 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 568.66 | 569.34 | 0.999 | 570.03 | 568.68 | 1.002 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.74 | 2.91 | 0.944 | 2.77 | 2.97 | 0.935 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 567.98 | 568.68 | 0.999 | 567.98 | 568.93 | 0.998 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.74 | 2.77 | 0.992 | 2.77 | 3.06 | 0.903 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 64.34 | 70.66 | 0.911 | 54.89 | 59.23 | 0.927 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.87 | 1.045 | 3.06 | 3.56 | 0.861 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.10 | 2.93 | 1.059 | 3.10 | 3.50 | 0.885 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.22 | 11.33 | 1.078 | 11.64 | 10.28 | 1.132 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 161.02 | 159.40 | 1.010 | 157.87 | 157.52 | 1.002 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.01 | 1.046 | 3.33 | 3.52 | 0.945 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 160.09 | 159.06 | 1.006 | 157.53 | 156.84 | 1.004 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.15 | 3.01 | 1.046 | 3.24 | 3.48 | 0.929 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 154.47 | 153.92 | 1.004 | 150.69 | 151.39 | 0.995 |
