# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.042 | 0.997 |
| awq_gemv | 6/6 | 1.027 | 0.987 |
| bnb_4bit | 8/8 | 0.980 | 0.882 |
| causal_conv1d | 8/8 | 0.988 | 0.882 |
| exllamav2_qgemm | 4/4 | 0.963 | 0.906 |
| flash_attn2 | 7/7 | 0.750 | 0.494 |
| flashinfer_decode | 7/7 | 0.993 | 0.947 |
| flashinfer_misc | 13/13 | 0.956 | 0.881 |
| flashinfer_prefill | 5/5 | 0.981 | 0.898 |
| ft_mmha | 7/7 | 0.972 | 0.877 |
| mamba_scan | 4/4 | 0.858 | 0.815 |
| marlin | 5/8 | 0.951 | 0.910 |
| megatron_softmax | 7/7 | 0.984 | 0.924 |
| unit_ptx | 8/8 | 1.006 | nan |
| vllm_activation | 9/9 | 0.980 | 0.958 |
| vllm_awq | 8/8 | 1.002 | 0.946 |
| vllm_cache | 9/9 | 1.090 | 0.988 |
| vllm_gptq | 9/9 | 0.981 | 0.961 |
| vllm_moe | 13/13 | 0.948 | 0.808 |
| vllm_paged_attention | 8/8 | 0.993 | 0.796 |
| vllm_quant | 10/10 | 0.939 | 0.811 |
| vllm_rmsnorm | 14/14 | 0.966 | 0.875 |
| vllm_rotary | 8/8 | 1.036 | 1.004 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.03 | 9.55 | 1.050 | 10.05 | 9.59 | 1.048 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.23 | 9.76 | 1.049 | 10.26 | 9.79 | 1.049 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.14 | 16.43 | 1.104 | 16.11 | 15.37 | 1.048 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 276.33 | 275.02 | 1.005 | 273.26 | 274.13 | 0.997 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.99 | 7.70 | 1.037 | 8.77 | 8.46 | 1.037 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.03 | 10.72 | 1.029 | 10.51 | 10.43 | 1.008 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.09 | 272.81 | 0.997 | 272.09 | 272.67 | 0.998 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.40 | 18.20 | 1.066 | 17.24 | 16.60 | 1.039 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 9.93 | 9.93 | 1.000 | 9.67 | 9.39 | 1.030 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 32.54 | 29.93 | 1.087 | 27.63 | 27.07 | 1.021 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 30.42 | 29.43 | 1.034 | 26.82 | 26.48 | 1.012 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 17.64 | 17.87 | 0.987 | 16.90 | 15.85 | 1.067 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 61.18 | 58.98 | 1.037 | 50.91 | 48.92 | 1.041 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 64.12 | 62.91 | 1.019 | 52.86 | 50.91 | 1.038 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 277.50 | 271.50 | 1.022 | 274.87 | 267.70 | 1.027 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1066.50 | 1092.53 | 0.976 | 851.98 | 822.75 | 1.036 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 107.56 | 100.48 | 1.070 | 74.56 | 69.51 | 1.073 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 632.83 | 644.69 | 0.982 | 632.83 | 645.51 | 0.980 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.61 | 26.15 | 1.018 | 22.17 | 23.75 | 0.933 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 89.34 | 94.77 | 0.943 | 75.48 | 77.42 | 0.975 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 24.58 | 27.87 | 0.882 | 22.05 | 23.66 | 0.932 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 88.87 | 92.50 | 0.961 | 75.37 | 78.36 | 0.962 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 23.28 | 23.25 | 1.001 | 19.71 | 20.36 | 0.968 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 46.54 | 47.10 | 0.988 | 38.24 | 38.81 | 0.985 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 351.85 | 352.88 | 0.997 | 352.26 | 353.08 | 0.998 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1400.83 | 1401.86 | 0.999 | 1402.88 | 1406.98 | 0.997 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 54.09 | 61.29 | 0.882 | 44.65 | 49.26 | 0.906 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 394.85 | 380.86 | 1.037 | 394.44 | 383.98 | 1.027 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.39 | 2.46 | 0.973 | 2.88 | 3.38 | 0.852 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.97 | 13.52 | 1.033 | 13.31 | 13.30 | 1.001 |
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
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.98 | 14.61 | 1.026 | 15.04 | 14.66 | 1.026 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 24.76 | 24.45 | 1.013 | 24.16 | 23.44 | 1.031 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.05 | 11.00 | 1.004 | 11.07 | 11.03 | 1.004 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 22.57 | 22.87 | 0.987 | 22.13 | 22.66 | 0.977 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 43.99 | 43.09 | 1.021 | 38.79 | 40.65 | 0.954 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1081.34 | 1130.37 | 0.957 | 1080.32 | 1116.21 | 0.968 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1069.06 | 1128.42 | 0.947 | 1070.08 | 1119.14 | 0.956 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.59 | 2.77 | 0.935 | 2.88 | 4.58 | 0.629 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.59 | 2.85 | 0.907 | 2.78 | 4.52 | 0.615 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 263.46 | 263.46 | 1.000 | 263.31 | 264.19 | 0.997 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 263.02 | 262.73 | 1.001 | 263.31 | 264.18 | 0.997 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.89 | 3.07 | 0.940 | 3.72 | 4.56 | 0.815 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 578.22 | 579.26 | 0.998 | 578.56 | 580.65 | 0.996 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 578.56 | 577.47 | 1.002 | 578.56 | 577.88 | 1.001 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.16 | 3.15 | 1.005 | 3.15 | 4.08 | 0.773 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.73 | 363.87 | 1.000 | 363.52 | 363.77 | 0.999 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 363.52 | 363.87 | 0.999 | 363.73 | 363.87 | 1.000 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.62 | 33.62 | 0.881 | 32.42 | 36.53 | 0.888 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.62 | 60.15 | 0.891 | 53.70 | 60.32 | 0.890 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 122.50 | 138.85 | 0.882 | 122.75 | 139.26 | 0.881 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 52.04 | 57.98 | 0.898 | 44.05 | 52.85 | 0.834 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 607.23 | 558.11 | 1.088 | 506.20 | 531.17 | 0.953 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 92.71 | 95.52 | 0.971 | 74.95 | 78.98 | 0.949 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 85.76 | 86.39 | 0.993 | 74.24 | 74.26 | 1.000 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 590.51 | 612.96 | 0.963 | 495.96 | 517.58 | 0.958 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.03 | 5.23 | 0.961 | 5.07 | 5.29 | 0.957 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.35 | 27.76 | 0.877 | 24.38 | 27.80 | 0.877 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 268.00 | 271.22 | 0.988 | 268.29 | 271.66 | 0.988 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1044.48 | 1049.56 | 0.995 | 1045.50 | 1052.49 | 0.993 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1054.72 | 1057.13 | 0.998 | 1055.74 | 1060.55 | 0.995 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4124.67 | 4132.81 | 0.998 | 4126.72 | 4136.72 | 0.998 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1042.43 | 1046.88 | 0.996 | 1044.48 | 1049.81 | 0.995 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 148.48 | 157.49 | 0.943 | 122.30 | 125.82 | 0.972 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 789.85 | 969.24 | 0.815 | 712.02 | 784.39 | 0.908 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1452.03 | 1712.16 | 0.848 | 1517.57 | 1299.56 | 1.168 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6898.69 | 8279.30 | 0.833 | 7881.73 | 8583.01 | 0.918 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.22 | 13.86 | 0.954 | 11.96 | 13.03 | 0.918 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.44 | 42.23 | 0.910 | 35.29 | 36.30 | 0.972 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 44.32 | 43.37 | 1.022 | 38.61 | 42.65 | 0.905 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 42.08 | 46.24 | 0.910 | 35.35 | 38.85 | 0.910 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.57 | 14.08 | 0.964 | 12.23 | 12.83 | 0.953 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 989.18 | 964.60 | 1.025 | 771.07 | 774.17 | 0.996 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 482.71 | 479.49 | 1.007 | 411.85 | 401.98 | 1.025 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2042.88 | 2253.91 | 0.906 | 1776.64 | 2330.57 | 0.762 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 55.70 | 58.14 | 0.958 | 45.44 | 47.64 | 0.954 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 584.02 | 586.06 | 0.997 | 584.36 | 585.73 | 0.998 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 577.88 | 589.44 | 0.980 | 590.85 | 590.82 | 1.000 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2275.33 | 2273.93 | 1.001 | 2276.35 | 2277.34 | 1.000 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.86 | 34.48 | 0.924 | 26.72 | 29.82 | 0.896 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 453.89 | 442.38 | 1.026 | 454.66 | 443.36 | 1.025 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1722.37 | 1712.89 | 1.006 | 1723.39 | 1716.80 | 1.004 |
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
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.06 | 2.26 | 0.912 | 3.09 | 3.94 | 0.785 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.12 | 2.35 | 0.906 | 3.01 | 3.85 | 0.781 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.31 | 2.35 | 0.985 | 2.92 | 3.85 | 0.757 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.38 | 2.61 | 0.914 | 2.95 | 3.81 | 0.773 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.96 | 4.30 | 0.921 | 3.96 | 4.34 | 0.914 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.38 | 5.43 | 0.808 | 4.37 | 5.47 | 0.800 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.19 | 12.84 | 0.949 | 10.95 | 12.67 | 0.864 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.43 | 3.28 | 1.047 | 3.60 | 4.61 | 0.781 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.71 | 9.45 | 1.028 | 9.74 | 9.49 | 1.026 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.16 | 6.29 | 0.980 | 6.24 | 8.32 | 0.749 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.85 | 10.42 | 0.945 | 9.85 | 10.43 | 0.944 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.70 | 7.85 | 0.981 | 7.73 | 8.30 | 0.932 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.23 | 22.93 | 0.970 | 22.27 | 22.95 | 0.970 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.30 | 17.96 | 0.796 | 14.34 | 18.02 | 0.796 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 65.59 | 56.12 | 1.169 | 54.44 | 48.33 | 1.126 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.49 | 23.01 | 1.064 | 23.12 | 22.96 | 1.007 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 265.07 | 271.94 | 0.975 | 263.31 | 270.47 | 0.974 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.61 | 271.94 | 0.969 | 262.14 | 270.65 | 0.969 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1046.53 | 1069.82 | 0.978 | 1044.48 | 1072.75 | 0.974 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 392.40 | 397.95 | 0.986 | 386.46 | 395.51 | 0.977 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 280.43 | 267.86 | 1.047 | 276.19 | 264.37 | 1.045 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.16 | 2.11 | 1.022 | 3.05 | 3.48 | 0.876 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 53.05 | 52.97 | 1.002 | 53.08 | 52.90 | 1.003 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.19 | 10.78 | 0.945 | 10.26 | 10.76 | 0.954 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.71 | 2.79 | 0.971 | 2.96 | 3.49 | 0.849 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.85 | 2.88 | 0.991 | 2.94 | 3.46 | 0.852 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 6.92 | 7.77 | 0.890 | 6.74 | 7.37 | 0.915 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 66.59 | 81.04 | 0.822 | 57.03 | 61.66 | 0.925 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.20 | 6.12 | 1.013 | 6.50 | 6.10 | 1.064 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.35 | 2.47 | 0.952 | 3.06 | 3.43 | 0.891 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 49.76 | 61.38 | 0.811 | 49.89 | 50.40 | 0.990 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.46 | 2.56 | 0.960 | 3.09 | 3.42 | 0.904 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.47 | 2.59 | 0.954 | 3.07 | 3.33 | 0.922 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.60 | 7.82 | 0.972 | 7.29 | 7.26 | 1.003 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 265.36 | 265.51 | 0.999 | 265.51 | 265.80 | 0.999 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.47 | 2.59 | 0.953 | 3.06 | 3.40 | 0.901 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.40 | 7.76 | 0.954 | 7.29 | 7.35 | 0.991 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.72 | 2.87 | 0.948 | 2.98 | 3.35 | 0.887 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.73 | 2.88 | 0.948 | 2.92 | 3.24 | 0.900 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 11.22 | 10.94 | 1.025 | 10.55 | 10.35 | 1.020 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 571.05 | 571.70 | 0.999 | 571.39 | 571.74 | 0.999 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.73 | 2.88 | 0.950 | 2.96 | 3.35 | 0.884 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 571.39 | 571.78 | 0.999 | 572.76 | 571.04 | 1.003 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.73 | 2.73 | 0.998 | 3.06 | 3.41 | 0.898 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 64.04 | 73.18 | 0.875 | 55.59 | 59.52 | 0.934 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.87 | 1.045 | 3.06 | 3.56 | 0.861 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.10 | 2.93 | 1.059 | 3.10 | 3.50 | 0.885 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.22 | 11.33 | 1.078 | 11.64 | 10.28 | 1.132 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 161.02 | 159.40 | 1.010 | 157.87 | 157.52 | 1.002 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.01 | 1.046 | 3.33 | 3.52 | 0.945 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 160.09 | 159.06 | 1.006 | 157.53 | 156.84 | 1.004 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.15 | 3.01 | 1.046 | 3.24 | 3.48 | 0.929 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 154.47 | 153.92 | 1.004 | 150.69 | 151.39 | 0.995 |
