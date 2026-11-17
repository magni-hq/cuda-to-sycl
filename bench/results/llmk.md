# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.038 | 0.999 |
| awq_gemv | 6/6 | 1.027 | 0.987 |
| bnb_4bit | 8/8 | 0.978 | 0.913 |
| causal_conv1d | 8/8 | 0.985 | 0.901 |
| exllamav2_qgemm | 4/4 | 0.930 | 0.917 |
| flash_attn2 | 7/7 | 0.750 | 0.494 |
| flashinfer_decode | 7/7 | 0.994 | 0.958 |
| flashinfer_misc | 13/13 | 0.941 | 0.848 |
| flashinfer_prefill | 5/5 | 0.929 | 0.832 |
| ft_mmha | 7/7 | 0.972 | 0.877 |
| mamba_scan | 4/4 | 0.703 | 0.682 |
| marlin | 5/8 | 0.951 | 0.910 |
| megatron_softmax | 7/7 | 0.955 | 0.812 |
| unit_ptx | 8/8 | 1.006 | nan |
| vllm_activation | 9/9 | 0.980 | 0.958 |
| vllm_awq | 8/8 | 1.002 | 0.946 |
| vllm_cache | 9/9 | 1.090 | 0.988 |
| vllm_gptq | 9/9 | 0.981 | 0.961 |
| vllm_moe | 13/13 | 0.922 | 0.807 |
| vllm_paged_attention | 8/8 | 0.993 | 0.796 |
| vllm_quant | 10/10 | 1.054 | 0.908 |
| vllm_rmsnorm | 14/14 | 0.970 | 0.919 |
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
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 274.58 | 269.17 | 1.020 | 271.51 | 266.69 | 1.018 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1037.31 | 1064.45 | 0.975 | 884.74 | 820.80 | 1.078 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 106.04 | 97.74 | 1.085 | 74.49 | 69.12 | 1.078 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.81 | 644.86 | 0.980 | 632.48 | 645.51 | 0.980 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.13 | 27.11 | 0.964 | 22.03 | 23.79 | 0.926 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 87.22 | 94.05 | 0.927 | 71.83 | 77.19 | 0.931 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.54 | 27.37 | 0.970 | 22.00 | 23.70 | 0.929 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 86.20 | 94.43 | 0.913 | 71.02 | 76.70 | 0.926 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.55 | 22.36 | 1.009 | 19.73 | 21.04 | 0.938 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 45.38 | 46.02 | 0.986 | 41.02 | 38.73 | 1.059 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 352.05 | 354.52 | 0.993 | 352.05 | 354.30 | 0.994 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1399.81 | 1402.83 | 0.998 | 1399.81 | 1406.98 | 0.995 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 53.32 | 59.17 | 0.901 | 44.47 | 52.53 | 0.847 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 397.52 | 390.33 | 1.018 | 396.49 | 390.53 | 1.015 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.35 | 2.41 | 0.976 | 3.10 | 3.42 | 0.907 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.64 | 13.63 | 1.001 | 13.44 | 13.43 | 1.001 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 8.81 | 9.52 | 0.925 | 8.36 | 9.08 | 0.921 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.19 | 28.97 | 0.939 | 23.84 | 25.29 | 0.943 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 55.34 | 58.93 | 0.939 | 45.70 | 48.59 | 0.941 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 181.17 | 197.63 | 0.917 | 149.19 | 158.55 | 0.941 |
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
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.45 | 2.75 | 0.888 | 3.25 | 4.66 | 0.698 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.52 | 2.80 | 0.903 | 3.08 | 4.63 | 0.665 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 264.49 | 265.50 | 0.996 | 264.63 | 265.36 | 0.997 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 264.49 | 264.77 | 0.999 | 264.78 | 265.64 | 0.997 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.80 | 3.05 | 0.920 | 3.08 | 4.50 | 0.684 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 578.22 | 576.50 | 1.003 | 578.56 | 577.15 | 1.002 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 579.24 | 577.88 | 1.002 | 580.61 | 578.29 | 1.004 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.08 | 3.07 | 1.001 | 3.17 | 4.42 | 0.717 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 362.50 | 364.26 | 0.995 | 363.31 | 363.87 | 0.998 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.50 | 363.38 | 0.998 | 362.50 | 364.16 | 0.995 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.40 | 34.60 | 0.850 | 31.24 | 37.28 | 0.838 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.25 | 61.90 | 0.860 | 53.33 | 62.08 | 0.859 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.86 | 143.67 | 0.848 | 121.98 | 144.08 | 0.847 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 49.06 | 58.96 | 0.832 | 43.01 | 52.40 | 0.821 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 601.09 | 616.46 | 0.975 | 505.17 | 525.63 | 0.961 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 89.48 | 94.04 | 0.952 | 73.85 | 77.95 | 0.947 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 81.21 | 87.44 | 0.929 | 69.14 | 75.57 | 0.915 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 586.75 | 607.75 | 0.965 | 496.90 | 514.97 | 0.965 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.03 | 5.23 | 0.961 | 5.07 | 5.29 | 0.957 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.35 | 27.76 | 0.877 | 24.38 | 27.80 | 0.877 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 268.00 | 271.22 | 0.988 | 268.29 | 271.66 | 0.988 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1044.48 | 1049.56 | 0.995 | 1045.50 | 1052.49 | 0.993 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1054.72 | 1057.13 | 0.998 | 1055.74 | 1060.55 | 0.995 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4124.67 | 4132.81 | 0.998 | 4126.72 | 4136.72 | 0.998 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1042.43 | 1046.88 | 0.996 | 1044.48 | 1049.81 | 0.995 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 146.75 | 203.98 | 0.719 | 132.35 | 186.27 | 0.711 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 804.52 | 1166.84 | 0.689 | 631.12 | 1071.62 | 0.589 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1476.61 | 2041.75 | 0.723 | 1227.78 | 1916.75 | 0.641 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6874.11 | 10072.27 | 0.682 | 7865.34 | 10307.62 | 0.763 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.22 | 13.86 | 0.954 | 11.96 | 13.03 | 0.918 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.44 | 42.23 | 0.910 | 35.29 | 36.30 | 0.972 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 44.32 | 43.37 | 1.022 | 38.61 | 42.65 | 0.905 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 42.08 | 46.24 | 0.910 | 35.35 | 38.85 | 0.910 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.57 | 14.08 | 0.964 | 12.23 | 12.83 | 0.953 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 989.18 | 964.60 | 1.025 | 771.07 | 774.17 | 0.996 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 482.71 | 479.49 | 1.007 | 411.85 | 401.98 | 1.025 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2042.88 | 2253.91 | 0.906 | 1776.64 | 2330.57 | 0.762 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 57.27 | 65.08 | 0.880 | 49.08 | 52.55 | 0.934 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 581.97 | 580.93 | 1.002 | 581.62 | 586.06 | 0.992 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 577.54 | 573.81 | 1.006 | 587.43 | 575.52 | 1.021 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2276.35 | 2335.94 | 0.974 | 2278.40 | 2340.82 | 0.973 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.29 | 38.55 | 0.812 | 27.32 | 32.64 | 0.837 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 455.42 | 443.85 | 1.026 | 454.91 | 443.60 | 1.025 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1729.54 | 1722.66 | 1.004 | 1731.58 | 1721.68 | 1.006 |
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
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.07 | 2.22 | 0.931 | 3.00 | 3.88 | 0.773 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.12 | 2.35 | 0.900 | 2.94 | 3.78 | 0.778 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.27 | 2.35 | 0.965 | 2.91 | 3.81 | 0.763 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.35 | 2.64 | 0.888 | 2.91 | 3.85 | 0.757 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.92 | 4.37 | 0.897 | 3.93 | 4.34 | 0.906 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.36 | 5.40 | 0.807 | 4.37 | 5.43 | 0.805 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.05 | 13.86 | 0.870 | 11.55 | 12.78 | 0.903 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.42 | 3.28 | 1.042 | 3.66 | 4.62 | 0.793 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.75 | 9.49 | 1.027 | 9.75 | 9.52 | 1.024 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.11 | 6.70 | 0.912 | 6.16 | 8.23 | 0.749 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.88 | 11.00 | 0.899 | 9.92 | 10.98 | 0.904 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.50 | 8.18 | 0.917 | 7.55 | 8.22 | 0.918 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.19 | 23.31 | 0.952 | 22.20 | 23.37 | 0.950 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.30 | 17.96 | 0.796 | 14.34 | 18.02 | 0.796 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 65.59 | 56.12 | 1.169 | 54.44 | 48.33 | 1.126 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.49 | 23.01 | 1.064 | 23.12 | 22.96 | 1.007 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 265.07 | 271.94 | 0.975 | 263.31 | 270.47 | 0.974 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.61 | 271.94 | 0.969 | 262.14 | 270.65 | 0.969 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1046.53 | 1069.82 | 0.978 | 1044.48 | 1072.75 | 0.974 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 392.40 | 397.95 | 0.986 | 386.46 | 395.51 | 0.977 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 280.43 | 267.86 | 1.047 | 276.19 | 264.37 | 1.045 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.11 | 2.07 | 1.020 | 3.05 | 3.36 | 0.905 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 73.55 | 41.26 | 1.782 | 72.78 | 41.77 | 1.742 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.23 | 10.82 | 0.945 | 10.23 | 10.77 | 0.949 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.74 | 2.80 | 0.978 | 2.93 | 3.43 | 0.855 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.79 | 2.87 | 0.970 | 2.91 | 3.38 | 0.861 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.17 | 7.90 | 0.908 | 6.80 | 7.55 | 0.901 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 75.01 | 75.75 | 0.990 | 73.06 | 60.93 | 1.199 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.43 | 6.33 | 1.015 | 6.47 | 6.39 | 1.013 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.38 | 2.47 | 0.961 | 2.96 | 3.38 | 0.876 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 72.40 | 61.31 | 1.181 | 70.93 | 48.71 | 1.456 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.41 | 2.51 | 0.961 | 3.05 | 3.42 | 0.891 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.51 | 2.53 | 0.992 | 3.06 | 3.34 | 0.917 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.41 | 7.61 | 0.973 | 7.22 | 7.25 | 0.995 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 265.51 | 266.53 | 0.996 | 265.51 | 266.97 | 0.995 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.45 | 2.51 | 0.975 | 3.01 | 3.28 | 0.919 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.35 | 7.72 | 0.952 | 7.22 | 7.34 | 0.983 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.65 | 2.82 | 0.940 | 2.85 | 3.27 | 0.871 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.79 | 2.89 | 0.965 | 2.87 | 3.21 | 0.893 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.98 | 11.07 | 0.992 | 10.59 | 10.39 | 1.020 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 565.93 | 567.99 | 0.996 | 566.96 | 569.34 | 0.996 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.71 | 2.86 | 0.946 | 2.92 | 3.21 | 0.909 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 566.96 | 568.28 | 0.998 | 566.61 | 568.68 | 0.996 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.65 | 2.71 | 0.977 | 3.07 | 3.33 | 0.920 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 65.59 | 71.36 | 0.919 | 54.80 | 59.78 | 0.917 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.87 | 1.045 | 3.06 | 3.56 | 0.861 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.10 | 2.93 | 1.059 | 3.10 | 3.50 | 0.885 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.22 | 11.33 | 1.078 | 11.64 | 10.28 | 1.132 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 161.02 | 159.40 | 1.010 | 157.87 | 157.52 | 1.002 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.01 | 1.046 | 3.33 | 3.52 | 0.945 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 160.09 | 159.06 | 1.006 | 157.53 | 156.84 | 1.004 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.15 | 3.01 | 1.046 | 3.24 | 3.48 | 0.929 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 154.47 | 153.92 | 1.004 | 150.69 | 151.39 | 0.995 |
