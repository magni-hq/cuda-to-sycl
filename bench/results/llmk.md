# LLM kernels through cu2sycl (NVIDIA L4, 620.70.06)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.044 | 0.999 |
| awq_gemv | 6/6 | 1.012 | 0.990 |
| bnb_4bit | 8/8 | 0.976 | 0.917 |
| causal_conv1d | 8/8 | 0.964 | 0.859 |
| exllamav2_qgemm | 4/4 | 0.939 | 0.929 |
| flash_attn2 | 7/7 | 0.979 | 0.942 |
| flashinfer_decode | 7/7 | 1.016 | 0.992 |
| flashinfer_misc | 13/13 | 0.957 | 0.883 |
| flashinfer_prefill | 5/5 | 0.895 | 0.801 |
| ft_mmha | 7/7 | 0.972 | 0.888 |
| mamba_scan | 4/4 | 0.857 | 0.802 |
| marlin | 5/8 | 0.928 | 0.909 |
| megatron_softmax | 7/7 | 0.981 | 0.899 |
| unit_ptx | 8/8 | 0.999 | nan |
| vllm_activation | 9/9 | 0.979 | 0.948 |
| vllm_awq | 8/8 | 1.030 | 0.951 |
| vllm_cache | 9/9 | 1.090 | 0.989 |
| vllm_gptq | 9/9 | 0.988 | 0.940 |
| vllm_moe | 13/13 | 0.932 | 0.797 |
| vllm_paged_attention | 8/8 | 0.986 | 0.796 |
| vllm_quant | 10/10 | 0.982 | 0.859 |
| vllm_rmsnorm | 14/14 | 0.977 | 0.899 |
| vllm_rotary | 8/8 | 1.041 | 1.016 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.07 | 9.51 | 1.059 | 10.07 | 9.55 | 1.054 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.22 | 9.80 | 1.043 | 10.23 | 9.82 | 1.042 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.66 | 17.30 | 1.079 | 15.95 | 15.51 | 1.028 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 277.06 | 277.35 | 0.999 | 275.60 | 276.34 | 0.997 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.96 | 7.84 | 1.016 | 8.84 | 8.62 | 1.025 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.81 | 11.20 | 1.055 | 10.55 | 10.55 | 0.999 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 274.58 | 273.40 | 1.004 | 273.12 | 273.26 | 0.999 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 20.64 | 18.78 | 1.099 | 17.84 | 17.66 | 1.010 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.00 | 9.88 | 1.012 | 9.59 | 9.33 | 1.027 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 33.21 | 33.55 | 0.990 | 27.90 | 27.47 | 1.015 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 32.24 | 32.24 | 1.000 | 27.76 | 26.76 | 1.037 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 18.50 | 18.28 | 1.012 | 16.96 | 16.23 | 1.045 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 60.58 | 58.42 | 1.037 | 53.75 | 49.36 | 1.089 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 63.16 | 61.88 | 1.021 | 52.84 | 51.14 | 1.033 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 275.46 | 268.14 | 1.027 | 272.09 | 266.53 | 1.021 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1043.97 | 1034.18 | 1.009 | 848.90 | 820.68 | 1.034 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 98.00 | 94.21 | 1.040 | 74.18 | 69.23 | 1.072 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 632.15 | 644.69 | 0.981 | 632.15 | 644.77 | 0.980 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.67 | 28.80 | 0.926 | 22.29 | 23.18 | 0.962 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 86.34 | 94.16 | 0.917 | 71.35 | 77.11 | 0.925 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.28 | 26.94 | 0.975 | 22.79 | 23.12 | 0.986 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 86.27 | 91.50 | 0.943 | 70.22 | 76.53 | 0.918 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.01 | 23.32 | 0.944 | 19.28 | 19.85 | 0.971 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 45.48 | 49.42 | 0.920 | 38.04 | 41.06 | 0.926 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 351.61 | 352.87 | 0.996 | 351.44 | 352.87 | 0.996 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1402.88 | 1407.96 | 0.996 | 1402.85 | 1412.11 | 0.993 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 54.70 | 63.67 | 0.859 | 44.48 | 52.07 | 0.854 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 388.71 | 390.53 | 0.995 | 387.89 | 391.36 | 0.991 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.38 | 2.39 | 0.998 | 2.70 | 2.75 | 0.981 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.84 | 13.68 | 1.012 | 13.52 | 13.52 | 1.000 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.13 | 9.78 | 0.934 | 8.20 | 9.09 | 0.901 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.78 | 29.34 | 0.947 | 25.43 | 25.13 | 1.012 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 54.83 | 57.99 | 0.945 | 45.85 | 48.28 | 0.950 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 177.23 | 190.71 | 0.929 | 148.95 | 157.36 | 0.947 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 610.82 | 609.62 | 1.002 | 516.36 | 513.37 | 1.006 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 179.28 | 184.48 | 0.972 | 147.46 | 149.51 | 0.986 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2375.68 | 2522.09 | 0.942 | 2447.26 | 2476.01 | 0.988 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 1043.97 | 1050.66 | 0.994 | 853.09 | 849.43 | 1.004 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 27.08 | 28.54 | 0.949 | 26.75 | 28.61 | 0.935 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 281.31 | 282.05 | 0.997 | 280.70 | 281.88 | 0.996 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1152.00 | 1151.86 | 1.000 | 1135.46 | 1128.42 | 1.006 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.98 | 14.40 | 1.040 | 15.01 | 14.44 | 1.040 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 25.33 | 25.22 | 1.005 | 23.12 | 23.34 | 0.990 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.04 | 10.99 | 1.005 | 11.15 | 11.11 | 1.004 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 24.23 | 23.59 | 1.027 | 21.71 | 22.10 | 0.982 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 44.92 | 43.30 | 1.037 | 38.34 | 38.87 | 0.986 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1081.34 | 1076.17 | 1.005 | 1082.37 | 1077.15 | 1.005 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1068.03 | 1076.17 | 0.992 | 1069.06 | 1077.39 | 0.992 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.51 | 2.64 | 0.950 | 2.49 | 3.66 | 0.681 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.52 | 2.71 | 0.928 | 2.56 | 3.56 | 0.718 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 264.32 | 266.24 | 0.993 | 264.35 | 266.54 | 0.992 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 263.90 | 266.09 | 0.992 | 263.75 | 266.68 | 0.989 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.79 | 2.89 | 0.963 | 2.81 | 3.10 | 0.904 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 581.97 | 577.88 | 1.007 | 581.93 | 579.22 | 1.005 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 581.63 | 578.53 | 1.005 | 582.28 | 580.24 | 1.004 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.06 | 3.15 | 0.971 | 3.09 | 3.14 | 0.984 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 362.50 | 363.92 | 0.996 | 362.47 | 363.92 | 0.996 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.29 | 363.33 | 0.997 | 361.47 | 363.28 | 0.995 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.45 | 33.29 | 0.885 | 30.79 | 35.35 | 0.871 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.28 | 59.87 | 0.890 | 53.30 | 60.00 | 0.888 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.92 | 138.15 | 0.883 | 121.98 | 138.46 | 0.881 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 50.54 | 63.10 | 0.801 | 45.61 | 56.83 | 0.803 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 587.26 | 628.74 | 0.934 | 498.43 | 535.89 | 0.930 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 88.85 | 94.34 | 0.942 | 74.44 | 80.17 | 0.928 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 82.10 | 88.19 | 0.931 | 67.87 | 76.89 | 0.883 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 545.28 | 624.35 | 0.873 | 483.33 | 527.34 | 0.917 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.02 | 5.25 | 0.955 | 5.03 | 5.27 | 0.953 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.29 | 27.35 | 0.888 | 24.31 | 27.39 | 0.887 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 267.12 | 272.24 | 0.981 | 267.12 | 272.68 | 0.980 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1043.46 | 1050.54 | 0.993 | 1044.35 | 1052.49 | 0.992 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1056.64 | 0.997 | 1053.70 | 1059.57 | 0.994 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4123.49 | 4133.79 | 0.998 | 4123.65 | 4134.77 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1042.30 | 1045.90 | 0.997 | 1042.43 | 1047.85 | 0.995 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 139.26 | 155.44 | 0.896 | 117.10 | 131.41 | 0.891 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 751.62 | 937.47 | 0.802 | 620.88 | 774.17 | 0.802 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1526.78 | 1635.38 | 0.934 | 1198.08 | 1326.17 | 0.903 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6375.42 | 7907.72 | 0.806 | 6996.99 | 8242.19 | 0.849 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.12 | 14.37 | 0.913 | 11.64 | 12.87 | 0.904 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.62 | 42.47 | 0.909 | 32.47 | 35.02 | 0.927 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 43.79 | 47.02 | 0.931 | 36.95 | 39.47 | 0.936 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 42.55 | 46.26 | 0.920 | 35.06 | 38.42 | 0.913 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.57 | 14.02 | 0.967 | 12.25 | 12.68 | 0.966 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 928.26 | 919.07 | 1.010 | 737.79 | 741.33 | 0.995 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 473.70 | 475.15 | 0.997 | 395.47 | 397.75 | 0.994 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 1966.21 | 2083.99 | 0.943 | 2072.58 | 1756.10 | 1.180 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 55.24 | 58.70 | 0.941 | 49.10 | 47.64 | 1.031 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 586.41 | 586.75 | 0.999 | 587.09 | 588.11 | 0.998 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 589.82 | 591.19 | 0.998 | 588.80 | 591.51 | 0.995 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2272.26 | 2274.41 | 0.999 | 2273.38 | 2277.59 | 0.998 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.92 | 35.49 | 0.899 | 26.57 | 29.76 | 0.893 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 454.40 | 442.63 | 1.027 | 454.91 | 443.12 | 1.027 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1729.54 | 1715.33 | 1.008 | 1729.54 | 1718.26 | 1.007 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 516.78 | 517.46 | 0.999 | 516.78 | 518.14 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.87 | 4.08 | 0.948 | 3.89 | 4.07 | 0.956 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 4.00 | 4.13 | 0.969 | 4.01 | 4.17 | 0.962 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1500.16 | 1500.12 | 1.000 | 1499.14 | 1501.22 | 0.999 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.00 | 4.17 | 0.960 | 4.01 | 4.17 | 0.962 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1499.14 | 1499.02 | 1.000 | 1500.00 | 1501.22 | 0.999 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 37.18 | 37.26 | 0.998 | 31.39 | 31.13 | 1.008 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.05 | 4.24 | 0.956 | 4.26 | 4.52 | 0.943 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.57 | 3.61 | 0.988 | 3.56 | 3.63 | 0.980 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 34.24 | 34.38 | 0.996 | 28.93 | 28.84 | 1.003 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.54 | 19.37 | 1.009 | 16.91 | 17.16 | 0.986 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 55.65 | 48.78 | 1.141 | 46.75 | 45.43 | 1.029 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 68.61 | 58.67 | 1.169 | 56.09 | 54.24 | 1.034 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 26.13 | 26.55 | 0.984 | 22.09 | 22.78 | 0.970 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 74.91 | 75.02 | 0.999 | 62.40 | 63.12 | 0.989 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 78.35 | 76.22 | 1.028 | 63.42 | 63.38 | 1.001 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 160.77 | 169.11 | 0.951 | 130.59 | 142.97 | 0.913 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 708.61 | 723.96 | 0.979 | 650.18 | 650.88 | 0.999 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.48 | 2.13 | 1.163 | 2.46 | 2.66 | 0.925 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.48 | 2.26 | 1.097 | 2.51 | 2.64 | 0.951 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 41.72 | 33.06 | 1.262 | 35.06 | 27.17 | 1.291 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.10 | 5.02 | 1.216 | 6.11 | 5.01 | 1.220 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.89 | 2.82 | 1.027 | 2.87 | 2.80 | 1.024 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.74 | 57.28 | 1.008 | 57.74 | 57.38 | 1.006 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.36 | 9.32 | 1.004 | 9.36 | 9.33 | 1.003 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.49 | 3.23 | 1.078 | 3.52 | 3.27 | 1.078 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.50 | 237.18 | 0.989 | 234.62 | 237.70 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.54 | 10.15 | 0.940 | 9.38 | 9.85 | 0.952 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 25.81 | 27.02 | 0.955 | 23.78 | 24.17 | 0.984 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 27.12 | 26.59 | 1.020 | 24.46 | 24.09 | 1.016 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 57.37 | 57.58 | 0.996 | 48.82 | 48.34 | 1.010 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 188.10 | 188.76 | 0.997 | 154.39 | 159.66 | 0.967 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 187.55 | 192.53 | 0.974 | 156.20 | 155.90 | 1.002 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 176.13 | 179.76 | 0.980 | 145.55 | 151.09 | 0.963 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.08 | 627.44 | 1.003 | 628.73 | 628.42 | 1.000 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 101.11 | 97.72 | 1.035 | 84.99 | 83.88 | 1.013 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.07 | 2.24 | 0.922 | 2.50 | 2.75 | 0.909 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.12 | 2.36 | 0.898 | 2.43 | 2.66 | 0.915 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.28 | 2.36 | 0.968 | 2.45 | 2.66 | 0.919 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.35 | 2.65 | 0.884 | 2.41 | 2.73 | 0.882 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.95 | 4.28 | 0.922 | 3.96 | 4.31 | 0.919 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.35 | 5.45 | 0.797 | 4.37 | 5.46 | 0.800 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.06 | 13.91 | 0.867 | 10.88 | 12.71 | 0.856 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.42 | 3.36 | 1.017 | 3.62 | 3.50 | 1.032 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.74 | 9.50 | 1.025 | 9.74 | 9.57 | 1.018 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.16 | 6.39 | 0.964 | 6.18 | 6.40 | 0.966 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.76 | 10.41 | 0.937 | 9.80 | 10.46 | 0.937 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.63 | 7.84 | 0.973 | 7.66 | 7.90 | 0.969 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.21 | 22.96 | 0.967 | 22.23 | 22.99 | 0.967 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.22 | 17.86 | 0.796 | 14.22 | 17.88 | 0.795 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 63.69 | 55.95 | 1.138 | 54.13 | 47.35 | 1.143 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 23.96 | 23.21 | 1.033 | 23.71 | 23.08 | 1.028 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.19 | 271.20 | 0.974 | 262.73 | 270.04 | 0.973 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.02 | 269.90 | 0.975 | 261.84 | 268.59 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1069.09 | 0.977 | 1043.26 | 1070.07 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 390.14 | 396.48 | 0.984 | 386.02 | 395.07 | 0.977 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 278.53 | 265.83 | 1.048 | 274.84 | 263.60 | 1.043 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.10 | 2.12 | 0.992 | 2.23 | 2.50 | 0.891 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 61.15 | 52.00 | 1.176 | 61.25 | 52.56 | 1.165 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.01 | 10.57 | 0.947 | 10.03 | 10.61 | 0.946 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.74 | 2.80 | 0.978 | 2.76 | 2.82 | 0.978 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.83 | 2.88 | 0.981 | 2.81 | 2.94 | 0.956 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.12 | 7.87 | 0.905 | 6.67 | 7.35 | 0.907 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 65.71 | 76.53 | 0.859 | 60.48 | 61.48 | 0.984 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.44 | 6.39 | 1.007 | 6.65 | 6.54 | 1.016 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.33 | 2.45 | 0.952 | 2.43 | 2.54 | 0.954 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 63.37 | 59.83 | 1.059 | 62.40 | 48.44 | 1.288 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.47 | 2.47 | 1.000 | 2.47 | 2.58 | 0.960 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.47 | 2.54 | 0.972 | 2.50 | 2.55 | 0.980 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.39 | 7.49 | 0.986 | 7.28 | 7.17 | 1.015 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 265.22 | 269.90 | 0.983 | 264.81 | 270.05 | 0.981 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.47 | 2.50 | 0.986 | 2.46 | 2.54 | 0.970 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.35 | 7.59 | 0.969 | 7.27 | 7.25 | 1.002 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.67 | 2.75 | 0.972 | 2.68 | 2.79 | 0.960 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.74 | 2.83 | 0.969 | 2.75 | 2.86 | 0.963 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 11.07 | 11.11 | 0.997 | 10.49 | 10.36 | 1.013 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 569.68 | 570.39 | 0.999 | 570.71 | 571.37 | 0.999 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.74 | 2.84 | 0.966 | 2.72 | 2.88 | 0.943 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 570.71 | 569.70 | 1.002 | 570.73 | 570.72 | 1.000 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.64 | 2.68 | 0.983 | 2.68 | 2.75 | 0.974 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 61.52 | 68.47 | 0.899 | 54.44 | 59.36 | 0.917 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.93 | 1.024 | 3.02 | 2.91 | 1.037 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.08 | 2.94 | 1.049 | 3.11 | 2.98 | 1.045 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.10 | 10.98 | 1.102 | 11.14 | 9.89 | 1.127 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 162.22 | 159.06 | 1.020 | 161.87 | 157.53 | 1.028 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.10 | 1.016 | 3.58 | 3.30 | 1.084 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 161.96 | 158.98 | 1.019 | 161.79 | 157.35 | 1.028 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.15 | 3.08 | 1.023 | 3.30 | 3.21 | 1.029 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 164.18 | 151.78 | 1.082 | 163.00 | 149.19 | 1.093 |
