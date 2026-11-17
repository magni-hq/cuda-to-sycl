# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.054 | 1.004 |
| awq_gemv | 6/6 | 1.021 | 0.992 |
| bnb_4bit | 8/8 | 0.995 | 0.928 |
| causal_conv1d | 8/8 | 0.993 | 0.907 |
| exllamav2_qgemm | 4/4 | 0.989 | 0.947 |
| flash_attn2 | 0/7 | nan | nan |
| flashinfer_decode | 7/7 | 1.010 | 0.957 |
| flashinfer_misc | 13/13 | 0.970 | 0.883 |
| flashinfer_prefill | 5/5 | 0.950 | 0.884 |
| ft_mmha | 7/7 | 0.975 | 0.889 |
| mamba_scan | 4/4 | 1.004 | 0.954 |
| marlin | 5/8 | 1.024 | 0.990 |
| megatron_softmax | 7/7 | 0.984 | 0.913 |
| unit_ptx | 8/8 | 1.001 | nan |
| vllm_activation | 9/9 | 0.987 | 0.956 |
| vllm_awq | 8/8 | 1.021 | 0.949 |
| vllm_cache | 9/9 | 1.091 | 0.988 |
| vllm_gptq | 9/9 | 1.008 | 0.966 |
| vllm_moe | 13/13 | 0.954 | 0.832 |
| vllm_paged_attention | 8/8 | 0.990 | 0.798 |
| vllm_quant | 10/10 | 0.956 | 0.869 |
| vllm_rmsnorm | 14/14 | 0.976 | 0.938 |
| vllm_rotary | 8/8 | 1.031 | 0.998 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.10 | 9.51 | 1.062 | 10.10 | 9.54 | 1.058 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.25 | 9.73 | 1.053 | 10.26 | 9.77 | 1.050 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.41 | 16.92 | 1.088 | 15.86 | 15.01 | 1.056 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 276.19 | 275.16 | 1.004 | 272.97 | 275.02 | 0.993 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 8.00 | 7.53 | 1.063 | 8.81 | 8.42 | 1.045 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.39 | 10.68 | 1.067 | 10.49 | 10.15 | 1.034 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.53 | 271.52 | 1.004 | 271.64 | 271.66 | 1.000 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.90 | 18.14 | 1.097 | 18.53 | 16.28 | 1.138 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.16 | 9.96 | 1.020 | 9.59 | 9.36 | 1.025 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 33.13 | 32.09 | 1.032 | 27.58 | 27.07 | 1.019 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 32.34 | 31.17 | 1.038 | 26.66 | 26.27 | 1.015 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 18.25 | 17.80 | 1.025 | 16.32 | 15.76 | 1.035 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 60.70 | 59.72 | 1.016 | 50.57 | 51.97 | 0.973 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 61.36 | 61.84 | 0.992 | 52.49 | 50.47 | 1.040 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 276.48 | 264.77 | 1.044 | 272.68 | 264.79 | 1.030 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1068.03 | 1059.81 | 1.008 | 859.14 | 903.08 | 0.951 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 107.60 | 93.52 | 1.150 | 76.42 | 65.58 | 1.165 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 632.15 | 648.93 | 0.974 | 632.17 | 649.90 | 0.973 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.60 | 27.72 | 0.960 | 21.91 | 24.66 | 0.888 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 87.23 | 93.97 | 0.928 | 70.47 | 77.60 | 0.908 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.15 | 26.95 | 0.970 | 22.36 | 23.10 | 0.968 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 86.20 | 91.57 | 0.941 | 70.03 | 76.10 | 0.920 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.92 | 23.23 | 0.987 | 19.34 | 20.01 | 0.966 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 45.96 | 44.61 | 1.030 | 37.89 | 38.65 | 0.980 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 353.49 | 355.32 | 0.995 | 352.26 | 355.13 | 0.992 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1403.90 | 1406.98 | 0.998 | 1405.95 | 1406.98 | 0.999 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 53.45 | 58.94 | 0.907 | 44.33 | 48.82 | 0.908 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 398.75 | 390.72 | 1.021 | 398.32 | 391.31 | 1.018 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.45 | 2.45 | 1.000 | 2.77 | 3.20 | 0.864 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.85 | 13.68 | 1.012 | 13.44 | 13.45 | 1.000 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.00 | 9.45 | 0.952 | 8.55 | 8.86 | 0.965 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.06 | 28.58 | 0.947 | 24.98 | 25.18 | 0.992 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 56.25 | 50.84 | 1.106 | 47.18 | 50.84 | 0.928 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 187.00 | 194.99 | 0.959 | 158.33 | 159.23 | 0.994 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✗ (build failed) | 617.98 | – | – |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✗ (build failed) | 183.53 | – | – |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✗ (build failed) | 2433.02 | – | – |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✗ (build failed) | 928.77 | – | – |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✗ (build failed) | 27.24 | – | – |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✗ (build failed) | 281.31 | – | – |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✗ (build failed) | 1158.14 | – | – |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.85 | 14.07 | 1.056 | 14.92 | 14.10 | 1.058 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 24.69 | 23.46 | 1.052 | 23.09 | 22.74 | 1.015 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.05 | 11.16 | 0.990 | 11.08 | 11.22 | 0.988 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 23.46 | 22.59 | 1.039 | 21.50 | 21.89 | 0.982 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 44.07 | 43.03 | 1.024 | 38.83 | 39.19 | 0.991 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1078.27 | 1122.56 | 0.961 | 1079.26 | 1116.21 | 0.967 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1068.03 | 1116.21 | 0.957 | 1070.08 | 1115.23 | 0.960 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.51 | 2.49 | 1.008 | 2.78 | 4.36 | 0.638 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.54 | 2.59 | 0.983 | 2.65 | 4.33 | 0.612 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 261.56 | 261.85 | 0.999 | 261.41 | 262.44 | 0.996 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 261.41 | 261.86 | 0.998 | 261.70 | 262.29 | 0.998 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.81 | 2.87 | 0.980 | 2.83 | 4.36 | 0.649 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 578.90 | 579.91 | 0.998 | 581.26 | 581.71 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 579.92 | 579.91 | 1.000 | 579.24 | 581.62 | 0.996 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.10 | 3.08 | 1.007 | 3.13 | 3.74 | 0.837 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.93 | 365.23 | 0.996 | 363.73 | 364.26 | 0.999 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.70 | 363.48 | 0.998 | 362.89 | 363.48 | 0.998 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.51 | 33.21 | 0.889 | 31.76 | 36.14 | 0.879 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.30 | 59.91 | 0.890 | 53.36 | 60.04 | 0.889 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 122.11 | 138.32 | 0.883 | 122.11 | 138.53 | 0.881 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 53.02 | 59.96 | 0.884 | 45.29 | 53.79 | 0.842 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 558.10 | 601.07 | 0.928 | 487.94 | 520.55 | 0.937 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 89.84 | 88.48 | 1.015 | 74.00 | 76.63 | 0.966 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 77.44 | 84.89 | 0.912 | 68.96 | 71.83 | 0.960 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 572.16 | 562.50 | 1.017 | 522.49 | 515.95 | 1.013 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.06 | 5.24 | 0.967 | 5.07 | 5.28 | 0.960 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.39 | 27.45 | 0.889 | 24.42 | 27.52 | 0.887 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 267.86 | 271.50 | 0.987 | 268.00 | 271.80 | 0.986 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1044.48 | 1049.56 | 0.995 | 1045.50 | 1052.49 | 0.993 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1057.13 | 0.997 | 1055.74 | 1060.55 | 0.995 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4121.60 | 4132.81 | 0.997 | 4125.70 | 4137.70 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1041.41 | 1045.90 | 0.996 | 1043.46 | 1048.83 | 0.995 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 148.06 | 134.38 | 1.102 | 116.50 | 113.84 | 1.023 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 743.76 | 772.44 | 0.963 | 614.72 | 639.67 | 0.961 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1594.37 | 1589.23 | 1.003 | 1283.07 | 1162.23 | 1.104 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6288.38 | 6593.75 | 0.954 | 7182.34 | 7079.10 | 1.015 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.27 | 13.40 | 0.990 | 12.16 | 12.44 | 0.978 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 40.45 | 40.49 | 0.999 | 33.79 | 34.64 | 0.976 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 45.40 | 44.45 | 1.021 | 37.62 | 38.69 | 0.972 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 43.14 | 41.64 | 1.036 | 36.17 | 37.37 | 0.968 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.75 | 12.80 | 1.075 | 12.39 | 12.27 | 1.011 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 1003.01 | 989.75 | 1.013 | 794.62 | 784.91 | 1.012 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 485.12 | 479.00 | 1.013 | 410.37 | 403.44 | 1.017 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2159.62 | 2038.09 | 1.060 | 2411.52 | 1791.02 | 1.346 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 56.80 | 58.93 | 0.964 | 45.60 | 46.93 | 0.972 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 584.70 | 586.43 | 0.997 | 583.34 | 586.38 | 0.995 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 579.24 | 590.09 | 0.982 | 579.22 | 591.23 | 0.980 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2272.26 | 2274.41 | 0.999 | 2276.35 | 2276.37 | 1.000 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.88 | 34.90 | 0.913 | 26.80 | 29.16 | 0.919 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 454.91 | 442.87 | 1.027 | 455.68 | 443.73 | 1.027 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1725.44 | 1712.89 | 1.007 | 1726.46 | 1714.84 | 1.007 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 517.46 | 517.12 | 1.001 | 517.46 | 518.14 | 0.999 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.88 | 4.05 | 0.956 | 3.90 | 4.06 | 0.961 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 4.03 | 4.14 | 0.973 | 4.04 | 4.16 | 0.973 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1501.18 | 1499.02 | 1.001 | 1499.14 | 1504.15 | 0.997 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.04 | 4.14 | 0.977 | 4.04 | 4.18 | 0.966 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1499.14 | 1500.00 | 0.999 | 1504.26 | 1504.88 | 1.000 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 38.47 | 37.02 | 1.039 | 31.54 | 31.12 | 1.013 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.05 | 4.23 | 0.958 | 4.30 | 4.42 | 0.972 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.58 | 3.65 | 0.981 | 3.58 | 3.66 | 0.980 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 33.47 | 33.53 | 0.998 | 27.98 | 28.93 | 0.967 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.68 | 19.97 | 0.985 | 19.09 | 17.19 | 1.111 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.73 | 53.90 | 1.052 | 46.84 | 44.68 | 1.048 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 67.41 | 53.86 | 1.251 | 55.15 | 53.77 | 1.026 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 26.77 | 26.20 | 1.022 | 22.23 | 23.42 | 0.950 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 75.01 | 77.16 | 0.972 | 62.30 | 69.53 | 0.896 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 78.55 | 77.48 | 1.014 | 64.25 | 63.48 | 1.012 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 165.21 | 173.04 | 0.955 | 145.68 | 143.05 | 1.018 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 721.24 | 759.76 | 0.949 | 649.90 | 650.55 | 0.999 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.44 | 2.17 | 1.127 | 2.73 | 3.27 | 0.837 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.44 | 2.17 | 1.125 | 2.68 | 3.19 | 0.839 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 42.11 | 33.36 | 1.262 | 35.00 | 27.38 | 1.278 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.11 | 4.99 | 1.226 | 6.12 | 5.00 | 1.224 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.82 | 2.74 | 1.028 | 2.85 | 3.22 | 0.886 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.65 | 57.31 | 1.006 | 57.65 | 57.44 | 1.004 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.37 | 9.35 | 1.002 | 9.38 | 9.36 | 1.003 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.56 | 3.27 | 1.091 | 3.53 | 3.27 | 1.078 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.24 | 237.18 | 0.988 | 234.50 | 237.49 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.70 | 9.50 | 1.022 | 9.53 | 9.40 | 1.014 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 25.75 | 25.13 | 1.025 | 23.90 | 23.78 | 1.005 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 25.89 | 25.34 | 1.022 | 23.88 | 23.63 | 1.011 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 58.39 | 58.08 | 1.005 | 48.18 | 48.13 | 1.001 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 186.03 | 192.59 | 0.966 | 157.27 | 159.08 | 0.989 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 192.51 | 193.09 | 0.997 | 161.79 | 158.04 | 1.024 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 181.17 | 180.93 | 1.001 | 148.01 | 156.91 | 0.943 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.42 | 627.28 | 1.003 | 629.09 | 627.28 | 1.003 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 108.63 | 105.64 | 1.028 | 84.99 | 83.47 | 1.018 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.02 | 2.19 | 0.921 | 2.66 | 3.94 | 0.675 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.16 | 2.33 | 0.923 | 2.61 | 3.81 | 0.683 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.29 | 2.34 | 0.980 | 2.87 | 3.88 | 0.740 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.37 | 2.52 | 0.939 | 2.84 | 3.92 | 0.725 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.94 | 4.33 | 0.910 | 3.95 | 4.34 | 0.911 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.40 | 5.29 | 0.832 | 4.39 | 5.32 | 0.827 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.57 | 13.81 | 0.910 | 11.23 | 12.84 | 0.874 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.42 | 3.32 | 1.032 | 3.75 | 4.51 | 0.831 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.73 | 9.43 | 1.032 | 9.74 | 9.47 | 1.028 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.25 | 6.20 | 1.008 | 6.25 | 8.25 | 0.758 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 10.01 | 10.32 | 0.969 | 9.98 | 10.38 | 0.961 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.56 | 7.62 | 0.992 | 7.59 | 8.07 | 0.941 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.19 | 22.86 | 0.971 | 22.21 | 22.91 | 0.969 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.27 | 17.88 | 0.798 | 14.29 | 17.94 | 0.796 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 65.18 | 56.86 | 1.146 | 54.35 | 50.07 | 1.086 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.32 | 23.29 | 1.044 | 23.19 | 23.26 | 0.997 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.78 | 270.91 | 0.977 | 263.46 | 269.02 | 0.979 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.46 | 270.51 | 0.974 | 262.14 | 268.73 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1045.50 | 1061.52 | 0.985 | 1044.48 | 1064.94 | 0.981 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 390.96 | 394.43 | 0.991 | 386.25 | 392.97 | 0.983 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 279.70 | 268.14 | 1.043 | 275.02 | 263.81 | 1.042 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.15 | 2.09 | 1.027 | 2.77 | 3.16 | 0.874 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 65.29 | 64.88 | 1.006 | 65.57 | 65.02 | 1.008 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.16 | 10.54 | 0.963 | 10.13 | 10.55 | 0.960 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.74 | 2.82 | 0.974 | 2.77 | 3.06 | 0.906 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.76 | 2.92 | 0.944 | 2.83 | 3.04 | 0.931 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.23 | 8.23 | 0.879 | 6.76 | 7.44 | 0.908 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 72.21 | 83.10 | 0.869 | 62.71 | 70.69 | 0.887 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.33 | 6.34 | 0.997 | 6.49 | 6.39 | 1.014 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.32 | 2.47 | 0.938 | 2.65 | 3.07 | 0.863 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 67.46 | 69.28 | 0.974 | 66.30 | 68.39 | 0.969 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.42 | 2.48 | 0.973 | 2.75 | 3.06 | 0.898 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.51 | 2.56 | 0.978 | 2.71 | 2.95 | 0.917 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.52 | 7.70 | 0.976 | 7.29 | 7.25 | 1.006 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 265.51 | 266.38 | 0.997 | 265.51 | 266.82 | 0.995 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.48 | 2.56 | 0.970 | 2.73 | 3.00 | 0.910 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.46 | 7.77 | 0.959 | 7.28 | 7.41 | 0.982 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.67 | 2.75 | 0.971 | 2.72 | 2.93 | 0.928 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.81 | 2.86 | 0.980 | 2.82 | 2.97 | 0.948 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 11.02 | 10.94 | 1.006 | 10.42 | 10.43 | 0.999 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 571.05 | 572.75 | 0.997 | 571.73 | 572.43 | 0.999 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.70 | 2.86 | 0.944 | 2.79 | 3.00 | 0.932 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 569.70 | 571.70 | 0.997 | 570.69 | 573.81 | 0.995 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.68 | 2.71 | 0.987 | 2.74 | 3.09 | 0.886 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 64.69 | 68.96 | 0.938 | 54.89 | 59.27 | 0.926 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.01 | 2.92 | 1.032 | 3.00 | 3.23 | 0.929 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.06 | 2.92 | 1.048 | 3.08 | 3.16 | 0.973 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.76 | 11.53 | 1.107 | 11.48 | 10.15 | 1.131 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 162.65 | 162.64 | 1.000 | 162.05 | 162.48 | 0.997 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.18 | 3.06 | 1.040 | 3.35 | 3.25 | 1.032 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 162.22 | 162.48 | 0.998 | 161.96 | 162.48 | 0.997 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.14 | 3.06 | 1.027 | 3.19 | 3.19 | 1.002 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 164.44 | 164.78 | 0.998 | 162.90 | 163.57 | 0.996 |
