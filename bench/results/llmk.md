# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.074 | 1.002 |
| awq_gemv | 6/6 | 1.013 | 0.978 |
| bnb_4bit | 8/8 | 0.976 | 0.942 |
| causal_conv1d | 8/8 | 0.989 | 0.904 |
| exllamav2_qgemm | 4/4 | 0.950 | 0.943 |
| flash_attn2 | 7/7 | 0.971 | 0.916 |
| flashinfer_decode | 7/7 | 0.994 | 0.966 |
| flashinfer_misc | 13/13 | 0.973 | 0.883 |
| flashinfer_prefill | 5/5 | 0.955 | 0.894 |
| ft_mmha | 7/7 | 0.972 | 0.888 |
| mamba_scan | 4/4 | 0.972 | 0.941 |
| marlin | 5/8 | 1.012 | 0.987 |
| megatron_softmax | 7/7 | 0.974 | 0.806 |
| unit_ptx | 8/8 | 0.999 | nan |
| vllm_activation | 9/9 | 0.978 | 0.953 |
| vllm_awq | 8/8 | 0.977 | 0.902 |
| vllm_cache | 9/9 | 1.083 | 0.988 |
| vllm_gptq | 9/9 | 1.015 | 0.981 |
| vllm_moe | 13/13 | 0.990 | 0.843 |
| vllm_paged_attention | 8/8 | 0.991 | 0.799 |
| vllm_quant | 10/10 | 0.943 | 0.837 |
| vllm_rmsnorm | 14/14 | 0.985 | 0.936 |
| vllm_rotary | 8/8 | 1.035 | 0.998 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.08 | 9.23 | 1.092 | 10.10 | 9.26 | 1.091 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.25 | 9.48 | 1.081 | 10.26 | 9.48 | 1.082 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 17.99 | 16.32 | 1.102 | 15.68 | 14.67 | 1.069 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 275.31 | 272.97 | 1.009 | 272.53 | 272.53 | 1.000 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.96 | 7.47 | 1.065 | 8.74 | 8.22 | 1.063 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.35 | 10.57 | 1.074 | 10.47 | 10.18 | 1.029 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.24 | 271.80 | 1.002 | 271.94 | 272.25 | 0.999 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.55 | 16.57 | 1.180 | 17.25 | 15.94 | 1.082 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.20 | 9.62 | 1.060 | 9.30 | 9.02 | 1.031 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 32.22 | 31.87 | 1.011 | 26.96 | 26.53 | 1.017 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 30.80 | 31.43 | 0.980 | 26.28 | 25.88 | 1.015 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 17.50 | 17.43 | 1.004 | 16.98 | 15.47 | 1.097 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 59.39 | 56.62 | 1.049 | 49.38 | 48.40 | 1.020 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 60.74 | 62.07 | 0.978 | 51.25 | 49.89 | 1.027 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 273.55 | 264.63 | 1.034 | 273.41 | 265.07 | 1.031 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1009.14 | 1019.04 | 0.990 | 891.90 | 804.93 | 1.108 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 95.65 | 94.33 | 1.014 | 71.68 | 64.19 | 1.117 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 632.49 | 648.60 | 0.975 | 632.49 | 648.93 | 0.975 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 25.54 | 27.12 | 0.942 | 21.54 | 24.49 | 0.879 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 87.30 | 91.05 | 0.959 | 68.53 | 74.97 | 0.914 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 25.49 | 26.67 | 0.956 | 21.48 | 22.59 | 0.951 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 85.66 | 90.75 | 0.944 | 68.11 | 74.82 | 0.910 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.45 | 21.98 | 1.021 | 19.98 | 20.05 | 0.997 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 44.60 | 45.17 | 0.987 | 37.03 | 37.65 | 0.984 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 351.44 | 352.25 | 0.998 | 351.44 | 355.96 | 0.987 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1398.78 | 1404.05 | 0.996 | 1400.74 | 1405.03 | 0.997 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 52.69 | 58.27 | 0.904 | 44.50 | 47.59 | 0.935 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 388.30 | 379.88 | 1.022 | 388.30 | 380.96 | 1.019 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.39 | 2.42 | 0.987 | 2.75 | 3.21 | 0.855 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.36 | 13.32 | 1.003 | 13.30 | 13.28 | 1.002 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 8.79 | 9.21 | 0.954 | 8.18 | 8.51 | 0.962 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 26.97 | 28.13 | 0.959 | 23.21 | 24.08 | 0.964 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 53.70 | 56.95 | 0.943 | 45.42 | 46.47 | 0.977 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 174.40 | 184.72 | 0.944 | 145.17 | 151.00 | 0.961 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 602.62 | 626.69 | 0.962 | 546.05 | 510.30 | 1.070 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 177.78 | 190.39 | 0.934 | 160.53 | 154.62 | 1.038 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2328.58 | 2542.60 | 0.916 | 2422.78 | 2543.58 | 0.953 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 1032.70 | 1016.85 | 1.016 | 832.00 | 822.82 | 1.011 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 26.98 | 27.43 | 0.984 | 26.81 | 27.54 | 0.973 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 281.31 | 281.60 | 0.999 | 281.15 | 281.74 | 0.998 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1150.98 | 1158.20 | 0.994 | 1134.59 | 1131.84 | 1.002 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.90 | 15.43 | 0.966 | 14.95 | 15.44 | 0.968 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 24.24 | 23.76 | 1.020 | 22.96 | 23.05 | 0.996 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.00 | 11.19 | 0.983 | 11.04 | 11.25 | 0.981 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 22.34 | 22.45 | 0.995 | 21.21 | 21.54 | 0.985 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 41.98 | 41.43 | 1.013 | 37.26 | 37.81 | 0.985 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1081.34 | 1086.43 | 0.995 | 1083.39 | 1088.38 | 0.995 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1067.01 | 1084.47 | 0.984 | 1069.06 | 1087.40 | 0.983 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.49 | 2.50 | 0.996 | 2.76 | 4.35 | 0.634 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.53 | 2.52 | 1.002 | 2.67 | 4.33 | 0.618 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 265.65 | 265.95 | 0.999 | 265.51 | 266.10 | 0.998 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 264.92 | 265.36 | 0.998 | 265.65 | 265.95 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.80 | 2.80 | 0.999 | 2.82 | 4.33 | 0.651 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 575.15 | 574.46 | 1.001 | 575.83 | 576.50 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 575.49 | 575.85 | 0.999 | 576.51 | 575.76 | 1.001 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.08 | 3.07 | 1.001 | 3.11 | 3.85 | 0.808 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.11 | 361.72 | 1.004 | 362.90 | 362.31 | 1.002 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.50 | 362.69 | 0.999 | 362.50 | 362.89 | 0.999 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.47 | 33.17 | 0.888 | 30.96 | 34.97 | 0.885 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.33 | 59.81 | 0.892 | 53.36 | 59.94 | 0.890 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.92 | 138.11 | 0.883 | 122.05 | 138.46 | 0.881 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 49.88 | 55.77 | 0.894 | 42.67 | 51.14 | 0.834 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 581.38 | 591.88 | 0.982 | 491.26 | 516.76 | 0.951 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 88.38 | 89.34 | 0.989 | 73.65 | 76.15 | 0.967 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 80.22 | 85.65 | 0.937 | 66.70 | 71.33 | 0.935 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 575.74 | 590.33 | 0.975 | 485.12 | 499.27 | 0.972 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.01 | 5.29 | 0.947 | 5.04 | 5.30 | 0.950 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.33 | 27.39 | 0.888 | 24.35 | 27.45 | 0.887 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 267.85 | 271.36 | 0.987 | 268.13 | 271.95 | 0.986 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1044.48 | 1049.56 | 0.995 | 1045.50 | 1053.71 | 0.992 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1057.13 | 0.997 | 1055.74 | 1060.06 | 0.996 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4123.65 | 4132.81 | 0.998 | 4124.67 | 4135.74 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1042.43 | 1045.90 | 0.997 | 1043.46 | 1049.80 | 0.994 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 141.37 | 140.77 | 1.004 | 116.13 | 113.24 | 1.026 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 742.74 | 789.18 | 0.941 | 637.61 | 639.32 | 0.997 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1533.95 | 1548.34 | 0.991 | 1168.38 | 1141.60 | 1.023 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6365.18 | 6669.43 | 0.954 | 7289.86 | 7084.96 | 1.029 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 12.53 | 12.69 | 0.987 | 11.46 | 12.48 | 0.918 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.02 | 38.05 | 0.999 | 31.74 | 32.52 | 0.976 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 42.85 | 42.55 | 1.007 | 39.02 | 36.36 | 1.073 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 41.24 | 41.00 | 1.006 | 34.16 | 35.14 | 0.972 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.11 | 12.34 | 1.063 | 11.90 | 11.74 | 1.014 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 910.34 | 950.20 | 0.958 | 733.68 | 725.59 | 1.011 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 477.39 | 461.23 | 1.035 | 385.43 | 381.35 | 1.011 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2017.28 | 2008.30 | 1.004 | 1745.92 | 1769.53 | 0.987 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 45.53 | 56.49 | 0.806 | 44.65 | 45.67 | 0.978 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 586.75 | 588.13 | 0.998 | 587.74 | 589.80 | 0.997 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 571.05 | 571.37 | 0.999 | 572.08 | 576.82 | 0.992 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2277.38 | 2278.32 | 1.000 | 2278.40 | 2281.25 | 0.999 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.27 | 31.32 | 0.998 | 26.02 | 27.38 | 0.950 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 454.66 | 441.28 | 1.030 | 453.89 | 441.41 | 1.028 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1729.54 | 1721.68 | 1.005 | 1731.58 | 1723.63 | 1.005 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 517.81 | 518.49 | 0.999 | 518.14 | 519.51 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.89 | 4.08 | 0.953 | 3.89 | 4.09 | 0.952 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 3.93 | 4.12 | 0.953 | 3.95 | 4.17 | 0.948 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1501.18 | 1500.24 | 1.001 | 1502.21 | 1504.39 | 0.999 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 3.92 | 4.11 | 0.954 | 3.96 | 4.15 | 0.953 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1502.21 | 1500.00 | 1.001 | 1500.16 | 1503.91 | 0.998 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 37.54 | 36.45 | 1.030 | 31.63 | 30.75 | 1.029 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.04 | 4.21 | 0.959 | 4.21 | 4.40 | 0.956 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.51 | 3.60 | 0.976 | 3.53 | 3.62 | 0.977 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 32.73 | 33.44 | 0.979 | 29.53 | 28.71 | 1.029 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 17.38 | 19.27 | 0.902 | 16.78 | 17.30 | 0.970 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 55.60 | 52.57 | 1.058 | 45.68 | 43.60 | 1.048 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 65.19 | 63.43 | 1.028 | 54.56 | 53.57 | 1.018 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 25.61 | 26.25 | 0.976 | 21.72 | 22.73 | 0.956 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 73.26 | 74.35 | 0.985 | 61.03 | 64.58 | 0.945 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 78.72 | 76.56 | 1.028 | 66.43 | 61.82 | 1.075 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 156.33 | 172.27 | 0.907 | 130.73 | 143.05 | 0.914 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 689.84 | 733.24 | 0.941 | 650.24 | 651.37 | 0.998 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.44 | 2.16 | 1.133 | 2.77 | 3.30 | 0.839 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.45 | 2.23 | 1.101 | 2.69 | 3.22 | 0.837 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 40.58 | 33.41 | 1.215 | 34.70 | 29.56 | 1.174 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.08 | 5.00 | 1.217 | 6.11 | 5.01 | 1.221 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.81 | 2.75 | 1.020 | 2.85 | 3.33 | 0.857 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.74 | 57.41 | 1.006 | 57.74 | 57.53 | 1.004 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.37 | 9.36 | 1.001 | 9.38 | 9.37 | 1.001 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.54 | 3.24 | 1.092 | 3.55 | 3.30 | 1.076 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.37 | 237.18 | 0.988 | 234.50 | 237.43 | 0.988 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.65 | 9.42 | 1.025 | 9.46 | 9.24 | 1.024 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 25.42 | 24.42 | 1.041 | 23.31 | 23.62 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 25.97 | 24.64 | 1.054 | 24.17 | 24.47 | 0.988 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 55.22 | 56.32 | 0.981 | 46.45 | 46.87 | 0.991 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 185.42 | 186.92 | 0.992 | 151.87 | 152.72 | 0.994 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 184.16 | 186.77 | 0.986 | 151.95 | 165.09 | 0.920 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 175.03 | 167.93 | 1.042 | 142.26 | 142.26 | 1.000 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.08 | 628.09 | 1.002 | 629.42 | 628.42 | 1.002 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 101.78 | 100.52 | 1.012 | 85.04 | 83.20 | 1.022 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.04 | 2.03 | 1.007 | 2.66 | 3.56 | 0.747 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.19 | 2.16 | 1.012 | 2.59 | 3.48 | 0.745 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.33 | 2.17 | 1.076 | 2.58 | 3.49 | 0.739 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.34 | 2.37 | 0.987 | 2.57 | 3.51 | 0.733 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.96 | 4.09 | 0.969 | 3.97 | 4.13 | 0.960 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.41 | 5.23 | 0.843 | 4.41 | 5.24 | 0.842 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 11.93 | 12.99 | 0.918 | 10.82 | 12.32 | 0.878 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.43 | 3.28 | 1.047 | 3.53 | 4.19 | 0.844 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.74 | 9.45 | 1.031 | 9.75 | 9.47 | 1.030 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.22 | 6.00 | 1.036 | 6.24 | 7.50 | 0.832 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.92 | 10.17 | 0.975 | 9.91 | 10.24 | 0.967 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.76 | 7.67 | 1.011 | 7.76 | 7.73 | 1.004 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.30 | 22.84 | 0.976 | 22.34 | 22.89 | 0.976 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.31 | 17.91 | 0.799 | 14.31 | 18.04 | 0.794 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 63.52 | 54.27 | 1.170 | 52.49 | 46.48 | 1.129 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 23.53 | 23.15 | 1.016 | 23.13 | 23.05 | 1.003 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.19 | 269.62 | 0.980 | 262.88 | 268.45 | 0.979 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 262.88 | 269.74 | 0.975 | 261.85 | 268.73 | 0.974 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1060.06 | 0.985 | 1045.50 | 1063.96 | 0.983 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 389.94 | 392.58 | 0.993 | 385.84 | 391.60 | 0.985 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 278.97 | 266.39 | 1.047 | 275.89 | 264.44 | 1.043 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.13 | 2.15 | 0.993 | 2.75 | 3.16 | 0.870 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 53.11 | 52.91 | 1.004 | 53.08 | 52.99 | 1.002 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.13 | 10.54 | 0.961 | 10.13 | 10.55 | 0.960 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.73 | 2.85 | 0.959 | 2.80 | 2.99 | 0.935 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.80 | 2.90 | 0.965 | 2.83 | 3.05 | 0.930 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 6.95 | 7.56 | 0.919 | 6.66 | 7.26 | 0.917 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 65.19 | 76.53 | 0.852 | 56.13 | 59.94 | 0.937 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.26 | 6.17 | 1.016 | 6.55 | 6.33 | 1.034 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.32 | 2.46 | 0.944 | 2.66 | 3.07 | 0.865 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 49.84 | 59.51 | 0.837 | 50.31 | 52.02 | 0.967 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.46 | 2.47 | 0.994 | 2.73 | 3.14 | 0.869 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.47 | 2.49 | 0.992 | 2.68 | 3.06 | 0.876 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.37 | 7.37 | 1.000 | 7.25 | 7.17 | 1.011 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 266.24 | 266.97 | 0.997 | 265.95 | 267.12 | 0.996 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.46 | 2.48 | 0.992 | 2.72 | 3.05 | 0.893 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.31 | 7.42 | 0.985 | 7.24 | 7.27 | 0.996 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.70 | 2.72 | 0.992 | 2.69 | 2.95 | 0.913 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.74 | 2.85 | 0.962 | 2.77 | 2.98 | 0.933 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.69 | 10.63 | 1.005 | 10.53 | 10.36 | 1.017 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 567.98 | 567.63 | 1.001 | 569.32 | 568.97 | 1.001 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.74 | 2.85 | 0.962 | 2.73 | 2.98 | 0.919 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 568.66 | 568.28 | 1.001 | 569.34 | 570.07 | 0.999 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.65 | 2.72 | 0.975 | 2.74 | 3.08 | 0.890 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 62.35 | 66.59 | 0.936 | 54.47 | 59.75 | 0.912 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.87 | 1.048 | 3.03 | 3.26 | 0.929 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.06 | 2.95 | 1.037 | 3.09 | 3.17 | 0.974 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.40 | 11.15 | 1.113 | 10.91 | 9.78 | 1.115 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 162.39 | 162.47 | 1.000 | 162.05 | 162.39 | 0.998 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.00 | 1.051 | 3.31 | 3.21 | 1.030 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 162.05 | 162.39 | 0.998 | 161.88 | 162.39 | 0.997 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.15 | 3.02 | 1.044 | 3.26 | 3.19 | 1.022 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 164.44 | 164.77 | 0.998 | 162.99 | 163.68 | 0.996 |
