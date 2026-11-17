# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.075 | 1.002 |
| awq_gemv | 6/6 | 1.026 | 1.001 |
| bnb_4bit | 8/8 | 0.972 | 0.891 |
| causal_conv1d | 8/8 | 0.989 | 0.913 |
| exllamav2_qgemm | 4/4 | 0.989 | 0.947 |
| flash_attn2 | 0/7 | nan | nan |
| flashinfer_decode | 7/7 | 1.013 | 0.961 |
| flashinfer_misc | 13/13 | 0.964 | 0.882 |
| flashinfer_prefill | 5/5 | 0.922 | 0.844 |
| ft_mmha | 7/7 | 0.973 | 0.886 |
| mamba_scan | 4/4 | 0.843 | 0.798 |
| marlin | 5/8 | 1.024 | 0.990 |
| megatron_softmax | 7/7 | 0.995 | 0.967 |
| unit_ptx | 8/8 | 0.999 | nan |
| vllm_activation | 9/9 | 0.977 | 0.940 |
| vllm_awq | 8/8 | 0.997 | 0.929 |
| vllm_cache | 9/9 | 1.092 | 0.987 |
| vllm_gptq | 9/9 | 0.984 | 0.923 |
| vllm_moe | 13/13 | 0.954 | 0.832 |
| vllm_paged_attention | 8/8 | 0.991 | 0.804 |
| vllm_quant | 0/10 | nan | nan |
| vllm_rmsnorm | 14/14 | 0.967 | 0.899 |
| vllm_rotary | 8/8 | 1.051 | 1.020 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.08 | 9.22 | 1.094 | 10.08 | 9.25 | 1.090 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.24 | 9.48 | 1.080 | 10.26 | 9.51 | 1.079 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.35 | 14.97 | 1.226 | 15.89 | 15.01 | 1.059 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 275.89 | 275.46 | 1.002 | 274.73 | 275.74 | 0.996 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 8.00 | 7.56 | 1.058 | 8.83 | 8.35 | 1.056 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.16 | 10.49 | 1.064 | 10.45 | 10.20 | 1.024 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 273.26 | 272.39 | 1.003 | 272.82 | 271.94 | 1.003 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.60 | 18.02 | 1.088 | 17.10 | 16.33 | 1.047 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 9.86 | 9.70 | 1.017 | 9.77 | 9.40 | 1.040 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 32.47 | 31.77 | 1.022 | 27.79 | 27.39 | 1.015 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 32.68 | 31.43 | 1.040 | 27.83 | 26.87 | 1.036 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 18.19 | 17.49 | 1.040 | 16.20 | 15.84 | 1.023 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 61.34 | 59.03 | 1.039 | 51.04 | 54.55 | 0.936 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 62.58 | 62.51 | 1.001 | 53.08 | 51.73 | 1.026 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 272.24 | 266.25 | 1.022 | 272.67 | 266.67 | 1.023 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1017.34 | 1033.20 | 0.985 | 883.18 | 845.21 | 1.045 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 101.91 | 95.27 | 1.070 | 74.36 | 69.34 | 1.072 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.81 | 643.72 | 0.981 | 632.15 | 644.04 | 0.982 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 24.63 | 27.65 | 0.891 | 22.02 | 23.26 | 0.947 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 87.22 | 92.19 | 0.946 | 70.47 | 76.72 | 0.919 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.08 | 27.45 | 0.950 | 22.22 | 23.18 | 0.958 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 86.23 | 91.61 | 0.941 | 70.11 | 75.91 | 0.924 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.19 | 22.62 | 0.981 | 19.25 | 19.86 | 0.969 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 46.43 | 45.10 | 1.030 | 38.10 | 38.68 | 0.985 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 351.23 | 353.27 | 0.994 | 351.23 | 352.88 | 0.995 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1400.83 | 1405.03 | 0.997 | 1402.88 | 1407.96 | 0.996 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 53.43 | 58.50 | 0.913 | 44.53 | 49.12 | 0.907 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 387.84 | 380.76 | 1.019 | 388.61 | 380.47 | 1.021 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.40 | 2.41 | 0.993 | 2.77 | 3.31 | 0.835 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.49 | 13.66 | 0.987 | 13.31 | 13.36 | 0.996 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.00 | 9.45 | 0.952 | 8.55 | 8.86 | 0.965 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.06 | 28.58 | 0.947 | 24.98 | 25.18 | 0.992 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 56.25 | 50.84 | 1.106 | 47.18 | 50.84 | 0.928 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 187.00 | 194.99 | 0.959 | 158.33 | 159.23 | 0.994 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✗ (build failed) | 608.60 | – | – |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✗ (build failed) | 177.70 | – | – |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✗ (build failed) | 2400.26 | – | – |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✗ (build failed) | 1059.33 | – | – |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✗ (build failed) | 27.09 | – | – |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✗ (build failed) | 281.60 | – | – |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✗ (build failed) | 1159.17 | – | – |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.89 | 14.06 | 1.059 | 14.96 | 14.07 | 1.063 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 24.90 | 23.68 | 1.051 | 23.11 | 22.63 | 1.021 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.06 | 11.07 | 0.999 | 11.07 | 11.09 | 0.999 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 22.96 | 21.93 | 1.047 | 21.67 | 21.97 | 0.987 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 43.99 | 43.52 | 1.011 | 38.64 | 39.10 | 0.988 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1078.27 | 1111.82 | 0.970 | 1079.30 | 1103.03 | 0.978 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1068.03 | 1110.84 | 0.961 | 1069.06 | 1106.93 | 0.966 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.44 | 2.48 | 0.983 | 2.99 | 4.39 | 0.681 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.59 | 2.60 | 0.994 | 2.88 | 4.38 | 0.659 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 259.37 | 268.43 | 0.966 | 259.07 | 268.58 | 0.965 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 259.37 | 268.43 | 0.966 | 259.66 | 268.59 | 0.967 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.85 | 2.88 | 0.991 | 2.88 | 4.25 | 0.679 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 577.88 | 577.23 | 1.001 | 580.61 | 579.59 | 1.002 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 579.92 | 578.21 | 1.003 | 580.61 | 580.57 | 1.000 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.08 | 3.10 | 0.993 | 3.12 | 3.74 | 0.834 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.11 | 363.38 | 0.999 | 363.73 | 363.38 | 1.001 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.50 | 363.77 | 0.996 | 363.11 | 364.55 | 0.996 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.44 | 33.25 | 0.885 | 30.34 | 35.55 | 0.854 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.30 | 59.88 | 0.890 | 53.36 | 60.04 | 0.889 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.86 | 138.18 | 0.882 | 122.05 | 138.53 | 0.881 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 51.45 | 60.97 | 0.844 | 43.50 | 54.27 | 0.801 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 598.02 | 614.42 | 0.973 | 514.30 | 549.24 | 0.936 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 88.69 | 95.13 | 0.932 | 76.72 | 79.96 | 0.960 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 82.77 | 89.17 | 0.928 | 68.96 | 74.18 | 0.930 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 583.94 | 622.72 | 0.938 | 497.66 | 531.58 | 0.936 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.04 | 5.24 | 0.963 | 5.04 | 5.29 | 0.953 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.34 | 27.48 | 0.886 | 24.36 | 27.52 | 0.885 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 268.14 | 271.66 | 0.987 | 268.14 | 272.10 | 0.985 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1043.46 | 1049.56 | 0.994 | 1045.50 | 1051.76 | 0.994 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1057.62 | 0.996 | 1055.74 | 1060.06 | 0.996 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4124.67 | 4134.77 | 0.998 | 4126.72 | 4139.65 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1041.41 | 1045.90 | 0.996 | 1043.46 | 1048.83 | 0.995 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 145.79 | 165.38 | 0.882 | 121.22 | 133.56 | 0.908 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 776.53 | 972.81 | 0.798 | 635.90 | 860.69 | 0.739 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1538.05 | 1715.09 | 0.897 | 1226.75 | 1591.31 | 0.771 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6628.35 | 8287.11 | 0.800 | 7527.42 | 8665.04 | 0.869 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.27 | 13.40 | 0.990 | 12.16 | 12.44 | 0.978 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 40.45 | 40.49 | 0.999 | 33.79 | 34.64 | 0.976 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 45.40 | 44.45 | 1.021 | 37.62 | 38.69 | 0.972 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 43.14 | 41.64 | 1.036 | 36.17 | 37.37 | 0.968 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.75 | 12.80 | 1.075 | 12.39 | 12.27 | 1.011 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 1003.01 | 989.75 | 1.013 | 794.62 | 784.91 | 1.012 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 485.12 | 479.00 | 1.013 | 410.37 | 403.44 | 1.017 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2159.62 | 2038.09 | 1.060 | 2411.52 | 1791.02 | 1.346 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 57.37 | 59.04 | 0.972 | 46.70 | 47.85 | 0.976 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 577.20 | 579.22 | 0.996 | 576.17 | 579.59 | 0.994 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 576.17 | 576.17 | 1.000 | 575.83 | 576.82 | 0.998 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2272.26 | 2274.41 | 0.999 | 2273.28 | 2275.39 | 0.999 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 32.56 | 33.66 | 0.967 | 27.27 | 29.26 | 0.932 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 454.40 | 443.60 | 1.024 | 452.61 | 443.48 | 1.021 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1730.56 | 1718.75 | 1.007 | 1733.63 | 1719.73 | 1.008 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 516.78 | 517.46 | 0.999 | 517.12 | 518.49 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.87 | 4.06 | 0.952 | 3.89 | 4.07 | 0.957 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 3.97 | 4.16 | 0.955 | 3.97 | 4.18 | 0.951 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1500.16 | 1500.98 | 0.999 | 1502.21 | 1503.42 | 0.999 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.01 | 4.17 | 0.962 | 4.00 | 4.19 | 0.954 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1500.16 | 1466.31 | 1.023 | 1504.26 | 1467.29 | 1.025 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 37.09 | 36.57 | 1.014 | 32.86 | 31.20 | 1.053 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.07 | 4.21 | 0.967 | 4.28 | 4.41 | 0.970 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.57 | 3.64 | 0.980 | 3.57 | 3.63 | 0.983 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 32.52 | 34.58 | 0.940 | 28.20 | 29.12 | 0.968 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.97 | 18.83 | 1.061 | 17.18 | 17.15 | 1.002 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.25 | 53.46 | 1.052 | 47.18 | 45.01 | 1.048 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 67.06 | 65.54 | 1.023 | 57.37 | 54.15 | 1.059 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 26.02 | 26.04 | 1.000 | 22.43 | 23.08 | 0.972 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 74.46 | 76.05 | 0.979 | 62.75 | 63.79 | 0.984 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 77.46 | 78.40 | 0.988 | 65.64 | 63.73 | 1.030 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 161.59 | 173.92 | 0.929 | 130.80 | 148.31 | 0.882 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 712.02 | 747.23 | 0.953 | 650.58 | 650.88 | 1.000 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.46 | 2.12 | 1.157 | 2.77 | 3.27 | 0.846 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.46 | 2.25 | 1.093 | 2.70 | 3.26 | 0.829 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 43.10 | 34.06 | 1.266 | 34.87 | 27.60 | 1.263 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.08 | 4.99 | 1.219 | 6.09 | 4.99 | 1.220 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.89 | 2.77 | 1.044 | 2.86 | 3.29 | 0.871 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.62 | 57.34 | 1.005 | 57.62 | 57.37 | 1.004 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.38 | 9.28 | 1.010 | 9.39 | 9.31 | 1.008 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.48 | 3.23 | 1.080 | 3.52 | 3.27 | 1.075 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.88 | 237.85 | 0.987 | 235.01 | 238.16 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.56 | 10.02 | 0.953 | 9.68 | 9.87 | 0.980 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 24.73 | 26.79 | 0.923 | 24.26 | 24.47 | 0.992 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 24.44 | 24.91 | 0.981 | 24.61 | 24.32 | 1.012 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 56.84 | 57.02 | 0.997 | 48.05 | 49.70 | 0.967 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 188.93 | 192.42 | 0.982 | 157.61 | 158.73 | 0.993 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 188.93 | 192.00 | 0.984 | 157.53 | 158.63 | 0.993 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 179.83 | 179.99 | 0.999 | 147.30 | 149.66 | 0.984 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.42 | 628.09 | 1.002 | 630.10 | 628.09 | 1.003 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 106.05 | 101.97 | 1.040 | 84.99 | 83.75 | 1.015 |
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
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.32 | 17.82 | 0.804 | 14.34 | 17.91 | 0.800 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 63.89 | 55.27 | 1.156 | 53.33 | 47.70 | 1.118 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 23.91 | 23.15 | 1.033 | 23.29 | 22.84 | 1.020 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.78 | 270.33 | 0.979 | 262.73 | 268.87 | 0.977 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.17 | 270.16 | 0.974 | 261.85 | 268.45 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1060.55 | 0.985 | 1044.48 | 1062.99 | 0.983 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 390.96 | 393.85 | 0.993 | 386.25 | 391.99 | 0.985 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 279.11 | 269.32 | 1.036 | 273.70 | 266.04 | 1.029 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✗ (build failed) | 2.12 | – | – |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✗ (build failed) | 52.89 | – | – |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✗ (build failed) | 10.31 | – | – |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✗ (build failed) | 2.71 | – | – |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✗ (build failed) | 2.86 | – | – |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✗ (build failed) | 7.18 | – | – |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✗ (build failed) | 66.37 | – | – |
| vllm_quant | int8_static_bf16_t512_h4096 | ✗ (build failed) | 6.25 | – | – |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✗ (build failed) | 2.31 | – | – |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✗ (build failed) | 49.86 | – | – |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.43 | 2.47 | 0.981 | 3.44 | 3.10 | 1.111 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.52 | 2.51 | 1.006 | 2.71 | 3.04 | 0.892 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.38 | 7.50 | 0.984 | 7.26 | 7.22 | 1.005 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 264.34 | 269.31 | 0.982 | 264.49 | 269.46 | 0.982 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.44 | 2.50 | 0.973 | 2.68 | 3.06 | 0.878 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.31 | 7.45 | 0.981 | 7.25 | 7.26 | 0.999 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.66 | 2.77 | 0.961 | 3.31 | 2.96 | 1.118 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.73 | 2.90 | 0.942 | 2.77 | 2.98 | 0.933 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.58 | 10.98 | 0.964 | 10.47 | 10.46 | 1.001 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 571.05 | 571.78 | 0.999 | 571.39 | 572.43 | 0.998 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.67 | 2.91 | 0.917 | 2.72 | 2.94 | 0.925 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 570.37 | 571.37 | 0.998 | 570.71 | 571.37 | 0.999 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.66 | 2.77 | 0.959 | 2.75 | 3.24 | 0.851 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 63.14 | 70.23 | 0.899 | 54.92 | 59.07 | 0.930 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.92 | 1.028 | 3.03 | 3.24 | 0.935 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.06 | 2.96 | 1.033 | 3.09 | 3.18 | 0.971 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.23 | 10.59 | 1.155 | 11.31 | 10.05 | 1.125 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 161.88 | 156.93 | 1.032 | 160.77 | 153.77 | 1.045 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.14 | 3.07 | 1.022 | 3.34 | 3.24 | 1.031 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 161.45 | 156.59 | 1.031 | 160.51 | 153.69 | 1.044 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.13 | 3.07 | 1.020 | 3.32 | 3.23 | 1.028 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 160.51 | 146.52 | 1.095 | 158.72 | 143.12 | 1.109 |
