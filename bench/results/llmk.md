# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check. Geomeans and worst cases cover the timed cases that pass in both builds; a case cu2sycl fails counts against 'cases passed'. Every case left out of the counts is listed under 'Excluded cases' with its reason.

| kernel | cases passed | device geomean | device worst | stream geomean | stream worst |
|---|---|---:|---:|---:|---:|
| apex_layernorm | 8/8 | 1.066 | 0.999 | 1.048 | 0.998 |
| awq_gemv | 6/6 | 1.018 | 0.971 | 1.006 | 0.944 |
| bnb_4bit | 8/8 | 0.978 | 0.906 | 0.962 | 0.861 |
| causal_conv1d | 8/8 | 0.998 | 0.923 | 0.970 | 0.880 |
| exllamav2_qgemm | 4/4 | 0.968 | 0.959 | 0.963 | 0.957 |
| flash_attn2 | 7/7 | 0.963 | 0.932 | 0.973 | 0.930 |
| flashinfer_decode | 7/7 | 1.009 | 0.973 | 0.987 | 0.933 |
| flashinfer_misc | 13/13 | 0.976 | 0.885 | 0.862 | 0.608 |
| flashinfer_prefill | 5/5 | 0.949 | 0.885 | 0.945 | 0.829 |
| ft_mmha | 7/7 | 0.972 | 0.888 | 0.971 | 0.888 |
| mamba_scan | 4/4 | 0.995 | 0.952 | 1.015 | 0.954 |
| marlin | 5/5 | 1.011 | 0.997 | 0.979 | 0.965 |
| megatron_softmax | 7/7 | 0.989 | 0.943 | 0.992 | 0.952 |
| unit_ptx | 8/8 | 0.999 | 0.999 | 0.998 | 0.998 |
| vllm_activation | 9/9 | 0.972 | 0.945 | 0.974 | 0.944 |
| vllm_awq | 8/8 | 1.044 | 0.927 | 1.050 | 0.914 |
| vllm_cache | 9/9 | 1.082 | 0.989 | 0.997 | 0.819 |
| vllm_gptq | 9/9 | 1.019 | 0.983 | 1.021 | 0.997 |
| vllm_moe | 13/13 | 0.963 | 0.820 | 0.889 | 0.808 |
| vllm_paged_attention | 8/8 | 0.993 | 0.804 | 0.984 | 0.802 |
| vllm_quant | 10/10 | 0.952 | 0.780 | 0.931 | 0.871 |
| vllm_rmsnorm | 14/14 | 0.976 | 0.885 | 0.946 | 0.870 |
| vllm_rotary | 8/8 | 1.016 | 0.895 | 0.983 | 0.873 |
| **all** | 185/185 | 0.994 | 0.780 | 0.966 | 0.608 |

## Excluded cases

| kernel | case | reason |
|---|---|---|
| marlin | marlin_g128_m512_k4096_n14336 | no valid baseline: the nvcc build fails the CPU-reference check; M > 64 makes marlin_cuda split the batch (par > 1), and every par = 1 case passes in both builds |
| marlin | marlin_g128_m1024_k4096_n4096 | no valid baseline: the nvcc build fails the CPU-reference check; M > 64 makes marlin_cuda split the batch (par > 1), and every par = 1 case passes in both builds |
| marlin | marlin_g128_m1024_k14336_n4096 | no valid baseline: the nvcc build fails the CPU-reference check; M > 64 makes marlin_cuda split the batch (par > 1), and every par = 1 case passes in both builds |
| unit_ptx | mma_m16n8k16_f16 | correctness-only case: the driver checks it but does not time it |
| unit_ptx | mma_m16n8k16_bf16 | correctness-only case: the driver checks it but does not time it |
| unit_ptx | mma_m16n8k32_s8 | correctness-only case: the driver checks it but does not time it |
| unit_ptx | ldmatrix_x4 | correctness-only case: the driver checks it but does not time it |
| unit_ptx | ldmatrix_x4_trans | correctness-only case: the driver checks it but does not time it |
| unit_ptx | pipeline_memcpy_async_zfill | correctness-only case: the driver checks it but does not time it |
| unit_ptx | prmt_lop3_shfl_laneid | correctness-only case: the driver checks it but does not time it |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 9.98 | 9.16 | 1.089 | 10.11 | 9.28 | 1.089 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.27 | 9.42 | 1.090 | 10.28 | 9.46 | 1.087 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.23 | 16.71 | 1.091 | 15.89 | 14.92 | 1.065 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 277.06 | 276.19 | 1.003 | 275.02 | 275.44 | 0.998 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 8.00 | 7.54 | 1.061 | 8.87 | 8.39 | 1.057 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.46 | 10.50 | 1.091 | 10.46 | 10.20 | 1.025 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.10 | 272.36 | 0.999 | 271.94 | 272.36 | 0.998 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.97 | 18.03 | 1.108 | 17.34 | 16.19 | 1.071 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.60 | 10.09 | 1.050 | 9.67 | 9.38 | 1.030 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 32.81 | 32.45 | 1.011 | 27.68 | 28.41 | 0.974 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 31.32 | 32.24 | 0.971 | 27.17 | 28.79 | 0.944 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 18.35 | 18.18 | 1.009 | 16.29 | 15.94 | 1.022 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 62.54 | 59.70 | 1.048 | 52.25 | 50.84 | 1.028 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 64.40 | 63.20 | 1.019 | 52.87 | 50.75 | 1.042 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 278.82 | 264.77 | 1.053 | 272.97 | 265.22 | 1.029 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1058.82 | 1083.74 | 0.977 | 880.69 | 894.04 | 0.985 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 103.20 | 97.00 | 1.064 | 74.33 | 66.39 | 1.120 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.47 | 648.60 | 0.974 | 631.47 | 649.90 | 0.972 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.59 | 27.92 | 0.952 | 22.13 | 25.02 | 0.884 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 88.06 | 91.21 | 0.965 | 71.28 | 77.15 | 0.924 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.56 | 28.20 | 0.942 | 22.11 | 23.41 | 0.944 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 87.00 | 96.00 | 0.906 | 70.98 | 82.44 | 0.861 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.83 | 22.83 | 1.000 | 19.78 | 20.35 | 0.972 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 47.05 | 45.86 | 1.026 | 38.22 | 38.89 | 0.983 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 353.49 | 353.27 | 1.001 | 353.28 | 353.08 | 1.001 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1400.83 | 1406.01 | 0.996 | 1402.88 | 1409.91 | 0.995 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 54.61 | 59.19 | 0.923 | 44.60 | 49.07 | 0.909 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 387.07 | 380.47 | 1.017 | 395.26 | 381.35 | 1.036 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.47 | 2.41 | 1.023 | 2.80 | 3.18 | 0.880 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.77 | 13.73 | 1.003 | 13.32 | 13.40 | 0.994 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.11 | 9.19 | 0.991 | 8.38 | 8.71 | 0.962 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.80 | 28.96 | 0.960 | 23.89 | 24.62 | 0.970 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 55.96 | 58.09 | 0.963 | 45.94 | 48.00 | 0.957 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 183.69 | 191.49 | 0.959 | 150.13 | 156.16 | 0.961 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 615.76 | 657.06 | 0.937 | 507.22 | 545.45 | 0.930 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 183.30 | 196.61 | 0.932 | 149.10 | 155.99 | 0.956 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2487.30 | 2593.87 | 0.959 | 2571.26 | 2711.55 | 0.948 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 1044.99 | 1092.10 | 0.957 | 864.77 | 858.15 | 1.008 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 27.61 | 28.42 | 0.971 | 26.82 | 27.42 | 0.978 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 281.75 | 282.75 | 0.996 | 280.72 | 281.46 | 0.997 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1159.17 | 1172.36 | 0.989 | 1129.47 | 1135.74 | 0.994 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.96 | 15.38 | 0.973 | 14.96 | 15.42 | 0.970 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 25.20 | 24.35 | 1.035 | 23.19 | 23.27 | 0.997 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.13 | 11.22 | 0.992 | 11.15 | 11.33 | 0.984 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 23.57 | 22.53 | 1.046 | 22.83 | 21.88 | 1.043 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 43.64 | 42.39 | 1.030 | 38.27 | 41.02 | 0.933 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1080.32 | 1077.64 | 1.002 | 1079.30 | 1081.54 | 0.998 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1069.06 | 1079.59 | 0.990 | 1070.08 | 1081.54 | 0.989 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.52 | 2.53 | 0.998 | 2.73 | 4.40 | 0.620 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.56 | 2.53 | 1.008 | 2.64 | 4.34 | 0.608 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 262.44 | 262.58 | 0.999 | 261.98 | 263.17 | 0.996 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 262.00 | 262.00 | 1.000 | 262.14 | 263.02 | 0.997 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.85 | 2.81 | 1.015 | 2.85 | 4.35 | 0.655 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 580.27 | 579.91 | 1.001 | 580.27 | 581.22 | 0.998 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 580.95 | 579.59 | 1.002 | 581.97 | 580.97 | 1.002 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.15 | 3.09 | 1.020 | 3.13 | 3.78 | 0.828 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 362.91 | 362.89 | 1.000 | 362.50 | 362.89 | 0.999 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.50 | 362.89 | 0.999 | 362.51 | 363.57 | 0.997 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.46 | 33.13 | 0.889 | 31.71 | 34.67 | 0.915 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.30 | 59.69 | 0.893 | 53.36 | 59.86 | 0.891 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 122.11 | 138.01 | 0.885 | 122.24 | 138.39 | 0.883 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 50.54 | 57.12 | 0.885 | 43.01 | 51.88 | 0.829 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 593.92 | 616.78 | 0.963 | 542.98 | 525.31 | 1.034 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 90.23 | 91.06 | 0.991 | 74.75 | 76.48 | 0.977 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 80.86 | 86.28 | 0.937 | 67.97 | 72.90 | 0.932 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 583.94 | 598.96 | 0.975 | 488.96 | 507.49 | 0.963 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.04 | 5.31 | 0.949 | 5.05 | 5.32 | 0.951 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.43 | 27.51 | 0.888 | 24.46 | 27.55 | 0.888 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 268.00 | 271.66 | 0.987 | 268.29 | 272.10 | 0.986 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1043.46 | 1049.56 | 0.994 | 1045.50 | 1052.73 | 0.993 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1057.62 | 0.996 | 1055.74 | 1060.55 | 0.995 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4124.67 | 4133.79 | 0.998 | 4128.77 | 4137.69 | 0.998 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1042.43 | 1046.88 | 0.996 | 1044.48 | 1049.81 | 0.995 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 145.35 | 142.53 | 1.020 | 130.83 | 117.70 | 1.112 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 758.44 | 780.31 | 0.972 | 618.50 | 648.52 | 0.954 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1618.94 | 1561.77 | 1.037 | 1213.44 | 1209.23 | 1.003 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6384.64 | 6703.12 | 0.952 | 7100.42 | 7117.68 | 0.998 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 12.81 | 12.59 | 1.018 | 11.59 | 12.01 | 0.965 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.54 | 38.45 | 1.002 | 32.18 | 32.98 | 0.976 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 43.34 | 43.42 | 0.998 | 35.75 | 36.90 | 0.969 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 41.77 | 41.89 | 0.997 | 34.62 | 35.67 | 0.971 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 12.97 | 12.44 | 1.042 | 11.92 | 11.74 | 1.016 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 928.77 | 890.87 | 1.043 | 741.86 | 796.63 | 0.931 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 472.88 | 452.34 | 1.045 | 400.59 | 385.84 | 1.038 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2103.30 | 2035.64 | 1.033 | 1954.82 | 1708.98 | 1.144 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 55.25 | 57.44 | 0.962 | 44.99 | 46.25 | 0.973 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 575.15 | 578.57 | 0.994 | 574.80 | 578.21 | 0.994 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 569.68 | 570.39 | 0.999 | 585.39 | 584.63 | 1.001 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2273.28 | 2275.39 | 0.999 | 2276.35 | 2277.34 | 1.000 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 30.97 | 32.84 | 0.943 | 26.36 | 27.69 | 0.952 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 451.58 | 442.38 | 1.021 | 452.61 | 442.38 | 1.023 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1728.51 | 1717.77 | 1.006 | 1732.61 | 1722.66 | 1.006 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 517.80 | 518.49 | 0.999 | 518.14 | 519.17 | 0.998 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.88 | 4.10 | 0.945 | 3.90 | 4.13 | 0.944 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 3.99 | 4.17 | 0.956 | 4.01 | 4.19 | 0.958 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1501.18 | 1500.24 | 1.001 | 1500.16 | 1503.42 | 0.998 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 3.98 | 4.16 | 0.957 | 4.00 | 4.21 | 0.951 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1501.18 | 1499.02 | 1.001 | 1503.23 | 1501.95 | 1.001 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 36.85 | 36.45 | 1.011 | 31.07 | 31.14 | 0.998 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.06 | 4.25 | 0.954 | 4.24 | 4.36 | 0.973 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.56 | 3.67 | 0.971 | 3.57 | 3.67 | 0.974 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 32.48 | 34.09 | 0.953 | 28.17 | 28.97 | 0.972 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.57 | 17.74 | 1.103 | 16.85 | 15.69 | 1.074 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.13 | 51.70 | 1.086 | 48.46 | 42.89 | 1.130 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 66.03 | 60.39 | 1.093 | 58.98 | 50.68 | 1.164 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 26.04 | 24.41 | 1.066 | 21.96 | 21.03 | 1.044 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 74.91 | 72.29 | 1.036 | 61.44 | 60.13 | 1.022 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 78.29 | 71.71 | 1.092 | 63.03 | 58.56 | 1.076 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 161.31 | 167.61 | 0.962 | 130.66 | 142.97 | 0.914 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 679.94 | 733.72 | 0.927 | 649.88 | 651.21 | 0.998 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.40 | 2.18 | 1.099 | 2.70 | 3.30 | 0.819 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.47 | 2.19 | 1.126 | 2.67 | 3.21 | 0.832 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 41.57 | 33.00 | 1.260 | 35.00 | 27.34 | 1.280 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.06 | 5.00 | 1.211 | 6.07 | 5.03 | 1.208 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.81 | 2.81 | 1.002 | 2.84 | 3.27 | 0.870 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.65 | 57.40 | 1.004 | 57.67 | 57.50 | 1.003 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.42 | 9.37 | 1.005 | 9.42 | 9.38 | 1.004 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.51 | 3.26 | 1.075 | 3.53 | 3.30 | 1.068 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.62 | 237.31 | 0.989 | 234.88 | 237.55 | 0.989 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.55 | 9.31 | 1.025 | 9.53 | 9.20 | 1.036 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 24.73 | 24.98 | 0.990 | 23.54 | 23.37 | 1.007 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 24.71 | 24.07 | 1.027 | 24.82 | 23.14 | 1.072 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 56.67 | 53.25 | 1.064 | 47.28 | 47.28 | 1.000 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 189.28 | 183.22 | 1.033 | 160.29 | 153.53 | 1.044 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 185.26 | 188.50 | 0.983 | 153.13 | 153.60 | 0.997 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 175.40 | 176.36 | 0.995 | 143.80 | 143.22 | 1.004 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.08 | 628.42 | 1.001 | 629.76 | 628.74 | 1.002 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 103.02 | 97.72 | 1.054 | 86.91 | 84.58 | 1.028 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.16 | 2.26 | 0.957 | 2.65 | 3.28 | 0.808 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.16 | 2.26 | 0.955 | 2.57 | 3.17 | 0.811 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.33 | 2.26 | 1.030 | 2.56 | 3.17 | 0.808 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.36 | 2.54 | 0.929 | 2.58 | 3.16 | 0.815 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.97 | 4.32 | 0.919 | 3.98 | 4.32 | 0.922 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.41 | 5.38 | 0.820 | 4.42 | 5.41 | 0.818 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.68 | 14.07 | 0.901 | 11.16 | 12.39 | 0.901 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.56 | 3.35 | 1.061 | 3.88 | 4.21 | 0.920 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.75 | 9.50 | 1.026 | 9.77 | 9.56 | 1.023 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.23 | 6.14 | 1.015 | 6.27 | 7.50 | 0.836 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.95 | 10.28 | 0.968 | 9.98 | 10.32 | 0.967 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.70 | 7.79 | 0.988 | 7.78 | 7.82 | 0.995 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.47 | 23.12 | 0.972 | 22.49 | 23.18 | 0.970 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.42 | 17.93 | 0.804 | 14.44 | 17.99 | 0.802 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 64.03 | 55.02 | 1.164 | 52.39 | 46.45 | 1.128 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 23.91 | 23.18 | 1.031 | 23.39 | 23.11 | 1.012 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.49 | 269.17 | 0.983 | 263.17 | 268.14 | 0.981 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 262.88 | 269.60 | 0.975 | 261.85 | 268.28 | 0.976 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1043.46 | 1060.06 | 0.984 | 1044.48 | 1063.96 | 0.982 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 390.35 | 392.77 | 0.994 | 385.43 | 392.19 | 0.983 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 278.67 | 266.88 | 1.044 | 274.87 | 264.16 | 1.041 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.15 | 2.08 | 1.029 | 2.73 | 3.13 | 0.871 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 52.85 | 52.43 | 1.008 | 53.08 | 52.90 | 1.003 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.23 | 11.18 | 0.915 | 10.22 | 11.10 | 0.920 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.77 | 2.87 | 0.963 | 2.81 | 3.00 | 0.937 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.85 | 2.87 | 0.993 | 2.86 | 3.06 | 0.935 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.59 | 7.73 | 0.982 | 6.88 | 7.61 | 0.904 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 73.34 | 83.01 | 0.884 | 57.50 | 62.50 | 0.920 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.62 | 6.46 | 1.024 | 6.56 | 6.36 | 1.032 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.41 | 2.47 | 0.975 | 2.65 | 3.03 | 0.876 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 49.93 | 64.01 | 0.780 | 50.02 | 53.96 | 0.927 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.42 | 2.45 | 0.988 | 2.74 | 3.15 | 0.870 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.53 | 2.56 | 0.990 | 2.67 | 3.06 | 0.874 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.36 | 7.39 | 0.997 | 7.28 | 7.20 | 1.011 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 264.92 | 265.51 | 0.998 | 265.22 | 265.65 | 0.998 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.42 | 2.50 | 0.970 | 2.77 | 3.05 | 0.907 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.30 | 7.46 | 0.978 | 7.26 | 7.25 | 1.002 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.70 | 2.73 | 0.989 | 2.69 | 2.94 | 0.916 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.71 | 2.88 | 0.943 | 2.77 | 2.96 | 0.934 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.64 | 10.53 | 1.010 | 10.46 | 10.41 | 1.005 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 572.42 | 570.68 | 1.003 | 572.76 | 571.37 | 1.002 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.70 | 2.88 | 0.940 | 2.72 | 2.95 | 0.922 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 572.08 | 570.07 | 1.004 | 571.05 | 570.39 | 1.001 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.69 | 2.74 | 0.982 | 2.73 | 3.07 | 0.888 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 62.00 | 70.08 | 0.885 | 54.56 | 58.69 | 0.930 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.90 | 1.032 | 3.01 | 3.26 | 0.923 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.07 | 2.93 | 1.047 | 3.10 | 3.19 | 0.973 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.23 | 10.70 | 1.143 | 10.94 | 9.84 | 1.112 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 160.77 | 162.48 | 0.989 | 158.12 | 162.39 | 0.974 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.13 | 3.05 | 1.027 | 3.38 | 3.23 | 1.046 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 160.34 | 162.39 | 0.987 | 158.12 | 162.48 | 0.973 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.13 | 3.06 | 1.025 | 3.23 | 3.21 | 1.005 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 146.80 | 164.08 | 0.895 | 142.19 | 162.82 | 0.873 |
