# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check. Geomeans and worst cases cover the timed cases that pass in both builds; a case cu2sycl fails counts against 'cases passed'. Every case left out of the counts is listed under 'Excluded cases' with its reason.

| kernel | cases passed | device geomean | device worst | stream geomean | stream worst |
|---|---|---:|---:|---:|---:|
| apex_layernorm | 8/8 | 1.041 | 1.000 | 1.032 | 0.999 |
| awq_gemv | 6/6 | 1.040 | 0.973 | 1.028 | 1.018 |
| bnb_4bit | 8/8 | 0.981 | 0.906 | 0.988 | 0.920 |
| causal_conv1d | 8/8 | 0.990 | 0.912 | 0.956 | 0.809 |
| exllamav2_qgemm | 4/4 | 0.945 | 0.935 | 0.962 | 0.953 |
| flash_attn2 | 7/7 | 0.958 | 0.907 | 0.973 | 0.947 |
| flashinfer_decode | 7/7 | 1.020 | 0.986 | 1.010 | 0.986 |
| flashinfer_misc | 13/13 | 0.965 | 0.854 | 0.896 | 0.760 |
| flashinfer_prefill | 5/5 | 0.978 | 0.916 | 0.977 | 0.900 |
| ft_mmha | 7/7 | 0.971 | 0.883 | 0.971 | 0.882 |
| mamba_scan | 4/4 | 0.957 | 0.931 | 0.976 | 0.944 |
| marlin | 5/5 | 0.942 | 0.844 | 0.994 | 0.984 |
| megatron_softmax | 7/7 | 0.982 | 0.925 | 0.990 | 0.954 |
| unit_ptx | 8/8 | 1.006 | 1.006 | 1.001 | 1.001 |
| vllm_activation | 9/9 | 0.968 | 0.907 | 0.973 | 0.952 |
| vllm_awq | 8/8 | 1.052 | 0.913 | 1.039 | 0.916 |
| vllm_cache | 9/9 | 1.099 | 0.988 | 0.998 | 0.813 |
| vllm_gptq | 9/9 | 1.044 | 0.964 | 1.010 | 0.990 |
| vllm_moe | 13/13 | 0.975 | 0.833 | 0.852 | 0.662 |
| vllm_paged_attention | 8/8 | 0.990 | 0.798 | 0.984 | 0.797 |
| vllm_quant | 10/10 | 0.934 | 0.836 | 0.917 | 0.839 |
| vllm_rmsnorm | 14/14 | 0.968 | 0.900 | 0.943 | 0.871 |
| vllm_rotary | 8/8 | 1.044 | 0.999 | 1.002 | 0.912 |
| **all** | 185/185 | 0.993 | 0.798 | 0.967 | 0.662 |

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
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.02 | 9.36 | 1.071 | 10.08 | 9.38 | 1.075 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.25 | 9.55 | 1.073 | 10.29 | 9.60 | 1.072 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.70 | 17.38 | 1.076 | 16.18 | 15.31 | 1.057 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 276.48 | 274.29 | 1.008 | 273.21 | 273.40 | 0.999 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.97 | 7.63 | 1.044 | 8.94 | 8.90 | 1.003 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 10.97 | 10.70 | 1.026 | 10.63 | 10.29 | 1.033 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.24 | 272.25 | 1.000 | 271.80 | 272.08 | 0.999 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.45 | 18.88 | 1.030 | 17.46 | 17.04 | 1.024 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 9.81 | 9.81 | 1.000 | 9.73 | 9.46 | 1.029 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 31.90 | 27.96 | 1.141 | 28.47 | 27.97 | 1.018 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 32.09 | 29.16 | 1.100 | 27.95 | 27.35 | 1.022 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 17.40 | 17.88 | 0.973 | 16.58 | 16.20 | 1.023 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 60.69 | 58.40 | 1.039 | 52.06 | 50.28 | 1.035 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 61.61 | 61.92 | 0.995 | 54.07 | 52.01 | 1.040 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 277.94 | 268.29 | 1.036 | 274.71 | 265.07 | 1.036 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1054.21 | 1041.26 | 1.012 | 862.21 | 812.99 | 1.061 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 103.42 | 93.33 | 1.108 | 76.48 | 67.43 | 1.134 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.47 | 648.27 | 0.974 | 631.47 | 648.93 | 0.973 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 25.27 | 26.19 | 0.965 | 22.56 | 24.03 | 0.939 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 85.18 | 93.16 | 0.914 | 72.89 | 78.91 | 0.924 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.90 | 28.43 | 0.946 | 22.38 | 23.80 | 0.940 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 83.82 | 92.54 | 0.906 | 72.06 | 78.36 | 0.920 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.05 | 22.74 | 0.969 | 19.98 | 20.23 | 0.987 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 45.50 | 44.85 | 1.014 | 39.07 | 39.30 | 0.994 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 353.49 | 353.69 | 0.999 | 353.28 | 353.88 | 0.998 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1402.88 | 1403.81 | 0.999 | 1401.86 | 1405.03 | 0.998 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 54.62 | 59.88 | 0.912 | 45.71 | 53.25 | 0.858 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 388.51 | 379.98 | 1.022 | 392.81 | 380.76 | 1.032 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.47 | 2.47 | 1.000 | 2.83 | 3.50 | 0.809 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.64 | 13.57 | 1.005 | 13.33 | 13.39 | 0.995 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 8.56 | 9.14 | 0.937 | 8.36 | 8.77 | 0.953 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.59 | 29.51 | 0.935 | 24.25 | 24.96 | 0.972 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 55.80 | 57.47 | 0.971 | 46.75 | 48.56 | 0.963 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 180.22 | 192.08 | 0.938 | 152.42 | 158.90 | 0.959 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 617.47 | 664.92 | 0.929 | 513.71 | 542.38 | 0.947 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 182.82 | 201.47 | 0.907 | 151.39 | 159.14 | 0.951 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2460.67 | 2638.79 | 0.932 | 2520.06 | 2604.00 | 0.968 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 1075.20 | 1089.54 | 0.987 | 872.45 | 885.74 | 0.985 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 27.17 | 27.86 | 0.975 | 26.88 | 27.25 | 0.987 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 282.04 | 282.47 | 0.998 | 281.31 | 281.74 | 0.998 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1157.12 | 1177.25 | 0.983 | 1127.42 | 1153.81 | 0.977 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.88 | 13.71 | 1.086 | 14.91 | 13.77 | 1.083 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 24.75 | 23.43 | 1.057 | 23.20 | 22.98 | 1.010 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.07 | 11.23 | 0.986 | 11.09 | 11.24 | 0.987 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 23.35 | 23.26 | 1.004 | 21.91 | 22.10 | 0.991 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 41.31 | 40.08 | 1.031 | 39.66 | 38.85 | 1.021 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1080.32 | 1084.47 | 0.996 | 1082.37 | 1084.47 | 0.998 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1069.06 | 1084.47 | 0.986 | 1070.08 | 1085.45 | 0.986 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.50 | 2.49 | 1.002 | 2.82 | 3.62 | 0.778 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.58 | 2.62 | 0.986 | 2.70 | 3.56 | 0.760 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 265.65 | 265.95 | 0.999 | 265.51 | 265.95 | 0.998 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 265.36 | 265.22 | 1.001 | 265.65 | 265.80 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.82 | 2.78 | 1.013 | 2.85 | 3.63 | 0.783 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 574.12 | 575.52 | 0.998 | 575.49 | 575.85 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 575.49 | 573.81 | 1.003 | 575.83 | 575.85 | 1.000 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.10 | 3.07 | 1.008 | 3.13 | 3.79 | 0.826 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.73 | 364.75 | 0.997 | 363.93 | 364.06 | 1.000 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 363.31 | 364.36 | 0.997 | 363.52 | 364.16 | 0.998 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.53 | 34.53 | 0.855 | 31.28 | 36.54 | 0.856 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.33 | 61.84 | 0.862 | 53.36 | 61.90 | 0.862 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.98 | 142.80 | 0.854 | 122.11 | 142.95 | 0.854 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 51.90 | 56.66 | 0.916 | 44.50 | 49.47 | 0.900 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 589.48 | 603.84 | 0.976 | 508.59 | 509.93 | 0.997 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 90.23 | 89.45 | 1.009 | 75.50 | 78.42 | 0.963 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 85.47 | 85.86 | 0.995 | 69.34 | 72.30 | 0.959 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 585.98 | 586.59 | 0.999 | 546.30 | 507.08 | 1.077 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.01 | 5.30 | 0.946 | 5.04 | 5.32 | 0.949 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.38 | 27.62 | 0.883 | 24.39 | 27.65 | 0.882 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 268.00 | 271.07 | 0.989 | 268.13 | 270.91 | 0.990 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1044.48 | 1049.56 | 0.995 | 1046.53 | 1051.76 | 0.995 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1057.62 | 0.996 | 1055.74 | 1059.57 | 0.996 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4123.65 | 4134.77 | 0.997 | 4125.70 | 4137.69 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1042.43 | 1046.88 | 0.996 | 1044.48 | 1048.83 | 0.996 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 139.65 | 145.28 | 0.961 | 120.26 | 121.02 | 0.994 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 750.93 | 806.60 | 0.931 | 633.86 | 671.72 | 0.944 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1501.18 | 1524.66 | 0.985 | 1227.78 | 1242.19 | 0.988 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6474.75 | 6791.02 | 0.953 | 7117.82 | 7280.27 | 0.978 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 12.81 | 12.60 | 1.017 | 11.88 | 12.07 | 0.984 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 34.03 | 38.52 | 0.883 | 33.26 | 33.56 | 0.991 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 37.26 | 44.15 | 0.844 | 36.92 | 37.50 | 0.985 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 41.23 | 41.16 | 1.002 | 35.67 | 36.15 | 0.987 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 12.74 | 13.07 | 0.975 | 12.27 | 12.01 | 1.022 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 921.09 | 957.03 | 0.962 | 771.07 | 758.79 | 1.016 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 468.48 | 487.69 | 0.961 | 401.92 | 400.78 | 1.003 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2019.33 | 2136.72 | 0.945 | 2129.92 | 1841.80 | 1.156 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 52.76 | 57.02 | 0.925 | 46.40 | 47.93 | 0.968 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 584.70 | 587.77 | 0.995 | 585.73 | 587.44 | 0.997 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 581.29 | 588.79 | 0.987 | 579.92 | 590.17 | 0.983 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2274.30 | 2275.39 | 1.000 | 2276.35 | 2277.34 | 1.000 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 31.02 | 33.05 | 0.938 | 27.42 | 28.74 | 0.954 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 454.66 | 442.14 | 1.028 | 455.17 | 443.85 | 1.026 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1725.44 | 1715.82 | 1.006 | 1727.49 | 1718.75 | 1.005 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 521.90 | 518.83 | 1.006 | 519.85 | 519.51 | 1.001 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.88 | 4.07 | 0.955 | 3.90 | 4.10 | 0.952 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 4.00 | 4.16 | 0.962 | 4.00 | 4.18 | 0.958 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1502.21 | 1500.24 | 1.001 | 1502.21 | 1503.17 | 0.999 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.03 | 4.18 | 0.963 | 4.02 | 4.19 | 0.960 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1499.14 | 1500.00 | 0.999 | 1502.21 | 1502.44 | 1.000 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 36.88 | 36.97 | 0.998 | 32.10 | 32.18 | 0.998 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.04 | 4.21 | 0.960 | 4.24 | 4.42 | 0.958 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.52 | 3.62 | 0.974 | 3.54 | 3.63 | 0.973 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 31.41 | 34.61 | 0.907 | 28.53 | 29.84 | 0.956 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.72 | 15.91 | 1.240 | 17.40 | 15.93 | 1.092 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.45 | 54.41 | 1.037 | 47.85 | 44.54 | 1.074 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 67.13 | 63.04 | 1.065 | 57.13 | 52.42 | 1.090 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 24.69 | 24.60 | 1.003 | 22.41 | 21.45 | 1.044 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 74.69 | 66.53 | 1.123 | 63.85 | 62.39 | 1.023 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 79.60 | 73.23 | 1.087 | 65.40 | 60.38 | 1.083 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 160.36 | 175.72 | 0.913 | 131.07 | 143.12 | 0.916 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 731.82 | 744.79 | 0.983 | 651.95 | 651.37 | 1.001 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.44 | 2.12 | 1.149 | 2.69 | 3.31 | 0.813 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.45 | 2.19 | 1.119 | 2.71 | 3.26 | 0.830 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 42.31 | 32.19 | 1.315 | 34.60 | 27.62 | 1.253 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.13 | 4.95 | 1.238 | 6.14 | 4.98 | 1.233 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.87 | 2.80 | 1.024 | 2.88 | 3.29 | 0.874 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.73 | 57.34 | 1.007 | 57.73 | 57.53 | 1.003 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.37 | 9.29 | 1.009 | 9.39 | 9.31 | 1.008 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.51 | 3.23 | 1.089 | 3.54 | 3.27 | 1.083 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.50 | 237.43 | 0.988 | 234.62 | 237.79 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.70 | 9.35 | 1.037 | 9.77 | 9.37 | 1.043 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 26.00 | 24.83 | 1.047 | 24.27 | 24.31 | 0.998 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 26.56 | 24.34 | 1.091 | 25.19 | 24.08 | 1.046 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 57.01 | 59.15 | 0.964 | 48.36 | 48.83 | 0.990 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 188.07 | 188.90 | 0.996 | 158.29 | 159.29 | 0.994 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 187.99 | 187.22 | 1.004 | 158.12 | 158.37 | 0.998 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 184.95 | 148.99 | 1.241 | 147.93 | 148.58 | 0.996 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.76 | 628.09 | 1.003 | 629.08 | 628.09 | 1.002 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 104.63 | 101.16 | 1.034 | 85.04 | 83.16 | 1.023 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.05 | 2.12 | 0.966 | 2.63 | 3.88 | 0.678 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.17 | 2.16 | 1.005 | 2.57 | 3.78 | 0.679 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.32 | 2.16 | 1.073 | 2.56 | 3.87 | 0.662 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.33 | 2.42 | 0.966 | 2.58 | 3.83 | 0.674 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.96 | 4.12 | 0.961 | 3.96 | 4.17 | 0.950 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.34 | 5.21 | 0.833 | 4.36 | 5.25 | 0.830 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.13 | 13.21 | 0.918 | 11.11 | 12.43 | 0.894 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.40 | 3.29 | 1.034 | 3.63 | 3.56 | 1.020 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.71 | 9.51 | 1.021 | 9.72 | 9.55 | 1.018 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.22 | 6.12 | 1.015 | 6.22 | 6.75 | 0.921 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.76 | 10.29 | 0.949 | 9.81 | 10.35 | 0.948 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.64 | 7.74 | 0.987 | 7.69 | 7.80 | 0.986 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.23 | 23.07 | 0.964 | 22.26 | 23.09 | 0.964 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.22 | 17.82 | 0.798 | 14.24 | 17.85 | 0.797 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 65.08 | 56.50 | 1.152 | 54.67 | 48.46 | 1.128 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.06 | 23.31 | 1.032 | 23.21 | 22.95 | 1.011 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.78 | 269.76 | 0.982 | 262.88 | 268.29 | 0.980 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.17 | 270.75 | 0.972 | 262.00 | 268.59 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1061.04 | 0.984 | 1044.48 | 1061.04 | 0.984 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 391.17 | 394.92 | 0.990 | 386.46 | 392.68 | 0.984 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 280.14 | 267.44 | 1.047 | 275.60 | 264.16 | 1.043 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.15 | 2.12 | 1.014 | 2.71 | 3.19 | 0.848 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 53.03 | 52.82 | 1.004 | 52.82 | 52.99 | 0.997 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.29 | 11.26 | 0.914 | 10.32 | 11.25 | 0.918 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.74 | 2.81 | 0.976 | 2.77 | 3.14 | 0.884 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.81 | 2.94 | 0.955 | 2.84 | 3.14 | 0.904 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 6.94 | 7.72 | 0.899 | 6.82 | 7.40 | 0.922 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 65.09 | 76.70 | 0.849 | 57.76 | 61.92 | 0.933 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.26 | 6.34 | 0.987 | 6.42 | 6.38 | 1.006 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.35 | 2.53 | 0.925 | 2.64 | 3.14 | 0.839 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 49.74 | 59.51 | 0.836 | 49.96 | 53.16 | 0.940 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.43 | 2.51 | 0.965 | 2.72 | 3.13 | 0.871 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.48 | 2.59 | 0.960 | 2.65 | 3.03 | 0.873 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.42 | 7.62 | 0.974 | 7.25 | 7.40 | 0.980 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 266.09 | 266.68 | 0.998 | 266.24 | 266.98 | 0.997 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.43 | 2.58 | 0.941 | 2.69 | 3.04 | 0.886 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.41 | 7.58 | 0.977 | 7.26 | 7.47 | 0.971 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.70 | 2.87 | 0.943 | 2.71 | 3.01 | 0.899 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.77 | 2.97 | 0.931 | 2.79 | 3.01 | 0.925 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.86 | 10.82 | 1.004 | 10.60 | 10.53 | 1.006 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 568.66 | 568.68 | 1.000 | 568.32 | 568.32 | 1.000 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.71 | 3.01 | 0.900 | 2.75 | 3.05 | 0.902 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 567.64 | 568.68 | 0.998 | 569.68 | 569.34 | 1.001 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.72 | 2.63 | 1.035 | 2.75 | 3.11 | 0.883 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 57.31 | 60.99 | 0.940 | 55.53 | 54.21 | 1.024 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.00 | 2.88 | 1.041 | 3.03 | 3.32 | 0.912 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.07 | 2.94 | 1.042 | 3.09 | 3.19 | 0.968 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.38 | 10.34 | 1.198 | 11.38 | 10.09 | 1.128 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 161.54 | 161.11 | 1.003 | 160.43 | 160.34 | 1.001 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.00 | 1.048 | 3.34 | 3.23 | 1.033 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 161.19 | 161.04 | 1.001 | 160.17 | 160.39 | 0.999 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.12 | 3.02 | 1.035 | 3.21 | 3.22 | 0.998 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 159.74 | 159.83 | 0.999 | 157.78 | 158.81 | 0.994 |
