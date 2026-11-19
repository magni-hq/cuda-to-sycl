# LLM kernels through cu2sycl (NVIDIA L4, 620.70.06)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check. Geomeans and worst cases cover the timed cases that pass in both builds; a case cu2sycl fails counts against 'cases passed'. Every case left out of the counts is listed under 'Excluded cases' with its reason.

| kernel | cases passed | device geomean | device worst | stream geomean | stream worst |
|---|---|---:|---:|---:|---:|
| apex_layernorm | 8/8 | 1.051 | 1.002 | 1.040 | 0.999 |
| awq_gemv | 6/6 | 1.006 | 0.972 | 1.026 | 1.007 |
| bnb_4bit | 8/8 | 0.982 | 0.915 | 0.996 | 0.927 |
| causal_conv1d | 8/8 | 0.997 | 0.919 | 0.981 | 0.914 |
| exllamav2_qgemm | 4/4 | 0.935 | 0.877 | 0.966 | 0.960 |
| flash_attn2 | 7/7 | 0.962 | 0.912 | 0.976 | 0.933 |
| flashinfer_decode | 7/7 | 1.007 | 0.969 | 1.007 | 0.978 |
| flashinfer_misc | 13/13 | 0.970 | 0.869 | 0.964 | 0.870 |
| flashinfer_prefill | 5/5 | 0.953 | 0.869 | 0.972 | 0.898 |
| ft_mmha | 7/7 | 0.971 | 0.882 | 0.970 | 0.881 |
| mamba_scan | 4/4 | 0.955 | 0.915 | 0.975 | 0.956 |
| marlin | 5/5 | 0.990 | 0.957 | 0.980 | 0.917 |
| megatron_softmax | 7/7 | 1.005 | 0.984 | 0.992 | 0.961 |
| unit_ptx | 8/8 | 0.999 | 0.999 | 0.997 | 0.997 |
| vllm_activation | 9/9 | 0.968 | 0.939 | 0.962 | 0.886 |
| vllm_awq | 8/8 | 1.053 | 0.964 | 1.038 | 0.912 |
| vllm_cache | 9/9 | 1.092 | 0.988 | 1.078 | 0.987 |
| vllm_gptq | 9/9 | 0.998 | 0.861 | 1.010 | 0.993 |
| vllm_moe | 13/13 | 0.987 | 0.834 | 0.939 | 0.819 |
| vllm_paged_attention | 8/8 | 0.989 | 0.798 | 0.983 | 0.797 |
| vllm_quant | 10/10 | 0.922 | 0.772 | 0.910 | 0.777 |
| vllm_rmsnorm | 14/14 | 0.995 | 0.940 | 0.989 | 0.933 |
| vllm_rotary | 8/8 | 1.042 | 0.997 | 1.030 | 0.995 |
| **all** | 185/185 | 0.993 | 0.772 | 0.988 | 0.777 |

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
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.04 | 9.35 | 1.074 | 10.05 | 9.37 | 1.072 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.24 | 9.55 | 1.073 | 10.25 | 9.57 | 1.071 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.62 | 17.22 | 1.082 | 15.78 | 14.81 | 1.065 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 275.46 | 273.55 | 1.007 | 273.41 | 273.55 | 0.999 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.99 | 7.58 | 1.053 | 8.78 | 8.41 | 1.044 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.58 | 11.08 | 1.045 | 10.45 | 10.25 | 1.020 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 272.38 | 271.95 | 1.002 | 271.65 | 271.80 | 0.999 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.71 | 18.30 | 1.077 | 17.14 | 16.26 | 1.054 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.12 | 10.16 | 0.996 | 9.35 | 9.29 | 1.007 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 32.48 | 33.41 | 0.972 | 27.59 | 27.13 | 1.017 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 30.83 | 31.45 | 0.980 | 27.40 | 26.44 | 1.037 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 18.22 | 17.14 | 1.063 | 15.82 | 15.52 | 1.019 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 58.81 | 57.27 | 1.027 | 50.35 | 48.77 | 1.033 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 60.23 | 60.02 | 1.003 | 52.71 | 50.47 | 1.044 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 273.42 | 264.05 | 1.036 | 273.41 | 264.48 | 1.034 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1008.64 | 1029.05 | 0.980 | 871.38 | 801.27 | 1.087 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 99.18 | 89.71 | 1.106 | 73.11 | 64.85 | 1.127 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.12 | 647.46 | 0.975 | 631.47 | 647.95 | 0.975 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.14 | 26.11 | 1.001 | 21.82 | 22.89 | 0.953 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 84.66 | 91.03 | 0.930 | 70.14 | 75.67 | 0.927 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 25.20 | 27.15 | 0.928 | 21.70 | 22.97 | 0.945 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 82.87 | 90.61 | 0.915 | 69.63 | 74.16 | 0.939 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 22.56 | 22.06 | 1.023 | 18.91 | 19.18 | 0.986 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 45.02 | 43.62 | 1.032 | 37.76 | 37.97 | 0.994 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 351.64 | 352.05 | 0.999 | 350.62 | 351.86 | 0.996 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1402.88 | 1403.81 | 0.999 | 1401.86 | 1402.83 | 0.999 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 52.79 | 57.45 | 0.919 | 44.19 | 48.36 | 0.914 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 387.48 | 388.28 | 0.998 | 394.44 | 390.58 | 1.010 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.44 | 2.43 | 1.004 | 2.51 | 2.63 | 0.955 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 13.61 | 13.55 | 1.005 | 13.39 | 13.42 | 0.998 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.16 | 9.63 | 0.951 | 8.31 | 8.65 | 0.961 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 28.00 | 28.71 | 0.975 | 23.84 | 24.30 | 0.981 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 51.69 | 55.12 | 0.938 | 45.19 | 47.08 | 0.960 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 162.03 | 184.74 | 0.877 | 148.40 | 154.00 | 0.964 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 596.22 | 616.46 | 0.967 | 513.52 | 526.68 | 0.975 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 176.84 | 187.82 | 0.942 | 147.22 | 157.87 | 0.933 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2378.75 | 2607.18 | 0.912 | 2429.95 | 2499.63 | 0.972 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 985.09 | 1043.46 | 0.944 | 847.36 | 870.91 | 0.973 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 27.12 | 27.40 | 0.990 | 26.88 | 27.11 | 0.991 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 281.16 | 281.46 | 0.999 | 280.69 | 281.32 | 0.998 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1147.90 | 1165.53 | 0.985 | 1125.38 | 1136.72 | 0.990 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.89 | 13.66 | 1.090 | 15.03 | 13.72 | 1.096 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 25.06 | 24.33 | 1.030 | 23.03 | 22.88 | 1.007 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 10.96 | 11.28 | 0.972 | 11.05 | 11.30 | 0.978 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 23.28 | 24.03 | 0.969 | 21.47 | 21.80 | 0.985 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 44.48 | 44.25 | 1.005 | 37.83 | 37.61 | 1.006 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1077.25 | 1079.35 | 0.998 | 1077.25 | 1080.32 | 0.997 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1067.01 | 1078.37 | 0.989 | 1067.01 | 1079.59 | 0.988 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.46 | 2.45 | 1.002 | 2.49 | 2.58 | 0.964 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.58 | 2.53 | 1.018 | 2.56 | 2.62 | 0.981 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 263.02 | 263.61 | 0.998 | 263.02 | 264.05 | 0.996 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 262.88 | 263.46 | 0.998 | 263.31 | 263.76 | 0.998 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.77 | 2.81 | 0.989 | 2.79 | 2.82 | 0.991 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 574.12 | 574.10 | 1.000 | 575.49 | 575.15 | 1.001 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 574.42 | 574.79 | 0.999 | 574.79 | 575.85 | 0.998 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.12 | 3.08 | 1.012 | 3.10 | 3.09 | 1.002 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 362.29 | 363.13 | 0.998 | 362.05 | 362.89 | 0.998 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 362.09 | 363.13 | 0.997 | 362.07 | 363.33 | 0.997 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.24 | 33.67 | 0.869 | 30.53 | 35.10 | 0.870 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.25 | 60.52 | 0.880 | 53.30 | 60.61 | 0.879 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.79 | 139.40 | 0.874 | 121.86 | 139.63 | 0.873 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 44.27 | 50.92 | 0.869 | 43.26 | 48.15 | 0.898 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 507.94 | 571.90 | 0.888 | 496.98 | 498.93 | 0.996 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 89.28 | 86.57 | 1.031 | 74.87 | 73.46 | 1.019 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 82.06 | 83.86 | 0.979 | 67.94 | 73.42 | 0.925 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 561.92 | 557.37 | 1.008 | 499.42 | 485.60 | 1.028 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 4.99 | 5.28 | 0.945 | 5.01 | 5.32 | 0.943 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.36 | 27.60 | 0.882 | 24.37 | 27.65 | 0.881 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 267.12 | 270.19 | 0.989 | 267.26 | 270.34 | 0.989 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1043.46 | 1048.58 | 0.995 | 1044.48 | 1050.78 | 0.994 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1056.64 | 0.997 | 1054.72 | 1058.84 | 0.996 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4123.65 | 4132.81 | 0.998 | 4124.58 | 4137.69 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1041.41 | 1044.92 | 0.997 | 1041.41 | 1047.85 | 0.994 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 139.81 | 139.46 | 1.003 | 116.86 | 117.95 | 0.991 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 724.99 | 792.58 | 0.915 | 621.91 | 650.57 | 0.956 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1461.25 | 1520.63 | 0.961 | 1197.06 | 1218.51 | 0.982 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6306.82 | 6667.97 | 0.946 | 6944.77 | 7151.86 | 0.971 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.26 | 13.01 | 1.020 | 11.67 | 11.86 | 0.983 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 39.14 | 39.27 | 0.997 | 32.52 | 32.66 | 0.996 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 41.50 | 42.86 | 0.968 | 36.09 | 36.48 | 0.989 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 41.23 | 43.08 | 0.957 | 34.89 | 38.04 | 0.917 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 12.97 | 12.83 | 1.011 | 12.04 | 11.80 | 1.020 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 856.58 | 883.18 | 0.970 | 725.50 | 714.84 | 1.015 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 453.02 | 456.10 | 0.993 | 392.60 | 387.45 | 1.013 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 1965.06 | 1941.65 | 1.012 | 1989.63 | 1772.46 | 1.123 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 53.71 | 52.02 | 1.032 | 45.41 | 46.52 | 0.976 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 578.22 | 583.68 | 0.991 | 576.85 | 581.64 | 0.992 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 571.73 | 572.43 | 0.999 | 572.08 | 577.51 | 0.991 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2273.28 | 2275.39 | 0.999 | 2275.33 | 2280.27 | 0.998 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 32.25 | 32.78 | 0.984 | 26.42 | 27.50 | 0.961 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 453.63 | 443.12 | 1.024 | 453.89 | 442.87 | 1.025 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1723.55 | 1712.89 | 1.006 | 1726.46 | 1715.33 | 1.006 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 516.44 | 517.12 | 0.999 | 516.44 | 517.80 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.89 | 4.10 | 0.950 | 3.90 | 4.10 | 0.951 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 3.99 | 4.22 | 0.944 | 4.00 | 4.22 | 0.948 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1501.18 | 1500.12 | 1.001 | 1502.21 | 1500.12 | 1.001 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.04 | 4.20 | 0.961 | 4.02 | 4.20 | 0.957 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1499.14 | 1498.05 | 1.001 | 1502.21 | 1498.05 | 1.003 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 36.82 | 37.26 | 0.988 | 31.33 | 31.41 | 0.997 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.05 | 4.26 | 0.950 | 4.24 | 4.79 | 0.886 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.54 | 3.62 | 0.978 | 3.55 | 3.66 | 0.970 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 32.09 | 34.19 | 0.939 | 27.78 | 29.25 | 0.950 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 19.53 | 17.79 | 1.098 | 16.97 | 15.71 | 1.080 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.77 | 50.71 | 1.120 | 46.56 | 43.01 | 1.082 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 63.87 | 61.11 | 1.045 | 55.35 | 50.31 | 1.100 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 25.30 | 21.16 | 1.196 | 22.02 | 21.08 | 1.045 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 71.65 | 72.73 | 0.985 | 62.24 | 60.61 | 1.027 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 77.53 | 72.80 | 1.065 | 63.39 | 58.96 | 1.075 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 161.18 | 165.81 | 0.972 | 130.59 | 143.12 | 0.912 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 691.88 | 717.86 | 0.964 | 648.82 | 650.55 | 0.997 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.44 | 2.12 | 1.152 | 2.45 | 2.32 | 1.057 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.47 | 2.16 | 1.144 | 2.50 | 2.27 | 1.104 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 41.62 | 33.88 | 1.228 | 34.74 | 27.46 | 1.265 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.08 | 4.98 | 1.220 | 6.09 | 5.00 | 1.218 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.87 | 2.75 | 1.046 | 2.86 | 2.79 | 1.024 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.59 | 57.28 | 1.005 | 57.59 | 57.38 | 1.004 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.34 | 9.31 | 1.003 | 9.35 | 9.34 | 1.002 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.49 | 3.24 | 1.076 | 3.52 | 3.27 | 1.075 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.24 | 237.06 | 0.988 | 234.37 | 237.34 | 0.987 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.68 | 9.31 | 1.039 | 9.41 | 9.19 | 1.024 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 26.37 | 25.55 | 1.032 | 23.90 | 23.70 | 1.008 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 27.22 | 25.73 | 1.058 | 25.19 | 23.62 | 1.067 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 57.61 | 54.74 | 1.052 | 47.30 | 47.65 | 0.993 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 185.19 | 186.96 | 0.991 | 153.59 | 154.31 | 0.995 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 176.76 | 186.89 | 0.946 | 153.51 | 154.36 | 0.994 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 148.32 | 172.34 | 0.861 | 143.67 | 144.23 | 0.996 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 628.74 | 627.69 | 1.002 | 628.39 | 628.09 | 1.000 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 101.11 | 99.06 | 1.021 | 84.81 | 83.29 | 1.018 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.14 | 2.07 | 1.032 | 2.12 | 2.60 | 0.819 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.16 | 2.16 | 1.000 | 2.19 | 2.56 | 0.854 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.28 | 2.16 | 1.054 | 2.30 | 2.58 | 0.893 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.36 | 2.35 | 1.002 | 2.40 | 2.64 | 0.911 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 4.00 | 4.10 | 0.976 | 4.01 | 4.13 | 0.971 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.39 | 5.27 | 0.834 | 4.41 | 5.27 | 0.836 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.20 | 13.14 | 0.928 | 10.95 | 12.28 | 0.892 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.42 | 3.28 | 1.042 | 3.62 | 3.32 | 1.090 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.71 | 9.48 | 1.024 | 9.75 | 9.49 | 1.027 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.20 | 6.03 | 1.028 | 6.25 | 6.09 | 1.026 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.87 | 10.29 | 0.959 | 9.90 | 10.31 | 0.960 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.78 | 7.71 | 1.009 | 7.79 | 7.74 | 1.007 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.21 | 22.98 | 0.967 | 22.23 | 23.00 | 0.966 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.21 | 17.81 | 0.798 | 14.22 | 17.84 | 0.797 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 63.65 | 55.50 | 1.147 | 53.11 | 47.10 | 1.128 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 23.85 | 23.23 | 1.027 | 23.38 | 23.19 | 1.008 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 263.90 | 269.44 | 0.979 | 262.43 | 267.84 | 0.980 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.31 | 269.76 | 0.976 | 261.85 | 268.45 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1059.81 | 0.986 | 1043.46 | 1060.79 | 0.984 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 389.51 | 393.21 | 0.991 | 385.02 | 391.60 | 0.983 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 278.67 | 266.18 | 1.047 | 274.30 | 264.02 | 1.039 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.14 | 2.12 | 1.010 | 2.17 | 2.23 | 0.973 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 51.48 | 58.78 | 0.876 | 51.64 | 59.23 | 0.872 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.06 | 11.00 | 0.914 | 10.01 | 11.01 | 0.909 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.72 | 2.81 | 0.969 | 2.75 | 2.82 | 0.974 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.77 | 2.91 | 0.954 | 2.81 | 2.95 | 0.953 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.27 | 7.83 | 0.929 | 6.68 | 7.36 | 0.907 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 64.60 | 77.38 | 0.835 | 54.12 | 64.44 | 0.840 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.48 | 6.14 | 1.055 | 6.56 | 6.70 | 0.979 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.33 | 2.47 | 0.944 | 2.40 | 2.56 | 0.936 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 48.97 | 63.43 | 0.772 | 49.47 | 63.63 | 0.777 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.43 | 2.47 | 0.985 | 2.47 | 2.49 | 0.990 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.51 | 2.59 | 0.970 | 2.53 | 2.57 | 0.984 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.53 | 7.51 | 1.003 | 7.28 | 7.22 | 1.008 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 265.65 | 266.39 | 0.997 | 265.78 | 266.53 | 0.997 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.43 | 2.49 | 0.975 | 2.47 | 2.53 | 0.978 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.37 | 7.66 | 0.961 | 7.29 | 7.30 | 0.998 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.71 | 2.80 | 0.969 | 2.69 | 2.85 | 0.946 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.73 | 2.87 | 0.952 | 2.77 | 2.91 | 0.949 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.62 | 10.91 | 0.973 | 10.36 | 10.32 | 1.003 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 568.32 | 566.28 | 1.004 | 568.66 | 567.63 | 1.002 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.71 | 2.89 | 0.940 | 2.73 | 2.92 | 0.933 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 566.96 | 569.01 | 0.996 | 567.98 | 568.32 | 0.999 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.71 | 2.59 | 1.046 | 2.69 | 2.61 | 1.033 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 62.12 | 52.81 | 1.176 | 54.41 | 52.68 | 1.033 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.03 | 2.87 | 1.055 | 3.03 | 2.92 | 1.037 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.10 | 3.00 | 1.033 | 3.13 | 3.00 | 1.043 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.40 | 10.66 | 1.163 | 11.08 | 9.88 | 1.122 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 162.13 | 162.31 | 0.999 | 161.88 | 162.31 | 0.997 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.17 | 3.02 | 1.052 | 3.40 | 3.33 | 1.020 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 161.96 | 162.30 | 0.998 | 161.79 | 162.39 | 0.996 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.18 | 3.03 | 1.051 | 3.33 | 3.21 | 1.037 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 163.93 | 164.35 | 0.997 | 162.89 | 163.76 | 0.995 |
