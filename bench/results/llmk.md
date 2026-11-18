# LLM kernels through cu2sycl (NVIDIA L4, 620.70.06)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.055 | 1.000 |
| awq_gemv | 6/6 | 0.994 | 0.916 |
| bnb_4bit | 8/8 | 0.982 | 0.927 |
| causal_conv1d | 8/8 | 0.989 | 0.917 |
| exllamav2_qgemm | 4/4 | 0.962 | 0.921 |
| flash_attn2 | 7/7 | 0.965 | 0.905 |
| flashinfer_decode | 7/7 | 0.992 | 0.977 |
| flashinfer_misc | 13/13 | 0.976 | 0.884 |
| flashinfer_prefill | 5/5 | 0.947 | 0.877 |
| ft_mmha | 7/7 | 0.974 | 0.890 |
| mamba_scan | 4/4 | 0.961 | 0.929 |
| marlin | 5/8 | 0.988 | 0.960 |
| megatron_softmax | 7/7 | 0.992 | 0.956 |
| unit_ptx | 8/8 | 0.998 | nan |
| vllm_activation | 9/9 | 0.972 | 0.932 |
| vllm_awq | 8/8 | 1.015 | 0.954 |
| vllm_cache | 9/9 | 1.087 | 0.989 |
| vllm_gptq | 9/9 | 1.004 | 0.969 |
| vllm_moe | 13/13 | 0.974 | 0.828 |
| vllm_paged_attention | 8/8 | 0.989 | 0.803 |
| vllm_quant | 10/10 | 0.935 | 0.845 |
| vllm_rmsnorm | 14/14 | 0.975 | 0.879 |
| vllm_rotary | 8/8 | 1.037 | 1.000 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.01 | 9.23 | 1.083 | 10.02 | 9.25 | 1.084 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.27 | 9.40 | 1.092 | 10.26 | 9.43 | 1.089 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 18.98 | 17.71 | 1.071 | 16.07 | 15.06 | 1.067 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 276.19 | 273.26 | 1.011 | 271.82 | 272.10 | 0.999 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 8.02 | 7.58 | 1.058 | 8.78 | 8.41 | 1.044 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.87 | 11.12 | 1.067 | 10.57 | 10.23 | 1.034 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 271.80 | 271.80 | 1.000 | 271.65 | 271.80 | 0.999 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.82 | 18.64 | 1.063 | 17.88 | 16.35 | 1.094 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.41 | 10.24 | 1.017 | 9.58 | 9.36 | 1.024 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 33.21 | 32.83 | 1.012 | 27.97 | 27.52 | 1.016 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 31.42 | 32.03 | 0.981 | 27.10 | 26.74 | 1.014 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 16.58 | 18.09 | 0.916 | 16.26 | 15.91 | 1.022 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 61.82 | 60.47 | 1.022 | 53.12 | 49.53 | 1.072 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 63.43 | 62.14 | 1.021 | 53.19 | 51.41 | 1.035 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 276.33 | 264.33 | 1.045 | 274.11 | 264.63 | 1.036 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1044.48 | 1039.92 | 1.004 | 862.16 | 943.73 | 0.914 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 103.78 | 94.48 | 1.098 | 74.83 | 66.12 | 1.132 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.81 | 648.60 | 0.974 | 631.47 | 648.27 | 0.974 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.36 | 28.22 | 0.934 | 22.17 | 23.52 | 0.943 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 87.30 | 94.16 | 0.927 | 71.31 | 79.94 | 0.892 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.61 | 27.96 | 0.952 | 22.08 | 23.37 | 0.945 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 87.73 | 93.94 | 0.934 | 70.62 | 76.60 | 0.922 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 23.30 | 23.64 | 0.986 | 19.25 | 20.01 | 0.962 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 47.06 | 46.64 | 1.009 | 38.44 | 38.87 | 0.989 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 352.87 | 352.88 | 1.000 | 352.05 | 352.05 | 1.000 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1409.02 | 1408.94 | 1.000 | 1409.02 | 1410.89 | 0.999 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 54.58 | 59.52 | 0.917 | 44.81 | 49.28 | 0.909 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 390.35 | 380.52 | 1.026 | 389.09 | 380.71 | 1.022 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.43 | 2.52 | 0.964 | 2.69 | 2.70 | 0.998 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 14.25 | 14.01 | 1.017 | 13.61 | 13.58 | 1.002 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.36 | 9.50 | 0.985 | 8.31 | 8.66 | 0.960 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 27.74 | 28.21 | 0.983 | 24.22 | 24.63 | 0.983 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 53.85 | 58.47 | 0.921 | 45.75 | 49.35 | 0.927 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 184.16 | 191.82 | 0.960 | 150.21 | 156.59 | 0.959 |
| flash_attn2 | prefill_causal_b1_q2048_k2048_splits1 | ✓ | 619.52 | 654.34 | 0.947 | 509.60 | 529.75 | 0.962 |
| flash_attn2 | prefill_causal_b4_q512_k512_splits1 | ✓ | 177.23 | 195.75 | 0.905 | 155.18 | 157.87 | 0.983 |
| flash_attn2 | prefill_causal_b1_q4096_k4096_splits1 | ✓ | 2465.79 | 2593.87 | 0.951 | 2585.60 | 2656.25 | 0.973 |
| flash_attn2 | prefill_b1_q2048_k2048_splits1 | ✓ | 1044.99 | 1063.42 | 0.983 | 883.71 | 887.76 | 0.995 |
| flash_attn2 | decode_b1_q1_k4096_splits11 | ✓ | 27.38 | 27.82 | 0.984 | 26.88 | 27.33 | 0.983 |
| flash_attn2 | decode_b8_q1_k2048_splits8 | ✓ | 281.45 | 281.88 | 0.998 | 280.72 | 281.46 | 0.997 |
| flash_attn2 | decode_b16_q1_k4096_splits1 | ✓ | 1157.18 | 1165.04 | 0.993 | 1136.64 | 1130.86 | 1.005 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.98 | 15.33 | 0.977 | 15.01 | 15.39 | 0.976 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 25.19 | 25.09 | 1.004 | 23.13 | 23.16 | 0.999 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.07 | 11.24 | 0.985 | 11.10 | 11.28 | 0.984 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 23.20 | 23.68 | 0.980 | 21.81 | 22.10 | 0.987 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 44.94 | 44.37 | 1.013 | 38.30 | 38.27 | 1.001 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1077.25 | 1079.35 | 0.998 | 1077.25 | 1081.30 | 0.996 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1069.06 | 1078.12 | 0.992 | 1069.06 | 1081.06 | 0.989 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.46 | 2.47 | 0.996 | 2.50 | 3.36 | 0.745 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.58 | 2.49 | 1.035 | 2.58 | 3.27 | 0.788 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 265.22 | 265.36 | 0.999 | 265.05 | 265.51 | 0.998 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 265.36 | 265.36 | 1.000 | 265.07 | 265.80 | 0.997 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.78 | 2.74 | 1.012 | 2.82 | 3.31 | 0.851 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 579.58 | 580.24 | 0.999 | 578.61 | 580.28 | 0.997 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 579.92 | 579.91 | 1.000 | 579.92 | 581.22 | 0.998 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.07 | 3.08 | 0.997 | 3.11 | 3.09 | 1.005 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 363.73 | 363.52 | 1.001 | 363.52 | 363.52 | 1.000 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 363.73 | 363.09 | 1.002 | 363.31 | 363.13 | 1.000 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.61 | 33.19 | 0.892 | 31.23 | 35.30 | 0.885 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.36 | 59.81 | 0.892 | 53.33 | 59.94 | 0.890 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 122.11 | 138.11 | 0.884 | 122.18 | 138.39 | 0.883 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 51.09 | 58.26 | 0.877 | 43.05 | 50.88 | 0.846 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 601.09 | 620.57 | 0.969 | 502.55 | 549.24 | 0.915 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 90.70 | 92.20 | 0.984 | 74.87 | 77.62 | 0.965 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 82.98 | 89.67 | 0.925 | 68.29 | 72.98 | 0.936 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 582.14 | 590.98 | 0.985 | 509.70 | 519.53 | 0.981 |
| ft_mmha | mmha_f16_b1_t16_rope | ✓ | 5.03 | 5.23 | 0.962 | 5.05 | 5.26 | 0.961 |
| ft_mmha | mmha_f16_b1_t1024_rope | ✓ | 24.33 | 27.33 | 0.890 | 24.33 | 27.40 | 0.888 |
| ft_mmha | mmha_f16_b1_t4096_rope | ✓ | 268.14 | 271.51 | 0.988 | 268.11 | 272.09 | 0.985 |
| ft_mmha | mmha_f16_b8_t2048_rope | ✓ | 1044.48 | 1049.56 | 0.995 | 1044.48 | 1053.71 | 0.991 |
| ft_mmha | mmha_f16_b16_t1024_rope | ✓ | 1053.70 | 1056.64 | 0.997 | 1054.66 | 1060.79 | 0.994 |
| ft_mmha | mmha_f16_b16_t4096 | ✓ | 4122.62 | 4132.81 | 0.998 | 4123.65 | 4135.74 | 0.997 |
| ft_mmha | mmha_bf16_b8_t2048 | ✓ | 1043.46 | 1046.88 | 0.997 | 1043.46 | 1049.80 | 0.994 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 145.89 | 143.24 | 1.018 | 118.36 | 119.08 | 0.994 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 753.32 | 810.67 | 0.929 | 627.78 | 752.99 | 0.834 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1501.18 | 1573.85 | 0.954 | 1204.22 | 1176.64 | 1.023 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6385.66 | 6747.07 | 0.946 | 7207.94 | 7211.91 | 0.999 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.14 | 13.46 | 0.976 | 11.65 | 12.06 | 0.966 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 38.47 | 40.08 | 0.960 | 32.57 | 33.34 | 0.977 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 43.62 | 44.37 | 0.983 | 36.38 | 37.39 | 0.973 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 42.33 | 43.38 | 0.976 | 35.05 | 36.09 | 0.971 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.61 | 12.98 | 1.048 | 12.04 | 11.86 | 1.015 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 904.70 | 905.15 | 1.000 | 749.06 | 721.43 | 1.038 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 473.29 | 476.56 | 0.993 | 397.72 | 412.06 | 0.965 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2105.34 | 2034.67 | 1.035 | 2163.71 | 1800.05 | 1.202 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 56.32 | 58.07 | 0.970 | 45.65 | 46.74 | 0.977 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 573.86 | 577.88 | 0.993 | 573.44 | 579.24 | 0.990 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 575.15 | 575.15 | 1.000 | 576.17 | 576.86 | 0.999 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2275.33 | 2276.37 | 1.000 | 2275.23 | 2281.49 | 0.997 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 32.32 | 33.81 | 0.956 | 27.04 | 27.89 | 0.969 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 451.07 | 443.73 | 1.017 | 451.05 | 444.21 | 1.015 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1732.61 | 1719.24 | 1.008 | 1733.63 | 1719.73 | 1.008 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 516.44 | 517.46 | 0.998 | 516.72 | 518.14 | 0.997 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.88 | 4.07 | 0.955 | 3.90 | 4.09 | 0.953 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 4.00 | 4.19 | 0.955 | 4.02 | 4.20 | 0.956 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1498.11 | 1501.22 | 0.998 | 1503.23 | 1502.20 | 1.001 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.02 | 4.20 | 0.956 | 4.04 | 4.21 | 0.958 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1500.16 | 1500.24 | 1.000 | 1501.09 | 1502.20 | 0.999 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 37.73 | 37.65 | 1.002 | 31.48 | 31.55 | 0.998 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.09 | 4.26 | 0.959 | 4.28 | 4.65 | 0.920 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.59 | 3.62 | 0.990 | 3.60 | 3.65 | 0.987 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 32.77 | 35.16 | 0.932 | 27.95 | 29.23 | 0.956 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 20.03 | 18.41 | 1.088 | 17.91 | 17.14 | 1.045 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 56.84 | 53.23 | 1.068 | 46.82 | 44.46 | 1.053 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 67.88 | 65.32 | 1.039 | 55.85 | 54.07 | 1.033 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 26.29 | 26.54 | 0.990 | 22.17 | 22.89 | 0.968 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 74.94 | 76.66 | 0.978 | 62.43 | 67.99 | 0.918 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 79.28 | 78.00 | 1.016 | 64.35 | 63.59 | 1.012 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 161.52 | 169.36 | 0.954 | 130.73 | 143.05 | 0.914 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 720.21 | 723.96 | 0.995 | 650.63 | 650.96 | 1.000 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.40 | 2.12 | 1.128 | 2.44 | 2.68 | 0.912 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.47 | 2.20 | 1.123 | 2.49 | 2.63 | 0.945 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 40.74 | 32.83 | 1.241 | 34.72 | 27.23 | 1.275 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.07 | 4.96 | 1.224 | 6.07 | 4.97 | 1.221 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.81 | 2.77 | 1.017 | 2.83 | 2.80 | 1.013 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 57.59 | 57.31 | 1.005 | 57.59 | 57.41 | 1.003 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.35 | 9.32 | 1.003 | 9.36 | 9.34 | 1.002 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.50 | 3.23 | 1.083 | 3.52 | 3.26 | 1.078 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 235.39 | 238.10 | 0.989 | 235.51 | 238.46 | 0.988 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.72 | 9.43 | 1.031 | 9.49 | 9.29 | 1.022 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 26.34 | 25.53 | 1.032 | 23.95 | 23.96 | 0.999 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 25.64 | 26.45 | 0.969 | 23.78 | 23.63 | 1.006 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 57.92 | 57.83 | 1.002 | 47.75 | 48.13 | 0.992 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 183.69 | 188.84 | 0.973 | 155.81 | 164.95 | 0.945 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 189.68 | 190.71 | 0.995 | 155.18 | 155.82 | 0.996 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 177.55 | 177.94 | 0.998 | 145.33 | 145.56 | 0.998 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 630.10 | 628.74 | 1.002 | 629.42 | 628.42 | 1.002 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 103.60 | 100.05 | 1.036 | 84.81 | 83.47 | 1.016 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.05 | 2.15 | 0.955 | 2.19 | 2.82 | 0.777 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.16 | 2.15 | 1.005 | 2.25 | 2.77 | 0.813 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.31 | 2.16 | 1.071 | 2.30 | 2.79 | 0.825 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.35 | 2.46 | 0.954 | 2.39 | 2.74 | 0.871 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.95 | 4.11 | 0.960 | 3.95 | 4.15 | 0.952 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.34 | 5.24 | 0.828 | 4.37 | 5.23 | 0.835 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.48 | 13.74 | 0.908 | 10.93 | 12.56 | 0.870 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.48 | 3.35 | 1.040 | 3.63 | 3.46 | 1.050 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.70 | 9.49 | 1.022 | 9.72 | 9.51 | 1.023 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.24 | 6.13 | 1.017 | 6.23 | 6.18 | 1.008 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.89 | 10.28 | 0.962 | 9.91 | 10.31 | 0.962 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.67 | 7.73 | 0.993 | 7.71 | 7.77 | 0.992 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.14 | 22.76 | 0.973 | 22.16 | 22.81 | 0.971 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.34 | 17.85 | 0.803 | 14.34 | 17.89 | 0.802 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 64.37 | 56.52 | 1.139 | 54.77 | 47.26 | 1.159 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.00 | 23.43 | 1.024 | 23.42 | 23.19 | 1.010 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 264.49 | 269.01 | 0.983 | 262.73 | 267.86 | 0.981 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 263.17 | 270.19 | 0.974 | 262.00 | 268.14 | 0.977 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1059.82 | 0.986 | 1044.48 | 1063.72 | 0.982 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 391.58 | 393.21 | 0.996 | 387.69 | 391.94 | 0.989 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 278.97 | 267.30 | 1.044 | 274.43 | 264.93 | 1.036 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.10 | 2.12 | 0.991 | 2.26 | 2.50 | 0.902 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 54.95 | 54.72 | 1.004 | 54.92 | 55.48 | 0.990 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 9.96 | 10.44 | 0.955 | 9.96 | 10.47 | 0.952 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.78 | 2.86 | 0.973 | 2.75 | 2.84 | 0.969 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.79 | 2.90 | 0.959 | 2.80 | 2.93 | 0.953 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.20 | 8.16 | 0.882 | 6.69 | 7.37 | 0.908 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 63.98 | 75.12 | 0.852 | 58.96 | 65.79 | 0.896 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.47 | 6.47 | 1.001 | 6.54 | 6.45 | 1.014 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.33 | 2.56 | 0.908 | 2.39 | 2.60 | 0.921 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 52.48 | 62.09 | 0.845 | 53.11 | 54.27 | 0.979 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.40 | 2.48 | 0.965 | 2.44 | 2.57 | 0.948 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.52 | 2.50 | 1.008 | 2.51 | 2.54 | 0.986 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.43 | 7.63 | 0.974 | 7.25 | 7.19 | 1.008 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 265.51 | 266.10 | 0.998 | 265.65 | 266.97 | 0.995 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.48 | 2.49 | 0.996 | 2.47 | 2.56 | 0.964 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.33 | 7.57 | 0.968 | 7.24 | 7.25 | 0.998 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.66 | 2.77 | 0.959 | 2.68 | 2.80 | 0.959 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.80 | 2.82 | 0.991 | 2.78 | 2.87 | 0.970 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 10.87 | 11.12 | 0.977 | 10.36 | 10.32 | 1.004 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 566.96 | 568.97 | 0.996 | 567.98 | 569.01 | 0.998 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.71 | 2.82 | 0.962 | 2.73 | 2.87 | 0.952 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 567.69 | 570.03 | 0.996 | 568.59 | 570.35 | 0.997 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.66 | 2.70 | 0.983 | 2.69 | 2.74 | 0.983 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 61.65 | 70.14 | 0.879 | 57.02 | 59.01 | 0.966 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 2.96 | 2.91 | 1.016 | 2.99 | 2.90 | 1.032 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.08 | 2.92 | 1.054 | 3.09 | 2.96 | 1.043 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.35 | 10.63 | 1.162 | 11.07 | 9.86 | 1.123 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 160.09 | 158.63 | 1.009 | 157.37 | 157.01 | 1.002 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.15 | 3.07 | 1.028 | 3.46 | 3.37 | 1.027 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 159.49 | 158.64 | 1.005 | 156.93 | 156.68 | 1.002 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.17 | 3.07 | 1.033 | 3.34 | 3.23 | 1.035 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 154.15 | 154.15 | 1.000 | 151.54 | 151.71 | 0.999 |
