# LLM kernels through cu2sycl (NVIDIA L4, 610.57.04)

Ratio = CUDA time / cu2sycl time (>1 means the SYCL translation is faster). Device time: a batch of launches enqueued behind a busy kernel, so the GPU runs them back to back (host submission excluded, as with CUDA graphs); stream time: the same batch on an idle GPU (includes per-launch host submission). Median of 25 batches per case; variants run back to back in one container, order alternating per round (best round kept). Pass = the cu2sycl result matches the driver's CPU reference; '(CUDA ✗)' marks cases where the nvcc build itself fails that check.

| kernel | cases passed | geomean ratio | worst case |
|---|---|---:|---:|
| apex_layernorm | 8/8 | 1.042 | 1.001 |
| awq_gemv | 6/6 | 1.019 | 0.998 |
| bnb_4bit | 8/8 | 0.869 | 0.696 |
| causal_conv1d | 8/8 | 0.985 | 0.901 |
| exllamav2_qgemm | 4/4 | 0.931 | 0.906 |
| flashinfer_decode | 7/7 | 0.992 | 0.952 |
| flashinfer_misc | 13/13 | 0.950 | 0.840 |
| flashinfer_prefill | 5/5 | 0.970 | 0.821 |
| mamba_scan | 4/4 | 0.690 | 0.658 |
| marlin | 5/8 | 0.929 | 0.909 |
| megatron_softmax | 7/7 | 0.964 | 0.827 |
| unit_ptx | 8/8 | 1.014 | nan |
| vllm_activation | 9/9 | 0.949 | 0.845 |
| vllm_awq | 8/8 | 1.008 | 0.940 |
| vllm_cache | 9/9 | 1.083 | 0.986 |
| vllm_gptq | 9/9 | 0.996 | 0.948 |
| vllm_moe | 13/13 | 0.917 | 0.794 |
| vllm_paged_attention | 8/8 | 0.991 | 0.795 |
| vllm_quant | 10/10 | 0.959 | 0.858 |
| vllm_rmsnorm | 14/14 | 0.980 | 0.921 |
| vllm_rotary | 8/8 | 1.042 | 1.009 |

## Per case

| kernel | case | pass | CUDA µs | cu2sycl µs | ratio | CUDA stream µs | cu2sycl stream µs | stream ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|
| apex_layernorm | layer_norm_f16_t1_h4096 | ✓ | 10.01 | 9.36 | 1.070 | 10.03 | 9.37 | 1.071 |
| apex_layernorm | layer_norm_f16_t16_h4096 | ✓ | 10.29 | 9.67 | 1.063 | 10.29 | 9.67 | 1.064 |
| apex_layernorm | layer_norm_f16_t512_h4096 | ✓ | 19.32 | 17.80 | 1.086 | 17.63 | 15.89 | 1.110 |
| apex_layernorm | layer_norm_f16_t4096_h4096 | ✓ | 278.09 | 276.63 | 1.005 | 274.29 | 274.71 | 0.998 |
| apex_layernorm | rms_norm_f16_t1_h4096 | ✓ | 7.99 | 7.60 | 1.052 | 8.95 | 8.52 | 1.051 |
| apex_layernorm | rms_norm_f16_t512_h4096 | ✓ | 11.71 | 11.16 | 1.050 | 10.63 | 10.41 | 1.021 |
| apex_layernorm | rms_norm_f16_t4096_h4096 | ✓ | 273.55 | 273.40 | 1.001 | 271.80 | 272.70 | 0.997 |
| apex_layernorm | layer_norm_bf16_t512_h4096 | ✓ | 19.80 | 19.58 | 1.011 | 17.53 | 17.59 | 0.996 |
| awq_gemv | awq_gemv_m1_k4096_n4096 | ✓ | 10.46 | 10.11 | 1.035 | 9.86 | 9.58 | 1.030 |
| awq_gemv | awq_gemv_m1_k4096_n14336 | ✓ | 33.60 | 33.40 | 1.006 | 28.50 | 27.76 | 1.027 |
| awq_gemv | awq_gemv_m1_k14336_n4096 | ✓ | 33.12 | 32.50 | 1.019 | 27.63 | 27.19 | 1.016 |
| awq_gemv | awq_gemv_m4_k4096_n4096 | ✓ | 18.78 | 18.24 | 1.030 | 16.62 | 16.16 | 1.029 |
| awq_gemv | awq_gemv_m4_k4096_n14336 | ✓ | 63.19 | 61.67 | 1.025 | 52.03 | 52.86 | 0.984 |
| awq_gemv | awq_gemv_m4_k14336_n4096 | ✓ | 63.71 | 63.84 | 0.998 | 54.08 | 54.46 | 0.993 |
| bnb_4bit | nf4_quantize_bs64_f16_4096x4096 | ✓ | 289.65 | 280.43 | 1.033 | 275.16 | 266.83 | 1.031 |
| bnb_4bit | nf4_quantize_bs64_bf16_14336x4096 | ✓ | 1070.08 | 1093.75 | 0.978 | 927.23 | 833.98 | 1.112 |
| bnb_4bit | nf4_dequantize_bs64_f16_4096x4096 | ✓ | 106.38 | 97.83 | 1.087 | 76.76 | 71.06 | 1.080 |
| bnb_4bit | nf4_dequantize_bs64_bf16_14336x4096 | ✓ | 631.81 | 644.69 | 0.980 | 632.15 | 645.67 | 0.979 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n4096_k4096 | ✓ | 26.89 | 34.75 | 0.774 | 22.77 | 28.92 | 0.787 |
| bnb_4bit | nf4_gemv_bs64_f16_m1_n14336_k4096 | ✓ | 89.88 | 114.35 | 0.786 | 73.58 | 94.68 | 0.777 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n4096_k4096 | ✓ | 26.59 | 38.18 | 0.696 | 22.40 | 32.04 | 0.699 |
| bnb_4bit | nf4_gemv_bs64_bf16_m1_n14336_k4096 | ✓ | 89.09 | 125.05 | 0.712 | 72.93 | 102.90 | 0.709 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l512_w4_silu | ✓ | 23.50 | 24.12 | 0.974 | 20.20 | 21.17 | 0.954 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b1_d5120_l2048_w4_silu | ✓ | 45.92 | 46.12 | 0.996 | 38.95 | 39.53 | 0.985 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l512_w4_silu | ✓ | 353.28 | 351.86 | 1.004 | 352.27 | 352.25 | 1.000 |
| causal_conv1d | conv1d_fwd_chfirst_f16_b8_d5120_l2048_w4_silu | ✓ | 1404.93 | 1406.98 | 0.999 | 1405.95 | 1409.91 | 0.997 |
| causal_conv1d | conv1d_fwd_chlast_f16_b1_d5120_l2048_w4_silu | ✓ | 55.18 | 61.26 | 0.901 | 45.43 | 50.24 | 0.904 |
| causal_conv1d | conv1d_fwd_chlast_f16_b8_d5120_l512_w4_silu | ✓ | 389.32 | 390.53 | 0.997 | 390.14 | 390.92 | 0.998 |
| causal_conv1d | conv1d_update_f16_b1_d5120_w4_silu | ✓ | 2.39 | 2.41 | 0.991 | 2.76 | 3.13 | 0.881 |
| causal_conv1d | conv1d_update_f16_b64_d5120_w4_silu | ✓ | 14.43 | 14.05 | 1.026 | 13.43 | 13.46 | 0.998 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n4096_k4096 | ✓ | 9.27 | 10.22 | 0.906 | 8.44 | 9.34 | 0.904 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m1_n14336_k4096 | ✓ | 28.53 | 30.38 | 0.939 | 26.86 | 28.49 | 0.943 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n4096_k4096 | ✓ | 55.98 | 59.55 | 0.940 | 46.79 | 49.73 | 0.941 |
| exllamav2_qgemm | gptq_q4_gemm_g128_m16_n14336_k4096 | ✓ | 187.63 | 199.42 | 0.941 | 171.40 | 171.95 | 0.997 |
| flashinfer_decode | single_decode_f16_kv512 | ✓ | 14.90 | 14.51 | 1.027 | 14.93 | 14.57 | 1.024 |
| flashinfer_decode | single_decode_f16_kv4096 | ✓ | 25.91 | 25.09 | 1.033 | 23.33 | 23.58 | 0.989 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv512 | ✓ | 11.10 | 11.02 | 1.007 | 11.10 | 11.03 | 1.007 |
| flashinfer_decode | batch_paged_decode_f16_b1_kv4096 | ✓ | 24.52 | 24.14 | 1.016 | 22.11 | 22.52 | 0.982 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv512_ragged | ✓ | 43.59 | 45.65 | 0.955 | 39.51 | 40.81 | 0.968 |
| flashinfer_decode | batch_paged_decode_f16_b16_kv4096_ragged | ✓ | 1076.22 | 1124.51 | 0.957 | 1078.21 | 1113.77 | 0.968 |
| flashinfer_decode | batch_paged_decode_bf16_b16_kv4096_ragged | ✓ | 1069.06 | 1123.05 | 0.952 | 1069.06 | 1106.93 | 0.966 |
| flashinfer_misc | rmsnorm_f16_t1_h4096 | ✓ | 2.54 | 2.73 | 0.931 | 2.83 | 4.34 | 0.651 |
| flashinfer_misc | rmsnorm_f16_t16_h4096 | ✓ | 2.59 | 2.75 | 0.941 | 2.75 | 4.33 | 0.635 |
| flashinfer_misc | rmsnorm_f16_t4096_h4096 | ✓ | 263.75 | 263.60 | 1.001 | 263.74 | 263.76 | 1.000 |
| flashinfer_misc | rmsnorm_bf16_t4096_h4096 | ✓ | 263.46 | 263.46 | 1.000 | 263.75 | 263.31 | 1.002 |
| flashinfer_misc | fused_add_rmsnorm_f16_t16_h4096 | ✓ | 2.87 | 3.01 | 0.954 | 2.86 | 4.34 | 0.658 |
| flashinfer_misc | fused_add_rmsnorm_f16_t4096_h4096 | ✓ | 580.95 | 581.30 | 0.999 | 580.95 | 581.30 | 0.999 |
| flashinfer_misc | fused_add_rmsnorm_bf16_t4096_h4096 | ✓ | 581.97 | 580.97 | 1.002 | 581.63 | 582.68 | 0.998 |
| flashinfer_misc | rope_pos_ids_f16_t16_pos4000 | ✓ | 3.19 | 3.14 | 1.013 | 3.19 | 3.74 | 0.852 |
| flashinfer_misc | rope_pos_ids_f16_t4096_pos0 | ✓ | 364.95 | 365.33 | 0.999 | 364.54 | 364.75 | 0.999 |
| flashinfer_misc | rope_pos_ids_bf16_t4096_pos0 | ✓ | 364.54 | 365.23 | 0.998 | 363.93 | 364.75 | 0.998 |
| flashinfer_misc | top_p_sampling_f32_b1_v128256_p0.90 | ✓ | 29.50 | 35.11 | 0.840 | 32.48 | 38.61 | 0.841 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.90 | ✓ | 53.33 | 62.40 | 0.855 | 53.39 | 62.56 | 0.853 |
| flashinfer_misc | top_p_sampling_f32_b16_v128256_p0.50 | ✓ | 121.98 | 144.76 | 0.843 | 122.05 | 145.09 | 0.841 |
| flashinfer_prefill | single_prefill_f16_causal_q512_kv512 | ✓ | 52.41 | 63.81 | 0.821 | 44.72 | 55.63 | 0.804 |
| flashinfer_prefill | single_prefill_f16_causal_q2048_kv2048 | ✓ | 598.02 | 557.70 | 1.072 | 509.61 | 534.18 | 0.954 |
| flashinfer_prefill | single_prefill_f16_full_q512_kv512 | ✓ | 92.79 | 99.10 | 0.936 | 74.40 | 81.42 | 0.914 |
| flashinfer_prefill | single_prefill_f16_causal_q128_kv2048 | ✓ | 85.83 | 87.71 | 0.979 | 70.80 | 73.75 | 0.960 |
| flashinfer_prefill | single_prefill_bf16_causal_q2048_kv2048 | ✓ | 606.89 | 570.96 | 1.063 | 512.68 | 542.32 | 0.945 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l512_n16_z_softplus | ✓ | 150.40 | 211.36 | 0.712 | 123.90 | 184.42 | 0.672 |
| mamba_scan | selective_scan_fwd_f16_b1_d5120_l2048_n16_z_softplus | ✓ | 796.67 | 1209.84 | 0.658 | 743.08 | 1022.49 | 0.727 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l512_n16_z_softplus | ✓ | 1514.50 | 2114.50 | 0.716 | 1313.79 | 1989.75 | 0.660 |
| mamba_scan | selective_scan_fwd_f16_b8_d5120_l2048_n16_z_softplus | ✓ | 6945.79 | 10291.01 | 0.675 | 8012.80 | 10553.71 | 0.759 |
| marlin | marlin_g128_m1_k4096_n4096 | ✓ | 13.43 | 14.74 | 0.911 | 12.11 | 13.29 | 0.911 |
| marlin | marlin_g128_m1_k4096_n14336 | ✓ | 40.77 | 43.38 | 0.940 | 36.49 | 36.77 | 0.992 |
| marlin | marlin_g128_m16_k4096_n14336 | ✓ | 44.85 | 49.34 | 0.909 | 37.32 | 41.15 | 0.907 |
| marlin | marlin_g128_m16_k14336_n4096 | ✓ | 43.32 | 47.33 | 0.915 | 35.99 | 39.53 | 0.910 |
| marlin | marlin_pc_m16_k4096_n4096 | ✓ | 13.71 | 14.14 | 0.970 | 12.49 | 13.09 | 0.954 |
| marlin | marlin_g128_m512_k4096_n14336 | ✗ (CUDA ✗) | 1001.98 | 1025.15 | 0.977 | 790.03 | 793.95 | 0.995 |
| marlin | marlin_g128_m1024_k4096_n4096 | ✗ (CUDA ✗) | 487.42 | 501.71 | 0.972 | 406.78 | 417.60 | 0.974 |
| marlin | marlin_g128_m1024_k14336_n4096 | ✗ (CUDA ✗) | 2101.25 | 2126.95 | 0.988 | 2231.30 | 2330.57 | 0.957 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s512 | ✓ | 58.98 | 64.62 | 0.913 | 47.81 | 53.36 | 0.896 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b4_h32_s512 | ✓ | 585.04 | 585.73 | 0.999 | 582.32 | 586.06 | 0.994 |
| megatron_softmax | scaled_masked_softmax_pad_f16_b4_h32_s512 | ✓ | 578.22 | 577.88 | 1.001 | 589.14 | 580.00 | 1.016 |
| megatron_softmax | scaled_masked_softmax_causal_f16_b1_h32_s2048 | ✓ | 2272.26 | 2273.44 | 0.999 | 2275.33 | 2275.39 | 1.000 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s512 | ✓ | 32.89 | 39.77 | 0.827 | 27.68 | 35.50 | 0.780 |
| megatron_softmax | upper_triang_softmax_f16_b4_h32_s512 | ✓ | 456.45 | 443.85 | 1.028 | 456.70 | 444.70 | 1.027 |
| megatron_softmax | upper_triang_softmax_f16_b1_h32_s2048 | ✓ | 1727.49 | 1726.56 | 1.001 | 1728.51 | 1725.59 | 1.002 |
| unit_ptx | mma_m16n8k16_f16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k16_bf16 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_m16n8k32_s8 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4 | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | ldmatrix_x4_trans | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | pipeline_memcpy_async_zfill | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | prmt_lop3_shfl_laneid | ✓ | 0.00 | 0.00 | nan | 0.00 | 0.00 | – |
| unit_ptx | mma_throughput | ✓ | 532.48 | 525.31 | 1.014 | 517.12 | 518.14 | 0.998 |
| vllm_activation | silu_and_mul_f16_t1_d14336 | ✓ | 3.85 | 4.07 | 0.947 | 3.89 | 4.06 | 0.957 |
| vllm_activation | silu_and_mul_f16_t16_d14336 | ✓ | 3.99 | 4.17 | 0.957 | 4.02 | 4.18 | 0.961 |
| vllm_activation | silu_and_mul_f16_t4096_d14336 | ✓ | 1499.14 | 1500.24 | 0.999 | 1502.14 | 1500.24 | 1.001 |
| vllm_activation | silu_and_mul_bf16_t16_d14336 | ✓ | 4.00 | 4.74 | 0.845 | 4.01 | 4.74 | 0.848 |
| vllm_activation | silu_and_mul_bf16_t4096_d14336 | ✓ | 1500.16 | 1499.02 | 1.001 | 1503.20 | 1502.44 | 1.001 |
| vllm_activation | gelu_and_mul_f16_t512_d14336 | ✓ | 38.91 | 38.46 | 1.012 | 32.22 | 32.33 | 0.997 |
| vllm_activation | gelu_and_mul_bf16_t16_d14336 | ✓ | 4.09 | 4.40 | 0.928 | 4.29 | 4.65 | 0.923 |
| vllm_activation | gelu_tanh_and_mul_f16_t16_d14336 | ✓ | 3.58 | 3.71 | 0.966 | 3.58 | 3.72 | 0.963 |
| vllm_activation | gelu_tanh_and_mul_bf16_t512_d14336 | ✓ | 33.63 | 37.53 | 0.896 | 28.60 | 31.69 | 0.902 |
| vllm_awq | awq_gemm_m1_k4096_n4096 | ✓ | 20.78 | 19.83 | 1.048 | 18.30 | 17.32 | 1.057 |
| vllm_awq | awq_gemm_m1_k4096_n14336 | ✓ | 57.72 | 55.39 | 1.042 | 47.98 | 46.06 | 1.042 |
| vllm_awq | awq_gemm_m1_k14336_n4096 | ✓ | 70.07 | 67.86 | 1.033 | 57.99 | 55.56 | 1.044 |
| vllm_awq | awq_gemm_m16_k4096_n4096 | ✓ | 27.22 | 27.12 | 1.004 | 24.86 | 23.24 | 1.070 |
| vllm_awq | awq_gemm_m16_k4096_n14336 | ✓ | 77.66 | 77.62 | 1.001 | 63.98 | 64.78 | 0.988 |
| vllm_awq | awq_gemm_m16_k14336_n4096 | ✓ | 82.26 | 79.52 | 1.034 | 66.36 | 65.86 | 1.008 |
| vllm_awq | awq_dequantize_k4096_n4096 | ✓ | 165.68 | 176.21 | 0.940 | 132.16 | 155.01 | 0.853 |
| vllm_awq | awq_dequantize_k4096_n14336 | ✓ | 782.68 | 807.29 | 0.970 | 651.61 | 652.67 | 0.998 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t1_kv8x128_bs16 | ✓ | 2.40 | 2.13 | 1.127 | 2.80 | 3.26 | 0.859 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t16_kv8x128_bs16 | ✓ | 2.47 | 2.24 | 1.103 | 2.70 | 3.20 | 0.843 |
| vllm_cache | reshape_and_cache_flash_f16_auto_t4096_kv8x128_bs16 | ✓ | 43.94 | 35.27 | 1.246 | 37.85 | 28.73 | 1.317 |
| vllm_cache | reshape_and_cache_flash_bf16_auto_t512_kv8x128_bs16 | ✓ | 6.10 | 5.00 | 1.220 | 6.11 | 4.96 | 1.231 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t16_kv8x128_bs16 | ✓ | 2.84 | 2.81 | 1.013 | 2.87 | 3.21 | 0.893 |
| vllm_cache | reshape_and_cache_flash_f16_fp8_t4096_kv8x128_bs16 | ✓ | 58.76 | 58.80 | 0.999 | 57.67 | 57.44 | 1.004 |
| vllm_cache | reshape_and_cache_flash_bf16_fp8_t512_kv8x128_bs16 | ✓ | 9.35 | 9.32 | 1.003 | 9.36 | 9.33 | 1.004 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t16_kv8x128_bs16 | ✓ | 3.51 | 3.24 | 1.085 | 3.55 | 3.28 | 1.084 |
| vllm_cache | reshape_and_cache_paged_f16_auto_t4096_kv8x128_bs16 | ✓ | 234.37 | 237.67 | 0.986 | 234.62 | 238.10 | 0.985 |
| vllm_gptq | gptq_gemm_m1_k4096_n4096 | ✓ | 9.61 | 10.14 | 0.948 | 9.64 | 10.05 | 0.959 |
| vllm_gptq | gptq_gemm_m1_k4096_n14336 | ✓ | 26.87 | 26.48 | 1.015 | 24.41 | 25.25 | 0.967 |
| vllm_gptq | gptq_gemm_m1_k14336_n4096 | ✓ | 25.51 | 25.99 | 0.982 | 24.30 | 24.84 | 0.978 |
| vllm_gptq | gptq_gemm_m16_k4096_n4096 | ✓ | 58.93 | 59.82 | 0.985 | 50.18 | 50.55 | 0.993 |
| vllm_gptq | gptq_gemm_m16_k4096_n14336 | ✓ | 193.62 | 197.71 | 0.979 | 162.39 | 164.51 | 0.987 |
| vllm_gptq | gptq_gemm_m16_k14336_n4096 | ✓ | 194.65 | 190.90 | 1.020 | 172.97 | 168.88 | 1.024 |
| vllm_gptq | gptq_gemm_m50_k4096_n4096 | ✓ | 188.81 | 187.09 | 1.009 | 153.28 | 171.25 | 0.895 |
| vllm_gptq | gptq_reconstruct_exllama_k4096_n14336 | ✓ | 629.76 | 629.39 | 1.001 | 629.42 | 628.42 | 1.002 |
| vllm_gptq | gptq_shuffle_k4096_n14336 | ✓ | 110.59 | 107.93 | 1.025 | 84.95 | 83.35 | 1.019 |
| vllm_moe | topk_softmax_bf16_e8k2_t16 | ✓ | 2.05 | 2.31 | 0.887 | 2.73 | 3.55 | 0.768 |
| vllm_moe | topk_softmax_bf16_e8k2_t512 | ✓ | 2.16 | 2.34 | 0.924 | 2.68 | 3.48 | 0.771 |
| vllm_moe | topk_softmax_bf16_e8k2_t4096 | ✓ | 2.29 | 2.35 | 0.976 | 2.67 | 3.48 | 0.769 |
| vllm_moe | topk_softmax_f32_e8k2_t4096 | ✓ | 2.34 | 2.69 | 0.871 | 2.66 | 3.51 | 0.757 |
| vllm_moe | topk_softmax_bf16_e64k8_norenorm_t512 | ✓ | 3.95 | 4.34 | 0.910 | 3.96 | 4.38 | 0.904 |
| vllm_moe | topk_softmax_bf16_e128k8_t16 | ✓ | 4.41 | 5.55 | 0.794 | 4.40 | 5.55 | 0.793 |
| vllm_moe | topk_softmax_bf16_e128k8_t4096 | ✓ | 12.11 | 14.35 | 0.844 | 11.24 | 13.13 | 0.856 |
| vllm_moe | moe_align_small_e8k2_t16_bs64 | ✓ | 3.43 | 3.33 | 1.029 | 3.78 | 4.25 | 0.888 |
| vllm_moe | moe_align_small_e64k8_t16_bs64 | ✓ | 9.77 | 9.53 | 1.025 | 9.77 | 9.57 | 1.021 |
| vllm_moe | moe_align_sort_e8k2_t512_bs64 | ✓ | 6.14 | 6.80 | 0.903 | 6.21 | 7.62 | 0.814 |
| vllm_moe | moe_align_sort_e8k2_t4096_bs64 | ✓ | 9.93 | 10.93 | 0.909 | 9.94 | 10.98 | 0.905 |
| vllm_moe | moe_align_sort_e64k8_t512_bs64 | ✓ | 7.56 | 8.21 | 0.921 | 7.58 | 8.24 | 0.920 |
| vllm_moe | moe_align_sort_e64k8_t4096_bs64 | ✓ | 22.23 | 23.35 | 0.952 | 22.26 | 23.39 | 0.952 |
| vllm_paged_attention | paged_attn_v1_f16_b1_l512 | ✓ | 14.21 | 17.87 | 0.795 | 14.22 | 17.93 | 0.793 |
| vllm_paged_attention | paged_attn_v1_f16_b16_l512 | ✓ | 67.02 | 57.88 | 1.158 | 55.52 | 48.87 | 1.136 |
| vllm_paged_attention | paged_attn_v2_f16_b1_l2048 | ✓ | 24.99 | 23.40 | 1.068 | 23.33 | 22.95 | 1.017 |
| vllm_paged_attention | paged_attn_v2_f16_b8_l2048 | ✓ | 265.65 | 273.26 | 0.972 | 263.17 | 271.20 | 0.970 |
| vllm_paged_attention | paged_attn_v1_f16_b8_l2048 | ✓ | 264.05 | 271.97 | 0.971 | 262.44 | 269.60 | 0.973 |
| vllm_paged_attention | paged_attn_v2_f16_b16_l4096 | ✓ | 1044.48 | 1068.85 | 0.977 | 1044.48 | 1071.29 | 0.975 |
| vllm_paged_attention | paged_attn_v2_f16_b16_mixed | ✓ | 392.81 | 397.95 | 0.987 | 387.28 | 395.90 | 0.978 |
| vllm_paged_attention | paged_attn_v2_bf16_b8_l2048 | ✓ | 280.43 | 269.74 | 1.040 | 274.88 | 264.37 | 1.040 |
| vllm_quant | fp8_static_per_tensor_f16_t16_h4096 | ✓ | 2.11 | 2.07 | 1.017 | 2.79 | 3.10 | 0.899 |
| vllm_quant | fp8_static_per_tensor_bf16_t4096_h4096 | ✓ | 68.64 | 67.89 | 1.011 | 68.23 | 67.41 | 1.012 |
| vllm_quant | fp8_dynamic_per_tensor_bf16_t512_h4096 | ✓ | 10.17 | 10.89 | 0.934 | 10.14 | 10.81 | 0.937 |
| vllm_quant | fp8_dynamic_per_token_f16_t1_h4096 | ✓ | 2.73 | 2.79 | 0.982 | 2.78 | 3.00 | 0.925 |
| vllm_quant | fp8_dynamic_per_token_bf16_t16_h4096 | ✓ | 2.80 | 2.93 | 0.955 | 2.83 | 3.04 | 0.931 |
| vllm_quant | fp8_dynamic_per_token_f16_t512_h4096 | ✓ | 7.47 | 8.18 | 0.913 | 6.88 | 7.62 | 0.903 |
| vllm_quant | fp8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 74.24 | 86.53 | 0.858 | 67.04 | 69.16 | 0.969 |
| vllm_quant | int8_static_bf16_t512_h4096 | ✓ | 6.50 | 6.38 | 1.018 | 6.47 | 6.33 | 1.022 |
| vllm_quant | int8_dynamic_per_token_f16_t16_h4096 | ✓ | 2.38 | 2.50 | 0.953 | 2.71 | 3.02 | 0.898 |
| vllm_quant | int8_dynamic_per_token_bf16_t4096_h4096 | ✓ | 66.63 | 69.14 | 0.964 | 65.77 | 65.67 | 1.002 |
| vllm_rmsnorm | rms_norm_f16_t1_h4096 | ✓ | 2.45 | 2.45 | 0.998 | 2.71 | 3.07 | 0.883 |
| vllm_rmsnorm | rms_norm_f16_t16_h4096 | ✓ | 2.57 | 2.56 | 1.002 | 2.68 | 2.98 | 0.902 |
| vllm_rmsnorm | rms_norm_f16_t512_h4096 | ✓ | 7.63 | 7.75 | 0.985 | 7.32 | 7.30 | 1.002 |
| vllm_rmsnorm | rms_norm_f16_t4096_h4096 | ✓ | 264.78 | 265.80 | 0.996 | 265.07 | 265.80 | 0.997 |
| vllm_rmsnorm | rms_norm_bf16_t1_h4096 | ✓ | 2.45 | 2.56 | 0.958 | 2.71 | 3.00 | 0.904 |
| vllm_rmsnorm | rms_norm_bf16_t512_h4096 | ✓ | 7.53 | 7.91 | 0.952 | 7.31 | 7.35 | 0.994 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t1_h4096 | ✓ | 2.74 | 2.86 | 0.960 | 2.73 | 2.94 | 0.927 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t16_h4096 | ✓ | 2.76 | 2.88 | 0.959 | 2.81 | 2.96 | 0.947 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t512_h4096 | ✓ | 11.34 | 11.05 | 1.026 | 10.61 | 10.45 | 1.014 |
| vllm_rmsnorm | fused_add_rms_norm_f16_t4096_h4096 | ✓ | 570.37 | 571.74 | 0.998 | 570.37 | 572.39 | 0.996 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t16_h4096 | ✓ | 2.74 | 2.88 | 0.954 | 2.84 | 3.00 | 0.945 |
| vllm_rmsnorm | fused_add_rms_norm_bf16_t4096_h4096 | ✓ | 570.71 | 570.64 | 1.000 | 571.05 | 570.31 | 1.001 |
| vllm_rmsnorm | qk_norm_bf16_t16_h32x128 | ✓ | 2.74 | 2.71 | 1.011 | 2.80 | 3.05 | 0.919 |
| vllm_rmsnorm | qk_norm_bf16_t2048_h32x128 | ✓ | 65.68 | 71.30 | 0.921 | 54.92 | 59.94 | 0.916 |
| vllm_rotary | rope_neox_f16_t1_q32kv8_d128 | ✓ | 3.04 | 2.88 | 1.053 | 3.04 | 3.22 | 0.943 |
| vllm_rotary | rope_neox_f16_t16_q32kv8_d128 | ✓ | 3.09 | 2.95 | 1.047 | 3.11 | 3.13 | 0.995 |
| vllm_rotary | rope_neox_f16_t512_q32kv8_d128 | ✓ | 12.80 | 11.12 | 1.151 | 11.77 | 10.41 | 1.131 |
| vllm_rotary | rope_neox_f16_t4096_q32kv8_d128 | ✓ | 161.11 | 158.80 | 1.015 | 157.18 | 155.90 | 1.008 |
| vllm_rotary | rope_neox_bf16_t16_q32kv8_d128 | ✓ | 3.11 | 3.02 | 1.030 | 3.38 | 3.27 | 1.036 |
| vllm_rotary | rope_neox_bf16_t4096_q32kv8_d128 | ✓ | 159.91 | 158.55 | 1.009 | 156.76 | 155.40 | 1.009 |
| vllm_rotary | rope_gptj_f16_t16_q32kv8_d128 | ✓ | 3.10 | 3.03 | 1.024 | 3.28 | 3.26 | 1.006 |
| vllm_rotary | rope_gptj_bf16_t4096_q32kv8_d128 | ✓ | 151.24 | 149.09 | 1.014 | 145.17 | 145.17 | 1.000 |
