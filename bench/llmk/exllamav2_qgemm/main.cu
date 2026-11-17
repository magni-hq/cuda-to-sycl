// exllamav2 GPTQ 4-bit GEMM (turboderp-org/exllamav2@7dc12af,
// exllamav2/exllamav2_ext/cuda/q_gemm_kernel_gptq.cuh): gemm_half_q_half_gptq_kernel,
// fp16 activations, 4-bit GPTQ weights (no act-order, group size 128), M = 1 / 16,
// K = 4096, N = 4096 / 14336 (Llama-3-8B projections).
//
// Weights are generated in the GPTQ checkpoint format (qweight [K/8, N] int32 with
// row k = 8i + j in bits 4j..4j+3, qzeros [groups, N/8] holding zero - 1, scales
// [groups, N] fp16) and prepared exactly as QMatrix does for a GPTQ matrix
// (q_matrix.cu:99-105 groupsize, :161-166 rows_4 = height, no g_idx -> no perm,
// :189-195 shuffle_kernel): the shuffle runs on the device with upstream's
// shuffle_4bit_8 (quant/qdq_4.cuh:13-31), in the loop of shuffle_kernel
// (q_matrix.cu:21-44) restricted to the 4-bit rows that a GPTQ matrix has.
//
// Launch: gemm_half_q_half_cuda (q_gemm.cu:201-312) takes the quantized-kernel
// branch for size_m <= MAX_Q_GEMM_ROWS (32); gemm_half_q_half_cuda_part's GPTQ
// branch (q_gemm.cu:157-198) uses block (128), grid (DIVIDE(N, 512),
// DIVIDE(M, GPTQ_BLOCK_M_SIZE_MAX), DIVIDE(K, 128)) and the kernel picked for
// max_m = GPTQ_BLOCK_M_SIZE_MAX = 4 without r_weights (comp_units/unit_gptq_1.cu:10),
// with clear = true as q_mlp.cu / q_attn.cu call it.
#include "common/llmk.cuh"
#include "exllamav2/exllamav2/exllamav2_ext/cuda/q_gemm_kernel_gptq.cuh"

#define DIVIDE(x, size) (((x) + (size) - 1) / (size))  // util.cuh:10

// shuffle_kernel (q_matrix.cu:21-44) for a GPTQ matrix: rows_8..rows_5 = 0, rows_4 = height
__global__ void gptq_shuffle_kernel(uint32_t *__restrict__ b_q_weight, const int size_k, const int size_n,
                                    const int rows_4) {
  int n = blockIdx.x * 32 + threadIdx.x;  // THREADS_X = 32
  if (n >= size_n) return;
  int k = 0;
  uint32_t *b_ptr = b_q_weight + n;
  while (k < rows_4) {
    shuffle_4bit_8(b_ptr, size_n);
    b_ptr += 1 * size_n;
    k += 8;
  }
}

static void run(int M, int N, int K) {
  const int groupsize_req = 128, groups = K / groupsize_req;
  llmk::Rng r(9000 + M * 31 + N);
  // GPTQ tensors
  std::vector<int> q((size_t)K * N), zero_stored((size_t)groups * N);
  for (auto &v : q) v = (int)(r.next() & 15);
  for (auto &v : zero_stored) v = (int)(r.next() & 15);  // effective zero = stored + 1 (GPTQ v1)
  std::vector<float> scale((size_t)groups * N);
  for (auto &s : scale) s = __half2float(__float2half(r.uniform(0.004f, 0.02f)));
  std::vector<uint32_t> qweight((size_t)K / 8 * N, 0), qzeros((size_t)groups * N / 8, 0);
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) qweight[(size_t)(k / 8) * N + n] |= (uint32_t)q[(size_t)k * N + n] << (4 * (k % 8));
  for (int g = 0; g < groups; ++g)
    for (int n = 0; n < N; ++n)
      qzeros[(size_t)g * N / 8 + n / 8] |= (uint32_t)zero_stored[(size_t)g * N + n] << (4 * (n % 8));
  auto a = llmk::round_half(llmk::rand_vec((size_t)M * K, 9100 + M + N));

  // reference: c = a @ W,  W[k][n] = scale[g][n] * (q[k][n] - (zero_stored[g][n] + 1))
  std::vector<float> W((size_t)K * N), ref((size_t)M * N);
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) {
      size_t gi = (size_t)(k / groupsize_req) * N + n;
      W[(size_t)k * N + n] = scale[gi] * (float)(q[(size_t)k * N + n] - (zero_stored[gi] + 1));
    }
  double ss = 0;
  for (int m = 0; m < M; ++m) {
    std::vector<double> acc(N, 0.0);
    for (int k = 0; k < K; ++k) {
      double av = a[(size_t)m * K + k];
      const float *w = &W[(size_t)k * N];
      for (int n = 0; n < N; ++n) acc[n] += av * w[n];
    }
    for (int n = 0; n < N; ++n) {
      ref[(size_t)m * N + n] = (float)acc[n];
      ss += acc[n] * acc[n];
    }
  }
  const double rms = std::sqrt(ss / ref.size());

  half *da = llmk::to_device(llmk::to_half(a)), *dscales = llmk::to_device(llmk::to_half(scale));
  uint32_t *dqw = llmk::to_device(qweight), *dqz = llmk::to_device(qzeros);
  half *dc = llmk::dev_alloc<half>((size_t)M * N);

  // QMatrix(...) for GPTQ (q_matrix.cu:99-105, 161-166, 189-195)
  int gptq_groupsize = 1;
  while (gptq_groupsize * groups < K) gptq_groupsize *= 2;
  const int rows_4 = K;
  gptq_shuffle_kernel<<<DIVIDE(N, 32), 32>>>(dqw, K, N, rows_4);
  LLMK_CHECK(cudaDeviceSynchronize());

  dim3 blockDim, gridDim;
  blockDim.x = GPTQ_BLOCK_KN_SIZE;
  blockDim.y = 1;
  blockDim.z = 1;
  gridDim.x = DIVIDE(N, GPTQ_BLOCK_KN_SIZE * 4);
  gridDim.y = DIVIDE(M, GPTQ_BLOCK_M_SIZE_MAX);
  gridDim.z = DIVIDE(K, GPTQ_BLOCK_KN_SIZE);
  auto launch = [&] {
    gemm_half_q_half_gptq_kernel<GPTQ_BLOCK_M_SIZE_MAX, false, false><<<gridDim, blockDim, 0, 0>>>(
        da, dqw, dqz, dscales, dc, M, N, K, groups, gptq_groupsize, nullptr, rows_4, true, nullptr, 0);
  };
  // stale output (1.0) so the in-kernel clear is exercised
  std::vector<half> ones((size_t)M * N, __float2half(1.0f));
  LLMK_CHECK(cudaMemcpy(dc, ones.data(), ones.size() * sizeof(half), cudaMemcpyHostToDevice));
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = llmk::from_half(llmk::to_host(dc, (size_t)M * N));
  // fp16 accumulation (hfma2 per 128-k block, half2 atomicAdd across 32 k blocks):
  // tolerance scaled to the output RMS
  auto c = llmk::compare(got, ref, 0.025 * rms, 1e-2);
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "gptq_q4_gemm_g128_m%d_n%d_k%d", M, N, K);
  llmk::report(label, us, c);
  cudaFree(da);
  cudaFree(dscales);
  cudaFree(dqw);
  cudaFree(dqz);
  cudaFree(dc);
}

int main() {
  for (int M : {1, 16})
    for (int N : {4096, 14336}) run(M, N, 4096);
  return llmk::finish();
}
