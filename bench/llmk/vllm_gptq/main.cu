// vLLM GPTQ (exllama-style) kernels, csrc/quantization/gptq/q_gemm.cu, 4-bit,
// use_exllama = true, GPTQ v1 zero format (use_v2_format = false), desc_act =
// false (no g_idx), group size 128.
//
// Entry point: the raw-pointer host function vllm::gptq::gemm_half_q_half_cuda
// (q_gemm.cu:1328-1379) is called unchanged; only the torch::stable wrapper
// gptq_gemm() (q_gemm.cu:1455-1486) is cut.  For size_m <= MAX_Q_GEMM_ROWS
// (50) it launches gemm_half_q_half_gptq_4bit_kernel<true, m_count> in chunks of
// BLOCK_M_SIZE_MAX = 8 rows plus a remainder chunk (gemm_half_q_half_cuda_part,
// q_gemm.cu:637-657: block 128, grid (ceil(N/512), ceil(M/m_count), ceil(K/128)));
// larger M reconstructs + cuBLAS, so prefill is benchmarked as the upstream
// reconstruct_exllama() alone (q_gemm.cu:983-1006).  The output is accumulated
// with half2 atomics, so C is zeroed before every call as gptq_gemm() does
// (new_zeros, q_gemm.cu:1470).  get_current_cuda_stream() comes from the dropped
// torch_utils.h; with no torch stream set it is the default stream (0).
//
// Packing (GPTQ / AutoGPTQ v1 checkpoint format + vLLM's load-time shuffle):
//   qweight [K/8, N] uint32: nibble i of word (k/8, n) = q[k][n], k % 8 = i;
//     then gptq_shuffle -> shuffle_4bit_8 (qdq_4.cuh:16-29) per word: new nibble
//     j (j < 4) = old nibble 2j, new nibble 4+j = old nibble 2j+1
//   qzeros  [K/128, N/8] uint32: nibble n % 8 = z - 1 (v1 stores zero - 1,
//     kernels add zero_offset = 1, q_gemm.cu:139)
//   scales  [K/128, N] fp16;  w = (q - z) * s
// The CPU shuffle is also checked bit-exactly against the upstream
// shuffle_exllama_weight() kernel (q_gemm.cu:1433-1450).
#include <cublas_v2.h>

#include "common/llmk.cuh"

// torch_utils.h (dropped binding header) helper used by the host launchers
inline cudaStream_t get_current_cuda_stream(int32_t device_index = -1) {
  (void)device_index;
  return 0;
}

#include "vllm/csrc/quantization/gptq/q_gemm.cu"

struct GptqWeight {
  int K, N, G, groups;
  std::vector<uint8_t> q, z;  // q [K, N] 0..15, z [groups, N] 1..15
  std::vector<float> s;       // [groups, N]
  std::vector<uint32_t> qw_plain, qw_shuf, qz;
  uint32_t *dq = nullptr, *dz = nullptr;
  half *ds = nullptr;
  GptqWeight(int k, int n, int g) : K(k), N(n), G(g), groups(k / g) {
    q.resize((size_t)K * N);
    z.resize((size_t)groups * N);
    llmk::Rng r(61 + K + 5 * N);
    for (auto &x : q) x = r.next() % 16;
    for (auto &x : z) x = 1 + r.next() % 15;
    s = llmk::round_half(llmk::rand_vec((size_t)groups * N, 71 + K + N, 0.001f, 0.003f));
    qw_plain.assign((size_t)K / 8 * N, 0u);
    for (int kk = 0; kk < K; ++kk)
      for (int nn = 0; nn < N; ++nn) qw_plain[(size_t)(kk / 8) * N + nn] |= (uint32_t)q[(size_t)kk * N + nn] << (4 * (kk % 8));
    qw_shuf.resize(qw_plain.size());
    for (size_t i = 0; i < qw_plain.size(); ++i) {  // shuffle_4bit_8
      uint32_t a = qw_plain[i], b = 0;
      for (int j = 0; j < 4; ++j) {
        b |= ((a >> (8 * j)) & 0xf) << (4 * j);
        b |= ((a >> (8 * j + 4)) & 0xf) << (4 * j + 16);
      }
      qw_shuf[i] = b;
    }
    qz.assign((size_t)groups * N / 8, 0u);
    for (int g2 = 0; g2 < groups; ++g2)
      for (int nn = 0; nn < N; ++nn)
        qz[(size_t)g2 * N / 8 + nn / 8] |= (uint32_t)(z[(size_t)g2 * N + nn] - 1) << (4 * (nn % 8));
    dq = llmk::to_device(qw_shuf);
    dz = llmk::to_device(qz);
    ds = llmk::to_device(llmk::to_half(s));
  }
  ~GptqWeight() {
    cudaFree(dq);
    cudaFree(dz);
    cudaFree(ds);
  }
  double w(int k, int n) const {
    size_t g = (size_t)(k / G) * N + n;
    return ((int)q[(size_t)k * N + n] - (int)z[g]) * (double)s[g];
  }
};

static std::vector<float> ref_gemm(const std::vector<float> &A, int M, const GptqWeight &W) {
  std::vector<double> acc((size_t)M * W.N, 0.0), wr(W.N);
  for (int k = 0; k < W.K; ++k) {
    for (int n = 0; n < W.N; ++n) wr[n] = W.w(k, n);
    for (int m = 0; m < M; ++m) {
      double a = A[(size_t)m * W.K + k];
      double *o = &acc[(size_t)m * W.N];
      for (int n = 0; n < W.N; ++n) o[n] += a * wr[n];
    }
  }
  return std::vector<float>(acc.begin(), acc.end());
}

static cublasHandle_t g_blas;

static void run_gemm(int M, int K, int N) {
  GptqWeight W(K, N, 128);
  auto A = llmk::round_half(llmk::rand_vec((size_t)M * K, 81 + M + K + N));
  half *dA = llmk::to_device(llmk::to_half(A));
  half *dC = llmk::dev_alloc<half>((size_t)M * N);
  half *dtmp = llmk::dev_alloc<half>((size_t)K * N);  // temp_dq (unused below MAX_Q_GEMM_ROWS)
  auto launch = [&] {
    LLMK_CHECK(cudaMemsetAsync(dC, 0, (size_t)M * N * sizeof(half), 0));
    vllm::gptq::gemm_half_q_half_cuda(g_blas, dA, W.dq, W.dz, W.ds, dC, dtmp, M, N, K, W.groups,
                                      /*use_exllama=*/true, /*use_v2_format=*/false, /*bit=*/4);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = llmk::from_half(llmk::to_host(dC, (size_t)M * N));
  auto ref = ref_gemm(A, M, W);
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "gptq_gemm_m%d_k%d_n%d", M, K, N);
  // fp16 half2 atomics accumulate K/128 per-block partials: atol 3e-2
  llmk::report(label, us, llmk::compare(got, ref, 3e-2, 1e-2));
  cudaFree(dA);
  cudaFree(dC);
  cudaFree(dtmp);
}

static void merge(llmk::Cmp &a, const llmk::Cmp &b, size_t off) {
  a.max_abs = std::max(a.max_abs, b.max_abs);
  a.nan = a.nan || b.nan;
  a.n += b.n;
  if (b.worst > a.worst) {
    a.worst = b.worst;
    a.bad_at = b.bad_at + off;
  }
}

static void run_reconstruct(int K, int N) {
  GptqWeight W(K, N, 128);
  half *dOut = llmk::dev_alloc<half>((size_t)K * N);
  auto launch = [&] {
    vllm::gptq::reconstruct_exllama(W.dq, W.dz, W.ds, dOut, K, N, W.groups, false, 4);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto h = llmk::to_host(dOut, (size_t)K * N);
  llmk::Cmp c;
  const int chunk = 256;
  for (int r0 = 0; r0 < K; r0 += chunk) {
    std::vector<float> got((size_t)chunk * N), ref((size_t)chunk * N);
    for (int r = 0; r < chunk; ++r)
      for (int n = 0; n < N; ++n) {
        got[(size_t)r * N + n] = __half2float(h[(size_t)(r0 + r) * N + n]);
        ref[(size_t)r * N + n] = (float)W.w(r0 + r, n);
      }
    merge(c, llmk::compare(got, ref, 1e-5, 1e-3), (size_t)r0 * N);
  }
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "gptq_reconstruct_exllama_k%d_n%d", K, N);
  llmk::report(label, us, c);
  cudaFree(dOut);
}

// gptq_shuffle on the plain checkpoint layout must give the CPU-shuffled words
static void run_shuffle(int K, int N) {
  GptqWeight W(K, N, 128);
  uint32_t *d = llmk::to_device(W.qw_plain);
  vllm::gptq::shuffle_exllama_weight(d, K, N, 4);
  LLMK_CHECK(cudaDeviceSynchronize());
  auto h = llmk::to_host(d, W.qw_plain.size());
  llmk::Cmp c;
  c.n = h.size();
  for (size_t i = 0; i < h.size(); ++i)
    if (h[i] != W.qw_shuf[i]) {
      c.worst = 1e30;
      c.max_abs = 1;
      c.bad_at = i;
      break;
    }
  // in place: repeated shuffles only permute nibbles, the timing is unaffected
  double us = llmk::time_us([&] { vllm::gptq::shuffle_exllama_weight(d, K, N, 4); });
  char label[96];
  std::snprintf(label, sizeof label, "gptq_shuffle_k%d_n%d", K, N);
  llmk::report(label, us, c);
  cudaFree(d);
}

int main() {
  if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) {
    std::printf("LLMK_ERROR cublasCreate failed\n");
    return 2;
  }
  // decode / small batch: exllama kernel path (M <= MAX_Q_GEMM_ROWS = 50)
  for (int m : {1, 16}) {
    run_gemm(m, 4096, 4096);
    run_gemm(m, 4096, 14336);
    run_gemm(m, 14336, 4096);
  }
  run_gemm(50, 4096, 4096);  // 6 chunks of 8 rows + a 2-row remainder launch
  // prefill path (M > 50): fp16 weight reconstruction that precedes cuBLAS
  run_reconstruct(4096, 14336);
  run_shuffle(4096, 14336);
  cublasDestroy(g_blas);
  return llmk::finish();
}
