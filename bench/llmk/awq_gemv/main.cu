// llm-awq decode GEMV (awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu,
// gemv_kernel<NPerBlock=2, Batch, BlockSize=256, GroupSize=128, half>): the
// kernel WQLinear.forward (awq/quantize/qmodule.py, not in the sparse clone)
// uses through gemv_forward_cuda_new when fewer than 8 input rows are given.
// Launch mirrors the stripped wrapper gemv_forward_cuda_new
// (gemv_cuda.cu:245-338): grid n / N_PER_BLOCK / K_INTERLEAVE = n / 8 blocks
// of 256 threads, Batch = m (1..7), group size 128 only.
//
// Packing (qmodule.py pack_intweight(q, interleave=4, kstride=64) and
// WQLinear.from_linear; derived and cross-checked against the kernel's
// indexing, gemv_cuda.cu:113-175, and dequantize_s4_to_fp16x2,
// quantization_new/dequantize.cuh:19-80):
//   q [N, K] in 0..15 (unsigned, zero point folded into scaled_zeros)
//   1) inside each 32-wide k block, position 8g+4c+u holds k = 8u+2g+c
//      (reshape(4,4,2).transpose -> [0,1,8,9,16,17,24,25,...], then
//      [0..7] -> [0,2,4,6,1,3,5,7])
//   2) rows interleaved by 4 with kstride 64: packed row p = n / 4, nibble
//      stream index (k/64)*256 + (n%4)*64 + (permuted position % 64)
//   3) 4 nibbles per int16, low nibble first -> qweight int16 [N/4, K]
//   scales        [K/G, N] fp16 (transposed)
//   scaled_zeros  [K/G, N] fp16 = -(scale * zero) (fp32 product, fp16 result)
//   w = q * scale + scaled_zero
// Reference: double GEMV with the dequantized weights.
#include <type_traits>

#include "common/llmk.cuh"
#include "llm-awq/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu"

struct GemvWeight {
  int K, N, G;
  std::vector<uint8_t> q;          // [N, K]
  std::vector<float> s, sz;        // [K/G, N], fp16-exact
  uint32_t *dq = nullptr;
  half *ds = nullptr, *dz = nullptr;
  GemvWeight(int k, int n, int g) : K(k), N(n), G(g) {
    q.resize((size_t)N * K);
    llmk::Rng r(91 + K + 7 * N);
    for (auto &x : q) x = r.next() % 16;
    const size_t ng = (size_t)K / G * N;
    s = llmk::round_half(llmk::rand_vec(ng, 93 + K + N, 0.001f, 0.003f));
    sz.resize(ng);
    for (size_t i = 0; i < ng; ++i) {
      int zero = r.next() % 16;
      sz[i] = __half2float(__float2half(-(s[i] * (float)zero)));
    }
    // pack_intweight -> int16 [N/4, K] == uint32 [N/4, K/2]
    std::vector<uint32_t> packed((size_t)N / 4 * K / 2, 0u);
    for (int n2 = 0; n2 < N; ++n2) {
      const int p = n2 / 4, rr = n2 % 4;
      for (int pos = 0; pos < K; ++pos) {  // position in the step-1 permuted row
        const int b32 = pos / 32, j = pos % 32;
        const int g = j / 8, c = (j / 4) % 2, u = j % 4;
        const int kk = b32 * 32 + 8 * u + 2 * g + c;
        const size_t L = (size_t)(pos / 64) * 256 + rr * 64 + pos % 64;
        packed[(size_t)p * K / 2 + L / 8] |= (uint32_t)q[(size_t)n2 * K + kk] << (4 * (L % 8));
      }
    }
    dq = llmk::to_device(packed);
    ds = llmk::to_device(llmk::to_half(s));
    dz = llmk::to_device(llmk::to_half(sz));
  }
  ~GemvWeight() {
    cudaFree(dq);
    cudaFree(ds);
    cudaFree(dz);
  }
};

template <int Batch>
static void launch_gemv(const half *in, const GemvWeight &W, half *out) {
  static constexpr int N_PER_BLOCK = 2;
  static constexpr int K_INTERLEAVE = 4;
  static constexpr int BLOCK_SIZE = 256;
  dim3 num_blocks(W.N / N_PER_BLOCK / K_INTERLEAVE);
  dim3 num_threads(BLOCK_SIZE);
  gemv_kernel<N_PER_BLOCK, Batch, BLOCK_SIZE, 128><<<num_blocks, num_threads>>>(in, W.dq, W.ds, W.dz, out, W.K,
                                                                               W.N);
}

template <int Batch>
static void run(int K, int N) {
  GemvWeight W(K, N, 128);
  auto A = llmk::round_half(llmk::rand_vec((size_t)Batch * K, 97 + Batch + K + N));
  half *dA = llmk::to_device(llmk::to_half(A));
  half *dOut = llmk::dev_alloc<half>((size_t)Batch * N);
  auto launch = [&] { launch_gemv<Batch>(dA, W, dOut); };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = llmk::from_half(llmk::to_host(dOut, (size_t)Batch * N));
  std::vector<double> acc((size_t)Batch * N, 0.0);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      size_t gi = (size_t)(k / 128) * N + n;
      double w = (double)W.q[(size_t)n * K + k] * (double)W.s[gi] + (double)W.sz[gi];
      for (int b = 0; b < Batch; ++b) acc[(size_t)b * N + n] += A[(size_t)b * K + k] * w;
    }
  std::vector<float> ref(acc.begin(), acc.end());
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "awq_gemv_m%d_k%d_n%d", Batch, K, N);
  // per-thread partial sums are accumulated in fp16 (__hfma2), then fp32
  llmk::report(label, us, llmk::compare(got, ref, 2e-2, 1e-2));
  cudaFree(dA);
  cudaFree(dOut);
}

int main() {
  run<1>(4096, 4096);
  run<1>(4096, 14336);
  run<1>(14336, 4096);
  run<4>(4096, 4096);
  run<4>(4096, 14336);
  run<4>(14336, 4096);
  return llmk::finish();
}
