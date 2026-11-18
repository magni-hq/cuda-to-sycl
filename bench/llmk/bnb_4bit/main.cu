// bitsandbytes 4-bit NF4 kernels (bitsandbytes@a616886, csrc/kernels.cu), fp16 / bf16:
//  - kQuantizeBlockwiseSmall<T, 64, NF4>   (blocksize 64, the QLoRA / Linear4bit default)
//  - kDequantizeBlockwise<T, 512, 64, 8, NF4>
//  - kgemm_4bit_inference_naive<T, 128, 16> (the M=1 inference GEMV of Linear4bit)
// kernels.cu is used up to its explicit-instantiation block (cut at line 1585);
// the launches reproduce the plain-C host functions of csrc/ops.cu, which is not
// compiled here because it also carries the cuBLAS / cuBLASLt wrappers:
//   quantizeBlockwise<T, 0, NF4>   ops.cu:42-81  (blocksize 64, DATA_TYPE > 0 branch, :63-68)
//   dequantizeBlockwise<T, NF4>    ops.cu:83-100
//   gemm_4bit_inference_naive<T,16> ops.cu:523-540
// with the arguments of csrc/pythonInterface.cpp:135-137, 182-185, 39-51 (code =
// nullptr, rand = nullptr, rand_offset = 0).  gemv arguments follow
// bitsandbytes/backends/cuda/ops.py (_gemv_4bit_impl, not in the sparse clone):
// m = out_features, n = 1, k = in_features, lda = m, ldb = (k + 1) / 2, ldc = m.
#include "common/llmk.cuh"
#include "bitsandbytes/csrc/kernels.cu"

// the NF4 code (bitsandbytes.functional.get_4bit_type("nf4")), same values as
// nf4_dequantization_lut in kernels.cu:26-43
static const float kNF4[16] = {-1.0f,
                               -0.6961928009986877f,
                               -0.5250730514526367f,
                               -0.39491748809814453f,
                               -0.28444138169288635f,
                               -0.18477343022823334f,
                               -0.09105003625154495f,
                               0.0f,
                               0.07958029955625534f,
                               0.16093020141124725f,
                               0.24611230194568634f,
                               0.33791524171829224f,
                               0.44070982933044434f,
                               0.5626170039176941f,
                               0.7229568362236023f,
                               1.0f};

template <class T>
T f2t(float x);
template <>
half f2t<half>(float x) {
  return __float2half(x);
}
template <>
__nv_bfloat16 f2t<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}
static float t2f(half x) { return __half2float(x); }
static float t2f(__nv_bfloat16 x) { return __bfloat162float(x); }
template <class T>
static float rnd(float x) {
  return t2f(f2t<T>(x));
}
template <class T>
static std::vector<T> conv(const std::vector<float> &v) {
  std::vector<T> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = f2t<T>(v[i]);
  return o;
}
template <class T>
static std::vector<float> back(const std::vector<T> &v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = t2f(v[i]);
  return o;
}

static const int kBlock = 64;

// random NF4 weight: packed codes (element 2j in the high nibble, as kQuantizeBlockwiseSmall
// writes them) and one fp32 absmax per 64 elements
static void rand_nf4(size_t n, uint64_t seed, std::vector<unsigned char> &packed, std::vector<float> &absmax) {
  llmk::Rng r(seed);
  packed.resize(n / 2);
  for (auto &b : packed) b = (unsigned char)(r.next() & 0xFF);
  absmax.resize(n / kBlock);
  for (auto &a : absmax) a = r.uniform(0.02f, 0.08f);
}

template <class T>
static void run_quantize(const char *tname, int rows, int cols) {
  const int n = rows * cols;
  auto w = llmk::rand_vec(n, 400 + rows);
  for (int i = 0; i < n; ++i) w[i] = rnd<T>(w[i] * (0.25f + (i / kBlock) % 7));  // varied block scales
  const int nb = n / kBlock;
  std::vector<float> ref_absmax(nb);
  for (int b = 0; b < nb; ++b) {
    float m = 0;
    for (int i = 0; i < kBlock; ++i) m = std::max(m, std::fabs(w[(size_t)b * kBlock + i]));
    ref_absmax[b] = m;
  }
  T *dA = llmk::to_device(conv<T>(w));
  float *dabs = llmk::dev_alloc<float>(nb);
  unsigned char *dout = llmk::dev_alloc<unsigned char>(n / 2);

  auto launch = [&] {
    // quantizeBlockwise<T, 0, NF4>(nullptr, A, absmax, out, nullptr, 0, 64, n), ops.cu:46-47, 63-68
    int num_blocks = n / kBlock;
    num_blocks = n % kBlock == 0 ? num_blocks : num_blocks + 1;
    const int ws = 32;  // bnb_host_warp_size() on CUDA (ops.cu:36)
    const int num_qb = ws / (64 / 2);
    int grid = (num_blocks + num_qb - 1) / num_qb;
    kQuantizeBlockwiseSmall<T, 64, NF4><<<grid, ws>>>(nullptr, dA, dabs, dout, nullptr, 0, n);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(llmk::to_host(dabs, nb), ref_absmax, 1e-12, 1e-7);
  // codes: nearest NF4 value of x * (1 / absmax) (the decision tree of dQuantizeNF4 splits at the
  // midpoints); a different code is accepted only for an exact tie (within 1e-6)
  auto q = llmk::to_host(dout, n / 2);
  llmk::Cmp cq;
  cq.n = n;
  for (int i = 0; i < n; ++i) {
    float x = w[i] * (1.0f / ref_absmax[i / kBlock]);
    int best = 0;
    for (int k = 1; k < 16; ++k)
      if (std::fabs(x - kNF4[k]) < std::fabs(x - kNF4[best])) best = k;
    int got = (i % 2 == 0) ? (q[i / 2] >> 4) : (q[i / 2] & 0x0F);
    double d = std::fabs(std::fabs(x - kNF4[got]) - std::fabs(x - kNF4[best]));
    double score = got == best ? 0 : (d < 1e-6 ? 0 : 1e6);
    cq.max_abs = std::max(cq.max_abs, (double)std::fabs(kNF4[got] - kNF4[best]));
    if (score > cq.worst) {
      cq.worst = score;
      cq.bad_at = i;
    }
  }
  if (cq.worst > c.worst) c = cq;
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "nf4_quantize_bs64_%s_%dx%d", tname, rows, cols);
  llmk::report(label, us, c);
  cudaFree(dA);
  cudaFree(dabs);
  cudaFree(dout);
}

template <class T>
static void run_dequantize(const char *tname, int rows, int cols) {
  const int n = rows * cols;
  std::vector<unsigned char> packed;
  std::vector<float> absmax;
  rand_nf4(n, 500 + rows, packed, absmax);
  std::vector<float> ref(n);
  for (int i = 0; i < n; ++i) {
    int code = (i % 2 == 0) ? (packed[i / 2] >> 4) : (packed[i / 2] & 0x0F);
    ref[i] = rnd<T>(kNF4[code] * absmax[i / kBlock]);
  }
  unsigned char *dq = llmk::to_device(packed);
  float *dabs = llmk::to_device(absmax);
  T *dout = llmk::dev_alloc<T>(n);
  auto launch = [&] {
    // dequantizeBlockwise<T, NF4>(nullptr, A, absmax, out, 64, n, stream), ops.cu:87-94
    constexpr int tile_size = 1024;  // DATA_TYPE > 0
    int grid_blocks = ((int64_t)n + tile_size - 1) / tile_size;
    kDequantizeBlockwise<T, 512, 64, 8, NF4><<<grid_blocks, 64, 0, 0>>>(nullptr, dq, dabs, dout, kBlock / 2, n);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(back(llmk::to_host(dout, n)), ref, 1e-7, 1e-6);  // same fp32 product, same rounding
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "nf4_dequantize_bs64_%s_%dx%d", tname, rows, cols);
  llmk::report(label, us, c);
  cudaFree(dq);
  cudaFree(dabs);
  cudaFree(dout);
}

// out[1, N] = A[1, K] @ dequant(B[N, K])^T
template <class T>
static void run_gemv(const char *tname, int N, int K, double atol, double rtol) {
  std::vector<unsigned char> packed;
  std::vector<float> absmax;
  rand_nf4((size_t)N * K, 600 + N, packed, absmax);
  auto a = llmk::rand_vec(K, 601 + N);
  for (auto &x : a) x = rnd<T>(x);
  // kernel arithmetic (sm_80+ path, BNB_BF16_AVAILABLE): quant_map and absmax held as T,
  // B = T(map * absmax), product T(A * B) accumulated in fp32
  std::vector<float> ref(N);
  for (int r = 0; r < N; ++r) {
    double acc = 0;
    for (int k = 0; k < K; ++k) {
      size_t i = (size_t)r * K + k;
      int code = (i % 2 == 0) ? (packed[i / 2] >> 4) : (packed[i / 2] & 0x0F);
      float b = rnd<T>(rnd<T>(kNF4[code]) * rnd<T>(absmax[i / kBlock]));
      acc += rnd<T>(a[k] * b);
    }
    ref[r] = rnd<T>((float)acc);
  }
  T *dA = llmk::to_device(conv<T>(a)), *dout = llmk::dev_alloc<T>(N);
  unsigned char *dB = llmk::to_device(packed);
  float *dabs = llmk::to_device(absmax), *dcode = llmk::to_device(std::vector<float>(kNF4, kNF4 + 16));
  const int m = N, n = 1, k = K, lda = m, ldb = (K + 1) / 2, ldc = m;
  auto launch = [&] {
    // gemm_4bit_inference_naive<T, 16>, ops.cu:528-537
    int num_blocks = (m + 3) / 4;
    kgemm_4bit_inference_naive<T, 128, 16>
        <<<num_blocks, 128, 0, 0>>>(m, n, k, dA, dB, dabs, dcode, dout, lda, ldb, ldc, kBlock);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(back(llmk::to_host(dout, N)), ref, atol, rtol);
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "nf4_gemv_bs64_%s_m1_n%d_k%d", tname, N, K);
  llmk::report(label, us, c);
  cudaFree(dA);
  cudaFree(dout);
  cudaFree(dB);
  cudaFree(dabs);
  cudaFree(dcode);
}

int main() {
  // Llama-3-8B projections: K = 4096, N = 4096 (q/o) and 14336 (gate/up)
  run_quantize<half>("f16", 4096, 4096);
  run_quantize<__nv_bfloat16>("bf16", 14336, 4096);
  run_dequantize<half>("f16", 4096, 4096);
  run_dequantize<__nv_bfloat16>("bf16", 14336, 4096);
  for (int N : {4096, 14336}) run_gemv<half>("f16", N, 4096, 1e-3, 4e-3);
  for (int N : {4096, 14336}) run_gemv<__nv_bfloat16>("bf16", N, 4096, 4e-3, 1.6e-2);
  return llmk::finish();
}
