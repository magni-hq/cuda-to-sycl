// cuBLAS GEMM / TRSM subset used by llama.cpp (cu2sycl/cublas.hpp):
// Sgemm with all transposes, leading-dimension padding and beta != 0,
// beta == 0 not reading C, GemmEx with f16 / bf16 inputs and f32 / f16 output,
// half alpha/beta for CUBLAS_COMPUTE_16F, strided and pointer-array batches,
// device pointer mode, StrsmBatched, status handling and the cuBLASLt stub.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { printf("check failed line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  printf("line %d: %s\n", __LINE__, cublasGetStatusString(s_)); ++failures; } } while (0)

static float frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 9) & 0xffff) / 32768.0f - 1.0f; }

// column-major reference: C = alpha op(A) op(B) + beta C
static void ref_gemm(bool ta, bool tb, int m, int n, int k, float alpha, const float *A, int lda,
                     const float *B, int ldb, float beta, float *C, int ldc) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double acc = 0;
      for (int l = 0; l < k; ++l) {
        double a = ta ? A[l + (size_t)i * lda] : A[i + (size_t)l * lda];
        double b = tb ? B[j + (size_t)l * ldb] : B[l + (size_t)j * ldb];
        acc += a * b;
      }
      float c = beta == 0.f ? 0.f : beta * C[i + (size_t)j * ldc];
      C[i + (size_t)j * ldc] = (float)(alpha * acc) + c;
    }
}

static bool close_all(const float *got, const float *want, int m, int n, int ld, float tol, const char *what) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      float g = got[i + (size_t)j * ld], w = want[i + (size_t)j * ld];
      if (!(std::fabs(g - w) <= tol * (1.f + std::fabs(w)))) {
        printf("%s: mismatch at (%d,%d): got %f want %f\n", what, i, j, g, w);
        return false;
      }
    }
  return true;
}

template <class T>
static T *to_dev(const std::vector<T> &h) {
  T *d = nullptr;
  cudaMalloc(&d, h.size() * sizeof(T));
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static std::vector<T> from_dev(const T *d, size_t n) {
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return h;
}

static void test_sgemm(cublasHandle_t h) {
  unsigned seed = 1;
  const int m = 70, n = 33, k = 45;
  for (int t = 0; t < 4; ++t) {
    const bool ta = t & 1, tb = t & 2;
    const int lda = (ta ? k : m) + 3, ldb = (tb ? n : k) + 1, ldc = m + 5;
    std::vector<float> A((size_t)lda * (ta ? m : k)), B((size_t)ldb * (tb ? k : n)), C((size_t)ldc * n);
    for (auto &x : A) x = frand(seed);
    for (auto &x : B) x = frand(seed);
    for (auto &x : C) x = frand(seed);
    for (int pass = 0; pass < 2; ++pass) {
      const float alpha = 1.5f, beta = pass ? 0.5f : 0.f;
      std::vector<float> Cin = C;
      if (!pass) for (auto &x : Cin) x = NAN;  // beta == 0: C must not be read
      std::vector<float> want = Cin;
      ref_gemm(ta, tb, m, n, k, alpha, A.data(), lda, B.data(), ldb, beta, want.data(), ldc);
      float *dA = to_dev(A), *dB = to_dev(B), *dC = to_dev(Cin);
      CB(cublasSgemm(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha, dA, lda,
                     dB, ldb, &beta, dC, ldc));
      std::vector<float> got = from_dev(dC, C.size());
      CHECK(close_all(got.data(), want.data(), m, n, ldc, 1e-4f, "sgemm"));
      // padding rows of C are untouched
      for (int j = 0; j < n; ++j)
        for (int i = m; i < ldc; ++i)
          if (!(std::isnan(Cin[i + (size_t)j * ldc]) ? std::isnan(got[i + (size_t)j * ldc])
                                                      : got[i + (size_t)j * ldc] == Cin[i + (size_t)j * ldc])) {
            printf("sgemm wrote C padding\n");
            ++failures;
            i = ldc; j = n;
          }
      cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
  }
  // k == 0: C = beta C
  {
    std::vector<float> C(16, 2.f), want(16, 1.f);
    float *dC = to_dev(C);
    const float alpha = 1.f, beta = 0.5f;
    CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 0, &alpha, dC, 4, dC, 1, &beta, dC, 4));
    CHECK(close_all(from_dev(dC, 16).data(), want.data(), 4, 4, 4, 0.f, "k=0"));
    cudaFree(dC);
  }
}

// ggml's layout: dst = src0^T * src1, f16 / bf16 inputs
static void test_gemm_ex(cublasHandle_t h) {
  unsigned seed = 7;
  const int m = 96, n = 17, k = 130, lda = k, ldb = k, ldc = m;
  std::vector<float> A((size_t)lda * m), B((size_t)ldb * n);
  for (auto &x : A) x = frand(seed);
  for (auto &x : B) x = frand(seed);
  std::vector<__half> Ah(A.size()), Bh(B.size());
  std::vector<__nv_bfloat16> Ab(A.size()), Bb(B.size());
  for (size_t i = 0; i < A.size(); ++i) { Ah[i] = __float2half(A[i]); Ab[i] = __float2bfloat16(A[i]); A[i] = __half2float(Ah[i]); }
  for (size_t i = 0; i < B.size(); ++i) { Bh[i] = __float2half(B[i]); Bb[i] = __float2bfloat16(B[i]); B[i] = __half2float(Bh[i]); }
  std::vector<float> want((size_t)ldc * n, 0.f);
  ref_gemm(true, false, m, n, k, 1.f, A.data(), lda, B.data(), ldb, 0.f, want.data(), ldc);

  __half *dAh = to_dev(Ah), *dBh = to_dev(Bh);
  float *dC = nullptr;
  cudaMalloc(&dC, want.size() * sizeof(float));
  const float one = 1.f, zero = 0.f;
  // f16 x f16 -> f32, fp32 compute
  CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, dAh, CUDA_R_16F, lda, dBh, CUDA_R_16F, ldb, &zero,
                  dC, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CHECK(close_all(from_dev(dC, want.size()).data(), want.data(), m, n, ldc, 1e-4f, "gemmex f16->f32"));

  // f16 x f16 -> f16 with half alpha / beta (CUBLAS_COMPUTE_16F)
  __half *dCh = nullptr;
  cudaMalloc(&dCh, want.size() * sizeof(__half));
  const __half hone = __float2half(1.f), hzero = __float2half(0.f);
  CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &hone, dAh, CUDA_R_16F, lda, dBh, CUDA_R_16F, ldb, &hzero,
                  dCh, CUDA_R_16F, ldc, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  {
    std::vector<__half> g = from_dev(dCh, want.size());
    std::vector<float> gf(g.size());
    for (size_t i = 0; i < g.size(); ++i) gf[i] = __half2float(g[i]);
    // cuBLAS accumulates CUBLAS_COMPUTE_16F in fp16: allow its rounding
    CHECK(close_all(gf.data(), want.data(), m, n, ldc, 2e-2f, "gemmex f16->f16"));
  }
  // compute 16F needs f16 output
  CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &hone, dAh, CUDA_R_16F, lda, dBh, CUDA_R_16F, ldb, &hzero,
                     dC, CUDA_R_32F, ldc, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_NOT_SUPPORTED);

  // bf16 x bf16 -> f32
  __nv_bfloat16 *dAb = to_dev(Ab), *dBb = to_dev(Bb);
  {
    std::vector<float> A2(A.size()), B2(B.size()), want2((size_t)ldc * n, 0.f);
    for (size_t i = 0; i < A.size(); ++i) A2[i] = __bfloat162float(Ab[i]);
    for (size_t i = 0; i < B.size(); ++i) B2[i] = __bfloat162float(Bb[i]);
    ref_gemm(true, false, m, n, k, 1.f, A2.data(), lda, B2.data(), ldb, 0.f, want2.data(), ldc);
    CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, dAb, CUDA_R_16BF, lda, dBb, CUDA_R_16BF, ldb, &zero,
                    dC, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK(close_all(from_dev(dC, want.size()).data(), want2.data(), m, n, ldc, 1e-4f, "gemmex bf16->f32"));
  }
  cudaFree(dAh); cudaFree(dBh); cudaFree(dAb); cudaFree(dBb); cudaFree(dC); cudaFree(dCh);
}

static void test_batched(cublasHandle_t h) {
  unsigned seed = 11;
  const int m = 40, n = 9, k = 67, batch = 3;
  const int lda = k + 2, ldb = k, ldc = m + 1;
  const long long sA = (long long)lda * m + 5, sB = (long long)ldb * n, sC = (long long)ldc * n + 3;
  std::vector<float> A(sA * batch), B(sB * batch), C(sC * batch);
  for (auto &x : A) x = frand(seed);
  for (auto &x : B) x = frand(seed);
  for (auto &x : C) x = frand(seed);
  std::vector<__half> Ah(A.size()), Bh(B.size());
  for (size_t i = 0; i < A.size(); ++i) { Ah[i] = __float2half(A[i]); A[i] = __half2float(Ah[i]); }
  for (size_t i = 0; i < B.size(); ++i) { Bh[i] = __float2half(B[i]); B[i] = __half2float(Bh[i]); }
  const float alpha = 0.75f, beta = -0.25f;
  std::vector<float> want = C;
  for (int b = 0; b < batch; ++b)
    ref_gemm(true, false, m, n, k, alpha, A.data() + b * sA, lda, B.data() + b * sB, ldb, beta,
             want.data() + b * sC, ldc);

  // strided, f16 inputs
  {
    __half *dA = to_dev(Ah), *dB = to_dev(Bh);
    float *dC = to_dev(C);
    CB(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, dA, CUDA_R_16F, lda, sA, dB,
                                  CUDA_R_16F, ldb, sB, &beta, dC, CUDA_R_32F, ldc, sC, batch, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    std::vector<float> got = from_dev(dC, C.size());
    for (int b = 0; b < batch; ++b)
      CHECK(close_all(got.data() + b * sC, want.data() + b * sC, m, n, ldc, 1e-4f, "strided batched ex"));
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  // strided, f32 (SgemmStridedBatched)
  {
    float *dA = to_dev(A), *dB = to_dev(B), *dC = to_dev(C);
    CB(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, dA, lda, sA, dB, ldb, sB, &beta,
                                 dC, ldc, sC, batch));
    std::vector<float> got = from_dev(dC, C.size());
    for (int b = 0; b < batch; ++b)
      CHECK(close_all(got.data() + b * sC, want.data() + b * sC, m, n, ldc, 1e-4f, "sgemm strided batched"));
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  // pointer arrays (GemmBatchedEx / SgemmBatched); batches in reverse order to
  // make sure the pointers, not a stride, are used
  {
    float *dA = to_dev(A), *dB = to_dev(B), *dC = to_dev(C);
    __half *dAh = to_dev(Ah), *dBh = to_dev(Bh);
    std::vector<const void *> pa(batch), pb(batch), pah(batch), pbh(batch);
    std::vector<void *> pc(batch);
    for (int b = 0; b < batch; ++b) {
      int r = batch - 1 - b;
      pa[b] = dA + r * sA; pb[b] = dB + r * sB; pc[b] = dC + r * sC;
      pah[b] = dAh + r * sA; pbh[b] = dBh + r * sB;
    }
    const void **dpa = to_dev(pa), **dpb = to_dev(pb), **dpah = to_dev(pah), **dpbh = to_dev(pbh);
    void **dpc = to_dev(pc);
    CB(cublasGemmBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, dpah, CUDA_R_16F, lda, dpbh, CUDA_R_16F,
                           ldb, &beta, dpc, CUDA_R_32F, ldc, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    std::vector<float> got = from_dev(dC, C.size());
    for (int b = 0; b < batch; ++b)
      CHECK(close_all(got.data() + b * sC, want.data() + b * sC, m, n, ldc, 1e-4f, "batched ex"));
    cudaMemcpy(dC, C.data(), C.size() * sizeof(float), cudaMemcpyHostToDevice);
    CB(cublasSgemmBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, (const float **)dpa, lda,
                          (const float **)dpb, ldb, &beta, (float **)dpc, ldc, batch));
    got = from_dev(dC, C.size());
    for (int b = 0; b < batch; ++b)
      CHECK(close_all(got.data() + b * sC, want.data() + b * sC, m, n, ldc, 1e-4f, "sgemm batched"));
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    cudaFree(dpa); cudaFree(dpb); cudaFree(dpc); cudaFree(dpah); cudaFree(dpbh);
  }
}

static void test_pointer_mode_and_stream(cublasHandle_t h) {
  unsigned seed = 3;
  const int m = 5, n = 6, k = 7;
  std::vector<float> A(m * k), B(k * n), C(m * n);
  for (auto &x : A) x = frand(seed);
  for (auto &x : B) x = frand(seed);
  for (auto &x : C) x = frand(seed);
  std::vector<float> want = C;
  ref_gemm(false, false, m, n, k, 2.f, A.data(), m, B.data(), k, 3.f, want.data(), m);
  float *dA = to_dev(A), *dB = to_dev(B), *dC = to_dev(C);
  std::vector<float> ab = {2.f, 3.f};
  float *dab = to_dev(ab);
  cudaStream_t s;
  cudaStreamCreate(&s);
  CB(cublasSetStream(h, s));
  cudaStream_t got_s = nullptr;
  CB(cublasGetStream(h, &got_s));
  CHECK(got_s == s);
  CB(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE));
  CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, dab, dA, m, dB, k, dab + 1, dC, m));
  CB(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST));
  std::vector<float> got(C.size());
  cudaMemcpyAsync(got.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);
  CHECK(close_all(got.data(), want.data(), m, n, m, 1e-4f, "device pointer mode"));
  CB(cublasSetStream(h, nullptr));
  cudaStreamDestroy(s);
  cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dab);
}

// ggml solve_tri: X * A = alpha B with A upper triangular (right side)
static void test_trsm(cublasHandle_t h) {
  unsigned seed = 5;
  for (int side = 0; side < 2; ++side)
    for (int up = 0; up < 2; ++up)
      for (int tr = 0; tr < 2; ++tr) {
        const int m = 9, n = 6, batch = 2;
        const int na = side ? n : m, lda = na + 1, ldb = m + 2;
        std::vector<float> A((size_t)lda * na * batch), X((size_t)ldb * n * batch), B(X.size());
        for (auto &x : A) x = 0.3f * frand(seed);
        for (int b = 0; b < batch; ++b)
          for (int i = 0; i < na; ++i) A[b * lda * na + i + i * lda] = 2.f + frand(seed);
        for (auto &x : X) x = frand(seed);
        // B = op(tri(A)) applied to X, scaled by 1/alpha
        const float alpha = 2.f;
        auto opA = [&](int b, int r, int c) {
          int rr = tr ? c : r, cc = tr ? r : c;
          bool in = up ? rr <= cc : rr >= cc;
          return in ? A[b * lda * na + rr + cc * lda] : 0.f;
        };
        for (int b = 0; b < batch; ++b)
          for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
              double s = 0;
              if (side) for (int p = 0; p < n; ++p) s += X[b * ldb * n + i + p * ldb] * opA(b, p, j);
              else for (int p = 0; p < m; ++p) s += opA(b, i, p) * X[b * ldb * n + p + j * ldb];
              B[b * ldb * n + i + j * ldb] = (float)(s / alpha);
            }
        float *dA = to_dev(A), *dB = to_dev(B);
        std::vector<const float *> pa(batch);
        std::vector<float *> pb(batch);
        for (int b = 0; b < batch; ++b) { pa[b] = dA + b * lda * na; pb[b] = dB + b * ldb * n; }
        const float **dpa = to_dev(pa);
        float **dpb = to_dev(pb);
        CB(cublasStrsmBatched(h, side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT,
                              up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, tr ? CUBLAS_OP_T : CUBLAS_OP_N,
                              CUBLAS_DIAG_NON_UNIT, m, n, &alpha, dpa, lda, dpb, ldb, batch));
        std::vector<float> got = from_dev(dB, B.size());
        for (int b = 0; b < batch; ++b)
          CHECK(close_all(got.data() + b * ldb * n, X.data() + b * ldb * n, m, n, ldb, 1e-4f, "trsm"));
        cudaFree(dA); cudaFree(dB); cudaFree(dpa); cudaFree(dpb);
      }
}

static void test_status_and_lt(cublasHandle_t h) {
  const float one = 1.f;
  float *d = nullptr;
  cudaMalloc(&d, 64 * sizeof(float));
  // lda < m
  CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 8, 2, 2, &one, d, 4, d, 2, &one, d, 8) ==
        CUBLAS_STATUS_INVALID_VALUE);
  CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, -1, 2, 2, &one, d, 4, d, 2, &one, d, 8) ==
        CUBLAS_STATUS_INVALID_VALUE);
  CHECK(cublasGetStatusString(CUBLAS_STATUS_NOT_SUPPORTED) != nullptr);
  cublasMath_t mode;
  CB(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
  CB(cublasGetMathMode(h, &mode));
  CHECK(mode == CUBLAS_TF32_TENSOR_OP_MATH);
  CB(cublasSetWorkspace(h, d, 64 * sizeof(float)));
  CB(cublasLoggerConfigure(0, 0, 0, nullptr));

  cublasLtHandle_t lt;
  CB(cublasLtCreate(&lt));
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t la;
  CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t t = CUBLAS_OP_T;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
  CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, 16, 16, 16));
  int32_t cnt = 2;
  CB(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt)));
  cublasLtMatmulPreference_t pref;
  CB(cublasLtMatmulPreferenceCreate(&pref));
  cublasLtMatmulHeuristicResult_t heur;
  int returned = -1;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, la, la, la, la, pref, 1, &heur, &returned);
  CHECK(st != CUBLAS_STATUS_SUCCESS || returned == 0);
  CB(cublasLtMatmulPreferenceDestroy(pref));
  CB(cublasLtMatrixLayoutDestroy(la));
  CB(cublasLtMatmulDescDestroy(op));
  CB(cublasLtDestroy(lt));
  cudaFree(d);
}

// ggml's teardown: the handle's stream is destroyed before the handle
static void test_destroy_stream_first() {
  cudaStream_t s;
  cudaStreamCreate(&s);
  cublasHandle_t h2;
  CB(cublasCreate(&h2));
  CB(cublasSetStream(h2, s));
  float *d = nullptr;
  cudaMalloc(&d, 16 * sizeof(float));
  cudaMemset(d, 0, 16 * sizeof(float));
  const float one = 1.f, zero = 0.f;
  CB(cublasSgemm(h2, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &one, d, 4, d, 4, &zero, d, 4));
  cudaStreamDestroy(s);
  CB(cublasDestroy(h2));
  cudaFree(d);
}

int main() {
  test_destroy_stream_first();
  cublasHandle_t h;
  CB(cublasCreate(&h));
  test_sgemm(h);
  test_gemm_ex(h);
  test_batched(h);
  test_pointer_mode_and_stream(h);
  test_trsm(h);
  test_status_and_lt(h);
  CB(cublasDestroy(h));
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
