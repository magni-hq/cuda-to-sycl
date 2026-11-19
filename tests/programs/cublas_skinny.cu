// Skinny GEMMs (n <= 8): batched matrix-vector and few-column products in
// float, double and half, strided and pointer-array batches, op(B) N and T,
// beta != 0, against a host reference.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int fails = 0;

template <class T>
static double to_d(T v) { return (double)v; }
template <>
double to_d<__half>(__half v) { return (double)__half2float(v); }

template <class T>
static T from_d(double v) { return (T)v; }
template <>
__half from_d<__half>(double v) { return __float2half((float)v); }

template <class T>
static cublasStatus_t strided(cublasHandle_t h, cublasOperation_t tb, int m, int n, int k, const T *al, const T *A,
                              int lda, long long sA, const T *B, int ldb, long long sB, const T *be, T *C, int ldc,
                              long long sC, int batch);
template <>
cublasStatus_t strided<float>(cublasHandle_t h, cublasOperation_t tb, int m, int n, int k, const float *al,
                              const float *A, int lda, long long sA, const float *B, int ldb, long long sB,
                              const float *be, float *C, int ldc, long long sC, int batch) {
  return cublasSgemmStridedBatched(h, CUBLAS_OP_N, tb, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, batch);
}
template <>
cublasStatus_t strided<double>(cublasHandle_t h, cublasOperation_t tb, int m, int n, int k, const double *al,
                               const double *A, int lda, long long sA, const double *B, int ldb, long long sB,
                               const double *be, double *C, int ldc, long long sC, int batch) {
  return cublasDgemmStridedBatched(h, CUBLAS_OP_N, tb, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, batch);
}
template <>
cublasStatus_t strided<__half>(cublasHandle_t h, cublasOperation_t tb, int m, int n, int k, const __half *al,
                               const __half *A, int lda, long long sA, const __half *B, int ldb, long long sB,
                               const __half *be, __half *C, int ldc, long long sC, int batch) {
  return cublasHgemmStridedBatched(h, CUBLAS_OP_N, tb, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, batch);
}

template <class T>
static void run(cublasHandle_t h, const char *name, int m, int n, int k, bool tb, int batch, double alpha,
                double beta, double tol) {
  const int lda = m + 3, ldb = tb ? n + 1 : k + 2, ldc = m + 1;
  const long long sA = (long long)lda * k + 5, sB = (long long)ldb * (tb ? k : n) + 7, sC = (long long)ldc * n + 2;
  std::vector<T> A(sA * batch), B(sB * batch), C(sC * batch);
  std::vector<double> ref(sC * batch);
  for (size_t i = 0; i < A.size(); ++i) A[i] = from_d<T>(((i * 37) % 17) / 8.0 - 1.0);
  for (size_t i = 0; i < B.size(); ++i) B[i] = from_d<T>(((i * 13) % 11) / 5.0 - 1.0);
  for (size_t i = 0; i < C.size(); ++i) { C[i] = from_d<T>(((i * 7) % 5) / 4.0); ref[i] = to_d(C[i]); }
  for (int b = 0; b < batch; ++b)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) {
        double s = 0;
        for (int l = 0; l < k; ++l) {
          const double bv = to_d(tb ? B[b * sB + j + (long long)l * ldb] : B[b * sB + l + (long long)j * ldb]);
          s += to_d(A[b * sA + i + (long long)l * lda]) * bv;
        }
        double &r = ref[b * sC + i + (long long)j * ldc];
        r = alpha * s + (beta != 0 ? beta * r : 0.0);
      }
  T *dA, *dB, *dC;
  cudaMalloc(&dA, A.size() * sizeof(T));
  cudaMalloc(&dB, B.size() * sizeof(T));
  cudaMalloc(&dC, C.size() * sizeof(T));
  cudaMemcpy(dA, A.data(), A.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B.data(), B.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(dC, C.data(), C.size() * sizeof(T), cudaMemcpyHostToDevice);
  const T al = from_d<T>(alpha), be = from_d<T>(beta);
  cublasStatus_t st = strided<T>(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &al, dA, lda, sA, dB, ldb, sB, &be, dC,
                                 ldc, sC, batch);
  cudaMemcpy(C.data(), dC, C.size() * sizeof(T), cudaMemcpyDeviceToHost);
  double worst = 0;
  bool pad_ok = true;
  for (int b = 0; b < batch; ++b)
    for (long long e = 0; e < sC; ++e) {
      const long long i = e % ldc, j = e / ldc;
      const double got = to_d(C[b * sC + e]);
      if (i < m && j < n) {
        const double d = std::fabs(got - ref[b * sC + e]) / (1.0 + std::fabs(ref[b * sC + e]));
        if (d > worst) worst = d;
      } else if (got != ref[b * sC + e]) {
        pad_ok = false;  // outside op(A) op(B): untouched
      }
    }
  const bool ok = st == CUBLAS_STATUS_SUCCESS && worst <= tol && pad_ok;
  if (!ok) {
    printf("FAIL %s m=%d n=%d k=%d tb=%d batch=%d: status %d, max rel err %g, padding %s\n", name, m, n, k, tb, batch,
           (int)st, worst, pad_ok ? "ok" : "changed");
    ++fails;
  }
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
}

// pointer-array batches (float): C_b = A_b * B_b, n = 1
static void run_ptrs(cublasHandle_t h) {
  const int m = 70, k = 45, batch = 9;
  std::vector<float> A((size_t)m * k * batch), x((size_t)k * batch), y((size_t)m * batch, -5.f);
  for (size_t i = 0; i < A.size(); ++i) A[i] = (float)((i * 29) % 13) / 6.f - 1.f;
  for (size_t i = 0; i < x.size(); ++i) x[i] = (float)((i * 5) % 7) / 3.f - 1.f;
  float *dA, *dx, *dy;
  cudaMalloc(&dA, A.size() * 4);
  cudaMalloc(&dx, x.size() * 4);
  cudaMalloc(&dy, y.size() * 4);
  cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
  std::vector<const float *> pa(batch), px(batch);
  std::vector<float *> py(batch);
  for (int b = 0; b < batch; ++b) {
    // reversed order: the pointer array, not the position, picks the matrices
    pa[b] = dA + (size_t)(batch - 1 - b) * m * k;
    px[b] = dx + (size_t)b * k;
    py[b] = dy + (size_t)b * m;
  }
  const float **dpa;
  const float **dpx;
  float **dpy;
  cudaMalloc(&dpa, batch * sizeof(void *));
  cudaMalloc(&dpx, batch * sizeof(void *));
  cudaMalloc(&dpy, batch * sizeof(void *));
  cudaMemcpy(dpa, pa.data(), batch * sizeof(void *), cudaMemcpyHostToDevice);
  cudaMemcpy(dpx, px.data(), batch * sizeof(void *), cudaMemcpyHostToDevice);
  cudaMemcpy(dpy, py.data(), batch * sizeof(void *), cudaMemcpyHostToDevice);
  const float one = 1.f, zero = 0.f;
  cublasStatus_t st = cublasSgemmBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, 1, k, &one, dpa, m, dpx, k, &zero, dpy, m,
                                         batch);
  cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
  double worst = 0;
  for (int b = 0; b < batch; ++b)
    for (int i = 0; i < m; ++i) {
      double s = 0;
      for (int l = 0; l < k; ++l) s += (double)A[(size_t)(batch - 1 - b) * m * k + i + (size_t)l * m] * x[b * k + l];
      worst = std::fmax(worst, std::fabs(s - y[b * m + i]) / (1.0 + std::fabs(s)));
    }
  if (st != CUBLAS_STATUS_SUCCESS || worst > 1e-5) {
    printf("FAIL pointer-array batch: status %d, max rel err %g\n", (int)st, worst);
    ++fails;
  }
  cudaFree(dA);
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dpa);
  cudaFree(dpx);
  cudaFree(dpy);
}

int main() {
  cublasHandle_t h;
  if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
    printf("FAIL cublasCreate\n");
    return 1;
  }
  const int ms[] = {1, 2, 31, 33, 100, 130};
  const int ns[] = {1, 3, 8};
  for (int m : ms)
    for (int n : ns)
      for (int tb = 0; tb < 2; ++tb) {
        run<float>(h, "S", m, n, 77, tb, 5, 1.0, 0.0, 1e-5);
        run<double>(h, "D", m, n, 77, tb, 5, -0.5, 2.0, 1e-12);
        run<__half>(h, "H", m, n, 20, tb, 3, 1.0, 0.5, 2e-2);
      }
  run<float>(h, "S k=0", 9, 2, 0, false, 4, 1.0, 3.0, 1e-6);   // C = beta C
  run<double>(h, "D long k", 40, 1, 1000, false, 2, 1.0, 0.0, 1e-12);
  run<float>(h, "S wide batch", 16, 1, 16, false, 2000, 1.0, 0.0, 1e-5);
  run_ptrs(h);
  cublasDestroy(h);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
