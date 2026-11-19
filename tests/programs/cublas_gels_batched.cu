// cublas{S,D,C,Z}gelsBatched against a host least-squares solution (normal
// equations in double): tall and square systems, several right-hand sides,
// padded leading dimensions, a rank-deficient entry reported in devInfoArray,
// and the status for an unsupported shape (m < n).
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { printf("check failed line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

typedef std::complex<double> cd;
static unsigned seed = 4242u;
static double drand() { seed = seed * 1664525u + 1013904223u; return ((seed >> 9) & 0xffff) / 32768.0 - 1.0; }

static void put(float &d, cd v) { d = (float)v.real(); }
static void put(double &d, cd v) { d = v.real(); }
static void put(cuComplex &d, cd v) { d = make_cuComplex((float)v.real(), (float)v.imag()); }
static void put(cuDoubleComplex &d, cd v) { d = make_cuDoubleComplex(v.real(), v.imag()); }
static cd get(float v) { return cd(v, 0); }
static cd get(double v) { return cd(v, 0); }
static cd get(cuComplex v) { return cd(cuCrealf(v), cuCimagf(v)); }
static cd get(cuDoubleComplex v) { return cd(cuCreal(v), cuCimag(v)); }

static cublasStatus_t gels(cublasHandle_t h, int m, int n, int nrhs, float *const *A, int lda, float *const *C,
                           int ldc, int *info, int *dinfo, int b) {
  return cublasSgelsBatched(h, CUBLAS_OP_N, m, n, nrhs, A, lda, C, ldc, info, dinfo, b);
}
static cublasStatus_t gels(cublasHandle_t h, int m, int n, int nrhs, double *const *A, int lda, double *const *C,
                           int ldc, int *info, int *dinfo, int b) {
  return cublasDgelsBatched(h, CUBLAS_OP_N, m, n, nrhs, A, lda, C, ldc, info, dinfo, b);
}
static cublasStatus_t gels(cublasHandle_t h, int m, int n, int nrhs, cuComplex *const *A, int lda,
                           cuComplex *const *C, int ldc, int *info, int *dinfo, int b) {
  return cublasCgelsBatched(h, CUBLAS_OP_N, m, n, nrhs, A, lda, C, ldc, info, dinfo, b);
}
static cublasStatus_t gels(cublasHandle_t h, int m, int n, int nrhs, cuDoubleComplex *const *A, int lda,
                           cuDoubleComplex *const *C, int ldc, int *info, int *dinfo, int b) {
  return cublasZgelsBatched(h, CUBLAS_OP_N, m, n, nrhs, A, lda, C, ldc, info, dinfo, b);
}

// x = (A^H A)^-1 A^H b by Gaussian elimination with partial pivoting
static std::vector<cd> host_ls(const std::vector<cd> &A, int m, int n, const std::vector<cd> &b) {
  std::vector<cd> N((size_t)n * (n + 1));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      cd s = 0;
      for (int r = 0; r < m; ++r) s += std::conj(A[r + (size_t)i * m]) * A[r + (size_t)j * m];
      N[i * (n + 1) + j] = s;
    }
    cd s = 0;
    for (int r = 0; r < m; ++r) s += std::conj(A[r + (size_t)i * m]) * b[r];
    N[i * (n + 1) + n] = s;
  }
  for (int c = 0; c < n; ++c) {
    int p = c;
    for (int r = c + 1; r < n; ++r) if (std::abs(N[r * (n + 1) + c]) > std::abs(N[p * (n + 1) + c])) p = r;
    for (int k = 0; k <= n; ++k) std::swap(N[c * (n + 1) + k], N[p * (n + 1) + k]);
    for (int r = 0; r < n; ++r) {
      if (r == c) continue;
      const cd f = N[r * (n + 1) + c] / N[c * (n + 1) + c];
      for (int k = c; k <= n; ++k) N[r * (n + 1) + k] -= f * N[c * (n + 1) + k];
    }
  }
  std::vector<cd> x(n);
  for (int i = 0; i < n; ++i) x[i] = N[i * (n + 1) + n] / N[i * (n + 1) + i];
  return x;
}

template <class T>
static void run(cublasHandle_t h, int m, int n, int nrhs, int batch, bool cplx, double tol, const char *what) {
  const int lda = m + 2, ldc = m + 1;
  std::vector<std::vector<cd>> A(batch), B(batch);
  std::vector<T> hA((size_t)lda * n * batch), hC((size_t)ldc * nrhs * batch);
  for (int b = 0; b < batch; ++b) {
    A[b].resize((size_t)m * n);
    B[b].resize((size_t)m * nrhs);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) {
        cd v(drand(), cplx ? drand() : 0.0);
        if (i == j) v += 2.0;  // well conditioned
        if (b == batch - 1 && batch > 1 && j == 1) v = 0;  // rank deficient: R(2, 2) = 0
        A[b][i + (size_t)j * m] = v;
        put(hA[(size_t)b * lda * n + i + (size_t)j * lda], v);
      }
    for (int j = 0; j < nrhs; ++j)
      for (int i = 0; i < m; ++i) {
        const cd v(drand(), cplx ? drand() : 0.0);
        B[b][i + (size_t)j * m] = v;
        put(hC[(size_t)b * ldc * nrhs + i + (size_t)j * ldc], v);
      }
  }
  T *dA, *dC;
  cudaMalloc(&dA, sizeof(T) * hA.size());
  cudaMalloc(&dC, sizeof(T) * hC.size());
  cudaMemcpy(dA, hA.data(), sizeof(T) * hA.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dC, hC.data(), sizeof(T) * hC.size(), cudaMemcpyHostToDevice);
  std::vector<T *> pa(batch), pc(batch);
  for (int b = 0; b < batch; ++b) { pa[b] = dA + (size_t)b * lda * n; pc[b] = dC + (size_t)b * ldc * nrhs; }
  T **dpa, **dpc;
  int *dinfo;
  cudaMalloc(&dpa, sizeof(T *) * batch);
  cudaMalloc(&dpc, sizeof(T *) * batch);
  cudaMalloc(&dinfo, sizeof(int) * batch);
  cudaMemcpy(dpa, pa.data(), sizeof(T *) * batch, cudaMemcpyHostToDevice);
  cudaMemcpy(dpc, pc.data(), sizeof(T *) * batch, cudaMemcpyHostToDevice);
  int info = -99;
  const cublasStatus_t st = gels(h, m, n, nrhs, dpa, lda, dpc, ldc, &info, dinfo, batch);
  CHECK(st == CUBLAS_STATUS_SUCCESS);
  CHECK(info == 0);
  std::vector<int> hinfo(batch);
  cudaMemcpy(hinfo.data(), dinfo, sizeof(int) * batch, cudaMemcpyDeviceToHost);
  cudaMemcpy(hC.data(), dC, sizeof(T) * hC.size(), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int b = 0; b < batch; ++b) {
    const bool deficient = b == batch - 1 && batch > 1;
    if (deficient) {
      if (hinfo[b] != 2) { printf("%s: devInfo[%d] = %d, want 2\n", what, b, hinfo[b]); ++bad; }
      continue;
    }
    if (hinfo[b] != 0) { printf("%s: devInfo[%d] = %d\n", what, b, hinfo[b]); ++bad; }
    for (int j = 0; j < nrhs; ++j) {
      std::vector<cd> rhs(B[b].begin() + (size_t)j * m, B[b].begin() + (size_t)(j + 1) * m);
      const std::vector<cd> x = host_ls(A[b], m, n, rhs);
      for (int i = 0; i < n; ++i) {
        const cd got = get(hC[(size_t)b * ldc * nrhs + i + (size_t)j * ldc]);
        if (!(std::abs(got - x[i]) <= tol * (1.0 + std::abs(x[i])))) {
          if (bad++ < 5)
            printf("%s: b %d x[%d,%d] got (%g,%g) want (%g,%g)\n", what, b, i, j, got.real(), got.imag(),
                   x[i].real(), x[i].imag());
        }
      }
    }
  }
  if (bad) ++failures;
  cudaFree(dA); cudaFree(dC); cudaFree(dpa); cudaFree(dpc); cudaFree(dinfo);
}

int main() {
  cublasHandle_t h;
  cublasCreate(&h);
  run<float>(h, 20, 8, 3, 4, false, 1e-3, "sgels");
  run<double>(h, 300, 40, 2, 3, false, 1e-9, "dgels");
  run<cuComplex>(h, 33, 17, 4, 5, true, 1e-3, "cgels");
  run<cuDoubleComplex>(h, 12, 12, 1, 2, true, 1e-9, "zgels square");
  run<cuDoubleComplex>(h, 70, 5, 3, 3, true, 1e-9, "zgels");
  // unsupported shape (m < n)
  int info = 0;
  float **dummy = nullptr;
  cublasStatus_t st = cublasSgelsBatched(h, CUBLAS_OP_N, 2, 4, 1, dummy, 4, dummy, 4, &info, nullptr, 1);
  CHECK(st == CUBLAS_STATUS_NOT_SUPPORTED);
  cudaDeviceSynchronize();
  cublasDestroy(h);
  if (failures) { printf("FAIL (%d)\n", failures); return 1; }
  printf("OK\n");
  return 0;
}
