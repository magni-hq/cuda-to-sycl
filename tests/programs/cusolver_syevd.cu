// cusolverDn{S,D}syevd on larger matrices (the tridiagonal / divide-and-
// conquer path): n = 64, 300, 1024, lower and upper, with and without
// vectors, lda > n, on matrices with a huge degenerate cluster (low rank,
// shifted) and with a spread spectrum.  Checks ascending W, the trace,
// ||A V - V diag(W)|| / ||A||, max |V^T V - I|, and W (no vectors) against W
// (vectors).
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int bad = 0;
static void check(const char *what, double err, double tol) {
  if (!(err <= tol)) {
    if (bad < 30) printf("%s: err %g vs tol %g\n", what, err, tol);
    bad++;
  }
}
static void expect(const char *what, bool ok) {
  if (!ok) {
    if (bad < 30) printf("%s failed\n", what);
    bad++;
  }
}

// kind 0: rank-deficient sin-based (huge zero cluster); 1: same + n I;
// 2: spread spectrum (diagonal ramp plus a coupling)
static std::vector<double> make(int n, int kind) {
  std::vector<double> g((size_t)n * n), a((size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) g[i + (size_t)j * n] = std::sin(0.37 * i + 1.71 * j + kind) + 0.05 * ((i * 7 + j * 3) % 9);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double v = g[i + (size_t)j * n] + g[j + (size_t)i * n];
      if (kind == 1 && i == j) v += n;
      if (kind == 2) v = (i == j ? 0.01 * i * (i % 3 + 1) : 0.0) + 0.3 * std::cos(0.11 * (i + 1) * (j + 1)) / (1 + std::abs(i - j));
      a[i + (size_t)j * n] = v;
    }
  return a;
}

template <class T>
static cusolverStatus_t bs(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, const T *A, int lda,
                           const T *W, int *lw);
template <>
cusolverStatus_t bs<float>(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, const float *A, int lda,
                           const float *W, int *lw) {
  return cusolverDnSsyevd_bufferSize(h, jz, up, n, A, lda, W, lw);
}
template <>
cusolverStatus_t bs<double>(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, const double *A,
                            int lda, const double *W, int *lw) {
  return cusolverDnDsyevd_bufferSize(h, jz, up, n, A, lda, W, lw);
}
static cusolverStatus_t evd(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, float *A, int lda,
                            float *W, float *w, int lw, int *info) {
  return cusolverDnSsyevd(h, jz, up, n, A, lda, W, w, lw, info);
}
static cusolverStatus_t evd(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, double *A, int lda,
                            double *W, double *w, int lw, int *info) {
  return cusolverDnDsyevd(h, jz, up, n, A, lda, W, w, lw, info);
}

// runs syevd; returns W (and V, n x n packed, when vec)
template <class T>
static bool run(cusolverDnHandle_t h, const std::vector<double> &A, int n, int lda, cublasFillMode_t uplo, bool vec,
                std::vector<double> &W, std::vector<double> &V) {
  std::vector<T> ha((size_t)lda * n, T(0));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const bool mine = uplo == CUBLAS_FILL_MODE_LOWER ? i >= j : i <= j;
      ha[i + (size_t)j * lda] = mine ? (T)A[i + (size_t)j * n] : T(1e3);  // garbage in the unread triangle
    }
  T *dA, *dW, *work;
  int *info, lw = 0;
  cudaMalloc((void **)&dA, ha.size() * sizeof(T));
  cudaMalloc((void **)&dW, n * sizeof(T));
  cudaMalloc((void **)&info, sizeof(int));
  cudaMemcpy(dA, ha.data(), ha.size() * sizeof(T), cudaMemcpyHostToDevice);
  const cusolverEigMode_t jz = vec ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  bool ok = bs<T>(h, jz, uplo, n, dA, lda, dW, &lw) == CUSOLVER_STATUS_SUCCESS;
  cudaMalloc((void **)&work, (lw ? lw : 1) * sizeof(T));
  ok = ok && evd(h, jz, uplo, n, dA, lda, dW, work, lw, info) == CUSOLVER_STATUS_SUCCESS;
  int hinfo = -1;
  std::vector<T> hw(n);
  cudaMemcpy(&hinfo, info, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(hw.data(), dW, n * sizeof(T), cudaMemcpyDeviceToHost);
  cudaMemcpy(ha.data(), dA, ha.size() * sizeof(T), cudaMemcpyDeviceToHost);
  W.assign(hw.begin(), hw.end());
  if (vec) {
    V.resize((size_t)n * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) V[i + (size_t)j * n] = ha[i + (size_t)j * lda];
  }
  cudaFree(dA); cudaFree(dW); cudaFree(info); cudaFree(work);
  return ok && hinfo == 0;
}

template <class T>
static void test(cusolverDnHandle_t h, int n, int kind, int ldpad, cublasFillMode_t uplo, bool vec) {
  char tag[96];
  snprintf(tag, sizeof tag, "syevd<%s> n=%d kind=%d %s %s", sizeof(T) == 4 ? "S" : "D", n, kind,
           uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", vec ? "V" : "N");
  const double tol = sizeof(T) == 4 ? 5e-4 : 1e-10;
  std::vector<double> A = make(n, kind), W, V, W2, V2;
  expect(tag, run<T>(h, A, n, n + ldpad, uplo, vec, W, V));
  double fa = 0, tr = 0, sw = 0, wmax = 0;
  for (int i = 0; i < n; ++i) {
    tr += A[i + (size_t)i * n];
    sw += W[i];
    wmax = std::fmax(wmax, std::fabs(W[i]));
    if (i) expect(tag, W[i] >= W[i - 1]);
  }
  for (double v : A) fa += v * v;
  fa = std::sqrt(fa);
  check(tag, std::fabs(tr - sw) / fa, tol);
  // the other mode (and the other triangle) must give the same eigenvalues
  expect(tag, run<T>(h, A, n, n, uplo == CUBLAS_FILL_MODE_LOWER ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER,
                     !vec, W2, V2));
  double dw = 0;
  for (int i = 0; i < n; ++i) dw = std::fmax(dw, std::fabs(W[i] - W2[i]));
  check(tag, dw / wmax, tol);
  if (!vec) return;
  // || V^T V - I ||_max and || A V - V W ||_F / ||A||_F (blocked by columns)
  double orth = 0, res = 0;
  std::vector<double> col(n);
  for (int b = 0; b < n; ++b) {
    const double *vb = &V[(size_t)b * n];
    for (int a = 0; a <= b; ++a) {
      const double *va = &V[(size_t)a * n];
      double s = 0;
      for (int i = 0; i < n; ++i) s += va[i] * vb[i];
      orth = std::fmax(orth, std::fabs(s - (a == b)));
    }
    for (int i = 0; i < n; ++i) col[i] = -W[b] * vb[i];
    for (int k = 0; k < n; ++k) {
      const double x = vb[k];
      const double *ak = &A[(size_t)k * n];
      for (int i = 0; i < n; ++i) col[i] += ak[i] * x;
    }
    for (int i = 0; i < n; ++i) res += col[i] * col[i];
  }
  check(tag, orth, tol);
  check(tag, std::sqrt(res) / fa, tol);
}

template <class T>
static void suite(cusolverDnHandle_t h) {
  test<T>(h, 64, 0, 0, CUBLAS_FILL_MODE_LOWER, true);
  test<T>(h, 64, 2, 1, CUBLAS_FILL_MODE_UPPER, false);
  test<T>(h, 300, 2, 3, CUBLAS_FILL_MODE_UPPER, true);
  test<T>(h, 300, 1, 0, CUBLAS_FILL_MODE_LOWER, false);
  test<T>(h, 300, 0, 0, CUBLAS_FILL_MODE_LOWER, true);
  test<T>(h, 1024, 1, 0, CUBLAS_FILL_MODE_LOWER, true);
  test<T>(h, 1024, 2, 5, CUBLAS_FILL_MODE_UPPER, true);
  test<T>(h, 1024, 0, 0, CUBLAS_FILL_MODE_UPPER, false);
}

int main() {
  cusolverDnHandle_t h;
  cusolverDnCreate(&h);
  suite<float>(h);
  suite<double>(h);
  cusolverDnDestroy(h);
  if (bad) {
    printf("FAILED (%d)\n", bad);
    return 1;
  }
  printf("OK\n");
  return 0;
}
