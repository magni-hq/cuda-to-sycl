// Dense cuSOLVER factorizations on matrices large enough for the device-wide
// paths (several 32-column panels, sizes not a multiple of 32): potrf (lower
// / upper) + potrs, getrf (pivoted, tall and wide, unpivoted) + getrs (N / T),
// geqrf + orgqr + ormqr (left / right, N / T), with a singular matrix for
// getrf's info and a non-SPD one for potrf's.  Checked on the host.
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <algorithm>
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

template <class T> static double tol_of() { return sizeof(T) == 4 ? 2e-3 : 1e-9; }
template <class T>
static T *up(const std::vector<double> &h) {
  std::vector<T> t(h.begin(), h.end());
  T *d = nullptr;
  cudaMalloc((void **)&d, (t.size() ? t.size() : 1) * sizeof(T));
  cudaMemcpy(d, t.data(), t.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static std::vector<double> down(const T *d, size_t n) {
  std::vector<T> t(n);
  cudaMemcpy(t.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return std::vector<double>(t.begin(), t.end());
}
static int down_int(const int *d) {
  int v = -999;
  cudaMemcpy(&v, d, sizeof v, cudaMemcpyDeviceToHost);
  return v;
}
static std::vector<double> general(int m, int n, int salt) {  // pseudo-random in [-1, 1): well conditioned
  std::vector<double> a((size_t)m * n);
  unsigned long long x = 0x9E3779B97F4A7C15ull * (unsigned)(salt + 1);
  for (double &v : a) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    v = (double)(x >> 11) / 4503599627370496.0 - 1.0;
  }
  return a;
}
static std::vector<double> matmul(const std::vector<double> &A, const std::vector<double> &B, int m, int k, int n,
                                  bool ta = false) {  // op(A) m x k, B k x n
  std::vector<double> C((size_t)m * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int l = 0; l < k; ++l) {
      const double b = B[l + (size_t)j * k];
      for (int i = 0; i < m; ++i) C[i + (size_t)j * m] += (ta ? A[l + (size_t)i * k] : A[i + (size_t)l * m]) * b;
    }
  return C;
}
static double rel(const std::vector<double> &a, const std::vector<double> &b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    d += (a[i] - b[i]) * (a[i] - b[i]);
    n += b[i] * b[i];
  }
  return std::sqrt(d / (n + 1e-300));
}

template <class T> struct S;
#define API(T, P)                                                                                                   \
  template <> struct S<T> {                                                                                         \
    static cusolverStatus_t potrf_bs(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *A, int l, int *w) {        \
      return cusolverDn##P##potrf_bufferSize(h, u, n, A, l, w);                                                     \
    }                                                                                                               \
    static cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t u, int n, T *A, int l, T *w, int lw, int *i) { \
      return cusolverDn##P##potrf(h, u, n, A, l, w, lw, i);                                                         \
    }                                                                                                               \
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t u, int n, int r, T *A, int l, T *B, int lb, \
                                  int *i) {                                                                         \
      return cusolverDn##P##potrs(h, u, n, r, A, l, B, lb, i);                                                      \
    }                                                                                                               \
    static cusolverStatus_t getrf_bs(cusolverDnHandle_t h, int m, int n, T *A, int l, int *w) {                     \
      return cusolverDn##P##getrf_bufferSize(h, m, n, A, l, w);                                                     \
    }                                                                                                               \
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, T *A, int l, T *w, int *p, int *i) {          \
      return cusolverDn##P##getrf(h, m, n, A, l, w, p, i);                                                          \
    }                                                                                                               \
    static cusolverStatus_t getrs(cusolverDnHandle_t h, cublasOperation_t t, int n, int r, T *A, int l, int *p, T *B, \
                                  int lb, int *i) {                                                                 \
      return cusolverDn##P##getrs(h, t, n, r, A, l, p, B, lb, i);                                                   \
    }                                                                                                               \
    static cusolverStatus_t geqrf_bs(cusolverDnHandle_t h, int m, int n, T *A, int l, int *w) {                     \
      return cusolverDn##P##geqrf_bufferSize(h, m, n, A, l, w);                                                     \
    }                                                                                                               \
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, T *A, int l, T *tau, T *w, int lw, int *i) {  \
      return cusolverDn##P##geqrf(h, m, n, A, l, tau, w, lw, i);                                                    \
    }                                                                                                               \
    static cusolverStatus_t orgqr_bs(cusolverDnHandle_t h, int m, int n, int k, T *A, int l, T *tau, int *w) {      \
      return cusolverDn##P##orgqr_bufferSize(h, m, n, k, A, l, tau, w);                                             \
    }                                                                                                               \
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k, T *A, int l, T *tau, T *w, int lw,     \
                                  int *i) {                                                                         \
      return cusolverDn##P##orgqr(h, m, n, k, A, l, tau, w, lw, i);                                                 \
    }                                                                                                               \
    static cusolverStatus_t ormqr_bs(cusolverDnHandle_t h, cublasSideMode_t s, cublasOperation_t t, int m, int n,   \
                                     int k, T *A, int l, T *tau, T *C, int lc, int *w) {                            \
      return cusolverDn##P##ormqr_bufferSize(h, s, t, m, n, k, A, l, tau, C, lc, w);                                \
    }                                                                                                               \
    static cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t s, cublasOperation_t t, int m, int n, int k, \
                                  T *A, int l, T *tau, T *C, int lc, T *w, int lw, int *i) {                        \
      return cusolverDn##P##ormqr(h, s, t, m, n, k, A, l, tau, C, lc, w, lw, i);                                    \
    }                                                                                                               \
  };
API(float, S)
API(double, D)

template <class T>
static T *work(int lw) {
  T *w = nullptr;
  cudaMalloc((void **)&w, (lw > 0 ? lw : 1) * sizeof(T));
  return w;
}

template <class T>
static void cholesky(cusolverDnHandle_t h, int n, cublasFillMode_t uplo) {
  char tag[64];
  snprintf(tag, sizeof tag, "potrf<%zu> n=%d %c", sizeof(T), n, uplo == CUBLAS_FILL_MODE_LOWER ? 'L' : 'U');
  std::vector<double> M = general(n, n, 3), A = matmul(M, M, n, n, n, true);
  for (int i = 0; i < n; ++i) A[i + (size_t)i * n] += n;
  std::vector<double> X = general(n, 4, 9), B = matmul(A, X, n, n, 4);
  std::vector<double> Ag(A);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (uplo == CUBLAS_FILL_MODE_LOWER ? i < j : i > j) Ag[i + (size_t)j * n] = 77.0;  // must stay untouched
  T *dA = up<T>(Ag), *dB = up<T>(B);
  int *info;
  cudaMalloc((void **)&info, sizeof(int));
  int lw = 0;
  S<T>::potrf_bs(h, uplo, n, dA, n, &lw);
  T *w = work<T>(lw);
  S<T>::potrf(h, uplo, n, dA, n, w, lw, info);
  expect(tag, down_int(info) == 0);
  std::vector<double> F = down(dA, (size_t)n * n);
  bool kept = true;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if ((uplo == CUBLAS_FILL_MODE_LOWER ? i < j : i > j) && F[i + (size_t)j * n] != 77.0) kept = false;
  expect(tag, kept);
  S<T>::potrs(h, uplo, n, 4, dA, n, dB, n, info);
  check(tag, rel(down(dB, (size_t)n * 4), X), tol_of<T>());
  // not positive definite at minor 100
  std::vector<double> Z(A);
  Z[99 + (size_t)99 * n] = -1e6;
  T *dZ = up<T>(Z);
  S<T>::potrf(h, uplo, n, dZ, n, w, lw, info);
  expect(tag, down_int(info) == 100);
  cudaFree(dA); cudaFree(dB); cudaFree(dZ); cudaFree(w); cudaFree(info);
}

template <class T>
static void lu(cusolverDnHandle_t h, int m, int n, bool pivot) {
  char tag[64];
  snprintf(tag, sizeof tag, "getrf<%zu> %dx%d%s", sizeof(T), m, n, pivot ? "" : " nopiv");
  std::vector<double> A = general(m, n, 5);
  if (!pivot)
    for (int i = 0; i < std::min(m, n); ++i) A[i + (size_t)i * m] += 3 * std::max(m, n);
  T *dA = up<T>(A);
  int *info, *ipiv;
  cudaMalloc((void **)&info, sizeof(int));
  cudaMalloc((void **)&ipiv, std::min(m, n) * sizeof(int));
  int lw = 0;
  S<T>::getrf_bs(h, m, n, dA, m, &lw);
  T *w = work<T>(lw);
  S<T>::getrf(h, m, n, dA, m, w, pivot ? ipiv : nullptr, info);
  expect(tag, down_int(info) == 0);
  // P A = L U
  const int mn = std::min(m, n);
  std::vector<double> F = down(dA, (size_t)m * n), L((size_t)m * mn, 0.0), U((size_t)mn * n, 0.0);
  for (int j = 0; j < mn; ++j)
    for (int i = 0; i < m; ++i) L[i + (size_t)j * m] = i == j ? 1.0 : (i > j ? F[i + (size_t)j * m] : 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < mn && i <= j; ++i) U[i + (size_t)j * mn] = F[i + (size_t)j * m];
  std::vector<double> PA(A);
  if (pivot) {
    std::vector<int> p(mn);
    cudaMemcpy(p.data(), ipiv, mn * sizeof(int), cudaMemcpyDeviceToHost);
    for (int k = 0; k < mn; ++k)
      if (p[k] - 1 != k)
        for (int j = 0; j < n; ++j) std::swap(PA[k + (size_t)j * m], PA[p[k] - 1 + (size_t)j * m]);
  }
  check(tag, rel(matmul(L, U, m, mn, n), PA), tol_of<T>());
  if (m == n && pivot) {  // getrs needs the pivots
    std::vector<double> X = general(n, 3, 2), B = matmul(A, X, n, n, 3), Bt = matmul(A, X, n, n, 3, true);
    T *dB = up<T>(B), *dBt = up<T>(Bt);
    S<T>::getrs(h, CUBLAS_OP_N, n, 3, dA, n, ipiv, dB, n, info);
    S<T>::getrs(h, CUBLAS_OP_T, n, 3, dA, n, ipiv, dBt, n, info);
    check(tag, rel(down(dB, (size_t)n * 3), X), tol_of<T>() * 10);
    check(tag, rel(down(dBt, (size_t)n * 3), X), tol_of<T>() * 10);
    cudaFree(dB); cudaFree(dBt);
    {  // singular: column 70 is zero
      std::vector<double> Z(A);
      for (int i = 0; i < n; ++i) Z[i + (size_t)70 * n] = 0;
      T *dZ = up<T>(Z);
      S<T>::getrf(h, n, n, dZ, n, w, ipiv, info);
      expect(tag, down_int(info) == 71);
      cudaFree(dZ);
    }
  }
  cudaFree(dA); cudaFree(w); cudaFree(info); cudaFree(ipiv);
}

template <class T>
static void qr(cusolverDnHandle_t h, int m, int n) {
  char tag[64];
  snprintf(tag, sizeof tag, "geqrf<%zu> %dx%d", sizeof(T), m, n);
  std::vector<double> A = general(m, n, 7);
  T *dA = up<T>(A), *tau;
  cudaMalloc((void **)&tau, n * sizeof(T));
  int *info;
  cudaMalloc((void **)&info, sizeof(int));
  int lw = 0;
  S<T>::geqrf_bs(h, m, n, dA, m, &lw);
  T *w = work<T>(lw);
  S<T>::geqrf(h, m, n, dA, m, tau, w, lw, info);
  std::vector<double> F = down(dA, (size_t)m * n), R((size_t)n * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) R[i + (size_t)j * n] = F[i + (size_t)j * m];
  // ormqr: Q^T A = [R; 0] (left, T); then Q (Q^T A) = A (left, N)
  T *dC = up<T>(A);
  int lw2 = 0;
  S<T>::ormqr_bs(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, n, dA, m, tau, dC, m, &lw2);
  T *w2 = work<T>(lw2);
  S<T>::ormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, n, dA, m, tau, dC, m, w2, lw2, info);
  std::vector<double> QtA = down(dC, (size_t)m * n), Rfull((size_t)m * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) Rfull[i + (size_t)j * m] = R[i + (size_t)j * n];
  check(tag, rel(QtA, Rfull), tol_of<T>());
  S<T>::ormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, n, dA, m, tau, dC, m, w2, lw2, info);
  check(tag, rel(down(dC, (size_t)m * n), A), tol_of<T>());
  // right side: C (n x m) := A^T Q should equal [R^T 0]
  std::vector<double> At((size_t)n * m);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) At[j + (size_t)i * n] = A[i + (size_t)j * m];
  T *dR = up<T>(At);
  S<T>::ormqr(h, CUBLAS_SIDE_RIGHT, CUBLAS_OP_N, n, m, n, dA, m, tau, dR, n, w2, lw2, info);
  std::vector<double> AtQ = down(dR, (size_t)n * m), Rt((size_t)n * m, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i <= j; ++i) Rt[j + (size_t)i * n] = R[i + (size_t)j * n];
  check(tag, rel(AtQ, Rt), tol_of<T>());
  // orgqr: explicit Q (m x n), Q R = A, Q^T Q = I
  int lw3 = 0;
  S<T>::orgqr_bs(h, m, n, n, dA, m, tau, &lw3);
  T *w3 = work<T>(lw3);
  S<T>::orgqr(h, m, n, n, dA, m, tau, w3, lw3, info);
  std::vector<double> Q = down(dA, (size_t)m * n);
  check(tag, rel(matmul(Q, R, m, n, n), A), tol_of<T>());
  std::vector<double> QtQ = matmul(Q, Q, n, m, n, true), I((size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) I[i + (size_t)i * n] = 1;
  check(tag, rel(QtQ, I), tol_of<T>());
  expect(tag, down_int(info) == 0);
  cudaFree(dA); cudaFree(tau); cudaFree(info); cudaFree(w); cudaFree(dC); cudaFree(w2); cudaFree(dR); cudaFree(w3);
}

template <class T>
static void suite(cusolverDnHandle_t h) {
  cholesky<T>(h, 203, CUBLAS_FILL_MODE_LOWER);
  cholesky<T>(h, 170, CUBLAS_FILL_MODE_UPPER);
  lu<T>(h, 197, 197, true);
  lu<T>(h, 260, 180, true);
  lu<T>(h, 180, 230, true);
  lu<T>(h, 190, 190, false);
  qr<T>(h, 230, 170);
  qr<T>(h, 180, 180);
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
