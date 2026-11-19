// cuSOLVER LU at the sizes of the blocked path: getrf (float / double,
// square, tall, wide, with and without pivoting) and Xgetrf (64-bit pivots),
// checked by ||P A - L U|| / ||A|| on sampled columns, valid pivots, getrs
// solutions, and info on singular matrices (an exactly zero column inside a
// panel, past the first panel, and in the last column) and a nearly singular
// one (info 0, small residual); getrs / Xgetrs (N and T) on the factors.
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static int bad = 0;
static void check(const char *what, double err, double tol) {
  if (!(err <= tol)) {
    if (bad < 40) printf("%s: err %g vs tol %g\n", what, err, tol);
    bad++;
  }
}
static void expect(const char *what, bool ok) {
  if (!ok) {
    if (bad < 40) printf("%s failed\n", what);
    bad++;
  }
}
#define ST(x)                                                   \
  do {                                                          \
    cusolverStatus_t s_ = (x);                                  \
    if (s_ != CUSOLVER_STATUS_SUCCESS) {                        \
      printf("%s:%d status %d\n", __FILE__, __LINE__, (int)s_); \
      bad++;                                                    \
    }                                                           \
  } while (0)

static unsigned long long rs = 0x2545F4914F6CDD1Dull;
static double urand() {
  rs ^= rs << 13;
  rs ^= rs >> 7;
  rs ^= rs << 17;
  return (double)(rs >> 11) / 9007199254740992.0 * 2 - 1;
}

template <class T> struct api;
template <> struct api<float> {
  static cusolverStatus_t bs(cusolverDnHandle_t h, int m, int n, float *A, int l, int *w) { return cusolverDnSgetrf_bufferSize(h, m, n, A, l, w); }
  static cusolverStatus_t lu(cusolverDnHandle_t h, int m, int n, float *A, int l, float *w, int *p, int *i) { return cusolverDnSgetrf(h, m, n, A, l, w, p, i); }
  static cusolverStatus_t rs(cusolverDnHandle_t h, cublasOperation_t op, int n, int k, const float *A, int l, const int *p, float *B,
                             int lb, int *i) {
    return cusolverDnSgetrs(h, op, n, k, A, l, p, B, lb, i);
  }
  static cudaDataType_t dt() { return CUDA_R_32F; }
};
template <> struct api<double> {
  static cusolverStatus_t bs(cusolverDnHandle_t h, int m, int n, double *A, int l, int *w) { return cusolverDnDgetrf_bufferSize(h, m, n, A, l, w); }
  static cusolverStatus_t lu(cusolverDnHandle_t h, int m, int n, double *A, int l, double *w, int *p, int *i) { return cusolverDnDgetrf(h, m, n, A, l, w, p, i); }
  static cusolverStatus_t rs(cusolverDnHandle_t h, cublasOperation_t op, int n, int k, const double *A, int l, const int *p, double *B,
                             int lb, int *i) {
    return cusolverDnDgetrs(h, op, n, k, A, l, p, B, lb, i);
  }
  static cudaDataType_t dt() { return CUDA_R_64F; }
};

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

// max over sampled columns of |P A - L U| / max |A|; LU from getrf (m x n, ld m)
template <class IP>
static double lu_err(const std::vector<double> &A, const std::vector<double> &LU, const std::vector<IP> &piv, int m,
                     int n, bool pivot) {
  const int mn = std::min(m, n);
  std::vector<double> PA(A);
  if (pivot)
    for (int i = 0; i < mn; ++i)
      if ((int)piv[i] - 1 != i)
        for (int j = 0; j < n; ++j) std::swap(PA[i + (size_t)j * m], PA[(size_t)(piv[i] - 1) + (size_t)j * m]);
  double e = 0, amax = 0;
  for (double v : A) amax = std::fmax(amax, std::fabs(v));
  for (int j = 0; j < n; j += (j < 40 ? 1 : 7))
    for (int i = 0; i < m; ++i) {
      double s = 0;
      for (int k = 0; k <= std::min(std::min(i, j), mn - 1); ++k)
        s += (k == i ? 1.0 : LU[i + (size_t)k * m]) * LU[k + (size_t)j * m];
      e = std::fmax(e, std::fabs(s - PA[i + (size_t)j * m]));
    }
  return e / amax;
}

static std::vector<double> random(int m, int n) {
  std::vector<double> a((size_t)m * n);
  for (auto &v : a) v = urand();
  return a;
}

template <class T>
static void run(cusolverDnHandle_t h, int m, int n, bool pivot, int zero_col = -1, bool near = false) {
  char tag[96];
  snprintf(tag, sizeof tag, "getrf<%s> %dx%d%s zero=%d%s", sizeof(T) == 4 ? "S" : "D", m, n, pivot ? "" : " nopiv",
           zero_col, near ? " near" : "");
  std::vector<double> A = random(m, n);
  if (!pivot)  // diagonally dominant: no pivoting needed
    for (int i = 0; i < std::min(m, n); ++i) A[i + (size_t)i * m] += 2.0 * std::max(m, n);
  if (zero_col >= 0)
    for (int i = 0; i < m; ++i) A[i + (size_t)zero_col * m] = 0;
  if (near)  // column 100 = column 99 + 1e-6 * noise (float) / 1e-12 (double)
    for (int i = 0; i < m; ++i)
      A[i + (size_t)100 * m] = A[i + (size_t)99 * m] + (sizeof(T) == 4 ? 1e-4 : 1e-11) * urand();
  T *dA = up<T>(A);
  int *ipiv = nullptr, *info = nullptr, lw = 0;
  cudaMalloc((void **)&ipiv, sizeof(int) * std::max(1, std::min(m, n)));
  cudaMalloc((void **)&info, sizeof(int));
  cudaMemset(info, 0xff, sizeof(int));
  ST(api<T>::bs(h, m, n, dA, m, &lw));
  T *work = nullptr;
  cudaMalloc((void **)&work, sizeof(T) * std::max(lw, 1));
  ST(api<T>::lu(h, m, n, dA, m, work, pivot ? ipiv : nullptr, info));
  int hi = -2;
  cudaMemcpy(&hi, info, sizeof hi, cudaMemcpyDeviceToHost);
  expect(tag, hi == zero_col + 1);
  std::vector<double> LU = down(dA, (size_t)m * n);
  std::vector<int> piv(std::min(m, n), 0);
  if (pivot) {
    cudaMemcpy(piv.data(), ipiv, sizeof(int) * piv.size(), cudaMemcpyDeviceToHost);
    bool ok = true;
    for (int i = 0; i < (int)piv.size(); ++i) ok &= piv[i] >= i + 1 && piv[i] <= m;
    expect(tag, ok);
  }
  const double eps = sizeof(T) == 4 ? 1.2e-7 : 2.3e-16;
  check(tag, lu_err(A, LU, piv, m, n, pivot), eps * 20 * std::sqrt((double)std::max(m, n)) * (near ? 10 : 1));
  if (m == n && zero_col < 0 && !near) {  // getrs N and T: op(A) X = B, X = (ones, i % 3)
    if (!pivot) {  // the identity permutation for the unpivoted factorization
      std::vector<int> id(n);
      for (int i = 0; i < n; ++i) id[i] = i + 1;
      cudaMemcpy(ipiv, id.data(), sizeof(int) * n, cudaMemcpyHostToDevice);
    }
    for (int t = 0; t < 2; ++t) {
      std::vector<double> B((size_t)n * 2, 0.0);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          const double a = t ? A[j + (size_t)i * n] : A[i + (size_t)j * n];
          B[i] += a;
          B[i + n] += a * (j % 3);
        }
      T *dB = up<T>(B);
      ST(api<T>::rs(h, t ? CUBLAS_OP_T : CUBLAS_OP_N, n, 2, dA, n, ipiv, dB, n, info));
      std::vector<double> X = down(dB, (size_t)n * 2);
      double e = 0;
      for (int i = 0; i < n; ++i) e = std::fmax(e, std::fmax(std::fabs(X[i] - 1), std::fabs(X[i + n] - (i % 3))));
      check(tag, e, sizeof(T) == 4 ? 2e-2 : 1e-9);
      cudaFree(dB);
    }
  }
  cudaFree(dA); cudaFree(ipiv); cudaFree(info); cudaFree(work);
}

template <class T>
static void xrun(cusolverDnHandle_t h, int n, int zero_col) {
  char tag[64];
  snprintf(tag, sizeof tag, "Xgetrf<%s> %d zero=%d", sizeof(T) == 4 ? "S" : "D", n, zero_col);
  std::vector<double> A = random(n, n);
  if (zero_col >= 0)
    for (int i = 0; i < n; ++i) A[i + (size_t)zero_col * n] = 0;
  T *dA = up<T>(A);
  std::int64_t *ipiv = nullptr;
  int *info = nullptr;
  cudaMalloc((void **)&ipiv, sizeof(std::int64_t) * n);
  cudaMalloc((void **)&info, sizeof(int));
  cusolverDnParams_t prm;
  ST(cusolverDnCreateParams(&prm));
  size_t wd = 0, wh = 0;
  const cudaDataType_t dt = api<T>::dt();
  ST(cusolverDnXgetrf_bufferSize(h, prm, n, n, dt, dA, n, dt, &wd, &wh));
  void *bd = nullptr;
  cudaMalloc(&bd, wd ? wd : 1);
  std::vector<char> bh(wh ? wh : 1);
  ST(cusolverDnXgetrf(h, prm, n, n, dt, dA, n, ipiv, dt, bd, wd, bh.data(), wh, info));
  int hi = -2;
  cudaMemcpy(&hi, info, sizeof hi, cudaMemcpyDeviceToHost);
  expect(tag, hi == zero_col + 1);
  std::vector<double> LU = down(dA, (size_t)n * n);
  std::vector<std::int64_t> piv(n);
  cudaMemcpy(piv.data(), ipiv, sizeof(std::int64_t) * n, cudaMemcpyDeviceToHost);
  bool ok = true;
  for (int i = 0; i < n; ++i) ok &= piv[i] >= i + 1 && piv[i] <= n;
  expect(tag, ok);
  const double eps = sizeof(T) == 4 ? 1.2e-7 : 2.3e-16;
  check(tag, lu_err(A, LU, piv, n, n, true), eps * 20 * std::sqrt((double)n));
  if (zero_col < 0) {  // Xgetrs (transposed): A^T x = A^T 1
    std::vector<double> B(n, 0.0);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) B[i] += A[j + (size_t)i * n];
    T *dB = up<T>(B);
    ST(cusolverDnXgetrs(h, prm, CUBLAS_OP_T, n, 1, dt, dA, n, ipiv, dt, dB, n, info));
    std::vector<double> X = down(dB, n);
    double e = 0;
    for (int i = 0; i < n; ++i) e = std::fmax(e, std::fabs(X[i] - 1));
    check(tag, e, sizeof(T) == 4 ? 2e-2 : 1e-9);
    cudaFree(dB);
  }
  ST(cusolverDnDestroyParams(prm));
  cudaFree(dA); cudaFree(ipiv); cudaFree(info); cudaFree(bd);
}

template <class T>
static void suite(cusolverDnHandle_t h) {
  run<T>(h, 64, 64, true);
  run<T>(h, 300, 300, true);
  run<T>(h, 1024, 1024, true);
  run<T>(h, 1500, 1000, true);   // tall
  run<T>(h, 2600, 300, true);    // tall beyond the register-resident leaf
  run<T>(h, 1000, 1500, true);   // wide
  run<T>(h, 517, 517, false);    // no pivoting
  run<T>(h, 300, 300, true, 37);    // zero column inside the first panel
  run<T>(h, 1024, 1024, true, 700); // past the first panels
  run<T>(h, 333, 333, true, 332);   // the last column
  run<T>(h, 600, 600, true, -1, true);  // nearly singular
  xrun<T>(h, 777, -1);
  xrun<T>(h, 400, 130);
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
