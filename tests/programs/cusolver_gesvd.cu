// cuSOLVER gesvd at the sizes of the bidiagonalization path: every job
// combination ('A', 'S', 'O', 'N' for U and VT) on matrices with a known
// spectrum A = H_L diag(sigma) H_R^T (H_L, H_R products of Householder
// reflectors), tall and square, n = 64 / 300 / 1024, float and double, a
// rank-deficient one (three zero singular values) and a graded spectrum.
// Checked: S against sigma, ||A - U S VT|| / ||A||, orthogonality of U and
// VT, info; Xgesvd; m < n is rejected (cuSOLVER's gesvd needs m >= n).
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static int bad = 0;
static void check(const char *what, const char *k, double err, double tol) {
  if (!(err <= tol)) {
    if (bad < 40) printf("%s %s: err %g vs tol %g\n", what, k, err, tol);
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

static unsigned long long rs = 0x9E3779B97F4A7C15ull;
static double urand() {
  rs ^= rs << 13;
  rs ^= rs >> 7;
  rs ^= rs << 17;
  return (double)(rs >> 11) / 9007199254740992.0 * 2 - 1;
}

// A = H_L Sigma H_R^T, column-major m x n; sigma descending
static std::vector<double> known(int m, int n, const std::vector<double> &sig) {
  std::vector<double> A((size_t)m * n, 0.0);
  for (int i = 0; i < n; ++i) A[i + (size_t)i * m] = sig[i];
  for (int r = 0; r < 3; ++r) {  // left: A = (I - 2 w w^T) A
    std::vector<double> w(m);
    double s = 0;
    for (auto &x : w) s += (x = urand()) * x;
    for (auto &x : w) x /= std::sqrt(s);
    for (int j = 0; j < n; ++j) {
      double d = 0;
      for (int i = 0; i < m; ++i) d += w[i] * A[i + (size_t)j * m];
      for (int i = 0; i < m; ++i) A[i + (size_t)j * m] -= 2 * d * w[i];
    }
  }
  for (int r = 0; r < 3; ++r) {  // right: A = A (I - 2 z z^T)
    std::vector<double> z(n), t(m, 0.0);
    double s = 0;
    for (auto &x : z) s += (x = urand()) * x;
    for (auto &x : z) x /= std::sqrt(s);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) t[i] += A[i + (size_t)j * m] * z[j];
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) A[i + (size_t)j * m] -= 2 * t[i] * z[j];
  }
  return A;
}

template <class T> struct api;
template <> struct api<float> {
  static cusolverStatus_t bs(cusolverDnHandle_t h, int m, int n, int *l) { return cusolverDnSgesvd_bufferSize(h, m, n, l); }
  static cusolverStatus_t svd(cusolverDnHandle_t h, signed char ju, signed char jv, int m, int n, float *A, int lda,
                              float *S, float *U, int ldu, float *VT, int ldvt, float *w, int lw, int *info) {
    return cusolverDnSgesvd(h, ju, jv, m, n, A, lda, S, U, ldu, VT, ldvt, w, lw, nullptr, info);
  }
  static cudaDataType_t dt() { return CUDA_R_32F; }
};
template <> struct api<double> {
  static cusolverStatus_t bs(cusolverDnHandle_t h, int m, int n, int *l) { return cusolverDnDgesvd_bufferSize(h, m, n, l); }
  static cusolverStatus_t svd(cusolverDnHandle_t h, signed char ju, signed char jv, int m, int n, double *A, int lda,
                              double *S, double *U, int ldu, double *VT, int ldvt, double *w, int lw, int *info) {
    return cusolverDnDgesvd(h, ju, jv, m, n, A, lda, S, U, ldu, VT, ldvt, w, lw, nullptr, info);
  }
  static cudaDataType_t dt() { return CUDA_R_64F; }
};

template <class T>
static T *up(const std::vector<double> &h, size_t n) {
  std::vector<T> t(n, T(0));
  for (size_t i = 0; i < h.size() && i < n; ++i) t[i] = (T)h[i];
  T *d = nullptr;
  cudaMalloc((void **)&d, (n ? n : 1) * sizeof(T));
  cudaMemcpy(d, t.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static std::vector<double> down(const T *d, size_t n) {
  std::vector<T> t(n);
  cudaMemcpy(t.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return std::vector<double>(t.begin(), t.end());
}

// max |Q^T Q - I| over the k columns of Q (rows x k, ld); `rows_major`: Q's
// vectors are the rows of a k x rows matrix (VT)
static double orth(const std::vector<double> &Q, int rows, int k, int ld, bool rows_major) {
  std::vector<double> C((size_t)rows * k);  // column-major copy, vectors as columns
  for (int a = 0; a < k; ++a)
    for (int i = 0; i < rows; ++i) C[i + (size_t)a * rows] = rows_major ? Q[a + (size_t)i * ld] : Q[i + (size_t)a * ld];
  double e = 0;
  for (int a = 0; a < k; ++a)
    for (int b = a; b < k; ++b) {
      const double *x = &C[(size_t)a * rows], *y = &C[(size_t)b * rows];
      double s = 0;
      for (int i = 0; i < rows; ++i) s += x[i] * y[i];
      e = std::fmax(e, std::fabs(s - (a == b)));
    }
  return e;
}

template <class T>
static void run(cusolverDnHandle_t h, int m, int n, char ju, char jv, int kind) {
  char tag[96];
  snprintf(tag, sizeof tag, "gesvd<%s> %dx%d %c%c kind%d", sizeof(T) == 4 ? "S" : "D", m, n, ju, jv, kind);
  std::vector<double> sig(n);
  for (int i = 0; i < n; ++i) {
    if (kind == 0) sig[i] = 1.0 + 9.0 * (n - 1 - i) / (n > 1 ? n - 1 : 1);  // [1, 10]
    if (kind == 1) sig[i] = std::pow(10.0, -3.0 * i / (n > 1 ? n - 1 : 1));  // graded, cond 1e3
    if (kind == 2) sig[i] = i >= n - 3 ? 0.0 : 2.0 - (double)i / n;       // rank n - 3
  }
  std::vector<double> A = known(m, n, sig);
  const double eps = sizeof(T) == 4 ? 1.2e-7 : 2.3e-16;
  const double tol = eps * 40 * std::sqrt((double)n) * (sizeof(T) == 4 ? 4 : 1);  // ~ eps n^(1/2), with slack
  const int ldu = m + 3, ldvt = n + 1, ucols = ju == 'A' ? m : n;
  T *dA = up<T>(A, (size_t)m * n), *dS = up<T>({}, n), *dU = up<T>({}, (size_t)ldu * m),
    *dVT = up<T>({}, (size_t)ldvt * n);
  int *info = nullptr, lw = 0;
  cudaMalloc((void **)&info, sizeof(int));
  cudaMemset(info, 0xff, sizeof(int));
  ST(api<T>::bs(h, m, n, &lw));
  T *work = up<T>({}, (size_t)std::max(lw, 1));
  ST(api<T>::svd(h, ju, jv, m, n, dA, m, dS, (ju == 'A' || ju == 'S') ? dU : nullptr, ldu,
                 (jv == 'A' || jv == 'S') ? dVT : nullptr, ldvt, work, lw, info));
  int hi = -1;
  cudaMemcpy(&hi, info, sizeof hi, cudaMemcpyDeviceToHost);
  expect(tag, hi == 0);
  std::vector<double> S = down(dS, n);
  double es = 0;
  for (int i = 0; i < n; ++i) es = std::fmax(es, std::fabs(S[i] - sig[i]));
  check(tag, "S", es / sig[0], tol);
  std::vector<double> U, VT;
  int uld = ldu, vld = ldvt;
  if (ju == 'O') {
    U = down(dA, (size_t)m * n);
    uld = m;
  } else if (ju != 'N') {
    U = down(dU, (size_t)ldu * m);
  }
  if (jv == 'O') {
    VT = down(dA, (size_t)m * n);
    vld = m;
  } else if (jv != 'N') {
    VT = down(dVT, (size_t)ldvt * n);
  }
  if (!U.empty()) check(tag, "orth U", orth(U, m, ju == 'O' ? n : ucols, uld, false), tol);
  if (!VT.empty()) check(tag, "orth VT", orth(VT, n, n, vld, true), tol);
  if (!U.empty() && !VT.empty()) {  // ||A - U S VT||_F / ||A||_F
    double num = 0, den = 0;
    std::vector<double> col(m), US((size_t)m * n);
    for (int l = 0; l < n; ++l)
      for (int i = 0; i < m; ++i) US[i + (size_t)l * m] = U[i + (size_t)l * uld] * S[l];
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < m; ++i) col[i] = A[i + (size_t)j * m];
      for (int l = 0; l < n; ++l) {
        const double v = VT[l + (size_t)j * vld], *u = &US[(size_t)l * m];
        for (int i = 0; i < m; ++i) col[i] -= u[i] * v;
      }
      for (int i = 0; i < m; ++i) {
        num += col[i] * col[i];
        den += A[i + (size_t)j * m] * A[i + (size_t)j * m];
      }
    }
    check(tag, "resid", std::sqrt(num / den), tol);
  }
  cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(info); cudaFree(work);
}

template <class T>
static void xgesvd(cusolverDnHandle_t h, int m, int n) {
  char tag[64];
  snprintf(tag, sizeof tag, "Xgesvd<%s> %dx%d", sizeof(T) == 4 ? "S" : "D", m, n);
  std::vector<double> sig(n);
  for (int i = 0; i < n; ++i) sig[i] = 3.0 - 2.0 * i / n;
  std::vector<double> A = known(m, n, sig);
  T *dA = up<T>(A, (size_t)m * n), *dS = up<T>({}, n), *dU = up<T>({}, (size_t)m * n), *dVT = up<T>({}, (size_t)n * n);
  int *info = nullptr;
  cudaMalloc((void **)&info, sizeof(int));
  cusolverDnParams_t prm;
  ST(cusolverDnCreateParams(&prm));
  const cudaDataType_t dt = api<T>::dt();
  size_t wd = 0, wh = 0;
  ST(cusolverDnXgesvd_bufferSize(h, prm, 'S', 'S', m, n, dt, dA, m, dt, dS, dt, dU, m, dt, dVT, n, dt, &wd, &wh));
  void *bd = nullptr;
  cudaMalloc(&bd, wd ? wd : 1);
  std::vector<char> bh(wh ? wh : 1);
  ST(cusolverDnXgesvd(h, prm, 'S', 'S', m, n, dt, dA, m, dt, dS, dt, dU, m, dt, dVT, n, dt, bd, wd, bh.data(), wh,
                      info));
  int hi = -1;
  cudaMemcpy(&hi, info, sizeof hi, cudaMemcpyDeviceToHost);
  expect(tag, hi == 0);
  std::vector<double> S = down(dS, n), U = down(dU, (size_t)m * n), VT = down(dVT, (size_t)n * n);
  const double tol = sizeof(T) == 4 ? 2e-4 : 1e-11;
  double es = 0;
  for (int i = 0; i < n; ++i) es = std::fmax(es, std::fabs(S[i] - sig[i]));
  check(tag, "S", es / sig[0], tol);
  check(tag, "orth U", orth(U, m, n, m, false), tol);
  check(tag, "orth VT", orth(VT, n, n, n, true), tol);
  ST(cusolverDnDestroyParams(prm));
  cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(info); cudaFree(bd);
}

template <class T>
static void suite(cusolverDnHandle_t h) {
  const char jobs[] = {'A', 'S', 'O', 'N'};
  for (char ju : jobs)  // every combination at n = 64 (tall)
    for (char jv : jobs)
      if (!(ju == 'O' && jv == 'O')) run<T>(h, 96, 64, ju, jv, 0);
  run<T>(h, 64, 64, 'A', 'A', 1);
  run<T>(h, 70, 64, 'A', 'A', 2);
  run<T>(h, 300, 300, 'A', 'A', 0);
  run<T>(h, 450, 300, 'S', 'A', 1);
  run<T>(h, 360, 300, 'A', 'S', 0);
  run<T>(h, 300, 300, 'O', 'S', 2);
  run<T>(h, 330, 300, 'S', 'O', 1);
  run<T>(h, 300, 300, 'N', 'N', 1);
  run<T>(h, 1024, 1024, 'S', 'S', 1);
  run<T>(h, 1100, 1024, 'N', 'A', 0);
  run<T>(h, 1024, 1024, 'N', 'N', 2);
  xgesvd<T>(h, 400, 320);
  {  // m < n: invalid for gesvd
    T *dA = up<T>({}, 20 * 30), *dS = up<T>({}, 20);
    int *info = nullptr, lw = 0;
    cudaMalloc((void **)&info, sizeof(int));
    api<T>::bs(h, 30, 30, &lw);
    T *work = up<T>({}, (size_t)std::max(lw, 1));
    expect("gesvd m < n rejected",
           api<T>::svd(h, 'N', 'N', 20, 30, dA, 20, dS, nullptr, 20, nullptr, 30, work, lw, info) ==
               CUSOLVER_STATUS_INVALID_VALUE);
    cudaFree(dA); cudaFree(dS); cudaFree(info); cudaFree(work);
  }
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
