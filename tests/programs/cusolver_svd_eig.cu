// cuSOLVER SVD and Jacobi eigen routines checked by their defining
// properties (A = U S V^T with orthonormal U / V and descending S >= 0;
// A V = V diag(W) with orthonormal V and ascending W): gesvd (all job
// combinations, square / tall, a rank-deficient matrix, sizes on both sides
// of the single-work-group limit), gesvdj (econ / full, wide and tall),
// gesvdjBatched, syevd (small and large), syevj (+ info object), syevjBatched,
// and the 64-bit API (Xsyevd, Xgesvd, Xpotrf/Xpotrs, Xgetrf/Xgetrs, Xgeqrf).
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
#define ST(x)                                                       \
  do {                                                              \
    cusolverStatus_t s_ = (x);                                      \
    if (s_ != CUSOLVER_STATUS_SUCCESS) {                            \
      printf("%s:%d status %d\n", __FILE__, __LINE__, (int)s_);     \
      bad++;                                                        \
    }                                                               \
  } while (0)

template <class T> static double tol_of() { return sizeof(T) == 4 ? 5e-4 : 1e-10; }

template <class T>
static T *up(const std::vector<double> &h) {
  std::vector<T> t(h.begin(), h.end());
  T *d = nullptr;
  cudaMalloc((void **)&d, (t.size() ? t.size() : 1) * sizeof(T));
  cudaMemcpy(d, t.data(), t.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static T *zeros(size_t n) {
  T *d = nullptr;
  cudaMalloc((void **)&d, (n ? n : 1) * sizeof(T));
  cudaMemset(d, 0, (n ? n : 1) * sizeof(T));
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

static std::vector<double> general(int m, int n, int salt) {  // column-major
  std::vector<double> a((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) a[i + (size_t)j * m] = std::sin(0.37 * i + 1.71 * j + salt) + 0.05 * ((i * 7 + j * 3 + salt) % 9);
  return a;
}
static std::vector<double> symmetric(int n, int salt) {
  std::vector<double> g = general(n, n, salt), a((size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) a[i + (size_t)j * n] = g[i + (size_t)j * n] + g[j + (size_t)i * n];
  return a;
}
static double fro(const std::vector<double> &a) {
  double s = 0;
  for (double v : a) s += v * v;
  return std::sqrt(s);
}
// || Q^T Q - I ||_max for the first k columns of Q (rows x k, ld)
static double orth(const std::vector<double> &Q, int rows, int k, int ld) {
  double e = 0;
  for (int a = 0; a < k; ++a)
    for (int b = 0; b < k; ++b) {
      double s = 0;
      for (int i = 0; i < rows; ++i) s += Q[i + (size_t)a * ld] * Q[i + (size_t)b * ld];
      e = std::fmax(e, std::fabs(s - (a == b)));
    }
  return e;
}
// || A - U diag(S) VT || / ||A||, U m x k (ldu), VT k x n (ldvt), A m x n
static double recon(const std::vector<double> &A, int m, int n, const std::vector<double> &U, int ldu,
                    const std::vector<double> &S, const std::vector<double> &VT, int ldvt, int k) {
  std::vector<double> d(A);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double s = 0;
      for (int l = 0; l < k; ++l) s += U[i + (size_t)l * ldu] * S[l] * VT[l + (size_t)j * ldvt];
      d[i + (size_t)j * m] -= s;
    }
  return fro(d) / fro(A);
}
static bool descending(const std::vector<double> &S) {
  for (size_t i = 0; i < S.size(); ++i)
    if (S[i] < 0 || (i && S[i] > S[i - 1] * (1 + 1e-6) + 1e-30)) return false;
  return true;
}
static std::vector<double> transpose(const std::vector<double> &V, int rows, int cols, int ld) {  // -> cols x rows
  std::vector<double> t((size_t)cols * rows);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i) t[j + (size_t)i * cols] = V[i + (size_t)j * ld];
  return t;
}


template <class T> struct api;
template <> struct api<float> {
  static cusolverStatus_t gesvd_bs(cusolverDnHandle_t h, int m, int n, int *l) { return cusolverDnSgesvd_bufferSize(h, m, n, l); }
  static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char ju, signed char jv, int m, int n, float *A, int lda, float *S,
                                float *U, int ldu, float *VT, int ldvt, float *w, int lw, float *rw, int *info) {
    return cusolverDnSgesvd(h, ju, jv, m, n, A, lda, S, U, ldu, VT, ldvt, w, lw, rw, info);
  }
  static cusolverStatus_t gesvdj_bs(cusolverDnHandle_t h, cusolverEigMode_t jz, int e, int m, int n, const float *A, int lda,
                                    const float *S, const float *U, int ldu, const float *V, int ldv, int *l, gesvdjInfo_t p) {
    return cusolverDnSgesvdj_bufferSize(h, jz, e, m, n, A, lda, S, U, ldu, V, ldv, l, p);
  }
  static cusolverStatus_t gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jz, int e, int m, int n, float *A, int lda, float *S,
                                 float *U, int ldu, float *V, int ldv, float *w, int lw, int *info, gesvdjInfo_t p) {
    return cusolverDnSgesvdj(h, jz, e, m, n, A, lda, S, U, ldu, V, ldv, w, lw, info, p);
  }
  static cusolverStatus_t syevd_bs(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, const float *A,
                                   int lda, const float *W, int *l) {
    return cusolverDnSsyevd_bufferSize(h, jz, up, n, A, lda, W, l);
  }
  static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, float *A, int lda,
                                float *W, float *w, int lw, int *info) {
    return cusolverDnSsyevd(h, jz, up, n, A, lda, W, w, lw, info);
  }
  static cudaDataType_t dt() { return CUDA_R_32F; }
};
template <> struct api<double> {
  static cusolverStatus_t gesvd_bs(cusolverDnHandle_t h, int m, int n, int *l) { return cusolverDnDgesvd_bufferSize(h, m, n, l); }
  static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char ju, signed char jv, int m, int n, double *A, int lda,
                                double *S, double *U, int ldu, double *VT, int ldvt, double *w, int lw, double *rw, int *info) {
    return cusolverDnDgesvd(h, ju, jv, m, n, A, lda, S, U, ldu, VT, ldvt, w, lw, rw, info);
  }
  static cusolverStatus_t gesvdj_bs(cusolverDnHandle_t h, cusolverEigMode_t jz, int e, int m, int n, const double *A, int lda,
                                    const double *S, const double *U, int ldu, const double *V, int ldv, int *l,
                                    gesvdjInfo_t p) {
    return cusolverDnDgesvdj_bufferSize(h, jz, e, m, n, A, lda, S, U, ldu, V, ldv, l, p);
  }
  static cusolverStatus_t gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jz, int e, int m, int n, double *A, int lda,
                                 double *S, double *U, int ldu, double *V, int ldv, double *w, int lw, int *info,
                                 gesvdjInfo_t p) {
    return cusolverDnDgesvdj(h, jz, e, m, n, A, lda, S, U, ldu, V, ldv, w, lw, info, p);
  }
  static cusolverStatus_t syevd_bs(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, const double *A,
                                   int lda, const double *W, int *l) {
    return cusolverDnDsyevd_bufferSize(h, jz, up, n, A, lda, W, l);
  }
  static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jz, cublasFillMode_t up, int n, double *A, int lda,
                                double *W, double *w, int lw, int *info) {
    return cusolverDnDsyevd(h, jz, up, n, A, lda, W, w, lw, info);
  }
  static cudaDataType_t dt() { return CUDA_R_64F; }
};

// gesvd with jobs (ju, jv) on an m x n matrix (m >= n); `dup` copies column 0
// into column n-1 (rank deficient)
template <class T>
static void test_gesvd(cusolverDnHandle_t h, int m, int n, char ju, char jv, int salt, bool dup = false) {
  char tag[96];
  snprintf(tag, sizeof tag, "gesvd<%s> %dx%d %c%c%s", sizeof(T) == 4 ? "S" : "D", m, n, ju, jv, dup ? " dup" : "");
  std::vector<double> A = general(m, n, salt);
  if (dup)
    for (int i = 0; i < m; ++i) A[i + (size_t)(n - 1) * m] = A[i];
  const int ldu = m + 1, ldvt = n + 2;
  const int ucols = ju == 'A' ? m : n;
  T *dA = up<T>(A), *dS = zeros<T>(n), *dU = zeros<T>((size_t)ldu * m), *dVT = zeros<T>((size_t)ldvt * n);
  int *info = zeros<int>(1), lw = 0;
  ST(api<T>::gesvd_bs(h, m, n, &lw));
  T *work = zeros<T>(lw);
  ST(api<T>::gesvd(h, ju, jv, m, n, dA, m, dS, (ju == 'A' || ju == 'S') ? dU : nullptr, ldu,
                   (jv == 'A' || jv == 'S') ? dVT : nullptr, ldvt, work, lw, nullptr, info));
  expect(tag, down_int(info) == 0);
  std::vector<double> S = down(dS, n);
  expect(tag, descending(S));
  // reference S from an 'N','N' run
  T *dA2 = up<T>(A), *dS2 = zeros<T>(n);
  ST(api<T>::gesvd(h, 'N', 'N', m, n, dA2, m, dS2, nullptr, ldu, nullptr, ldvt, work, lw, nullptr, info));
  std::vector<double> S2 = down(dS2, n);
  double ds = 0;
  for (int i = 0; i < n; ++i) ds = std::fmax(ds, std::fabs(S[i] - S2[i]));
  check(tag, ds / S[0], tol_of<T>());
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
  if (!U.empty()) check(tag, orth(U, m, ju == 'O' ? n : ucols, uld), tol_of<T>());
  if (!VT.empty()) check(tag, orth(transpose(VT, n, n, vld), n, n, n), tol_of<T>());
  if (!U.empty() && !VT.empty()) check(tag, recon(A, m, n, U, uld, S, VT, vld, n), tol_of<T>());
  if (dup) check(tag, S[n - 1] / S[0], tol_of<T>());
  cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(info); cudaFree(work); cudaFree(dA2); cudaFree(dS2);
}

template <class T>
static void test_gesvdj(cusolverDnHandle_t h, int m, int n, int econ, int salt) {
  char tag[96];
  snprintf(tag, sizeof tag, "gesvdj<%s> %dx%d econ=%d", sizeof(T) == 4 ? "S" : "D", m, n, econ);
  const int mn = m < n ? m : n, uc = econ ? mn : m, vc = econ ? mn : n;
  std::vector<double> A = general(m, n, salt);
  T *dA = up<T>(A), *dS = zeros<T>(mn), *dU = zeros<T>((size_t)m * uc), *dV = zeros<T>((size_t)n * vc);
  int *info = zeros<int>(1), lw = 0;
  gesvdjInfo_t p;
  ST(cusolverDnCreateGesvdjInfo(&p));
  ST(cusolverDnXgesvdjSetTolerance(p, sizeof(T) == 4 ? 1e-6 : 1e-13));
  ST(cusolverDnXgesvdjSetMaxSweeps(p, 50));
  ST(api<T>::gesvdj_bs(h, CUSOLVER_EIG_MODE_VECTOR, econ, m, n, dA, m, dS, dU, m, dV, n, &lw, p));
  T *work = zeros<T>(lw);
  ST(api<T>::gesvdj(h, CUSOLVER_EIG_MODE_VECTOR, econ, m, n, dA, m, dS, dU, m, dV, n, work, lw, info, p));
  expect(tag, down_int(info) == 0);
  int sweeps = 0;
  ST(cusolverDnXgesvdjGetSweeps(h, p, &sweeps));
  expect(tag, sweeps > 0 && sweeps <= 50);
  std::vector<double> S = down(dS, mn), U = down(dU, (size_t)m * uc), V = down(dV, (size_t)n * vc);
  expect(tag, descending(S));
  check(tag, orth(U, m, uc, m), tol_of<T>());
  check(tag, orth(V, n, vc, n), tol_of<T>());
  check(tag, recon(A, m, n, U, m, S, transpose(V, n, mn, n), mn, mn), tol_of<T>());
  ST(cusolverDnDestroyGesvdjInfo(p));
  cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dV); cudaFree(info); cudaFree(work);
}

template <class T>
static void test_gesvdj_batched(cusolverDnHandle_t h, int m, int n, int batch) {
  char tag[96];
  snprintf(tag, sizeof tag, "gesvdjBatched<%s> %dx%d", sizeof(T) == 4 ? "S" : "D", m, n);
  const int mn = m < n ? m : n;
  std::vector<double> A;
  for (int b = 0; b < batch; ++b) {
    std::vector<double> a = general(m, n, 11 + b);
    A.insert(A.end(), a.begin(), a.end());
  }
  T *dA = up<T>(A), *dS = zeros<T>((size_t)mn * batch), *dU = zeros<T>((size_t)m * m * batch),
    *dV = zeros<T>((size_t)n * n * batch);
  int *info = zeros<int>(batch), lw = 0;
  gesvdjInfo_t p;
  ST(cusolverDnCreateGesvdjInfo(&p));
  if (sizeof(T) == 4) {
    ST(cusolverDnSgesvdjBatched_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, m, n, (float *)dA, m, (float *)dS, (float *)dU, m,
                                           (float *)dV, n, &lw, p, batch));
  } else {
    ST(cusolverDnDgesvdjBatched_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, m, n, (double *)dA, m, (double *)dS, (double *)dU,
                                           m, (double *)dV, n, &lw, p, batch));
  }
  T *work = zeros<T>(lw);
  if (sizeof(T) == 4) {
    ST(cusolverDnSgesvdjBatched(h, CUSOLVER_EIG_MODE_VECTOR, m, n, (float *)dA, m, (float *)dS, (float *)dU, m, (float *)dV,
                                n, (float *)work, lw, info, p, batch));
  } else {
    ST(cusolverDnDgesvdjBatched(h, CUSOLVER_EIG_MODE_VECTOR, m, n, (double *)dA, m, (double *)dS, (double *)dU, m,
                                (double *)dV, n, (double *)work, lw, info, p, batch));
  }
  std::vector<double> S = down(dS, (size_t)mn * batch), U = down(dU, (size_t)m * m * batch), V = down(dV, (size_t)n * n * batch);
  for (int b = 0; b < batch; ++b) {
    expect(tag, down_int(info + b) == 0);
    std::vector<double> Ab(A.begin() + (size_t)b * m * n, A.begin() + (size_t)(b + 1) * m * n);
    std::vector<double> Sb(S.begin() + (size_t)b * mn, S.begin() + (size_t)(b + 1) * mn);
    std::vector<double> Ub(U.begin() + (size_t)b * m * m, U.begin() + (size_t)(b + 1) * m * m);
    std::vector<double> Vb(V.begin() + (size_t)b * n * n, V.begin() + (size_t)(b + 1) * n * n);
    expect(tag, descending(Sb));
    check(tag, orth(Ub, m, m, m), tol_of<T>());
    check(tag, orth(Vb, n, n, n), tol_of<T>());
    check(tag, recon(Ab, m, n, Ub, m, Sb, transpose(Vb, n, mn, n), mn, mn), tol_of<T>());
  }
  ST(cusolverDnDestroyGesvdjInfo(p));
  cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dV); cudaFree(info); cudaFree(work);
}

template <class T>
static void eig_check(const char *tag, const std::vector<double> &A, int n, const std::vector<double> &W,
                      const std::vector<double> &V, bool vec) {
  for (int i = 1; i < n; ++i) expect(tag, W[i] >= W[i - 1]);
  double tr = 0, sw = 0;
  for (int i = 0; i < n; ++i) {
    tr += A[i + (size_t)i * n];
    sw += W[i];
  }
  check(tag, std::fabs(tr - sw) / (fro(A) + 1), tol_of<T>());
  if (!vec) return;
  check(tag, orth(V, n, n, n), tol_of<T>());
  std::vector<double> d((size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k < n; ++k) s += A[i + (size_t)k * n] * V[k + (size_t)j * n];
      d[i + (size_t)j * n] = s - W[j] * V[i + (size_t)j * n];
    }
  check(tag, fro(d) / fro(A), tol_of<T>());
}

template <class T>
static void test_syevd(cusolverDnHandle_t h, int n, cublasFillMode_t uplo, bool vec, int salt) {
  char tag[96];
  snprintf(tag, sizeof tag, "syevd<%s> n=%d %s %s", sizeof(T) == 4 ? "S" : "D", n,
           uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", vec ? "V" : "N");
  std::vector<double> A = symmetric(n, salt), Ag(A);
  // garbage in the triangle that must not be read
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (uplo == CUBLAS_FILL_MODE_LOWER ? i < j : i > j) Ag[i + (size_t)j * n] = 1e3;
  const cusolverEigMode_t jz = vec ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  T *dA = up<T>(Ag), *dW = zeros<T>(n);
  int *info = zeros<int>(1), lw = 0;
  ST(api<T>::syevd_bs(h, jz, uplo, n, dA, n, dW, &lw));
  T *work = zeros<T>(lw);
  ST(api<T>::syevd(h, jz, uplo, n, dA, n, dW, work, lw, info));
  expect(tag, down_int(info) == 0);
  eig_check<T>(tag, A, n, down(dW, n), down(dA, (size_t)n * n), vec);
  cudaFree(dA); cudaFree(dW); cudaFree(info); cudaFree(work);
}

static void test_syevj(cusolverDnHandle_t h, int n) {
  std::vector<double> A = symmetric(n, 5);
  double *dA = up<double>(A), *dW = zeros<double>(n);
  int *info = zeros<int>(1), lw = 0;
  syevjInfo_t p;
  ST(cusolverDnCreateSyevjInfo(&p));
  ST(cusolverDnXsyevjSetTolerance(p, 1e-14));
  ST(cusolverDnXsyevjSetMaxSweeps(p, 40));
  ST(cusolverDnDsyevj_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, dA, n, dW, &lw, p));
  double *work = zeros<double>(lw);
  ST(cusolverDnDsyevj(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, dA, n, dW, work, lw, info, p));
  int sweeps = 0;
  double res = -1;
  ST(cusolverDnXsyevjGetSweeps(h, p, &sweeps));
  ST(cusolverDnXsyevjGetResidual(h, p, &res));
  char tag[64];
  snprintf(tag, sizeof tag, "syevj n=%d", n);
  expect(tag, down_int(info) == 0 && sweeps > 0 && sweeps <= 40 && res >= 0);
  eig_check<double>(tag, A, n, down(dW, n), down(dA, (size_t)n * n), true);
  ST(cusolverDnDestroySyevjInfo(p));
  cudaFree(dA); cudaFree(dW); cudaFree(info); cudaFree(work);
}

static void test_syevj_batched(cusolverDnHandle_t h, int n, int batch) {
  std::vector<double> A;
  for (int b = 0; b < batch; ++b) {
    std::vector<double> a = symmetric(n, 20 + b);
    A.insert(A.end(), a.begin(), a.end());
  }
  float *dA = up<float>(A), *dW = zeros<float>((size_t)n * batch);
  int *info = zeros<int>(batch), lw = 0;
  syevjInfo_t p;
  ST(cusolverDnCreateSyevjInfo(&p));
  ST(cusolverDnSsyevjBatched_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw, p, batch));
  float *work = zeros<float>(lw);
  ST(cusolverDnSsyevjBatched(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, work, lw, info, p, batch));
  std::vector<double> W = down(dW, (size_t)n * batch), V = down(dA, (size_t)n * n * batch);
  for (int b = 0; b < batch; ++b) {
    expect("syevjBatched info", down_int(info + b) == 0);
    std::vector<double> Ab(A.begin() + (size_t)b * n * n, A.begin() + (size_t)(b + 1) * n * n);
    std::vector<double> Wb(W.begin() + (size_t)b * n, W.begin() + (size_t)(b + 1) * n);
    std::vector<double> Vb(V.begin() + (size_t)b * n * n, V.begin() + (size_t)(b + 1) * n * n);
    eig_check<float>("syevjBatched", Ab, n, Wb, Vb, true);
  }
  ST(cusolverDnDestroySyevjInfo(p));
  cudaFree(dA); cudaFree(dW); cudaFree(info); cudaFree(work);
}

template <class T>
static void test_x_api(cusolverDnHandle_t h) {
  const cudaDataType_t dt = api<T>::dt();
  cusolverDnParams_t prm;
  ST(cusolverDnCreateParams(&prm));
  const char *tn = sizeof(T) == 4 ? "S" : "D";
  char tag[64];
  {  // Xsyevd
    const int n = 150;
    std::vector<double> A = symmetric(n, 9);
    T *dA = up<T>(A), *dW = zeros<T>(n);
    int *info = zeros<int>(1);
    size_t wd = 0, wh = 0;
    ST(cusolverDnXsyevd_bufferSize(h, prm, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dt, dA, n, dt, dW, dt, &wd, &wh));
    void *bd = nullptr;
    cudaMalloc(&bd, wd ? wd : 1);
    std::vector<char> bh(wh ? wh : 1);
    ST(cusolverDnXsyevd(h, prm, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dt, dA, n, dt, dW, dt, bd, wd, bh.data(),
                        wh, info));
    snprintf(tag, sizeof tag, "Xsyevd<%s>", tn);
    expect(tag, down_int(info) == 0);
    eig_check<T>(tag, A, n, down(dW, n), down(dA, (size_t)n * n), true);
    cudaFree(dA); cudaFree(dW); cudaFree(info); cudaFree(bd);
  }
  {  // Xgesvd
    const int m = 64, n = 48;
    std::vector<double> A = general(m, n, 4);
    T *dA = up<T>(A), *dS = zeros<T>(n), *dU = zeros<T>((size_t)m * m), *dVT = zeros<T>((size_t)n * n);
    int *info = zeros<int>(1);
    size_t wd = 0, wh = 0;
    ST(cusolverDnXgesvd_bufferSize(h, prm, 'A', 'A', m, n, dt, dA, m, dt, dS, dt, dU, m, dt, dVT, n, dt, &wd, &wh));
    void *bd = nullptr;
    cudaMalloc(&bd, wd ? wd : 1);
    std::vector<char> bh(wh ? wh : 1);
    ST(cusolverDnXgesvd(h, prm, 'A', 'A', m, n, dt, dA, m, dt, dS, dt, dU, m, dt, dVT, n, dt, bd, wd, bh.data(), wh, info));
    snprintf(tag, sizeof tag, "Xgesvd<%s>", tn);
    expect(tag, down_int(info) == 0);
    std::vector<double> S = down(dS, n), U = down(dU, (size_t)m * m), VT = down(dVT, (size_t)n * n);
    expect(tag, descending(S));
    check(tag, orth(U, m, m, m), tol_of<T>());
    check(tag, recon(A, m, n, U, m, S, VT, n, n), tol_of<T>());
    cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(info); cudaFree(bd);
  }
  {  // Xgetrf / Xgetrs, Xpotrf / Xpotrs, Xgeqrf
    const int n = 24, nrhs = 3;
    std::vector<double> A = general(n, n, 2);
    for (int i = 0; i < n; ++i) A[i + (size_t)i * n] += 3;
    std::vector<double> X = general(n, nrhs, 8), B((size_t)n * nrhs);
    for (int c = 0; c < nrhs; ++c)
      for (int i = 0; i < n; ++i) {
        double s = 0;
        for (int k = 0; k < n; ++k) s += A[i + (size_t)k * n] * X[k + (size_t)c * n];
        B[i + (size_t)c * n] = s;
      }
    T *dA = up<T>(A), *dB = up<T>(B);
    int64_t *ipiv = nullptr;
    cudaMalloc((void **)&ipiv, n * sizeof(int64_t));
    int *info = zeros<int>(1);
    size_t wd = 0, wh = 0;
    ST(cusolverDnXgetrf_bufferSize(h, prm, n, n, dt, dA, n, dt, &wd, &wh));
    void *bd = nullptr;
    cudaMalloc(&bd, wd ? wd : 1);
    std::vector<char> bh(wh ? wh : 1);
    ST(cusolverDnXgetrf(h, prm, n, n, dt, dA, n, ipiv, dt, bd, wd, bh.data(), wh, info));
    ST(cusolverDnXgetrs(h, prm, CUBLAS_OP_N, n, nrhs, dt, dA, n, ipiv, dt, dB, n, info));
    std::vector<double> got = down(dB, (size_t)n * nrhs), d(got);
    for (size_t i = 0; i < d.size(); ++i) d[i] -= X[i];
    snprintf(tag, sizeof tag, "Xgetrf/Xgetrs<%s>", tn);
    expect(tag, down_int(info) == 0);
    check(tag, fro(d) / fro(X), tol_of<T>() * 10);
    cudaFree(bd);
    // SPD: A^T A + n I
    std::vector<double> P((size_t)n * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        double s = i == j ? n : 0;
        for (int k = 0; k < n; ++k) s += A[k + (size_t)i * n] * A[k + (size_t)j * n];
        P[i + (size_t)j * n] = s;
      }
    for (int c = 0; c < nrhs; ++c)
      for (int i = 0; i < n; ++i) {
        double s = 0;
        for (int k = 0; k < n; ++k) s += P[i + (size_t)k * n] * X[k + (size_t)c * n];
        B[i + (size_t)c * n] = s;
      }
    T *dP = up<T>(P), *dB2 = up<T>(B);
    ST(cusolverDnXpotrf_bufferSize(h, prm, CUBLAS_FILL_MODE_UPPER, n, dt, dP, n, dt, &wd, &wh));
    cudaMalloc(&bd, wd ? wd : 1);
    bh.resize(wh ? wh : 1);
    ST(cusolverDnXpotrf(h, prm, CUBLAS_FILL_MODE_UPPER, n, dt, dP, n, dt, bd, wd, bh.data(), wh, info));
    ST(cusolverDnXpotrs(h, prm, CUBLAS_FILL_MODE_UPPER, n, nrhs, dt, dP, n, dt, dB2, n, info));
    got = down(dB2, (size_t)n * nrhs);
    for (size_t i = 0; i < d.size(); ++i) d[i] = got[i] - X[i];
    snprintf(tag, sizeof tag, "Xpotrf/Xpotrs<%s>", tn);
    expect(tag, down_int(info) == 0);
    check(tag, fro(d) / fro(X), tol_of<T>() * 10);
    cudaFree(bd);
    // Xgeqrf: |R| diagonal equals the column norms' QR (compare R^T R = A^T A)
    T *dQ = up<T>(A), *tau = zeros<T>(n);
    ST(cusolverDnXgeqrf_bufferSize(h, prm, n, n, dt, dQ, n, dt, tau, dt, &wd, &wh));
    cudaMalloc(&bd, wd ? wd : 1);
    bh.resize(wh ? wh : 1);
    ST(cusolverDnXgeqrf(h, prm, n, n, dt, dQ, n, dt, tau, dt, bd, wd, bh.data(), wh, info));
    std::vector<double> R = down(dQ, (size_t)n * n);
    double e = 0, an = 0;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        double s = 0, t = 0;
        for (int k = 0; k <= std::min(i, j); ++k) s += R[k + (size_t)i * n] * R[k + (size_t)j * n];
        for (int k = 0; k < n; ++k) t += A[k + (size_t)i * n] * A[k + (size_t)j * n];
        e = std::fmax(e, std::fabs(s - t));
        an = std::fmax(an, std::fabs(t));
      }
    snprintf(tag, sizeof tag, "Xgeqrf<%s>", tn);
    expect(tag, down_int(info) == 0);
    check(tag, e / an, tol_of<T>() * 10);
    cudaFree(bd); cudaFree(dA); cudaFree(dB); cudaFree(ipiv); cudaFree(info); cudaFree(dP); cudaFree(dB2); cudaFree(dQ);
    cudaFree(tau);
  }
  ST(cusolverDnDestroyParams(prm));
}

template <class T>
static void suite(cusolverDnHandle_t h) {
  test_gesvd<T>(h, 6, 4, 'A', 'A', 1);
  test_gesvd<T>(h, 40, 40, 'S', 'S', 2);
  test_gesvd<T>(h, 50, 20, 'O', 'S', 3);
  test_gesvd<T>(h, 30, 30, 'S', 'O', 4);
  test_gesvd<T>(h, 8, 5, 'A', 'A', 5, true);
  test_gesvd<T>(h, 120, 100, 'A', 'A', 6);  // device-wide path, full U
  test_gesvdj<T>(h, 20, 50, 1, 7);
  test_gesvdj<T>(h, 20, 50, 0, 8);
  test_gesvdj<T>(h, 100, 70, 0, 9);
  test_gesvdj_batched<T>(h, 9, 7, 5);
  test_gesvdj_batched<T>(h, 6, 10, 3);
  test_syevd<T>(h, 6, CUBLAS_FILL_MODE_LOWER, true, 1);
  test_syevd<T>(h, 33, CUBLAS_FILL_MODE_UPPER, false, 2);
  test_syevd<T>(h, 201, CUBLAS_FILL_MODE_UPPER, true, 3);  // device-wide path, odd n
  test_x_api<T>(h);
}

int main() {
  cusolverDnHandle_t h;
  cusolverDnCreate(&h);
  suite<float>(h);
  suite<double>(h);
  test_syevj(h, 12);
  test_syevj(h, 180);
  test_syevj_batched(h, 10, 4);
  // larger SVD on a created stream
  cudaStream_t s;
  cudaStreamCreate(&s);
  cusolverDnSetStream(h, s);
  test_gesvd<double>(h, 300, 200, 'S', 'S', 12);
  test_gesvd<float>(h, 256, 256, 'A', 'A', 13);
  cusolverDnDestroy(h);
  cudaStreamDestroy(s);
  if (bad) {
    printf("FAILED (%d)\n", bad);
    return 1;
  }
  printf("OK\n");
  return 0;
}
