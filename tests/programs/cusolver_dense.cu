// cuSOLVER dense routines against host checks: potrf (lower / upper, S / D,
// info on a non-SPD matrix), potrs, potrfBatched / potrsBatched, getrf (with
// and without pivoting, singular info) + getrs (N / T), geqrf + orgqr +
// ormqr (left / right, N / T), syevd (vectors / values only), on the default
// stream and a created stream.
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

static int bad = 0;
static void report(const char *what, double err, double tol) {
  if (!(err <= tol)) {
    if (bad < 20) printf("%s: err %g vs tol %g\n", what, err, tol);
    bad++;
  }
}
static void expect(const char *what, bool ok) {
  if (!ok) {
    if (bad < 20) printf("%s failed\n", what);
    bad++;
  }
}

template <class T> static double tol_of() { return sizeof(T) == 4 ? 2e-4 : 1e-10; }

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

static double gval(int i, int j, int salt) { return std::sin(0.7 * i + 1.3 * j + salt) + 0.1 * ((i * 7 + j * 3 + salt) % 5); }
static std::vector<double> general(int m, int n, int salt) {  // column-major m x n
  std::vector<double> a((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) a[i + (size_t)j * m] = gval(i, j, salt);
  return a;
}
static std::vector<double> spd(int n, int salt) {  // M M^T + n I
  std::vector<double> m = general(n, n, salt), a((size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = i == j ? n : 0;
      for (int k = 0; k < n; ++k) s += m[i + k * n] * m[j + k * n];
      a[i + j * n] = s;
    }
  return a;
}
static double fro(const std::vector<double> &a) {
  double s = 0;
  for (double v : a) s += v * v;
  return std::sqrt(s);
}
// || A X - B || / (||A|| ||X|| + ||B||), A n x n, X / B n x r
static double resid(const std::vector<double> &A, const std::vector<double> &X, const std::vector<double> &B, int n,
                    int r, bool trans) {
  std::vector<double> d(B.size());
  for (int c = 0; c < r; ++c)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k < n; ++k) s += (trans ? A[k + i * n] : A[i + k * n]) * X[k + c * n];
      d[i + c * n] = s - B[i + c * n];
    }
  return fro(d) / (fro(A) * fro(X) + fro(B));
}

template <class T>
static void cholesky(cusolverDnHandle_t h, int n, cublasFillMode_t uplo, const char *tag) {
  const bool lower = uplo == CUBLAS_FILL_MODE_LOWER;
  std::vector<double> A = spd(n, n), S = A;
  // poison the unreferenced triangle: it must be neither read nor written
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (lower ? i < j : i > j) S[i + j * n] = 12345.0;
  T *dA = up<T>(S);
  int *info, lw = 0;
  cudaMalloc((void **)&info, sizeof(int));
  cusolverStatus_t st;
  T *work;
  if (sizeof(T) == 4) {
    st = cusolverDnSpotrf_bufferSize(h, uplo, n, (float *)dA, n, &lw);
    cudaMalloc((void **)&work, lw * sizeof(T));
    st = cusolverDnSpotrf(h, uplo, n, (float *)dA, n, (float *)work, lw, info);
  } else {
    st = cusolverDnDpotrf_bufferSize(h, uplo, n, (double *)dA, n, &lw);
    cudaMalloc((void **)&work, lw * sizeof(T));
    st = cusolverDnDpotrf(h, uplo, n, (double *)dA, n, (double *)work, lw, info);
  }
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  std::vector<double> F = down<T>(dA, (size_t)n * n);
  // L(i, j) for i >= j from the factor
  auto L = [&](int i, int j) { return lower ? F[i + j * n] : F[j + i * n]; };
  std::vector<double> d((size_t)n * n);
  bool untouched = true;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k <= std::min(i, j); ++k) s += L(i, k) * L(j, k);
      d[i + j * n] = s - A[i + j * n];
      if ((lower ? i < j : i > j) && F[i + j * n] != 12345.0) untouched = false;
    }
  char buf[96];
  snprintf(buf, sizeof buf, "%s potrf", tag);
  report(buf, fro(d) / fro(A), tol_of<T>());
  snprintf(buf, sizeof buf, "%s potrf other triangle", tag);
  expect(buf, untouched);
  // potrs with 3 right-hand sides
  const int r = 3;
  std::vector<double> B = general(n, r, 5);
  T *dB = up<T>(B);
  if (sizeof(T) == 4) st = cusolverDnSpotrs(h, uplo, n, r, (const float *)dA, n, (float *)dB, n, info);
  else st = cusolverDnDpotrs(h, uplo, n, r, (const double *)dA, n, (double *)dB, n, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  snprintf(buf, sizeof buf, "%s potrs", tag);
  report(buf, resid(A, down<T>(dB, (size_t)n * r), B, n, r, false), tol_of<T>());
  cudaFree(dA); cudaFree(dB); cudaFree(info); cudaFree(work);
}

template <class T>
static void batched(cusolverDnHandle_t h, int n, int batch, const char *tag) {
  std::vector<T *> ptrs(batch), bptrs(batch);
  std::vector<std::vector<double>> As(batch), Bs(batch);
  for (int b = 0; b < batch; ++b) {
    As[b] = spd(n, 3 * b + 1);
    if (b == 1) As[b][2 + 2 * n] = -50.0 * n;  // matrix 1 is not positive definite at minor 3 (or earlier)
    ptrs[b] = up<T>(As[b]);
    Bs[b] = general(n, 1, b);
    bptrs[b] = up<T>(Bs[b]);
  }
  T **dptrs, **dbptrs;
  int *info;
  cudaMalloc((void **)&dptrs, batch * sizeof(T *));
  cudaMalloc((void **)&dbptrs, batch * sizeof(T *));
  cudaMalloc((void **)&info, batch * sizeof(int));
  cudaMemcpy(dptrs, ptrs.data(), batch * sizeof(T *), cudaMemcpyHostToDevice);
  cudaMemcpy(dbptrs, bptrs.data(), batch * sizeof(T *), cudaMemcpyHostToDevice);
  cusolverStatus_t st;
  if (sizeof(T) == 4) st = cusolverDnSpotrfBatched(h, CUBLAS_FILL_MODE_LOWER, n, (float **)dptrs, n, info, batch);
  else st = cusolverDnDpotrfBatched(h, CUBLAS_FILL_MODE_LOWER, n, (double **)dptrs, n, info, batch);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS);
  std::vector<int> inf(batch);
  cudaMemcpy(inf.data(), info, batch * sizeof(int), cudaMemcpyDeviceToHost);
  char buf[96];
  for (int b = 0; b < batch; ++b) {
    snprintf(buf, sizeof buf, "%s info[%d]=%d", tag, b, inf[b]);
    expect(buf, b == 1 ? (inf[b] >= 1 && inf[b] <= 3) : inf[b] == 0);
    if (b == 1) continue;
    std::vector<double> F = down<T>(ptrs[b], (size_t)n * n), d((size_t)n * n);
    for (int j = 0; j < n; ++j)
      for (int i = j; i < n; ++i) {
        double s = 0;
        for (int k = 0; k <= j; ++k) s += F[i + k * n] * F[j + k * n];
        d[i + j * n] = s - As[b][i + j * n];
      }
    snprintf(buf, sizeof buf, "%s potrfBatched[%d]", tag, b);
    report(buf, fro(d) / fro(As[b]), tol_of<T>());
  }
  // potrsBatched (nrhs = 1) on the successfully factored matrices: refactor matrix 1 as SPD first
  std::vector<double> A1 = spd(n, 4);
  std::vector<T> t1(A1.begin(), A1.end());
  cudaMemcpy(ptrs[1], t1.data(), t1.size() * sizeof(T), cudaMemcpyHostToDevice);
  int *info1;
  cudaMalloc((void **)&info1, sizeof(int));
  T *w1;
  cudaMalloc((void **)&w1, (size_t)n * sizeof(T));
  if (sizeof(T) == 4) cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, n, (float *)ptrs[1], n, (float *)w1, n, info1);
  else cusolverDnDpotrf(h, CUBLAS_FILL_MODE_LOWER, n, (double *)ptrs[1], n, (double *)w1, n, info1);
  As[1] = A1;
  if (sizeof(T) == 4)
    st = cusolverDnSpotrsBatched(h, CUBLAS_FILL_MODE_LOWER, n, 1, (float **)dptrs, n, (float **)dbptrs, n, info, batch);
  else
    st = cusolverDnDpotrsBatched(h, CUBLAS_FILL_MODE_LOWER, n, 1, (double **)dptrs, n, (double **)dbptrs, n, info,
                                 batch);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  for (int b = 0; b < batch; ++b) {
    snprintf(buf, sizeof buf, "%s potrsBatched[%d]", tag, b);
    report(buf, resid(As[b], down<T>(bptrs[b], n), Bs[b], n, 1, false), tol_of<T>());
    cudaFree(ptrs[b]);
    cudaFree(bptrs[b]);
  }
  cudaFree(dptrs); cudaFree(dbptrs); cudaFree(info); cudaFree(info1); cudaFree(w1);
}

template <class T>
static void lu(cusolverDnHandle_t h, int n, const char *tag) {
  std::vector<double> A = general(n, n, 2);
  T *dA = up<T>(A);
  int *info, *ipiv, lw = 0;
  cudaMalloc((void **)&info, sizeof(int));
  cudaMalloc((void **)&ipiv, n * sizeof(int));
  T *work;
  cusolverStatus_t st;
  if (sizeof(T) == 4) cusolverDnSgetrf_bufferSize(h, n, n, (float *)dA, n, &lw);
  else cusolverDnDgetrf_bufferSize(h, n, n, (double *)dA, n, &lw);
  cudaMalloc((void **)&work, lw * sizeof(T));
  if (sizeof(T) == 4) st = cusolverDnSgetrf(h, n, n, (float *)dA, n, (float *)work, ipiv, info);
  else st = cusolverDnDgetrf(h, n, n, (double *)dA, n, (double *)work, ipiv, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  std::vector<int> piv(n);
  cudaMemcpy(piv.data(), ipiv, n * sizeof(int), cudaMemcpyDeviceToHost);
  // P L U = A: apply the row interchanges to A, compare with L U
  std::vector<double> F = down<T>(dA, (size_t)n * n), PA = A, d((size_t)n * n);
  bool piv_ok = true;
  for (int k = 0; k < n; ++k) {
    const int p = piv[k] - 1;
    if (p < k || p >= n) { piv_ok = false; continue; }
    for (int j = 0; j < n; ++j) std::swap(PA[k + j * n], PA[p + j * n]);
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k <= std::min(i, j); ++k) s += (k == i ? 1.0 : F[i + k * n]) * F[k + j * n];
      d[i + j * n] = s - PA[i + j * n];
    }
  char buf[96];
  snprintf(buf, sizeof buf, "%s getrf pivots", tag);
  expect(buf, piv_ok);
  snprintf(buf, sizeof buf, "%s getrf", tag);
  report(buf, fro(d) / fro(A), tol_of<T>());
  for (int t = 0; t < 2; ++t) {
    const int r = 2;
    std::vector<double> B = general(n, r, 9 + t);
    T *dB = up<T>(B);
    cublasOperation_t op = t ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (sizeof(T) == 4) st = cusolverDnSgetrs(h, op, n, r, (const float *)dA, n, ipiv, (float *)dB, n, info);
    else st = cusolverDnDgetrs(h, op, n, r, (const double *)dA, n, ipiv, (double *)dB, n, info);
    expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
    snprintf(buf, sizeof buf, "%s getrs %s", tag, t ? "T" : "N");
    report(buf, resid(A, down<T>(dB, (size_t)n * r), B, n, r, t == 1), 10 * tol_of<T>());
    cudaFree(dB);
  }
  // no pivoting on a diagonally dominant matrix
  std::vector<double> D = A;
  for (int i = 0; i < n; ++i) D[i + i * n] += 2.0 * n;
  std::vector<T> td(D.begin(), D.end());
  cudaMemcpy(dA, td.data(), td.size() * sizeof(T), cudaMemcpyHostToDevice);
  if (sizeof(T) == 4) st = cusolverDnSgetrf(h, n, n, (float *)dA, n, (float *)work, nullptr, info);
  else st = cusolverDnDgetrf(h, n, n, (double *)dA, n, (double *)work, nullptr, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  F = down<T>(dA, (size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k <= std::min(i, j); ++k) s += (k == i ? 1.0 : F[i + k * n]) * F[k + j * n];
      d[i + j * n] = s - D[i + j * n];
    }
  snprintf(buf, sizeof buf, "%s getrf nopivot", tag);
  report(buf, fro(d) / fro(D), tol_of<T>());
  // singular: column 2 all zero -> info = 3
  std::vector<double> Z = A;
  for (int i = 0; i < n; ++i) Z[i + 2 * n] = 0;
  std::vector<T> tz(Z.begin(), Z.end());
  cudaMemcpy(dA, tz.data(), tz.size() * sizeof(T), cudaMemcpyHostToDevice);
  if (sizeof(T) == 4) cusolverDnSgetrf(h, n, n, (float *)dA, n, (float *)work, ipiv, info);
  else cusolverDnDgetrf(h, n, n, (double *)dA, n, (double *)work, ipiv, info);
  snprintf(buf, sizeof buf, "%s getrf singular info=%d", tag, down_int(info));
  expect(buf, down_int(info) == 3);
  cudaFree(dA); cudaFree(info); cudaFree(ipiv); cudaFree(work);
}

template <class T>
static void qr(cusolverDnHandle_t h, int m, int n, const char *tag) {
  const bool S = sizeof(T) == 4;
  std::vector<double> A = general(m, n, 4);
  T *dA = up<T>(A), *tau, *work;
  int *info, lw = 0, lw2 = 0;
  cudaMalloc((void **)&tau, n * sizeof(T));
  cudaMalloc((void **)&info, sizeof(int));
  if (S) cusolverDnSgeqrf_bufferSize(h, m, n, (float *)dA, m, &lw);
  else cusolverDnDgeqrf_bufferSize(h, m, n, (double *)dA, m, &lw);
  if (S) cusolverDnSorgqr_bufferSize(h, m, n, n, (const float *)dA, m, (const float *)tau, &lw2);
  else cusolverDnDorgqr_bufferSize(h, m, n, n, (const double *)dA, m, (const double *)tau, &lw2);
  int lw3 = 0;
  if (S) cusolverDnSormqr_bufferSize(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, n, (const float *)dA, m, (const float *)tau, (const float *)dA, m, &lw3);
  else cusolverDnDormqr_bufferSize(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, n, (const double *)dA, m, (const double *)tau, (const double *)dA, m, &lw3);
  lw = std::max(std::max(lw, lw2), std::max(lw3, 1)) + 4 * m * m;
  cudaMalloc((void **)&work, lw * sizeof(T));
  cusolverStatus_t st;
  if (S) st = cusolverDnSgeqrf(h, m, n, (float *)dA, m, (float *)tau, (float *)work, lw, info);
  else st = cusolverDnDgeqrf(h, m, n, (double *)dA, m, (double *)tau, (double *)work, lw, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  std::vector<double> QRf = down<T>(dA, (size_t)m * n);
  // Q^T A via ormqr(LEFT, T) must be [R; 0]
  T *dC = up<T>(A);
  if (S) st = cusolverDnSormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, n, (const float *)dA, m, (const float *)tau, (float *)dC, m, (float *)work, lw, info);
  else st = cusolverDnDormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, n, n, (const double *)dA, m, (const double *)tau, (double *)dC, m, (double *)work, lw, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  std::vector<double> C = down<T>(dC, (size_t)m * n), d((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) d[i + j * m] = C[i + j * m] - (i <= j ? QRf[i + j * m] : 0.0);
  char buf[96];
  snprintf(buf, sizeof buf, "%s ormqr LT = R", tag);
  report(buf, fro(d) / fro(A), tol_of<T>());
  // Q (Q^T A) = A via ormqr(LEFT, N)
  if (S) cusolverDnSormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, n, (const float *)dA, m, (const float *)tau, (float *)dC, m, (float *)work, lw, info);
  else cusolverDnDormqr(h, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, m, n, n, (const double *)dA, m, (const double *)tau, (double *)dC, m, (double *)work, lw, info);
  C = down<T>(dC, (size_t)m * n);
  for (size_t i = 0; i < C.size(); ++i) d[i] = C[i] - A[i];
  snprintf(buf, sizeof buf, "%s ormqr LN round trip", tag);
  report(buf, fro(d) / fro(A), tol_of<T>());
  // right side: P (p x m) times Q, compare its first n columns with P * Qthin, then undo with Q^T
  const int p = 5;
  std::vector<double> P = general(p, m, 8);
  T *dP = up<T>(P);
  if (S) cusolverDnSormqr(h, CUBLAS_SIDE_RIGHT, CUBLAS_OP_N, p, m, n, (const float *)dA, m, (const float *)tau, (float *)dP, p, (float *)work, lw, info);
  else cusolverDnDormqr(h, CUBLAS_SIDE_RIGHT, CUBLAS_OP_N, p, m, n, (const double *)dA, m, (const double *)tau, (double *)dP, p, (double *)work, lw, info);
  std::vector<double> PQ = down<T>(dP, (size_t)p * m);
  // explicit thin Q via orgqr (overwrites dA)
  if (S) st = cusolverDnSorgqr(h, m, n, n, (float *)dA, m, (const float *)tau, (float *)work, lw, info);
  else st = cusolverDnDorgqr(h, m, n, n, (double *)dA, m, (const double *)tau, (double *)work, lw, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  std::vector<double> Q = down<T>(dA, (size_t)m * n);
  std::vector<double> e((size_t)n * n), qr_d((size_t)m * n), pq_d((size_t)p * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k < m; ++k) s += Q[k + i * m] * Q[k + j * m];
      e[i + j * n] = s - (i == j ? 1.0 : 0.0);
    }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double s = 0;
      for (int k = 0; k <= j; ++k) s += Q[i + k * m] * QRf[k + j * m];
      qr_d[i + j * m] = s - A[i + j * m];
    }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < p; ++i) {
      double s = 0;
      for (int k = 0; k < m; ++k) s += P[i + k * p] * Q[k + j * m];
      pq_d[i + j * p] = s - PQ[i + j * p];
    }
  snprintf(buf, sizeof buf, "%s orgqr Q^T Q = I", tag);
  report(buf, fro(e) / std::sqrt((double)n), tol_of<T>());
  snprintf(buf, sizeof buf, "%s orgqr Q R = A", tag);
  report(buf, fro(qr_d) / fro(A), tol_of<T>());
  snprintf(buf, sizeof buf, "%s ormqr RN", tag);
  report(buf, fro(pq_d) / fro(P), tol_of<T>());
  cudaFree(dA); cudaFree(dC); cudaFree(dP); cudaFree(tau); cudaFree(work); cudaFree(info);
}

template <class T>
static void eig(cusolverDnHandle_t h, int n, cublasFillMode_t uplo, bool vectors, const char *tag) {
  const bool S = sizeof(T) == 4;
  std::vector<double> M = general(n, n, 6), A((size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) A[i + j * n] = M[i + j * n] + M[j + i * n];
  std::vector<double> Ain = A;
  const bool lower = uplo == CUBLAS_FILL_MODE_LOWER;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (lower ? i < j : i > j) Ain[i + j * n] = -777.0;  // unreferenced triangle
  T *dA = up<T>(Ain), *dW, *work;
  int *info, lw = 0;
  cudaMalloc((void **)&dW, n * sizeof(T));
  cudaMalloc((void **)&info, sizeof(int));
  cusolverEigMode_t jobz = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  if (S) cusolverDnSsyevd_bufferSize(h, jobz, uplo, n, (const float *)dA, n, (const float *)dW, &lw);
  else cusolverDnDsyevd_bufferSize(h, jobz, uplo, n, (const double *)dA, n, (const double *)dW, &lw);
  cudaMalloc((void **)&work, lw * sizeof(T));
  cusolverStatus_t st;
  if (S) st = cusolverDnSsyevd(h, jobz, uplo, n, (float *)dA, n, (float *)dW, (float *)work, lw, info);
  else st = cusolverDnDsyevd(h, jobz, uplo, n, (double *)dA, n, (double *)dW, (double *)work, lw, info);
  expect(tag, st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
  std::vector<double> W = down<T>(dW, n);
  char buf[96];
  bool asc = true;
  double tr = 0, sw = 0, f2 = 0, sw2 = 0;
  for (int i = 0; i < n; ++i) {
    if (i && W[i] < W[i - 1]) asc = false;
    tr += A[i + i * n];
    sw += W[i];
    sw2 += W[i] * W[i];
  }
  f2 = fro(A) * fro(A);
  snprintf(buf, sizeof buf, "%s syevd ascending", tag);
  expect(buf, asc);
  snprintf(buf, sizeof buf, "%s syevd trace", tag);
  report(buf, std::fabs(tr - sw) / std::sqrt(f2), tol_of<T>());
  snprintf(buf, sizeof buf, "%s syevd sum w^2 = ||A||^2", tag);
  report(buf, std::fabs(sw2 - f2) / f2, tol_of<T>());
  if (vectors) {
    std::vector<double> V = down<T>(dA, (size_t)n * n), r((size_t)n * n), o((size_t)n * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        double s = 0, t = 0;
        for (int k = 0; k < n; ++k) {
          s += A[i + k * n] * V[k + j * n];
          t += V[k + i * n] * V[k + j * n];
        }
        r[i + j * n] = s - W[j] * V[i + j * n];
        o[i + j * n] = t - (i == j ? 1.0 : 0.0);
      }
    snprintf(buf, sizeof buf, "%s syevd A V = V W", tag);
    report(buf, fro(r) / fro(A), tol_of<T>());
    snprintf(buf, sizeof buf, "%s syevd V^T V = I", tag);
    report(buf, fro(o) / std::sqrt((double)n), tol_of<T>());
  }
  cudaFree(dA); cudaFree(dW); cudaFree(work); cudaFree(info);
}

int main() {
  cusolverDnHandle_t h;
  expect("create", cusolverDnCreate(&h) == CUSOLVER_STATUS_SUCCESS);

  // the determinant program's matrix: det = (prod diag L)^2 = 2048
  {
    const int n = 11;
    const float a[n * n] = {
        2., -2., -2., -2., -2., -2., -2., -2., -2., -2., -2.,
        -2., 4., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        -2., 0., 6., 2., 2., 2., 2., 2., 2., 2., 2.,
        -2., 0., 2., 8., 4., 4., 4., 4., 4., 4., 4.,
        -2., 0., 2., 4., 10., 10., 10., 10., 10., 10., 10.,
        -2., 0., 2., 4., 10., 12., 12., 12., 12., 12., 12.,
        -2., 0., 2., 4., 10., 12., 14., 14., 14., 14., 14.,
        -2., 0., 2., 4., 10., 12., 14., 16., 16., 16., 16.,
        -2., 0., 2., 4., 10., 12., 14., 16., 18., 18., 18.,
        -2., 0., 2., 4., 10., 12., 14., 16., 18., 20., 20.,
        -2., 0., 2., 4., 10., 12., 14., 16., 18., 20., 22.};
    std::vector<double> A(a, a + n * n);
    float *dA = up<float>(A), *work;
    int *info, lw = 0;
    cudaMalloc((void **)&info, sizeof(int));
    cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, dA, n, &lw);
    cudaMalloc((void **)&work, lw * sizeof(float));
    cusolverStatus_t st = cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, n, dA, n, work, lw, info);
    std::vector<double> F = down<float>(dA, n * n);
    double det = 1;
    for (int i = 0; i < n; ++i) det *= F[i + i * n];
    det *= det;
    expect("determinant potrf", st == CUSOLVER_STATUS_SUCCESS && down_int(info) == 0);
    report("determinant", std::fabs(det - 2048) / 2048, 1e-4);
    // non-SPD: diag(1, 1, -1, 1) -> info = 3
    std::vector<double> B(16, 0.0);
    B[0] = 1; B[5] = 1; B[10] = -1; B[15] = 1;
    float *dB = up<float>(B);
    cusolverDnSpotrf(h, CUBLAS_FILL_MODE_UPPER, 4, dB, 4, work, lw, info);
    char buf[64];
    snprintf(buf, sizeof buf, "potrf non-SPD info=%d", down_int(info));
    expect(buf, down_int(info) == 3);
    cudaFree(dA); cudaFree(dB); cudaFree(work); cudaFree(info);
  }

  cholesky<float>(h, 40, CUBLAS_FILL_MODE_LOWER, "S lower n=40");
  cholesky<float>(h, 33, CUBLAS_FILL_MODE_UPPER, "S upper n=33");
  cholesky<double>(h, 64, CUBLAS_FILL_MODE_LOWER, "D lower n=64");
  cholesky<double>(h, 17, CUBLAS_FILL_MODE_UPPER, "D upper n=17");
  batched<float>(h, 32, 5, "S batched n=32");
  batched<double>(h, 16, 3, "D batched n=16");
  lu<float>(h, 30, "S n=30");
  lu<double>(h, 45, "D n=45");
  qr<float>(h, 20, 12, "S 20x12");
  qr<double>(h, 31, 31, "D 31x31");
  eig<double>(h, 24, CUBLAS_FILL_MODE_LOWER, true, "D n=24");
  eig<float>(h, 19, CUBLAS_FILL_MODE_UPPER, true, "S n=19");
  eig<float>(h, 32, CUBLAS_FILL_MODE_LOWER, false, "S n=32 novec");

  // the same on a created stream
  cudaStream_t s;
  cudaStreamCreate(&s);
  expect("setstream", cusolverDnSetStream(h, s) == CUSOLVER_STATUS_SUCCESS);
  cudaStream_t g = nullptr;
  expect("getstream", cusolverDnGetStream(h, &g) == CUSOLVER_STATUS_SUCCESS && g == s);
  batched<float>(h, 128, 4, "S stream batched n=128");
  cholesky<float>(h, 100, CUBLAS_FILL_MODE_LOWER, "S stream lower n=100");
  cudaStreamDestroy(s);

  expect("destroy", cusolverDnDestroy(h) == CUSOLVER_STATUS_SUCCESS);
  printf("%s\n", bad ? "FAIL" : "OK");
  return bad ? 1 : 0;
}
